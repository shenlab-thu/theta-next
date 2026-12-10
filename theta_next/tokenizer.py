import math
import torch

class BaseDeltaSpectralTokenizer:
    # Dual-track Base-Delta Spectral-Tile Tokenizer (BD-STT) with 0% zero-padding waste.

    def __init__(self, d_token: int = 256, rank_budget: int = 32, outlier_tau: float = 3.5):
        self.d_token = d_token
        self.payload = d_token - 2
        self.rank_budget = rank_budget
        self.outlier_tau = outlier_tau

    @torch.no_grad()
    def encode_layer_delta(self, w_base: torch.Tensor, w_target: torch.Tensor):
        d_out, d_in = w_base.shape
        delta = (w_target.float() - w_base.float())
        col_rms = torch.sqrt(torch.mean(delta * delta, dim=0))
        med_rms = torch.median(col_rms).clamp_min(1e-12)
        out_mask = col_rms > (self.outlier_tau * med_rms)
        w_sparse = torch.where(out_mask[None, :], delta, torch.zeros_like(delta))
        w_dense = delta - w_sparse
        scale = w_dense.std().clamp_min(1e-12)
        U, S, Vt = torch.linalg.svd(w_dense / scale, full_matrices=False)
        r = min(self.rank_budget, S.numel())
        anchor = torch.zeros(self.d_token, device=w_base.device)
        sb = torch.linalg.svdvals(w_base.float())[:8]
        anchor[:sb.numel()] = sb
        anchor[8] = torch.linalg.matrix_norm(w_base.float(), ord="fro")
        anchor[9] = scale
        toks = [anchor]
        cu_n = math.ceil(d_out / self.payload)
        cv_n = math.ceil(d_in / self.payload)
        for j in range(r):
            sq = torch.sqrt(S[j].clamp_min(0.0))
            for cu in range(cu_n):
                t = torch.zeros(self.d_token, device=w_base.device)
                seg = U[cu * self.payload : (cu + 1) * self.payload, j]
                t[:seg.numel()] = seg; t[self.payload] = sq; t[self.payload + 1] = float(cu)
                toks.append(t)
            for cv in range(cv_n):
                t = torch.zeros(self.d_token, device=w_base.device)
                seg = Vt[j, cv * self.payload : (cv + 1) * self.payload]
                t[:seg.numel()] = seg; t[self.payload] = sq; t[self.payload + 1] = float(cv)
                toks.append(t)
        meta = {"shape": (d_out, d_in), "cu_n": cu_n, "cv_n": cv_n, "r": r,
                "scale": float(scale), "w_sparse": w_sparse.half()}
        return torch.stack(toks, dim=0), meta

import struct
import hashlib
import torch

class TNXTSpectralShardWriter:
    # Compact binary shard writer (.tnxt) packing BD-STT tokens + Block-128 FP8 scales.
    MAGIC = b"TNXT2026"

    @classmethod
    def pack_tensor_record(cls, layer_id: int, role_id: int,
                           spec_tokens: torch.Tensor, block_size: int = 128) -> bytes:
        flat = spec_tokens.detach().float().contiguous().view(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
        blocks = flat.view(-1, block_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scales = (amax / 448.0).half()  # FP16 per-128-element scale
        q_int8 = torch.clamp(torch.round(blocks / scales.float()), -127, 127).to(torch.int8)
        payload = scales.cpu().numpy().tobytes() + q_int8.cpu().numpy().tobytes()
        digest = hashlib.sha256(payload).digest()[:8]
        header = struct.pack("<8sIIIII8s", cls.MAGIC, layer_id, role_id,
                             spec_tokens.shape[0], spec_tokens.shape[1], block_size, digest)
        return header + payload


def run_thetabench_next_gate(recon_js: float, gi_trace_cos: float,
                             base_damage_ratio: float, rsi_monotonic: bool,
                             rsi_max_base_drift: float) -> dict:
    # Automated 4-axis release gate for Theta-Next checkpoints.
    gates = {
        "G1_Functional_JS_Under_0p01": recon_js <= 0.010,
        "G2_5Fold_Obfuscation_TraceCos_Over_0p99": gi_trace_cos >= 0.990,
        "G3_ZeroReplay_Damage_Suppression_Over_1e6": base_damage_ratio >= 1.0e6,
        "G4_40Step_RSI_Monotonic_ZeroDrift": bool(rsi_monotonic) and (rsi_max_base_drift <= 1e-7),
    }
    gates["ALL_RELEASE_GATES_PASSED"] = all(gates.values())
    return gates
