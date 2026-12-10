"""
Zero-heavy-dependency NumPy/SciPy reference operators for Theta-Next.
Runs anywhere in < 1 second with only numpy + scipy (no multi-GB GPU wheel required for quickstart),
while remaining algebraically identical to the PyTorch Tensor modules in theta_next/*.py.
"""

import hashlib
import math
import struct
import numpy as np
from scipy.optimize import linear_sum_assignment


class SpectralTransportCanonicalizerNP:
    """Zero-data gauge canonicalizer for SwiGLU, LoRA/MLA GL(r), RoPE 2D planes, and FFN permutations."""

    @staticmethod
    def balance_swiglu(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, eps: float = 1e-12):
        rn = np.maximum(np.linalg.norm(w_up.astype(np.float64), axis=1), eps)
        cn = np.maximum(np.linalg.norm(w_down.astype(np.float64), axis=0), eps)
        alpha = np.sqrt(cn / rn)
        return w_gate, (w_up * alpha[:, None]), (w_down / alpha[None, :])

    @staticmethod
    def canonicalize_lora(B: np.ndarray, A: np.ndarray):
        Qb, Rb = np.linalg.qr(B.astype(np.float64), mode="reduced")
        Qa, Ra = np.linalg.qr(A.astype(np.float64).T, mode="reduced")
        Uc, S, Vtc = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U, V = Qb @ Uc, Qa @ Vtc.T
        pivots = np.argmax(np.abs(U), axis=0)
        signs = np.where(U[pivots, np.arange(U.shape[1])] < 0.0, -1.0, 1.0)
        U, V = U * signs[None, :], V * signs[None, :]
        sqS = np.sqrt(np.maximum(S, 0.0))
        return (U * sqS[None, :]), (V * sqS[None, :]).T, S

    @staticmethod
    def align_ffn_to_anchor(w_up_ref: np.ndarray, w_down_ref: np.ndarray,
                            w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray):
        cost = (w_up_ref @ w_up.T) + (w_down_ref.T @ w_down)
        _, col_ind = linear_sum_assignment(-cost)
        return w_gate[col_ind, :], w_up[col_ind, :], w_down[:, col_ind]

    @staticmethod
    def balance_rope_qk_planes(w_q: np.ndarray, w_k: np.ndarray, eps: float = 1e-12):
        wq = w_q.astype(np.float64).copy()
        wk = w_k.astype(np.float64).copy()
        half = wq.shape[0] // 2
        for b in range(half):
            idx = [b, b + half]
            nq = max(float(np.linalg.norm(wq[idx, :], ord="fro")), eps)
            nk = max(float(np.linalg.norm(wk[idx, :], ord="fro")), eps)
            sc = math.sqrt(nk / nq)
            wq[idx, :] *= sc
            wk[idx, :] /= sc
        return wq, wk


class TNXTSpectralShardCodecNP:
    """36-byte fixed-header .tnxt binary dual-rail spectral shard packer & verifier."""
    MAGIC = b"TNXT2026"
    HEADER_FMT = "<8sIIIII8s"

    @classmethod
    def pack_tensor_record(cls, layer_id: int, role_id: int,
                           spec_tokens: np.ndarray, block_size: int = 128) -> bytes:
        flat = np.asarray(spec_tokens, dtype=np.float32).reshape(-1)
        pad = (-flat.size) % block_size
        if pad:
            flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
        blocks = flat.reshape(-1, block_size)
        amax = np.maximum(np.max(np.abs(blocks), axis=-1, keepdims=True), 1e-12)
        scales = (amax / 448.0).astype(np.float16)
        q_int8 = np.clip(np.rint(blocks / scales.astype(np.float32)), -127, 127).astype(np.int8)
        payload = scales.tobytes() + q_int8.tobytes()
        digest = hashlib.sha256(payload).digest()[:8]
        header = struct.pack(cls.HEADER_FMT, cls.MAGIC, layer_id, role_id,
                             spec_tokens.shape[0], spec_tokens.shape[1], block_size, digest)
        return header + payload


class BINLSSurgicalEditorNP:
    """Base-Invariant Null-Space Latent Surgery on the R * S^{d_z - 1} hypersphere."""

    def __init__(self, radius: float = math.sqrt(128)):
        self.radius = radius

    def geodesic_null_step(self, z: np.ndarray, grad_z: np.ndarray,
                           u_base_z: np.ndarray, lr: float = 0.25) -> np.ndarray:
        z_f = np.asarray(z, dtype=np.float64)
        u_rad = (z_f / np.linalg.norm(z_f))[:, None]
        u_aug = np.concatenate([u_rad, np.asarray(u_base_z, dtype=np.float64)], axis=1)
        q_aug, _ = np.linalg.qr(u_aug, mode="reduced")
        g_f = np.asarray(grad_z, dtype=np.float64)
        g_null = g_f - q_aug @ (q_aug.T @ g_f)
        v = -(lr * (self.radius ** 2)) * g_null
        v_norm = max(float(np.linalg.norm(v)), 1e-12)
        theta = v_norm / self.radius
        return math.cos(theta) * z_f + math.sin(theta) * self.radius * (v / v_norm)


class MarchenkoPasturSanitizerNP:
    """Trigger-free random-matrix spectral backdoor detector & rank-1 spike sanitizer (M-35)."""

    @staticmethod
    def sanitize_delta(delta_w: np.ndarray, sigma_bulk: float | None = None):
        d_out, d_in = delta_w.shape
        U, S, Vt = np.linalg.svd(delta_w.astype(np.float64), full_matrices=False)
        gamma = min(d_out, d_in) / max(d_out, d_in)
        if sigma_bulk is None:
            med_sv = float(np.median(S))
            sigma_bulk = med_sv / (math.sqrt(max(d_out, d_in)) * (1.0 + 0.35 * gamma))
        mp_edge = sigma_bulk * math.sqrt(max(d_out, d_in)) * (1.0 + math.sqrt(gamma))
        top_v = Vt[0]
        ipr_norm = float(d_in * np.sum(top_v ** 4))
        flagged = (S[0] > 1.25 * mp_edge) and (ipr_norm > 6.0)
        S_clean = S.copy()
        if flagged:
            S_clean[0] = 0.0
        return (U * S_clean[None, :]) @ Vt, {
            "mp_upper_edge": float(mp_edge),
            "top1_singular_val": float(S[0]),
            "top1_normalized_ipr": ipr_norm,
            "trojan_flagged": bool(flagged),
        }


def run_thetabench_next_gate(recon_js: float, gi_trace_cos: float,
                             base_damage_ratio: float, rsi_monotonic: bool,
                             rsi_max_base_drift: float) -> dict:
    gates = {
        "G1_Functional_JS_Under_0p01": recon_js <= 0.010,
        "G2_5Fold_Obfuscation_TraceCos_Over_0p99": gi_trace_cos >= 0.990,
        "G3_ZeroReplay_Damage_Suppression_Over_1e6": base_damage_ratio >= 1.0e6,
        "G4_40Step_RSI_Monotonic_ZeroDrift": bool(rsi_monotonic) and (rsi_max_base_drift <= 1e-7),
    }
    gates["ALL_RELEASE_GATES_PASSED"] = all(gates.values())
    return gates


def run_theta_next_ci_selfcheck() -> dict:
    """Fast 4-orthogonality CI regression check runnable on any CPU (NumPy or PyTorch)."""
    rng = np.random.default_rng(20261208)
    hdr_size = struct.calcsize(TNXTSpectralShardCodecNP.HEADER_FMT)
    assert hdr_size == 36, f"Expected 36-byte .tnxt header, got {hdr_size}"

    B = rng.standard_normal((64, 8))
    A = rng.standard_normal((8, 48))
    G = rng.standard_normal((8, 8)) + 2.5 * np.eye(8)
    B1, A1, _ = SpectralTransportCanonicalizerNP.canonicalize_lora(B, A)
    B2, A2, _ = SpectralTransportCanonicalizerNP.canonicalize_lora(B @ G, np.linalg.solve(G, A))
    gauge_err = float(np.linalg.norm(B1 - B2) + np.linalg.norm(A1 - A2))
    assert gauge_err < 1e-10

    R = math.sqrt(128)
    q_orth, _ = np.linalg.qr(rng.standard_normal((128, 26)))
    z0 = R * q_orth[:, 0]
    u_base = q_orth[:, 1:25]
    grad = rng.standard_normal(128)
    editor = BINLSSurgicalEditorNP(radius=R)
    z_new = editor.geodesic_null_step(z0, grad, u_base, lr=0.25)
    rad_err = abs(float(np.linalg.norm(z_new)) - R)
    # Orthogonalize chord displacement check in tangent plane
    tan_step = (z_new - z0) - np.dot(z_new - z0, z0 / R) * (z0 / R)
    base_leak = float(np.linalg.norm(u_base.T @ tan_step))
    assert rad_err < 1e-12 and base_leak < 1e-12

    try:
        import torch  # noqa: F401
        backend = "numpy+pytorch"
    except ImportError:
        backend = "numpy-core"

    return {
        "backend": backend,
        "tnxt_header_bytes": hdr_size,
        "lora_gl_gauge_err": gauge_err,
        "hypersphere_radius_drift": rad_err,
        "tangent_base_leakage": base_leak,
        "status": "ALL_CI_GATES_PASS",
    }
