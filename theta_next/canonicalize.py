import math
import torch
from scipy.optimize import linear_sum_assignment

class SpectralTransportCanonicalizer:
    # Zero-data gauge canonicalizer for Transformer & LoRA checkpoints.

    @staticmethod
    @torch.no_grad()
    def balance_swiglu(w_gate: torch.Tensor, w_up: torch.Tensor,
                       w_down: torch.Tensor, eps: float = 1e-12):
        # Balance linear bilinear pair: (diag(a) @ w_up) and (w_down @ diag(1/a))
        row_norm = torch.linalg.vector_norm(w_up.float(), dim=1).clamp_min(eps)
        col_norm = torch.linalg.vector_norm(w_down.float(), dim=0).clamp_min(eps)
        alpha = torch.sqrt(col_norm / row_norm)
        w_up_c = (w_up.float() * alpha[:, None]).to(w_up.dtype)
        w_down_c = (w_down.float() / alpha[None, :]).to(w_down.dtype)
        return w_gate, w_up_c, w_down_c

    @staticmethod
    @torch.no_grad()
    def canonicalize_lora(B: torch.Tensor, A: torch.Tensor):
        # Resolve GL(r) gauge ambiguity BA = (BG)(G^{-1}A) via economic QR + sign-anchored SVD
        Qb, Rb = torch.linalg.qr(B.float(), mode="reduced")
        Qa, Ra = torch.linalg.qr(A.float().T, mode="reduced")
        Uc, S, Vtc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        U, V = Qb @ Uc, Qa @ Vtc.T
        pivots = torch.argmax(U.abs(), dim=0)
        signs = torch.where(U[pivots, torch.arange(U.shape[1], device=U.device)] < 0, -1.0, 1.0)
        U, V = U * signs[None, :], V * signs[None, :]
        sqS = torch.sqrt(S.clamp_min(0.0))
        return (U * sqS[None, :]).to(B.dtype), (V * sqS[None, :]).T.to(A.dtype), S

    @staticmethod
    @torch.no_grad()
    def align_ffn_to_anchor(w_up_ref: torch.Tensor, w_down_ref: torch.Tensor,
                            w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
        cost = (w_up_ref.float() @ w_up.float().T) + (w_down_ref.float().T @ w_down.float())
        _, col_ind = linear_sum_assignment((-cost).cpu().numpy())
        idx = torch.as_tensor(col_ind, device=w_up.device, dtype=torch.long)
        return w_gate[idx, :], w_up[idx, :], w_down[:, idx]
