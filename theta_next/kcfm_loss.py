import torch
import torch.nn as nn

class KroneckerCurvatureLoss(nn.Module):
    # Curvature-aware functional reconstruction objective replacing isotropic Batch-MSE.

    def __init__(self, damping: float = 1e-3):
        super().__init__()
        self.damping = damping

    def forward(self, w_true: torch.Tensor, w_pred: torch.Tensor,
                g_half: torch.Tensor | None = None,
                a_half: torch.Tensor | None = None) -> torch.Tensor:
        diff = (w_true - w_pred).float()
        if g_half is not None and a_half is not None:
            whitened = g_half.float() @ diff @ a_half.float()
            return torch.mean(whitened * whitened)
        col_rms = torch.sqrt(torch.mean(w_true.float() ** 2, dim=0, keepdim=True)).clamp_min(1e-6)
        scaled = diff / col_rms
        return torch.mean(scaled * scaled)

    @staticmethod
    @torch.no_grad()
    def build_damped_sqrt_factor(cov: torch.Tensor, rel_damping: float = 1e-3) -> torch.Tensor:
        d = cov.shape[0]
        ridge = rel_damping * (torch.trace(cov.float()) / max(1, d))
        sym = 0.5 * (cov.float() + cov.float().T) + ridge * torch.eye(d, device=cov.device)
        eigvals, eigvecs = torch.linalg.eigh(sym)
        sq = torch.sqrt(eigvals.clamp_min(1e-8))
        return (eigvecs * sq[None, :]) @ eigvecs.T
