import math
import torch
import torch.nn.functional as F

class BINLSSurgicalEditor:
    # Base-Invariant Null-Space Latent Surgery with 2nd-order manifold retraction.

    def __init__(self, radius: float = math.sqrt(128)):
        self.radius = radius

    @torch.no_grad()
    def geodesic_null_step(self, z: torch.Tensor, grad_z: torch.Tensor,
                           u_base_z: torch.Tensor, lr: float = 0.25) -> torch.Tensor:
        # Project out both radial normal u = z/R and protected base competency basis U_base
        u_rad = F.normalize(z, p=2, dim=-1).unsqueeze(-1)
        u_aug = torch.cat([u_rad, u_base_z], dim=-1)
        q_aug, _ = torch.linalg.qr(u_aug, mode="reduced")
        proj = torch.matmul(q_aug, torch.matmul(q_aug.transpose(-1, -2), grad_z.unsqueeze(-1))).squeeze(-1)
        g_null = grad_z - proj
        v = -(lr * (self.radius ** 2)) * g_null
        v_norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
        theta = v_norm / self.radius
        return torch.cos(theta) * z + torch.sin(theta) * self.radius * (v / v_norm)
