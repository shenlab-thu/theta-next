import math
import torch
import torch.nn.functional as F

class HypersphericalFlowMatcher:
    # Geodesic Conditional Flow Matching on product hypersphere (R * S^{d_z - 1})^M.

    def __init__(self, d_latent: int = 128):
        self.d_latent = d_latent
        self.radius = math.sqrt(d_latent)

    def slerp_batch(self, z0: torch.Tensor, z1: torch.Tensor, t: torch.Tensor):
        u0 = F.normalize(z0.float(), p=2, dim=-1)
        u1 = F.normalize(z1.float(), p=2, dim=-1)
        dot = (u0 * u1).sum(dim=-1, keepdim=True).clamp(-0.999995, 0.999995)
        omega = torch.acos(dot)
        sin_o = torch.sin(omega).clamp_min(1e-6)
        w0 = torch.sin((1.0 - t) * omega) / sin_o
        w1 = torch.sin(t * omega) / sin_o
        zt = self.radius * F.normalize(w0 * u0 + w1 * u1, p=2, dim=-1)
        ut = zt / self.radius
        proj_u1 = u1 - (u1 * ut).sum(dim=-1, keepdim=True) * ut
        vel_target = self.radius * (omega / proj_u1.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * proj_u1
        return zt.to(z0.dtype), vel_target.to(z0.dtype)

    @torch.no_grad()
    def sample_midpoint_rk2(self, z0: torch.Tensor, net_vel_fn, cond: torch.Tensor, steps: int = 8):
        dt = 1.0 / steps
        z = (self.radius * F.normalize(z0.float(), p=2, dim=-1))
        for s in range(steps):
            t_cur = s * dt
            k1 = self._project_tangent(z, net_vel_fn(z, t_cur, cond))
            z_mid = self._exp_map(z, 0.5 * dt * k1)
            k2_raw = net_vel_fn(z_mid, t_cur + 0.5 * dt, cond)
            k2 = self._project_tangent(z, k2_raw)
            z = self._exp_map(z, dt * k2)
        return z.to(z0.dtype)

    def _project_tangent(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        u = z / self.radius
        return v - (v * u).sum(dim=-1, keepdim=True) * u

    def _exp_map(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        vn = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
        ang = vn / self.radius
        return torch.cos(ang) * z + torch.sin(ang) * self.radius * (v / vn)
