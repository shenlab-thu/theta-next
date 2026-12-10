import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class HypersphericalBottleneck(nn.Module):
    # Native R * S^{d_z - 1} latent manifold projection eliminating post-hoc shell hacks.

    def __init__(self, d_model: int = 2560, d_latent: int = 128):
        super().__init__()
        self.d_latent = d_latent
        self.radius = math.sqrt(d_latent)
        self.to_mu = nn.Linear(d_model, d_latent, bias=False)
        self.to_kappa = nn.Linear(d_model, 1)
        self.from_latent = nn.Linear(d_latent, d_model, bias=False)

    def encode(self, h: torch.Tensor, sample_vmf: bool = True) -> torch.Tensor:
        mu_dir = F.normalize(self.to_mu(h), p=2, dim=-1)
        if self.training and sample_vmf:
            kappa = F.softplus(self.to_kappa(h)) + 16.0
            eps = torch.randn_like(mu_dir)
            eps_tan = eps - (eps * mu_dir).sum(dim=-1, keepdim=True) * mu_dir
            z_dir = F.normalize(mu_dir + eps_tan / torch.sqrt(kappa), p=2, dim=-1)
            return self.radius * z_dir
        return self.radius * mu_dir

    def decode_proj(self, z: torch.Tensor) -> torch.Tensor:
        z_on_shell = self.radius * F.normalize(z, p=2, dim=-1)
        return self.from_latent(z_on_shell / self.radius)

class GlobalResidualBusAttention(nn.Module):
    # Tier-3 cross-layer circuit coupling over compact L * B summary tokens (< 50 MB VRAM).

    def __init__(self, d_model: int = 2560, n_heads: int = 20):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, layer_tokens: list[torch.Tensor], n_bus: int = 8) -> list[torch.Tensor]:
        bus_slices = [t[:, :n_bus, :] for t in layer_tokens]
        global_bus = torch.cat(bus_slices, dim=1)
        normed = self.norm(global_bus)
        coupled, _ = self.attn(normed, normed, normed, need_weights=False)
        updated_bus = global_bus + torch.tanh(self.gate) * coupled
        chunks = torch.split(updated_bus, n_bus, dim=1)
        return [torch.cat([c, t[:, n_bus:, :]], dim=1) for c, t in zip(chunks, layer_tokens)]
