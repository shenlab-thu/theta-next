import hashlib
import torch

class OGETRLController:
    # Orthogonal Generator-Evaluator Trust-Region Loop with atomic rollback.

    def __init__(self, u_base: torch.Tensor, init_delta: float = 0.65,
                 min_gain: float = 1e-4, base_tol: float = 1e-7):
        self.u_base = u_base.float()
        self.delta = init_delta
        self.min_gain = min_gain
        self.base_tol = base_tol
        self.commit_chain: list[str] = ["GENESIS_BASE_ANCHOR"]

    @torch.no_grad()
    def propose_and_verify(self, z_cur: torch.Tensor, raw_step: torch.Tensor,
                           readonly_verifier_fn, max_latent_norm: float = 12.0):
        z_f = z_cur.float()
        step_null = raw_step.float() - self.u_base @ (self.u_base.T @ raw_step.float())
        sn = float(torch.linalg.vector_norm(step_null))
        if sn > self.delta:
            step_null = step_null * (self.delta / sn)
        z_cand = z_f + 0.45 * step_null

        gate_spectral = float(torch.linalg.vector_norm(z_cand)) <= max_latent_norm
        base_leak = float(torch.linalg.vector_norm(self.u_base.T @ (z_cand - z_f)))
        gate_base = base_leak <= self.base_tol

        cur_loss = float(readonly_verifier_fn(z_f))
        cand_loss = float(readonly_verifier_fn(z_cand)) if (gate_spectral and gate_base) else float("inf")
        gate_lyapunov = cand_loss <= (cur_loss - self.min_gain)

        if gate_spectral and gate_base and gate_lyapunov:
            digest = hashlib.sha256(z_cand.cpu().numpy().tobytes()).hexdigest()[:16]
            self.commit_chain.append(f"{self.commit_chain[-1][-8:]}->{digest}")
            self.delta = min(1.25, self.delta * 1.08)
            return z_cand.to(z_cur.dtype), True, cand_loss
        self.delta = max(0.05, self.delta * 0.78)
        return z_cur, False, cur_loss
