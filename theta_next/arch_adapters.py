import math
import torch
from scipy.optimize import linear_sum_assignment

class ModernLLMArchitectureCanonicalizer:
    # Exact gauge canonicalizers for RoPE 2D planes, Pre-RMSNorm, MLA, and GQA Wreath-Product.

    @staticmethod
    @torch.no_grad()
    def fold_pre_rmsnorm(gamma: torch.Tensor, downstream_linears: list[torch.Tensor]):
        g = gamma.float()
        return [(w.float() * g[None, :]).to(w.dtype) for w in downstream_linears]

    @staticmethod
    @torch.no_grad()
    def balance_rope_qk_planes(w_q: torch.Tensor, w_k: torch.Tensor,
                               layout: str = "rotate_half", eps: float = 1e-12):
        # Balance 2D frequency planes (R+ x SO(2) commutant) without breaking RoPE phases!
        wq, wk = w_q.float().clone(), w_k.float().clone()
        d_k = wq.shape[0]
        half = d_k // 2
        for b in range(half):
            idx = [b, b + half] if layout == "rotate_half" else [2 * b, 2 * b + 1]
            nq = torch.linalg.matrix_norm(wq[idx, :], ord="fro").clamp_min(eps)
            nk = torch.linalg.matrix_norm(wk[idx, :], ord="fro").clamp_min(eps)
            sc = torch.sqrt(nk / nq)
            wq[idx, :] *= sc
            wk[idx, :] /= sc
        return wq.to(w_q.dtype), wk.to(w_k.dtype)

    @staticmethod
    @torch.no_grad()
    def align_gqa_wreath(wq_ref, wk_ref, wv_ref, wq, wk, wv, wo, n_kv: int):
        # Wreath-product S_g \wr S_{n_kv} head alignment preserving KV-sharing topology.
        n_q, d_hd, d_m = wq.shape
        g = n_q // n_kv
        kv_cost = torch.zeros((n_kv, n_kv))
        for i in range(n_kv):
            for j in range(n_kv):
                kv_cost[i, j] = -(torch.sum(wk_ref[i].float() * wk[j].float()) +
                                  torch.sum(wv_ref[i].float() * wv[j].float()))
        _, kv_col = linear_sum_assignment(kv_cost.numpy())
        q_perm = []
        for i_ref, j_cand in enumerate(kv_col):
            sub_ref = wq_ref[i_ref * g : (i_ref + 1) * g].float().view(g, -1)
            sub_cnd = wq[j_cand * g : (j_cand + 1) * g].float().view(g, -1)
            _, sub_col = linear_sum_assignment(-(sub_ref @ sub_cnd.T).numpy())
            for sc in sub_col:
                q_perm.append(int(j_cand * g + sc))
        kv_idx = torch.as_tensor(kv_col, device=wk.device, dtype=torch.long)
        q_idx = torch.as_tensor(q_perm, device=wq.device, dtype=torch.long)
        return wq[q_idx], wk[kv_idx], wv[kv_idx], wo[:, q_idx, :]
