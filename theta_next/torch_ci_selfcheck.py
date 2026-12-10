import struct
import math
import torch
from theta_next.canonicalize import SpectralTransportCanonicalizer
from theta_next.surgery_stream import BINLSSurgicalEditor

def run_theta_next_ci_selfcheck(device: str = "cpu") -> dict:
    # Production CI 4-orthogonality regression suite executed on every commit.
    torch.manual_seed(20261208)
    d_out, d_in, r = 64, 48, 8

    # 1. Binary .tnxt 36-byte header alignment check
    hdr_size = struct.calcsize("<8sIIIII8s")
    assert hdr_size == 36, f"Expected 36-byte header, got {hdr_size}"

    # 2. Gauge canonicalization exact forward & factor invariance check
    B = torch.randn(d_out, r, device=device, dtype=torch.float64)
    A = torch.randn(r, d_in, device=device, dtype=torch.float64)
    G = torch.randn(r, r, device=device, dtype=torch.float64) + 2.0 * torch.eye(r, device=device, dtype=torch.float64)
    B1, A1, _ = SpectralTransportCanonicalizer.canonicalize_lora(B, A)
    B2, A2, _ = SpectralTransportCanonicalizer.canonicalize_lora(B @ G, torch.linalg.solve(G, A))
    gauge_err = float(torch.linalg.matrix_norm(B1 - B2) + torch.linalg.matrix_norm(A1 - A2))
    assert gauge_err < 1e-4  # FP32 QR+SVD gauge tolerance

    # 3. Hyperspherical BINLS zero-leakage & constant-radius manifold check
    R = math.sqrt(128)
    q_orth, _ = torch.linalg.qr(torch.randn(128, 26, device=device, dtype=torch.float64))
    z0 = R * q_orth[:, 0]
    u_base = q_orth[:, 1:25]
    grad = torch.randn(128, device=device, dtype=torch.float64)
    editor = BINLSSurgicalEditor(radius=R)
    z_new = editor.geodesic_null_step(z0.float(), grad.float(), u_base.float(), lr=0.25)
    rad_err = abs(float(torch.linalg.vector_norm(z_new)) - R)
    base_leak = float(torch.linalg.vector_norm(u_base.float().T @ (z_new - z0.float())))
    assert rad_err < 1e-5 and base_leak < 1e-6

    return {"header_bytes": hdr_size, "gauge_err": gauge_err,
            "radius_drift": rad_err, "base_leak": base_leak, "status": "ALL_CI_GATES_PASS"}
