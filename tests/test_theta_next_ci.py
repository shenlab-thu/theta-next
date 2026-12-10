import math
import unittest
import numpy as np

from theta_next import (
    HAS_TORCH,
    SpectralTransportCanonicalizerNP,
    TNXTSpectralShardCodecNP,
    BINLSSurgicalEditorNP,
    MarchenkoPasturSanitizerNP,
    run_thetabench_next_gate,
    run_theta_next_ci_selfcheck,
)


class TestThetaNextCoreOperators(unittest.TestCase):
    def test_ci_selfcheck_gate(self):
        res = run_theta_next_ci_selfcheck()
        self.assertEqual(res["status"], "ALL_CI_GATES_PASS")
        self.assertEqual(res["tnxt_header_bytes"], 36)
        self.assertLess(res["lora_gl_gauge_err"], 1e-10)

    def test_swiglu_rope_and_ffn_stc_canonicalization(self):
        rng = np.random.default_rng(42)
        d_ff, d_m = 32, 24
        wg = rng.standard_normal((d_ff, d_m))
        wu = rng.standard_normal((d_ff, d_m))
        wd = rng.standard_normal((d_m, d_ff))
        scales = np.exp(rng.standard_normal(d_ff))
        _, wu_c, wd_c = SpectralTransportCanonicalizerNP.balance_swiglu(
            wg, wu * scales[:, None], wd / scales[None, :]
        )
        self.assertTrue(np.allclose(np.linalg.norm(wu_c, axis=1), np.linalg.norm(wd_c, axis=0), atol=1e-10))

        perm = rng.permutation(d_ff)
        _, wu_a, wd_a = SpectralTransportCanonicalizerNP.align_ffn_to_anchor(
            wu_c, wd_c, wg[perm, :], wu_c[perm, :], wd_c[:, perm]
        )
        self.assertTrue(np.allclose(wu_a, wu_c, atol=1e-10))
        self.assertTrue(np.allclose(wd_a, wd_c, atol=1e-10))

        wq = rng.standard_normal((16, 24))
        wk = rng.standard_normal((16, 24))
        wq_b, wk_b = SpectralTransportCanonicalizerNP.balance_rope_qk_planes(wq * 5.0, wk / 5.0)
        self.assertTrue(np.allclose(wq_b.T @ wk_b, wq.T @ wk, atol=1e-10))

    def test_tnxt_36byte_header_and_mp_backdoor_sanitizer(self):
        rng = np.random.default_rng(11)
        tokens = rng.standard_normal((18, 64)).astype(np.float32)
        blob = TNXTSpectralShardCodecNP.pack_tensor_record(0, 1, tokens)
        self.assertEqual(blob[:8], b"TNXT2026")
        self.assertGreater(len(blob), 36)

        # Implant localized rank-1 Trojan spike atop clean Gaussian fine-tuning delta
        clean_delta = 0.02 * rng.standard_normal((96, 96))
        trig = np.zeros(96); trig[7] = 1.0
        target = np.zeros(96); target[12] = 1.0
        poisoned = clean_delta + 2.8 * np.outer(target, trig)
        sanitized, report = MarchenkoPasturSanitizerNP.sanitize_delta(poisoned)
        self.assertTrue(report["trojan_flagged"])
        self.assertLess(np.linalg.norm(sanitized @ trig), 0.15 * np.linalg.norm(poisoned @ trig))

    def test_thetabench_release_gate(self):
        gates = run_thetabench_next_gate(0.0042, 0.9942, 4.4254e8, True, 4.12e-8)
        self.assertTrue(gates["ALL_RELEASE_GATES_PASSED"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch optional GPU/Tensor tests run automatically when torch is installed")
    def test_pytorch_tensor_modules(self):
        from theta_next.torch_ci_selfcheck import run_theta_next_ci_selfcheck as torch_check
        res = torch_check()
        self.assertEqual(res["status"], "ALL_CI_GATES_PASS")


if __name__ == "__main__":
    unittest.main()
