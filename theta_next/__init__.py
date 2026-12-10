"""
Theta-Next: Next-Generation Weight Space Foundation Model Reference Package.
Provides zero-dependency NumPy/SciPy operators (`theta_next.numpy_ops`) out of the box,
and automatically exports PyTorch GPU/CPU Tensor modules whenever `torch` is installed.
"""

__version__ = "1.0.0"

from theta_next.numpy_ops import (
    SpectralTransportCanonicalizerNP,
    TNXTSpectralShardCodecNP,
    BINLSSurgicalEditorNP,
    MarchenkoPasturSanitizerNP,
    run_thetabench_next_gate,
    run_theta_next_ci_selfcheck,
)

__all__ = [
    "SpectralTransportCanonicalizerNP",
    "TNXTSpectralShardCodecNP",
    "BINLSSurgicalEditorNP",
    "MarchenkoPasturSanitizerNP",
    "run_thetabench_next_gate",
    "run_theta_next_ci_selfcheck",
    "HAS_TORCH",
]

try:
    import torch as _torch  # noqa: F401
    HAS_TORCH = True
    from theta_next.canonicalize import SpectralTransportCanonicalizer
    from theta_next.arch_adapters import ModernLLMArchitectureCanonicalizer
    from theta_next.tokenizer import BaseDeltaSpectralTokenizer, TNXTSpectralShardWriter
    from theta_next.backbone import HypersphericalBottleneck, GlobalResidualBusAttention
    from theta_next.surgery_stream import BINLSSurgicalEditor
    from theta_next.kcfm_loss import KroneckerCurvatureLoss
    from theta_next.rfm_flow import HypersphericalFlowMatcher
    from theta_next.oge_trl_daemon import OGETRLController

    __all__.extend([
        "SpectralTransportCanonicalizer",
        "ModernLLMArchitectureCanonicalizer",
        "BaseDeltaSpectralTokenizer",
        "TNXTSpectralShardWriter",
        "HypersphericalBottleneck",
        "GlobalResidualBusAttention",
        "BINLSSurgicalEditor",
        "KroneckerCurvatureLoss",
        "HypersphericalFlowMatcher",
        "OGETRLController",
    ])
except ImportError:
    HAS_TORCH = False
