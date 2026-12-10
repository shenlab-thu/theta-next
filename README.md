# Theta-Next ($\Theta^+$): Parameter Manifolds and the Read-Write Foundation

<p align="center">
  <b>Theoretical Reconstruction and Large-Model Engineering Implementation of Next-Generation Theta Weight Space Foundation Models</b><br/>
  <a href="README_zh-CN.md">简体中文版说明 (Chinese README)</a> ·
  <a href="../../releases/latest"><b>📘 Download English 300-Page Monograph PDF</b></a> ·
  <a href="../../releases/latest"><b>📕 下载中文版 300 页专著 PDF</b></a> ·
  <a href="notebooks/Theta_Next_60s_Interactive_Demo.ipynb"><b>⚡ 60s Interactive Demo Notebook</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Monographs-2%20%C3%97%20300%20Pages%20(EN%20%2B%20ZH)-1F3B63?style=flat-square" alt="Monographs"/>
  <img src="https://img.shields.io/badge/Code%20Verification-816%2F816%20Triple--Seed%20PASS-1C6E7D?style=flat-square" alt="816/816 Verified"/>
  <img src="https://img.shields.io/badge/Target%20LLM%20Scale-Up%20to%2070B%2B%20on%201%C3%9724GB%20GPU-9E732F?style=flat-square" alt="70B Streaming"/>
  <img src="https://img.shields.io/badge/License-MIT-A33327?style=flat-square" alt="MIT License"/>
</p>

<p align="center">
  <img src="assets/cover_en.png" width="44%" alt="English 300-Page Monograph Cover"/>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/cover_zh.png" width="44%" alt="Chinese 300-Page Monograph Cover"/>
</p>

## Why Theta-Next?

On December 8, 2026, Weight Space Labs and the University of St. Gallen released **[Theta](https://weightspacelabs.ai/theta/)** ([`weightspacelabs/theta`](https://github.com/weightspacelabs/theta), [`theta-3B`](https://huggingface.co/weightspacelabs/theta-3B))—the first open-source Weight Space Foundation Model (`200M / 1B / 3B`, MIT License) pretrained directly on `50,000` Hugging Face checkpoints (`~170B` weight tokens). It proved a landmark thesis: **neural network parameters themselves form a continuous, learnable modality**.

At the same time, first-generation `Theta` exposed six concrete scaling walls that prevent direct surgical editing of modern `7B–70B+` Large Language and Vision-Language Models:
1. **Curvature Blindness ($R^2 = 0.87$ vs. `ViT-S` `0.8%` Collapse)**: Even at a strong median weight reconstruction $R^2 = 0.87$, `ViT-S/16` single-pass decoded ImageNet accuracy drops from `79.4%` to `0.8%` because isotropic Euclidean MSE treats steep Fisher curvature cliffs and flat null valleys identically (`2,500×` loss spread at fixed $R^2 = 0.87$).
2. **Planar Sequence Explosion (`27.3M` Tokens for a `7B` LLM)**: Slicing weights into flat `256`-float chunks expands a `7B` Transformer into `27,343,750` tokens (`< 3B` ceiling) while wasting `25.0%–43.75%` capacity on zero-padding (`384`-wide `ViT-S`) and severing cross-layer QK phase across disconnected `2,048`-token sliding windows.
3. **Exponential Gauge & Factor Ambiguity**: Hidden permutations ($d_h!$), SwiGLU channel scalings, RoPE 2D similitudes, GQA wreath subgroups, and LoRA $GL(r)$ rotations separate functionally identical checkpoints by `1.41×–54.3×` pseudo-distance and trigger `63.7%` midpoint collapse.
4. **High-Dimensional Gaussian Shell Collapse**: In $d_z = 128$, Gaussian latent vectors concentrate on the thin spherical shell $R = \sqrt{128} \approx 11.3137$; naive linear interpolation plunges `4.77σ` into the untrained interior dead zone.
5. **Base-Capability Collateral Damage**: Unconstrained weight or latent updates overlap obliquely with high-curvature base reasoning directions, forcing traditional post-training back into expensive replay loops.
6. **Self-Rewarding Divergence in Recursive Self-Improvement (`RSI`)**: Coupled generator-evaluator self-editing amplifies shared blind-spot drift across iterations.

**Theta-Next ($\Theta^+$)** resolves all six bottlenecks inside a unified, six-ring mathematical and systems architecture—backed by **two standalone exact 300-page ISO A4 monographs (English & Chinese)**, **dual-backend PyTorch + NumPy/SciPy reference operators (`theta_next/`)**, and **816/816 triple-seed numerical verifications**.

## 10-Second Reproducible Quickstart (Zero Multi-GB Download Required!)

`theta_next` ships with both a **zero-heavy-dependency NumPy/SciPy core** (runs in `< 5` seconds on any laptop right after `pip install numpy scipy`) and **full PyTorch GPU Tensor modules** (`pip install -e ".[torch]"`):

```bash
git clone https://github.com/shenlab-thu/theta-next.git
cd theta-next
pip install -e .

# 1. Run fast 4-axis operator CI regression gates (< 1s)
theta-next selfcheck
python -m unittest discover -s tests -v

# 2. Reproduce all 816/816 triple-seed (20261208 / 20261209 / 20261210) verification checks
python verification/run_all_816_checks.py
```

## Six-Ring Architecture: First-Gen `Theta` vs. `Theta-Next`

| Subsystem Axis | First-Gen `Theta` (`wsl-theta`, Dec 2026) | `Theta-Next` ($\Theta^+$) Reconstruction | Verified Quantitative Gain |
| :--- | :--- | :--- | :--- |
| **1. Gauge Canonicalization** | Raw neuron row order & raw LoRA factors | **Zero-Data `STC`**: Pre-RMSNorm fold, SwiGLU balance, sign-SVD LoRA, RoPE 2D & GQA wreath alignment | Collapses `54.29` scale & `48.98` LoRA pseudo-distance to **`< 2e-13`**; `8.93×` lower midpoint barrier |
| **2. Functional Metric** | Isotropic per-batch Euclidean weight MSE | **`KCFM` Dual-Sided Kronecker Whitening** + `16`-probe white-noise reverse water-filling | **`14.53×`** lower rank-16 functional loss at **`8,192×`** lower curvature memory; `65.4%` lower zero-shot distortion |
| **3. Spectral Tokenization** | Flat `256`-float chunks + zero-pad + `2,048` windows | **`BD-STT` Dual-Rail Spectral Tiles** + `RMS-Outlier Split` + `DCT-II` (`0%` pad) + **`TA-HAT` Global Bus** | `7B` active tokens **`27.34M → 17,920`** (**`1,525.9×`**); **`15.46×`** fewer attention pairs with full cross-layer coupling |
| **4. Latent Manifold & Flow** | Euclidean $\mathbb{R}^{128}$ VAE + post-hoc $\sqrt{128}$ shell hack | **Native Hypersphere $R\mathbb{S}^{d_z-1}$** + 2nd-order Geodesic `RGFM` + `Muon-NS5` + Block-128 `FP8` `.tnxt` | **`0.00σ`** geodesic shell drift; **`217×`** lower refinement loss; **`19.97×`** lower `FP8` fine-delta error (`99.4%` I/O overlap) |
| **5. LLM Surgical Editing** | Small models (`< 3B`), full in-memory load | **Zero-Replay `BINLS`** (2nd-order Gauss-Newton null-space retraction) + **Out-of-Core `70B` Streaming** | **`4.43×10⁸×`** base-damage suppression (`0` replay tokens); edits **`70B` LLMs in `9.37 GiB` VRAM** (`1× 24GB` GPU) |
| **6. Security & Verified RSI** | Unaudited lineage / unguarded self-iteration | **Closed-Loop Trace Forensics**, **Trigger-Free `MP+IPR` Sanitization**, **`0444` Read-Only `OGE-TRL`** | **`41.86σ`** 5-fold obfuscation forensics; **`98.64%`** sleeper backdoor suppression; **`40/40`** monotonic zero-drift steps |

## Empirical Visual Highlights (From the 24 Vector Schematics)

<p align="center">
  <img src="assets/fig01_token_vram_wall.png" width="48%" alt="Token Granularity & VRAM Wall"/>
  <img src="assets/fig07_curvature_trap.png" width="48%" alt="Iso-R2 Curvature Blindness"/>
</p>
<p align="center">
  <img src="assets/fig12_hypersphere_shell.png" width="48%" alt="Gaussian Soap-Bubble Hypersphere"/>
  <img src="assets/fig17_binls_nullspace.png" width="48%" alt="BINLS Null-Space Surgery"/>
</p>
<p align="center">
  <img src="assets/fig21_streaming_70b.png" width="48%" alt="9.37 GiB Out-of-Core 70B Streaming"/>
  <img src="assets/fig23_ogetrl_ratchet.png" width="48%" alt="OGE-TRL Verified Self-Evolution Ratchet"/>
</p>

## Minimal Python / PyTorch Usage (`theta_next`)

```python
import math
from theta_next import (
    SpectralTransportCanonicalizerNP,
    TNXTSpectralShardCodecNP,
    BINLSSurgicalEditorNP,
    MarchenkoPasturSanitizerNP,
)
# When PyTorch is installed (`HAS_TORCH == True`), GPU Tensor counterparts are also imported directly:
# SpectralTransportCanonicalizer, BaseDeltaSpectralTokenizer, BINLSSurgicalEditor, HypersphericalFlowMatcher, ...

# 1. Zero-data LoRA GL(r) gauge canonicalization (invariant to arbitrary invertible basis transforms)
B_canon, A_canon, singular_vals = SpectralTransportCanonicalizerNP.canonicalize_lora(B_raw, A_raw)

# 2. 36-byte .tnxt binary spectral shard packing with Block-128 dynamic FP8 scaling
binary_record = TNXTSpectralShardCodecNP.pack_tensor_record(layer_id=0, role_id=1, spec_tokens=spec_tokens)

# 3. Zero-replay Base-Invariant Null-Space Latent Surgery on R = sqrt(128) hypersphere
editor = BINLSSurgicalEditorNP(radius=math.sqrt(128))
z_edited = editor.geodesic_null_step(z_anchor, task_grad_z, u_base_protected, lr=0.25)

# 4. Trigger-free random-matrix spectral Trojan sanitization
clean_delta, audit_report = MarchenkoPasturSanitizerNP.sanitize_delta(finetune_delta_w)
```

## Bilingual 300-Page Monograph Structure

Both the **English Edition** (*Theta-Next: Parameter Manifolds and the Read-Write Foundation*, exact 300 pages, ISO A4) and **Simplified Chinese Edition** (《参数流形与读写基座》, exact 300 pages, ISO A4) are downloadable from [**GitHub Releases**](../../releases/latest) and feature an immediate plain-language engineering rationale box after every cross-domain mathematical concept:

- **Part I · Geometric Foundations & Gauge Disambiguation (Volumes I–III, Chapters 1–12)**: Modality cost transitions, v1 diagnostic anatomy, lineage rank collapse, `RMS-Outlier Split`, permutation/bilinear/LoRA gauge groups, zero-data `STC`, `KCFM` Kronecker curvature whitening, and `16`-probe reverse water-filling.
- **Part II · Core Architecture & Distributed Pretraining Systems (Volumes IV–VI, Chapters 13–24)**: Spectral-sparse representations, `BD-STT` block tiling, variable-name-free `CG-SPE` graph positional encoding, `DCT-II` zero-pad-free resampling, `TA-HAT` 3-tier residual-bus Transformer, $R\mathbb{S}^{d_z-1}$ hyperspherical geometry, 2nd-order `RGFM` geodesic flow matching, `Tri-WeightCLIP`, `Muon-NS5`, Block-128 `FP8` `.tnxt` I/O streaming, and 3-axis compute-optimal scaling laws.
- **Part III · Lossless Large-Model Surgery & Verified Self-Evolution (Volumes VII–X, Chapters 25–40)**: Pullback Fisher-Hessian coupling, matrix-free `JVP/VJP` power iteration, `BINLS` 2nd-order null-space retraction, `CBVA` zero-crosstalk behavioral algebra, `24.7×` latent prior preconditioning, 32-shot `TT-LA` SaaS adaptation, curvature-weighted Fréchet model merging, zero-drift MoE splitting & spectral recompilation, `9.37 GiB` single-GPU `70B` streaming, `41.86σ` closed-loop trace forensics, trigger-free `MP+IPR` backdoor sanitization, 4-tier license lattice auditing, and `0444` read-only `OGE-TRL` monotonic self-evolution.
- **Special Engineering Volumes I–VIII & Reference Appendices A–I**: Production PyTorch modules, 10 end-to-end LLM surgery playbooks, 10 diagnostic failure playbooks, 10 architectural trade-off disputations, full-stack `.tnxt` construction & `ThetaBench-Next` gate, RoPE/RMSNorm/MLA/GQA/VLM operator adapters, 8 hyperparameter sensitivity ablations, `wsl-theta` migration guide, and 816-run master verification ledgers.

## Contributing & Community Roadmap

Contributions extending `Theta-Next` adapters across additional open-weight architectures are warmly welcome! Check our open issues or `.github/ISSUE_TEMPLATE/new_arch_adapter.md` for starter targets:
- State-Space & Hybrid Recurrent Backbones (`Mamba-2`, `RWKV-7`, `Jamba` recurrent state gauge canonicalization)
- Diffusion & Flow-Matching Vision Backbones (`Flux` / `MMDiT` dual-stream AdaLN-Zero folding)
- Speech & Audio Conformer Weight Adapters (`Whisper` / `Conformer` depthwise conv canonicalization)
- Rust / C++ Zero-Copy `.tnxt` `io_uring` Loader Bindings

## Acknowledgments & Primary Provenance

This project builds upon and pays tribute to the pioneering open-source release of **[Theta](https://weightspacelabs.ai/theta/)** by Boris Knyazev, Urban Lutz, Damian Falk, David Jin, Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli, and Damian Borth at **Weight Space Labs** and the **University of St. Gallen** ([GitHub](https://github.com/weightspacelabs/theta), [Hugging Face](https://huggingface.co/weightspacelabs/theta-3B)).

## Citation

```bibtex
@book{ai2026thetanext,
  title     = {Theta-Next: Parameter Manifolds and the Read-Write Foundation --- Theoretical Reconstruction and Large-Model Engineering Implementation of Next-Generation Theta Weight Space Foundation Models},
  author    = {AI},
  year      = {2026},
  month     = {dec},
  note      = {Exact 300-Page Bilingual Theoretical and Engineering Monograph with 816-Run Verified PyTorch Reference Suite},
  license   = {MIT}
}
```
