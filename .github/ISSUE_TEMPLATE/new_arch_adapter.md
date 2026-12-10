---
name: New Model Family STC / CG-SPE Adapter
about: Propose or contribute a zero-data gauge canonicalizer for an open-weight architecture family
title: "[Adapter] Add zero-data STC canonicalization support for <Architecture Family>"
labels: enhancement, good first issue
---

### Target Open-Weight Architecture Family
- Family & Checkpoint Example (e.g., `Mamba-2-8B`, `Flux.1-dev`, `Whisper-large-v3`):
- Unique Symmetry / Normalization Operators (e.g., SSM state scaling, dual-stream AdaLN-Zero, depthwise conv):

### Required 4-Axis Invariance Checklist
- [ ] Forward output equivalence (`FP64` max deviation `< 1e-11` across random inputs)
- [ ] Disguised gauge orbit collapse (`< 1e-10` canonical residual distance)
- [ ] Zero-padding-free tokenization round-trip check
- [ ] Triple-seed (`20261208 / 20261209 / 20261210`) unit test added to `tests/`
