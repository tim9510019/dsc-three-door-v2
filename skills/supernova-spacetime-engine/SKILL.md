---
name: supernova-spacetime-engine
description: Execute SUPERNOVA Phase 12 Unified Tokenizer-Free 1D-4D Spacetime Architecture & Multi-Head Light-Cone Triton Engine benchmark (M12.1 Hx4D eigenbasis Triton kernels with Lean 4 Theorems 7A-7C zero-leakage planes & Δφ_ctrl action slot, M12.2 MetricNeighborProvider & exact decays.grad/(1-interf^2) 2-pass spatial wave bwd, M12.3 NDDynamicPatcher, M12.4 Phase 9 G7 energy revenge <=10J & 1D->2D->3D->4D continual learning + 2x resolution extrapolation across 4 arms x 3 seeds on Single-GPU TP=1 under <90C NVML thermal monitoring).
---

# SUPERNOVA Phase 12: Unified Tokenizer-Free 1D–4D Spacetime Architecture

Phase 12 upgrades SUPERNOVA into a single tokenizer-free **1D–4D unified spacetime backbone** grounded in the Lean 4 **4D Light-Cone Invariance** and **Zero-Padding Subspace Closure Theorems (7A–7C)** from `SUPERNOVA/通用型ai設計.py`:

- **M12.1**: Multi-head `H × 4D` eigenbasis light-cone Triton kernels (`u_+, u_-` pure diagonal scaling, `O(H)` Cayley head mixing, `Δφ_ctrl` external action slot, exact `plane01_en/plane23_en` zero-leakage closure, and **exact `cos_lc` implicit derivative** fixing `261230`'s `7.91e-4` error on `ω_a/ω_b`).
- **M12.2**: Pluggable `MetricNeighborProvider` (`1d_causal`, `2d_grid`, `3d_spatiotemporal`, `4d_spatial_hash`) + exact 2-pass `multihead_spatial_wave_bwd` restoring **`decays.grad`** and **`(1 - interf^2)`** with heterogeneous multi-scale 4D distance decay.
- **M12.3**: `NDDynamicPatcher` preserving `P=1` native byte mode plus optional 4D-coordinate local-entropy dynamic patching with Krein-conserving Hadamard folding.
- **M12.4**: Replaces Phase 9's eager PyTorch spinor cell with the fused multi-head light-cone Triton core (`TritonLightConeKnowledgeBrain`) to defeat Phase 9's sole missed gate (**G7: `51.4 J → <= 10.0 J`**) and runs unified `1D → 2D → 3D → 4D` Zero-Replay continual learning + blind switching + `2×` resolution extrapolation.

## Scripts

- `scripts/multihead_lightcone_triton.py` — M12.1/M12.2 Triton kernels, `MetricNeighborProvider`, `MultiHeadLightConeAutograd`, and `PyTorchMultiHeadLightConeReference`.
- `scripts/spacetime_datasets_and_arms.py` — Zero-leakage 1D/2D/3D/4D unified `(raw_bytes, coords_4d, dim_mask)` datasets (incl. `2×` resolution sets), `NDDynamicPatcher`, 4 comparison arms, and `TritonLightConeKnowledgeBrain`.
- `scripts/verify_phase12_preflight.py` — Verifies `0.00e+00` 1D/2D/3D leakage, exact 6-param gradient parity (`<= 1e-4`) across 1D–4D topologies, 500L FP32/FP64 rewind, `>= 20×` Triton speedup, `Δφ_ctrl` Krein invariance, and 50M 32K VRAM (`<= 3.5 GB`).
- `scripts/run_phase12_experiments.py` — Resumable Single-GPU TP=1 runner for Stages `12a / 12b / 12c` under active `< 90°C` NVML thermal monitoring.
- `scripts/generate_phase12_report.py` — Aggregates `master_phase12_spacetime_results.json`, renders 8 publication PNGs, writes portable `SUPERNOVA_PHASE12_SPACETIME_REPORT.md`, and idempotently appends Sections 16 & 16.5 to the master `.docx`.
