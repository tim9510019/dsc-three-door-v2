---
name: supernova-dynamic-patching
description: Use this skill to design, mathematically verify, benchmark, and train Phase 4 SUPERNOVA-DP (Phase-Surprise Dynamic Patching) Geometric Energy-Preserving Hourglass models with strict zero-leakage UTF-8-aligned dynamic boundaries, Krein-conserving Walsh-Hadamard folding, Blackwell sm_120 varlen FlashAttention + Triton packed metabolic scan, TP=2 sharding, and <90°C NVML thermal monitoring.
---

# SUPERNOVA-DP (Phase-Surprise Dynamic Patching)

This skill implements **Phase 4** of the SUPERNOVA research plan: eliminating the `4.7×–6.5×` raw-byte throughput gap against 32K BPE Llama baselines **without** sacrificing zero-vocab parameter density, S1 zero-tail extrapolation (`100% @ 16-hop`), S2 analogy transfer (`71%`), 100× Black Swan spike retention (`94–98.8%`), or exact Krein conservation.

## Core Architecture (4-Stage Geometric Energy-Preserving Hourglass, v3)

1. **Frontend + Native Phase-Surprise Probe (`<= 5%` params, 0 TP comms)**
   - Shared `FermatHarmonicCodec(d_byte=256)` (`half_d=128`, full rank 256/256 over `0..255`), `LocalWindowMirror(window_size=(16, 0))` + `causal_kernel=8`, and detached-`P_param` auxiliary probe.
   - Domain-invariant causal per-sequence Z-scored Shannon surprise `S_t = z_score(0.6 * H(p_t) + 0.4 * (-log p_{t-1}(x_t))) + 2.0 * E_t` + Black Swan `spike_flag` forcing `P=1` isolation. Under TP=2, rank 0 runs `dist.broadcast` on `surp`/`spk` before `compute_dp_boundaries` to guarantee identical patch counts across ranks.
   - Zero-lookahead UTF-8 boundary lock (`utf8_s_after[t] == 0`, `k ∈ [1, 8]`, `0` split UTF-8 characters). `DP-Static` uses `static_utf8_len=3, static_bin_len=4`.
2. **Isometric Orthogonal Bridge (`IsometricOrthogonalBridge`)**
   - Normalized Walsh-Hadamard matrix `H_R ∈ O(R)` stored in FP64 (`R=2` at 10M / `d_patch=512`, `R=4` at 50M & 165M / `d_patch=1024`) with exact Krein energy additivity `||Z±_patch||^2 = Σ ||u±_i||^2` and `Q_patch = Σ Q_i` for ALL `k ∈ [1, 8]`, plus patch-space per-component `slot_bf_thetas`.
3. **Packed Patch-Level SUPERNOVA Backbone (`>= 90%` params, TP=2 sharded)**
   - Sequence packing + PyTorch 2.11 Blackwell `sm_120` native `torch.nn.attention.varlen.varlen_attn(..., window_size=(-1, 0))` with per-sequence RoPE.
   - Triton `packed_metabolic_scan` (Fwd+Bwd, FP32 accumulators) + `packed_causal_dwconv1d` (`doc_id`-masked, zero cross-sequence bleed).
   - Supports `fused_bptt`, `_PackedReversibleSegmentFn`, and strictly layer-decoupled `adjoint_sandwich` (`assert grad_fn is None`).
4. **Isometric Unfolding + Lightweight Causal Byte Decoder (`<= 5%` params, 0 LM head)**
   - Prepends `H_{-1} = 0`, unfolds via `H_R^T` and unit-norm slot weights, fuses with frontend byte wave via learned orthogonal blend `mix_alpha` (`cos^2 + sin^2 = 1`, degree-1 homogeneous → 100× spikes pass unattenuated), runs `ConditionedByteCluster` + `LocalWindowMirror(w=16)` + `causal_kernel=8`, and decodes via shared zero-head `codec.decode_logits`. Uses `D=256` Triton Butterfly and exact Lie-group adjoint `_TritonButterflyInvFn`.

## Verified Environment

- `Python 3.12.3`, `PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `NumPy 2.5.4`, `Matplotlib 3.11.2`, `Tokenizers 0.22.2`, `PyArrow 26.0.1`, `huggingface_hub 1.33.0`
- Hardware: 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`, 97 GB VRAM each, TP=2)

## Scripts

- `scripts/triton_dp_ops.py`: Blackwell `sm_120` causal boundary kernel, `packed_causal_dwconv1d`, and fused `packed_metabolic_scan` (`--self-test`).
- `scripts/supernova_dp_models.py`: `DP-Static` and `SUPERNOVA-DP` hourglass models, parameter parity solver (`10m/50m/150m <= ±0.10%`), reversible segment autograd, and `AscentSandwichDP` wrapper.
- `scripts/verify_dp_math_and_bench.py`: 5-test mathematical verification suite (zero-leakage causality, exact Krein energy additivity, parameter parity, TP=1↔TP=2 + reversible parity, Stage 4B throughput & 32K VRAM wall; pass `--skip-bench` to re-verify Tests 1–4 without overwriting `stage4b_benchmarks.json`).
- `scripts/verify_reproducibility.py`: End-to-end reproducibility audit (environment manifest, seeded GPU determinism, cross-file numeric consistency, thermal log recount, zero-leakage & portability hygiene) outputting `results/supernova/phase4_dp/reproducibility_audit.json`.
- `scripts/run_phase4_dp_experiments.py`: Stage 4A (10M `tau` Pareto sweep) and Stage 4C (50M 200M/1B, 165M 250M, S1/S2/S3 re-verification) Dual-GPU TP=2 trainer with `<90°C` NVML thermal monitor.
- `scripts/generate_phase4_dp_report.py`: Synthesizes `master_phase4_dp_results.json`, `SUPERNOVA_PHASE4_DP_REPORT.md`, and 5 publication figures in `results/supernova/figures_phase4_dp/`.

## Quick Commands

```bash
# 1. Triton packed DP kernel unit tests
.venv/bin/python skills/supernova-dynamic-patching/scripts/triton_dp_ops.py --self-test

# 2. Math parity (causality, Krein, parity) + Stage 4B TP=2 benchmarks
.venv/bin/torchrun --nproc_per_node=2 --master_port=29701 \
  skills/supernova-dynamic-patching/scripts/verify_dp_math_and_bench.py

# 2b. Fast TP=2 math parity re-check only (does not overwrite stage4b_benchmarks.json)
.venv/bin/torchrun --nproc_per_node=2 --master_port=29711 \
  skills/supernova-dynamic-patching/scripts/verify_dp_math_and_bench.py --skip-bench

# 2c. Full automated reproducibility audit (determinism + cross-file + thermal + hygiene)
.venv/bin/python skills/supernova-dynamic-patching/scripts/verify_reproducibility.py

# 3. Stage 4A 10M Pareto sweep
.venv/bin/torchrun --nproc_per_node=2 --master_port=29702 \
  skills/supernova-dynamic-patching/scripts/run_phase4_dp_experiments.py --stage 4a

# 4. Stage 4C full 50M / 1B / 165M / S1-S3 campaign
.venv/bin/torchrun --nproc_per_node=2 --master_port=29703 \
  skills/supernova-dynamic-patching/scripts/run_phase4_dp_experiments.py --stage 4c

# 5. Report & figures
.venv/bin/python skills/supernova-dynamic-patching/scripts/generate_phase4_dp_report.py
```
