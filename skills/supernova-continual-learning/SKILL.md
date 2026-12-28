---
name: supernova-continual-learning
description: Use this skill to build zero-leakage sequential task streams (T1-T6), mathematically verify continual learning engines (EWC, 5% replay, Arm 2-CL OOD margin-gated Ascent Sandwich, angular velocity damping, and +10% dynamic fractal node growth vs matched Llama adapters), execute Stages 5A/5B/5C under Dual-GPU TP=2 and <90°C NVML thermal monitoring, and generate the Phase 5 report and figures.
---

# SUPERNOVA Phase 5: Continual Learning & Anti-Forgetting

This skill implements **Section 9 (Phase 5)** of the SUPERNOVA master research plan: evaluating whether strictly decoupled local learning (`adjoint_sandwich` with `assert grad_fn is None`) + OOD conjugate-resonance margin gating + top-layer angular velocity damping + lossless `+10%` dynamic fractal node expansion outperform global BPTT (including **EWC** and **5% Experience Replay**) across highly interfering sequential task streams (`T1 -> T4`, reverse `T4 -> T1`, and 6-task `T1 -> T6`).

## Arms & Protections

- **Arm 0-Bare / Arm 0-EWC / Arm 0-Replay5%**: Llama-grade 32K BPE baseline (`49,981,952` params at `50m`), including normalized diagonal Fisher EWC and exact 5.0% raw-byte replay buffer.
- **Arm 1**: Pure-blood SUPERNOVA (`49,966,273` params at `50m`, `0.0314%` parity), global BPTT (Zero-Replay).
- **Arm 2-Base**: Pure-blood SUPERNOVA, strictly layer-decoupled `adjoint_sandwich` (`assert grad_fn is None`), fixed `eta` (Zero-Replay).
- **Arm 2-CL**: `adjoint_sandwich` + (1) OOD conjugate-resonance margin `eta_t` gating (`raw_res` top1-top2), (2) depth-stratified 1-layer local tangent anchor `Omega_l`, and (3) top-layer `ascent_unfold` RMS angular velocity damping `dtheta_max`.
- **Stage 5C Growth**: `Arm 2-CL-Grow` (`+10.0%` orthogonal fractal sub-node bank triggered when crosstalk ratio `r_xtalk >= 0.80`) vs parameter-matched `Arm 0-Adapter` (`+10.0%` LoRA/Adapter bank, `<= ±0.10%` diff). Both use zero task-ID oracle input-driven cosine prototype routers at inference.

## Scripts

- `scripts/cl_task_stream.py`: Builds/serves zero-leakage `T1..T6` raw-byte/BPE aligned streams, 5% replay buffer, and closed-loop `2..16-hop` rollout evaluators for both Arm 0 (BPE) and Arm 1/2 (raw bytes).
- `scripts/cl_engines.py`: `EWCController`, `AscentSandwichCLEngine`, TP=2 layer-wise drift tracker, `ManifoldCrosstalkTracker`, `DynamicFractalNodeExpansion`, and `MatchedLlamaAdapterExpansion`.
- `scripts/verify_cl_math_and_mechanics.py`: 5-test mathematical, TP=2 parity, Krein post-growth conservation, and 50M 4K online edge VRAM benchmark suite.
- `scripts/run_phase5_cl_experiments.py`: Resumable Dual-GPU TP=2 driver for `--stage 5a`, `--stage 5b`, and `--stage 5c` with active `<90°C` NVML thermal monitoring.
- `scripts/generate_phase5_cl_report.py`: Synthesizes `master_phase5_cl_results.json`, `SUPERNOVA_PHASE5_CL_REPORT.md` (relative links), and 6 PNG figures in `results/supernova/figures_phase5_cl/`.

## Quick Commands

```bash
# 1. Math parity, TP=2 checks, Krein post-growth & 50M 4K edge VRAM wall
.venv/bin/torchrun --nproc_per_node=2 --master_port=29801 \
  skills/supernova-continual-learning/scripts/verify_cl_math_and_mechanics.py

# 2. Stage 5A: 10M calibration, Pareto sweep, forward T1->T4 & reverse T4->T1
.venv/bin/torchrun --nproc_per_node=2 --master_port=29802 \
  skills/supernova-continual-learning/scripts/run_phase5_cl_experiments.py --stage 5a

# 3. Stage 5B: 50M official 3-seed showdown (T1->T4, 50M B/task)
.venv/bin/torchrun --nproc_per_node=2 --master_port=29803 \
  skills/supernova-continual-learning/scripts/run_phase5_cl_experiments.py --stage 5b

# 4. Stage 5C: 6-task T1->T6 crosstalk redline & matched +10% expansion
.venv/bin/torchrun --nproc_per_node=2 --master_port=29804 \
  skills/supernova-continual-learning/scripts/run_phase5_cl_experiments.py --stage 5c

# 5. Report & 6 publication figures
.venv/bin/python skills/supernova-continual-learning/scripts/generate_phase5_cl_report.py
```
