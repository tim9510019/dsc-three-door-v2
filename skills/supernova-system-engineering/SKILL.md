---
name: supernova-system-engineering
description: >-
  Use this skill to execute Phase 6 SUPERNOVA systems engineering: M6.1
  Super-Batch full-node parallel Ascent Sandwich, M6.2 HardwareQuantizationGuard
  mixed-precision auto checkpoint windowing (BF16/FP32/FP64 up to 640 layers),
  M6.3 Blackwell-calibrated heterogeneous CPU/GPU runtime scheduler with Phase 5
  CL handoff, and M6.4 FP64 DeterministicCallLayer cross-hardware CI gate.
---

# SUPERNOVA Phase 6 Systems Engineering

## Modules (M6.1 – M6.4)

- **M6.1** (in `supernova-ascent-trainer/scripts/`):
  - [triton_superbatch_ops.py](../supernova-ascent-trainer/scripts/triton_superbatch_ops.py): Direct-dtype Blackwell `sm_120` Triton Butterfly fwd/inv, fused Theorem 10B `triton_norm_guard`, fused `triton_silu_mul`, fused Krein `triton_lorentz_boost`, and `batched_cayley_matrices`.
  - [superbatch_ascent_engine.py](../supernova-ascent-trainer/scripts/superbatch_ascent_engine.py): `SuperBatchAscentDP`, `SuperBatchAscentEngine`, and `NodeLoopAscentReference` (zero added params, strict `assert grad_fn is None`, single-pass frontend reuse, chunked 32K decode).
- **M6.2**: [hardware_quantization_guard.py](./scripts/hardware_quantization_guard.py): Solves `Δt · γ^Δt · η_fp · k_ops < τ_tol` coupled to `φ_max = 0.96/L` across FP64/FP32/BF16-MixedRelay/BF16-Pure up to 640 layers and returns low-VRAM checkpoint plans.
- **M6.3**: [calibrated_unified_runtime.py](./scripts/calibrated_unified_runtime.py): Hardware-fingerprinted `2^8 .. 2^22` Threadripper 9970X + RTX PRO 6000 Blackwell sweep (never reuses Tesla T4 thresholds) + genuine Phase 5 50M `Arm 2-CL` heterogeneous online-CPU / offline-GPU handoff benchmark.
- **M6.4**: [deterministic_call_layer.py](./scripts/deterministic_call_layer.py): Strictly CI-only IEEE-754 `float64` deterministic regression suite ("10-step forward + 10-step rewind + 1-step clamping") with hard `RuntimeError` guardrail blocking 50M/150M/165M production training.

## Driver & Report

- [run_phase6_sys_experiments.py](./scripts/run_phase6_sys_experiments.py): Resumable single-GPU TP=1 driver (`--stage 6a/6b/6c`) under `<90°C` NVML monitoring (`thermal_log_phase6_sys.jsonl`).
- [generate_phase6_sys_report.py](./scripts/generate_phase6_sys_report.py): Synthesizes `master_phase6_sys_results.json`, `SUPERNOVA_PHASE6_SYS_REPORT.md` (portable relative links), and 6 PNG figures.

## Quick Verification

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python skills/supernova-system-engineering/scripts/deterministic_call_layer.py --cpu-only
CUDA_VISIBLE_DEVICES="" .venv/bin/python skills/supernova-system-engineering/scripts/hardware_quantization_guard.py --self-test-cpu
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ascent-trainer/scripts/triton_superbatch_ops.py --self-test
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ascent-trainer/scripts/superbatch_ascent_engine.py --self-test
```
