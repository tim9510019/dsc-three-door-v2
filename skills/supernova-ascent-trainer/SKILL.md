---
name: supernova-ascent-trainer
description: >-
  Use this skill to train SUPERNOVA (Arm 1 BPTT, Arm 2 strictly decoupled Ascent
  Sandwich + O(M) segmented rewind) and Arm 0 (Llama BPTT) with Dual-GPU Tensor
  Parallelism (TP=2), Blackwell sm_120 Triton fused Butterfly kernels, and an
  active NVML Dual-GPU Thermal Monitor keeping both GPUs strictly below 90°C.
---

# SUPERNOVA Ascent Sandwich, TP=2 & <90°C Thermal Trainer

## Core Reference

Read [ascent_sandwich_algorithm.md](./references/ascent_sandwich_algorithm.md) for the exact Ascent Sandwich algorithm, autograd-cut guarantee, Triton fusion notes, and Dual-GPU thermal hysteresis policy.

## Key Scripts

- [tp2_parallel.py](./scripts/tp2_parallel.py): Native NCCL TP=2 primitives (30-min timeout for thermal cooldowns), `gather_from_tp_reduce_scatter` exact adjoint, `mark_sum_grad`, `VocabParallelEmbedding`, `vocab_parallel_cross_entropy`, global param counter, and checkpoint merge/load helpers.
- [thermal_monitor.py](./scripts/thermal_monitor.py): Zero-overhead `ctypes` NVML Dual-GPU temperature/power logger + TP=2 lockstep governor (`78°C` throttle, `83°C` pause until `<= 74°C`, `88°C` emergency abort — strictly `< 90°C`).
- [triton_supernova_ops.py](./scripts/triton_supernova_ops.py): Blackwell sm_120 fused `FastButterflyOrthogonal` forward/inverse/backward kernels (**9.27x speedup** at `D=64, S=6`), fused `derotate_wave` forward/backward, and fused 2-level chunked **`MetabolicCausalRecurrence` scan** forward/backward (**7.88x @ T=1K, 19.53x @ T=4K**).
- [triton_superbatch_ops.py](./scripts/triton_superbatch_ops.py): Phase 6 M6.1 direct-dtype Butterfly fwd/inv, fused Theorem 10B `triton_norm_guard`, fused `triton_silu_mul`, fused Krein `triton_lorentz_boost`, and `batched_cayley_matrices`.
- [ascent_sandwich_engine.py](./scripts/ascent_sandwich_engine.py): Arm 2 strictly decoupled local sandwich trainer with explicit `assert grad_fn is None` on both ranks and 4 selectable modes: `ascent_v1`, `dtp_pure`, `dtp_seg`, and **`adjoint_sandwich`** (zero-cancellation exact tangent MSE, `global_cos_vs_BPTT=1.000000`, `-75.4%` VRAM vs Arm 0, Test BPB `2.8764` at 50M).
- [superbatch_ascent_engine.py](./scripts/superbatch_ascent_engine.py): Phase 6 M6.1+M6.2 `SuperBatchAscentDP`, `SuperBatchAscentEngine`, and `NodeLoopAscentReference` (zero added params, direct local VJP, single-pass frontend reuse, chunked 32K decode).
- [train_supernova_arms.py](./scripts/train_supernova_arms.py): Unified `torchrun --nproc_per_node=2` training driver supporting `--scale {10m,50m,150m}`, `--ascent-mode`, `--seg-layers`, `--alpha-seed-min`, `--use-reversible`, `--rev-segments`, and dual Equal-Bytes / Equal-Active-Wall-Clock telemetry.

## Verification

```bash
.venv/bin/python skills/supernova-ascent-trainer/scripts/triton_supernova_ops.py --self-test --device cuda:0
.venv/bin/torchrun --nproc_per_node=2 --master_port=29502 skills/supernova-ascent-trainer/scripts/thermal_monitor.py --self-test
.venv/bin/torchrun --nproc_per_node=2 --master_port=29503 skills/supernova-ascent-trainer/scripts/ascent_sandwich_engine.py --self-test
```
