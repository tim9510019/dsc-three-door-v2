---
name: supernova-kpi-evaluator
description: >-
  Use this skill to execute Phase 3 six-dimension KPI evaluation and extreme
  stress testing across trained SUPERNOVA and Llama baseline checkpoints:
  language BPB, 4-byte OOV, UTF-8 closure, same-prefix accuracy, NaN stability,
  100x Black Swan spike retention, VRAM/KV slope/Triton throughput, NIAH 1K-16K,
  Dual-Temp gain, OOD refusal AUROC, 320-layer rewind, and cross-modal isolation.
---

# SUPERNOVA Six-Dimension KPI & Extreme Stress Evaluator

## Core Reference

Read [kpi_six_dimensions.md](./references/kpi_six_dimensions.md) for the exact definition of every KPI across all 6 dimensions.

## Key Scripts

- [eval_all_kpis.py](./scripts/eval_all_kpis.py): Evaluates all 6 KPI dimensions in Dual-GPU TP=2 mode (with active `<90°C` thermal monitor) across `50m` and `150m` (`165M`) checkpoints, supporting `--ascent-mode` and `--use-reversible`.
- [eval_option_b_bench.py](./scripts/eval_option_b_bench.py): Verifies FlashAttention/cuDNN SDPA, Exact Reversible Backprop TP=2 gradient parity, `165M` parity, throughput & VRAM wall (`1K/4K/16K/32K`), and 10M `BPTT vs Rev-Fused vs Patch2-Rev` convergence.
- [eval_deep_rewind_scaling.py](./scripts/eval_deep_rewind_scaling.py): Proves `phi_max = O(1/L)` and anchor `E_inv` caching across `L = 12..640` in FP64 and FP32.

## Usage

```bash
.venv/bin/torchrun --nproc_per_node=2 --master_port=29510 \
  skills/supernova-kpi-evaluator/scripts/eval_all_kpis.py \
  --corpus-dir data/supernova_corpus \
  --phase2-dir results/supernova/phase2 \
  --thermal-log results/supernova/thermal_log.jsonl \
  --out-dir results/supernova/kpis
```
