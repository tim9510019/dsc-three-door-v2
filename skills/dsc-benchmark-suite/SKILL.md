---
name: dsc-benchmark-suite
description: >-
  Use this skill to run apples-to-apples performance, extreme-value stress,
  normalization-free ultra-deep propagation, peak VRAM (standard vs O(1)
  reversible), throughput, and end-to-end training benchmarks comparing
  Dual-Sector / Dual-Door architectures against traditional FC/MLP, CNN, and
  Transformer baselines within the AMD 9950X3D + NVIDIA GTX 1080 Ti envelope.
---

# DSC vs Traditional Architecture Benchmark & Extreme-Value Stress Suite

Use this skill to quantitatively evaluate whether Dual-Sector / Dual-Door architectures outperform or lag behind traditional FC/MLP, CNN, and Transformer baselines under **identical parameter budgets** and **GTX 1080 Ti (11 GB VRAM, FP32) + AMD 9950X3D** constraints.

## Core Reference

Read [hardware_budget_1080ti_9950x3d.md](./references/hardware_budget_1080ti_9950x3d.md) before configuring large batch sizes, model widths, or multi-hour experiments.

## Procedures

### 1. Extreme-Value, Outlier & Ultra-Deep No-Norm Stress Benchmark

Run [run_extreme_stress_bench.py](./scripts/run_extreme_stress_bench.py) to test:
- **Extreme Dynamic Range Sweep**: $10^0 \to 10^8$ + heavy-tailed Cauchy/outlier spikes (forward finiteness, backward gradient health, and scale preservation vs LayerNorm erasure).
- **Ultra-Deep Zero-Norm Sweep**: Depths up to 256–512 layers without LayerNorm/BatchNorm, comparing standard autograd vs `ReversibleSequential` peak VRAM on GTX 1080 Ti.

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_extreme_stress_bench.py \
  --device cuda --depths 16 64 256 --width 128 --out results/stress_bench.json
```

### 2. End-to-End Task Benchmarks (FC, CNN, Transformer Replacement Arenas)

Run [run_task_benchmark.py](./scripts/run_task_benchmark.py) on any of the three arenas:
- `--task fc_extreme`: Multi-scale extreme-value nonlinear regression ($10^{-1} \to 10^4$ + outlier spikes) comparing `dual_mlp` vs `std_mlp_ln` vs `std_mlp_nonorm`.
- `--task cnn_vision`: Vision classification (structured multi-frequency dataset offline, or add `--use-cifar10` for real CIFAR-10) + $100\times$ OOD contrast-shift test, comparing `dual_cnn` vs `std_cnn_bn` vs `std_cnn_nonorm`.
- `--task seq_recall`: Causal Associative Recall / Key-Value Retrieval sequence benchmark comparing `dual_seq` vs `std_tf_ln` vs `std_tf_nonorm`.

Add `--run-audits` to automatically run post-training `dsc-activation-telemetry` and `dsc-parameter-audit` and save checkpoints + JSON reports in `--out-dir`:

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_task_benchmark.py \
  --task fc_extreme --epochs 25 --device cuda --run-audits --out-dir results/bench_fc
```

### 3. Multi-Scale Preservation vs Sudden Outlier Spike Showdown

Run [run_extreme_multiscale_spike_study.py](./scripts/run_extreme_multiscale_spike_study.py) to execute the full 4-part extreme-value research protocol comparing odd activations (`asinh`, `scale_eq_odd`, `dual_scale_gate`, and scale-preserving robust dual-sector split `RobustRevAsinh` / `RobustDualSplit`) against `LayerNorm`, `RMSNorm`, and `NoNorm`:
- Part 1: 1-homogeneity, FP32 mantissa masking ($L=100$), and FP64 Spike-Jacobian sensitivity.
- Part 2: Ultra-deep zero-norm propagation up to $L=512$ under $10^4$ scale + 5% $100\times$ spikes with $O(1)$ Reversible VRAM scaling.
- Part 3: Multi-scale ($10^{-1}\to 10^3$) training with zero-shot extreme extrapolation ($10^3\to 10^6$) and sudden spike OOD tests ($25\times, 100\times, 1000\times$).
- Part 4: Counter-test where the extreme spike **is** the target rare-event signal.

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_extreme_multiscale_spike_study.py \
  --epochs 30 --device cuda --out-dir results/extreme_multiscale_spike_study
```

### 4. Full Three-Direction Replacement Benchmarks (FC Gate Opt, Real CIFAR-10 CNN, Long-Context Transformer)

- **Direction 1 (Fast Robust Gate Optimization)**:
  ```bash
  python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_dir1_robust_gate_opt.py \
    --epochs 30 --device cuda --out-dir results/dir1_robust_gate_opt
  ```
- **Direction 2 (Real CIFAR-10 50K/10K CNN Replacement + Exposure/Hot-Pixel OOD)**:
  ```bash
  python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_dir2_cifar10_cnn_bench.py \
    --epochs 25 --device cuda --out-dir results/dir2_cifar10_cnn
  ```
- **Direction 3 (Long-Context $T=128\text{--}4096$, MQAR & Real TinyShakespeare Transformer Replacement)**:
  ```bash
  python3 /mnt/e/antiPlay/special/skills/dsc-benchmark-suite/scripts/run_dir3_longseq_transformer_bench.py \
    --mqar-epochs 20 --lm-steps 900 --device cuda --out-dir results/dir3_transformer_seq
  ```

## Validation Criteria

- Confirm peak CUDA VRAM stays comfortably below `10,000 MiB` (safe margin under 11,264 MiB on GTX 1080 Ti).
- Confirm parameter counts of new vs baseline architectures are within $\pm 30\%$ before drawing Pareto conclusions.
- Feed the generated JSONs into `dsc-deep-dive-report` for automated diagnosis.
