---
name: dsc-activation-telemetry
description: >-
  Use this skill to profile, inspect, compare, and visualize layer-by-layer
  activation distributions, heavy tails, kurtosis, extreme outlier ratios,
  representation effective rank, Krein dual-sector energies (E+, E-, Q),
  light-cone balance, and Linear CKA representation similarity for Dual-Sector /
  Dual-Door models vs traditional FC, CNN, and Transformer baselines.
---

# DSC Activation Distribution & Representation Geometry Telemetry

Use this skill whenever deep-diving into how internal activations behave across depth, extreme input scales, and training checkpoints — comparing normalization-free Dual-Sector / Dual-Door models against traditional normalized and unnormalized baselines.

## Core Reference

Read [activation_metrics_guide.md](./references/activation_metrics_guide.md) to interpret kurtosis, rank collapse, light-cone misalignment, mantissa masking, and CKA similarity patterns.

## Hardware Policy (AMD 9950X3D + GTX 1080 Ti)

- Forward pass hooks execute on **GTX 1080 Ti (FP32)**.
- SVD effective-rank and Linear CKA Gram matrices are offloaded to **AMD 9950X3D CPU** (109 GiB RAM, 96 MiB L3) so telemetry never triggers GPU OOM on 11 GB VRAM.

## Procedures

### 1. Collect Layer-by-Layer Activation Telemetry

Run [collect_activation_stats.py](./scripts/collect_activation_stats.py) to capture activation distributions, effective rank, Krein dual-sector energies, and CKA matrices for a single model or an A/B pair (New vs Traditional):

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-activation-telemetry/scripts/collect_activation_stats.py \
  --arch dual_mlp --compare-arch std_mlp_nonorm \
  --depth 12 --width 128 --input-scale 1000.0 --batch-size 128 \
  --device cuda --out results/act_telemetry_fc.json
```

You can also pass `--ckpt path/to/model.pt` (and `--compare-ckpt path/to/baseline.pt`) produced by `dsc-benchmark-suite` to profile trained representations!

### 2. Generate Visual Activation Diagnostic Plots

Run [plot_activation_report.py](./scripts/plot_activation_report.py) on the JSON output to render multi-panel diagnostic figures (dynamic range trajectory, kurtosis/outlier curves, effective rank vs depth, Krein energy balance, CKA heatmap, and activation histograms):

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-activation-telemetry/scripts/plot_activation_report.py \
  --input results/act_telemetry_fc.json --out results/act_telemetry_fc.png
```

## Programmatic Usage

Scripts in `dsc-benchmark-suite` can import `ActivationTelemetryCollector` and `linear_cka` directly from [collect_activation_stats.py](./scripts/collect_activation_stats.py) to snapshot activation telemetry at arbitrary epochs during training.

## Validation Criteria

- Verify all layers produce finite statistics (`nan_inf_count == 0`).
- Check `normalized_effective_rank` does not collapse below `0.1` across depth.
- For dual-sector blocks, check `sector_ratio_Ep_over_Em` stays within `[0.05, 20.0]` and `sector_cosine_sim` does not lock to `±1.0` (which signals light-cone collapse).
