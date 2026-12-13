---
name: dsc-parameter-audit
description: >-
  Use this skill to audit neural network parameter distributions, SVD singular
  value spectra, heavy-tailed spectral power-law exponent (alpha), stable rank,
  orthogonality defects, J-involution visible/dark weight ratios, hyperbolic
  boost angle (theta) evolution, door gate scaling, and gradient-to-weight
  health across Dual-Sector / Dual-Door and traditional architectures.
---

# DSC Parameter Distribution, Spectral Geometry & Gradient Health Audit

Use this skill to deep-dive into **what the learned weights actually look like** — both at initialization and after training — comparing Dual-Sector / Dual-Door parameter manifolds against traditional FC, CNN, and Transformer weights.

## Core Reference

Read [parameter_spectral_guide.md](./references/parameter_spectral_guide.md) to interpret singular value spectra, heavy-tailed self-regularization ($\alpha$), orthogonality defect, $J$-parity weight balance, and gradient health ratios.

## Hardware Policy (AMD 9950X3D + GTX 1080 Ti)

- Full SVD decompositions and spectral tail fits run in **FP64 on AMD 9950X3D CPU** (fast multi-core LAPACK, zero GPU VRAM contention).
- Optional probe gradient audit executes forward/backward on **GTX 1080 Ti (FP32)**.

## Procedures

### 1. Run Full Parameter & Gradient Audit

Run [audit_parameters.py](./scripts/audit_parameters.py) on an architecture (or saved checkpoint from `dsc-benchmark-suite`) with optional `--probe-grad` to inspect gradient-to-weight ratios and sector gradient balance:

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-parameter-audit/scripts/audit_parameters.py \
  --arch dual_mlp --depth 12 --width 128 --probe-grad --device cuda \
  --out results/param_audit_dual_mlp.json
```

Compare against a baseline:

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-parameter-audit/scripts/audit_parameters.py \
  --arch std_mlp_ln --depth 12 --width 128 --probe-grad --device cuda \
  --out results/param_audit_std_mlp.json
```

### 2. Plot Parameter & Spectral Audit Report

Run [plot_parameter_audit.py](./scripts/plot_parameter_audit.py) with one or two audit JSONs to generate multi-panel spectral and geometric charts:

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-parameter-audit/scripts/plot_parameter_audit.py \
  --input results/param_audit_dual_mlp.json \
  --compare results/param_audit_std_mlp.json \
  --out results/param_audit_compare.png
```

## Validation Criteria

- Confirm `HouseholderOrthogonal` / `CayleyOrthogonal` layers maintain `orthogonality_defect < 1e-4`.
- Confirm `HyperbolicBoost` angles do not saturate (`saturation_frac < 0.8`), which would indicate the model is straining against $\theta_{\max}$ and risking FP32 catastrophic cancellation.
- Confirm gradient-to-weight ratios stay within `[1e-5, 1e-1]` across all layers (no vanishing or exploding doors).
