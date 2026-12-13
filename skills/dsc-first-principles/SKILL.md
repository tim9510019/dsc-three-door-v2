---
name: dsc-first-principles
description: >-
  Use this skill to perform first-principles mathematical, Lie-group O(n,n),
  Krein invariant conservation, exact reversibility, Jacobian spectrum,
  Lyapunov exponent, and numerical precision (FP64 vs FP32 catastrophic
  cancellation and mantissa masking) investigations on Dual-Sector
  Super-Conservation and Dual-Door Involutory architectures.
---

# DSC First-Principles Dynamics & Conservation Analysis

Use this skill when researching the **underlying mathematical and dynamical laws** of the Dual-Sector Super-Conservation ($O(n,n)$ Krein geometry, $J$-involution decomposition) and Dual-Door Involutory (`NowDoor`/`PastDoor`) architecture family.

## Hardware Execution Policy (AMD 9950X3D + GTX 1080 Ti)

- **FP64 / Arbitrary-Precision Math & Jacobian SVD**: Run on **AMD 9950X3D CPU** (`--device cpu`). On this workstation, 9950X3D FP64 (`0.443 TFLOPS`, 96 MiB L3, 109 GiB RAM) is **faster** than GTX 1080 Ti FP64 (`0.365 TFLOPS`) and avoids VRAM limits.
- **FP32 GPU Precision Stress**: Run on **GTX 1080 Ti** (`--device cuda`) to observe exact GPU rounding, catastrophic cancellation thresholds, and mantissa masking behavior under training precision.
- **Never use FP16** for extreme-value precision experiments on Pascal SM 6.1 (max FP16 is $65{,}504$, and Pascal has no Tensor Cores).

## Core Reference

Read [mathematical_foundations.md](./references/mathematical_foundations.md) before modifying equations or proposing new theoretical variants.

## Procedures

### 1. Verify Krein Conservation, Reversibility & Precision Limits

Run [verify_conservation_and_reversibility.py](./scripts/verify_conservation_and_reversibility.py) to test:
- **Linear $O(n,n)$ Dual-Sector**: Krein invariant $Q = \|x_+\|^2 - \|x_-\|^2$ drift and forward-inverse error across depths (up to $L=1000$) in FP64 vs FP32, comparing **random symmetry-breaking** ($W_+^{(\ell)} \neq W_-^{(\ell)}$) vs **coherent/oscillatory** surge regimes.
- **$J$-Involution Decomposition**: Verification of $M = M_+ + M_-$, $J M_+ = M_+ J$, $J M_- = -M_- J$.
- **Dual-Door Involutory Coupling**: Exact integer $\mathbb{Z}$ bit-growth (`x*|x|`) vs FP32 extreme-scale sweep ($10^0 \to 10^8$) across activations, explicitly measuring **overflow layer**, **reversibility error**, and **mantissa masking ratio** (whether the nonlinear coupling term is drowned out by FP32 mantissa truncation).

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-first-principles/scripts/verify_conservation_and_reversibility.py \
  --depth 1000 --dim 16 --theta 0.02 --out results/first_principles_conservation.json
```

### 2. Probe Jacobian Spectrum, Condition Number & Lyapunov Dynamics

Run [probe_dynamics_jacobian.py](./scripts/probe_dynamics_jacobian.py) on CPU (FP64) or GPU (FP32) to extract exact dynamical invariants of stacked Dual-Sector / Dual-Door blocks:
- Full Jacobian singular value spectrum ($\sigma_{\max}, \sigma_{\min}$, condition number $\kappa(J)$)
- Log-determinant $\log|\det J|$ (volume preservation fidelity; ideal $= 0$)
- Finite-Time Lyapunov Exponent (FTLE) spectrum $\lambda_i = \frac{1}{L}\log \sigma_i(J)$
- Light-cone coordinate ($u = \frac{x_+ + x_-}{\sqrt{2}}, v = \frac{x_+ - x_-}{\sqrt{2}}$) energy separation ratio
- Sensitivity across activation families (`x_abs_x`, `asinh`, `log_odd`, `tanh`, `silu`, `scale_eq_odd`) and input scales ($10^0, 10^4, 10^8$).

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-first-principles/scripts/probe_dynamics_jacobian.py \
  --dim 32 --depths 4 16 64 --device cpu --out results/first_principles_jacobian.json
```

## Validation Criteria

- Inspect the generated JSON summary and confirm:
  1. FP64 linear $O(n,n)$ Krein drift remains $\ll 10^{-6}$ when $\max(E_\pm) < 10^8$.
  2. Dual-Door $|\log|\det J|| < 10^{-5}$ in FP64 (confirming strict volume preservation).
  3. Identify the exact input scale and boost $\theta$ where FP32 catastrophic cancellation or mantissa masking begins, and pass those safe bounds to `dsc-arch-design`.
