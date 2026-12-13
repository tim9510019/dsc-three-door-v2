---
name: dsc-arch-design
description: >-
  Use this skill to design, instantiate, modify, and smoke-test Dual-Sector
  Super-Conservation and Dual-Door Involutory PyTorch neural network architectures
  replacing FC/MLP, CNN, and Transformer, alongside parameter-matched traditional
  baselines (with or without LayerNorm/BatchNorm/RMSNorm).
---

# DSC Architecture Design & FC / CNN / Transformer Replacement Library

Use this skill whenever constructing new variants of the Dual-Sector / Dual-Door family or creating parameter-matched comparisons against traditional FC, CNN, and Transformer baselines on GTX 1080 Ti (FP32).

## Core Reference

Read [replacement_blueprints.md](./references/replacement_blueprints.md) for the exact structural mapping from FC, CNN, and Transformer primitives into reversible, normalization-free Dual-Sector / Dual-Door blocks.

## Shared PyTorch Library (`scripts/dsc_modules.py`)

All downstream telemetry, audit, and benchmark skills import from [dsc_modules.py](./scripts/dsc_modules.py):

- **Core Mathematical Primitives**:
  - `get_activation(name)`: Supports `x_abs_x` ($x|x|$), `asinh`, `log_odd` ($\operatorname{sign}(x)\log(1+|x|)$), `tanh`, `silu`, `gelu`, `scale_eq_odd` ($x\tanh(|x|/\tau)$), `leaky_odd`.
  - `HouseholderOrthogonal`: Fast $O(k \cdot d)$ exact orthogonal transform via $k$ Householder reflections (ideal for GTX 1080 Ti; avoids $O(d^3)$ Cayley solve).
  - `CayleyOrthogonal`: Exact $O(d)$ via Cayley map $(I - A)(I + A)^{-1}$ for small-to-medium $d \le 256$.
  - `InvolutionDecompLinear`: Applies $J$-involution decomposition $M = M_+ + M_-$ so visible and dark weights can be inspected and controlled independently.
  - `HyperbolicBoost`: Exact $O(n,n)$ cross-sector Lorentz boost $c = \cosh\theta, s = \sinh\theta$ with bounded learnable $\theta = \theta_{\max}\tanh(\alpha)$ and exact `.inverse()`.
  - `ReversibleSequential`: $O(1)$-activation-memory custom autograd wrapper for any sequence of blocks implementing `forward(p, c)` and `inverse(p_out, c_out)`.
- **New Architecture Replacements**:
  - `DualSectorMLP`: Replaces Fully Connected / MLP (zero normalization; configurable activation, boost, Householder/Cayley/Involution mixing, optional reversible backprop).
  - `DualDoorConvNet`: Replaces CNN (spatial Depthwise-Separable / 2D Conv inside `NowDoor`/`PastDoor` + channel `HyperbolicBoost` + `PixelUnshuffle` lossless downsampling).
  - `DualDoorSeqNet`: Replaces Transformer (strictly causal multi-scale dilated conv + gated causal linear/Krein token mixer inside `NowDoor`, nonlinear channel mixer + hyperbolic boost inside `PastDoor`; zero LayerNorm).
- **Matched Traditional Baselines**:
  - `StandardMLP` (`norm`: `layernorm` | `batchnorm` | `rmsnorm` | `none`)
  - `StandardResNetCNN` (`norm`: `batchnorm` | `groupnorm` | `none`)
  - `StandardTransformer` (`norm`: `layernorm` | `rmsnorm` | `none`)

## Validation Procedure

After any edit to [dsc_modules.py](./scripts/dsc_modules.py), run the smoke & reversibility verification suite on GTX 1080 Ti:

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-arch-design/scripts/verify_modules_smoke.py --device cuda
```

Confirm that:
1. All 6 architectures (`DualSectorMLP`, `DualDoorConvNet`, `DualDoorSeqNet` + 3 baselines) execute forward and backward passes cleanly in FP32 on CUDA.
2. Exact forward-inverse reconstruction error of reversible blocks is $< 10^{-5}$ in FP32.
3. `ReversibleSequential` custom-autograd parameter gradients match standard PyTorch autograd (cosine similarity $> 0.99999$).
4. `DualDoorSeqNet` passes strict causality verification (changing future token $t > t_0$ produces zero change at output position $t_0$).
