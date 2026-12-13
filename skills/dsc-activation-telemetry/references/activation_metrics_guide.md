# Activation Distribution & Representation Geometry Guide

This guide explains how to diagnose Dual-Sector / Dual-Door and traditional neural networks from activation telemetry.

## 1. Distribution Shape & Heavy-Tail Diagnostics

| Metric | Healthy Range | Failure Signature & Root Cause |
| :--- | :--- | :--- |
| `abs_max` / `std` vs depth | Smooth bounded growth or scale-preserving tracking of input scale | Exponential blowup ($>10^{10}$ in FP32) signals superlinear activation (`x|x|`) or unchecked $\theta$; collapse to $<10^{-6}$ signals vanishing/dead paths |
| `excess_kurtosis` | `[-1.0, +10.0]` on Gaussian inputs; higher on outlier inputs | Sudden jump to $>100$ on clean inputs indicates extreme activation spikes (like Transformer attention sink / outlier channels) |
| `outlier_ratio_5sigma` | `< 0.5%` on Gaussian inputs | Rapid growth across depth indicates instability or channel runaway |
| `near_zero_ratio` | `< 5%` for smooth odd activations | High ratio ($>30\%$) signals dead units (common in ReLU without BN) or vanishing carrier |

## 2. Representation Geometry (Rank & CKA)

- **Effective Rank (Roy & Vetterli 2007)**: Given centered activation matrix $X \in \mathbb{R}^{N \times D}$ with singular values $s_1 \ge \dots \ge s_r > 0$, let $p_i = s_i / \sum_j s_j$:
  $$\mathrm{EffRank}(X) = \exp\!\left(-\sum_{i=1}^r p_i \log p_i\right), \qquad \mathrm{NormEffRank} = \frac{\mathrm{EffRank}(X)}{\min(N, D)} \in (0, 1]$$
  - **Traditional No-Norm MLPs/Transformers** suffer rapid **Rank Collapse** ($\mathrm{NormEffRank} \to 1/D$) at depth because all tokens/samples align to the dominant singular vector.
  - **Volume-Preserving Dual-Door models** ($\det J = +1$) structurally resist global rank collapse; if $\mathrm{NormEffRank}$ still drops sharply, inspect `HyperbolicBoost` $\theta$ (excessive boost amplifies a single light-cone mode $u$).
- **Linear CKA (Centered Kernel Alignment)**: Measures rotational/scale-invariant similarity $\in [0, 1]$ between two layer representations $X, Y$:
  - **Self-CKA (layer $i$ vs layer $j$)**: Block-diagonal or smoothly decaying band indicates progressive feature refinement; near-1.0 everywhere indicates **identity/mantissa-masked stagnation** (layers are doing nothing!).
  - **Cross-CKA (DSC vs Traditional)**: Reveals whether DSC learns isomorphic representations to ResNet/Transformer or discovers fundamentally distinct dual-sector manifolds.

## 3. Dual-Sector Krein & Light-Cone Telemetry

For every dual-sector output `(P, C)` (corresponding to $(x_+, x_-)$):
- **Sector Energies**: $E_+ = \mathbb{E}[\|P\|_2^2]$, $E_- = \mathbb{E}[\|C\|_2^2]$, **Krein Invariant**: $Q = E_+ - E_-$.
- **Sector Cosine Similarity**: $\cos(P, C) = \frac{\langle P, C \rangle}{\|P\|\|C\|}$.
  - If $|\cos(P, C)| \to 1$, both sectors have collapsed onto a single null light-cone axis ($u$ or $v$), wasting half the network's representation capacity (**Light-Cone Collapse**)!
  - Healthy dual-sector models maintain $|\cos(P, C)| < 0.7$ across depth so the dark-dual sector carries genuinely complementary causal information.
