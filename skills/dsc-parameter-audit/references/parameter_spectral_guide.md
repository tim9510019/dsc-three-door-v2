# Parameter Distribution, Spectral Geometry & Gradient Health Guide

## 1. Weight Spectral Diagnostics (SVD / HTSR)

For any 2D weight matrix $W \in \mathbb{R}^{m \times n}$ (or Conv2d reshaped to $(C_{\text{out}}, C_{\text{in}} k_H k_W)$) with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$ and eigenvalues $\lambda_i = \sigma_i^2$:

- **Spectral Norm $\sigma_1 = \|W\|_2$**: Controls local Lipschitz sensitivity of the door coupling $\mathcal{F}, \mathcal{G}$. If $\sigma_1 \gg 5$ in an unnormalized deep network, instability risk rises.
- **Condition Number $\kappa(W) = \sigma_1 / \sigma_r$**: High $\kappa$ indicates anisotropic stretching; orthogonal layers have $\kappa(W) = 1.0$.
- **Stable Rank $\mathrm{srank}(W) = \|W\|_F^2 / \|W\|_2^2 = \sum \sigma_i^2 / \sigma_1^2$**: Smooth, noise-robust measure of effective matrix dimensionality. If `srank` collapses to `~1–3` during training, the layer has collapsed to low-rank memorization.
- **Empirical Power-Law Tail Exponent $\alpha$** (inspired by Martin & Mahoney's Heavy-Tailed Self-Regularization): Fitting $\rho(\lambda) \propto \lambda^{-\alpha}$ on the upper spectral tail:
  - $\alpha > 6$: Random-like / undertrained (Marchenko-Pastur bulk).
  - $\alpha \in [2.0, 4.0]$: Well-trained, strongly correlated generalizing regime.
  - $\alpha < 2.0$: Over-concentrated / rank-collapse risk ("correlation trap").

## 2. DSC-Specific Geometric Audits

- **Orthogonality Defect**: $\delta_{\text{orth}}(W) = \|W^T W - I\|_F / \sqrt{n}$. Must stay $< 10^{-4}$ for `HouseholderOrthogonal` and `CayleyOrthogonal`.
- **$J$-Involution Visible / Dark Ratio**: For any square weight matrix $M$ under canonical parity involution $J = \mathrm{diag}(+I_{n/2}, -I_{n/2})$:
  $$M_+ = \frac{1}{2}(M + JMJ), \quad M_- = \frac{1}{2}(M - JMJ), \quad r_{J} = \frac{\|M_+\|_F}{\|M_-\|_F + \epsilon}$$
  - $r_J \approx 1.0$ means balanced intra-parity (visible) and cross-parity (dark) coupling.
  - Monitoring $r_J$ across training shows whether the model naturally breaks parity symmetry on a given task!
- **Hyperbolic Boost Angle $\theta$**: Inspect $\max|\theta|$ and saturation fraction $|\theta| > 0.9\,\theta_{\max}$. If $\sum_{\ell=1}^L \max|\theta_\ell| > 8.0$ in FP32, warn about catastrophic cancellation ($e^{2\times 8} \approx 8.9\times 10^6$).
- **Door Gates ($\alpha_f, \alpha_g$)**: Tracks how strongly the model opens `NowDoor` vs `PastDoor` at each depth.

## 3. Gradient Health Ratios

- **Grad-to-Weight Ratio**: $\|\nabla W\|_F / (\|W\|_F + \epsilon)$. Healthy range during active learning: $10^{-5}$ to $10^{-1}$.
- **Door Gradient Balance**: Ratio of `NowDoor` (`F`) gradient norm to `PastDoor` (`G`) gradient norm across depth; sustained $>100\times$ imbalance indicates one sector is starving.
