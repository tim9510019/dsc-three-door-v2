# Mathematical Foundations of Dual-Sector Super-Conservation & Dual-Door Architectures

This reference codifies the exact mathematical structures derived from `/mnt/e/antiPlay/special/data/261128` and their extensions to deep neural networks.

## 1. Module I: $\mathbb{Z}_2$-Graded Involution Decomposition

Given an involution $J \in \mathbb{R}^{n\times n}$ with $J^2 = I_n$, any operator $M \in \mathbb{R}^{n\times n}$ admits the unique lossless decomposition:
$$
M = M_+ + M_-, \qquad
M_+ = \frac{1}{2}(M + J M J), \qquad
M_- = \frac{1}{2}(M - J M J)
$$
satisfying $J M_+ = M_+ J$ (visible / commuting parity-even sector) and $J M_- = -M_- J$ (dark-dual / anticommuting parity-odd sector).

- **Architecture implication**: In the original Lean 4 code (`DualSuperConservation.lean`), `J` is declared inside `DualSectorSystem` but unused in `dualStepForward`. Wiring $J$ into weight projections enables structured visible/dark parameter sharing and parity-selective routing.

## 2. Module II–IV: Indefinite Orthogonal Group $O(n,n)$ & Krein Super-Conservation

State pair $(x_+, x_-) \in \mathbb{R}^n \times \mathbb{R}^n$, Krein metric $\eta = \mathrm{diag}(I_n, -I_n)$:
$$
Q(x_+, x_-) = \|x_+\|_2^2 - \|x_-\|_2^2 = \begin{bmatrix} x_+ \\ x_- \end{bmatrix}^T \eta \begin{bmatrix} x_+ \\ x_- \end{bmatrix}
$$
Single linear step with $W_+, W_- \in O(n)$ and $c = \cosh\theta,\; s = \sinh\theta$:
$$
\begin{bmatrix} y_+ \\ y_- \end{bmatrix} =
\begin{bmatrix} c I_n & s I_n \\ s I_n & c I_n \end{bmatrix}
\begin{bmatrix} W_+ & 0 \\ 0 & W_- \end{bmatrix}
\begin{bmatrix} x_+ \\ x_- \end{bmatrix}
$$
Properties:
1. **Group membership**: $T \in O(n,n)$, $T^T \eta T = \eta$, $T^{-1} = \eta T^T \eta$, $|\det T| = 1$.
2. **Light-cone diagonalization**: Under $u = (x_+ + x_-)/\sqrt{2}$, $v = (x_+ - x_-)/\sqrt{2}$, we have $Q = 2 u^T v$ and the boost acts diagonally: $(u, v) \mapsto (e^{+\theta} u, e^{-\theta} v)$.
3. **Symmetry-breaking wave stabilization**: When $W_+ \neq W_-$, the light-cone rotation acquires off-diagonal mixing $\frac{1}{2}(W_+ - W_-)$ between $u$ and $v$:
   - Coherent $W_+, W_-$ alignment produces wave-modulated exponential surge (e.g. $5.22 \times 10^7$ over 1,000 layers).
   - Independent random $W_+^{(\ell)}, W_-^{(\ell)}$ suppresses Lyapunov growth from $O(\theta)$ down to $O(\theta^2)$ via hyperbolic random-walk cancellation.
4. **Catastrophic Cancellation Bound**: In floating point with machine epsilon $\epsilon_{\text{mach}}$ ($\approx 2.22\times 10^{-16}$ in FP64, $\approx 1.19\times 10^{-7}$ in FP32), evaluating $Q = E_+ - E_-$ incurs rounding error $\Delta Q \gtrsim \epsilon_{\text{mach}} \cdot \max(E_+, E_-)$. Thus FP32 loses $O(1)$ conservation fidelity once $E_\pm \gtrsim 10^7$.

## 3. Dual-Door Involutory Nonlinear Coupling (`NowDoor` / `PastDoor`)

From `物理級-加密.docx`:
$$
\Phi_{\text{now}}(P, C) = \big(P,\; -C + f(P)\big), \qquad
\Phi_{\text{past}}(P, C) = \big(-P + g(C),\; C\big)
$$
Properties:
1. **Self-Inverse (Involution)**: $\Phi_{\text{now}}^2 = \mathrm{Id}$ and $\Phi_{\text{past}}^2 = \mathrm{Id}$ for **arbitrary** $f, g$ (no invertibility or orthogonality restriction on $f, g$).
2. **Strict Volume Preservation**:
   $$\det J_{\text{now}} = (-1)^d, \quad \det J_{\text{past}} = (-1)^d, \quad \det J_{\text{past}\circ\text{now}} = +1$$
3. **Isometric Init**: At $f = g = 0$, $\Phi_{\text{past}}\circ\Phi_{\text{now}} = -I_{2d}$, with unit-modulus eigenvalues $|\lambda| = 1$, giving exact gradient-norm preservation at initialization without LayerNorm/BatchNorm.
4. **Nonlinearity Taxonomy for Extreme Values in FP32**:
   - **Superlinear ($\sigma(x) = x|x|$)**: Degree-$2^{2L}$ double-exponential growth; exact over $\mathbb{Z}$ (`object`), overflows FP32 at Layer 2 for $|x| \ge 10^4$.
   - **Sublinear / Bounded (`asinh`, `sign(x)*log1p(|x|)`, `tanh`)**: Never overflows even at $|x| = 10^8$ over 100+ layers; **however**, suffers from **Mantissa Masking** in FP32 when $|f(P)| / |C| < \epsilon_{\text{fp32}} \approx 1.19\times 10^{-7}$, causing `-C + f(P)` to silently round to `-C`.
   - **Asymptotically Linear / Scale-Equivariant Odd (`scale_eq_odd`: $x \cdot \tanh(|x|/\tau)$ or `silu` / odd-swish / leaky-odd)**: Keeps $|f(P)| = O(|P|)$ across $10^{-6} \to 10^8$, preventing both double-exponential overflow and mantissa masking when weights are spectrally calibrated!
   - **Metrics to monitor**: Effective Nonlinear Update Ratio $r_{\text{nl}} = \frac{\|f(P)\|_2}{\|C\|_2 + \epsilon}$. Healthy regime in FP32: $10^{-4} \lesssim r_{\text{nl}} \lesssim 10^1$. If $r_{\text{nl}} < 10^{-6}$, mantissa masking is active; if $r_{\text{nl}} > 10^2$, instability/explosion risk is high.
