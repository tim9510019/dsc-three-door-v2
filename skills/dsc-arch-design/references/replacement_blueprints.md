# Blueprints for Replacing FC, CNN, and Transformer with Dual-Sector / Dual-Door Architectures

## 1. Unified Core Block Pattern

Every replacement architecture splits its latent state into two equal-dimensional dual sectors $(P, C)$ (Visible / Present $P$, Dark-Dual / Causal Shadow $C$) and iterates:
1. **NowDoor (Involutory Coupling)**:
   $$C' = -C + \mathcal{F}(P)$$
2. **PastDoor (Involutory Coupling)**:
   $$P' = -P + \mathcal{G}(C')$$
3. **Optional $O(n,n)$ Hyperbolic Boost + Sector Orthogonal Mixing**:
   $$(P'', C'') = B(\theta)\,\big(W_+ P',\; W_- C'\big), \qquad \theta = \theta_{\max}\tanh(\alpha)$$

**Initialization rule (Zero-Norm Deep Stability)**:
- Initialize the output projection of $\mathcal{F}, \mathcal{G}$ with small scale (e.g., $\gamma_{\text{init}} = 0.05 / \sqrt{L}$ or zero-init residual gate) and $\alpha = 0 \implies \theta = 0$.
- At step 0, each block acts as $-I_{2d}$ (unit-modulus eigenvalues $|\lambda|=1$), guaranteeing exact isometric signal and gradient flow across hundreds of layers with **zero LayerNorm / BatchNorm**.

## 2. Replacing Fully Connected (MLP) → `DualSectorMLP`

| Traditional FC / MLP | `DualSectorMLP` Equivalent |
| :--- | :--- |
| $h_{\ell+1} = \mathrm{Act}(\mathrm{LN}(W h_\ell + b))$ | `NowDoor` + `PastDoor` with linear/bottleneck projections $\mathcal{F}, \mathcal{G}$, odd activation $\sigma$, optional `HyperbolicBoost` & `HouseholderOrthogonal` |
| Information loss & rank collapse if no LN | Volume-preserving ($\det J = +1$) and exactly reversible backbone |
| Saturates or blows up on $10^6$ inputs | Preserves extreme carrier scale via reflection path while modulating nonlinear coupling |

- **Design tip on 1080 Ti**: Use `HouseholderOrthogonal(k=4)` instead of `CayleyOrthogonal` for $d > 128$: $O(k d)$ vector ops vs $O(d^3)$ LU solve gives $>10\times$ speedup with exact orthogonality $\|W^T W - I\| \approx 10^{-7}$.

## 3. Replacing CNN → `DualDoorConvNet`

| Traditional CNN (ResNet) | `DualDoorConvNet` Equivalent |
| :--- | :--- |
| `Conv2d → BatchNorm → ReLU → Conv2d + skip` | `NowDoor`: Depthwise $3\times 3$ + Pointwise $1\times 1$ Conv on $\sigma(P)$;<br>`PastDoor`: Depthwise $3\times 3$ + Pointwise $1\times 1$ Conv on $\sigma(C')$;<br>Channel-wise `HyperbolicBoost` across $(P, C)$ |
| Strided Conv / MaxPool (lossy downsampling) | **`PixelUnshuffle(2)`** (Space-to-Depth: $C \to 4C, H/2, W/2$) — **100% lossless & volume-preserving** across spatial scales! |
| BatchNorm needed for >20 layers | Zero BatchNorm/GroupNorm needed; batch-size-1 invariant! |

## 4. Replacing Transformer → `DualDoorSeqNet`

A Transformer block alternates **Token Mixing (Self-Attention)** and **Channel Mixing (FFN)** wrapped in Pre-LN residuals. In `DualDoorSeqNet`, this maps directly onto the dual doors without LayerNorm or $O(T^2)$ Softmax attention:

| Traditional Transformer | `DualDoorSeqNet` Equivalent |
| :--- | :--- |
| Pre-LN + Multi-Head Causal Self-Attention ($O(T^2)$) | **`NowDoor` (Causal Token Mixer)**: Left-padded Multi-Scale Dilated Causal Depthwise Conv1d + Gated Causal EMA/Cumulative Linear Mixing (strictly causal, $O(T)$ memory/compute, zero Softmax saturation!) |
| Pre-LN + Position-wise FFN | **`PastDoor` (Channel Mixer)**: Pointwise nonlinear expansion/contraction + `HyperbolicBoost` across $(P, C)$ |
| Positional Encoding | Implicitly encoded by causal conv receptive fields + optional RoPE/sinusoidal injection at stem |
| $O(L \cdot T \cdot d)$ activation memory | Optional `ReversibleSequential` yields **$O(1)$ depth activation memory** on 11 GB GTX 1080 Ti |

### Note on Associative Recall / In-Context Retrieval
Pure convolution/EMA token mixers excel at local + exponentially decaying context, while sharp content-based lookup (e.g., Induction Heads / Associative Recall) benefits from multiplicative key-value gating. `DualDoorSeqNet` supports `mixer="causal_conv"` (pure local+dilated) and `mixer="gated_causal_kv"` (linear-time causal key-value state accumulation with odd-symmetric gating — still strictly reversible inside `NowDoor` and normalization-free!).
