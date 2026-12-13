# Automated Deep-Dive Diagnostic Rubric

Use this decision matrix to translate measured telemetry into architectural diagnoses.

| Diagnostic Flag | Trigger Condition | Mathematical Root Cause | Recommended Fix |
| :--- | :--- | :--- | :--- |
| **[RED] Catastrophic Cancellation** | FP32 Krein drift $> 10^{-2}$ OR $\sum_\ell \max|\theta_\ell| > 8.0$ | Non-compact $O(n,n)$ energy surge $E_\pm \gtrsim 10^7$ overwhelms 24-bit FP32 mantissa | Lower `theta_max` (e.g. `0.05–0.15`), alternate sign of $\theta_\ell$, or add orthogonal sector decoherence ($W_+ \neq W_-$) |
| **[RED] Double-Exponential Blowup** | Forward overflow at layer $\le 10$ on extreme inputs | Superlinear activation (`x*|x|`) yields degree-$2^{2L}$ growth | Switch from `x_abs_x` to `scale_eq_odd` ($x\tanh(|x|/\tau)$) or `asinh` / `log_odd` |
| **[YELLOW] FP32 Mantissa Masking** | `median_nl_to_carrier_ratio < 1e-6` at high input scales ($10^6\text{--}10^8$) | Bounded/log activation produces $O(1)$ update added to $O(10^8)$ carrier `-C`, lost to FP32 rounding | Switch to scale-equivariant odd activation (`scale_eq_odd`) or dual-scale gated coupling |
| **[RED] Representation Rank Collapse** | Final `normalized_effective_rank < 0.10` | Activations align onto 1D subspace (common in unnormalized MLPs or overly boosted $O(n,n)$) | Check $\theta_{\max}$, verify volume-preserving door initialization, reduce learning rate |
| **[YELLOW] Light-Cone Collapse** | Mean $|\cos(P, C)| > 0.85$ in deep dual-sector blocks | Visible $P$ and Dark $C$ sectors become collinear along $u = (P+C)/\sqrt{2}$, wasting 50% capacity | Enable symmetry-breaking orthogonal mixing (`ortho_mode="householder"`) so $W_+ \neq W_-$ rotates $u \leftrightarrow v$ |
| **[YELLOW] Boost Saturation** | `saturation_frac > 0.80` on `HyperbolicBoost` | Optimizer wants unbounded scaling beyond `theta_max` | Check if task requires larger output dynamic range at `head`, or slightly raise `theta_max` while monitoring FP32 drift |
| **[YELLOW] Spectral Over-Concentration** | Weight `powerlaw_alpha < 2.0` or `sv_max > 8.0` | Door couplers $\mathcal{F}, \mathcal{G}$ becoming ill-conditioned / memorizing | Add mild weight decay (`1e-3`) or spectral norm cap on door linear projections |
| **[GREEN] Reversible VRAM Win** | `DSC_ReversibleO1Mem` VRAM $< 0.5\times$ `DSC_StandardAutograd` at $L \ge 64$ | Exact bijective inversion unlocks $O(1)$ depth activation memory on 11 GB GTX 1080 Ti | Exploit saved VRAM to scale depth or sequence length beyond Transformer limits |
