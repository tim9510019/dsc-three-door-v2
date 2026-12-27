# Ascent Sandwich Algorithm, Triton Fusion & Dual-GPU <90°C Thermal Guard

## Arm 2: Strictly Decoupled Ascent Sandwich + $O(M)$ Rewind

1. **No-Grad Forward**: Execute layers `0..L-1` under `torch.no_grad()`, storing only $M$ detached local segment boundary snapshots `(B, T, H_local, d_node)`.
2. **Top Target Anchor ("天上種子")**: Detach $S_L^+$, build ONLY the codec decode graph, update codec weights, compute $g_{\text{top}} = \partial \mathcal{L} / \partial S_L^+$, and retract $T_L^+ = \text{retract}(S_L^+ - \alpha_{\text{seed}} g_{\text{top}} / \text{rms}(g_{\text{top}}))$ onto the exact energy shell of $S_L^+$.
3. **Backward Ascent Unfolding (`l = L-1 .. 0`)**:
   - Rewind $S_{l-1} = F_l^{-1}(S_l)$ in FP32 (re-anchoring at Module-XI snapshot boundaries).
   - Ascent-unfold $T_{l-1} = F_l^{-1}(T_l)$ in FP32.
   - Theorem 11E Sandwich target: $S_l^* = (1-\eta) S_l + \eta T_l$.
   - **Strict Autograd Cut**: `detach()` inputs, `assert grad_fn is None` on ALL TP ranks, run ONLY layer `l`, compute local MSE against $S_l^*$, step local AdamW, and `zero_grad(set_to_none=True)` immediately!
   - Periodically measure contraction ratio $\rho = \|F_l^{\text{new}}(S_{l-1}) - T_l\| / \|S_l - T_l\|$ vs theoretical $(1 - \eta)$.

## Dual-GPU Thermal Hysteresis Policy (Hard Limit < 90°C)

Rank 0 polls BOTH GPU 0 and GPU 1 via zero-overhead NVML `ctypes` and broadcasts the action code in strict TP=2 lockstep via `dist.broadcast`:

| State | Trigger (`max(GPU0, GPU1)`) | Action |
| :--- | :--- | :--- |
| `NORMAL` | `< 78°C` | Full speed |
| `THROTTLE` | `78°C .. 82°C` | Both ranks sync + proportional sleep (`0.15s..0.60s`) |
| `PAUSE` | `>= 83°C` | Both ranks sync + sleep loop until BOTH GPUs `<= 74°C` |
| `EMERGENCY_ABORT` | `>= 88°C` | Save emergency checkpoint & raise `ThermalAbortError` before 90°C |

Active compute time (`active_compute_sec`) excludes thermal cooldown sleeps so Equal-Wall-Clock curves stay fair.
