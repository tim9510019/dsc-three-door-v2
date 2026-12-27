# SUPERNOVA Reviewer Defense & Go/No-Go Checklist

1. **No Shared Learning Rate**: Arm 0, Arm 1, and Arm 2 MUST perform independent log-grid LR (and $\eta$/$\alpha_{\text{seed}}$) sweeps in Phase 1 before Phase 2.
2. **Equal Raw Bytes AND Equal Active Wall-Clock**: Always show both axes side-by-side (`fig2_convergence_dual_axis.png`) and report unfused vs Triton-fused throughput honestly.
3. **Never Weaken Arm 0**: Arm 0 uses Llama-grade RoPE, RMSNorm, SwiGLU, Flash SDPA, weight-tied 32K ByteLevel BPE trained strictly on Train, Cosine LR, and Megatron TP=2.
4. **Strict Autograd Cut in Arm 2**: Every layer must detach inputs (`assert grad_fn is None` on both TP ranks), verified with real CUDA peak VRAM measurements.
5. **Strict Dual-GPU Thermal Safety**: Both GPU 0 and GPU 1 must stay strictly `< 90°C` throughout training and evaluation (`fig7_tp2_thermal_power_telemetry.png`).
