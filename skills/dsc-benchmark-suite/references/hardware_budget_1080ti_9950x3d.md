# Hardware Budget & Experimental Scope: AMD Ryzen 9 9950X3D + NVIDIA GTX 1080 Ti

Measured baseline on this workstation:
- **GPU**: NVIDIA GeForce GTX 1080 Ti — **11,264 MiB VRAM**, Pascal Compute Capability **6.1** (no Tensor Cores, no native BF16), PyTorch 2.1.2+cu121
  - FP32 GEMM: **9.59 TFLOPS** (Primary training & benchmark precision)
  - FP16 GEMM: **10.17 TFLOPS** (Internal FP32 emulation on Pascal; **DO NOT USE** for extreme-value research — overflows at $65{,}504$!)
  - FP64 GEMM: **0.365 TFLOPS** (Slower than CPU!)
- **CPU**: AMD Ryzen 9 9950X3D — **16 Cores / 32 Threads**, **96 MiB 3D V-Cache**, **109 GiB System RAM**
  - FP64 GEMM (16T): **0.443 TFLOPS** (**21% faster than 1080 Ti FP64!**)
  - FP32 GEMM (16T): **0.900 TFLOPS**

## Safe Compute & VRAM Envelopes (GTX 1080 Ti, FP32, Target < 9.5 GB Peak VRAM)

| Arena | Recommended Models | Params | Batch / Seq | Est. Peak VRAM | Typical Run Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FC / Extreme Stress** | `DualSectorMLP` vs `StandardMLP` (L=6–64, d=128–512) | 0.1M – 15M | B=128–512 | 0.2 – 2.0 GB | 15 sec – 3 min |
| **Ultra-Deep Reversible** | `DualSectorMLP` (`reversible_backprop=True`, L=128–1024, d=256) | 8M – 64M | B=64–128 | **0.8 – 2.5 GB** ($O(1)$ act!) | 1 – 5 min |
| **CNN Vision** | `DualDoorConvNet` vs `StandardResNetCNN` (CIFAR-10/100, $32\times 32$) | 0.5M – 12M | B=64–128 | 1.5 – 5.5 GB | 3 – 25 min |
| **Sequence / LM** | `DualDoorSeqNet` vs `StandardTransformer` (L=4–12, d=128–384) | 1M – 25M | B=32–64, T=128–512 | 2.0 – 8.0 GB | 2 – 35 min |
| **Long Context (T=1024–2048)** | `DualDoorSeqNet` ($O(T)$ + reversible) vs Transformer ($O(T^2)$ OOMs early!) | 2M – 15M | B=8–16, T=1024–2048 | 2.5 – 7.5 GB | 5 – 30 min |

## Experiment Tiers

1. **Tier 0 (Smoke / Hypothesis Check, 15–60 sec)**: Verify math, gradient flow, extreme-value survival, and small synthetic convergence.
2. **Tier 1 (Controlled A/B Deep Dive, 2–10 min)**: Train DSC vs Normalized Baseline vs Unnormalized Baseline with `--run-audits` enabled; inspect activation telemetry, parameter spectra, and automated diagnostic report.
3. **Tier 2 (Publication-Grade Multi-Seed, 20–60 min)**: 3 seeds on real CIFAR-10 / WikiText-2 / Long-Range Associative Recall + full OOD scale-shift stress curves.

## Offload Rules for 9950X3D + 1080 Ti

- Always offload **SVD, Jacobian eigendecomposition, Linear CKA, FP64 conservation verification, and arbitrary-precision integer (`object`) tests** to the 9950X3D CPU.
- Always call `torch.cuda.empty_cache()` and `torch.cuda.reset_peak_memory_stats()` between benchmarked models so VRAM measurements are uncontaminated.
- Keep `num_workers=4` (not 32) for PyTorch DataLoaders to avoid excessive IPC overhead while saturating the 1080 Ti.

## Memory Overflow & WSL2/WDDM Prevention Policy

1. **Actual Usable GTX 1080 Ti VRAM**: Windows desktop WDDM already occupies `~1.0–1.3 GB` of the `11,264 MiB` VRAM, leaving `~9.8–10.2 GB` free. Static `0.84` (`9.46 GB`) caps leave too little WDDM headroom and risk spillover/OOM. Always use `memory_guard.install_memory_guard()` (`hard_vram_limit_mb=8500.0`, `wddm_headroom_mb=1024.0`, `max_vram_fraction=0.78`) to compute a dynamic WDDM-safe cap from live `torch.cuda.mem_get_info()`.
2. **WSL2 `.wslconfig` (`111 GB RAM / 1 GB swap`) Cliff & `RLIMIT_AS` Pitfall**: Never use `resource.setrlimit(RLIMIT_AS, ...)` with CUDA/PyTorch because CUDA UVA maps >100 GB of virtual address space even when physical RSS is <1 GB. Instead, guard physical `VmRSS` (`max_rss_gb=32.0`, `hard_rss_gb=48.0`) and system `MemAvailable` (`min_sys_avail_gb=16.0`, `hard_min_sys_avail_gb=10.0`) via `memory_guard.py` (in-process watchdog + external supervisor `python3 memory_guard.py --max-rss-gb 32 --min-avail-gb 16 -- <cmd>`).
3. **Zero-Copy SSB Views & Per-Layer State Release**: In `ThreeDoorDSC4BitLayer._door2_evict_ssb_holo`, `c2_vac_vis` and `c2_vac_holo` fields `("k", "v", "sc", "sal", "ku", "pos")` must remain zero-copy slice views into the contiguous `c2_*` tensors. In `Llama31Model4Bit.forward_logits`, release each layer's previous chunk state immediately (`states[li] = None` before updating `states[li] = nst`).
