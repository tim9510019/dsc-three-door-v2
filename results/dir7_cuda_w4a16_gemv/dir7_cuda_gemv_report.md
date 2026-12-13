# Direction 7 (Milestone 2): SM 6.1 Packed W4A16 Fused GEMV & Zero-Sync C++/CUDA 128K Decode Report (GTX 1080 Ti)

## 1. Executive Summary
We eliminated the PyTorch W4 unpack memory bottleneck (`~4.2–4.6 GB/s`, `~0.94–1.08 tok/s`) on NVIDIA GTX 1080 Ti (Pascal SM 6.1, 484 GB/s spec / 322.7 GB/s measured D2D memcpy ceiling) in two progressive stages:
- **Stage 2A (`w4a16_gemv_sm61.cu` + `w4a16_driver_ext.cpp`)**: Implemented warp-cooperative vectorized packed W4A16 GEMV kernels (`w4a16_gemv_f16_w8_shmem` & `w4a16_gemv_f16_2r_w4_ldg`), coalesced W4A16 dequantization (`w4a16_dequant_f16`), and Split-S online-softmax Door 3 C2 readout (`door3_c2_readout_t1`). Standalone GEMV kernels hit **243.6 – 312.6 GB/s** (**75.5% – 96.9%** of measured D2D ceiling, **23.5x – 73.7x** over PyTorch unpack). End-to-end Python+CUDA GEMV reached `11.42 tok/s` at 512 (Standard) and `4.67–5.28 tok/s` up to `128K`, exposing `94–136 ms/tok` Python Door 2 dispatch + `82–95 ms/tok` eager micro-op launch overhead.
- **Stage 2B (Zero-Sync C++ Decode Loop `ThreeDoorCppRunner` + Fused `T=1` Kernels + Amortized 64-Token Flush)**: Fused `door1_clamp_f16`, `rms_norm_f16`, `add_rms_norm_f16`, `vec_add_f16`, `fused_j_swiglu_mul_f16`, `fused_rope_and_store_t1`, `fused_local_gqa_t1` (with atomic `imp_win` update), and `door3_c2_readout_t1_merge_combine_f16` into a zero-allocation C++ Driver API entrypoint (`ThreeDoorFastDecodeSession`). Sustained end-to-end 8B decode throughput surged to **`38.77 – 42.93 tok/s`** from `512` all the way to **`131,072` (128K) tokens** inside **`5,544.2 MB` peak VRAM** — a **`36.9x – 40.5x`** speedup over PyTorch Eager (`1.00–1.05 tok/s`) and **`35.9x`** faster at `128K` than Standard 4-bit's `8K` CUDA ceiling (`1.08 tok/s` before OOM at `16K`).

---

## 2. Part A — Standalone SM 6.1 Packed W4A16 Roofline (GTX 1080 Ti)
Raw hardware reference: `484.0 GB/s` spec / **`322.7 GB/s`** measured CUDA D2D `cuMemcpyDtoD` ceiling.

| Kernel / Linear Shape | Out x In (`M x K`) | Packed Size | PyTorch GEMV | CUDA GEMV | Speedup | Effective BW | % of D2D (322.7) | Coalesced Dequant Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q/o_proj` | `4096 x 4096` | `9.02 MB` | `2202.6 us` | **`38.80 us`** | **56.8x** | **243.6 GB/s** | 75.5% | 12.9x (`146.2 us`) |
| `k/v_proj` | `1024 x 4096` | `2.26 MB` | `534.8 us` | **`22.75 us`** | **23.5x** | 104.2 GB/s | 32.3% | 11.4x (`42.4 us`) |
| `gate/up_proj` | `14336 x 4096` | `31.54 MB` | `7183.0 us` | **`116.78 us`** | **61.5x** | **283.2 GB/s** | 87.7% | 13.8x (`494.1 us`) |
| `down_proj` | `4096 x 14336` | `31.54 MB` | `7182.9 us` | **`118.56 us`** | **60.6x** | **278.9 GB/s** | 86.4% | 12.5x (`539.7 us`) |
| `lm_head` | `128256 x 4096` | `282.06 MB` | `69696.4 us` | **`946.07 us`** | **73.7x** | **312.6 GB/s** | **96.9%** | 15.9x (`4385.2 us`) |
| `door3_c2_t1` (`S=2048`) | `32 heads x 128` | `—` | `256.1 us` | **`57.45 us`** | **4.46x** | `—` | `—` | `—` |

![SM 6.1 GEMV Roofline](file:///mnt/e/antiPlay/special/results/dir7_cuda_w4a16_gemv/fig1_gemv_roofline_sm61.png)

---

## 3. Part B — Real Meta-Llama-3.1-8B-Instruct Numerical Parity (`Zero-Awakening S=2048, sink=4`)

| Metric | PyTorch Eager | Python + CUDA GEMV | Full C++/CUDA Fused (`ThreeDoorFastDecodeSession`) |
|---|---:|---:|---:|
| Wiki Probe PPL | `4.6062` | `4.6155` | `step0_max_abs_diff = 0.0138` (4K PG19) |
| Clean Corpus PPL | `18.3176` | `18.3134` | First 16 greedy tokens match: **`100.0%`** (16/16) |
| PG19 Book0 (`4K`) PPL | `8.7380` | `8.7349` | 64-tok rollout match: `28.1%` (Door2 1-tok vs 64-tok flush cadence) |
| City-Guide `4K K=4` Multi-NIAH | **`4/4 (100%)`** | **`4/4 (100%)`** | **`4/4 (100%)`** (`ALPHA: 974897`, `BRAVO: 993722`, `CHARLIE: 955444`, `DELTA: 913412`) |

---

## 4. Part C — End-to-End Llama-3.1-8B Sustained Decode TPS & Peak VRAM (`512` to `128K`)

| Context | Std 4-bit PyTorch | Std 4-bit CUDA GEMV | Three-Door PyTorch | Three-Door Py+CUDA | **Three-Door C++ Fused (`128 dec`)** | **C++ Prefill TPS** | **C++ Peak VRAM** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `512` | `1.04 tok/s` | `11.42 tok/s` | `1.08 tok/s` | `4.87 tok/s` | **`42.93 tok/s`** (`23.29 ms`) | `378.7 tok/s` | `4737.6 MB` |
| `2,048` | `0.89 tok/s` | `3.88 tok/s` | `—` | `4.79 tok/s` | **`41.86 tok/s`** (`23.89 ms`) | `334.7 tok/s` | `5385.9 MB` |
| `4,096` | `0.74 tok/s` | `2.08 tok/s` | `1.00 tok/s` | `5.28 tok/s` | **`40.11 tok/s`** (`24.93 ms`) | `320.0 tok/s` | `5536.6 MB` |
| `8,192` | `0.56 tok/s` | `1.08 tok/s` | `—` | `4.67 tok/s` | **`41.35 tok/s`** (`24.18 ms`) | `313.9 tok/s` | `5539.3 MB` |
| `16,384` | `OOM_11GB` | `OOM_11GB` | `—` | `4.84 tok/s` | **`40.62 tok/s`** (`24.62 ms`) | `305.1 tok/s` | `5539.9 MB` |
| `32,768` | `OOM_11GB` | `OOM_11GB` | `—` | `5.28 tok/s` | **`40.39 tok/s`** (`24.76 ms`) | `303.4 tok/s` | `5540.4 MB` |
| `65,536` | `OOM_11GB` | `OOM_11GB` | `—` | `4.88 tok/s` | **`41.24 tok/s`** (`24.25 ms`) | `303.5 tok/s` | `5543.7 MB` |
| **`131,072` (128K)** | `OOM_11GB` | `OOM_11GB` | `1.05 tok/s` | `4.99 tok/s` | **`38.77 tok/s`** (`25.80 ms`) | **`303.6 tok/s`** | **`5544.2 MB`** |

![End-to-End 8B Decode TPS & Latency Breakdown](file:///mnt/e/antiPlay/special/results/dir7_cuda_w4a16_gemv/fig2_end2end_decode_tps_128k.png)

---

## 5. Part D — Per-Component CUDA Event Latency Profile

| Mode | Context | Unprofiled Wall ms/tok | 225x Linear GEMV | Door 2 Flush (Amortized) | Door 3 C2 Readout | Local Attn | Fused Micro / Py Dispatch | GEMV Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Py+CUDA (`eager`) | `4,096` | `315.37 ms` (hooked) | `67.72 ms` | `136.47 ms` | `16.31 ms` | (in other) | `94.87 ms` | `21.5%` |
| Py+CUDA (`eager`) | `131,072` | `245.98 ms` (hooked) | `55.99 ms` | `94.43 ms` | `13.93 ms` | (in other) | `81.62 ms` | `22.8%` |
| **C++ Fused** | `4,096` | **`24.48 ms`** (`40.86 tok/s`) | **`17.67 ms`** | **`1.58 ms`** | **`1.90 ms`** | **`1.82 ms`** | **`1.57 ms`** | **`72.2%`** |
| **C++ Fused** | `131,072` | **`24.65 ms`** (`40.57 tok/s`) | **`17.90 ms`** | **`1.69 ms`** | **`1.94 ms`** | **`1.84 ms`** | **`1.67 ms`** | **`72.6%`** |

Key finding: Phase 2B turned a 21–23% GEMV-bound Python interpreter loop into a **72.6% pure GDDR5X weight-streaming loop (`17.90 ms` raw weight reads out of `24.65 ms/tok`)**, sustaining `~39–43 tok/s` up to `128K` inside `5.54 GB` VRAM on a 2017 Pascal GTX 1080 Ti.
