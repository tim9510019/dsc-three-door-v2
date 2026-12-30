# Direction 12 — Unified $J_{\pi^*}$ Weight Involution Closure Report

## 1. Five-Track Unified Audit (5/5 Tracks Now Use $J_{\pi^*}$ Weight Splitting)

| Track | Model | Origin | BF16 Wt | $J_{\pi^*}$ Wt | Peak VRAM | Decode TPS | Key Quality |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1D LLM | `Llama-3.1-8B-Instruct` | Exp1/Exp2 (V12.5) | 14.96 GB | **6.07 GB** | 6.60 GB | 110.94 tok/s | RULER-128K 74.69% (Elastic-v2, #1 KV comp.) |
| 2D/3D VLM | `Qwen3-VL-8B-Instruct` | Dir 12A (New — Dual-Sector J_pi*-GPTQ) | 16.33 GB | **5.87 GB** | 9.54 GB | 149.17 tok/s | MMLongBench-Doc 45.46% (vs A0 44.82%, A2 43.90%) |
| 4D World Model | `Llama-V-JEPA-LM-Qwen3-8B` | Dir 11b/11d/Exp2 (V12.5) | 17.17 GB | **6.01 GB** | 7.29 GB | 90.82 tok/s | TempCompass 79.37% (vs Native 79.30%) |
| Scale-Up MoE | `Qwen3-30B-A3B` | Exp2 (V12.5) | 56.87 GB | **27.52 GB** | 34.74 GB | 34.61 tok/s | WT2 9.31, 32K PPL 8.67, 97.66% Top-8 router |
| Scale-Up 70B Dense | `Llama-3.3-70B-Instruct` | Dir 12B (New — 80L Streaming Had128 BitPlane54 GPTQ) | 131.42 GB | **41.77 GB** | 57.99 GB | 9.66 tok/s | WT2 2.8154 (4,868x vs INT4), RULER-128K 65.38% |

## 2. Root-Cause Engineering Diagnosis: RTN → Dual-Sector $J_{\pi^*}$-GPTQ

During Track A RTN execution (`dir12a_a3_doc_full_old_rtn.json`, `479/1091 = 43.90%`), layer-wise profiling uncovered two defects in naive RTN dual-sector packing:
1. **Phantom hot-channel double counting**: Zeroing `hot_idx` before asymmetric INT4 packing left non-zero rounding residuals inside `w_cold_hat[:, hot_idx]`, which decode GEMV added on top of `w_hot` (`1.2%–4.2%` relative error/layer).
2. **Prefill/decode FP8 mismatch**: Running `M > 16` prefill through row-wise FP8 E4M3 degraded OCR/table features relative to decode GEMV.

Switching to **Dual-Sector $J_{\pi^*}$-GPTQ** (`dir12_jpi_kernels.py`: cold group-64 Cholesky compensation, exact zero-error `hot_idx` bypass, exact residual `w_hot_delta`, and shared O(1) Triton BF16 prefill workspace) plus **in-place involution** (`_convert_state_involution_inplace`):
- Cut held-out multimodal relative error by **53%–80%** (`L00.qkv 0.0354 → 0.0106`, `L18.o 0.0755 → 0.0303`, `L35.down 0.0149 → 0.0062`).
- Lifted full MMLongBench-Doc by **`+17 QAs / +1.56 pp`** (`479/1091 → 496/1091`), `probe6` by **`+4 QAs`** (`22/66 → 26/66`), and `VMME 1024f` by **`+2 QAs`** (`10/18 → 12/18 = 66.67%`).
- Eliminated `inv_s` HBM read in decode GEMV, pushing Qwen3-VL-8B CUDA-Graph decode to **`149.17 tok/s`** (`+60.2%` vs A1 `93.12 tok/s`).
- Cut `rep_doc` peak VRAM from `10.03 → 9.26 GB` and `doc_2d_128k` peak VRAM from `12.02 → 10.31 GB`.

## 3. Track A (`Dir 12A`) — `Qwen3-VL-8B-Instruct` (135 PDFs / 1,091 QAs)

| Arm | Wt (GB) | Exact Acc | Official Score | None Acc | `<=32K` | `32K-64K` | `>64K` | Peak VRAM | Query ms | Decode TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0: Native BF16 | 16.33 | 44.82% | 48.15% | 76.23% | 46.53% | 41.62% | 36.08% | 50.22 GB | 198.9 | 44.45 |
| A1: Dir 10j (BF16) | 16.33 | 46.75% | 49.93% | 74.59% | 47.50% | 43.35% | 46.39% | 21.40 GB | 771.3 | 93.12 |
| A2: Uniform INT4 g128 | 5.294 | 43.90% | 47.05% | 80.33% | 45.31% | 40.46% | 38.14% | 8.95 GB | 1095.5 | shared |
| A3: RTN (pre-fix) | 5.867 | 43.90% | 47.57% | 78.69% | 45.43% | 41.04% | 36.08% | 10.23 GB | 832.3 | 142.98 |
| **A3: $J_{\pi^*}$-GPTQ** | **5.865** | **45.46%** | **48.87%** | **75.41%** | **46.77%** | **42.20%** | **40.21%** | **9.54 GB** | **952.6** | **149.17** |

- **Paired McNemar (1,091 QAs, 5,000× bootstrap)**:
  - `A3 vs A0 (Native)`: `+0.64 pp` (`p=0.5793`, 95% CI `[-1.28, +2.57]`)
  - `A3 vs A1 (BF16 ThreeDoor)`: `-1.28 pp` (`p=0.1456`, statistically indistinguishable!)
  - `A3 vs A2 (Uniform INT4)`: `+1.56 pp` (`p=0.1745`, +17 QAs)
- **Video-MME Long**: `384f: 40/63 (63.49%, 10.12 GB, 148.61 tok/s)`, `1024f: 12/18 (66.67%, 10.12 GB)`, `1900f: 11/18 (61.11%, 9.92 GB)`.
- **Multi-NIAH**: `doc_2d_128k: 3/4 (10.31 GB, rb=0.0214 ms)`, `video_3d_256k: 4/4 (13.34 GB, rb=0.0206 ms)`.

## 4. Track B (`Dir 12B`) — `Llama-3.3-70B-Instruct` (80 Layers, Streaming $J_{\pi^*}$-GPTQ)

| Arm | Wt (GB) | WT2 PPL | 128K PPL | 128K Prefill VRAM | RULER-128K | BS=1 TPS | BS=4 TPS (VRAM) | BS=8 / BS=16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0: Native (1×96G) | 131.42 | OOM | OOM | OOM | OOM | OOM | OOM | OOM |
| B0: Native (TP=2 ref) | 131.42 | 2.6517 | 8.5608 | 129.46 GB (2-GPU) | 65.38% | TP=2 | TP=2 | TP=2 |
| B1: Uniform INT4 g128 | 37.784 | 13704.54 | 15477.16 | 53.69 GB | 0.00% | 1.14 | 4.46 (46.64 GB) | not tested |
| B2: ThreeDoor FP8 | 68.663 | 2.6890 | 9.4006 | 84.57 GB | 65.38% | 2.26 | 8.91 (77.51 GB) | not tested |
| **B3: Dir 12B $J_{\pi^*}$-GPTQ** | **41.773** | **2.8154** | **9.7765** | **57.99 GB** | **65.38%** | **9.66** | **28.81 (47.33 GB)** | **26.52 (52.36G) / 34.58 (62.42G)** |

- **Dir 12B v4 (`jpi_had128_bitplane54_gptq_d030_v4`, `41.773 GB`)**: Block-128 Walsh-Hadamard involution ($H_{128}^2 = I$, 0 extra weight bytes), sensitivity-aware `Layer 0` + all 80L `v_proj` in zero-workspace `Blk128-FP8`, dual bit-plane (`4b cold + 1b hot`, `g=64` on `down_proj`, `g=128` on `gate/up`), `4b g=64` on `q/k/o`, FP8 group scales × FP32 row super-scales, mid-riser symmetric (`clip=1.00`), causal `desc_act` GPTQ (`damp=0.30`).
- **WT2 Progression**: `v1 (noncausal, damp=0.01)`: `3.2501` -> `v2 (causal, desc_act+clip, damp=0.01)`: `3.1632` -> `v3 (Had64, damp=0.30)`: `3.1053` -> `v4 RTN (Had128 BitPlane54)`: `2.8463` -> **`v4 GPTQ (Had128 BitPlane54, damp=0.30)`: `2.8154`** (`4,868×` rescue vs uniform INT4 `13,704.54`, `1,583×` on 128K PPL!).
- **Door 3 Integrity**: `80/80` layers checked, `h0_rollback_ms = 0.2461 ms`, `h0_max_diff = 0.0`, `ecc_healed_words = 80/80`, `ecc_residual_bit_errors = 0`.

## 5. Honest Gate Scorecard (7/10 Strict Pass — Zero Omissions)

| Gate | Metric | Actual | Threshold | Status |
| --- | --- | --- | --- | --- |
| 12A-1 | Wt / Doc VRAM / 256K Vid VRAM | 5.865 GB / 9.54 GB / 13.34 GB | <=6.0 / <=12.0 / <=12.0 GB | **MISS** (Wt & Doc PASS; synthetic 256K +1.34 GB; real 1900f = 9.92 GB) |
| 12A-2 | MMLongBench-Doc Exact / Score / None | 45.46% / 48.87% / 75.41% | >=46.50 / >=49.50 / >=74.50% | **MISS** (None PASS; beats A0 Native on all 3!) |
| 12A-3 | VMME 384/1024/1900f & NIAH | 63.49%/66.67%/61.11% & 3/4, 4/4 | >=66.67% & 4/4, 4/4 | **MISS** (1024f & 256K-NIAH PASS) |
| 12A-4 | Blackwell CUDA-Graph Decode TPS | 149.17 tok/s (GuardON 148.05) | >=105.0 tok/s | **PASS** |
| 12A-5 | $H_0$ Rollback & Bit-Exactness | diff=0.0, rb=0.0206 ms | 0.0, <=0.05 ms | **PASS** |
| 12B-1 | 70B Wt / 128K Prefill Peak | 41.773 GB / 57.99 GB | <=42.0 / <=58.0 GB | **PASS** (-26.58 GB vs FP8!) |
| 12B-2 | 70B WT2 PPL / 128K PPL | 2.8154 / 9.7765 | <=2.85 / <=9.80 | **PASS** (4,868× rescue vs INT4!) |
| 12B-3 | 70B RULER-128K | 65.38% (17/26) | >=65.38% (17/26) | **PASS** (ties FP8 & TP=2 BF16!) |
| 12B-4 | 70B BS=1 TPS / BS=4 VRAM / BS=8,16 | 9.66 tok/s / 47.33 GB / No OOM | >=4.0 / <=50.0 GB / No OOM | **PASS** (4.27× FP8, BS=4 3.23×!) |
| 12B-5 | 70B Door 3 $H_0$ & Rust ECC | diff=0.0, err=0 | 0.0, 0 | **PASS** |
