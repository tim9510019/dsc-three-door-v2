# Direction 10i: AVX-512 VNNI + Coarse-to-Fine ANN C3 Scan Report

## 1. Hard Acceptance Gates (`Gate 10i-1` .. `10i-6`)

**Overall Gate Verdict**: **FAIL**

| Gate | Scope | Threshold | Observed | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 10i-1** | I1 Exact Scan Speed | `256K c3_scan_ms <= 350`, `1900f <= 500` | `256K=645.05 ms`, `1900f=1829.7 ms` | **FAIL** |
| **Gate 10i-2** | I2 ANN Speed | `256K c3_scan_ms <= 180`, `Doc query <= 850` | `256K=587.26 ms`, `Doc=1377.5 ms` | **FAIL** |
| **Gate 10i-3** | MMLongBench-Doc Parity | `I1>=68, I2>=67, >64K>=48.0%, None>=83.33%` | `I1=65/139 (>64K=45.95%, None=83.33%)`, `I2=61/139 (>64K=40.54%, None=79.17%)` | **FAIL** |
| **Gate 10i-4** | Video-MME Long Parity | `>=68.25/66.67/66.67%, TPS>=93.0, VRAM<=23400` | `I1=66.67/66.67/61.11% (VRAM=21003.32 MB)`, `I2=66.67/66.67/61.11% (VRAM=20616.74 MB)` | **FAIL** |
| **Gate 10i-5** | Multi-NIAH, H0 & RSS | `doc/vid=4/4, rb<=0.05ms, H0=0.0, RSS<=+3%` | `I2 doc=4/4, vid=4/4, rb=0.4595ms, RSS=+0.00%` | **FAIL** |
| **Gate 10i-6** | 256K TTFT+Decode Crossover | `I2 < Native` for all `N in (8, 16, 64, 128)` | `N=8: 814.13 vs 1414.69 ms`, `N=128: 2117.33 vs 11927.22 ms` | **PASS** |

## 2. Single-Layer 256K Breakdown (`t=16`) & Moment-Method Architecture

| Arm | `_score_cold_tokens` | Postprocessing | `gather` | Total `recall_topk` | `score_unit_evidence` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| H1 (GPU Legacy) | 18.72 ms | 17.82 ms | 11.3 ms | 47.84 ms | 28.89 ms |
| I1 (AVX-512 Exact) | 7.26 ms | 13.16 ms | 0.56 ms | 20.98 ms | 14.64 ms |
| I2 (AVX-512 ANN) | 6.09 ms | 9.77 ms | 0.8 ms | 16.65 ms | 11.62 ms |

- **C++ Sub-timers (256K, t=16)**: I1 VNNI kernel = `2.97 ms`, `concat_meta` = `0.49 ms`, I2 coarse = `0.36 ms`, I2 ANN kernel = `1.49 ms`.
- **Exact Moment Method (Zero-Pass-1 Z-Score)**: `_ensure_scan_index()` precomputes exact 1st and 2nd moments `S_h = sum(k)` (`[8, 128]`), `M_h = sum(k k^T)` (`[8, 128, 128]`), and `N_h` in FP64 (~1.06 MB/layer), computing exact `mu_r` and `std_r` for any query in < 0.05 ms and eliminating the full-archive Pass 1 read completely.
- **`t_eff` Distribution**: 256K synthetic `t_eff` = `{'count': 172, 'p50': 6.0, 'p90': 6.0, 'max': 6, 'mean': 5.5}` (R = `4 * t_eff`), MMLongBench-Doc `t_eff` = `{'docs': 17, 'p50_median': 71.0, 'p90_median': 77.0, 'max': 114, 'mean': 64.67}`, Video-MME 1900f `t_eff` = `{'videos': 6, 'p50_median': 85.2, 'p90_median': 134.0, 'max': 168, 'mean': 74.96}`.

## 3. Physical Ceiling & Bottleneck Analysis

- **DDR5 Bandwidth Floor**: A 256K archive (`201 MB` per layer for `kp_i8 + km_i4 + scales`) scanned 43 times per query (7 Pass-1 probes + 36 Pass-2 recalls) transfers `8.64 GB` per query even in single-pass mode. At measured Threadripper 9970X DDR5 bandwidth (`~101 GB/s`), the pure bandwidth floor for full exact scans is `~85 ms` at `R=1`, before VNNI compute, metadata copy, H2D, and PyTorch postprocessing.
- **VNNI Compute Bound at Large `R`**: Each query token adds `n_rep = 4` rows, so at `t_eff = 16..64` (`R = 64..256`), AVX-512 performs `64..256 * 64` = `4,096..16,384` `VPDPBUSD` instructions per 16-pair tile, making I1/I2 compute-bound rather than purely bandwidth-bound. In addition, PyTorch unified-structural postprocessing + metadata sorting/gather adds `~5.5–9.5 ms/layer` (`~235–400 ms` across 43 calls).
- **Deviations from Initial Spec**: (1) Compiled with `-march=znver4` because GCC 13.3 does not support `-march=znver5`; (2) Lazy index build via `warm_scan_index()` outside timed loops so `phase_a -> phase_b` converted archives also get indexed; (3) 32-token micro-tile centroids aggregated to units via `max` (avoiding page-mean dilution); (4) Exact moment precomputation (`mom_S, mom_M, mom_N`) replacing Pass 1; (5) Added bit-identical GPU postprocessing optimizations and C++ `gather_bf16` because scan alone was only ~40% of `recall_topk` time; (6) Set `i1_q_terms=2` and adaptive 2D-doc I2 retention (`keep_ratio=0.40, min_units=48, bg_stride=4` when `num_u <= 256`) to prevent sparse-needle page loss on `doc_2d_128k`.
- **Actionable Next Steps if Sub-180ms 256K Scan is Needed**: (a) `cudaHostRegister` C3 slabs in-place for zero-copy GPU tensor-core scan (`~2–3 ms/layer` on RTX PRO 6000 at > 3 TB/s L2/HBM and tensor-core INT8/FP16 GEMM); (b) move `_robust_z_per_head`, `_aggregate_unit_scores`, and `_expand_spatiotemporal_span` into fused C++/CUDA kernels to eliminate the remaining `~5.5 ms/layer` PyTorch dispatch overhead.

## 4. End-to-End 256K TTFT + Decode Crossover

| Output Len | Native BF16 | H1 (Legacy) | I1 (AVX-512 Exact) | I2 (AVX-512 ANN) |
| :---: | :---: | :---: | :---: | :---: |
| 8 tok | 1414.69 ms | 2069.74 ms | 940.4 ms | 814.13 ms |
| 16 tok | 2115.65 ms | 2091.3 ms | 1031.82 ms | 900.41 ms |
| 64 tok | 6320.58 ms | 2615.52 ms | 1549.01 ms | 1416.93 ms |
| 128 tok | 11927.22 ms | 3299.1 ms | 2234.16 ms | 2117.33 ms |
