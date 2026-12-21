# Direction 10j (Final): Exact BF16 Mainline (J2) + Large-R>256 Strict Video Switch (J3) Report

## 1. Hard Acceptance Gates (`Gate 10j-1` .. `10j-6`)

**Overall Gate Verdict**: **FAIL**

| Gate | Scope | Threshold | Observed | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 10j-1** | J1/J2 Precision & Parity | `0 flips vs H1; Doc>=68; Vid zero-regress` | `J1 diag=0/5 flips; J2 Doc=68/139 (flips=0), Vid=68.25/66.67/66.67% (flips=0)` | **PASS** |
| **Gate 10j-2** | C++ Fused Postproc | `40/40 exact; single-layer <= 1.0 ms` | `40/40 exact (max e_u_z=2.36e-4); J2 postproc=3.17 ms (C++ agg+sel=1.817 ms)` | **FAIL** |
| **Gate 10j-3** | J2 Exact Scan Speed | `256K c3_scan<=320 ms; 1900f<=500 ms` | `256K=271.16 ms; 1900f e1=1732.4 ms` | **FAIL** |
| **Gate 10j-4** | J3 QCluster Speed & Acc | `256K<=180 ms, Doc q<=850 ms, Doc>=68, >64K>=48%, None>=83.33%, Vid>=68.25/66.67/66.67%, TPS>=93.0` | `256K=264.39 ms, Doc q=1179.3 ms, Doc=68/139 (>64K=48.65%, None=83.33%, flips=0), Vid=68.25/66.67/61.11% (flips=1), TPS=93.1` | **FAIL** |
| **Gate 10j-5** | Multi-NIAH, H0, RB & Mem | `doc/vid=4/4, H0=0.0, rb<=0.05ms, RSS<=+3%, 1900f VRAM<=21500` | `J3 doc=4/4, vid=4/4, H0=0.0, rb=0.0222 ms, RSS=+0.00%, 1900f VRAM=20593.33 MB` | **PASS** |
| **Gate 10j-6** | 256K TTFT+Decode Crossover | `J2 & J3 < Native for N in (8, 16, 64, 128)` | `N=8: J2=552.44, J3=497.65 vs Nat=1415.49 ms; N=128: J2=1783.79, J3=1834.61 vs Nat=11953.77 ms` | **PASS** |

## 2. Locked J3 Large-R Switch & J1/J2 Precision Fix Summary

- **Locked `J3_CFG` (Large-`R` Video-Only Switch)**: `r_thresh=256`, `video_only=True`, `min_tokens=65536`, `K_q=32`, `top_m=8192`, `alpha=1.0`, `bg_sample=1024`, `n_outliers=4`.
- **J2 Mainline Upgrade**: 1-pass CCD-local L3-buffered exact `sc_f` FP64 vector moments (`schedule(static)` in both phases, `l3_cap=112 MB`, `vmulps` with `1/std`) eliminates the old `pre_moments` / `bf16stat` bias while keeping fast exact BF16 scanning.
- **`j1_diagnose` Live Audit** (`flips_j1=0/5`, `flips_j2=0/5`):
  - `2309.17421v2.pdf:Q[5]` (MATCH): `H1=True('JoooDeee')`, `J1=True('JoooDeee')`, `J2=True('JoooDeee')`
  - `3M_2018_10K.pdf:Q[0]` (MATCH): `H1=True('1,577')`, `J1=True('1,577')`, `J2=True('1,577')`
  - `PS_2018.01.09_STEM_FINAL.pdf:Q[2]` (MATCH): `H1=True('14')`, `J1=True('14')`, `J2=True('14')`
  - `Z9mOrNcX4j0:384f:629-3` (MATCH): `H1=True('A')`, `J1=True('A')`, `J2=True('A')`
  - `-yWE13LbFd4:1900f:751-1` (MATCH): `H1=True('B')`, `J1=True('B')`, `J2=True('B')`
- **Warmed Rollback Timing**: `j1_diagnose` measured `mean_rb = 0.021 ms` (`p99 = 0.0288 ms`); `256K` measured `J2 = 0.0242 ms`, `J3 = 0.0222 ms`.

## 3. Scan & End-to-End Comparison (H1 vs Dir 10i I1/I2 vs Dir 10j J2/J3)

| Metric | H1 (Legacy) | I1 (10i Exact) | I2 (10i ANN) | J2 (BF16+Fused) | J3 (QCluster+Fused) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 64K `c3_scan_ms` | 883.08 ms | 344.15 ms | 353.82 ms | 139.84 ms | 139.32 ms |
| 256K `c3_scan_ms` | 1959.87 ms | 645.05 ms | 587.26 ms | 271.16 ms | 264.39 ms |
| 256K `direct_index_ms` | 334.39 ms | 157.52 ms | 153.06 ms | 162.91 ms | 160.11 ms |
| Doc `mean_c3_scan_ms` | 842.31 ms | 577.88 ms | 503.16 ms | 320.46 ms | 314.68 ms |
| Doc `mean_query_ms` | 1844.1 ms | 1472.3 ms | 1377.5 ms | 1183.6 ms | 1179.3 ms |
| Doc Overall (139) | 68/139 (48.92%) | 65/139 (46.76%) | 61/139 (43.88%) | 68/139 (48.92%) | 68/139 (48.92%) |
| Doc `>64K` (74) | 48.65% | 45.95% | 40.54% | 48.65% | 48.65% |
| Doc `None` (24) | 83.33% | 83.33% | 79.17% | 83.33% | 83.33% |
| Video 384f (63) | 43/63 (68.25%) | 42/63 (66.67%) | 42/63 (66.67%) | 43/63 (68.25%) | 43/63 (68.25%) |
| Video 1024f (18) | 12/18 (66.67%) | 12/18 (66.67%) | 12/18 (66.67%) | 12/18 (66.67%) | 12/18 (66.67%) |
| Video 1900f (18) | 12/18 (66.67%) | 11/18 (61.11%) | 11/18 (61.11%) | 12/18 (66.67%) | 11/18 (61.11%) |
| 1900f `mean_e1_scan_ms` | 2614.6 ms | 1829.7 ms | 1121.2 ms | 1732.4 ms | 495.9 ms |
| 1900f Peak VRAM | 23389.48 MB | 21003.32 MB | 20616.74 MB | 20587.33 MB | 20593.33 MB |

## 4. Single-Layer 256K Breakdown (`t=16` and `t=64`)

| Config | Scan | Postproc | Gather | Total `recall_topk` | `score_unit_evidence` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| I1 (`t=16`, Dir 10i) | 7.26 ms | 13.16 ms | 0.56 ms | 20.98 ms | 14.64 ms |
| I2 (`t=16`, Dir 10i) | 6.09 ms | 9.77 ms | 0.8 ms | 16.65 ms | 11.62 ms |
| H1 (`t=16`) | 18.96 ms | 18.29 ms | 11.86 ms | 49.11 ms | 29.79 ms |
| J2 (`t=16`) | 5.38 ms | 3.17 ms | 0.76 ms | 9.31 ms | 7.74 ms |
| J3 (`t=16`) | 5.02 ms | 2.53 ms | 0.75 ms | 8.3 ms | 7.13 ms |
| J2 (`t=64`) | 22.31 ms | 2.88 ms | 0.75 ms | 25.95 ms | 27.66 ms |
| J3 (`t=64`) | 22.33 ms | 2.76 ms | 0.75 ms | 25.85 ms | 27.73 ms |

- **Direct C++ Postproc Sub-timers (`t=16`)**: `agg(zn=1)=0.94 ms`, `agg(zn=0)=0.779 ms`, `sel=0.877 ms`, `sum=1.817 ms`.

## 5. End-to-End 256K TTFT + Decode Crossover

| Output Len | Native BF16 | H1 (Legacy) | J2 (BF16+Fused) | J3 (QCluster+Fused) |
| :---: | :---: | :---: | :---: | :---: |
| 8 tok | 1415.49 ms | 2044.6 ms | 552.44 ms | 497.65 ms |
| 16 tok | 2119.24 ms | 2111.08 ms | 618.62 ms | 611.85 ms |
| 64 tok | 6340.86 ms | 2619.72 ms | 1123.79 ms | 1133.84 ms |
| 128 tok | 11953.77 ms | 3270.46 ms | 1783.79 ms | 1834.61 ms |

## 6. Symmetric Flip Breakdown (`H1 -> J2 / J3`)

| Dataset | Transition | Gains | Losses | Net | Details |
| :--- | :--- | :---: | :---: | :---: | :--- |
| MMLongBench-Doc (139) | H1 -> J2 | +0 | -0 | +0 | None |
| MMLongBench-Doc (139) | H1 -> J3 | +0 | -0 | +0 | None |
| Video-MME Long (99) | H1 -> J2 | +0 | -0 | +0 | None |
| Video-MME Long (99) | H1 -> J3 | +0 | -1 | -1 | -`1900f YEok4Ykw204:865-1` (`D` -> `B`) |

## 7. Multi-NIAH Results (`doc_2d_128k` & `video_3d_256k`)

- **`video_3d_256k`**: `H1=4/4 (2028.87 ms)` | `J2=4/4 (686.65 ms)` (`GATEWAY ALPHA: 770487; GATEWAY BRAVO: 216739; GATEWAY CHARLIE: 126225; GATEWAY DELTA: 877572`) | `J3=4/4 (701.49 ms)` (`GATEWAY ALPHA: 770487; GATEWAY BRAVO: 216739; GATEWAY CHARLIE: 126225; GATEWAY DELTA: 877572`).
- **`doc_2d_128k`**: `H1=4/4 (1208.08 ms)` | `J2=4/4 (388.31 ms)` (`KEY: 770487; KEY: 216739; KEY: 126225; KEY: 877572`) | `J3=4/4 (376.25 ms)` (`KEY: 770487; KEY: 216739; KEY: 126225; KEY: 877572`).

## 8. Large-`R > 256` Dispatch Audit (`J2` vs `J3` Calls)

| Benchmark / Bucket | `J2` Arm `(J2, J3)` | `J3` Arm `(J2, J3)` | Expected |
| :--- | :---: | :---: | :--- |
| 64K Video Speed (`R=24`) | `(172, 0)` | `(172, 0)` | Pure `J2` (`J3=0`) |
| 256K Video Speed (`R=24`) | `(172, 0)` | `(172, 0)` | Pure `J2` (`J3=0`) |
| Multi-NIAH `doc_2d_128k` | `(43, 0)` | `(43, 0)` | Pure `J2` (`J3=0`) |
| Multi-NIAH `video_3d_256k` | `(43, 0)` | `(43, 0)` | Pure `J2` (`J3=0`) |
| MMLongBench-Doc (139 QAs) | `(7150, 0)` | `(7150, 0)` | Pure `J2` (`video_only=True`) |
| Video-MME `384f` (~50K) | `(4085, 0)` | `(4085, 0)` | Pure `J2` (`N < 65536`) |
| Video-MME `1024f` (~135K) | `(1118, 0)` | `(258, 903)` | `J3` active for `R > 256` |
| Video-MME `1900f` (~250K) | `(1075, 0)` | `(258, 817)` | `J3` active for `R > 256` |
| 256K TTFT Crossover (`R=64`) | `(516, 0)` | `(516, 0)` | Pure `J2` (`J3=0`) |

## 9. Evolution Comparison: Dir 10j v1 -> Final

| Metric | v1 `J2` | Final `J2` | v1 `J3` | Final `J3` |
| :--- | :---: | :---: | :---: | :---: |
| 256K `c3_scan_ms` | 243.81 ms | 271.16 ms | 237.31 ms | 264.39 ms |
| Multi-NIAH `doc_2d_128k` | 3/4 | 4/4 | 2/4 | 4/4 |
| Doc Overall (139) | 66/139 (47.48%) | 68/139 (48.92%) | 65/139 (46.76%) | 68/139 (48.92%) |
| Doc `None` (24) | 83.33% | 83.33% | 79.17% | 83.33% |
| Doc `mean_c3_scan_ms` | 245.29 ms | 320.46 ms | 175.77 ms | 314.68 ms |
| Video `384f` (63) | 42/63 | 43/63 | 41/63 | 43/63 |
| Video `1024f` (18) | 12/18 | 12/18 | 12/18 | 12/18 |
| Video `1900f` (18) | 12/18 | 12/18 | 11/18 | 11/18 |
| 1900f `mean_e1_scan_ms` | 936.9 ms | 1732.4 ms | 423.9 ms | 495.9 ms |
| 1900f Peak VRAM | 20593.19 MB | 20587.33 MB | 20533.06 MB | 20593.33 MB |
