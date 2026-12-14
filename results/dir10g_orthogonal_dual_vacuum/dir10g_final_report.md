# Direction 10g: Orthogonal Dual-Vacuum Branching Memory Engine Report

## 1. Hard Acceptance Gates (`Gate 10g-1` .. `10g-5`)

**Overall Gate Verdict**: **PASS**

| Gate | Verification Scope | Threshold | Observed (`G3`) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 10g-1** | Dual-Vacuum Efficacy (`b2`) | `commit >= 25%` AND `net_gain >= +2` | `70.83% (17/24)`, `net = +7 (+7 / -0)` | **PASS** |
| **Gate 10g-2** | MMLongBench-Doc (17 PDFs / 139 QAs) | `>= 60/139 (43.17%)`, `>64K >= 41.9%`, `None >= 20/24 (83.33%)` | `66/139 (47.48%)`, `score=49.15%`, `>64K=47.3%`, `None=20/24 (83.33%)` | **PASS** |
| **Gate 10g-3** | Video-MME Long Zero-Regression | `>= 68.25% / 66.67% / 66.67%`, Overall `FP >= 96%` (per-bucket `>= G0`), `TPS >= 92.0` | `68.25% / 66.67% / 66.67%`, Overall `FP=97.98%`, `TPS=93.17 tok/s` | **PASS** |
| **Gate 10g-4** | Efficiency, Host RAM & 256K TPS | Doc latency `<= 2212.8 ms` (w/ `>=+2` QAs), `RAM <= 62,000 MB`, `256K TPS >= 79.0` | `mean_query_ms=2211.5 ms` (`+8` QAs vs G0), `RAM=60852.1 MB`, `256K GuardON=79.7 tok/s` | **PASS** |
| **Gate 10g-5** | Synthetic Multi-NIAH & Rollback | `doc_2d_128k == 4/4`, `video_3d_256k == 4/4` (`C3=1536`), `max_diff == 0.0` | `doc_2d=4/4`, `video_3d=4/4`, `max_diff=0.0` | **PASS** |

## 2. Progressive Ablation on MMLongBench-Doc (17 PDFs / 139 QAs)

| Arm | Overall Acc | Official Score | `<=32K` | `32K-64K` | `>64K` | `None` (Unanswerable) | Mean Query Latency | C3 KV RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native BF16 | **51/139 (36.69%)** | 38.9% | 41.18% | 39.58% | 33.78% | 21/24 (87.5%) | - | - |
| Dir 10c (E0) | **48/139 (34.53%)** | 36.17% | 47.06% | 37.5% | 29.73% | 20/24 (83.33%) | - | - |
| G0 (Dir 10f P1+P2-B) | **58/139 (41.73%)** | 43.22% | 47.06% | 41.67% | 40.54% | 20/24 (83.33%) | 2212.8 ms | 60237.43 MB |
| **G1 (TOC-Aware Reorder)** | **58/139 (41.73%)** | 43.74% | 47.06% | 45.83% | 37.84% | 20/24 (83.33%) | 1736.5 ms | 60237.43 MB |
| **G2 (G1 + Dual-Vacuum Ortho)** | **64/139 (46.04%)** | 48.06% | 47.06% | 50.0% | 43.24% | 20/24 (83.33%) | 2138.4 ms | 60237.43 MB |
| **G3 (G2 + Compact Zoom + Per-Group INT4)** | **66/139 (47.48%)** | 49.15% | 41.18% | 50.0% | 47.3% | 20/24 (83.33%) | 2211.5 ms | 60852.1 MB |

## 3. Module V-B Dual-Vacuum Four-Field Telemetry Audit (`MMLongBench-Doc`)

| Arm | `b2_ran` | `b2_committed` (`commit_rate`) | `b2_committed_hits` | `b2_committed_regressions` | `b2_net_gain` | `b2_skip_count` | `b2_skip_saved_ms_mean` (`total`) | `b2_ortho_overlap_mean` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G0 (Dir 10f P1+P2-B) | 23 | 0 (0.0%) | +0 | -0 | +0 | 0 | 0.0 ms (0.0 ms) | - |
| **G1 (TOC-Aware)** | 1 | 1 (100.0%) | +0 | -1 | -1 | 23 | 127.3 ms (17693.8 ms) | 0.6211 |
| **G2 (Dual-Vacuum g=128)** | 23 | 14 (60.87%) | +6 | -1 | +5 | 22 | 122.1 ms (16975.6 ms) | 0.6365 |
| **G3 (Dual-Vacuum K64_V64)** | 24 | 17 (70.83%) | +7 | -0 | +7 | 22 | 126.7 ms (17613.9 ms) | 0.6248 |

## 4. Video-MME Long Zero-Regression (`384f / 1024f / 1900f`)

| Frame Bucket | Native BF16 (TPS) | G0 (`Dir 10f`) | **G3 (`Dir 10g`)** | G3 Fast-Path % (G0) | G3 E1 Scan (ms) | G3 Decode TPS | G3 Peak VRAM (MB) | G3 C3 KV RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 384f (~50K, 63 QAs) | 66.67% (36.22 tok/s) | 43/63 (68.25%) | **43/63 (68.25%)** | 98.41% (98.41%) | 1352.5 ms | 93.17 tok/s | 25931.15 MB | 52463.93 MB |
| 1024f (~135K, 18 QAs) | 55.56% (18.86 tok/s) | 12/18 (66.67%) | **12/18 (66.67%)** | 100.0% (100.0%) | 2335.2 ms | 93.17 tok/s | 26875.72 MB | 42379.93 MB |
| 1900f (~250K, 18 QAs) | 50.0% (11.43 tok/s) | 12/18 (66.67%) | **12/18 (66.67%)** | 94.44% (94.44%) | 3601.8 ms | 93.17 tok/s | 28138.85 MB | 79870.31 MB |
| **Overall Long (99 QAs)** | - | - | - | **97.98%** (`>=96%`) | - | **93.17 tok/s** | - | - |

## 5. Synthetic Speed (64K / 256K), Multi-NIAH `4/4` & Module XII Rollback

### 5.1 64K & 256K Scan Latency, Host C3 KV RAM & Blackwell Decode TPS

| Context Length | G0 (`Dir 10f`) Scan (`C3`) | **G3 (`Dir 10g`) Scan (`C3`)** | **G3 Direct Index** | G0 `Guard ON` TPS | **G3 `Guard ON` TPS** | **G3 C3 KV RAM** (`Host RSS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 64K (~65K tokens) | 1111.01 ms (785.61 ms) | **1275.7 ms** (911.43 ms) | **377.08 ms** | 79.32 tok/s | **79.36 tok/s** | 3297.2 MB (9734.67 MB) |
| 256K (~250K tokens) | 2235.37 ms (1864.9 ms) | **2198.62 ms** (1850.61 ms) | **439.79 ms** | 79.35 tok/s | **79.7 tok/s** | 13311.7 MB (27772.23 MB) |

### 5.2 Synthetic Multi-NIAH (`C3=1536`, Modality-Adaptive INT4) & Module XII Rollback

| Benchmark | Configuration | Result | Peak Z-Score / Audit |
| :--- | :--- | :---: | :--- |
| `doc_2d_128k` (Multi-NIAH) | 2D Document `K64_V64` (`C3=1536`, `X_-` INT4) | **4/4 (100.0%)** | PIN=`877572` restored (`+25%` vs G0 `3/4`) |
| `video_3d_256k` (Multi-NIAH) | 3D Video `g=128` (`C3=1536`, `X_-` INT4) | **4/4 (100.0%)** | Zero temporal regression (`g=128` auto-selected) |
| Module XII `GF(2^61-1)` Guard | Post-Prefill Snapshot `H0` Branch Rollback | **Bit-Exact (`max_diff=0.0`)** | `guard_sealed=True`, `bit_exact=True` |
