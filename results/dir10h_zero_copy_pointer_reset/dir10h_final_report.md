# Direction 10h: Zero-Copy Pointer-Reset Branch Rollback Report

## 1. Hard Acceptance Gates (`Gate 10h-1` .. `10h-6`)

**Overall Gate Verdict**: **PASS**

| Gate | Verification Scope | Threshold | Observed (`H1`) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 10h-1** | Zero-Copy Rollback & VRAM | `mean_rb <= 0.15 ms`, VRAM saved `>= 600 MB`, `C3 delta == 0.0 MB` | `Doc rb=0.1118 ms`, `256K rb=0.0287 ms`, Doc saved `-4690.87 MB`, `C3 delta=0.0 MB` | **PASS** |
| **Gate 10h-2** | Bit-Exact H0 & Rust Guard | All 36 layers `max_diff == 0.0` & `guard.verify_all()` | Doc `17/17`, Video `33/33`, 64K/256K `2/2`, `max_diff=0.0` | **PASS** |
| **Gate 10h-3** | MMLongBench-Doc (139 QAs) | `>= max(66, G3=67)/139`, `>64K >= 47.3%`, `None >= 83.33%`, `ms < 2211.5` | `68/139 (48.92%)`, `>64K=48.65%`, `None=83.33%`, `1842.8 ms` | **PASS** |
| **Gate 10h-4** | Video-MME Long (99 QAs) | `>= 68.25 / 66.67 / 66.67%`, `TPS >= 93.0`, VRAM `<= Dir 10g` | `68.25% / 66.67% / 66.67%`, `TPS=93.2 tok/s` | **PASS** |
| **Gate 10h-5** | Multi-NIAH & 256K TPS | `doc_2d_128k == 4/4`, `video_3d_256k == 4/4`, `256K GuardON >= 79.5` | `doc_2d=4/4`, `video_3d=4/4`, `GuardON=92.96 tok/s` | **PASS** |
| **Gate 10h-6** | `±10%` Perturbation Stability | Doc `max_delta <= 1` (`None >= 83.33%`), Video `max_total_delta <= 1`, `H0 == 0.0` | Doc delta `0 QA` (`None >= 83.33%`), Video delta `0 QA` | **PASS** |

## 2. Paired `shallow_copy` (G3) vs `Pointer-Reset` (H1) Performance & Memory

| Benchmark Context | G3 `mean_rb` (`p99`) | **H1 `mean_rb` (`p99`)** | G3 Branch VRAM Delta | **H1 Branch VRAM Delta** | VRAM Saved | `C3` RAM Delta | `H0 max_diff` / Guard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MMLongBench-Doc (17 PDFs Mean) | 15.1265 ms (93.9993 ms) | **0.1118 ms (0.2494 ms)** | 5767.69 MB | **1076.82 MB** | **-4690.87 MB** | 0.0 MB | `0.0` / `17/17` |
| 64K Synthetic Video | 10.461 ms (15.453 ms) | **0.0283 ms (0.0589 ms)** | 3466.62 MB | **381.97 MB** | **-3084.65 MB** | 0.0 MB | `0.0` / `True` |
| 256K Synthetic Video | 10.695 ms (13.456 ms) | **0.0287 ms (0.0649 ms)** | 3460.71 MB | **596.26 MB** | **-2864.45 MB** | 0.0 MB | `0.0` / `True` |

## 3. MMLongBench-Doc & Video-MME Long Zero-Degradation Audit

| Arm | Doc Acc (Hits) | Official Score | `>64K` | `None` | `b2` Commit (`Net`) | Mean Query Latency | Fallback Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dir 10f (`G0`) | 41.73% (58/139) | 43.22% | 40.54% | 83.33% | 0.0% (+0) | 2212.8 ms | - |
| Dir 10g (`G3 Ref`) | 47.48% (66/139) | 49.15% | 47.3% | 83.33% | 70.83% (+7) | 2211.5 ms | - |
| Paired `G3 (shallow_copy)` | 48.2% (67/139) | 49.94% | 47.3% | 83.33% | 65.22% (+6) | 2245.4 ms | 0 |
| **Dir 10h (`H1 Pointer-Reset`)** | **48.92% (68/139)** | **50.42%** | **48.65%** | **83.33%** | **62.5% (+7)** | **1842.8 ms** | **0** |

| Video-MME Bucket | Native BF16 | Dir 10g (`G3`) | **Dir 10h (`H1`)** | `H1` Decode TPS | `H1` Peak VRAM (vs `G3`) | `H1` Mean Rollback | `H0` / Guard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 384f (~50K, 63 QAs) | 66.67% | 43/63 (68.25%) | **43/63 (68.25%)** | **93.2 tok/s** | 21400.73 MB (25931.15 MB) | 0.106 ms | `0.0` / `21/21` |
| 1024f (~135K, 18 QAs) | 55.56% | 12/18 (66.67%) | **12/18 (66.67%)** | **93.21 tok/s** | 22363.71 MB (26875.72 MB) | 0.1068 ms | `0.0` / `6/6` |
| 1900f (~250K, 18 QAs) | 50.0% | 12/18 (66.67%) | **12/18 (66.67%)** | **93.22 tok/s** | 23399.67 MB (28138.85 MB) | 0.1194 ms | `0.0` / `6/6` |

## 4. Synthetic Speed (64K / 256K) & Multi-NIAH `4/4` on Zero-Copy Engine

| Benchmark | Result | Mean Rollback | Scan / Direct Index | `Guard ON` TPS | `H0 max_diff` / Guard |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `doc_2d_128k` (`K64_V32`, `C3=1536`) | **4/4 (100.0%)** | 0.0469 ms | - | - | `0.0` / `True` |
| `video_3d_256k` (`g=128`, `C3=1536`) | **4/4 (100.0%)** | 0.0713 ms | - | - | `0.0` / `True` |
| `256K` Context Stress (`H1`) | **Bit-Exact** | 0.0287 ms | 1919.46 ms / 278.99 ms | **92.96 tok/s** | `0.0` / `True` |

## 5. Scale-Invariant Hysteresis Arbiter & Live `±10%` Threshold Perturbation Audit

| Benchmark Suite | `-10% (s=0.90)` | `0% Nominal (s=1.00)` | `+10% (s=1.10)` | Max Hit Delta | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MMLongBench-Doc (139 QAs) | 68/139 (48.92%, `None` 83.33%) | **68/139 (48.92%, `None` 83.33%)** | 68/139 (48.92%, `None` 83.33%) | **0 QA** | **PASS** |
| Video-MME Long (99 QAs Total) | 43/63, 12/18, 12/18 (`67/99`) | **43/63, 12/18, 12/18 (`67/99`)** | 43/63, 12/18, 12/18 (`67/99`) | **0 QA** | **PASS** |
