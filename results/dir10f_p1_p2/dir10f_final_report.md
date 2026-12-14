# Direction 10f: P1 Self-Phase-Locking Arbiter & P2 Module I Involution Report

## 1. MMLongBench-Doc (17 Real Long PDFs, 139 QAs)

| System | Overall Acc | ANLS | `None` Acc | `<=32K` | `32K–64K` | `>64K` | Zoom % | Fast-Path % | Mean TPS | C3 KV RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native BF16 Full-KV | **51/139 (36.69%)** | 38.9% | 21/24 (87.5%) | 41.18% | 39.58% | 33.78% | -% | -% | 32.05 tok/s | - MB |
| Dir 10c (E0, C3=1536) | **48/139 (34.53%)** | 36.17% | 20/24 (83.33%) | 47.06% | 37.5% | 29.73% | -% | -% | 69.06 tok/s | - MB |
| Dir 10e (E3 Unconstrained) | **57/139 (41.01%)** | 42.87% | 18/24 (75.0%) | 52.94% | 41.67% | 37.84% | 67.63% | 31.65% | 93.15 tok/s | - MB |
| **Dir 10f P1-Lock (INT8)** | **57/139 (41.01%)** | 42.62% | 20/24 (83.33%) | 47.06% | 45.83% | 36.49% | 43.88% | 54.68% | 93.18 tok/s | 90993.6 MB |
| **Dir 10f P1+P2-A (X_+ Scan, INT8 X_-)** | **58/139 (41.73%)** | 43.34% | 20/24 (83.33%) | 47.06% | 45.83% | 37.84% | 42.45% | 55.4% | 93.1 tok/s | 79906.79 MB |
| **Dir 10f P1+P2-B (X_+ Scan, INT4 X_-)** | **58/139 (41.73%)** | 43.22% | 20/24 (83.33%) | 47.06% | 41.67% | 40.54% | 45.32% | 53.24% | 93.11 tok/s | 60237.43 MB |

## 2. P2 Involution Microbenchmark & Synthetic Multi-NIAH Zero-Regression

| Context | Mode | C3 KV Payload (MB) | KV Saved | Pass-1 (ms) | Pass-1+2 Scan (ms) | Direct Index (ms) | 256K TPS (Guard ON) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 64K | `off` | 4879.5 MB | 0.00% | 210.31 ms | 1042.02 ms (1.0x) | 273.23 ms | 80.65 tok/s |
| 64K | `phase_a_int8` | 4373.8 MB | 10.36% | 214.37 ms | 1139.06 ms (0.91x) | 339.48 ms | 79.53 tok/s |
| 64K | `phase_b_int4` | 3297.2 MB | 32.43% | 207.93 ms | 1111.01 ms (0.94x) | 339.93 ms | 79.32 tok/s |
| 256K | `off` | 18733.1 MB | 0.00% | 303.95 ms | 2025.27 ms (1.0x) | 372.09 ms | 79.22 tok/s |
| 256K | `phase_a_int8` | 17658.4 MB | 5.74% | 309.44 ms | 2197.34 ms (0.92x) | 424.53 ms | 79.85 tok/s |
| 256K | `phase_b_int4` | 13311.7 MB | 28.94% | 299.91 ms | 2235.37 ms (0.91x) | 496.67 ms | 79.35 tok/s |

- **Synthetic Multi-NIAH Gate (K=4)**: `{"doc_2d_128k": {"phase_a_int8": {"c3_1536": {"hits": 4, "total": 4, "acc_pct": 100.0, "pred": "KEY: 770487\nKEY: 216739\nKEY: 126225\nKEY: 877572"}, "c3_4096": {"hits": 4, "total": 4, "acc_pct": 100.0, "pred": "KEY: 770487\nKEY: 216739\nKEY: 126225\nKEY: 877572"}}, "phase_b_int4": {"c3_1536": {"hits": 3, "total": 4, "acc_pct": 75.0, "pred": "KEY: 770487\nKEY: 216739\nKEY: 126225\nKEY: 877777"}, "c3_4096": {"hits": 4, "total": 4, "acc_pct": 100.0, "pred": "KEY: 770487\nKEY: 216739\nKEY: 126225\nKEY: 877572"}}}, "video_3d_256k": {"phase_a_int8": {"c3_1536": {"hits": 4, "total": 4, "acc_pct": 100.0, "pred": "GATEWAY ALPHA: 770487\nGATEWAY BRAVO: 216739\nGATEWAY CHARLIE: 126225\nGATEWAY DELTA: 877572"}}, "phase_b_int4": {"c3_1536": {"hits": 4, "total": 4, "acc_pct": 100.0, "pred": "GATEWAY ALPHA: 770487\nGATEWAY BRAVO: 216739\nGATEWAY CHARLIE: 126225\nGATEWAY DELTA: 877572"}}}}`

## 3. Video-MME Long Zero-Regression (21 Vids @ 384f, 6 @ 1024f/1900f)

| Split | Native BF16 | Dir 10c | Dir 10f P1 | Dir 10f P1+P2-A | **Dir 10f P1+P2-B** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 384f | 66.67% (36.22) | 66.67% (94.57) | 66.67% | 68.25% | **68.25%** (93.18 tok/s) |
| 1024f | 55.56% (18.86) | 66.67% (94.56) | 61.11% | 61.11% | **66.67%** (93.17 tok/s) |
| 1900f | 50.0% (11.43) | 55.56% (94.57) | 55.56% | 55.56% | **66.67%** (93.17 tok/s) |
