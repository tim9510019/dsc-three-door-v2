# Direction 11: SOTA JEPA 8B World Model Weight-Splitting & Single-GPU+CPU `C3-Weight` Cold-Archive Report

**Model**: `kkt94/Llama-V-JEPA-LM-Qwen3-8B` (9.23B, `17.17 GB` BF16) | **GPU**: Idle `GPU 1` (`RTX PRO 6000 Blackwell 96 GB`, PCIe Gen 5 ×16)

## 1. Hard Acceptance Gates (`Gate 11-1` .. `11-6`)

| Gate | Scope | Threshold | Observed | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 11-1** | Module I Algebraic Losslessness | `J_half/pair/corr <= 1e-6, J_spec <= 1e-4` | `half=0.00e+00, pair=1.49e-08, corr=7.45e-09, spec=7.45e-09` | **PASS** |
| **Gate 11-2** | 910-Tensor Spectral & J-Parity Discovery | `J_pi* > J_pair energy gain` | `V-JEPA +9.23 pts, Qwen3 +4.72 pts` | **PASS** |
| **Gate 11-3** | World-Model Baseline Validity | `TC(250)>=72%, VG(100p)>=65%` | `TC=79.20%, VG-Pair=79.00% (1x=88.50%)` | **PASS** |
| **Gate 11-4** | Asymmetric Split Pareto vs U4/W0 | `<=7.4GB, >U4, <=1.5% drop, CKA>=0.99` | `S4: 7.04GB, TC=77.20% (U4=77.60%), VG=81.00% (U4=68.00%), CKA=1.0000` | **FAIL** |
| **Gate 11-5** | Single-GPU + CPU `C3-Weight` + Rust Guard | `VRAM<=6.5G, >=2x vs Naive, 0-flip, bit-exact heal, <=2%` | `VRAM=4.45GB, 8.62x vs Naive, flips=(0,0), heal=True, ovhd=0.70%` | **PASS** |
| **Gate 11-6** | Clean Artifacts & Non-Invasive | `0 partial files, Dir 1-10 untouched, 4 PNGs verified` | All verified cleanly | **PASS** |

## 2. Component Spectral & Module I `J`-Parity Summary (910 Tensors)

| Component | #Matrices | HTSR `alpha` | Stable Rank | `J_half` `E+` | `J_pair` `E+` | `J_pi*` `E+` | Gain (`pi*-pair`) | `J_spec(128)` `E+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V-JEPA 2.1 ViT-g (40L) | 160 | 1.977 | 79.09 | 49.98% | 50.27% | 59.50% | +9.23 pts | 46.32% |
| Spectral Bridge | 5 | 2.240 | 448.20 | 49.55% | 54.50% | 62.08% | +7.57 pts | 35.58% |
| Qwen3-8B LLM (36L) | 254 | 2.438 | 233.37 | 49.99% | 50.01% | 54.72% | +4.72 pts | 21.57% |

## 3. Head-to-Head Asymmetric Weight-Split Quantization (`TempCompass 250`, `Vinoground 100p`, `Video-MME Long 63`)

| Arm | Weight Size | `TempCompass` (250) | `Vinoground` Pair (100p) | `Video-MME` (63) | V-JEPA CKA | Bridge CKA | TTFT (ms) | Decode TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **W0** | 17.17 GB | 79.20% | 79.00% | 49.21% (31/63) | 1.0000 | 1.0000 | 258.3 | 60.94 |
| **U8** | 9.92 GB | 79.20% | 78.00% | 49.21% (31/63) | 1.0000 | 0.9999 | 378.5 | 64.33 |
| **U4** | 6.21 GB | 77.60% | 68.00% | 49.21% (31/63) | 0.9998 | 0.9954 | 424.5 | 66.12 |
| **S1** | 8.13 GB | 76.80% | 80.00% | 53.97% (34/63) | 1.0000 | 0.9987 | 417.9 | 39.42 |
| **S2** | 7.21 GB | 77.20% | 70.00% | 50.79% (32/63) | 0.9999 | 0.9976 | 452.0 | 47.69 |
| **S3** | 7.54 GB | 78.40% | 74.00% | 47.62% (30/63) | 0.9999 | 0.9982 | 456.4 | 47.57 |
| **S4** | 7.04 GB | 77.20% | 81.00% | 52.38% (33/63) | 1.0000 | 0.9988 | 437.7 | 39.27 |

## 4. `bridge.spectral` Precision Cliff & Visual Spike Baseline

- **`bridge.spectral` FP32**: `TC=80.00%`, `VG-Pair=82.50%`, `Bridge CKA=1.0`
- **`bridge.spectral` BF16**: `TC=80.00%`, `VG-Pair=82.50%`, `Bridge CKA=0.99999`
- **Native Visual Spike CKA**: `200×` -> V-JEPA `0.9995`, Bridge `0.9866` | `10,000×` -> V-JEPA `0.9994`, Bridge `0.9845`

## 5. Single-GPU (`GPU 1`) + CPU `C3-Weight` Cold-Archive Offload & Rust Guard

| Mode | Peak VRAM | TTFT (1K tok) | Decode TPS | vs Naive TTFT | Parity vs `S3-GPU` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `W0_GPU` (Native BF16) | 17.81 GB | 254.2 ms | 58.53 | — | Baseline |
| `Naive_BF16_Offload` | 3.22 GB | 3939.4 ms | 0.28 | 1.00× | Baseline |
| `S3_GPU` (All-VRAM) | 8.25 GB | 457.1 ms | 47.18 | 8.62× | Ref |
| **`S3_C3Weight_Async`** | **4.45 GB** | **457.1 ms** | **15.20** | **8.62×** | `flips=(0,0)` |

- **Cold Archive Memory**: Hot GPU `W_+` = `1242.94 MB`, Cold Pinned CPU `W_-` = `4030.33 MB`, Fixed 2-Slot Ping-Pong GPU Scratch = **`195.5 MB`**.
- **Rust `GF(2^61-1)` Cold-Weight Guard**: Sealed `76` blocks (`38912` u64 words in `3.66 ms`), tamper heal `16` words (`after=0`, `bit_exact=True`), verify overhead `3.207 ms` (`0.70%`).
- **Arbiter-W (Confidence-Gated Fast/Slow Cold Recall)**: `fast_path=15.0%`, `TC=76.00%`, `mean_query_ms=690.1 ms`.
