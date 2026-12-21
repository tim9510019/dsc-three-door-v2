# Direction 11b: Fused Dual-Sector SM 12.0 + Motion-Calibrated `S5` + Dir 10j `C3-KV` J2 Final Report

**Model**: `kkt94/Llama-V-JEPA-LM-Qwen3-8B` | **GPU**: Idle `GPU 1` (`RTX PRO 6000 Blackwell 96 GB`) | **Zero-Leakage Calib**: `64` disjoint unlabeled TempCompass MP4s

## 1. Hard Acceptance Gates (`Gate 11b-1` .. `11b-6`)

| Gate | Description | Observed | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 11b-1** | KPI Beat W0 (TC>=80%, VG>=81%, VM>=56%) | `TC=79.20%, VG=81.00%, VM=46.03%` | **FAIL** |
| **Gate 11b-2** | Motion Sub-dims Fixed (dir>=60%, spd>=74%) | `dir=60.0% (W0=60.0%), spd=72.0% (W0=74.0%)` | **FAIL** |
| **Gate 11b-3** | Weight<=6.2GB & Mode A VRAM<=7.5GB | `weight=6.01GB, VRAM=7.38GB (-58.5%)` | **PASS** |
| **Gate 11b-4** | Speed Beat W0 (TTFT<=215ms, Decode>=90 tok/s) | `TTFT=214.9ms (W0=258.3), Dec=90.4 tok/s (sync=90.3, W0=60.94)` | **PASS** |
| **Gate 11b-5** | C3-KV 16c VRAM<=9.0GB, rb<=0.05ms, H0_diff=0.0 | `16c VRAM=6.80GB, rb=0.0043ms, h0_diff=0.0` | **PASS** |
| **Gate 11b-6** | Mode B VRAM<=4.8GB, 0 flips, Rust heal=True, <=1.0% | `VRAM=3.74GB, flips=(0,0), heal=True, ovhd=0.71%` | **PASS** |

## 2. Headline Comparison (`B0 -> B1 -> B2 -> B3 -> B4`)

| Configuration | Weight Size | `TempCompass` (250) | `direction` / `speed` | `Vinoground` Pair (100p) | `Video-MME` Long (63) | TTFT (ms) | Decode (tok/s) | 1K Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 (`W0` BF16)** | 17.17 GB | 79.20% | 60% / 74% | 79.00% | 49.21% | 258.3 | 60.94 | 17.81 GB |
| **U4 (Dir 11 INT4)** | 6.21 GB | 77.60% | 58% / 70% | 68.00% | 49.21% | 424.5 | 66.12 | 6.81 GB |
| **S4 (Dir 11 `J_pi*`)** | 7.04 GB | 77.20% | 54% / 70% | 81.00% | 52.38% | 437.7 | 39.27 | 7.69 GB |
| **B1–B3 (Mode A `S5_Fused_AllGPU`)** | **6.01 GB** | **79.20%** | **60% / 72%** | **81.00%** | **46.03%** | **214.9** | **90.4** *(sync 90.3)* | **7.38 GB** |
| **B4 (Mode B `S5_DualC3_LowVRAM`)** | 6.01 GB *(CPU `W_-`)* | `flips=0` | — | `flips=0` | — | 231.5 | 14.00 | **3.74 GB** |

## 3. Zero-Leakage Calibration Ablation (`TC 100` / `VG 40p`)

| Variant | Weight GB | `TempCompass` (100) | `direction` / `speed` | `Vinoground` Pair (40p) |
| :--- | :---: | :---: | :---: | :---: |
| `static_k64_128` | 6.01 | 81.00% | 60% / 65% | 87.50% |
| `motion_k64_128` | 6.01 | 81.00% | 60% / 65% | 85.00% |
| `motion_k96_192` | 6.10 | 81.00% | 60% / 65% | 85.00% |

## 4. Mode A TTFT Breakdown & Mode B Dual-C3 Memory / Rust Guard

- **Mode A TTFT Breakdown** (`prompt_len=1050`): Vision FP8 + Bridge = **`156.77 ms`**, LLM Fused Prefill = **`58.15 ms`**, Total = **`214.94 ms`** (vs W0 `258.3 ms`).
- **Mode A Decode**: CUDA-Graph Pure GPU = **`90.42 tok/s`**, Synced = **`90.34 tok/s`**, Eager (no Graph) = `61.24 tok/s`.
- **C3-KV J2 Long-Video (`Video-MME Long 63`)**: 8-clip `C3-KV` J2 = **`46.03%` (29/63)** vs S5 1-clip Overview = `50.79%` (32/63); mean scan `59.7 ms`, mean `H0` rollback `0.0050 ms`, `H0 max_diff = 0.0`.
- **Mode B Cold-Archive + Rust Guard**: Cold CPU `W_-` = `3726.0 MB`, Hot GPU `W_+` = `196.08 MB`, Ping-Pong Scratch = `207.0 MB`, 16-clip Peak VRAM = **`3.81 GB`**; Rust `GF(2^61-1)` sealed `36` layers (`1.86 ms`), tamper heal `16` words (`after=0`, `bit_exact=True`), verify `1.644 ms` (`0.71%` of TTFT).
