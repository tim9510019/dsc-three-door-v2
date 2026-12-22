# Direction 11d: Final `S5+` + Split `SigLIP2` + Monotonic `Hybrid-Timeline` Report

**Model**: `S5+` (`s5plus_allfp8_awq55`, **`6.01 GB`**) + `SplitSigLIP2-Base` (`163.4 MB` Text-Tower GPU-resident) | **Frozen Hybrid Config (from Disjoint Medium)**: `G=12 + Z=20`, `win_len=4`, `query=q_qo`, `rule=max_margin`, `tau=1.5`

## 1. Hard Acceptance Gates (`Gate 11d-1` .. `11d-6`)

| Gate | Description | Observed | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 11d-1** | TC>=79.6% (dir>=60%, spd>=74%), VG>=81.0% | `TC=79.60% (dir=62%, spd=76%), VG=80.00%` | **FAIL** |
| **Gate 11d-2** | Long>=54.0% (TempReas>=50.0%), Disjoint Med>=40.0% | `Long=47.62% (30/63, TR=37.5% [3/8]), Med=38.33%` | **FAIL** |
| **Gate 11d-3** | Split SigLIP2 resident retrieval <= 15.0 ms/QA | `ret=4.98ms/QA (11c=193.94ms, 38.9x faster)` | **PASS** |
| **Gate 11d-4** | Weight<=6.20G, ModeA VRAM<=7.80G, TTFT<=215ms, Dec>=90 tok/s | `w=6.01G, VRAM=7.43G (hyb=6.98G), TTFT=220.9ms, Dec=91.2 tok/s` | **FAIL** |
| **Gate 11d-5** | C3-KV 16c VRAM<=8.0G, H0 rb<=0.05ms, max_diff=0.0 | `16c VRAM=6.84G, rb=0.0034ms, h0_diff=0.0` | **PASS** |
| **Gate 11d-6** | Mode B VRAM<=4.20G, 0 flips, Rust heal=True, ovhd<=1.0% | `VRAM=3.85G (1k=3.78G, hyb=3.52G, 16c=3.85G), flips=(0,0,0), heal=True, ovhd=0.75%` | **PASS** |

## 2. Headline Progression (`W0` -> `Dir 11b` -> `Dir 11c` -> `Dir 11d`)

| System | Weight | `TC` (250) | `dir` / `spd` | `VG` (100p) | `Med` (60) | `Long` (63) | `Ret ms` | `TTFT` | `Decode` | `VRAM` (1K / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W0` BF16** | 17.17G | 79.20% | 60 / 74 | 79.00% | — | 49.21% | — | 258.3 ms | 60.9 | 17.81G / — |
| `Dir 11b S5` | 6.01G | 79.20% | 60 / 72 | 81.00% | 31.67% | 50.79% *(ov)* | — | 214.9 ms | 90.4 | 7.38G / 3.74G |
| `Dir 11c v2` | 6.01G | 79.20% | 60 / 72 | 81.00% | 40.00% | 46.03% *(ret)* | 193.94 | 214.9 ms | 90.4 | 7.60G / 3.44G |
| **`Dir 11d S5+Hyb`** | **6.01G** | **79.60%** | **62 / 76** | **80.00%** | **38.33%** | **47.62%** | **4.98** | **220.9 ms** | **91.2** | **7.43G / 3.85G** |

## 3. `S5+` Zero-Leakage Recipe Comparison (64 Disjoint Unlabeled Clips)

| Recipe | Weight | `bcos(8c)` | `TC` (250) | `dir`/`spd` | `VG` (100p) | `TTFT` | `Decode` | `1K VRAM` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s5plus_i8stem6` | 6.008G | 0.99939 | 79.20% | 60/72 | 79.00% | 221.2ms | 90.2 | 7.44G |
| `s5plus_fp8blk128_stem6` | 6.010G | 0.99933 | 78.80% | 60/72 | 79.00% | 228.6ms | 91.4 | 7.45G |
| `s5plus_i8stem6_fineawq` | 6.008G | 0.99939 | 80.00% | 62/76 | 77.00% | 226.9ms | 91.1 | 7.45G |
| `s5plus_allfp8_awq55` | 6.008G | 0.99766 | 79.60% | 62/76 | 80.00% | 220.9ms | 91.2 | 7.43G |
| `s5plus_allfp8_awq65` | 6.008G | 0.99766 | 79.60% | 62/76 | 80.00% | 222.1ms | 91.1 | 7.43G |
| `s5plus_fc2only6_awq55` | 6.008G | 0.99847 | 79.20% | 62/72 | 78.00% | 223.1ms | 91.1 | 7.45G |

## 4. Video-MME Long Per-Task-Type (`S5+ ov` vs `Dir 11c 4×8` vs `Dir 11d Hybrid-Timeline`)

- **Long Diagnostics**: `ov=50.79% (32/63)` | `always_hyb=46.03% (29/63)` | **`gated=47.62% (30/63)`** (`b2` triggered `39/63 = 61.9%`, mean `H0 rb=0.0269 ms`).

| Task Type | n | `S5+ ov` | `Dir 11c (4×8)` | **`Dir 11d Hybrid`** | Delta vs `11c` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Object Reasoning | 19 | 36.8% (7/19) | 36.8% (7/19) | **36.8% (7/19)** | `+0.0 pp` |
| Information Synopsis | 9 | 77.8% (7/9) | 88.9% (8/9) | **77.8% (7/9)** | `-11.1 pp` |
| Temporal Reasoning | 8 | 50.0% (4/8) | 12.5% (1/8) | **37.5% (3/8)** | `+25.0 pp` |
| Counting Problem | 8 | 37.5% (3/8) | 37.5% (3/8) | **25.0% (2/8)** | `-12.5 pp` |
| Action Reasoning | 7 | 57.1% (4/7) | 57.1% (4/7) | **57.1% (4/7)** | `+0.0 pp` |
| Action Recognition | 5 | 60.0% (3/5) | 60.0% (3/5) | **60.0% (3/5)** | `+0.0 pp` |
| Object Recognition | 4 | 50.0% (2/4) | 50.0% (2/4) | **50.0% (2/4)** | `+0.0 pp` |
| Attribute Perception | 2 | 50.0% (1/2) | 50.0% (1/2) | **50.0% (1/2)** | `+0.0 pp` |
| Temporal Perception | 1 | 100.0% (1/1) | 0.0% (0/1) | **100.0% (1/1)** | `+100.0 pp` |

## 5. Dual-C3 Memory, Parity & Rust `GF(2^61-1)` Guard

- **C3-KV J2 16-clip**: Peak VRAM = **`6.84 GB`**, Host C3 RAM = `925.8 MB`, scan = `106.9 ms`, `H0 rb = 0.0034 ms`, `H0 max_diff = 0.0`.
- **Mode B (`S5+ Dual-C3 + Resident Split SigLIP2`)**: 1K VRAM = **`3.78 GB`**, Long Hybrid VRAM = **`3.52 GB`**, 16c VRAM = **`3.85 GB`**, TTFT = `227.9 ms`, Parity flips = `TC:0, VG:0, Long-12:0`.
- **Rust Guard**: sealed `36` layers (`1.72 ms`), tamper heal `16` words (`after=0`, `bit_exact=True`), verify `1.715 ms` (`0.75%` of TTFT).
