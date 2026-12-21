# Direction 11c v2: Dedicated Contrastive `SigLIP2` Cross-Clip Retrieval Head Report

**Model**: `S5 (6.01 GB)` + `SigLIP2-base` (`google/siglip2-base-patch16-384`, `0.699 GB`, offloaded after `[256, D]` frame index) | **Window**: `4×8=32` frames | **Rule**: `ret` (locked on disjoint `Medium`)

## 1. Hard Acceptance Gates (`Gate 11c-1` .. `11c-6`)

| Gate | Description | Observed | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 11c-1** | Video-MME Long (63) Beats W0 & S5 ov (>=55.0%) | `SigLIP2=46.03% (29/63) vs ov=50.79%, W0=49.21%, B3=46.03%, v1=47.62%` | **FAIL** |
| **Gate 11c-2** | Disjoint Medium (60) Beats S5 ov | `SigLIP2=40.00% (24/60) vs ov=31.67% (19/60, +8.33 pp)` | **PASS** |
| **Gate 11c-3** | Fast Contrastive Retrieval Latency (<=20 ms/QA) | `ret=193.94ms/QA (total=528ms)` | **FAIL** |
| **Gate 11c-4** | Mode A Peak VRAM (offloaded SigLIP2) <= 7.8 GB | `eval_long=7.60GB, mode_a=7.60GB` | **PASS** |
| **Gate 11c-5** | C3-KV J2 H0 Integrity (rb<=0.05ms, max_diff=0.0) | `rb=0.0066ms, max_diff=0.0` | **PASS** |
| **Gate 11c-6** | Mode B VRAM<=4.8GB, 0 flips, Rust bit-exact heal | `VRAM=3.44GB, flips=0/12, heal=True` | **PASS** |

## 2. Honest Progression on `Video-MME Long (21v / 63 QAs)` & Disjoint `Medium (20v / 60 QAs)`

| Method | `Video-MME Long` (63) | `Medium` (60) | Notes |
| :--- | :---: | :---: | :--- |
| `W0` Native BF16 (32f) | 49.21% (31/63) | — | Dir 11 baseline (17.17 GB) |
| `B3` C3-KV J2 (old raw-text probe) | 46.03% (29/63) | — | RoPE recency bias toward `clip_7` |
| `Dir 11c v1` Untrained `Yes/No` (16c) | 47.62% (30/63) | — | Flat `-1.0±0.05` noise logits |
| `S5` 32f Global Overview (`ov`) | 50.79% (32/63) | 31.67% (19/60) | Single 32f uniform pass |
| **`Dir 11c v2` `SigLIP2` (`ret`)** | **46.03% (29/63)** | **40.00% (24/60)** | **Oracle cap: `63.0%` of 16c** |
| `16-clip ORACLE` (ceiling) | 73.02% (46/63) | — | Upper bound across 16 uniform clips |

## 3. Long Ablation Breakdown (`ov` / `ret` / `eq` / `gate` / `full`)

- **Long (63 QAs)**: `ov=50.79%` | `ret=46.03%` | `eq=49.21%` | `gate=47.62%` | `full=47.62%`
- **Latency (GPU 1)**: PyAV 256f decode `13239 ms` + `SigLIP2` index `547 ms` (1×/video) | **`SigLIP2` per-QA retrieval `193.94 ms`** | `S5` JEPA QA `334 ms` | Total `528 ms/QA`.
- **Mode A / Mode B VRAM & Rust Guard**: Mode A `eval_long=7.60 GB`, `C3-KV H0 rb=0.0066 ms`, `max_diff=0.0` | Mode B **`3.44 GB`**, flips=`0/12`, Rust heal=`True` (`after=0`).

## 4. Video-MME Long Per-Task-Type (`S5 ov` vs `SigLIP2 v2`)

| Task Type | n | `S5 ov` | **`SigLIP2 v2` (`ret`)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Object Reasoning | 19 | 36.8% (7/19) | **36.8% (7/19)** | `+0.0 pp` |
| Information Synopsis | 9 | 77.8% (7/9) | **88.9% (8/9)** | `+11.1 pp` |
| Temporal Reasoning | 8 | 50.0% (4/8) | **12.5% (1/8)** | `-37.5 pp` |
| Counting Problem | 8 | 37.5% (3/8) | **37.5% (3/8)** | `+0.0 pp` |
| Action Reasoning | 7 | 57.1% (4/7) | **57.1% (4/7)** | `+0.0 pp` |
| Action Recognition | 5 | 60.0% (3/5) | **60.0% (3/5)** | `+0.0 pp` |
| Object Recognition | 4 | 50.0% (2/4) | **50.0% (2/4)** | `+0.0 pp` |
| Attribute Perception | 2 | 50.0% (1/2) | **50.0% (1/2)** | `+0.0 pp` |
| Temporal Perception | 1 | 100.0% (1/1) | **0.0% (0/1)** | `-100.0 pp` |
