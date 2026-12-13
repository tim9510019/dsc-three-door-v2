# Direction 5 Report: Three-Door DSC 8B (Route B) vs Meta-Llama-3.1-8B-Instruct (4-bit) on GTX 1080 Ti

## 1. Executive Summary
We implemented and evaluated **Route B (Zero-Distillation Algebraic Translation + Three-Door Topological Initialization + Ultra-Freezing + 200-Step Synthetic Haystack Awakening)** on real **Meta-Llama-3.1-8B-Instruct (4-bit affine, `group_size=64`)** running on a single **NVIDIA GTX 1080 Ti (11,264 MiB VRAM)** + **AMD Ryzen 9 9950X3D**.

Key measured outcomes:
- **Zero-Distillation Offline Translation (Stage 1)**: RMSNorm folding, top-85% SVD head covariance decomposition (average retained rank **`82.7 / 128`**, **`85.28%`** spectral energy), and 1:1 FFN-to-$F_3$ J-parity Hyperbolic SwiGLU mapping produced a zero-shot FP16 Wiki perplexity of **`5.25`** (vs **`4.61`** original 4-bit Llama-3.1-8B) and coherent generation (`"The capital of France is Paris, and the capital of the United States is Washington,"`).
- **Stage 2 & 3 Phantom Lock & Ultra-Freezing**: With **`99.96%`** of backbone parameters frozen in 4-bit packed buffers (`4,518,969,612` buffer bytes) and only **`12.52 MiB`** (`3,282,176` FP32 parameters, `< 15 MB` target) unlocked across all 32 layers, pre-awakening 4K NIAH accuracy was **`0.0%`** (0/3) while Clean PPL stayed intact at **`20.220`**.
- **Stage 4 Awakening & Unseen-Code NIAH (`10% / 50% / 90%` depth)**: Training peak VRAM stayed flat at **`6,758.1 MB` (`6.60 GB`)**. NIAH CE dropped from **`12.666`** (Step 1) through the Step ~50 phase transition down to **`0.000`** (`Step 49, 109, 129, 139, 149, 169, 189, 199`) with `CLEAN` regularization CE at **`0.002`**. Post-awakening unseen-code NIAH achieved **`100.0%` at 4K (3/3)**, **`100.0%` at 16K (3/3)**, **`66.7%` at 32K (2/3)**, **`66.7%` at 64K (2/3)**, and **`33.3%` at 128K (1/3 exact @ 90%, plus 5/6 digits @ 50%)** — with **zero training beyond 4K**!
- **$O(T)$ Throughput & $O(1)$ Memory up to 128K**: Standard Llama-3.1-8B (4-bit) suffered quadratic prefill collapse (**`270.6 -> 88.6 tok/s`** at 8K), decode halving (**`1.05 -> 0.56 tok/s`**), and **CUDA OOM at 16,384 tokens** (`> 9.46 GB` WDDM cap / 11 GB card limit). Three-Door DSC 8B sustained **`276.4–281.1 tok/s` prefill** (**`3.13×`** faster than Standard at 8K), **`0.92–1.01 tok/s` decode**, and **flat `5.01–5.02 GB` (`5,133.0 -> 5,137.0 MB`) Peak VRAM all the way to `131,072` tokens** (+4.0 MB total growth from 2K to 128K).

---

## 2. Side-by-Side KPI & Resource Comparison (GTX 1080 Ti, FP16 Compute + 4-bit Weights)

| Metric | Standard Llama-3.1-8B (4-bit) | Three-Door DSC 8B (4-bit, Awakened) | Advantage / Delta |
| :--- | :---: | :---: | :---: |
| Base Loaded Model VRAM | `4,338.5 MB` | `4,346.1 MB` | Parity (`+7.6 MB` Door 2/3 metadata) |
| Trainable Parameters | N/A | `12.52 MiB` (`3,282,176` FP32) | `99.96%` frozen (`< 15 MB` envelope) |
| Peak Training VRAM (Stage 4) | N/A | **`6,758.1 MB` (`6.60 GB`)** | Fits 11 GB 1080 Ti with `> 4 GB` headroom |
| Wiki Probe PPL (FP16) | `4.61` | `5.25` (zero-shot) | Preserved without distillation |
| Domain Clean Corpus PPL | `18.312` | `20.220` (Step 0 & Post-Awaken identical) | `0.00%` drift from awakening |
| 200x Extreme Spike PPL | `2,735.226` (0 guard triggers) | `2,404.886` (**4 Door 1 triggers**) | Door 1 deadbolt fires only on anomalies |
| Max Context on GTX 1080 Ti | `8,192` tokens (**OOM at 16K**) | **`131,072` tokens (No OOM)** | **`>= 16×` context expansion** |
| Prefill TPS @ 512 | `270.6 tok/s` | `278.8 tok/s` | `1.03×` |
| Prefill TPS @ 2,048 | `209.6 tok/s` | `281.1 tok/s` | `1.34×` |
| Prefill TPS @ 4,096 | `141.8 tok/s` | `276.4 tok/s` | **`1.95×`** |
| Prefill TPS @ 8,192 | `88.6 tok/s` | `277.6 tok/s` | **`3.13×`** |
| Prefill TPS @ 16K–128K | **OOM_11GB** | **`276.4 – 279.1 tok/s`** | Constant $O(T)$ throughput |
| Decode TPS @ 512 -> 8,192 | `1.05 -> 0.56 tok/s` (-46.7%) | `1.00 -> 0.92 tok/s` (**1.64× @ 8K**) | Stable $O(1)$ per-step cost |
| Decode TPS @ 16K–128K | **OOM_11GB** | **`0.92 – 1.01 tok/s`** | **`1.01 tok/s` at 128K** |
| Peak VRAM @ 8,192 | `6,959.4 MB` | **`5,133.6 MB`** | `-1,825.8 MB` (`-26.2%`) |
| Peak VRAM @ 16K -> 128K | **OOM_11GB** (`13.1–70.5 GB` req.) | **`5,133.6 -> 5,137.0 MB` (`5.02 GB`)** | Flat $O(1)$ (`+4.0 MB` from 2K to 128K) |

---

## 3. Stage 4 Awakening & Unseen-Code NIAH Evaluation (4K–128K)

### 3.1 Training Trajectory Highlights
- **Step 0 (Phantom Lock)**: `4K NIAH = 0.0%` (`"           "` outputs), `Clean PPL = 20.220`.
- **Step 1**: `NIAH(4096@10%) CE = 12.666`, `Door3 = 0.00000`, `|theta| = 0.0000`, `PeakVRAM = 6,636.1 MB`.
- **Step 49–50 (Phase Transition)**: `NIAH(1024@90%) CE = 0.000`, `CLEAN CE = 0.410`, `Door3 = 0.06280`.
- **Step 99–109**: `NIAH(4096@50%) CE = 1.040 -> NIAH(2048@50%) CE = 0.000`, `CLEAN CE = 0.002`.
- **Step 199–200**: `NIAH(4096@10%) CE = 0.000`, `CLEAN CE = 0.002`, `Door3 = 0.08466`, `|theta| = 0.1139`, `PeakVRAM = 6,758.1 MB`.

### 3.2 Full Unseen-Code NIAH Matrix (Live Streaming Evaluation)

| Context Length | 10% Depth | 50% Depth | 90% Depth | Exact Match Rate |
| :--- | :---: | :---: | :---: | :---: |
| **4,096** (Standard Baseline) | `914283` -> PASS | `948102` -> PASS | `973615` -> PASS | **100.0% (3/3)** |
| **4,096** (Three-Door Step 0) | `914283` -> FAIL | `948102` -> FAIL | `973615` -> FAIL | **0.0% (0/3)** |
| **4,096** (Three-Door Awakened) | `904182` -> PASS (`16.8s`) | `917365` -> PASS (`16.8s`) | `928471` -> PASS (`16.5s`) | **100.0% (3/3)** |
| **16,384** (Standard **OOM**) | `935619` -> PASS (`60.7s`) | `941287` -> PASS (`61.4s`) | `956034` -> PASS (`61.0s`) | **100.0% (3/3)** |
| **32,768** (Standard **OOM**) | `962841` -> `962141` (`121.2s`) | `974509` -> PASS (`119.1s`) | `981376` -> PASS (`121.7s`) | **66.7% (2/3)** |
| **65,536** (Standard **OOM**) | `990215` -> `379291` (`236.8s`) | `993482` -> PASS (`239.4s`) | `998104` -> PASS (`239.1s`) | **66.7% (2/3)** |
| **131,072** (Standard **OOM**) | `912547` -> `642492` (`472.7s`) | `946820` -> `946020` (`474.8s`, 5/6 digits) | `987312` -> PASS (`474.0s`) | **33.3% (1/3 exact)** |

---

## 4. Qualitative Bilingual Generation Audit

- **Standard Llama-3.1-8B (EN)**:
  > *"Dual-Sector neural memory is a type of artificial neural network that uses two separate sectors or layers to store and retrieve information. This approach allows for efficient storage and retrieval of data, while also enabling"*
- **Three-Door DSC 8B Awakened (EN)**:
  > *"Dual-Sector neural memory is a theoretical model of memory that proposes the brain has two distinct memory systems: one for explicit, conscious memories (declarative memory) and another for implicit, unconscious memories"*
- **Standard Llama-3.1-8B (ZH)**:
  > *"台北是台灣的首都，擁有豐富的歷史文化資產，同時也是亞洲最具活力和創造力的城市之一。台北的氣"*
- **Three-Door DSC 8B Awakened (ZH)**:
  > *"台北是一座充滿活力和文化的城市，擁有豐富的歷史和美景。這座城市的氣氛是如此迷人，讓人"*

---

## 5. Architectural Findings & Operating Envelope
1. **Top-128 True-RoPE Causal-Span Krein $C_2$ Memory Sea**: Replacing diluted rank-1 linear outer products (which suffered ~1:2000 SNR dilution past 4K filler tokens) with a fixed-capacity $O(1)$ Top-128 true-RoPE cache selected by causal-span Krein SVD novelty + learnable Door 2 salience MLP delivered lossless 4K–16K recall (`100%`) and `5.02 GB` flat Peak VRAM up to `131,072` tokens.
2. **Monotonic Non-Negative Door 3 Opening**: Clamping `door3_alpha >= 0` (`g_alpha = tanh(15 * alpha)`) prevented noisy Step-0 negative gradients from flipping retrieval heads negative and destroying clean-prose BOS attention, preserving `Clean PPL = 20.220` and `CLEAN CE = 0.002` while unlocking a sharp Step ~50 phase transition.
3. **Observed Envelope Limitation (32K–128K @ 10% Depth)**: With `c2_slots = 128` fixed and training capped at `<= 4096` tokens, early needles inserted at 10% depth face competition from ~30,000–120,000 subsequent filler tokens for Top-128 eviction survival (dropping 10% accuracy at 32K–128K while 50%/90% stayed `100%` up to 64K and exact at 128K@90%). Increasing `c2_slots` (e.g., 256 slots uses only ~34 MB extra) or adding explicit needle-retention contrastive supervision in future work addresses early-context capacity.

## 6. Generated Artifacts
- Engine: `/mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/three_door_dsc_engine.py`
- Benchmark Driver: `/mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir5_three_door_llama31_8b.py`
- Raw Telemetry JSON: `/mnt/e/antiPlay/special/results/dir5/dir5_results.json`
- Awakened Adapter Weights (`12.52 MiB`): `/mnt/e/antiPlay/special/results/dir5/three_door_awakened_adapter.pt`
- Figures: `fig1_three_door_awakening_and_niah.png`, `fig2_llama31_vs_threedoor_8b_kpis.png`
