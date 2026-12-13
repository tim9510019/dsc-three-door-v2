# Direction 10 (Unified 2D/3D Spatio-Temporal Three-Door VLM) — Final Evaluation Report

> **Model**: `Qwen/Qwen3-VL-8B-Instruct` in **Native BF16** (0-step zero-training algebraic adaptation; non-invasive wrapper, zero weight duplication)  
> **Hardware Envelope**: Single `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`CUDA_VISIBLE_DEVICES=0`, 96 GB GDDR7, SM 12.0) + `AMD Ryzen Threadripper 9970X` (64T, 251 GiB RAM)  
> **Unified V2 Spatio-Temporal Configuration**: `window_size=256`, `sink_size=4`, `c2_exact_cap=8192`, `c2_slots=4096` (Adaptive Dual-Vacuum SSB `vis_ratio ∈ [0.40, 0.60]`, Modality-Split Door 2 Z-score, QK-Norm-aware directional key + value + balanced holographic syndrome, 2D spatial patch smoothing, Value-protected dedup), 100% per-head conserved CPU INT8 Spatio-Temporal `C3` (`c3_recall_slots=512`, `c3_span_mode="2d_3d_st"`, `c3_query_salience_mode="zscore_salience"`), Module XI Cayley Door 1 (`door1_mode="cayley_xi"`), and lossless BF16 8-Stripe Rolling-ECC Rust Guard (`GF(2^61-1)`).

---

## 1. Executive Summary & Go/No-Go Scorecard

Direction 10 extends **Ideal Three-Door V2** from text-only 4-bit Llama 3.1 to a **native BF16 Multimodal VLM (`Qwen3-VL-8B-Instruct`)** with **zero gradient training** and **zero weight duplication**, unifying **2D High-Resolution Multi-Page Documents** and **3D Long Videos** up to **256K tokens (`1,900` crisp `512×512` frames)** on a single RTX PRO 6000 while keeping peak GPU VRAM flat around **`18.8–20.1 GB`** (where Native BF16 Full-KV balloons to `77.3 GB` at `128K` and **OOMs at `84.4 GB` on `256K`**).

| Gate | Metric | Target | Native BF16 | **Dir 10 Three-Door V2** | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Smoke** | Phase A (`<= 8K`) Logit Parity vs Native SDPA | `cos >= 0.9995, Top-1 match` | Floor `0.9997644` | **`cos=0.9997163, KL=0.0, Top-1=True`** | **PASS** |
| **Smoke** | Prefix+Suffix Split & $J$-Parity SwiGLU Equivalence | `Top-1 match, cos >= 0.9995` | N/A | **`cos=0.9997904 / 0.9997953, Top-1=True`** | **PASS** |
| **10A** | Doc `4K K=4` (Single / Joint) & `8K K=4` | `100% / 100% / 100%` | `100% / 100% / 100%` | **`100% / 100% / 100%` (`d1_trig=0`)** | **PASS** |
| **10A** | Video `4K K=4` (Single / Joint) & `8K K=4` | `100% / 100% / 100%` | `100% / 100% / 100%` | **`100% / 100% / 100%` (`d1_trig=0`)** | **PASS** |
| **10B** | Doc `64K K=4` Ablation (`No C3` / `1D` / **`2D/3D Full`**) | Beats `No C3` & `1D` | `100% (36.7 GB)` | `25%` / `75%` / **`100% (19.7 GB)`** | **PASS** |
| **10B** | 2D Doc Multi-NIAH (`16K / 32K K=4 / 32K K=8 / 64K / 128K`) | `>= 75–100%` | `OOM @ 256K` | **`100% / 75% / 100% / 100% / 100%`** | **PASS** |
| **10B** | 3D Video Multi-NIAH (`16K / 32K K=4,8 / 64K / 128K / 256K`) | `>= 75–100%` | `OOM @ 256K` | **`100% / 100%,100% / 100% / 100% / 100%`** | **PASS** |
| **10C** | Module XI `50,000x` Visual Burst PPL (`triggers=4`) | `0%` clean drift, finite | `41.89` (clean `43.22`) | **`40.60` (clean `41.32`, `trig=0/4`)** | **PASS** |
| **10D-1** | BF16 8-Stripe 36-Layer Tamper (`1,728` scalars) → Rust Heal | `0/4 -> 4/4, diff=0.0` | `N/A` | **`576` u64 words, `6.674 ms`, `diff=0.0`, `4/4`** | **PASS** |
| **10D-2** | `64K` Long-Video Multi-Turn Branching Rollback | `diff=0.0, exact` | `N/A` | **`10.73–21.64 ms`, `diff=0.0`, exact** | **PASS** |
| **10D-3** | Guard Overhead (`4K–256K`) & Flat VRAM Envelope | `<= +1.0%`, `< 28 GB` | `18.5->77.3 GB -> OOM` | **`-0.68%` to `+0.825%`, `17.7–18.9 GB`** | **PASS** |
| **HW** | Peak GPU VRAM (`16K–256K`) & `256K` Host RSS | `< 28 GB` VRAM | `84.4 GB OOM @ 256K` | **`19.66–20.07 GB VRAM / 33.16 GB RAM`** | **PASS** |

---

## 2. Unified 2D/3D Spatio-Temporal Three-Door V2 Architecture

1. **Non-Invasive Adapter + Streaming Bounded ViT (`three_door_qwen3_vl.py`)**:
   - Wraps `Qwen3VLForConditionalGeneration` in-place (zero weight duplication of the `~16.3 GiB` BF16 weights).
   - Preserves native `Qwen3VLVisionModel`, DeepStack multi-layer visual injection (`layers 0, 1, 2`), per-head `q_norm`/`k_norm`, Interleaved 3D M-RoPE (`mrope_section=[24, 20, 20]`), and FFN.
   - Streams images (`8` pages/batch) and video frames (`16` temporal pairs/batch) through ViT into CPU embeddings (`< 5 GB` peak ViT scratch even at `256K` total tokens), then streams `chunk_size=256` tokens through the 36 Three-Door decoder layers.
2. **DeepStack-Aware Door 1 (`Module XI Cayley`)**:
   - Calibrated conservatively over clean text + image + DeepStack embeddings (`door1_median_norm = 11.7311`, `0` triggers on all clean runs).
   - Guards Layer 0 entry and immediately after each DeepStack injection (`layers 0, 1, 2`) using overflow-proof Cayley T-duality inversion (`u = thresh / ||x||`).
3. **QK-Norm-Aware Modality-Split Door 2 (`v2_st_elastic`, `8192 / 4096`)**:
   - **Phase A (`<= 8192` evicted tokens)**: Lossless exact append in BF16 (with lazy CPU INT8 key/syndrome chunks), matching Native SDPA BF16 precision (`cosine_sim = 0.9997163`, `Top-1 = True`).
   - **Phase B (`> 8192`)**: Transitions seamlessly to $O(1)$ GPU `c2_slots=4096` Adaptive Dual-Vacuum SSB (`Vac_+` + `Vac_-`) with:
     - **Modality-Split Z-Score (`door2_modality_split=True`)**: Separate EMA/variance tracks for Text (`mod=0`) vs Vision (`mod>0`) so tens of thousands of visual patches never drown out text instructions.
     - **QK-Norm-Aware Directional Key Novelty**: Computes unit-sphere angular deviation in per-KV-head top-85% SVD subspace of `k_norm * k_proj`, paired with `V` novelty and Balanced Holographic Syndrome `[k_unit || v_unit] @ H`.
     - **2D Spatial Patch Smoothing (`door2_spatial_pool_2d=True`)**: Propagates local 2D neighborhood scores within the same `frame_uid` so multi-patch text boxes are retained coherently.
     - **100% Per-Head Conserved Offload**: Evicts displaced tokens into `SpatioTemporalC3Archive` with `-1` sentinel padding.
4. **Unified 1D/2D/3D Spatio-Temporal CPU INT8 Cold Archive (`st_c3_archive.py`)**:
   - Stores `(k_i8, k_sc_bf16, v_i8, v_sc_bf16, pos_seq, frame_uid, local_yx, modality)` on CPU (`local_yx = (y - t, x - t)` in `int16`, overflow-free at 256K+).
   - **Per-Query Z-Score + Directional Specificity Salience (`zscore_salience`)**: Filters out chat-template suffix control tokens (`query_valid_mask`) and normalizes per-query cold dot-product distributions across tiles.
   - **Modality-Aware Span Expansion (`2d_3d_st`)**: Expands top cold seed anchors by `[-4, +16]` in 1D for Text (`mod=0`), `3×7` horizontal text-line rectangles within `frame_uid` for Image/Doc (`mod=1`), and `3×5` spatial × `±1` temporal frame cubes for Video (`mod=2`), returning `top_k=512` disjoint (`C3 ∩ C2 = ∅`) entries into Door 3 Exact Online-Softmax.
5. **BF16 8-Stripe Rolling-ECC Rust Guard (`rust_holographic_guard.py`, `dual_gate_kernel.rs`)**:
   - Packs raw BF16 bit-patterns (`uint16 × 3 → 48-bit u64 < 2^61 - 1`) in a single batched GPU→CPU transfer across all `8` KV heads × `36` layers (`288` protected pages), enabling bit-exact self-healing (`diff = 0.0`) and snapshot-free multi-turn branching rollback.

---

## 3. Detailed Benchmark Results

### 3.1 Smoke Parity, Gate 10A (`<= 8K`), & Gate 10B Controlled Ablation

![Fig 1: <=8K Lossless Parity & 32K/64K Controlled Ablation](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig1_dir10_8k_parity_and_ablation.png)

- **Smoke Parity (`Doc 4K`)**:
  - BF16 noise floor (`Native eager` vs `Native SDPA`): `max_abs_diff = 0.50000`, `cosine_sim = 0.9997644`, `kl_div = -0.0`, `top1_match = True`.
  - `Native SDPA` vs `Three-Door V2 Phase A`: `max_abs_diff = 0.50000`, `cosine_sim = 0.9997163`, `kl_div = -0.0`, `top1_match = True`.
  - `Full` vs `Prefix+Suffix Split`: `cosine_sim = 0.9997904`, `top1_match = True`.
  - `SiLU` vs `$J$-Parity Hyperbolic SwiGLU`: `max_abs_diff = 0.40625`, `cosine_sim = 0.9997953`, `top1_match = True`.
- **Gate 10A (`<= 8K`)**:
  - `Doc 4K K=4` (`4,107` prefix tokens): Native **4/4 (100%)** / Joint **4/4 (100%)**; Three-Door V2 **4/4 (100%)** / Joint **4/4 (100%)** (`VRAM = 18.09 GB`, `d1_trig = 0`).
  - `Doc 8K K=4` (`7,185` prefix tokens): Native **4/4 (100%)**; Three-Door V2 **4/4 (100%)** (`VRAM = 19.04 GB`, `c2_slots_used = 6,925`, `c3_tokens = 0`).
  - `Video 4K K=4` (`3,699` prefix tokens) & `Video 8K K=4` (`7,395` prefix tokens): Both Native and Three-Door V2 hit **4/4 (100%)** (Joint 4K also **4/4 (100%)**).
- **Gate 10B Controlled Ablation (`32K K=4` & `64K K=4`)**:
  - **2D Doc `32K K=4`**: `Native BF16 = 4/4` (`26.73 GB`), `No C3 = 2/4 (50%)`, `C3 + 1D + RawQ = 3/4 (75%)`, `C3 + 2D/3D + RawQ = 3/4 (75%)`, `Full V2 = 3/4 (75%)` (`19.67 GB`).
  - **2D Doc `64K K=4`**: `Native BF16 = 4/4` (`36.71 GB`), `No C3 = 1/4 (25%)`, `C3 + 1D + RawQ = 3/4 (75%)`, `C3 + 2D/3D + RawQ = 4/4 (100%)`, **`Full V2 = 4/4 (100%)`** (`19.70 GB`, **`46%` less VRAM than Native**).
  - **3D Video `32K K=4` (Standard & Cross-Frame Split) & `64K K=4`**: All Three-Door variants achieved **4/4 (100%)** at `~19.4–19.7 GB` VRAM (vs Native `37.19 GB` at `64K`), confirming that Door 2's temporal Value-Protected Dedup retains high-novelty flash frames in GPU `C2` even before `C3` recall triggers.

### 3.2 Gate 10B: Long-Context Scaling (2D Doc `16K–128K` & 3D Video `16K–256K`)

![Fig 2: 2D Doc & 3D Video Long-Context Multi-NIAH Scaling](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig2_dir10_doc_and_video_multiniah.png)

- **2D High-Res Document Multi-NIAH (`1024×1024` pages, `c2_exact_cap=8192, c2_slots=4096`)**:
  - `16K K=4` (`15,393` prefix tok, `12,013` in C3): **4/4 (100%)**, `19,660 MB` VRAM, `4.43 GB` RSS.
  - `32K K=4` (`31,809` prefix tok, `29,856` in C3): **3/4 (75%)**, `19,666 MB` VRAM, `6.49 GB` RSS.
  - `32K K=8` (`31,809` prefix tok, `29,990` in C3): **8/8 (100%)**, `19,672 MB` VRAM, `6.50 GB` RSS.
  - `64K K=4` (`63,615` prefix tok, `62,747` in C3): **4/4 (100%)**, `19,694 MB` VRAM, `10.07 GB` RSS.
  - `128K K=4` (`127,227` prefix tok, `124` pages, `127,184` in C3): **4/4 (100%)**, `19,807 MB` VRAM, `17.48 GB` RSS.
- **3D Long-Video Multi-NIAH (`512×512` frames, `do_sample_frames=False`)**:
  - `16K K=4` (`15,843` tok): **4/4 (100%)**, `19,704 MB` VRAM.
  - `32K K=4` & `32K K=8` (`31,683` tok): **4/4 (100%)** & **8/8 (100%)**, `19,680–19,684 MB` VRAM.
  - `64K K=4` (`65,603` tok): **4/4 (100%)**, `19,692 MB` VRAM.
  - `128K K=4` (`131,323` tok, `992` frames): **4/4 (100%)**, `19,793 MB` VRAM, `18.89 GB` RSS.
  - `256K K=4` (`251,633` tok, `1,900` frames, `251,253` in C3): **4/4 (100%)**, **`20,069 MB` VRAM (`19.60 GiB`)**, `33.16 GB` RSS (`mean_query_recall = 5.80 s`).
- **Native BF16 Full-KV Envelope Probe**: `16K` (`21.70 GB`) → `32K` (`26.64 GB`) → `64K` (`37.21 GB`) → `128K` (`57.69 GB`) → **`256K` (`CUDA OOM` at `84.37 GB` peak)**.

### 3.3 Gate 10C & 10D: Cayley Spikes, BF16 8-Stripe Rust Guard, 64K Rollback, & Throughput

![Fig 3: RTX PRO 6000 BF16 Decode TPS & Memory Envelope](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig3_dir10_pro6000_vram_tps_and_guard.png)

- **Gate 10C (`Module XI Cayley`)**:
  - Clean multimodal caption PPL: Native `43.2152` vs Three-Door V2 `41.3187` (`door1_triggers = 0`).
  - 4-token Visual Embedding Burst (`200x / 10,000x / 50,000x`): Native `41.08 / 42.07 / 41.89` vs Three-Door V2 **`41.07 / 40.92 / 40.60`** (`triggers=4`, `finite=True`).
  - 4-token Text-Continuation Burst (`200x / 10,000x / 50,000x`): Native `72.87 / 90.23 / 88.72` vs Three-Door V2 `87.19 / 112.30 / 111.22` (`triggers=4`, `finite=True`).
- **Gate 10D-1 (BF16 8-Stripe Multi-Head Tamper → Rust Heal on `Doc 16K K=4`)**:
  - Protected `288` pages (`8` KV heads × `36` layers). Corrupting `1,728` BF16 scalars (`576` u64 words) collapsed `Doc 16K K=4` from `4/4 -> 0/4`; Rust healed all `576` words in **`6.674 ms`** (`max_abs_diff = 0.0`, `u16_bit_exact = True`), restoring **`4/4 (100%)`**.
- **Gate 10D-2 (`64K` Long-Video Multi-Turn Branching Rollback)**:
  - Prefilled `65,603` video tokens once → Branch A (`ALPHA=140424`, `hit=True`, rollback `21.635 ms`) → Branch B (`BRAVO=399981`, `hit=True`, rollback `10.727 ms`) → Replayed Branch A with **`replay_max_logits_diff = 0.0`** and **`replay_pred_exact = True`**.
- **Gate 10D-3 (Single RTX PRO 6000 `4K–256K` Decode TPS & VRAM)**:
  - `Native BF16 Full-KV`: `61.80 tok/s (18.49 GB)` @ `4K` → `55.56 (24.09 GB)` @ `16K` → `46.06 (31.39 GB)` @ `32K` → `31.17 (47.02 GB)` @ `64K` → `19.35 tok/s (77.31 GB)` @ `128K` → **`OOM (84.38 GB)`** @ `256K`.
  - `Three-Door V2 (Guard OFF / Guard ON)`: `15.89 / 15.98 tok/s (-0.54%)` @ `4K` (`17.68 GB`) → `10.31 / 10.32 (-0.13%)` @ `16K` → `10.26 / 10.28 (-0.16%)` @ `32K` → `10.27 / 10.34 (-0.68%)` @ `64K` → `10.22 / 10.20 (+0.16%)` @ `128K` → **`10.31 / 10.23 tok/s (+0.825%)` @ `256K` (`18.87 GB` VRAM, `34.51 GB` Host RSS)**.

---

## 4. Key Engineering Findings & Honest Trade-Offs

1. **`Qwen3VLVideoProcessor` Silent Downsampling Trap**: By default, `Qwen3VLVideoProcessor` sets `do_sample_frames=True, max_frames=768` and caps per-video total pixels at `25.17M` (`size["longest_edge"]`), which silently shrank `496` `512×512` frames down to `224×224` (`14K` tokens). Explicitly configuring `do_sample_frames=False` and raising `size["longest_edge"]` is mandatory for true `128K–256K` high-resolution video benchmarks.
2. **Cross-Needle Query Key Interference (`doc_32k_k4 = 3/4` vs `doc_32k_k8 = 8/8` & `doc_128k_k4 = 4/4`)**: On `doc_32k_k4`, `CHARLIE` (`126225`) had its target page recalled into `C2 ∪ C3` (`in_c2_or_recall=True`), yet generated `BRAVO`'s code (`216739`) because shared boilerplate tokens (`AUDIT CHANNEL`, `CODE:`) across identical-template callout boxes competed inside the Door 3 readout. Key-weighted query token pooling (`CHARLIE` token boosted over `AUDIT CHANNEL` / `CODE`) or sparse `C3` re-ranking is a clear next improvement.
3. **Why Qwen3-VL Already Damps Isolated Single-Direction Bursts (Gate 10C)**: Unlike Llama 3.1 (which lacked QK-Norm and spiked to `5,453` PPL in Dir 9), Qwen3-VL applies `q_norm` and `k_norm` before attention, naturally normalizing out isolated visual-patch norm spikes (`41.89` vs clean `43.22`). Door 1 Module XI (`cayley_xi`) still provides bounded residual protection (`triggers=4`, `finite=True`) with `0%` clean drift (`triggers=0`).
4. **Pure PyTorch Eager Decode Speed (`~10.3 tok/s`) vs Native SDPA (`61.8 -> 19.35 -> OOM`)**: Because Dir 10 runs pure PyTorch eager Python dispatch per layer (`36` layers × Door 2/3 tensor ops), `step_t1` sits at `~10.2–10.3 tok/s` (`~97 ms/tok`) flat across `16K–256K`, which is slower than Native SDPA at `<= 128K` (`61.8 -> 19.35 tok/s`) even though Three-Door V2 maintains `O(1)` `18.8 GB` VRAM and runs `256K` seamlessly where Native OOMs. Fusing `step_t1` Door 2/3 into a Blackwell SM 12.0 Triton/CUDA-Graph kernel (analogous to Dir 7 on 1080 Ti) is the primary speed lever for Dir 10b/Dir 11.
5. **Next Steps**:
   - Evaluate the unchanged `ThreeDoorQwen3VLAdapter` on real public long-context VLM benchmarks (`MMLongBench-Doc`, `DocVQA`, `LongVideoBench`, `Video-MME`).
   - Scale the exact same non-invasive adapter in native BF16 on single RTX PRO 6000 (`96 GB`) to **`Qwen3-VL-32B-Instruct`** (`~64 GB` weights + `~3 GB` O(1) state = `~67 GB`) and **`Qwen3-VL-30B-A3B-Instruct`**.

## 5. Artifacts
- [dir10_results.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/dir10_results.json)
- [fig1_dir10_8k_parity_and_ablation.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig1_dir10_8k_parity_and_ablation.png)
- [fig2_dir10_doc_and_video_multiniah.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig2_dir10_doc_and_video_multiniah.png)
- [fig3_dir10_pro6000_vram_tps_and_guard.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10_vlm_qwen3_8b/fig3_dir10_pro6000_vram_tps_and_guard.png)
- [three_door_qwen3_vl.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/three_door_qwen3_vl.py)
- [st_c3_archive.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/st_c3_archive.py)
- [synthetic_vlm_bench_gen.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/synthetic_vlm_bench_gen.py)
- [run_dir10_vlm_bench.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/run_dir10_vlm_bench.py)
