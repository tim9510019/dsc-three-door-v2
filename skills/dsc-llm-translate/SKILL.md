---
name: dsc-llm-translate
description: >-
  Use this skill to perform training-free (zero-shot / distillation-free)
  algebraic translation of pretrained Llama 3.1, Qwen2.5, or Qwen3 safetensors
  LLMs (0.5B to 8B) into Dual-Sector / Hybrid-Krein O(1)-state DSC models via
  Dequantize -> FP32 Algebraic Translation -> Re-quantize (W4A16 INT4 / W8A16
  INT8), and benchmark real perplexity, text generation, peak VRAM, and Prefill
  / Decode TPS up to 128K context on AMD 9950X3D + NVIDIA GTX 1080 Ti.
---

# DSC Zero-Shot LLM Translation & Quantized 1080 Ti Inference (`LLM2DSC`)

Use this skill to convert pretrained Llama 3.1 / Qwen2.5 / Qwen3 checkpoints into **O(1)-state Dual-Sector / Hybrid-Krein** architectures **without gradient training or distillation**, audit every algebraic approximation step honestly, and deploy packed INT4 (`W4A16`) / INT8 (`W8A16`) models on GTX 1080 Ti (11 GB VRAM).

## Core Reference

Read [zero_shot_translation_math.md](./references/zero_shot_translation_math.md) first — it documents the exact mathematical audit of all 4 zero-shot conversion steps (what breaks catastrophically when done naively vs exact zero-error algebraic formulations) and the GTX 1080 Ti 484 GB/s GDDR5X TPS roofline physics.

## Hardware Policy (AMD 9950X3D + GTX 1080 Ti)

- **Dequantize & Algebraic Translation (SVD, RMSNorm Folding, Calibration)**: Run in **FP32 on AMD 9950X3D CPU** (109 GiB RAM easily holds an entire 16 GB FP16 / 32 GB FP32 8B model during SVD & weight folding!).
- **Quantized Inference (`W4A16` INT4 / `W8A16` INT8)**: Deploy packed weights to **GTX 1080 Ti** (an 8B INT4 model takes ~4.3 GB VRAM, leaving >6.5 GB headroom for long context).
- **Never convert directly on INT4 integers**: Always follow `INT4 -> Dequantize FP32 -> Algebraic Translate -> Re-quantize INT4`.

## Procedures

### 1. Run Full Direction 4 Ablation, Real LLM Conversion & 8B 128K TPS Benchmark

Run [run_dir4_llm2dsc_bench.py](./scripts/run_dir4_llm2dsc_bench.py) to:
1. Run an honest 4-step ablation (naive blueprint steps vs exact mathematical equivalents) on a real local pretrained checkpoint (defaults to local `Qwen2.5-1.5B-Instruct`, or pass `--model-dir /path/to/Llama-3.1-8B-or-Qwen3-8B`).
2. Execute the complete `INT4 -> Dequant FP32 -> LLM2DSC-Exact -> Re-quant INT4` round-trip and compare Perplexity, Top-1/Top-5 logit agreement, KL divergence, real Chinese/English/Code text generation, and extreme outlier-spike resilience.
3. Benchmark real **8B-scale (`Llama 3.1 8B / Qwen3-8B` geometry) Packed INT4** Prefill TPS, Decode TPS, and Peak VRAM from `T = 512` up to `T = 128K` on GTX 1080 Ti.

```bash
PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir4_llm2dsc_bench.py \
  --device cuda --out-dir results/dir4_llm2dsc
```

### 2. Translate Any Local Llama / Qwen2.5 / Qwen3 Checkpoint

Use [llm2dsc_engine.py](./scripts/llm2dsc_engine.py) programmatically or via CLI to load any HuggingFace safetensors directory (`config.json` + `*.safetensors` + `tokenizer.json`), fold RMSNorm gains, convert SwiGLU to exact $J$-parity hyperbolic form, swap $O(T)$ KV-cache for $O(1)$ `Sink + SlidingWindow + KreinState`, and export/run in `W4A16` INT4.

## Validation Criteria

- Verify `Exact_Step4_ParityHypSwiGLU` preserves Perplexity within `< 0.1%` of original FP16.
- Verify `LLM2DSC-Exact` (`W4A16` INT4 round-trip) retains **>90% next-token coherence** and produces fluent multilingual/code generations zero-shot (zero training!).
- Verify 8B INT4 `DSC-HybridKrein` keeps VRAM flat (`< 6.5 GB`) up to `128K` context while Standard 8B INT4 hits the 11 GB GTX 1080 Ti OOM ceiling at `64K`.

## Direction 5: Three-Door DSC 8B + 200-Step Synthetic Haystack Awakening (Route B)

Run Route B translation on real `Meta-Llama-3.1-8B-Instruct-4bit`:
1. **Lossless Absorbed RMSNorm Folding (`absorbed_col_scale`)**: direct lossless MLX `W4A16` repack + FP32 per-channel input scale $\gamma$ inside `QuantLinearW4Affine.forward` (zero RMSNorm layers, zero double 4-bit re-quantization drift; matches original 4-bit Wiki PPL `4.6062` vs `4.6085` and Clean PPL `18.3176` vs `18.3117`).
2. **Stage 1–3 Topology**: Top-85% SVD $M_{write}$ (`82.7/128` rank), FFN redirected 1:1 to Door 3 $F_3$ with exact $J$-parity hyperbolic SwiGLU, Door 1 `>=100x` spike quarantine (`43.5%` lower 200x spike PPL), Step 0 Phantom Lock (`0.0%` 4K NIAH), `< 15 MB` trainable (`10.52 MB` FP32 head-space Door 2 + Door 3 adapters).
3. **2048-Slot Anti-Duplicate $C_2$ Memory + GQA/Checkpointed Stage 4**: `--c2-slots 2048` with Krein cosine novelty suppression (`c2_dedup=True`) + GQA-native `_door3_readout` + per-layer activation checkpointing fits 200-step Stage 4 inside `5968.8 MB` Peak VRAM and achieves **`100% (15/15)` Unseen-Code NIAH from 4K to 128K** at a flat `5.82 GiB` (`5959.7 MB`) $O(1)$ inference footprint on GTX 1080 Ti:

```bash
PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir5_three_door_llama31_8b.py \
  --steps 200 --lr 3e-3 --chunk-size 512 --c2-slots 2048 --device cuda \
  --out-dir /mnt/e/antiPlay/special/results/dir5_s2048 --reuse-phase-a
```

## Direction 6 (Milestone 1): Real Long-Document PPL & Multi-Needle Concurrent NIAH + Zero-Awakening Passthrough

Evaluate real **PG19 books (`32K–64K`)**, **GovReport (`16K`)**, and **Multi-Needle Concurrent NIAH (`K=2, 4, 8`)** with `run_dir6_long_bench.py` and the **0-step Zero-Awakening Exact Online-Softmax** breakthrough (`run_dir6_zero_awaken.py`):

- **Root fixes**: Keep `sink_size=4` BOS tokens permanently pinned in Visible Sector $P$ + `door2_imp_weight=1.0` Heavy-Hitter eviction + `door3_exact_passthrough=True` (`0` gradient steps required).
- **Verified results on `Meta-Llama-3.1-8B-Instruct-4bit` (`GTX 1080 Ti`)**:
  - **PG19**: `8K` mean PPL `11.009` vs Standard `10.876` (`+1.2%`); full `32K–64K` mean `11.277` (Book 0 at `64K` = `8.343`) in `5,848.0 MB` Peak VRAM (`Std OOM >= 16K`).
  - **GovReport**: `8K` mean PPL `5.969` vs Standard `5.836` (`+2.3%`); `16K` mean `6.069` in `5,846.1 MB` Peak VRAM.
  - **Multi-NIAH (`City-Guide`)**: `4K K=4` (`100%` single + `100%` Joint), `16K K=8` (`100%`, `8/8`), `32K K=8` (`87.5%`), `64K/128K K=4` (`50%`), and `PG19 K=1` (`100%` at `4K/16K/32K`) + Single-10% (`100%` `4K–128K`).

```bash
PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir6_zero_awaken.py \
  --device cuda --out-dir /mnt/e/antiPlay/special/results/dir6_zero_awaken
```

## Direction 7 (Milestone 2): SM 6.1 Packed W4A16 Fused GEMV & Zero-Sync C++/CUDA 128K Decode

Bypass PyTorch W4 unpack (~`4.2–4.6 GB/s`, `~1.0 tok/s`) and Python eager dispatch overhead via custom Pascal SM 6.1 CUBIN kernels (`w4a16_cuda_kernels/w4a16_gemv_sm61.cu`), C++ Driver API runner (`w4a16_driver_ext.cpp`, compiled directly via `g++ -shared` without `setuptools`), and `ThreeDoorFastDecodeSession` (`w4a16_cuda_ops.py`) with amortized 64-token Door 2 flush:

- **Standalone SM 6.1 GEMV Roofline**: `lm_head` **`312.6 GB/s`** (**96.9%** of measured `322.7 GB/s` D2D copy ceiling, **73.7x** over PyTorch); `gate/up_proj` `283.2 GB/s (61.5x)`; `down_proj` `278.9 GB/s (60.6x)`; `q/o_proj` `243.6 GB/s (56.8x)`; `door3_c2_t1` `57.45 us (4.46x)`.
- **End-to-End 8B Decode up to `128K` (`run_dir7_cuda_gemv_bench.py`)**: **`42.93 tok/s`** at `512`, **`40.39 tok/s`** at `32K`, and **`38.77 tok/s` (`25.80 ms/tok`, `Prefill=303.6 tok/s`) at `131,072` (128K)** in **`5,544.2 MB` Peak VRAM** — **`36.9x–40.5x`** faster than PyTorch Eager while keeping `City 4K K=4` Multi-NIAH at `100% (4/4)` and shifting GPU runtime to `72.6%` pure GEMV weight streaming.

```bash
PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir7_cuda_gemv_bench.py \
  --reuse-baseline-json /mnt/e/antiPlay/special/results/dir7_cuda_w4a16_gemv/dir7_results.json
```

## Memory Safety Policy (`memory_guard.py`)

- All 8B GPU/CPU scripts import `memory_guard` **before** `torch` (configuring `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.75`) and call `memory_guard.install_memory_guard()` for dynamic WDDM-safe VRAM capping (`hard_vram_limit_mb=8500`, `wddm_headroom_mb=1024`) + physical `VmRSS` / `MemAvailable` watchdog protection.
- Never use `RLIMIT_AS` with CUDA. For long-running or untrusted runs, wrap with the external process-group supervisor:
  ```bash
  python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/memory_guard.py \
    --max-rss-gb 32 --min-avail-gb 16 -- <command...>
  ```

## Direction 8 (Modules XI, V-B, XII) Verified Results & Safe Runbook

- **Gate 1 (`gate1_module_xi.json`)**: Module XI Cayley Door 1 achieves `373.4 / 423.7 / 425.8` PPL at `200x / 10,000x / 50,000x` spikes (`4.57x` lower than Hard-Clamp, `-92.2%` vs Standard) with 0% clean drift (`Wiki=4.6155`, `Clean=18.3134`).
- **Gate 2 (`gate2_module_vb_xii.json`)**: Module V-B Dual-Vacuum SSB + Module XII Holographic Syndrome boosts PG19 `16K K=4` Multi-NIAH to `100% (4/4)` (+75 pts over Dir 6) and PG19/GovReport PPL to `11.2332 / 6.0516`.
- **Gate 3 (`gate3_rust_guard.json`)**: Native Rust C-ABI Mersenne `GF(2^61-1)` Guard (`libdualgate.so`) heals 64/64 u64 words bit-exactly (`max_abs_diff=0.0`, `u16_bit_exact=True`, recovering City 4K K=4 from `0/4` to `4/4`), executes 16K branching rollback in `1.38–1.62 ms` (`replay_max_logits_diff=0.0`), and sustains **`40.66 tok/s` (`+2.62%` overhead) at 128K** in **`4,975.8 MB` Peak VRAM**.
- **Full Report & Figures**: [dir8_modules_xi_vb_xii_report.md](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/dir8_modules_xi_vb_xii_report.md) and [dir8_results.json](file:///mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/dir8_results.json).
  ```bash
  PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/memory_guard.py \
    --max-rss-gb 32 --min-avail-gb 16 -- \
    python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_gate3_rust_guard.py && \
  python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir8_modules_xi_vb_xii.py
  ```

## Direction 9 (Ideal Three-Door V2) Verified Results & Safe Runbook

- **Unified V2 Architecture (`door2_mode="v2_elastic"`)**: Two-stage elastic GPU $C_2$ (`c2_exact_cap=8192` lossless Phase A with lazy CPU chunk lists $\rightarrow$ `c2_slots=4096` Adaptive Dual-Vacuum SSB `vis_ratio ∈ [0.40, 0.60]`, `door2_per_head_weight=0.50`, `door2_val_protect=True`), exact 100% per-head conserved CPU INT8 Cold Archive (`c3_cold_archive.py`, `c3_recall_slots=256`, `span_left=16, span_right=4`), 16-split CUDA Door 3 readout (`w4a16_driver_ext.cpp`), and batched 8-stripe Rolling-ECC Rust Guard (`guard_rolling_stripes=8`, `guard_verify_stride=16`).
- **Gate 9A (`<= 8K` Lossless Parity)**: PG19 `8K` Cum PPL **`10.8769`** vs Native `10.8763` (`+0.005%`); GovReport `8K` Cum PPL **`5.8356`** vs Native `5.8357` (`-0.002%`); PG19 `4K/8K K=4` = **`100% / 100%`**; City `4K K=4` = **`100% / Joint 100%`**.
- **Gate 9B (`16K–128K` Long PPL & Multi-NIAH)**: Full PG19 (`64K/32K/32K`) **`10.9971`**, GovReport (`16Kx3`) **`5.8231`**; PG19 `16K K=4` = **`100%`**, `32K K=4` = **`75%`** (up from Dir 8 `0%`); City `16K K=8` = **`100%`**, `32K K=4/8` = **`100% / 100%`**, `64K/128K K=4` = **`75% / 75%`**; Single-10% `4K..128K` = **`100% (4/4)`** (`Peak VRAM <= 7,327.5 MB`, `128K RAM RSS = 10.63 GB`).
- **Gate 9C & 9D (Cayley Spikes & 8-Stripe Rolling-ECC)**: `50,000x` spike PPL **`213.55`** (`triggers=4`, `0%` clean drift); `1,536` multi-head tamper healed bit-exactly (`512` u64 words, `14.89 ms`, `diff=0.0`, `0/4 -> 4/4`); 16K rollback `diff=0.0`; **`39.24 tok/s` (`-0.20%`) at 4K** and **`35.50 tok/s` (`+0.34%`) at 128K** (`5,210.1 MB` VRAM).
- **Full Report & Figures**: [dir9_v2_final_report.md](file:///mnt/e/antiPlay/special/results/dir9_v2_final/dir9_v2_final_report.md) and [dir9_results.json](file:///mnt/e/antiPlay/special/results/dir9_v2_final/dir9_results.json).
  ```bash
  PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/memory_guard.py --max-rss-gb 32 --min-avail-gb 16 -- \
    python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir9_v2_final_bench.py --phase gate9a_9c_9d --chunk-size 256 && \
  PYTHONUNBUFFERED=1 python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/memory_guard.py --max-rss-gb 32 --min-avail-gb 16 -- \
    python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir9_v2_final_bench.py --phase gate9b_long_niah --chunk-size 256 && \
  python3 /mnt/e/antiPlay/special/skills/dsc-llm-translate/scripts/run_dir9_v2_final_bench.py --phase plot
  ```

## Direction 10 (Unified 2D/3D Spatio-Temporal Three-Door VLM — `Qwen3-VL-8B-Instruct` Native BF16)

Non-invasive zero-training adapter ([three_door_qwen3_vl.py](./scripts/three_door_qwen3_vl.py)) + 1D/2D/3D Spatio-Temporal CPU INT8 Cold Archive ([st_c3_archive.py](./scripts/st_c3_archive.py)) + BF16 (`uint16x3`) 8-Stripe Rust Guard ([rust_holographic_guard.py](./scripts/rust_holographic_guard.py)) evaluated on single **NVIDIA RTX PRO 6000 Blackwell (96 GB, `CUDA_VISIBLE_DEVICES=0`)** with `c2_exact_cap=8192, c2_slots=4096, c3_recall_slots=512, window_size=256, sink_size=4`:

- **Key VLM Adaptations**: Bounded streaming ViT micro-batching (`< 5 GB` scratch), DeepStack-aligned Door 1 Cayley quarantine (`layers 0–2`), Modality-Split Door 2 Z-score (Text vs Vision), QK-Norm-aware directional key + value + balanced holographic syndrome, 2D spatial patch smoothing, Per-Query Z-score salience (`query_valid_mask`), and 1D/2D (`3×7`)/3D (`3×5×±1`) Spatio-Temporal `C3` span expansion.
- **Verified Results (`Qwen3-VL-8B-Instruct` BF16)**:
  - **Smoke & Gate 10A (`<= 8K`)**: Phase A vs Native SDPA `cosine_sim=0.9997163`, `Top-1=True`; `Doc 4K/8K K=4` & `Video 4K/8K K=4` all **4/4 (100%)** (`d1_trig=0`).
  - **Gate 10B Ablation & Scaling**: `Doc 64K K=4` climbs from `25%` (`No C3`) and `75%` (`1D+RawQ`) to **`100% (4/4)`** (`2D/3D Full V2` at `19.7 GB` VRAM vs Native `36.7 GB`); **2D Doc** achieves `16K/32K K=8/64K/128K = 100%` (`32K K=4 = 75%`); **3D Video** achieves **`16K–256K` (`1,900` crisp `512×512` frames) all `100%`** in **`19.66–20.07 GB` VRAM** (`33.16 GB` RAM @ `256K`), while Native BF16 balloons to `77.31 GB @ 128K` and **OOMs @ `256K` (`84.38 GB`)**.
  - **Gate 10C & 10D**: `50,000x` visual burst PPL `40.60` vs Native `41.89` (`trig=4`); `1,728`-scalar (`576` u64 words) multi-head BF16 tamper healed in **`6.674 ms` (`diff=0.0`, `u16_bit_exact=True`, `0/4 -> 4/4`)**; `64K` video branching rollback `10.73–21.64 ms` (`replay_max_logits_diff=0.0`); `4K–256K` Decode TPS stays flat (`15.98 tok/s @ 4K`, `10.23–10.34 tok/s @ 16K–256K`) with Rust Guard overhead **`-0.68%` to `+0.825%`** in pure PyTorch eager.
- **Full Report & Figures**: [dir10_vlm_final_report.md](../../results/dir10_vlm_qwen3_8b/dir10_vlm_final_report.md) and [dir10_results.json](../../results/dir10_vlm_qwen3_8b/dir10_results.json).
  ```bash
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
    skills/dsc-llm-translate/scripts/run_dir10_vlm_bench.py --phase all
  ```

## Direction 10b (Blackwell SM 12.0 Triton + CUDA-Graph Fast `step_t1` & Real Public VLM Benchmarks)

Zero-overhead Blackwell SM 12.0 inference engine ([sm120_triton_ops.py](./scripts/sm120_triton_ops.py) + [sm120_fast_decode.py](./scripts/sm120_fast_decode.py)) combining in-place `[q,k,v]`/`[gate,up]` BF16 weight fusion, 6 CUDA-Graph-safe Triton `3.6.0` kernels (`triton_three_door_flash_decode_t1` @ `14.74 us/layer`, `triton_qknorm_mrope_scatter_t1`, `triton_rmsnorm_door1_bf16`, `triton_residual_add_rmsnorm_bf16`, `triton_swiglu_bf16`, `triton_advance_state_t1`), a single 36-layer CUDA Graph, `flush_slack=60` amortized Door 2 flush (preserving active `C3` recalls), and static 8-Stripe BF16 Rust Guard verification:

- **Synthetic TPS & VRAM Roofline (`4K -> 256K`, `CUDA_VISIBLE_DEVICES=0`)**: Flat **`88.50 tok/s @ 4K`** -> **`84.23 tok/s @ 16K`** -> **`83.76 tok/s @ 256K`** with Guard ON (`-2.09%` to `+0.11%` overhead, **`18.98–21.81 GB`** VRAM; `81.9%–86.5%` of RTX PRO 6000 `102.3 tok/s` BF16 GEMV ceiling), strictly beating Native BF16 (`62.45 @ 4K -> 19.32 @ 128K -> OOM @ 256K`) and Dir 10 Eager (`10.2–10.3 tok/s`, `8.16×` speedup).
- **Real `MMLongBench-Doc` (`17` PDFs up to `198` pages / `115.6K` tok, `139` QAs)**: **`0` OOMs**, `30.22%` exact accuracy (`31.96%` ANLS score) vs chunked Native BF16 `36.69%` (`38.90%`), while running **`2.17×` faster** (`69.40` vs `32.05 tok/s`) in **`22.96 GB`** vs `39.75 GB` (`42.2%` lower VRAM).
- **Real `Video-MME Long` (`21` MP4s / `63` QAs @ `384f`/`50K` + `6` dense @ `1024f`/`135K` & `1900f`/`250K`)**: `65.08%` vs `66.67%` @ `50K` (`2.61×` faster: `94.57` vs `36.22 tok/s`), **exact tie `55.56%`** @ `135K` (`5.02×` faster: `94.59` vs `18.86 tok/s`, `22.99` vs `43.74 GB`), and **`+5.56%` higher (`55.56%` vs `50.00%`)** @ `250K` (**`8.28×` faster**: `94.59` vs `11.43 tok/s`, `23.48` vs `66.52 GB` VRAM).
- **Full Report & Figures**: [dir10b_final_report.md](../../results/dir10b_blackwell_real_vlm/dir10b_final_report.md) and [dir10b_results.json](../../results/dir10b_blackwell_real_vlm/dir10b_results.json).
  ```bash
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
    skills/dsc-llm-translate/scripts/run_dir10b_fast_and_real_bench.py --phase all
  ```

## Direction 10c (Unified Modality-Agnostic Structural Three-Door V2.5)

Single unified VLM configuration (zero per-dataset/modality rules) integrating **Double-Centered Query-Contrastive Scoring** (`t_probe=192, dim=2, beta=0.80`), **2-Pass Top-Down Cross-Layer Consensus** (`probe_layers=(8,12,16,20,24,28,32)`), **Stratified `C2` Index Skeleton** (`15% = 614` uniformly distributed slots with 100% conservation across all `36×8` heads), **Entropy-Adaptive Unit Water-Filling + Cross/Axis Local Expansion** (`c3_recall_slots=1536`, `65%` shared / `35%` private), and per-layer dynamic `c2_lens_buf` inside `ThreeDoorBlackwellFastSession`:

- **Real `MMLongBench-Doc` (`17` PDFs, `139` QAs)**: Jumps **`+4.31%`** over Dir 10b (`30.22% -> 34.53%`, closing **67%** of the gap to Native BF16 `36.69%`; ANLS `31.96% -> 36.17%`; `None` `79.17% -> 83.33%`; `32K–64K` bucket `29.17% -> 37.50%`), at **`69.06 tok/s`** (`2.15×` Native `32.05`) and **`24.72 GB`** peak VRAM (`-36.3%` vs Native `38.82 GB`).
- **Real `Video-MME Long`**: **`384f` (`~50K`) = `66.67%`** (exact tie with Native BF16 `66.67%`, up from Dir 10b `65.08%`), **`1024f` (`~135K`) = `66.67%`** (**beats BOTH Native & Dir 10b `55.56%` by `+11.11%`**), **`1900f` (`~250K`) = `55.56%`** (**beats Native `50.00%` by `+5.56%`**), all at **`94.56–94.57 tok/s` (`2.61×–8.27×` faster)** and `24.59–26.75 GB` VRAM.
- **Synthetic Multi-NIAH & Blackwell TPS**: Video 3D **`16K–256K` = `100% (4/4)`**; Doc 2D `4K/16K/32K/64K = 100%`, `128K = 75%` (`95%` avg); Blackwell SM 12.0 Decode TPS holds flat at **`88.54 tok/s @ 4K`** and **`79.78–80.49 tok/s @ 16K–256K`** with 8-Stripe Rust Guard ON (`-1.14%` to `+0.31%` overhead, `19.4–24.9 GB` VRAM).
- **Full Report & Figures**: [dir10c_final_report.md](../../results/dir10c_unified_v25/dir10c_final_report.md) and [dir10c_results.json](../../results/dir10c_unified_v25/dir10c_results.json).
  ```bash
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
    skills/dsc-llm-translate/scripts/run_dir10c_unified_v25_bench.py --phase all
  ```

## Direction 10d (Paired C3 Capacity Ablation: Fixed 4096 vs Adaptive max 4096)

Modality-agnostic Unit-Integrity adaptive `C3` extension (`c3_adaptive_budget`, `c3_min_slots=1536`, `c3_demand_z_thresh=1.5`, `c3_demand_max_units=6`, 16-iter water-filling convergence, and tightened `max_c2_eff = max(c2_exact_cap, c2_slots + c3_recall_slots) + 256` in [sm120_fast_decode.py](./scripts/sm120_fast_decode.py)), paired over shared visual prefix prefill in [run_dir10d_c3_capacity_ablation.py](./scripts/run_dir10d_c3_capacity_ablation.py):

- **Arm A (`Fixed C3=4096`)**:
  - `MMLongBench-Doc` (`17` PDFs, `139` QAs): **`49/139 (35.25%)`**, ANLS **`37.44%`**, `None` **`87.50%`** (`21/24`, exact tie with Native), **`32K–64K` = `41.67%`** (beats Native `39.58%`), **`66.86 tok/s`**, `25,729.02 MB` peak VRAM.
  - `Video-MME Long`: **`384f = 68.25%`** (`43/63`, beats Native & Dir 10c `66.67%`), **`1024f = 66.67%`** (`+11.11%` vs Native), **`1900f = 55.56%`** (`+5.56%` vs Native), all at **`91.25–91.26 tok/s`** (`25,607–27,907 MB`).
  - `Multi-NIAH` (`K=4`): **`Doc 2D 128K = 4/4 (100%)`** & **`Video 3D 256K = 4/4 (100%)`**; Blackwell `256K` Guard ON = **`78.34 tok/s`** (`27,110 MB`).
- **Arm B (`Adaptive C3_max=4096`)**: `MMLongBench-Doc` `48/139 (34.53%)` (`mean_k_eff=3591.8`, **`76.54 tok/s`**, `25,529 MB`), `Video-MME` `65.08% / 66.67% / 55.56%` (`mean_k_eff=1570 / 1740 / 1962`, **`92.75–93.09 tok/s`**), `Doc 128K / Video 256K` NIAH = `4/4 / 4/4`, Blackwell `256K` Guard ON = **`79.55 tok/s`** (`26,586 MB`).
- **Ablation Summary & JSONs**: [dir10d_ablation_summary.md](../../results/dir10d_c3_capacity_ablation/dir10d_ablation_summary.md).
  ```bash
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
    skills/dsc-llm-translate/scripts/run_dir10d_c3_capacity_ablation.py --phase all
  ```

## Direction 10e (Zero-Training Dual-Gate Branching Memory Engine)

Zero-copy branching orchestrator ([dual_gate_branching_engine.py](./scripts/dual_gate_branching_engine.py)) + core primitives in [st_c3_archive.py](./scripts/st_c3_archive.py), [three_door_qwen3_vl.py](./scripts/three_door_qwen3_vl.py), and [sm120_fast_decode.py](./scripts/sm120_fast_decode.py), combining: (1) Ghost-unit suppression (`min_u_cnt >= 4`), `O(1)` Door-3 structural direct index (`recall_by_units`), and contiguous multi-page extension (`E1`); (2) Module XII rollback (`18.53 ms` @ 256K, Rust `max_diff=0.0`) + Module V-B bipolar `Vac_-` centroid repulsion (`E2`); and (3) Door-1 Phase-A on-demand `1568px` high-res visual zoom-in + Fast/Slow arbiter (`E3`):

- **`MMLongBench-Doc` (`17` PDFs, `139` QAs)**: `E0 (34.53%) -> E1 (35.25%) -> E2 (34.53%) ->` **`E3 41.01% (57/139)`**, **beating Native BF16 Full-KV (`36.69%`, `51/139`) by `+4.32%`** (ANLS **`42.87%`** vs `38.90%`, `<=32K = 52.94%`, `32K–64K = 41.67%`, **`>64K = 37.84%`** vs Native `33.78%`), solving **`+9` Both-Fail questions**, at **`93.15 tok/s` (`2.91×` Native)** and **`25.23 GB` VRAM (`-36.5%`)** (`None` trade-off: `75.00%` vs `83.33%`).
- **`Video-MME Long` (`21` Vids @ `384f`, `6` @ `1024f/1900f`)**: **`91.92%` Fast-Path** (`93.17–93.19 tok/s`, `24.98–27.21 GB`), holding `65.08%` (`384f`), `61.11%` (`1024f`, `+5.55%` vs Native), and **`55.56%`** (`1900f / 250K`, `+5.56%` vs Native).
- **Blackwell TPS & Micro-Ops**: `88.63 tok/s @ 4K -> 79.87 @ 128K -> 79.56 tok/s @ 256K` (Guard ON, `-1.75%` to `+0.15%` overhead); Module XII rollback `18.53–18.96 ms` (`max_diff=0.0`), `recall_by_units` **`2.68×–2.98×` faster** than Pass-1+2 scan, `1568px` 1-page zoom `1.12 s` / `20.53 GB`.
- **Full Report, Figures & JSONs**: [dir10e_final_report.md](../../results/dir10e_dual_gate_branching/dir10e_final_report.md).
  ```bash
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
    skills/dsc-llm-translate/scripts/run_dir10e_dual_gate_branching.py --phase all
  ```
