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
