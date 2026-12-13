# Direction 10b: Blackwell SM 12.0 Triton + CUDA-Graph Fused Three-Door V2 & Real VLM Benchmarks

**Target Model**: `Qwen/Qwen3-VL-8B-Instruct` (Native **BF16**, Zero-Training Adapter, `c2_exact_cap=8192`, `c2_slots=4096`, `window_size=256`, `sink_size=4`, `c3_recall_slots=512`)  
**Hardware Envelope**: Strictly single-GPU `CUDA_VISIBLE_DEVICES=0` (**NVIDIA RTX PRO 6000 Blackwell Workstation Edition**, `94.97 GiB` / `96 GB`, SM 12.0, 188 SMs; measured D2D ceiling `1,470.3 GB/s`; measured cold-L2 36-layer BF16 GEMV CUDA-Graph ceiling `9.77 ms/tok` = `102.3 tok/s`) + AMD Ryzen Threadripper 9970X (64T, `251 GiB` RAM)

---

## Executive Summary

Direction 10b eliminates the pure-PyTorch eager launch wall observed in Direction 10 (`~10.2–10.3 tok/s`) by fusing the entire `step_t1` decode path onto **Blackwell SM 12.0 Triton (`3.6.0`) kernels** captured inside a **single 36-layer CUDA Graph** ([sm120_triton_ops.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/sm120_triton_ops.py), [sm120_fast_decode.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/sm120_fast_decode.py)):

1. **Speed & Roofline Efficiency (`4K–256K`)**: End-to-end `T=1` BF16 decode reaches **`88.50 tok/s @ 4K`** and stays flat at **`83.76–84.23 tok/s` across `16K–256K`** with the **8-Stripe BF16 Rust Guard ON** (`8.16×` faster than Dir 10 Eager `10.32 tok/s`, and achieving **`81.9%–86.5%`** of the `102.3 tok/s` hardware GEMV-only ceiling). It beats Native `Qwen3-VL-8B` BF16 throughput at **every single length** (`62.45 @ 4K` -> `19.32 @ 128K` -> OOM on unchunked HF forward @ `256K`).
2. **Negligible ECC Guard Overhead**: Static-buffer 8-Stripe BF16 Rust XOR-parity checks add **`-2.09%` to `+0.11%`** measured variance (`<= +1.0%` overhead budget) inside the real `4K–256K` loop while keeping GPU VRAM flat at **`18.98–21.81 GB`**.
3. **Real Public Benchmarks (Fair Apples-to-Apples vs Chunked Native BF16)**:
   - **Real `MMLongBench-Doc` (17 real 20–198 page PDFs, `139` QA pairs, up to `115,643` tokens)**: `0` OOMs, **`2.17×` faster** mean answer decode (`69.40` vs `32.05 tok/s`) and **`42.2%` lower peak VRAM** (`22.96` vs `39.75 GB`), trading `-6.47%` exact OCR/table accuracy (`30.22%` vs `36.69%`, ANLS-style score `31.96%` vs `38.90%`).
   - **Real `Video-MME Long` (`21` real `30–60` min MP4s / `63` QAs @ `384f`/`~50K` + `6`-video dense scaling @ `1024f`/`~135K` and `1900f`/`~250K`)**: near-parity at `~50K` (`65.08%` vs `66.67%`, **`2.61×` faster** at `94.57` vs `36.22 tok/s`), **exact parity at `~135K`** (`55.56%` vs `55.56%`, **`5.02×` faster**, `47.4%` lower VRAM), and **`+5.56%` higher accuracy at `~250K`** (`55.56%` vs `50.00%`, **`8.28×` faster** at `94.59` vs `11.43 tok/s`, and **`2.83×` lower VRAM** at `23.48 GB` vs `66.52 GB`).

---

## 1. Blackwell SM 12.0 Kernel & Runtime Architecture

- **Zero-Copy In-Place Weight Fusion (`fuse_qwen3_vl_weights_inplace`)**: Concatenates `[q, k, v]` and `[gate, up]` linear weights per layer into single contiguous BF16 matrices (`_w_qkv_t`, `_w_gu_t`), reducing cuBLASLt GEMV launches from 7 to 4 per layer without duplicating weight VRAM.
- **6 CUDA-Graph-Safe Triton Kernels (`sm120_triton_ops.py`)**:
  - `triton_rmsnorm_door1_bf16`: Layer-0 L2-norm Door 1 quarantine + RMSNorm fusion.
  - `triton_qknorm_mrope_scatter_t1`: Fused Q/K head RMSNorm, BF16 cos/sin MRoPE application, and circular/direct scatter into static `[1, Hkv, P_max, 128]` ring buffers.
  - `triton_three_door_flash_decode_t1`: Split-KV Flash-Decoding (`BLOCK_N=64`, `tl.dot` padded `[16, 128]`, `P_SPLITS=2`, `C2_SPLITS=16`) over both sliding `P` (`<= 320`) and compressed `C2_eff` (`<= 4,608` including recalled `C3` spans). Verified standalone at **`14.74 us/layer`** (`0.53 ms` across 36 layers) with `q_cos=0.999999`, `attn_cos=0.999998`.
  - `triton_residual_add_rmsnorm_bf16`, `triton_swiglu_bf16`, `triton_advance_state_t1` (GPU-side 1-element scalar pointer increment with zero CPU sync inside the CUDA Graph).
- **Single-Graph Capture + Amortized 60-Token Door 2 Flush (`sm120_fast_decode.py`)**:
  - Allocates `max_p_slots = window_size + flush_slack = 320` (`flush_slack=60 < 64`). Flushing every `60` tokens keeps `n_ev = 60 < 64`, so `ThreeDoorQwen3VLAdapter._door2_evict_v2_st_elastic` preserves already-recalled `C3` spans (`c2_recall_k`) rather than dropping them mid-generation.
  - Parity verified against Dir 10 Eager before benchmarking (`Doc 4K`: `step1_cos=0.999901, top1_eq=True`; `Doc 16K`: `step1_cos=0.999923, top1_eq=True`, Multi-NIAH `4/4`).

---

## 2. Throughput & VRAM Scaling (`4K -> 256K`)

All numbers measured on `CUDA_VISIBLE_DEVICES=0` ([dir10b_tps_bench.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_tps_bench.json)):

| Context Tier | Seq Len | Native BF16 (tok/s) | Native VRAM (MB) | Dir 10 Eager (tok/s) | Dir 10b Guard OFF (tok/s) | Dir 10b Guard ON (tok/s) | Guard Overhead | Dir 10b VRAM (MB) | Speedup vs Native |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** | 3,708 | 62.45 | 19,812.91 | 15.98 | 88.60 | **88.50** | +0.11% | 18,983.37 | **1.42×** |
| **16K** | 15,852 | 55.99 | 26,008.26 | 10.32 | 83.91 | **84.23** | -0.39% | 20,769.23 | **1.50×** |
| **32K** | 31,692 | 46.28 | 34,397.63 | 10.28 | 83.69 | **84.17** | -0.57% | 21,795.36 | **1.82×** |
| **64K** | 65,612 | 31.26 | 50,020.32 | 10.34 | 83.66 | **84.14** | -0.57% | 21,776.52 | **2.69×** |
| **128K** | 131,332 | 19.32 | 80,279.70 | 10.20 | 82.72 | **83.84** | -1.33% | 21,745.68 | **4.34×** |
| **256K** | 251,642 | **OOM** | 87,342.89 | 10.23 | 82.01 | **83.76** | -2.09% | 21,813.90 | **OOM -> 83.8** |

- **16K Ungraphed Stage Breakdown (CUDA events)**: `gemv_ms = 10.74 ms`, `triton_three_door_attn_ms = 1.144 ms`, `triton_micro_ops_ms = 4.754 ms`. Inside the single CUDA Graph, Python dispatch disappears and full step latency drops to **`11.87 ms/tok` (`84.23 tok/s`)** — within `2.1 ms/tok` of the isolated GEMV roofline (`9.77 ms/tok`).
- **Note on Native `256K` OOM vs Chunked Native**: Standard single-shot `model(**inputs)` inside `tps_bench` OOMs at `251,642` tokens (`87,342.89 MB`) due to unchunked ViT/LM activations and `[1, S, V]` full-sequence logits (`~77 GB`). When Native is manually wrapped with `with torch.no_grad():` and `chunk_size=4096` causal prefill (as in Section 4), Qwen3-VL-8B KV cache scales at `144 KiB/tok` (`~35.4 GB` KV + `16.8 GB` weights -> `~66.5 GB` peak @ `251.6K`), still `2.83×` larger and `8.28×` slower than Dir 10b (`23.48 GB`, `94.59 tok/s`).

![Blackwell TPS and VRAM Scaling](fig1_dir10b_blackwell_tps_breakthrough.png)

---

## 3. Real Public Benchmark 1: `MMLongBench-Doc` (17 PDFs, 139 QA Pairs)

Evaluated across `17` real multi-page PDFs (`20–198` pages each, `11.8K–115.6K` visual+text tokens, skipping 1 corrupted PDF `dr-vorappt...pdf` and >200-page `mmdetection`/`200+p` files), comparing fixed `chunk_size=4096` Native BF16 (`with torch.no_grad():`, `base_cache.crop()` reuse, `0` OOMs) against **Dir 10b (`8192/4096`)** ([dir10b_mmlongbench_doc.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_mmlongbench_doc.json)):

| Slice | Docs / QAs | Native BF16 Acc | Dir 10b Acc | Native Max VRAM (GB) | Dir 10b Max VRAM (GB) | Native Mean TPS | Dir 10b Mean TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All PDFs** | 17 / 139 | **36.69%** (score `38.90%`) | 30.22% (score `31.96%`) | 38.82 (`39,755 MB`) | **22.43 (`22,964 MB`)** | 32.05 | **69.40 (`2.17×`)** |
| `<= 32K` | 2 / 17 | 41.18% | **47.06%** | 20.53 | 22.12 | 55.28 | **76.90 (`1.39×`)** |
| `32K – 64K` | 5 / 48 | **39.58%** | 29.17% | 29.35 | **22.19** | 34.15 | **72.17 (`2.11×`)** |
| `> 64K` (up to 198p) | 10 / 74 | **33.78%** | 27.03% | 38.82 | **22.43** | 26.35 | **66.52 (`2.52×`)** |

**Honest Assessment**:
- Zero-shot PDF OCR/financial-table QA (`10-K` filings, figures with tiny dollar values) loses **`-6.47%`** exact match (`30.22%` vs `36.69%`) when `115K` dense page tokens are compressed into `4,096` `C2` + `512` `C3` recalled slots.
- Per-doc measured Answer Decode TPS on Dir 10b spans `42.53–82.54 tok/s` (mean `69.40 tok/s`) rather than `~84–94 tok/s` because concise `2–5` token doc answers hit Python setup overhead around short generations, whereas fixed 32-step decode hits `94.6 tok/s`.

![Real MMLongBench-Doc Results](fig2_dir10b_mmlongbench_doc_real.png)

---

## 4. Real Public Benchmark 2: `Video-MME Long` (30–60 Min MP4s)

Evaluated all `21` available `long` split MP4s (`63` multiple-choice QAs @ `384` frames/`50,763` tokens) plus `6` ultra-dense videos (`18` QAs @ `1024f`/`135,563` tokens and `1900f`/`251,633` tokens), with apples-to-apples 32-step Decode TPS probes on both Native BF16 (chunked `4096`, `with torch.no_grad():`, `0` OOMs) and Dir 10b ([dir10b_videomme.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_videomme.json)):

| Frame Density (~Tokens) | Scope | Native BF16 Acc | Dir 10b Acc | Native Max VRAM (GB) | Dir 10b Max VRAM (GB) | Native Mean TPS | Dir 10b Mean TPS | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`384f` (`50,763`)** | 21 Videos / 63 QAs | **66.67%** | 65.08% (`-1.59%`) | 26.08 (`26,701 MB`) | **22.16 (`22,694 MB`)** | 36.22 | **94.57** | **2.61×** |
| **`1024f` (`135,563`)** | 6 Videos / 18 QAs | **55.56%** | **55.56%** (`0.00%`) | 42.71 (`43,737 MB`) | **22.45 (`22,986 MB`)** | 18.86 | **94.59** | **5.02×** |
| **`1900f` (`251,633`)** | 6 Videos / 18 QAs | 50.00% | **55.56%** (`+5.56%`) | 64.96 (`66,521 MB`) | **22.93 (`23,482 MB`)** | 11.43 | **94.59** | **8.28×** |

**Key Takeaways**:
- On real hour-long videos (`Video-MME Long`), Three-Door V2 (`3D` spatio-temporal smoothing + `C3` archival recall) essentially matches Native Full-KV at `50K` (`65.08%` vs `66.67%`, a 1-question difference out of 63) and **ties at `135K` (`55.56%`)**, while **surpassing Native Full-KV by `+5.56%` at `250K`** (`55.56%` vs `50.00%`) as unpruned attention dilutes over `251,633` visual tokens.
- Decode speed stays completely flat at **`94.57–94.59 tok/s`** from `50K` to `250K`, delivering an **`8.28×` real-workload speedup** and **`2.83×` lower VRAM** (`22.93 GB` vs `64.96 GB`) at `1900f`.

![Real Video-MME Long Results](fig3_dir10b_videomme_long_real.png)

---

## 5. Artifacts & Reproducible Runbook

- **Triton SM 12.0 Kernels**: [sm120_triton_ops.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/sm120_triton_ops.py)
- **CUDA-Graph Decode Engine**: [sm120_fast_decode.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/sm120_fast_decode.py)
- **Benchmark Suite**: [run_dir10b_fast_and_real_bench.py](file:///home/tim9510019/special/dsc-three-door-v2/skills/dsc-llm-translate/scripts/run_dir10b_fast_and_real_bench.py)
- **Raw & Merged JSONs**: [dir10b_results.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_results.json), [dir10b_tps_bench.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_tps_bench.json), [dir10b_mmlongbench_doc.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_mmlongbench_doc.json), [dir10b_videomme.json](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/dir10b_videomme.json)
- **Figures**: [fig1_dir10b_blackwell_tps_breakthrough.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/fig1_dir10b_blackwell_tps_breakthrough.png), [fig2_dir10b_mmlongbench_doc_real.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/fig2_dir10b_mmlongbench_doc_real.png), [fig3_dir10b_videomme_long_real.png](file:///home/tim9510019/special/dsc-three-door-v2/results/dir10b_blackwell_real_vlm/fig3_dir10b_videomme_long_real.png)

```bash
# Run unit parity & 16K speed check
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/dsc-llm-translate/scripts/sm120_triton_ops.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/dsc-llm-translate/scripts/sm120_fast_decode.py

# Full Blackwell SM 12.0 TPS + MMLongBench-Doc + Video-MME Long + Plots
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
  skills/dsc-llm-translate/scripts/run_dir10b_fast_and_real_bench.py --phase all
```
