# ThreeDoor Exp2 Master Plan: Full SOTA Closure, Scale-Up Generalization & Zero-Gap ICML 2027 Camera-Ready Protocol

- **Target Venue**: ICML 2027 (Double-Blind Anonymous, 8.0-Page Main Body + Unlimited Appendix)
- **Target Artifact Upgrade**: `v4.3_Exp1` (`47090c0`) → `v5.0_Exp2_Complete` (Zero `--` Cells Across All Tables)
- **Execution Platform**: 2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7 each, SM 12.0) · AMD Ryzen Threadripper 9970X (32C/64T, AVX-512 VNNI) · 251 GiB DDR5 · CUDA 12.8/13.1
- **Base Harness**: `eval_sota/` (`scripts/`, `1d_opt/`, `adapters/`, `MANIFEST_EXP2.json`)
- **Thermal & Determinism Governance**:
  - **Strict Single-GPU Execution Rule**: All single-GPU runs execute strictly sequentially on `CUDA_VISIBLE_DEVICES=0` (avoiding simultaneous dual-GPU thermal load). `CUDA_VISIBLE_DEVICES=0,1` is reserved exclusively for the brief Stage 5 `Llama-3.3-70B-Instruct` Native BF16 `TP=2` reference after cooling both GPUs.
  - **Determinism**: `seed=42`, `temperature=0.0`, `do_sample=False` everywhere; per-sample predictions written to `eval_sota/results/exp2/<stage>/<method>_preds.jsonl`.
  - **Exclusive-GPU Timing**: All TPS, TTFT, scan latency, VRAM peak, and AVX-512 benchmarks run exclusively without concurrent GPU/CPU load.
  - **Ungated HF Mirrors (no `HF_TOKEN` on host)**:
    - Dense 70B: `unsloth/Llama-3.3-70B-Instruct` (`~131.4 GB`)
    - Sparse MoE: `Qwen/Qwen3-30B-A3B` (`~56.9 GB`)
    - LongVideoBench: `Jialuo21/LongVideoBench` (`~16.9 GB`)
    - PIQA Parquet: `baber/piqa` (`piqa_validation.parquet`)
    - LongBench 16 English tasks: `THUDM/LongBench` (`data.zip`)

## 0. Executive Gap-Closure Matrix (G1–G6)

| Gap | Domain / Table | Exp1 Residual | Exp2 Target Stage & Exit Gate |
|---|---|---|---|
| **G1** | 1D LLM (`Llama-3.1-8B-Instruct`) | RULER `n=65` (`span16` 128K `66.2%` vs Quest `75.4%`); LongBench 8/16; Zero-Shot `n=120` no PIQA; missing AWQ/QuaRot 64K/128K PPL & fair fused TPS; missing 256K/batch wall & `bs=32` ECC ON | **Stage 1**: RULER `100/task × 13 × 6 len` (`1,300/len`), `ThreeDoor-Elastic-v2 >= 75.0%` @ 128K; LongBench `16/16` #1; 6/6 Zero-Shot QA incl. PIQA; zero `--` PPL/TPS/VRAM; `bs=32` ECC ON `< 3.0%` loss & `0` bit errors |
| **G2** | 2D Doc VLM (`Qwen3-VL-8B`, `MMLongBench-Doc`) | `Main 46.75%` vs `Native 44.82%` (`p=0.0617`); `Unif4 47.02%` lacking McNemar & 5-type breakdown; missing TTFT/TPS; `771.3 ms/q`; missing external KV baseline | **Stage 2**: `Unif4`/`Main` `>= 47.0%`, `p < 0.05` vs Native; 5-evidence + page/unanswerable breakdown; `Quest-2D`/`ShadowKV-2D` baseline; J3 async prefetch `< 350 ms/q` (`0` flips); full TTFT/TPS |
| **G3** | 3D Video VLM (`Qwen3-VL-8B`, `Video-MME Long`) | `w/ sub` regressed (`61.44% -> 59.44%`, TR `-11 pp`); dense `1024f/1900f` only 6 videos; missing TTFT/TPS; single benchmark | **Stage 3**: Question-Type Gated Subtitle Fusion `w/ sub >= 63.0%` (`p < 0.01` vs ReKV & Native, TR `>= 54%`); `1024f/1900f` expanded to `60–100` videos; `LongVideoBench (val)`; full TTFT/TPS |
| **G4** | 4D World Model (`Llama-V-JEPA-LM-Qwen3-8B`) | `Ultra` verified only on `200 TC / 100p VG`; 4D Video-MME 63 QAs; TC `-0.70 pp` vs Native; streaming only 16 clips | **Stage 4**: Full `Ultra` (`1,580 TC / 500p VG`, `0` flips or `< 0.1%`, `p > 0.5`); `Spectral-v2` TC gap `<= 0.25 pp`, VG `>= 75.40%`, `>= 90 tok/s`; 4D Video-MME Long `900` QAs; `16 -> 128` clip `O(1)` streaming + ECC |
| **G5** | Scale-Up & Sparse MoE | Only 8B–9.23B dense models validated | **Stage 5**: Single-GPU 96 GB `Llama-3.3-70B-Instruct` 128K (`< 85 GB`, vs Native `OOM` / TP=2 ref); `Qwen3-30B-A3B` MoE (`>= 98.5%` Router Top-K agreement, WT2/128K PPL/RULER) |
| **G6** | Stats & Zero-`--` Paper `v5.0` | Manual tables; missing Holm-Bonferroni & SHA-256 manifest | **Stage 6**: `compute_mcnemar_ci.py --exp2-full` (Holm-Bonferroni + 5,000× Bootstrap 95% CI); `exp2_export_latex_tables.py` (hard assert zero `TBD`/`NaN`/`--`); 3 vector PDF figures; `MANIFEST_EXP2.json`; `v5.0_Exp2_Complete` |

## 1. Stage 0–6 Script Map

- `eval_sota/scripts/stage0_exp2_download.py`
- `eval_sota/scripts/exp2_1d_adaptive_span.py`
- `eval_sota/1d_opt/bench_128k_batch_exp2.py`
- `eval_sota/scripts/exp2_2d_opt_and_baselines.py`
- `eval_sota/scripts/exp2_3d_gated_sub_and_lvb.py`
- `eval_sota/scripts/exp2_4d_full_and_stream.py`
- `eval_sota/scripts/exp2_5d_scaleup_moe.py`
- `eval_sota/scripts/exp2_export_latex_tables.py`
- `eval_sota/scripts/compute_mcnemar_ci.py` (`--exp2-full`)
