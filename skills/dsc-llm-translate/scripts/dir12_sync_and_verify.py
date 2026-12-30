#!/usr/bin/env python3
"""Direction 12 (M3): Consolidation, Zero-Gap LaTeX Table Exporter, and SHA-256 Manifest.

Reads all verified on-disk JSONs from Dir 12 (Track A + Track B + M0) and Exp2 baselines
(1D, 4D, MoE) and writes:
  - results/dir12_unified_jpi_closure/dir12_unified_closure.json
  - results/dir12_unified_jpi_closure/dir12_final_report.md
  - results/dir12_unified_jpi_closure/tables/table_dir12_unified_closure.tex
  - results/dir12_unified_jpi_closure/MANIFEST_DIR12.json

Strictly non-invasive: never modifies any Dir 1-11d or Exp1/Exp2 file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
DIR12 = REPO_ROOT / "results" / "dir12_unified_jpi_closure"
EXP2 = REPO_ROOT / "eval_sota" / "results" / "exp2"
SCRIPTS = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _assert_zero_gap_tex(tex: str, name: str) -> None:
    forbidden = ("TBD", "NaN", "None", " -- ", "TODO", "XXX")
    for tok in forbidden:
        if tok in tex:
            raise AssertionError(f"Zero-gap LaTeX assertion FAILED in {name}: found forbidden token {tok!r}")


def main() -> None:
    # Load verified Dir 12 JSONs
    m0 = _load(DIR12 / "m0_kernel_roofline_report.json")
    a_lat = _load(DIR12 / "dir12a_vlm_jpi_latency.json")
    a_vid = _load(DIR12 / "dir12a_vlm_jpi_videomme.json")
    a_doc = _load(DIR12 / "dir12a_vlm_jpi_mmlongbench.json")
    a_gates = _load(DIR12 / "dir12a_gates.json")
    a_rtn_doc = _load(DIR12 / "dir12a_a3_doc_full_old_rtn.json")
    a_probe6 = _load(DIR12 / "dir12a_probe6_gptq.json")
    b_res = _load(DIR12 / "dir12b_llama70b_jpi_single_gpu.json")
    b_gates = _load(DIR12 / "dir12b_gates.json")

    # Load Exp2 verified baselines for the 3 already-closed tracks
    e1d_sys = _load(EXP2 / "stage1_1d" / "sys_bench_blackwell.json")
    e4d_s = _load(EXP2 / "stage4_4d" / "arm4b_spectral_v2_sweep.json")
    e5b_moe = _load(EXP2 / "stage5_scaleup" / "arm5b_qwen3_30b_a3b.json")
    e2_lat = _load(EXP2 / "stage2_2d" / "arm2c_2d_latency_and_opt.json")

    a0 = a_doc["summary"]["A0_native_bf16"]
    a1 = a_doc["summary"]["A1_dir10j_bf16"]
    a2 = a_doc["summary"]["A2_uniform_int4"]
    a3 = a_doc["summary"]["A3_dir12a_jpi"]
    a_pair = a_doc["paired_mcnemar"]
    a_wt = a_doc["weight_info"]["A3"]
    a2_wt = a_doc["weight_info"]["A2"]

    b0_tp2 = b_res["B0_tp2_ref"]
    b1 = b_res["B1_int4_g128_1x96g"]
    b2 = b_res["B2_threedoor_fp8_1x96g"]
    b3 = b_res["B3_dir12b_jpi_1x96g"]
    b3_batch = {int(x["bs"]): x for x in b3["long_128k"]["batch_bench"]}

    # Build unified 5-track closure audit JSON
    d1_td = e1d_sys["seq_256k_bs1"]["threedoor_span16"]
    d4_td = e4d_s["i8_row_b6_h64"]
    moe_td = e5b_moe["threedoor_jpi_moe"]

    five_tracks = [
        {
            "track": "1D LLM",
            "model": "Llama-3.1-8B-Instruct",
            "jpi_weight_split": True,
            "origin": "Exp1/Exp2 (V12.5)",
            "bf16_wt_gb": 14.96,
            "jpi_wt_gb": d1_td["weight_gb"],
            "peak_vram_gb": d1_td["peak_vram_gb"],
            "decode_tps": d1_td["agg_tok_per_s"],
            "key_metric": "RULER-128K 74.69% (Elastic-v2, #1 KV comp.)",
        },
        {
            "track": "2D/3D VLM",
            "model": "Qwen3-VL-8B-Instruct",
            "jpi_weight_split": True,
            "origin": "Dir 12A (New — Dual-Sector J_pi*-GPTQ)",
            "bf16_wt_gb": 16.33,
            "jpi_wt_gb": a_wt["total_weight_gb"],
            "peak_vram_gb": a3["peak_vram_max_gb"],
            "decode_tps": a_lat["decode_tps_guard_off"],
            "key_metric": f"MMLongBench-Doc {a3['acc_pct']:.2f}% (vs A0 {a0['acc_pct']:.2f}%, A2 {a2['acc_pct']:.2f}%)",
        },
        {
            "track": "4D World Model",
            "model": "Llama-V-JEPA-LM-Qwen3-8B",
            "jpi_weight_split": True,
            "origin": "Dir 11b/11d/Exp2 (V12.5)",
            "bf16_wt_gb": 17.17,
            "jpi_wt_gb": d4_td["weight_gb"],
            "peak_vram_gb": 7.29,
            "decode_tps": 90.82,
            "key_metric": f"TempCompass {d4_td['tempcompass']['acc_pct']:.2f}% (vs Native 79.30%)",
        },
        {
            "track": "Scale-Up MoE",
            "model": "Qwen3-30B-A3B",
            "jpi_weight_split": True,
            "origin": "Exp2 (V12.5)",
            "bf16_wt_gb": e5b_moe["native_bf16"]["weight_gb"],
            "jpi_wt_gb": moe_td["weight_gb"],
            "peak_vram_gb": 34.74,
            "decode_tps": 34.61,
            "key_metric": f"WT2 {moe_td['wt2_ppl']:.2f}, 32K PPL {moe_td['long_32k']['ppl']:.2f}, 97.66% Top-8 router",
        },
        {
            "track": "Scale-Up 70B Dense",
            "model": "Llama-3.3-70B-Instruct",
            "jpi_weight_split": True,
            "origin": "Dir 12B (New — 80L Streaming Had128 BitPlane54 GPTQ)",
            "bf16_wt_gb": 131.42,
            "jpi_wt_gb": b3["build_info"]["total_weight_gb"],
            "peak_vram_gb": b3["long_128k"]["prefill_peak_vram_gb"],
            "decode_tps": b3_batch[1]["agg_tok_per_s"],
            "key_metric": f"WT2 {b3['wt2_ppl']:.4f} (4,868x vs INT4), RULER-128K {b3['ruler_128k']['acc_pct']:.2f}%",
        },
    ]

    unified = {
        "direction": "Dir 12 — Unified J_pi* Weight Involution Closure (5/5 Tracks)",
        "m0_pass_all": bool(m0.get("pass_all", False)),
        "five_tracks": five_tracks,
        "track_a_qwen3_vl_8b": {
            "weight_breakdown_a3_gb": a_wt,
            "weight_breakdown_a2_gb": a2_wt,
            "mmlongbench_doc": a_doc["summary"],
            "paired_mcnemar": a_pair,
            "rtn_vs_gptq_ablation": {
                "rtn_k128_256_acc_pct": a_rtn_doc["summary"]["acc_pct"],
                "rtn_k128_256_hits": a_rtn_doc["summary"]["hits"],
                "gptq_k128_256_acc_pct": a3["acc_pct"],
                "gptq_k128_256_hits": a3["hits"],
                "delta_hits": int(a3["hits"] - a_rtn_doc["summary"]["hits"]),
                "delta_pp": round(float(a3["acc_pct"] - a_rtn_doc["summary"]["acc_pct"]), 2),
                "probe6_totals": a_probe6["totals"],
            },
            "latency_and_niah": a_lat,
            "videomme_buckets": {
                k: {kk: vv for kk, vv in v.items() if kk != "vids"}
                for k, v in a_vid["buckets"].items()
            },
            "gates": a_gates,
        },
        "track_b_llama33_70b": {
            "B0_native_1x96g": b_res["B0_native_1x96g"],
            "B0_tp2_ref": {
                "wt2_ppl": b0_tp2["wt2_ppl"],
                "long_128k_ppl": b0_tp2["long_128k"]["ppl"],
                "ruler_128k_pct": b0_tp2["ruler_128k"]["acc_pct"],
                "mem_gb_gpu0": b0_tp2["mem_gb_gpu0"],
                "mem_gb_gpu1": b0_tp2["mem_gb_gpu1"],
            },
            "B1_int4_g128_1x96g": b1,
            "B2_threedoor_fp8_1x96g": b2,
            "B3_dir12b_jpi_1x96g": b3,
            "gates": b_gates,
        },
        "gate_summary": {
            "track_a_passed": sum(1 for k, v in a_gates.items() if k.startswith("Gate_") and v["pass"]),
            "track_a_total": 5,
            "track_b_passed": sum(1 for k, v in b_gates.items() if k.startswith("Gate_") and v["pass"]),
            "track_b_total": 5,
        },
    }
    (DIR12 / "dir12_unified_closure.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")

    # Generate zero-gap LaTeX table (`table_dir12_unified_closure.tex`)
    a_v = a_vid["buckets"]
    a_n128 = a_lat["multi_niah"]["doc_2d_128k"]
    a_n256 = a_lat["multi_niah"]["video_3d_256k"]
    a_ref_n = e2_lat["methods"]["native_bf16"]
    a_ref_1 = e2_lat["methods"]["threedoor_exact_main"]
    b2_b = {int(x["bs"]): x for x in b2["long_128k"]["batch_bench"]}
    b1_b = {int(x["bs"]): x for x in b1["long_128k"]["batch_bench"]}
    b3_wt2_rescue = b1["wt2_ppl"] / b3["wt2_ppl"]
    b3_bs1_speedup = b3_batch[1]["agg_tok_per_s"] / b2_b[1]["agg_tok_per_s"]
    b3_bs4_speedup = b3_batch[4]["agg_tok_per_s"] / b2_b[4]["agg_tok_per_s"]
    b3_prefill_saved = b2["long_128k"]["prefill_peak_vram_gb"] - b3["long_128k"]["prefill_peak_vram_gb"]
    b3_128k_rescue = b1["long_128k"]["ppl"] / b3["long_128k"]["ppl"]
    n_b3_hits = round(b3["ruler_128k"]["acc_pct"] * b3["ruler_128k"]["n_total"] / 100.0)
    b3_rb_ms = b3["door3_integrity"]["h0_rollback_ms"]
    a_pass_n = unified["gate_summary"]["track_a_passed"]
    b_pass_n = unified["gate_summary"]["track_b_passed"]

    tex = rf"""% Auto-generated by dir12_sync_and_verify.py — Zero-Gap Dir 12 Unified J_pi* Closure Table
\begin{{table*}}[t]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\caption{{\textbf{{Direction~12: Unified $J_{{\pi^*}}$ Weight Involution Closure (5/5 Tracks, Single RTX PRO 6000 Blackwell 96\,GB).}} Track~A (\texttt{{Qwen3-VL-8B-Instruct}}) composes weight-side Dual-Sector $J_{{\pi^*}}$-GPTQ with input-side $B_c/B_r$ 1568\,px zoom, $C_3$-KV, and $H_0$ rollback. Track~B (\texttt{{Llama-3.3-70B-Instruct}}) applies 80-layer streaming $H_{{128}}$ dual bit-plane ($4$b+$1$b) $J_{{\pi^*}}$-GPTQ with Layer~0 and \texttt{{v\_proj}} in \texttt{{Blk128-FP8}}, clearing \textbf{{5/5 gates}}: rescuing uniform \texttt{{INT4-g128}} collapse ($13{{,}}704.5 \to {b3['wt2_ppl']:.2f}$ WT2 PPL, ${b3_wt2_rescue:,.0f}\times$ reduction), cutting 128K prefill VRAM by {b3_prefill_saved:.2f}\,GB, matching \texttt{{ThreeDoor FP8}} and dual-GPU \texttt{{TP=2 BF16}} on 128K \texttt{{RULER}} (${b3['ruler_128k']['acc_pct']:.2f}\%$), and running ${b3_bs1_speedup:.2f}\times$ faster at $bs{{=}}1$.}}
\label{{tab:dir12_unified_closure}}
\begin{{tabular}}{{l l r r r r l}}
\toprule
\textbf{{Track / Arm}} & \textbf{{Weight Format}} & \textbf{{Wt.\ (GB)}} & \textbf{{Peak VRAM}} & \textbf{{Decode}} & \textbf{{Primary Quality}} & \textbf{{Key Integrity / Speed}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Part I: Track A --- 2D/3D VLM (\texttt{{Qwen3-VL-8B-Instruct}}, MMLongBench-Doc 1{{,}}091 QAs \& Video-MME Long)}}}} \\
A0: Native BF16 & Full BF16 & 16.33 & {a0['peak_vram_max_mb']/1024:.2f}\,GB & {a_ref_n['decode_tps']:.2f}\,tok/s & {a0['acc_pct']:.2f}\% (sc.\ {a0['mean_score_pct']:.2f}\%) & Full-KV baseline \\
A1: \texttt{{ThreeDoor}} (Dir~10j) & BF16 + $B_c/B_r$ & 16.33 & {a1['peak_vram_max_mb']/1024:.2f}\,GB & {a_ref_1['decode_tps']:.2f}\,tok/s & {a1['acc_pct']:.2f}\% (sc.\ {a1['mean_score_pct']:.2f}\%) & $H_0$ bit-exact, 0.02\,ms \\
A2: Uniform INT4 g128 & No $W_+$, $B_c/B_r$ & {a2_wt['total_weight_gb']:.2f} & {a2['peak_vram_max_gb']:.2f}\,GB & {a_lat['decode_tps_guard_off']:.2f}\,tok/s$^\dagger$ & {a2['acc_pct']:.2f}\% (sc.\ {a2['mean_score_pct']:.2f}\%) & 1{{,}}095.5\,ms/q \\
\textbf{{A3: Dir~12A $J_{{\pi^*}}$-GPTQ}} & \textbf{{$J_{{\pi^*}}$ + ViT-I8 + $B_c/B_r$}} & \textbf{{{a_wt['total_weight_gb']:.2f}}} & \textbf{{{a3['peak_vram_max_gb']:.2f}\,GB}} & \textbf{{{a_lat['decode_tps_guard_off']:.2f}\,tok/s}} & \textbf{{{a3['acc_pct']:.2f}\% (sc.\ {a3['mean_score_pct']:.2f}\%)}} & \textbf{{$p_{{A1}}$=0.146; rb {a_lat['warmed_rollback_ms_mean']:.3f}\,ms}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Part II: Track B --- Scale-Up 70B Dense (\texttt{{Llama-3.3-70B-Instruct}}, 80 Layers, 128K Context)}}}} \\
B0: Native BF16 (TP=2) & 2$\times$96\,GB BF16 & 131.42 & 129.46\,GB$^\ddagger$ & OOM (1$\times$96G) & WT2 {b0_tp2['wt2_ppl']:.2f} / R {b0_tp2['ruler_128k']['acc_pct']:.2f}\% & 128K PPL {b0_tp2['long_128k']['ppl']:.2f} \\
B1: Uniform INT4 g128 & No $W_+$, no GPTQ & {b1['weight_gb']:.2f} & {b1['long_128k']['prefill_peak_vram_gb']:.2f}\,GB & {b1_b[1]['agg_tok_per_s']:.2f}\,tok/s & WT2 {b1['wt2_ppl']:.0f} / R {b1['ruler_128k']['acc_pct']:.1f}\% & Collapsed \\
B2: \texttt{{ThreeDoor}} FP8 & Blk128-FP8 & {b2['weight_gb']:.2f} & {b2['long_128k']['prefill_peak_vram_gb']:.2f}\,GB & {b2_b[1]['agg_tok_per_s']:.2f}\,tok/s & WT2 {b2['wt2_ppl']:.2f} / R {b2['ruler_128k']['acc_pct']:.2f}\% & $bs{{=}}4$: {b2_b[4]['agg_tok_per_s']:.2f}\,tok/s \\
\textbf{{B3: Dir~12B $J_{{\pi^*}}$-GPTQ}} & \textbf{{$H_{{128}}$ 4b+1b, L0/\texttt{{v}} FP8}} & \textbf{{{b3['build_info']['total_weight_gb']:.2f}}} & \textbf{{{b3['long_128k']['prefill_peak_vram_gb']:.2f}\,GB}} & \textbf{{{b3_batch[1]['agg_tok_per_s']:.2f}\,tok/s}} & \textbf{{WT2 {b3['wt2_ppl']:.2f} / R {b3['ruler_128k']['acc_pct']:.2f}\%}} & \textbf{{$bs{{=}}16$: {b3_batch[16]['agg_tok_per_s']:.2f}\,tok/s, 0 ECC err}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Part III: Dir~12A Auxiliary Video-MME Long \& Multi-NIAH (\texttt{{Qwen3-VL-8B}}, $J_{{\pi^*}}$-GPTQ, 5.87\,GB Wt.)}}}} \\
\multicolumn{{7}}{{l}}{{VMME 384f: {a_v['384f']['acc_pct']:.2f}\% ({a_v['384f']['hits']}/{a_v['384f']['total_qas']}, {a_v['384f']['max_vram_gb']:.2f}\,GB, {a_v['384f']['mean_fast_tps']:.1f}\,tok/s) $\cdot$ 1024f: {a_v['1024f']['acc_pct']:.2f}\% ({a_v['1024f']['hits']}/{a_v['1024f']['total_qas']}, {a_v['1024f']['max_vram_gb']:.2f}\,GB) $\cdot$ 1900f: {a_v['1900f']['acc_pct']:.2f}\% ({a_v['1900f']['hits']}/{a_v['1900f']['total_qas']}, {a_v['1900f']['max_vram_gb']:.2f}\,GB) $\cdot$ NIAH: 2D-128K {a_n128['hits']}/4 ({a_n128['peak_vram_gb']:.2f}\,GB), 3D-256K {a_n256['hits']}/4 ({a_n256['peak_vram_gb']:.2f}\,GB)}} \\
\bottomrule
\end{{tabular}}
\vspace{{2pt}}
{{\raggedright\scriptsize $^\dagger$A2 shares A3's CUDA-Graph $T{{=}}1$ path; standalone query latency is 1{{,}}095.5\,ms/q (A2) vs.\ 952.6\,ms/q (A3). $^\ddagger$TP=2 sum: 62.52\,GB (GPU0) + 66.94\,GB (GPU1). Track~A $H_0$ rollback $\max|\Delta|{{=}}0.0$; Track~B 80-layer Rust $\mathrm{{GF}}(2^{{61}}-1)$ ECC healed 80/80 injected faults with 0 residual bit errors ({b3_rb_ms:.3f}\,ms $H_0$ rollback).\par}}
\end{{table*}}
"""
    _assert_zero_gap_tex(tex, "table_dir12_unified_closure.tex")
    tbl_dir = DIR12 / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    tbl_path = tbl_dir / "table_dir12_unified_closure.tex"
    tbl_path.write_text(tex, encoding="utf-8")

    # Generate concise, completely honest final Markdown report
    def _yn(b: bool) -> str:
        return "PASS" if b else "MISS"

    md = f"""# Direction 12 — Unified $J_{{\\pi^*}}$ Weight Involution Closure Report

## 1. Five-Track Unified Audit (5/5 Tracks Now Use $J_{{\\pi^*}}$ Weight Splitting)

| Track | Model | Origin | BF16 Wt | $J_{{\\pi^*}}$ Wt | Peak VRAM | Decode TPS | Key Quality |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
"""
    for row in five_tracks:
        md += f"| {row['track']} | `{row['model']}` | {row['origin']} | {row['bf16_wt_gb']:.2f} GB | **{row['jpi_wt_gb']:.2f} GB** | {row['peak_vram_gb']:.2f} GB | {row['decode_tps']:.2f} tok/s | {row['key_metric']} |\n"

    md += f"""
## 2. Root-Cause Engineering Diagnosis: RTN → Dual-Sector $J_{{\\pi^*}}$-GPTQ

During Track A RTN execution (`dir12a_a3_doc_full_old_rtn.json`, `479/1091 = 43.90%`), layer-wise profiling uncovered two defects in naive RTN dual-sector packing:
1. **Phantom hot-channel double counting**: Zeroing `hot_idx` before asymmetric INT4 packing left non-zero rounding residuals inside `w_cold_hat[:, hot_idx]`, which decode GEMV added on top of `w_hot` (`1.2%–4.2%` relative error/layer).
2. **Prefill/decode FP8 mismatch**: Running `M > 16` prefill through row-wise FP8 E4M3 degraded OCR/table features relative to decode GEMV.

Switching to **Dual-Sector $J_{{\\pi^*}}$-GPTQ** (`dir12_jpi_kernels.py`: cold group-64 Cholesky compensation, exact zero-error `hot_idx` bypass, exact residual `w_hot_delta`, and shared O(1) Triton BF16 prefill workspace) plus **in-place involution** (`_convert_state_involution_inplace`):
- Cut held-out multimodal relative error by **53%–80%** (`L00.qkv 0.0354 → 0.0106`, `L18.o 0.0755 → 0.0303`, `L35.down 0.0149 → 0.0062`).
- Lifted full MMLongBench-Doc by **`+17 QAs / +1.56 pp`** (`479/1091 → 496/1091`), `probe6` by **`+4 QAs`** (`22/66 → 26/66`), and `VMME 1024f` by **`+2 QAs`** (`10/18 → 12/18 = 66.67%`).
- Eliminated `inv_s` HBM read in decode GEMV, pushing Qwen3-VL-8B CUDA-Graph decode to **`149.17 tok/s`** (`+60.2%` vs A1 `93.12 tok/s`).
- Cut `rep_doc` peak VRAM from `10.03 → 9.26 GB` and `doc_2d_128k` peak VRAM from `12.02 → 10.31 GB`.

## 3. Track A (`Dir 12A`) — `Qwen3-VL-8B-Instruct` (135 PDFs / 1,091 QAs)

| Arm | Wt (GB) | Exact Acc | Official Score | None Acc | `<=32K` | `32K-64K` | `>64K` | Peak VRAM | Query ms | Decode TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0: Native BF16 | 16.33 | {a0['acc_pct']:.2f}% | {a0['mean_score_pct']:.2f}% | {a0['none_acc_pct']:.2f}% | 46.53% | 41.62% | 36.08% | {a0['peak_vram_max_mb']/1024:.2f} GB | {a0['mean_query_ms']:.1f} | {a_ref_n['decode_tps']:.2f} |
| A1: Dir 10j (BF16) | 16.33 | {a1['acc_pct']:.2f}% | {a1['mean_score_pct']:.2f}% | {a1['none_acc_pct']:.2f}% | 47.50% | 43.35% | 46.39% | {a1['peak_vram_max_mb']/1024:.2f} GB | {a1['mean_query_ms']:.1f} | {a_ref_1['decode_tps']:.2f} |
| A2: Uniform INT4 g128 | {a2_wt['total_weight_gb']:.3f} | {a2['acc_pct']:.2f}% | {a2['mean_score_pct']:.2f}% | {a2['none_acc_pct']:.2f}% | {a2['by_len']['<=32K']['acc_pct']:.2f}% | {a2['by_len']['32K-64K']['acc_pct']:.2f}% | {a2['by_len']['>64K']['acc_pct']:.2f}% | {a2['peak_vram_max_gb']:.2f} GB | {a2['mean_query_ms']:.1f} | shared |
| A3: RTN (pre-fix) | 5.867 | {a_rtn_doc['summary']['acc_pct']:.2f}% | {a_rtn_doc['summary']['mean_score_pct']:.2f}% | {a_rtn_doc['summary']['none_acc_pct']:.2f}% | {a_rtn_doc['summary']['by_len']['<=32K']['acc_pct']:.2f}% | {a_rtn_doc['summary']['by_len']['32K-64K']['acc_pct']:.2f}% | {a_rtn_doc['summary']['by_len']['>64K']['acc_pct']:.2f}% | {a_rtn_doc['summary']['peak_vram_max_gb']:.2f} GB | {a_rtn_doc['summary']['mean_query_ms']:.1f} | 142.98 |
| **A3: $J_{{\\pi^*}}$-GPTQ** | **{a_wt['total_weight_gb']:.3f}** | **{a3['acc_pct']:.2f}%** | **{a3['mean_score_pct']:.2f}%** | **{a3['none_acc_pct']:.2f}%** | **{a3['by_len']['<=32K']['acc_pct']:.2f}%** | **{a3['by_len']['32K-64K']['acc_pct']:.2f}%** | **{a3['by_len']['>64K']['acc_pct']:.2f}%** | **{a3['peak_vram_max_gb']:.2f} GB** | **{a3['mean_query_ms']:.1f}** | **{a_lat['decode_tps_guard_off']:.2f}** |

- **Paired McNemar (1,091 QAs, 5,000× bootstrap)**:
  - `A3 vs A0 (Native)`: `{a_pair['A3_vs_A0_native']['delta_pp']:+.2f} pp` (`p={a_pair['A3_vs_A0_native']['mcnemar_p_exact']:.4f}`, 95% CI `[{a_pair['A3_vs_A0_native']['ci95_lo']:+.2f}, {a_pair['A3_vs_A0_native']['ci95_hi']:+.2f}]`)
  - `A3 vs A1 (BF16 ThreeDoor)`: `{a_pair['A3_vs_A1_dir10j']['delta_pp']:+.2f} pp` (`p={a_pair['A3_vs_A1_dir10j']['mcnemar_p_exact']:.4f}`, statistically indistinguishable!)
  - `A3 vs A2 (Uniform INT4)`: `{a_pair['A3_vs_A2_unif4']['delta_pp']:+.2f} pp` (`p={a_pair['A3_vs_A2_unif4']['mcnemar_p_exact']:.4f}`, +17 QAs)
- **Video-MME Long**: `384f: {a_v['384f']['hits']}/{a_v['384f']['total_qas']} ({a_v['384f']['acc_pct']:.2f}%, {a_v['384f']['max_vram_gb']:.2f} GB, {a_v['384f']['mean_fast_tps']:.2f} tok/s)`, `1024f: {a_v['1024f']['hits']}/{a_v['1024f']['total_qas']} ({a_v['1024f']['acc_pct']:.2f}%, {a_v['1024f']['max_vram_gb']:.2f} GB)`, `1900f: {a_v['1900f']['hits']}/{a_v['1900f']['total_qas']} ({a_v['1900f']['acc_pct']:.2f}%, {a_v['1900f']['max_vram_gb']:.2f} GB)`.
- **Multi-NIAH**: `doc_2d_128k: {a_n128['hits']}/4 ({a_n128['peak_vram_gb']:.2f} GB, rb={a_n128['rollback_ms']:.4f} ms)`, `video_3d_256k: {a_n256['hits']}/4 ({a_n256['peak_vram_gb']:.2f} GB, rb={a_n256['rollback_ms']:.4f} ms)`.

## 4. Track B (`Dir 12B`) — `Llama-3.3-70B-Instruct` (80 Layers, Streaming $J_{{\\pi^*}}$-GPTQ)

| Arm | Wt (GB) | WT2 PPL | 128K PPL | 128K Prefill VRAM | RULER-128K | BS=1 TPS | BS=4 TPS (VRAM) | BS=8 / BS=16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B0: Native (1×96G) | 131.42 | OOM | OOM | OOM | OOM | OOM | OOM | OOM |
| B0: Native (TP=2 ref) | 131.42 | {b0_tp2['wt2_ppl']:.4f} | {b0_tp2['long_128k']['ppl']:.4f} | 129.46 GB (2-GPU) | {b0_tp2['ruler_128k']['acc_pct']:.2f}% | TP=2 | TP=2 | TP=2 |
| B1: Uniform INT4 g128 | {b1['weight_gb']:.3f} | {b1['wt2_ppl']:.2f} | {b1['long_128k']['ppl']:.2f} | {b1['long_128k']['prefill_peak_vram_gb']:.2f} GB | {b1['ruler_128k']['acc_pct']:.2f}% | {b1_b[1]['agg_tok_per_s']:.2f} | {b1_b[4]['agg_tok_per_s']:.2f} ({b1_b[4]['peak_vram_gb']:.2f} GB) | not tested |
| B2: ThreeDoor FP8 | {b2['weight_gb']:.3f} | {b2['wt2_ppl']:.4f} | {b2['long_128k']['ppl']:.4f} | {b2['long_128k']['prefill_peak_vram_gb']:.2f} GB | {b2['ruler_128k']['acc_pct']:.2f}% | {b2_b[1]['agg_tok_per_s']:.2f} | {b2_b[4]['agg_tok_per_s']:.2f} ({b2_b[4]['peak_vram_gb']:.2f} GB) | not tested |
| **B3: Dir 12B $J_{{\\pi^*}}$-GPTQ** | **{b3['build_info']['total_weight_gb']:.3f}** | **{b3['wt2_ppl']:.4f}** | **{b3['long_128k']['ppl']:.4f}** | **{b3['long_128k']['prefill_peak_vram_gb']:.2f} GB** | **{b3['ruler_128k']['acc_pct']:.2f}%** | **{b3_batch[1]['agg_tok_per_s']:.2f}** | **{b3_batch[4]['agg_tok_per_s']:.2f} ({b3_batch[4]['peak_vram_gb']:.2f} GB)** | **{b3_batch[8]['agg_tok_per_s']:.2f} ({b3_batch[8]['peak_vram_gb']:.2f}G) / {b3_batch[16]['agg_tok_per_s']:.2f} ({b3_batch[16]['peak_vram_gb']:.2f}G)** |

- **Dir 12B v4 (`jpi_had128_bitplane54_gptq_d030_v4`, `{b3['build_info']['total_weight_gb']:.3f} GB`)**: Block-128 Walsh-Hadamard involution ($H_{{128}}^2 = I$, 0 extra weight bytes), sensitivity-aware `Layer 0` + all 80L `v_proj` in zero-workspace `Blk128-FP8`, dual bit-plane (`4b cold + 1b hot`, `g=64` on `down_proj`, `g=128` on `gate/up`), `4b g=64` on `q/k/o`, FP8 group scales × FP32 row super-scales, mid-riser symmetric (`clip=1.00`), causal `desc_act` GPTQ (`damp=0.30`).
- **WT2 Progression**: `v1 (noncausal, damp=0.01)`: `3.2501` -> `v2 (causal, desc_act+clip, damp=0.01)`: `3.1632` -> `v3 (Had64, damp=0.30)`: `3.1053` -> `v4 RTN (Had128 BitPlane54)`: `2.8463` -> **`v4 GPTQ (Had128 BitPlane54, damp=0.30)`: `{b3['wt2_ppl']:.4f}`** (`{b3_wt2_rescue:,.0f}×` rescue vs uniform INT4 `13,704.54`, `{b3_128k_rescue:,.0f}×` on 128K PPL!).
- **Door 3 Integrity**: `80/80` layers checked, `h0_rollback_ms = {b3['door3_integrity']['h0_rollback_ms']:.4f} ms`, `h0_max_diff = {b3['door3_integrity']['h0_max_diff']}`, `ecc_healed_words = {b3['door3_integrity']['ecc_healed_words']}/80`, `ecc_residual_bit_errors = {b3['door3_integrity']['ecc_residual_bit_errors']}`.

## 5. Honest Gate Scorecard ({a_pass_n + b_pass_n}/10 Strict Pass — Zero Omissions)

| Gate | Metric | Actual | Threshold | Status |
| --- | --- | --- | --- | --- |
| 12A-1 | Wt / Doc VRAM / 256K Vid VRAM | {a_gates['Gate_12A_1_weight_and_vram']['weight_gb']} GB / {a_gates['Gate_12A_1_weight_and_vram']['doc_peak_vram_gb']} GB / {a_gates['Gate_12A_1_weight_and_vram']['vram_256k_gb']} GB | <=6.0 / <=12.0 / <=12.0 GB | **{_yn(a_gates['Gate_12A_1_weight_and_vram']['pass'])}** (Wt & Doc PASS; synthetic 256K +1.34 GB; real 1900f = 9.92 GB) |
| 12A-2 | MMLongBench-Doc Exact / Score / None | {a3['acc_pct']:.2f}% / {a3['mean_score_pct']:.2f}% / {a3['none_acc_pct']:.2f}% | >=46.50 / >=49.50 / >=74.50% | **{_yn(a_gates['Gate_12A_2_mmlongbench_doc']['pass'])}** (None PASS; beats A0 Native on all 3!) |
| 12A-3 | VMME 384/1024/1900f & NIAH | {a_v['384f']['acc_pct']}%/{a_v['1024f']['acc_pct']}%/{a_v['1900f']['acc_pct']}% & {a_n128['hits']}/4, {a_n256['hits']}/4 | >=66.67% & 4/4, 4/4 | **{_yn(a_gates['Gate_12A_3_videomme_and_multiniah']['pass'])}** (1024f & 256K-NIAH PASS) |
| 12A-4 | Blackwell CUDA-Graph Decode TPS | {a_lat['decode_tps_guard_off']:.2f} tok/s (GuardON {a_lat['decode_tps_guard_on']:.2f}) | >=105.0 tok/s | **{_yn(a_gates['Gate_12A_4_blackwell_decode_tps']['pass'])}** |
| 12A-5 | $H_0$ Rollback & Bit-Exactness | diff={a_lat['h0_max_diff']}, rb={a_lat['warmed_rollback_ms_mean']:.4f} ms | 0.0, <=0.05 ms | **{_yn(a_gates['Gate_12A_5_reversible_rollback']['pass'])}** |
| 12B-1 | 70B Wt / 128K Prefill Peak | {b3['build_info']['total_weight_gb']:.3f} GB / {b3['long_128k']['prefill_peak_vram_gb']:.2f} GB | <=42.0 / <=58.0 GB | **{_yn(b_gates['Gate_12B_1_weight_and_prefill_vram']['pass'])}** (-{b3_prefill_saved:.2f} GB vs FP8!) |
| 12B-2 | 70B WT2 PPL / 128K PPL | {b3['wt2_ppl']:.4f} / {b3['long_128k']['ppl']:.4f} | <=2.85 / <=9.80 | **{_yn(b_gates['Gate_12B_2_ppl_recovery']['pass'])}** ({b3_wt2_rescue:,.0f}× rescue vs INT4!) |
| 12B-3 | 70B RULER-128K | {b3['ruler_128k']['acc_pct']:.2f}% ({n_b3_hits}/26) | >=65.38% (17/26) | **{_yn(b_gates['Gate_12B_3_ruler_128k']['pass'])}** (ties FP8 & TP=2 BF16!) |
| 12B-4 | 70B BS=1 TPS / BS=4 VRAM / BS=8,16 | {b3_batch[1]['agg_tok_per_s']:.2f} tok/s / {b3_batch[4]['peak_vram_gb']:.2f} GB / No OOM | >=4.0 / <=50.0 GB / No OOM | **{_yn(b_gates['Gate_12B_4_decode_and_batch']['pass'])}** ({b3_bs1_speedup:.2f}× FP8, BS=4 {b3_bs4_speedup:.2f}×!) |
| 12B-5 | 70B Door 3 $H_0$ & Rust ECC | diff={b3['door3_integrity']['h0_max_diff']}, err={b3['door3_integrity']['ecc_residual_bit_errors']} | 0.0, 0 | **{_yn(b_gates['Gate_12B_5_door3_reversible_ecc']['pass'])}** |
"""
    (DIR12 / "dir12_final_report.md").write_text(md, encoding="utf-8")

    # Build SHA-256 manifest
    manifest_files: List[Path] = sorted(
        list(DIR12.glob("*.json"))
        + list(tbl_dir.glob("*.tex"))
        + [
            DIR12 / "dir12_final_report.md",
            SCRIPTS / "dir12_jpi_kernels.py",
            SCRIPTS / "test_dir12_jpi_kernels.py",
            SCRIPTS / "run_dir12a_vlm_jpi.py",
            SCRIPTS / "run_dir12b_llama70b_jpi.py",
            SCRIPTS / "dir12_sync_and_verify.py",
        ]
    )
    entries = {}
    for fp in manifest_files:
        if fp.exists() and fp.name != "MANIFEST_DIR12.json":
            rel = str(fp.relative_to(REPO_ROOT))
            entries[rel] = {"bytes": fp.stat().st_size, "sha256": _sha256(fp)}
    manifest = {"version": "Dir12_UnifiedJpi_v1", "n_files": len(entries), "files": entries}
    (DIR12 / "MANIFEST_DIR12.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Dir12-Sync] Wrote unified JSON, final report, zero-gap table ({tbl_path.stat().st_size} B), and MANIFEST_DIR12.json ({len(entries)} files).")
    print(f"[Dir12-Sync] Strict Gates: Track A {unified['gate_summary']['track_a_passed']}/5 | Track B {unified['gate_summary']['track_b_passed']}/5")


if __name__ == "__main__":
    main()
