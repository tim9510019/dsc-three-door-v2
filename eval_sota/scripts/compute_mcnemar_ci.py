#!/usr/bin/env python3
"""Exp1 Stage 6: Exact two-tailed McNemar p-values + 5,000x Bootstrap 95% CI + publication figures.

Reads all available Exp1 JSON outputs in `eval_sota/results/`:
  - s1_{exactness,bs1_profile,avx512_scan,batch_wall,ecc_overhead}.json
  - stage2_1d_{ruler,longbench,ppl,zeroshot,scaling_batch,spike_ecc}.json
  - stage3_4d_full.json
  - stage4_2d_full_1091.json
  - stage5_3d_full_900_{wo_sub,with_sub}.json

Writes:
  - eval_sota/results/stage6_significance.json
  - eval_sota/results/fig_1d_batch_wall_128k.{png,pdf}
  - eval_sota/results/fig_1d_scaling_8k_256k.{png,pdf}
  - eval_sota/results/fig_exp1_sota_overview.{png,pdf}
  - eval_sota/results/exp1_final_report.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "results"


def _load(name: str) -> Optional[Dict[str, Any]]:
    p = OUT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def exact_mcnemar_test(hits_a: List[int], hits_b: List[int]) -> Dict[str, Any]:
    """Exact two-tailed McNemar binomial test on paired binary arrays (b = A only, c = B only)."""
    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0, f"Length mismatch: {len(a)} vs {len(b)}"
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    n = only_a + only_b
    if n == 0:
        p_val = 1.0
    else:
        k = min(only_a, only_b)
        # Exact binomial tail: 2 * sum_{i=0..k} C(n, i) * 0.5^n (safe log-gamma for large n)
        tail = 0.0
        log_half_n = -n * math.log(2.0)
        for i in range(k + 1):
            log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            tail += math.exp(log_c + log_half_n)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": int(len(a)),
        "acc_a_pct": round(float(a.mean()) * 100.0, 2),
        "acc_b_pct": round(float(b.mean()) * 100.0, 2),
        "delta_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
        "a_only": only_a,
        "b_only": only_b,
        "mcnemar_p_exact": float(p_val),
        "sig_005": bool(p_val < 0.05),
    }


def bootstrap_ci_delta(vals_a: List[float], vals_b: List[float], n_boot: int = 5000, seed: int = 42, scale: float = 100.0) -> Dict[str, Any]:
    """Paired 5,000x nonparametric bootstrap 95% confidence interval for mean(A - B)."""
    rng = np.random.default_rng(seed)
    diff = (np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)) * scale
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta_mean": round(float(diff.mean()), 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "n_boot": n_boot,
    }


def paired_report(hits_a: List[int], hits_b: List[int]) -> Dict[str, Any]:
    m = exact_mcnemar_test(hits_a, hits_b)
    ci = bootstrap_ci_delta(hits_a, hits_b, n_boot=5000, seed=42, scale=100.0)
    return {**m, **ci}


def make_figures(s2_scale, s3, s4, s5_wo, s5_wi=None) -> List[str]:
    saved = []
    # Fig 1: 1D 128K Batching Wall (bs = 1..32 on 96 GB Blackwell)
    if s2_scale and "batch_wall_128k" in s2_scale:
        bw = s2_scale["batch_wall_128k"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        bs_n = [r["bs"] for r in bw["native_bf16_128k"] if not r["oom"]]
        vr_n = [r["peak_vram_gb"] for r in bw["native_bf16_128k"] if not r["oom"]]
        bs_t = [r["bs"] for r in bw["threedoor_elastic_128k"]]
        vr_t = [r["peak_vram_gb"] for r in bw["threedoor_elastic_128k"]]
        tps_t = [r["agg_tok_per_s"] for r in bw["threedoor_elastic_128k"]]

        ax1.plot(bs_n, vr_n, "o--", color="#d62728", lw=2.2, ms=7, label="Native BF16 (OOM at bs=8)")
        ax1.scatter([8], [96.0], marker="x", s=130, color="#d62728", zorder=5, label="Native OOM (96 GB wall)")
        ax1.plot(bs_t, vr_t, "s-", color="#1f77b4", lw=2.4, ms=7, label="ThreeDoor-Elastic (6.07G + Hot-4K)")
        ax1.axhline(96.0, color="#666666", ls=":", lw=1.2, label="RTX PRO 6000 (96 GB)")
        ax1.set_title("128K Peak VRAM vs Batch Size")
        ax1.set_xlabel("Batch Size")
        ax1.set_ylabel("Peak VRAM (GB)")
        ax1.set_xticks([1, 4, 8, 16, 32])
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8.5)

        ax2.plot(bs_t, tps_t, "s-", color="#2ca02c", lw=2.4, ms=7, label="ThreeDoor-Elastic (tok/s)")
        for x, y in zip(bs_t, tps_t):
            ax2.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax2.set_title("128K Aggregate Decode Throughput")
        ax2.set_xlabel("Batch Size")
        ax2.set_ylabel("Aggregate tok/s")
        ax2.set_xticks([1, 4, 8, 16, 32])
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8.5)
        fig.suptitle("Llama-3.1-8B 128K Batching Wall on Single RTX PRO 6000 Blackwell (SM 12.0)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = OUT_DIR / f"fig_1d_batch_wall_128k.{ext}"
            fig.savefig(p, dpi=180)
            saved.append(str(p))
        plt.close(fig)

    # Fig 2: 1D 8K -> 256K bs=1 Scaling Curve
    if s2_scale and "scaling_bs1_8k_256k" in s2_scale:
        sc = s2_scale["scaling_bs1_8k_256k"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for nm, col, mk, lbl in [
            ("native_bf16", "#d62728", "o", "Native BF16"),
            ("threedoor_elastic", "#1f77b4", "s", "ThreeDoor-Elastic"),
        ]:
            xs, ys_t, ys_v = [], [], []
            for k, v in sorted(sc[nm].items(), key=lambda kv: int(kv[0])):
                if not v.get("oom"):
                    xs.append(int(k) // 1024)
                    ys_t.append(v["decode_tps"])
                    ys_v.append(v["peak_vram_gb"])
            ax1.plot(xs, ys_t, f"{mk}-", color=col, lw=2.3, ms=7, label=lbl)
            ax2.plot(xs, ys_v, f"{mk}-", color=col, lw=2.3, ms=7, label=lbl)
        ax1.set_xscale("log", base=2); ax2.set_xscale("log", base=2)
        ax1.set_xticks([8, 16, 32, 64, 128, 256]); ax1.set_xticklabels(["8K", "16K", "32K", "64K", "128K", "256K"])
        ax2.set_xticks([8, 16, 32, 64, 128, 256]); ax2.set_xticklabels(["8K", "16K", "32K", "64K", "128K", "256K"])
        ax1.set_title("bs=1 Decode Speed (8K → 256K)"); ax1.set_ylabel("tok/s"); ax1.grid(alpha=0.3); ax1.legend()
        ax2.set_title("bs=1 Peak VRAM (8K → 256K)"); ax2.set_ylabel("Peak VRAM (GB)"); ax2.grid(alpha=0.3); ax2.legend()
        fig.suptitle("Llama-3.1-8B Context Scaling (O(N) Native vs O(1) ThreeDoor-Elastic)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = OUT_DIR / f"fig_1d_scaling_8k_256k.{ext}"
            fig.savefig(p, dpi=180)
            saved.append(str(p))
        plt.close(fig)

    # Fig 3: Cross-Domain Accuracy Comparison (4D, 2D, 3D)
    panels = []
    if s3 and "configs" in s3:
        lbls, tc_v, vg_v = [], [], []
        for k, nm in [("native_bf16", "Native"), ("awq_w4a16_g128", "AWQ"), ("quarot_w4a16_hadamard", "QuaRot"), ("threedoor_spectral", "3Door")]:
            if k in s3["configs"]:
                lbls.append(nm)
                tc_v.append(s3["configs"][k]["tempcompass"]["acc_pct"])
                vg_v.append(s3["configs"][k]["vinoground"]["text_pair_acc_pct"])
        if lbls:
            panels.append(("4D World Model (TC & VG)", lbls, [("TempCompass", tc_v, "#1f77b4"), ("Vinoground Pair", vg_v, "#2ca02c")]))
    if s4 and "summary" in s4:
        lbls, acc_v = [], []
        for k, nm in [("native_bf16", "Native"), ("streamingllm_8k", "Strm-8K"), ("vstar_zoom_only", "ZoomOnly"), ("threedoor_cachebase", "CacheBase"), ("threedoor_exact_main", "3Door-Exact")]:
            if k in s4["summary"]:
                lbls.append(nm); acc_v.append(s4["summary"][k]["acc_pct"])
        if lbls:
            panels.append(("2D MMLongBench-Doc (1,091 QAs)", lbls, [("Accuracy %", acc_v, "#9467bd")]))
    if s5_wo and "summary" in s5_wo:
        lbls, acc_wo, acc_wi = [], [], []
        for k, nm in [("native_bf16_32f", "Native-32f"), ("rekv_384f", "ReKV-384f"), ("threedoor_exact_g64", "3Door-g64"), ("threedoor_exact_main", "3Door-Exact")]:
            if k in s5_wo["summary"]:
                lbls.append(nm)
                acc_wo.append(s5_wo["summary"][k]["acc_pct"])
                if s5_wi and "summary" in s5_wi and k in s5_wi["summary"]:
                    acc_wi.append(s5_wi["summary"][k]["acc_pct"])
        if lbls:
            s_list = [("w/o sub", acc_wo, "#ff7f0e")]
            if len(acc_wi) == len(lbls):
                s_list.append(("w/ sub", acc_wi, "#17becf"))
            panels.append((f"3D Video-MME Long ({s5_wo.get('n_videos', 0)}v)", lbls, s_list))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.2))
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, lbls, series) in zip(axes, panels):
            x = np.arange(len(lbls))
            w = 0.72 / len(series)
            for si, (snm, vals, col) in enumerate(series):
                bars = ax.bar(x + (si - (len(series) - 1) / 2) * w, vals, width=w, color=col, label=snm)
                for b in bars:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.5, rotation=15)
            ax.set_title(title, fontsize=10.5, pad=10)
            ymax = max(max(v) for _, v, _ in series)
            ax.set_ylim(0, min(105, ymax + (22 if len(series) > 1 else 14)))
            ax.grid(axis="y", alpha=0.3)
            if len(series) > 1:
                ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=True, framealpha=0.9)
        fig.suptitle("Exp1 External SOTA Showdown — Cross-Domain Accuracy", fontsize=12, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = OUT_DIR / f"fig_exp1_sota_overview.{ext}"
            fig.savefig(p, dpi=180)
            saved.append(str(p))
        plt.close(fig)
    return saved


def main() -> None:
    s2_r = _load("stage2_1d_ruler.json")
    s2_lb = _load("stage2_1d_longbench.json")
    s2_p = _load("stage2_1d_ppl.json")
    s2_z = _load("stage2_1d_zeroshot.json")
    s2_sc = _load("stage2_1d_scaling_batch.json")
    s2_sp = _load("stage2_1d_spike_ecc.json")
    s3 = _load("stage3_4d_full.json")
    s4 = _load("stage4_2d_full_1091.json")
    s5_wo = _load("stage5_3d_full_900_wo_sub.json")
    s5_wi = _load("stage5_3d_full_900_with_sub.json")
    s5_dense = _load("stage5_3d_dense_1024_1900.json")
    s5_g64 = _load("stage5_3d_g64_ablation_30v.json")

    sig: Dict[str, Any] = {"mcnemar_bootstrap_5000": {}}

    # 1D RULER 128K pairwise (isolated token AND span-16 ablation!)
    if s2_r and "policies" in s2_r:
        for td_key, prefix in (("threedoor_elastic", "td"), ("threedoor_elastic_span16", "td_span16")):
            if td_key in s2_r["policies"]:
                td = s2_r["policies"][td_key]["per_sample_hits"].get("131072", [])
                if td:
                    for b in ("native_bf16", "streamingllm", "quest", "shadowkv", "threedoor_static", "threedoor_elastic"):
                        if b == td_key:
                            continue
                        if b in s2_r["policies"] and "131072" in s2_r["policies"][b]["per_sample_hits"]:
                            sig["mcnemar_bootstrap_5000"][f"1d_ruler_128k_{prefix}_vs_{b}"] = paired_report(td, s2_r["policies"][b]["per_sample_hits"]["131072"])

    # 1D T4 Zero-Shot QA pairwise
    if s2_z and "configs" in s2_z and "threedoor_elastic" in s2_z["configs"]:
        def _flat_t4_hits(cfg: Dict[str, Any]) -> List[int]:
            arr: List[int] = []
            for tk in sorted(cfg.get("by_task", {}).keys()):
                arr.extend(int(x) for x in cfg["by_task"][tk].get("hits", []))
            return arr
        td_z = _flat_t4_hits(s2_z["configs"]["threedoor_elastic"])
        for b in ("native_bf16", "awq_w4a16", "quarot_w4a16"):
            if b in s2_z["configs"]:
                bz = _flat_t4_hits(s2_z["configs"][b])
                if len(bz) == len(td_z) and len(td_z) > 0:
                    sig["mcnemar_bootstrap_5000"][f"1d_t4_zeroshot_td_vs_{b}"] = paired_report(td_z, bz)

    # 1D LongBench bootstrap CI
    if s2_lb and "policies" in s2_lb and "threedoor_elastic" in s2_lb["policies"]:
        td = s2_lb["policies"]["threedoor_elastic"]["per_sample_scores"]
        for b in ("native_bf16", "streamingllm", "quest", "shadowkv"):
            if b in s2_lb["policies"]:
                sig["mcnemar_bootstrap_5000"][f"1d_longbench_td_vs_{b}"] = bootstrap_ci_delta(td, s2_lb["policies"][b]["per_sample_scores"], n_boot=5000, scale=1.0)

    # 4D TempCompass & Vinoground pairwise
    if s3 and "configs" in s3 and "threedoor_spectral" in s3["configs"]:
        tc_td = s3["configs"]["threedoor_spectral"]["tempcompass"]["per_sample_hits"]
        vg_td = s3["configs"]["threedoor_spectral"]["vinoground"]["per_pair_hits"]
        for b in ("native_bf16", "uniform_int8", "uniform_int4", "awq_w4a16_g128", "quarot_w4a16_hadamard"):
            if b in s3["configs"]:
                sig["mcnemar_bootstrap_5000"][f"4d_tc_td_vs_{b}"] = paired_report(tc_td, s3["configs"][b]["tempcompass"]["per_sample_hits"])
                sig["mcnemar_bootstrap_5000"][f"4d_vg_td_vs_{b}"] = paired_report(vg_td, s3["configs"][b]["vinoground"]["per_pair_hits"])

    # 2D MMLongBench-Doc 1,091 QAs pairwise
    if s4 and "summary" in s4 and "threedoor_exact_main" in s4["summary"]:
        td = s4["summary"]["threedoor_exact_main"]["per_qa_hits"]
        for b in ("native_bf16", "streamingllm_8k", "vstar_zoom_only", "threedoor_cachebase", "threedoor_exact_unif4"):
            if b in s4["summary"] and len(s4["summary"][b]["per_qa_hits"]) == len(td):
                sig["mcnemar_bootstrap_5000"][f"2d_doc1091_td_vs_{b}"] = paired_report(td, s4["summary"][b]["per_qa_hits"])

    # 3D Video-MME Long pairwise
    for tag, d5 in (("wo_sub", s5_wo), ("with_sub", s5_wi)):
        if d5 and "summary" in d5 and "threedoor_exact_main" in d5["summary"]:
            td = d5["summary"]["threedoor_exact_main"]["per_qa_hits"]
            for b in ("native_bf16_32f", "rekv_384f", "threedoor_exact_g64"):
                if b in d5["summary"] and len(d5["summary"][b]["per_qa_hits"]) == len(td):
                    sig["mcnemar_bootstrap_5000"][f"3d_vmme_{tag}_td_vs_{b}"] = paired_report(td, d5["summary"][b]["per_qa_hits"])

    figs = make_figures(s2_sc, s3, s4, s5_wo, s5_wi)
    sig["figures"] = figs
    (OUT_DIR / "stage6_significance.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")

    # Consolidated Markdown report + v4.3 LaTeX tables
    lines = [
        "# Exp1 Final Consolidated Report — ThreeDoor SOTA Showdown (RTX PRO 6000 Blackwell)",
        "",
        "Strict single-GPU sequential execution (`CUDA_VISIBLE_DEVICES=0`). All paired tests use exact two-tailed McNemar and 5,000× nonparametric bootstrap 95% CIs.",
        "",
    ]
    tex = ["% Auto-generated by eval_sota/scripts/compute_mcnemar_ci.py (v4.3 tables; pdflatex not installed on host)", ""]

    if s2_r and "policies" in s2_r:
        lines += ["## 1D RULER (13 Tasks, Mean Acc %)", "", "| Policy | 4K | 16K | 32K | 64K | 128K |", "|---|---:|---:|---:|---:|---:|"]
        tex += ["% --- 1D RULER ---", "\\begin{tabular}{lrrrrr}\\toprule Policy & 4K & 16K & 32K & 64K & 128K \\\\\\midrule"]
        for p, v in s2_r["policies"].items():
            bl = v["by_length"]
            vals = [f"{bl.get(str(L), 0.0):.1f}" for L in (4096, 16384, 32768, 65536, 131072)]
            lines.append(f"| `{p}` | " + " | ".join(vals) + " |")
            tex.append(f"{p.replace('_', '\\_')} & " + " & ".join(vals) + " \\\\")
        tex += ["\\bottomrule\\end{tabular}", ""]
        lines.append("")

    if s2_lb and "policies" in s2_lb:
        lines += ["## 1D LongBench (8 Core English Tasks, Mean Score)", "", "| Policy | Mean |", "|---|---:|"]
        for p, v in s2_lb["policies"].items():
            lines.append(f"| `{p}` | {v['mean_score']:.2f} |")
        lines.append("")

    if s2_p and "policies" in s2_p:
        lines += ["## 1D Long-Context PPL", "", "| Policy | 8K | 16K | 32K | 64K | 128K |", "|---|---:|---:|---:|---:|---:|"]
        for p, v in s2_p["policies"].items():
            vals = [f"{v[str(L)]:.2f}" if str(L) in v else "-" for L in (8192, 16384, 32768, 65536, 131072)]
            lines.append(f"| `{p}` | " + " | ".join(vals) + " |")
        lines.append("")

    if s2_z and "configs" in s2_z:
        lines += ["## 1D WikiText-2 PPL & Zero-Shot QA", "", "| Config | WT2 PPL | QA Mean % |", "|---|---:|---:|"]
        for k, v in s2_z["configs"].items():
            lines.append(f"| `{k}` | {v['wikitext2_ppl']:.4f} | {v['qa_mean_pct']:.2f} |")
        lines.append("")

    if s3 and "configs" in s3:
        lines += ["## 4D World Model (`Llama-V-JEPA-LM-Qwen3-8B`)", "", "| Config | Wt (GB) | TC % | TC Disj % | VG Pair % | Bridge CKA | TTFT (ms) | TPS | VRAM (GB) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        tex += ["% --- 4D World Model ---", "\\begin{tabular}{lrrrrrrrr}\\toprule Config & Wt & TC & TC-D & VG & CKA & TTFT & TPS & VRAM \\\\\\midrule"]
        for k, v in s3["configs"].items():
            if "tempcompass" not in v:
                lines.append(f"| `{k}` | {v.get('weight_gb','-')} | - | - | - | - | {v.get('ttft_ms','-')} | {v.get('decode_tps','-')} | {v.get('peak_vram_gb','-')} |")
                continue
            tc, vg, sp = v["tempcompass"], v["vinoground"], v["speed"]
            cka_s = f"{v['bridge_cka']:.4f}" if v.get("bridge_cka") is not None else "-"
            lines.append(f"| `{k}` | {v.get('weight_gb','-')} | {tc['acc_pct']:.2f} | {tc['disjoint_acc_pct']:.2f} | {vg['text_pair_acc_pct']:.2f} | {cka_s} | {sp['ttft_ms']:.1f} | {sp['decode_tps']:.1f} | {sp['peak_vram_gb']:.2f} |")
            tex.append(f"{k.replace('_', '\\_')} & {v.get('weight_gb','-')} & {tc['acc_pct']:.2f} & {tc['disjoint_acc_pct']:.2f} & {vg['text_pair_acc_pct']:.2f} & {cka_s} & {sp['ttft_ms']:.1f} & {sp['decode_tps']:.1f} & {sp['peak_vram_gb']:.2f} \\\\")
        tex += ["\\bottomrule\\end{tabular}", ""]
        lines.append("")

    if s4 and "summary" in s4:
        lines += ["## 2D MMLongBench-Doc (Full Corpus)", "", "| Arm | QAs | Acc % | Score % | None % | OOM Docs | Peak VRAM (MB) | Mean q (ms) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        tex += ["% --- 2D MMLongBench-Doc ---", "\\begin{tabular}{lrrrrrrr}\\toprule Arm & QAs & Acc & Score & None & OOM & VRAM(MB) & q(ms) \\\\\\midrule"]
        for k, v in s4["summary"].items():
            lines.append(f"| `{k}` | {v['total_qas']} | {v['acc_pct']:.2f} | {v['mean_score_pct']:.2f} | {v['none_acc_pct']:.2f} | {v['oom_docs']} | {v['peak_vram_max_mb']:.0f} | {v['mean_query_ms']:.1f} |")
            tex.append(f"{k.replace('_', '\\_')} & {v['total_qas']} & {v['acc_pct']:.2f} & {v['mean_score_pct']:.2f} & {v['none_acc_pct']:.2f} & {v['oom_docs']} & {v['peak_vram_max_mb']:.0f} & {v['mean_query_ms']:.1f} \\\\")
        tex += ["\\bottomrule\\end{tabular}", ""]
        lines.append("")

    for tag, d5 in (("w/o sub", s5_wo), ("w/ sub", s5_wi)):
        if d5 and "summary" in d5:
            lines += [f"## 3D Video-MME Long ({tag}, {d5.get('n_videos', '?')} videos)", "", "| Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |", "|---|---:|---:|---:|---:|"]
            tex += [f"% --- 3D Video-MME Long ({tag}) ---", "\\begin{tabular}{lrrrr}\\toprule Arm & QAs & Acc & VRAM(MB) & Scan(ms) \\\\\\midrule"]
            for k, v in d5["summary"].items():
                lines.append(f"| `{k}` | {v['total_qas']} | {v['acc_pct']:.2f} | {v['peak_vram_max_mb']:.0f} | {v['mean_e1_scan_ms']:.1f} |")
                tex.append(f"{k.replace('_', '\\_')} & {v['total_qas']} & {v['acc_pct']:.2f} & {v['peak_vram_max_mb']:.0f} & {v['mean_e1_scan_ms']:.1f} \\\\")
            tex += ["\\bottomrule\\end{tabular}", ""]
            lines.append("")

    if s5_dense and "buckets" in s5_dense:
        lines += ["## 3D Video-MME Dense Scaling (6 videos × 1024f / 1900f, J2 vs J3)", "", "| Frames | Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |", "|---|---|---:|---:|---:|---:|"]
        for bk, bv in s5_dense["buckets"].items():
            for a, av in bv.get("summary", {}).items():
                lines.append(f"| `{bk}` | `{a}` | {av['total_qas']} | {av['acc_pct']:.2f} | {av['peak_vram_max_mb']:.0f} | {av['mean_e1_scan_ms']:.1f} |")
        lines.append("")

    if s5_g64 and "summary" in s5_g64:
        lines += [f"## 3D Video-MME g64 Ablation ({s5_g64.get('n_videos', '?')} videos)", "", "| Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |", "|---|---:|---:|---:|---:|"]
        for a, av in s5_g64["summary"].items():
            lines.append(f"| `{a}` | {av['total_qas']} | {av['acc_pct']:.2f} | {av['peak_vram_max_mb']:.0f} | {av['mean_e1_scan_ms']:.1f} |")
        lines.append("")

    lines += ["## Generated Figures"]
    for fp in figs:
        lines.append(f"- `{Path(fp).name}`")
    lines += ["", "## Paired Significance Tests (Exact McNemar + 5,000× Bootstrap 95% CI)", "", "| Comparison | N | A% | B% | Δpp | 95% CI | Exact p | Sig (p<0.05) |", "|---|---:|---:|---:|---:|---|---:|:---:|"]
    for k, v in sig["mcnemar_bootstrap_5000"].items():
        if "mcnemar_p_exact" in v:
            lines.append(f"| `{k}` | {v['n']} | {v['acc_a_pct']:.2f} | {v['acc_b_pct']:.2f} | {v['delta_pp']:+.2f} | [{v['ci95_lo']:+.2f}, {v['ci95_hi']:+.2f}] | {v['mcnemar_p_exact']:.4g} | {'YES' if v['sig_005'] else 'no'} |")
        else:
            lines.append(f"| `{k}` | - | - | - | {v['delta_mean']:+.2f} | [{v['ci95_lo']:+.2f}, {v['ci95_hi']:+.2f}] | - | - |")
    (OUT_DIR / "exp1_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "v43_tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[Stage 6 DONE] {len(sig['mcnemar_bootstrap_5000'])} tests, {len(figs)} figures -> {OUT_DIR / 'exp1_final_report.md'}", flush=True)


if __name__ == "__main__":
    main()
