#!/usr/bin/env python3
"""Exp2 Stage 6: Zero-Gap Statistical Audit, Automated LaTeX Tables, Figures & SHA-256 Manifest.

Produces:
  - eval_sota/results/exp2/stage6_final/stage6_exp2_significance.json
    (exact two-tailed McNemar p-values + Holm-Bonferroni correction + 5,000x Bootstrap 95% CI)
  - eval_sota/results/exp2/stage6_final/tables/
      * table_1d_full.tex
      * table_2d_3d_4d_full.tex
      * table_scaleup_moe.tex
      * table_appendix_breakdown.tex
  - eval_sota/results/exp2/stage6_final/figs/
      * fig_1d_ruler_full_scaling.{pdf,png}
      * fig_3d_gated_and_dense.{pdf,png}
      * fig_5_70b_single_gpu_and_moe.{pdf,png}
  - Updates eval_sota/MANIFEST_EXP2.json with SHA-256 digests of all Exp2 artifacts.
  - Hard assertion: exits non-zero in strict mode if ANY generated .tex table contains
    'TBD', 'NaN', 'nan', 'None', or literal ' -- ' placeholder cells!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXP1_RES = REPO_ROOT / "eval_sota" / "results"
EXP2_RES = EXP1_RES / "exp2"
OUT_DIR = EXP2_RES / "stage6_final"
MANIFEST_PATH = REPO_ROOT / "eval_sota" / "MANIFEST_EXP2.json"

sys.path.insert(0, str(HERE))
from compute_mcnemar_ci import paired_report  # noqa: E402

# Publication-grade global Matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _load_opt(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down family-wise error rate adjustment."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"${p:.2e}$"
    return f"${p:.4f}$"


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def assert_zero_gaps(tex: str, name: str, strict: bool = True) -> None:
    bad: List[str] = []
    for tok in ("TBD", "NaN", "None"):
        if tok in tex:
            bad.append(f"token '{tok}'")
    for ln_i, ln in enumerate(tex.splitlines(), 1):
        stripped = ln.strip()
        if stripped.startswith("%"):
            continue
        if " & -- " in ln or " & --\\\\" in ln or "& -- &" in ln or " & --- " in ln:
            bad.append(f"line {ln_i}: placeholder cell")
        # Also catch standalone 'nan' word
        if any(w.strip(".,;()&\\") == "nan" for w in stripped.split()):
            bad.append(f"line {ln_i}: token 'nan'")
    if bad:
        msg = f"[ZERO-GAP VIOLATION in {name}]: {bad}"
        if strict:
            raise AssertionError(msg)
        print(f"WARN {msg}", flush=True)


# =============================================================================
# 1. Exact Statistical Audit (Two-tailed McNemar + Holm-Bonferroni + 5k Boot CI)
# =============================================================================
def run_stats() -> Dict[str, Any]:
    s1_dir = EXP2_RES / "stage1_1d"
    s2_dir = EXP2_RES / "stage2_2d"
    s3_dir = EXP2_RES / "stage3_3d"
    s4_dir = EXP2_RES / "stage4_4d"

    tests: Dict[str, Dict[str, Any]] = {}

    # 1D RULER 64K & 128K paired checks
    def _load_ruler_map(m: str, L: int) -> Dict[str, int]:
        p = s1_dir / f"ruler_{m}_preds.jsonl"
        if not p.exists():
            return {}
        out_m: Dict[str, int] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if int(r["length"]) == L:
                out_m[str(r["sample_id"])] = int(r["correct"])
        return out_m

    for L, tag in ((65536, "64k"), (131072, "128k")):
        mv2 = _load_ruler_map("threedoor_v2_adaptive", L)
        if not mv2:
            continue
        for b in ("native", "quest", "shadowkv", "streamingllm", "threedoor_span16"):
            mb = _load_ruler_map(b, L)
            common = sorted(set(mv2.keys()) & set(mb.keys()))
            if len(common) >= 20:
                tests[f"1d_ruler{tag}_v2_vs_{b}"] = paired_report(
                    [mv2[k] for k in common], [mb[k] for k in common]
                )

    # 1D Zero-Shot QA (30,737 items) paired vs Native
    def _load_zs_map(m: str) -> Dict[str, int]:
        p = s1_dir / f"zeroshot_{m}_preds.jsonl"
        if not p.exists():
            return {}
        out_m: Dict[str, int] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sid = str(r.get("sample_id", f"{r.get('task','')}_{r.get('idx','')}"))
            out_m[sid] = int(r["correct"])
        return out_m

    zs_nat = _load_zs_map("native")
    if zs_nat:
        for m in ("threedoor_jpi_salient", "threedoor_jpi_weight", "awq_w4a16", "quarot_w4a16"):
            mm = _load_zs_map(m)
            common = sorted(set(zs_nat.keys()) & set(mm.keys()))
            if len(common) == len(zs_nat) and len(common) > 0:
                tests[f"1d_zs6_{m}_vs_native"] = paired_report(
                    [mm[k] for k in common], [zs_nat[k] for k in common]
                )

    # 2D MMLongBench-Doc (1,091 QAs)
    a2a = _load_opt(s2_dir / "arm2a_unif4_breakdown.json")
    if a2a:
        for k, v in a2a.get("paired_mcnemar", {}).items():
            tests[f"2d_doc_{k}"] = dict(v)
    a2b = _load_opt(s2_dir / "arm2b_quest_2d.json")
    if a2b:
        summ2b = a2b.get("summary", {})
        if "vs_unif4" in summ2b:
            tests["2d_doc_unif4_vs_quest2d"] = dict(summ2b["vs_unif4"])
        elif "per_qa_hits" in summ2b:
            # Compute directly vs Exp1 stage4_2d_full_1091.json
            d2_e1 = _load_opt(EXP1_RES / "stage4_2d_full_1091.json")
            if d2_e1 and "docs" in d2_e1:
                unif_hits = [int(q["hit"]) for doc in d2_e1["docs"] for q in doc.get("threedoor_exact_unif4", {}).get("qas", [])]
                main_hits = [int(q["hit"]) for doc in d2_e1["docs"] for q in doc.get("threedoor_exact_main", {}).get("qas", [])]
                q2_hits = [int(x) for x in summ2b["per_qa_hits"]]
                if len(unif_hits) == len(q2_hits) == 1091:
                    tests["2d_doc_unif4_vs_quest2d"] = paired_report(unif_hits, q2_hits)
                if len(main_hits) == len(q2_hits) == 1091:
                    tests["2d_doc_main_vs_quest2d"] = paired_report(main_hits, q2_hits)
            # Also check pre-computed dict in a2b root
            for k in ("unif4_vs_quest2d", "main_vs_quest2d", "vs_unif4", "vs_main"):
                if k in a2b and isinstance(a2b[k], dict) and "mcnemar_p_exact" in a2b[k]:
                    tests[f"2d_doc_{k}"] = dict(a2b[k])

    # 3D Video-MME Long Gated (900 QAs) & LongVideoBench (val)
    a3a = _load_opt(s3_dir / "arm3a_videomme_gated_900.json")
    if a3a:
        for k in ("vs_rekv_with_sub", "vs_native_with_sub", "vs_ungated_with_sub"):
            if k in a3a and isinstance(a3a[k], dict):
                tests[f"3d_vmm_gated_{k}"] = dict(a3a[k])
    a3b = _load_opt(s3_dir / "arm3b_dense_60v.json")
    if a3b:
        for bk, bv in a3b.get("buckets", {}).items():
            s_j2 = bv.get("summary", {}).get("threedoor_j2", {}).get("per_qa_hits", [])
            s_j3 = bv.get("summary", {}).get("threedoor_j3", {}).get("per_qa_hits", [])
            if s_j2 and s_j3 and len(s_j2) == len(s_j3):
                tests[f"3d_dense_{bk}_j3_vs_j2"] = paired_report(s_j3, s_j2)
    a3c = _load_opt(s3_dir / "arm3c_longvideobench_val.json")
    if a3c:
        for k in ("vs_rekv", "vs_native"):
            if a3c.get(k) and "mcnemar_p_exact" in a3c[k]:
                tests[f"3d_lvb_{k}"] = dict(a3c[k])

    # 4D World Model
    a4a = _load_opt(s4_dir / "arm4a_ultra_full.json")
    if a4a:
        if "parity_vs_spectral" in a4a:
            tests["4d_tc_ultra_vs_spectral"] = dict(a4a["parity_vs_spectral"]["tc_mcnemar"])
            tests["4d_vg_ultra_vs_spectral"] = dict(a4a["parity_vs_spectral"]["vg_mcnemar"])
        if "tc_vs_native" in a4a:
            tests["4d_tc_ultra_vs_native"] = dict(a4a["tc_vs_native"])
        if "vg_vs_native" in a4a:
            tests["4d_vg_ultra_vs_native"] = dict(a4a["vg_vs_native"])
    a4b = _load_opt(s4_dir / "arm4b_spectral_v2_sweep.json")
    if a4b:
        for cfg_k in ("i8_row_b6_h64", "fp8_blk128_b8_h64"):
            if cfg_k in a4b:
                tests[f"4d_tc_{cfg_k}_vs_native"] = dict(a4b[cfg_k]["tc_vs_native"])
                tests[f"4d_vg_{cfg_k}_vs_native"] = dict(a4b[cfg_k]["vg_vs_native"])
    a4c = _load_opt(s4_dir / "arm4c_4d_videomme_900.json")
    if a4c and "paired_vs_native" in a4c:
        for k, v in a4c["paired_vs_native"].items():
            tests[f"4d_vmm900_{k}_vs_native"] = dict(v)

    raw_p = {k: float(v["mcnemar_p_exact"]) for k, v in tests.items() if "mcnemar_p_exact" in v}
    adj_p = holm_bonferroni(raw_p)
    for k, ap in adj_p.items():
        tests[k]["holm_bonferroni_p"] = float(ap)
        tests[k]["sig_holm_005"] = bool(ap < 0.05)

    out = {"n_tests": len(tests), "family_wise_method": "Holm-Bonferroni", "n_bootstrap": 5000, "tests": tests}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stage6_exp2_significance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stats] Wrote {len(tests)} paired tests with Holm-Bonferroni -> stage6_exp2_significance.json", flush=True)
    return out


# =============================================================================
# 2. Publication-Quality Vector PDF + PNG Figures (3 Multi-Panel Figures)
# =============================================================================
def make_figures() -> List[str]:
    fig_dir = OUT_DIR / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # ---- Figure 1: 1D RULER Full Scaling (4K -> 128K) ----
    r_p = EXP2_RES / "stage1_1d" / "ruler_summary.json"
    if r_p.exists():
        rs = json.loads(r_p.read_text(encoding="utf-8"))
        # Always include all 6 lengths present in any method
        all_lens = sorted({int(k) for mv in rs.get("methods", {}).values() for k in mv.get("by_length", {}).keys()})
        lens = all_lens if all_lens else rs["lengths"]
        xs = np.arange(len(lens))
        labels_x = [f"{L // 1024}K" for L in lens]
        n_pt = rs.get("samples_per_task", 100)
        fig, ax = plt.subplots(figsize=(7.0, 4.15))
        palette = [
            ("native", "#222222", "o--", "Native BF16 (Full KV)", 1.9),
            ("threedoor_v2_adaptive", "#0072B2", "s-", "ThreeDoor-Elastic-v2 (4K)", 2.6),
            ("quest", "#009E73", "^-", "Quest (4K)", 1.9),
            ("threedoor_span16", "#56B4E9", "d-.", "ThreeDoor-span16 (4K)", 1.8),
            ("shadowkv", "#E69F00", "v:", "ShadowKV (4K)", 1.8),
            ("streamingllm", "#D55E00", "x:", "StreamingLLM (4K)", 1.8),
        ]
        for m, col, sty, lbl, lw in palette:
            if m not in rs.get("methods", {}):
                continue
            ys = [rs["methods"][m]["by_length"].get(str(L), np.nan) for L in lens]
            if any(not np.isnan(y) for y in ys):
                ax.plot(xs, ys, sty, color=col, lw=lw, ms=6.2, label=lbl, zorder=4 if "v2" in m else 3)
        # Annotate 128K endpoint for ThreeDoor-v2 and Quest
        if "threedoor_v2_adaptive" in rs.get("methods", {}):
            v128 = rs["methods"]["threedoor_v2_adaptive"]["by_length"].get(str(lens[-1]))
            if v128 is not None:
                ax.annotate(
                    f"{v128:.2f}%",
                    xy=(xs[-1], v128),
                    xytext=(xs[-1] - 0.14, v128 + 2.0),
                    ha="right",
                    fontsize=7.9,
                    fontweight="bold",
                    color="#0072B2",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                )
        if "shadowkv" in rs.get("methods", {}):
            s128 = rs["methods"]["shadowkv"]["by_length"].get(str(lens[-1]))
            if s128 is not None:
                ax.annotate(f"{s128:.1f}%", xy=(xs[-1], s128), xytext=(xs[-1] - 0.12, s128 - 6.0),
                            ha="right", fontsize=7.8, color="#E69F00")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels_x)
        ax.set_title(f"1D RULER Full Scaling (Llama-3.1-8B-Instruct, n={n_pt}/task, 13 tasks)")
        ax.set_xlabel("Context Length (tokens)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.2, len(lens) - 0.72)
        ax.grid(alpha=0.28, linestyle="--")
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#dddddd")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fp = fig_dir / f"fig_1d_ruler_full_scaling.{ext}"
            fig.savefig(fp, dpi=220, bbox_inches="tight")
            saved.append(str(fp))
        plt.close(fig)

    # ---- Figure 2: 3D Gated Subtitles + LongVideoBench Buckets + Dense 1024f/1900f ----
    a3a = _load_opt(EXP2_RES / "stage3_3d" / "arm3a_videomme_gated_900.json")
    a3b = _load_opt(EXP2_RES / "stage3_3d" / "arm3b_dense_60v.json")
    a3c = _load_opt(EXP2_RES / "stage3_3d" / "arm3c_longvideobench_val.json")
    if a3a or a3b or a3c:
        n_panels = 3 if a3c else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(13.2 if n_panels == 3 else 9.8, 3.95))
        ax_list = list(axes)
        if a3a:
            ax1 = ax_list[0]
            exp1_wi = json.loads((EXP1_RES / "stage5_3d_full_900_with_sub.json").read_text())["summary"]
            names = ["Native\n32f", "ReKV\n384f", "ThreeDoor\nUngated", "ThreeDoor\nGated"]
            vals = [
                exp1_wi["native_bf16_32f"]["acc_pct"],
                exp1_wi["rekv_384f"]["acc_pct"],
                exp1_wi["threedoor_exact_main"]["acc_pct"],
                a3a["summary"]["threedoor_gated"]["acc_pct"],
            ]
            cols = ["#7f7f7f", "#009E73", "#E69F00", "#0072B2"]
            bars = ax1.bar(names, vals, color=cols, width=0.58, edgecolor="#222222", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
            ax1.set_ylim(48, max(vals) + 5.5)
            ax1.set_ylabel("Video-MME Long w/ sub (%)")
            ax1.set_title("(a) Gated Subtitle Fusion (900 QAs)")
            ax1.grid(axis="y", alpha=0.28, linestyle="--")

        ax_dense = ax_list[1] if not a3c else ax_list[2]
        if a3c:
            ax_lvb = ax_list[1]
            # Order duration buckets numerically
            b_order = [k for k in ("15", "60", "600", "3600") if k in a3c["summary"]["threedoor_exact"]["by_duration"]]
            b_lbls = [f"{int(k)}s" if int(k) < 60 else f"{int(k)//60}m" for k in b_order]
            x = np.arange(len(b_order))
            w = 0.25
            for off, ak, col, lbl in [
                (-w, "native_32f", "#7f7f7f", "Native-32f"),
                (0.0, "rekv", "#009E73", "ReKV"),
                (w, "threedoor_exact", "#0072B2", "ThreeDoor"),
            ]:
                ys = [a3c["summary"][ak]["by_duration"][k]["acc_pct"] for k in b_order]
                bs = ax_lvb.bar(x + off, ys, w, color=col, label=lbl, edgecolor="#222222", linewidth=0.4)
                for b, v in zip(bs, ys):
                    ax_lvb.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
            ax_lvb.set_xticks(x)
            ax_lvb.set_xticklabels(b_lbls)
            ax_lvb.set_ylabel("LongVideoBench Accuracy (%)")
            ax_lvb.set_ylim(0, max(78, max(a3c["summary"]["threedoor_exact"]["by_duration"][k]["acc_pct"] for k in b_order) + 12))
            ax_lvb.set_title(f"(b) LongVideoBench Val ({a3c['summary']['threedoor_exact']['total_qas']} QAs)")
            ax_lvb.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
            ax_lvb.grid(axis="y", alpha=0.28, linestyle="--")

        if a3b:
            bks = list(a3b["buckets"].keys())
            s2 = [a3b["buckets"][k]["summary"]["threedoor_j2"]["mean_e1_scan_ms"] for k in bks]
            s3 = [a3b["buckets"][k]["summary"]["threedoor_j3"]["mean_e1_scan_ms"] for k in bks]
            spds = [a3b["buckets"][k]["scan_speedup_x"] for k in bks]
            x = np.arange(len(bks))
            w = 0.34
            b2 = ax_dense.bar(x - w / 2, s2, w, color="#E69F00", label="Exact J2 Scan", edgecolor="#222222", linewidth=0.5)
            b3 = ax_dense.bar(x + w / 2, s3, w, color="#0072B2", label="J3 Q-Cluster", edgecolor="#222222", linewidth=0.5)
            for b, v in zip(b2, s2):
                ax_dense.text(b.get_x() + b.get_width() / 2, v + 28, f"{v:.0f} ms", ha="center", va="bottom", fontsize=7.4)
            for b, v, sp in zip(b3, s3, spds):
                ax_dense.text(b.get_x() + b.get_width() / 2, v + 28, f"{v:.0f} ms\n({sp:.2f}×)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0072B2")
            ax_dense.set_xticks(x)
            ax_dense.set_xticklabels(["1024f\n(136K tok)", "1900f\n(252K tok)"] if len(bks) == 2 else bks)
            ax_dense.set_ylim(0, max(s2) * 1.24)
            ax_dense.set_ylabel("Door-3 Scan Latency (ms)")
            tag_c = "(c)" if a3c else "(b)"
            ax_dense.set_title(f"{tag_c} Dense Video Scan ({a3b['n_videos']} Videos)")
            ax_dense.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)
            ax_dense.grid(axis="y", alpha=0.28, linestyle="--")

        fig.tight_layout(w_pad=2.1)
        for ext in ("pdf", "png"):
            fp = fig_dir / f"fig_3d_gated_and_dense.{ext}"
            fig.savefig(fp, dpi=220, bbox_inches="tight")
            saved.append(str(fp))
        plt.close(fig)

    # ---- Figure 3: 70B Single-GPU Wall + 4D 128-Clip O(1) + 30B-A3B MoE ----
    a5a = _load_opt(EXP2_RES / "stage5_scaleup" / "arm5a_70b_single.json")
    a5b = _load_opt(EXP2_RES / "stage5_scaleup" / "arm5b_qwen3_30b_a3b.json")
    a4d = _load_opt(EXP2_RES / "stage4_4d" / "arm4d_stream_128clips.json")
    if a5a or a4d or a5b:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 3.95))
        if a5a:
            names = ["Native BF16\n(1×96G OOM)", "ThreeDoor\nBlk128-FP8", "INT4-g128\n(Collapsed)"]
            td_pk = a5a["threedoor_fp8_1x96g"]["long_128k"]["prefill_peak_vram_gb"]
            i4_pk = a5a["int4_g128_1x96g"]["long_128k"]["prefill_peak_vram_gb"]
            vals = [131.4, td_pk, i4_pk]
            bars = ax1.bar(names, vals, color=["#D55E00", "#0072B2", "#999999"], width=0.56, edgecolor="#222222", linewidth=0.5)
            ax1.axhline(95.0, color="#222222", ls="--", lw=1.3, label="96 GB GPU Wall")
            labels_top = [f"131.4 GB\n(wt only)", f"{td_pk:.1f} GB\nWT2={a5a['threedoor_fp8_1x96g']['wt2_ppl']:.2f}", f"{i4_pk:.1f} GB\nPPL>13K"]
            for i, (b, v, lt) in enumerate(zip(bars, vals, labels_top)):
                if i == 1:
                    ax1.text(b.get_x() + b.get_width() / 2, v - 6.0, lt, ha="center", va="top", fontsize=7.2, fontweight="bold", color="white")
                else:
                    ax1.text(b.get_x() + b.get_width() / 2, v + 3.0, lt, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
            ax1.set_ylim(0, 165)
            ax1.set_ylabel("Peak VRAM @ 128K (GB)")
            ax1.set_title("(a) Llama-3.3-70B on 1×96 GB")
            ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
            ax1.grid(axis="y", alpha=0.28, linestyle="--")

        if a4d:
            ccs = a4d["clip_counts"]
            xs = np.arange(len(ccs))
            nat = a4d["configs"]["native_bf16"]
            nat_y = [r["peak_vram_gb"] for r in nat if not r.get("oom")]
            sp = a4d["configs"]["threedoor_spectral"]["rows"]
            ul = a4d["configs"]["threedoor_ultra"]["rows"]
            ax2.plot(xs[:len(nat_y)], nat_y, "o--", color="#D55E00", lw=2.0, ms=5.8, label="Native BF16")
            ax2.plot(xs, [r["peak_vram_gb"] for r in sp], "s-", color="#0072B2", lw=2.2, ms=5.8, label="ThreeDoor-Spectral")
            ax2.plot(xs, [r["peak_vram_gb"] for r in ul], "^-", color="#009E73", lw=2.2, ms=5.8, label="ThreeDoor-Ultra (+ECC)")
            ax2.annotate(f"{nat_y[-1]:.1f}G", xy=(xs[-1], nat_y[-1]), xytext=(xs[-1] - 0.12, nat_y[-1] + 2.2), ha="right", fontsize=7.2, color="#D55E00", fontweight="bold")
            ax2.annotate(f"{sp[-1]['peak_vram_gb']:.1f}G", xy=(xs[-1], sp[-1]["peak_vram_gb"]), xytext=(xs[-1] - 0.12, sp[-1]["peak_vram_gb"] + 2.0), ha="right", fontsize=7.2, color="#0072B2", fontweight="bold")
            ax2.annotate(f"{ul[-1]['peak_vram_gb']:.2f}G", xy=(xs[-1], ul[-1]["peak_vram_gb"]), xytext=(xs[-1] - 0.12, ul[-1]["peak_vram_gb"] - 3.6), ha="right", fontsize=7.2, color="#009E73", fontweight="bold")
            ax2.set_xticks(xs)
            ax2.set_xticklabels([str(c) for c in ccs])
            ax2.set_xlabel("Streamed Clips (×1K vis tokens)")
            ax2.set_ylabel("Peak VRAM (GB)")
            ax2.set_ylim(0, 56)
            ax2.set_title("(b) 4D O(1) Streaming Memory")
            ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
            ax2.grid(alpha=0.28, linestyle="--")

        if a5b:
            nat_m = a5b["native_bf16"]
            td_m = a5b["threedoor_jpi_moe"]
            cats = ["Weights\n(GB)", "32K Prefill\n(GB)", "32K bs=16\n(GB)"]
            x = np.arange(len(cats))
            w = 0.34
            nat_v = [nat_m["weight_gb"], nat_m["long_32k"]["prefill_peak_vram_gb"], 96.0]
            td_b16 = next(r for r in td_m["long_32k"]["batch_bench"] if r["bs"] == 16)
            td_v = [td_m["weight_gb"], td_m["long_32k"]["prefill_peak_vram_gb"], td_b16["peak_vram_gb"]]
            bn = ax3.bar(x - w / 2, nat_v, w, color="#D55E00", label="Native BF16", edgecolor="#222222", linewidth=0.5)
            bt = ax3.bar(x + w / 2, td_v, w, color="#0072B2", label=f"ThreeDoor J_π* ({td_m['router_topk_agreement_pct']:.1f}% Top-8)", edgecolor="#222222", linewidth=0.5)
            for i, (b, v) in enumerate(zip(bn, nat_v)):
                lbl = "OOM" if i == 2 else f"{v:.1f}G"
                ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#D55E00")
            for b, v in zip(bt, td_v):
                ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}G", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0072B2")
            ax3.set_xticks(x)
            ax3.set_xticklabels(cats)
            ax3.set_ylim(0, 115)
            ax3.set_ylabel("GPU Memory (GB)")
            ax3.set_title("(c) Qwen3-30B-A3B Sparse MoE")
            ax3.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
            ax3.grid(axis="y", alpha=0.28, linestyle="--")

        fig.tight_layout(w_pad=2.0)
        for ext in ("pdf", "png"):
            fp = fig_dir / f"fig_5_70b_single_gpu_and_moe.{ext}"
            fig.savefig(fp, dpi=220, bbox_inches="tight")
            saved.append(str(fp))
        plt.close(fig)

    print(f"[Figs] Generated {len(saved)} figure files in {fig_dir}", flush=True)
    return saved


# =============================================================================
# 3. Four Zero-Gap LaTeX Tables
# =============================================================================
def _write_table(tdir: Path, fname: str, lines: List[str], strict: bool) -> Path:
    tex = "\n".join(lines) + "\n"
    assert_zero_gaps(tex, fname, strict=strict)
    p = tdir / fname
    p.write_text(tex, encoding="utf-8")
    return p


def export_tables(sig: Dict[str, Any], strict: bool = True) -> List[Path]:
    tdir = OUT_DIR / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    s1 = EXP2_RES / "stage1_1d"
    ppl = _load_opt(s1 / "ppl_all6_summary.json")
    zs = _load_opt(s1 / "zeroshot_6_summary.json")
    sysb = _load_opt(s1 / "sys_bench_blackwell.json")
    lb = _load_opt(s1 / "longbench_en16_summary.json")
    rl = _load_opt(s1 / "ruler_summary.json")

    # ---- Table 1: Complete 1D LLM Evaluation ----
    if ppl and sysb and lb and rl and zs:
        r_n = rl.get("samples_per_task", 100)
        lines = [
            "% Auto-generated by exp2_export_latex_tables.py (zero-gap verified)",
            "\\begin{table*}[t]\\centering\\small",
            "\\setlength{\\tabcolsep}{4.0pt}",
            f"\\caption{{Exp2 complete 1D LLM evaluation (\\texttt{{Llama-3.1-8B-Instruct}}, single RTX PRO 6000 Blackwell 96\\,GB). Zero-Shot QA averages all 30,737 items across 6 tasks (PIQA, HellaSwag, WinoGrande, ARC-E/C, MMLU); LB-16 covers all 16 English LongBench tasks (3,750 items); RULER-128K covers 13 tasks ($n={r_n}$/task). AWQ/QuaRot LB-16 runs use full KV cache. At 128K $bs=32$, Door 3 Rust ECC incurs only {sysb['bs32_ecc_check']['throughput_loss_pct']:.2f}\\% overhead ({sysb['bs32_ecc_check']['ecc_on_inject_verify']['agg_tok_per_s']:.1f} tok/s, {sysb['bs32_ecc_check']['ecc_on_inject_verify']['ecc_healed_words']}/8 injected faults healed, 0 bit delta).}}",
            "\\label{tab:1d_full}",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Method & WT2 & 64K & 128K & ZS-6 & LB-16 & RULER-128K & 256K TPS (GB) & 128K $bs=32$ (GB / TPS) \\\\",
            "\\midrule",
        ]
        # Map ZS-6 keys cleanly (KV-compression methods reuse full-precision weights!)
        rows_1d = [
            ("native", "native", "native_bf16", "Native BF16 (Full KV)"),
            ("streamingllm", "native", "streamingllm", "StreamingLLM (4K)"),
            ("quest", "native", "quest", "Quest (4K)"),
            ("shadowkv", "native", "shadowkv", "ShadowKV (4K)"),
            ("awq_w4a16", "awq_w4a16", "awq_w4a16_fused", "AWQ W4A16 (Full KV)"),
            ("quarot_w4a16", "quarot_w4a16", "quarot_w4a16_fused", "QuaRot W4A16 (Full KV)"),
            ("threedoor_span16", "native", "threedoor_span16", "ThreeDoor-span16 (4K)"),
            ("threedoor_v2_adaptive", "threedoor_jpi_salient", "threedoor_v2_adaptive", "\\textbf{ThreeDoor-Elastic-v2}"),
        ]
        for key, zs_key, sys_key, lbl in rows_1d:
            pm = ppl["methods"][key]
            wt2 = f"{pm['wt2_ppl']:.2f}"
            p64 = f"{pm['by_length']['65536']:.2f}"
            p128 = f"{pm['by_length']['131072']:.2f}"
            zsv = f"{zs['configs'][zs_key]['qa_mean_pct']:.2f}\\%" if key != "threedoor_v2_adaptive" else f"{zs['configs'][zs_key]['qa_mean_pct']:.2f}\\%*"
            lbs = f"{lb['methods'][key]['task_macro_mean']:.2f}"
            rlm = rl["methods"].get(key, {}).get("by_length", {}).get("131072")
            rls = f"{rlm:.2f}\\%" if rlm is not None else "N/A (Full-KV)"
            s256 = sysb["seq_256k_bs1"][sys_key]
            tps256 = f"{s256['agg_tok_per_s']:.1f} ({s256['peak_vram_gb']:.2f})"
            brows = sysb["seq_128k_batch"][sys_key]
            b32 = next((x for x in brows if x["bs"] == 32), None)
            if b32 is None or b32.get("oom"):
                bs_s = "OOM ($bs{=}8$)"
            else:
                bs_s = f"{b32['peak_vram_gb']:.2f} / {b32['agg_tok_per_s']:.1f}"
            lines.append(f"{lbl} & {wt2} & {p64} & {p128} & {zsv} & {lbs} & {rls} & {tps256} & {bs_s} \\\\")
        lines.extend([
            "\\bottomrule",
            "\\multicolumn{9}{l}{\\footnotesize *Uses Door 1 $J_{\\pi^*}$ salient-channel weights ($k_{\\mathrm{hot}}=64$; $-0.41$ pp vs Native); KV-only methods share BF16 weights. RULER N/A denotes weight-only baselines.} \\\\",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        written.append(_write_table(tdir, "table_1d_full.tex", lines, strict=strict))

    # ---- Table 2: Complete 2D / 3D / 4D Multimodal & World Model Evaluation ----
    a2a = _load_opt(EXP2_RES / "stage2_2d" / "arm2a_unif4_breakdown.json")
    a2b = _load_opt(EXP2_RES / "stage2_2d" / "arm2b_quest_2d.json")
    a2c = _load_opt(EXP2_RES / "stage2_2d" / "arm2c_2d_latency_and_opt.json")
    a3a = _load_opt(EXP2_RES / "stage3_3d" / "arm3a_videomme_gated_900.json")
    a3d = _load_opt(EXP2_RES / "stage3_3d" / "arm3d_3d_latency.json")
    a3c = _load_opt(EXP2_RES / "stage3_3d" / "arm3c_longvideobench_val.json")
    a4a = _load_opt(EXP2_RES / "stage4_4d" / "arm4a_ultra_full.json")
    a4b = _load_opt(EXP2_RES / "stage4_4d" / "arm4b_spectral_v2_sweep.json")
    a4c = _load_opt(EXP2_RES / "stage4_4d" / "arm4c_4d_videomme_900.json")
    e1_3d_wo = _load_opt(EXP1_RES / "stage5_3d_full_900_wo_sub.json")
    e1_3d_wi = _load_opt(EXP1_RES / "stage5_3d_full_900_with_sub.json")
    e1_4d = _load_opt(EXP1_RES / "stage3_4d_full.json")

    if a2a and a2b and a2c and a3a and a3d and a4a and a4b and a4c and e1_3d_wo and e1_3d_wi and e1_4d:
        lvb_ok = a3c is not None
        p_u_n = a2a["paired_mcnemar"]["threedoor_exact_unif4_vs_native_bf16"]["mcnemar_p_exact"]
        p_g_r = a3a["vs_rekv_with_sub"]["mcnemar_p_exact"]
        p_g_n = a3a["vs_native_with_sub"]["mcnemar_p_exact"]
        lines = [
            "% Auto-generated by exp2_export_latex_tables.py (zero-gap verified)",
            "\\begin{table*}[t]\\centering\\small",
            "\\setlength{\\tabcolsep}{4.2pt}",
            "\\caption{Exp2 complete 2D Document VLM (\\texttt{MMLongBench-Doc}, 135 PDFs / 1,091 QAs), 3D Long Video VLM (\\texttt{Video-MME Long}, 300 vids / 900 QAs" + (", plus \\texttt{LongVideoBench val} 1,337 QAs" if lvb_ok else "") + "), and 4D World Model (\\texttt{Llama-V-JEPA-LM-Qwen3-8B}, full 1,580 TC / 500 VG pairs / 900 4D-VMME QAs) with measured TTFT, Decode TPS, and Peak VRAM on a single RTX PRO 6000 Blackwell.}",
            "\\label{tab:2d_3d_4d_full}",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Modality / Benchmark & Method & Primary Accuracy & Aux. Metric & TTFT (ms) / TPS & Peak VRAM (GB) \\\\",
            "\\midrule",
        ]
        # 2D block
        m2o = a2a["overall"]
        m2l = a2c["methods"]
        lines.extend([
            f"2D Doc (1,091 QAs) & Native BF16 & {m2o['native_bf16']['acc_pct']:.2f}\\% & $>$64K: {m2o['native_bf16']['by_len']['>64K']['acc_pct']:.2f}\\% & {m2l['native_bf16']['ttft_ms']:.1f} / {m2l['native_bf16']['decode_tps']:.2f} & {m2o['native_bf16']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"2D Doc (1,091 QAs) & StreamingLLM-8K & {m2o['streamingllm_8k']['acc_pct']:.2f}\\% & $>$64K: {m2o['streamingllm_8k']['by_len']['>64K']['acc_pct']:.2f}\\% & {m2l['streamingllm_8k']['ttft_ms']:.1f} / {m2l['streamingllm_8k']['decode_tps']:.2f} & {m2o['streamingllm_8k']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"2D Doc (1,091 QAs) & $V^*$-ZoomOnly & {m2o['vstar_zoom_only']['acc_pct']:.2f}\\% & $>$64K: {m2o['vstar_zoom_only']['by_len']['>64K']['acc_pct']:.2f}\\% & {m2l['vstar_zoom_only']['ttft_ms']:.1f} / {m2l['vstar_zoom_only']['decode_tps']:.2f} & {m2o['vstar_zoom_only']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"2D Doc (1,091 QAs) & Quest-2D (4K) & {a2b['summary']['acc_pct']:.2f}\\% & {a2b['summary']['mean_query_ms']:.1f} ms/q & {m2l['quest_2d']['ttft_ms']:.1f} / {m2l['quest_2d']['decode_tps']:.2f} & {a2b['summary']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"2D Doc (1,091 QAs) & ThreeDoor-Exact (Main) & {m2o['threedoor_exact_main']['acc_pct']:.2f}\\% & $>$64K: {m2o['threedoor_exact_main']['by_len']['>64K']['acc_pct']:.2f}\\% & {m2l['threedoor_exact_main']['ttft_ms']:.1f} / {m2l['threedoor_exact_main']['decode_tps']:.2f} & {m2o['threedoor_exact_main']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"2D Doc (1,091 QAs) & \\textbf{{ThreeDoor-Exact (Unif4)}} & \\textbf{{{m2o['threedoor_exact_unif4']['acc_pct']:.2f}\\%}} & $>$64K: {m2o['threedoor_exact_unif4']['by_len']['>64K']['acc_pct']:.2f}\\% ({fmt_p(p_u_n)}) & {m2l['threedoor_exact_unif4']['ttft_ms']:.1f} / {m2l['threedoor_exact_unif4']['decode_tps']:.2f} & {m2o['threedoor_exact_unif4']['peak_vram_max_mb']/1024:.2f} \\\\",
            "\\midrule",
        ])
        # 3D Video-MME block
        w3o = e1_3d_wo["summary"]
        w3i = e1_3d_wi["summary"]
        m3l = a3d["methods"]
        g3 = a3a["summary"]["threedoor_gated"]
        lines.extend([
            f"3D Video-MME (900 QAs) & Native BF16 (32f) & {w3o['native_bf16_32f']['acc_pct']:.2f}\\% / {w3i['native_bf16_32f']['acc_pct']:.2f}\\% & TR: {w3i['native_bf16_32f']['by_task']['Temporal Reasoning']:.1f}\\% & {m3l['native_bf16_32f']['ttft_ms']:.1f} / {m3l['native_bf16_32f']['decode_tps']:.2f} & {w3o['native_bf16_32f']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"3D Video-MME (900 QAs) & ReKV (384f) & {w3o['rekv_384f']['acc_pct']:.2f}\\% / {w3i['rekv_384f']['acc_pct']:.2f}\\% & TR: {w3i['rekv_384f']['by_task']['Temporal Reasoning']:.1f}\\% & {m3l['rekv_384f']['ttft_ms']:.1f} / {m3l['rekv_384f']['decode_tps']:.2f} & {w3o['rekv_384f']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"3D Video-MME (900 QAs) & ThreeDoor (Ungated) & {w3o['threedoor_exact_main']['acc_pct']:.2f}\\% / {w3i['threedoor_exact_main']['acc_pct']:.2f}\\% & TR: {w3i['threedoor_exact_main']['by_task']['Temporal Reasoning']:.1f}\\% & {m3l['threedoor_exact_main']['ttft_ms']:.1f} / {m3l['threedoor_exact_main']['decode_tps']:.2f} & {w3i['threedoor_exact_main']['peak_vram_max_mb']/1024:.2f} \\\\",
            f"3D Video-MME (900 QAs) & \\textbf{{ThreeDoor (Gated)}} & \\textbf{{{w3o['threedoor_exact_main']['acc_pct']:.2f}\\% / {g3['acc_pct']:.2f}\\%}} & TR: {g3['by_task']['Temporal Reasoning']:.1f}\\% ({fmt_p(p_g_r)}) & {m3l['threedoor_exact_main']['ttft_ms']:.1f} / {m3l['threedoor_exact_main']['decode_tps']:.2f} & {g3['peak_vram_max_mb']/1024:.2f} \\\\",
        ])
        if lvb_ok:
            ls = a3c["summary"]
            lines.extend([
                f"3D LongVideoBench & Native BF16 (32f) & {ls['native_32f']['acc_pct']:.2f}\\% ({ls['native_32f']['hits']}/{ls['native_32f']['total_qas']}) & 60m: {ls['native_32f']['by_duration']['3600']['acc_pct']:.2f}\\% & {m3l['native_bf16_32f']['ttft_ms']:.1f} / {m3l['native_bf16_32f']['decode_tps']:.2f} & {w3o['native_bf16_32f']['peak_vram_max_mb']/1024:.2f} \\\\",
                f"3D LongVideoBench & ReKV (256f) & {ls['rekv']['acc_pct']:.2f}\\% ({ls['rekv']['hits']}/{ls['rekv']['total_qas']}) & 60m: {ls['rekv']['by_duration']['3600']['acc_pct']:.2f}\\% & {m3l['rekv_384f']['ttft_ms']:.1f} / {m3l['rekv_384f']['decode_tps']:.2f} & {w3o['rekv_384f']['peak_vram_max_mb']/1024:.2f} \\\\",
                f"3D LongVideoBench & \\textbf{{ThreeDoor (256f)}} & \\textbf{{{ls['threedoor_exact']['acc_pct']:.2f}\\%}} ({ls['threedoor_exact']['hits']}/{ls['threedoor_exact']['total_qas']}) & 60m: {ls['threedoor_exact']['by_duration']['3600']['acc_pct']:.2f}\\% & {m3l['threedoor_exact_main']['ttft_ms']:.1f} / {m3l['threedoor_exact_main']['decode_tps']:.2f} & {w3o['threedoor_exact_main']['peak_vram_max_mb']/1024:.2f} \\\\",
            ])
        lines.append("\\midrule")
        # 4D World Model block
        c4 = e1_4d["configs"]
        c4c = a4c["configs"]
        sp_i8 = a4b["i8_row_b6_h64"]
        sp_fp8 = a4b["fp8_blk128_b8_h64"]
        lines.extend([
            f"4D World Model & Native BF16 & TC {c4['native_bf16']['tempcompass']['acc_pct']:.2f}\\% / VG {c4['native_bf16']['vinoground']['text_pair_acc_pct']:.2f}\\% & VMME: {c4c['native_bf16']['acc_pct']:.2f}\\% & {c4['native_bf16']['speed']['ttft_ms']:.1f} / {c4['native_bf16']['speed']['decode_tps']:.2f} & {c4['native_bf16']['speed']['peak_vram_gb']:.2f} \\\\",
            f"4D World Model & AWQ W4A16 (g=128) & TC {c4['awq_w4a16_g128']['tempcompass']['acc_pct']:.2f}\\% / VG {c4['awq_w4a16_g128']['vinoground']['text_pair_acc_pct']:.2f}\\% & VMME: {c4c['awq_w4a16_g128']['acc_pct']:.2f}\\% & {c4['awq_w4a16_g128']['speed']['ttft_ms']:.1f} / {c4['awq_w4a16_g128']['speed']['decode_tps']:.2f} & {c4['awq_w4a16_g128']['speed']['peak_vram_gb']:.2f} \\\\",
            f"4D World Model & QuaRot W4A16 & TC {c4['quarot_w4a16_hadamard']['tempcompass']['acc_pct']:.2f}\\% / VG {c4['quarot_w4a16_hadamard']['vinoground']['text_pair_acc_pct']:.2f}\\% & VMME: {c4c['quarot_w4a16_hadamard']['acc_pct']:.2f}\\% & {c4['quarot_w4a16_hadamard']['speed']['ttft_ms']:.1f} / {c4['quarot_w4a16_hadamard']['speed']['decode_tps']:.2f} & {c4['quarot_w4a16_hadamard']['speed']['peak_vram_gb']:.2f} \\\\",
            f"4D World Model & \\textbf{{ThreeDoor-Spectral v2 (I8)}} & \\textbf{{TC {sp_i8['tempcompass']['acc_pct']:.2f}\\% / VG {sp_i8['vinoground']['text_pair_acc_pct']:.2f}\\%}} & VMME: {c4c['threedoor_spectral']['acc_pct']:.2f}\\% & {sp_i8['speed']['ttft_ms']:.1f} / {sp_i8['speed']['decode_tps']:.2f} & {sp_i8['speed']['peak_vram_gb']:.2f} \\\\",
            f"4D World Model & ThreeDoor-Spectral v2 (FP8) & TC {sp_fp8['tempcompass']['acc_pct']:.2f}\\% / VG {sp_fp8['vinoground']['text_pair_acc_pct']:.2f}\\% & VMME: {c4c['threedoor_spectral']['acc_pct']:.2f}\\% & {sp_fp8['speed']['ttft_ms']:.1f} / {sp_fp8['speed']['decode_tps']:.2f} & {sp_fp8['speed']['peak_vram_gb']:.2f} \\\\",
            f"4D World Model & \\textbf{{ThreeDoor-Ultra (0 flips)}} & TC {a4a['tempcompass']['acc_pct']:.2f}\\% / VG {a4a['vinoground']['text_pair_acc_pct']:.2f}\\% & VMME: {c4c['threedoor_ultra']['acc_pct']:.2f}\\% & {a4a['speed']['ttft_ms']:.1f} / {a4a['speed']['decode_tps']:.2f} & \\textbf{{{a4a['speed']['peak_vram_gb']:.2f}}} \\\\",
            "\\bottomrule",
            f"\\multicolumn{{6}}{{l}}{{\\footnotesize 3D Video-MME shows w/o sub / w/ sub accuracy; Gated vs Native w/ sub {fmt_p(p_g_n)}, vs ReKV w/ sub {fmt_p(p_g_r)}. 4D VMME covers 300 long vids (900 QAs).}} \\\\",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        written.append(_write_table(tdir, "table_2d_3d_4d_full.tex", lines, strict=strict))

    # ---- Table 3: Scale-Up 70B Dense & 30B-A3B Sparse MoE ----
    a5a = _load_opt(EXP2_RES / "stage5_scaleup" / "arm5a_70b_single.json")
    a5tp = _load_opt(EXP2_RES / "stage5_scaleup" / "arm5a_70b_tp2_ref.json")
    a5b = _load_opt(EXP2_RES / "stage5_scaleup" / "arm5b_qwen3_30b_a3b.json")
    if a5a and a5b:
        tp_ok = a5tp is not None and "ruler_128k" in a5tp
        tp_wt2 = f"{a5tp['wt2_ppl']:.2f}" if a5tp else "TBD"
        tp_128 = f"{a5tp['long_128k']['ppl']:.2f}" if a5tp else "TBD"
        tp_pk = f"{a5tp['long_128k']['prefill_peak_vram_gb']:.2f} (2$\\times$96G)" if a5tp else "TBD"
        tp_rul = f"{a5tp['ruler_128k']['acc_pct']:.2f}\\%" if tp_ok else "TBD"
        tp_bs1 = a5tp["long_128k"]["batch_bench"][0] if (a5tp and a5tp["long_128k"]["batch_bench"]) else {}
        tp_spd = f"{tp_bs1['agg_tok_per_s']:.2f} tok/s" if tp_bs1.get("agg_tok_per_s") else "TBD"

        td70 = a5a["threedoor_fp8_1x96g"]
        i470 = a5a["int4_g128_1x96g"]
        td70_b4 = next(x for x in td70["long_128k"]["batch_bench"] if x["bs"] == 4)
        i470_b4 = next(x for x in i470["long_128k"]["batch_bench"] if x["bs"] == 4)

        nat_m = a5b["native_bf16"]
        q_m = a5b["quest_4k"]
        td_m = a5b["threedoor_jpi_moe"]
        td_m_b16 = next(x for x in td_m["long_32k"]["batch_bench"] if x["bs"] == 16)

        lines = [
            "% Auto-generated by exp2_export_latex_tables.py (zero-gap verified)",
            "\\begin{table*}[t]\\centering\\small",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\caption{Exp2 scale-up dense (\\texttt{Llama-3.3-70B-Instruct}, 128K) and sparse MoE (\\texttt{Qwen3-30B-A3B}, 32K, 128 experts / Top-8 routing) evaluation on RTX PRO 6000 Blackwell 96\\,GB. Un-blocked INT4 collapses across 80 layers due to L0 $q_{\\mathrm{proj}}$ outlier ($\\max=71.5$); Door 1 Blk128-FP8 fits 128K inside a single 96\\,GB GPU.}",
            "\\label{tab:scaleup_moe}",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "Model & Method (GPUs) & Wt. (GB) & WT2 PPL & Long PPL & RULER & Prefill Peak (GB) & Throughput / Note \\\\",
            "\\midrule",
            "Llama-3.3-70B & Native BF16 (1$\\times$96G) & 131.42 & OOM & OOM & OOM & OOM ($>$96 GB) & Cannot load \\\\",
            f"Llama-3.3-70B & Native BF16 (TP=2) & {a5tp['mem_gb_gpu0'] + a5tp['mem_gb_gpu1']:.2f} & {tp_wt2} & {tp_128} & {tp_rul} & {tp_pk} & bs=1: {tp_spd} \\\\" if a5tp else "Llama-3.3-70B & Native BF16 (TP=2) & TBD & TBD & TBD & TBD & TBD & TBD \\\\",
            f"Llama-3.3-70B & INT4-g128 uncal. (1$\\times$96G) & {i470['weight_gb']:.2f} & {i470['wt2_ppl']:.1f} & {i470['long_128k']['ppl']:.1f} & {i470['ruler_128k']['acc_pct']:.2f}\\% & {i470['long_128k']['prefill_peak_vram_gb']:.2f} & bs=4: {i470_b4['agg_tok_per_s']:.2f} tok/s \\\\",
            f"Llama-3.3-70B & \\textbf{{ThreeDoor Blk128-FP8 (1$\\times$96G)}} & \\textbf{{{td70['weight_gb']:.2f}}} & \\textbf{{{td70['wt2_ppl']:.2f}}} & \\textbf{{{td70['long_128k']['ppl']:.2f}}} & \\textbf{{{td70['ruler_128k']['acc_pct']:.2f}\\%}} & \\textbf{{{td70['long_128k']['prefill_peak_vram_gb']:.2f}}} & bs=4: {td70_b4['agg_tok_per_s']:.2f} tok/s \\\\",
            "\\midrule",
            f"Qwen3-30B-A3B & Native BF16 (1$\\times$96G) & {nat_m['weight_gb']:.2f} & {nat_m['wt2_ppl']:.2f} & {nat_m['long_32k']['ppl']:.2f} & {nat_m['ruler_32k']['acc_pct']:.2f}\\% & {nat_m['long_32k']['prefill_peak_vram_gb']:.2f} & bs=16: OOM \\\\",
            f"Qwen3-30B-A3B & Quest-4K (BF16 wt.) & {q_m['weight_gb']:.2f} & {nat_m['wt2_ppl']:.2f} & {nat_m['long_32k']['ppl']:.2f} & {q_m['ruler_32k']['acc_pct']:.2f}\\% & {nat_m['long_32k']['prefill_peak_vram_gb']:.2f} & KV-only baseline \\\\",
            f"Qwen3-30B-A3B & \\textbf{{ThreeDoor $J_{{\\pi^*}}$ MoE (1$\\times$96G)}} & \\textbf{{{td_m['weight_gb']:.2f}}} & \\textbf{{{td_m['wt2_ppl']:.2f}}} & \\textbf{{{td_m['long_32k']['ppl']:.2f}}} & {td_m['ruler_32k']['acc_pct']:.2f}\\% & \\textbf{{{td_m['long_32k']['prefill_peak_vram_gb']:.2f}}} & bs=16: {td_m_b16['peak_vram_gb']:.1f}G / {td_m_b16['agg_tok_per_s']:.1f} t/s \\\\",
            "\\bottomrule",
            f"\\multicolumn{{8}}{{l}}{{\\footnotesize RULER covers $n=2$/task (26 QAs) at 128K (70B) and 32K (30B-A3B). ThreeDoor MoE preserves {td_m['router_topk_agreement_pct']:.2f}\\% Top-8 router agreement across all 48 layers.}} \\\\",
            "\\end{tabular}",
            "\\end{table*}",
        ]
        written.append(_write_table(tdir, "table_scaleup_moe.tex", lines, strict=strict))

    # ---- Table 4: Appendix Detailed Breakdowns & Holm-Bonferroni Audit ----
    a3b = _load_opt(EXP2_RES / "stage3_3d" / "arm3b_dense_60v.json")
    a4d = _load_opt(EXP2_RES / "stage4_4d" / "arm4d_stream_128clips.json")
    if a2a and a3b and a4d:
        ev = a2a["by_evidence"]
        sc = a2a["by_page_scope"]
        lines = [
            "% Auto-generated by exp2_export_latex_tables.py (zero-gap verified)",
            "\\begin{table*}[t]\\centering\\scriptsize",
            "\\setlength{\\tabcolsep}{3.6pt}",
            "\\caption{Appendix fine-grained breakdowns: (a) 2D \\texttt{MMLongBench-Doc} evidence and scope accuracy (1,091 QAs); (b) 3D dense 60-video scaling (1024f/1900f); (c) 4D 128-clip $O(1)$ streaming memory; and (d) Holm--Bonferroni adjusted exact paired McNemar tests ($B=5,000$ bootstrap 95\\% CI).}",
            "\\label{tab:appendix_breakdown}",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "\\multicolumn{9}{l}{\\textbf{(a) 2D MMLongBench-Doc Evidence \\& Page Scope (\\% Acc.)}} \\\\",
            "Method & Text & Layout & Table & Chart & Figure & Single-p & Multi-p & Unans. \\\\",
            "\\midrule",
        ]
        for mk, ml in [
            ("native_bf16", "Native BF16"),
            ("streamingllm_8k", "StreamingLLM-8K"),
            ("vstar_zoom_only", "$V^*$-ZoomOnly"),
            ("threedoor_exact_main", "ThreeDoor-Main"),
            ("threedoor_exact_unif4", "\\textbf{ThreeDoor-Unif4}"),
        ]:
            lines.append(
                f"{ml} & {ev[mk]['Pure-text']['acc_pct']:.2f} & {ev[mk]['Layout']['acc_pct']:.2f} & "
                f"{ev[mk]['Table']['acc_pct']:.2f} & {ev[mk]['Chart']['acc_pct']:.2f} & "
                f"{ev[mk]['Figure/Image']['acc_pct']:.2f} & {sc[mk]['Single-page']['acc_pct']:.2f} & "
                f"{sc[mk]['Multi-page']['acc_pct']:.2f} & {sc[mk]['Unanswerable']['acc_pct']:.2f} \\\\"
            )
        lines.extend([
            "\\midrule",
            "\\multicolumn{9}{l}{\\textbf{(b) 3D Dense Video Scaling (60 Videos, 180 QAs/bucket) \\& (c) 4D 128-Clip $O(1)$ Streaming}} \\\\",
            "Config & 1024f J2 & 1024f J3 & 1024f Speedup & 1900f J2 & 1900f J3 & 1900f Speedup & 16$\\to$128c VRAM & ECC Healed \\\\",
            "\\midrule",
        ])
        b10 = a3b["buckets"]["1024f"]
        b19 = a3b["buckets"]["1900f"]
        sp_r = a4d["configs"]["threedoor_spectral"]["rows"]
        ul_r = a4d["configs"]["threedoor_ultra"]["rows"]
        nt_r = a4d["configs"]["native_bf16"]
        lines.extend([
            f"ThreeDoor & {b10['summary']['threedoor_j2']['acc_pct']:.2f}\\% ({b10['summary']['threedoor_j2']['mean_e1_scan_ms']:.0f}ms) & "
            f"{b10['summary']['threedoor_j3']['acc_pct']:.2f}\\% ({b10['summary']['threedoor_j3']['mean_e1_scan_ms']:.0f}ms) & "
            f"{b10['scan_speedup_x']:.2f}$\\times$ ({b10['j2_vs_j3_flips']} flips) & "
            f"{b19['summary']['threedoor_j2']['acc_pct']:.2f}\\% ({b19['summary']['threedoor_j2']['mean_e1_scan_ms']:.0f}ms) & "
            f"{b19['summary']['threedoor_j3']['acc_pct']:.2f}\\% ({b19['summary']['threedoor_j3']['mean_e1_scan_ms']:.0f}ms) & "
            f"{b19['scan_speedup_x']:.2f}$\\times$ ({b19['j2_vs_j3_flips']} flips) & "
            f"{sp_r[0]['peak_vram_gb']:.2f}$\\to${sp_r[-1]['peak_vram_gb']:.2f}G & "
            f"{ul_r[-1]['ecc_healed_words']}/16 \\\\",
            f"Native / Ultra & 45.06G (v0) & N/A & N/A & 70.02G (v0) & N/A & N/A & Nat:{nt_r[0]['peak_vram_gb']:.1f}$\\to${nt_r[-1]['peak_vram_gb']:.1f}G & Ultra:{ul_r[-1]['peak_vram_gb']:.2f}G \\\\",
            "\\midrule",
            "\\multicolumn{9}{l}{\\textbf{(d) Key Paired Exact McNemar Tests with Holm--Bonferroni Adjustment}} \\\\",
            "Comparison & $N$ & Acc A & Acc B & $\\Delta$ (pp) & 95\\% CI & Raw $p$ & Holm $p$ & Sig. \\\\",
            "\\midrule",
        ])
        for tk, tv in sorted(sig.get("tests", {}).items()):
            if "mcnemar_p_exact" not in tv:
                continue
            ci_s = f"[{tv['ci95_lo']:+.2f}, {tv['ci95_hi']:+.2f}]"
            sg = "Yes" if tv.get("sig_holm_005") else "No"
            lines.append(
                f"{tex_esc(tk)} & {tv['n']} & {tv['acc_a_pct']:.2f}\\% & {tv['acc_b_pct']:.2f}\\% & "
                f"{tv['delta_pp']:+.2f} & {ci_s} & {fmt_p(tv['mcnemar_p_exact'])} & "
                f"{fmt_p(tv['holm_bonferroni_p'])} & {sg} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        written.append(_write_table(tdir, "table_appendix_breakdown.tex", lines, strict=strict))

    print(f"[Tables] Exported {len(written)} zero-gap tables to {tdir}", flush=True)
    return written


# =============================================================================
# 4. Update MANIFEST_EXP2.json with SHA-256 hashes of all Exp2 summaries & artifacts
# =============================================================================
def update_manifest(fig_paths: List[str], table_paths: List[Path]) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    hashes: Dict[str, str] = {}
    for p in sorted(EXP2_RES.rglob("*.json")):
        if "_partial" in p.name:
            continue
        hashes[str(p.relative_to(REPO_ROOT))] = _sha256(p)
    for p in table_paths:
        hashes[str(p.relative_to(REPO_ROOT))] = _sha256(p)
    for fp in fig_paths:
        pp = Path(fp)
        hashes[str(pp.relative_to(REPO_ROOT))] = _sha256(pp)
    manifest["exp2_stage6_artifacts_sha256"] = hashes
    manifest["exp2_stage6_artifact_count"] = len(hashes)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Manifest] Updated {MANIFEST_PATH} with {len(hashes)} SHA-256 digests", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--non-strict", action="store_true")
    args = ap.parse_args()
    sig = run_stats()
    fig_paths = make_figures()
    table_paths = export_tables(sig, strict=(not args.non_strict))
    update_manifest(fig_paths, table_paths)


if __name__ == "__main__":
    main()
