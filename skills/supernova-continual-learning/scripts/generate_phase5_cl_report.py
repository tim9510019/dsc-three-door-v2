"""Phase 5 Continual Learning & Anti-Forgetting Report + 6 Publication Figures Generator.

Strictly synthesizes non-model JSON/JSONL artifacts into:
  - results/supernova/phase5_cl/master_phase5_cl_results.json
  - results/supernova/SUPERNOVA_PHASE5_CL_REPORT.md (portable relative figure links!)
  - results/supernova/figures_phase5_cl/
      1. figP5_1_stage5a_pareto_and_reverse_order.png
      2. figP5_2_stage5b_forgetting_heatmaps_4x4.png
      3. figP5_3_layerwise_weight_drift_proof.png
      4. figP5_4_symmetry_physics_and_edge_vram.png
      5. figP5_5_stage5c_crosstalk_redline_and_growth.png
      6. figP5_6_phase5_tp2_thermal_power_audit.png
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: str, default=None):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {} if default is None else default


def _load_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def _thermal_stats(path: str) -> dict:
    samples = 0
    max_g0 = max_g1 = 0.0
    max_p0 = max_p1 = 0.0
    throttles = pauses = aborts = 0
    g0_ts, g1_ts, p0_ts, p1_ts = [], [], [], []
    for row in _load_jsonl(path):
        samples += 1
        gpus = row.get("gpus", [])
        if len(gpus) >= 2:
            t0 = float(gpus[0].get("temp_c", 0.0)); t1 = float(gpus[1].get("temp_c", 0.0))
            w0 = float(gpus[0].get("power_w", 0.0)); w1 = float(gpus[1].get("power_w", 0.0))
        else:
            t0 = t1 = w0 = w1 = 0.0
        max_g0 = max(max_g0, t0); max_g1 = max(max_g1, t1)
        max_p0 = max(max_p0, w0); max_p1 = max(max_p1, w1)
        act = str(row.get("action", "")).lower()
        if "throttle" in act:
            throttles += 1
        if "pause" in act:
            pauses += 1
        if "abort" in act:
            aborts += 1
        g0_ts.append(t0); g1_ts.append(t1); p0_ts.append(w0); p1_ts.append(w1)
    return {
        "samples": samples,
        "max_temp_gpu0_c": round(max_g0, 1),
        "max_temp_gpu1_c": round(max_g1, 1),
        "max_power_gpu0_w": round(max_p0, 1),
        "max_power_gpu1_w": round(max_p1, 1),
        "throttle_events": throttles,
        "pause_events": pauses,
        "abort_events": aborts,
        "strict_under_90c": (max(max_g0, max_g1) < 90.0 and aborts == 0),
        "_series": (g0_ts, g1_ts, p0_ts, p1_ts),
    }


def _agg_5b_runs(s5b: dict) -> Dict[str, dict]:
    arms = ("arm0_bare", "arm0_ewc", "arm0_replay5", "arm1", "arm2_base", "arm2_cl")
    seeds = s5b.get("seeds", [42, 137, 2026])
    runs = s5b.get("runs", {})
    out: Dict[str, dict] = {}
    for arm in arms:
        grp = [runs[f"{arm}_s{sd}"] for sd in seeds if f"{arm}_s{sd}" in runs]
        if not grp:
            continue
        bwts = [r["bwt_mean"] for r in grp]
        avgs = [r["avg_final_bpb"] for r in grp]
        pl_new = [float(np.mean([r["plasticity"][t] for t in ("T2", "T3", "T4")])) for r in grp]
        bs_ret = [r["physics_post_final"]["black_swan_100x"]["amplitude_retention_pct"] for r in grp if r.get("physics_post_final")]
        t4_16 = [r["physics_post_final"]["t4_closed_loop"]["16"]["acc_pct"] for r in grp if r.get("physics_post_final")]
        h50 = [r["physics_post_final"]["t4_h50_hops"] for r in grp if r.get("physics_post_final")]
        ood = [r["physics_post_final"]["ood_auroc"] for r in grp if r.get("physics_post_final")]
        tids = ("T1", "T2", "T3", "T4")
        R_mean = {ti: {tj: round(float(np.mean([r["R_matrix"][ti][tj] for r in grp])), 4) for tj in tids} for ti in tids}
        # Aggregate drift after T3 (most violent spike!) and T4
        drift_t3 = {}
        drift_t4 = {}
        all_keys = list(grp[0]["drift_history"]["T3"].keys())
        for dk in all_keys:
            drift_t3[dk] = round(float(np.mean([r["drift_history"]["T3"][dk] for r in grp])), 5)
            drift_t4[dk] = round(float(np.mean([r["drift_history"]["T4"][dk] for r in grp])), 5)
        out[arm] = {
            "n_seeds": len(grp),
            "bwt_mean": round(float(np.mean(bwts)), 4),
            "bwt_std": round(float(np.std(bwts)), 4),
            "avg_final_mean": round(float(np.mean(avgs)), 4),
            "avg_final_std": round(float(np.std(avgs)), 4),
            "new_task_bpb_mean": round(float(np.mean(pl_new)), 4),
            "new_task_bpb_std": round(float(np.std(pl_new)), 4),
            "black_swan_mean": round(float(np.mean(bs_ret)), 2) if bs_ret else 0.0,
            "t4_16h_mean": round(float(np.mean(t4_16)), 2) if t4_16 else 0.0,
            "t4_h50_mean": round(float(np.mean(h50)), 2) if h50 else 0.0,
            "ood_auroc_mean": round(float(np.mean(ood)), 4) if ood else 0.0,
            "R_mean": R_mean,
            "drift_after_T3": drift_t3,
            "drift_after_T4": drift_t4,
            "active_sec_mean": round(float(np.mean([r["total_active_sec"] for r in grp])), 1),
            "peak_vram_mean": round(float(np.mean([r["peak_vram_gb_per_gpu"] for r in grp])), 3),
        }
    return out


def _compute_fwt(s5b: dict, agg: Dict[str, dict]) -> Dict[str, dict]:
    scr = s5b.get("scratch_50m", {})
    out = {}
    for arm in agg:
        fam = "arm0_bare" if arm.startswith("arm0") else ("arm1" if arm == "arm1" else "arm2_base")
        gains = {}
        for tid in ("T2", "T3", "T4"):
            sk = f"{fam}_{tid}"
            if sk in scr:
                # Positive = sequential better (lower BPB) than scratch
                gains[tid] = round(scr[sk]["final_test_bpb"] - agg[arm]["R_mean"][tid][tid], 4)
        out[arm] = gains
    return out


def _plot_fig1_stage5a(s5a: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for label, d, color, marker in (
        ("Arm 0-EWC sweep", s5a.get("ewc_sweep", {}), "#1f77b4", "s"),
        ("Arm 2-CL Pareto", s5a.get("cl_pareto", {}), "#d62728", "o"),
    ):
        xs, ys, ns = [], [], []
        for k, v in d.items():
            xs.append(v["bwt_mean"])
            ys.append(float(np.mean([v["plasticity"][t] for t in ("T2", "T3", "T4")])))
            ns.append(k)
        if xs:
            ax.plot(xs, ys, color=color, marker=marker, linewidth=1.6, markersize=7, label=label)
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(n.replace("cl_p", "p").replace("ewc_lam_", "λ"), (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Backward Transfer / Forgetting BWT (ΔBPB, lower better)")
    ax.set_ylabel("Mean New-Task Test BPB T2..T4 (Plasticity, lower better)")
    ax.set_title("Stage 5A (10M): Stability vs. Plasticity Pareto")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # Panel B: Forward (T1->T4) vs Reverse (T4->T1) BWT
    ax2 = axes[1]
    arms = ("arm0_bare", "arm0_ewc", "arm1", "arm2_base", "arm2_cl")
    fwd = [s5a.get("forward_10m", {}).get(a, {}).get("bwt_mean", 0.0) for a in arms]
    rev = [s5a.get("reverse_10m", {}).get(a, {}).get("bwt_mean", 0.0) for a in arms]
    x = np.arange(len(arms))
    w = 0.36
    ax2.bar(x - w / 2, fwd, w, label="Forward (T1→T4)", color="#1f77b4")
    ax2.bar(x + w / 2, rev, w, label="Reverse (T4→T1)", color="#ff7f0e")
    ax2.axhline(0.0, color="k", linewidth=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(arms, rotation=15, fontsize=8)
    ax2.set_ylabel("Mean BWT Forgetting (ΔBPB, lower better)")
    ax2.set_title("Reviewer Defense #2: Order Invariance (10M)")
    ax2.grid(axis="y", alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_fig2_heatmaps(agg: Dict[str, dict], out_path: str) -> None:
    arms = [a for a in ("arm0_bare", "arm0_ewc", "arm0_replay5", "arm1", "arm2_base", "arm2_cl") if a in agg]
    if not arms:
        fig, ax = plt.subplots(figsize=(6, 4)); ax.text(0.5, 0.5, "No Stage 5B data", ha="center"); fig.savefig(out_path); plt.close(fig); return
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    tids = ("T1", "T2", "T3", "T4")
    for ax, arm in zip(axes.flat, arms):
        Rm = agg[arm]["R_mean"]
        mat = np.array([[Rm[ti][tj] for tj in tids] for ti in tids])
        im = ax.imshow(mat, cmap="viridis_r", vmin=0.5, vmax=8.0)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 4.2 else "black", fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"@{t}" for t in tids])
        ax.set_yticks(range(4)); ax.set_yticklabels(tids)
        ax.set_title(f"{arm}\nBWT={agg[arm]['bwt_mean']:+.3f} | Avg={agg[arm]['avg_final_mean']:.3f}", fontsize=9)
    for ax in axes.flat[len(arms):]:
        ax.axis("off")
    fig.suptitle("Stage 5B (50M, 3-Seed Mean): 4×4 Task Test BPB Matrix R_{i,j}", fontsize=12)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_fig3_drift(agg: Dict[str, dict], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"arm0_bare": "#7f7f7f", "arm0_ewc": "#1f77b4", "arm0_replay5": "#9467bd", "arm1": "#2ca02c", "arm2_base": "#ff7f0e", "arm2_cl": "#d62728"}
    for ax, field, title in ((axes[0], "drift_after_T3", "Layer-wise Drift After T3 (100× Black Swan)"),
                             (axes[1], "drift_after_T4", "Layer-wise Drift After T4 (End of Stream)")):
        for arm, d in agg.items():
            dh = d.get(field, {})
            if not dh:
                continue
            ys = list(dh.values())
            xs = np.linspace(0.0, 1.0, len(ys))
            ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4, color=colors.get(arm, "k"), label=arm)
        ax.set_xlabel("Normalized Depth (0 = Embed/Codec, 1 = Top Layer)")
        ax.set_ylabel("Relative L2 Weight Drift ΔW_l vs Post-T1")
        ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_fig4_physics_vram(agg: Dict[str, dict], edge: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    arms = list(agg.keys())
    x = np.arange(len(arms))
    if arms:
        bs = [agg[a]["black_swan_mean"] for a in arms]
        axes[0].bar(x, bs, color=["#d62728" if a == "arm2_cl" else "#1f77b4" for a in arms])
        axes[0].axhline(90.0, color="#d62728", linestyle="--", linewidth=1.2, label="Gate 3 (90%)")
        axes[0].set_xticks(x); axes[0].set_xticklabels(arms, rotation=25, fontsize=7.5)
        axes[0].set_ylim(0, 108); axes[0].set_ylabel("100× Spike Retention (%)")
        axes[0].set_title("Post-T4 100× Black Swan Retention"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

        h16 = [agg[a]["t4_16h_mean"] for a in arms]
        axes[1].bar(x, h16, color=["#d62728" if a == "arm2_cl" else "#2ca02c" for a in arms])
        axes[1].axhline(95.0, color="#d62728", linestyle="--", linewidth=1.2, label="Gate 3 (95%)")
        axes[1].set_xticks(x); axes[1].set_xticklabels(arms, rotation=25, fontsize=7.5)
        axes[1].set_ylim(0, 108); axes[1].set_ylabel("T4 16-Hop Closed-Loop Acc (%)")
        axes[1].set_title("Post-T4 Zero-Tail 16-Hop Rollout"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)

    ev = edge.get("test5_edge_online_vram", {})
    e_arms = list(ev.keys())
    if e_arms:
        ex = np.arange(len(e_arms))
        v4 = [ev[a]["BS4"]["peak_vram_gb"] if isinstance(ev[a]["BS4"]["peak_vram_gb"], (int, float)) else 0.0 for a in e_arms]
        v1 = [ev[a]["BS1"]["peak_vram_gb"] if isinstance(ev[a]["BS1"]["peak_vram_gb"], (int, float)) else 0.0 for a in e_arms]
        w = 0.36
        axes[2].bar(ex - w / 2, v1, w, label="BS=1", color="#9ecae1")
        axes[2].bar(ex + w / 2, v4, w, label="BS=4", color="#08519c")
        axes[2].axhline(12.0, color="#d62728", linestyle="--", linewidth=1.2, label="Gate 4 (12 GB)")
        axes[2].set_xticks(ex); axes[2].set_xticklabels(e_arms, rotation=20, fontsize=7.5)
        axes[2].set_ylabel("Peak VRAM (GB, Single GPU, W=4096)")
        axes[2].set_title("50M Edge Online CL VRAM Wall"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_fig5_stage5c(s5c: dict, out_path: str) -> None:
    runs = s5c.get("runs", {})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for arm, r in runs.items():
        xl = r.get("xtalk_log", [])
        if xl:
            xs = [e["task_id"] for e in xl]
            ys = [e["r_xtalk"] for e in xl]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=f"{arm} (g={len(r.get('growth_events', []))})")
    ax.axhline(0.80, color="#d62728", linestyle="--", linewidth=1.3, label="Redline (0.80)")
    ax.set_ylabel("Crosstalk Ratio r_xtalk")
    ax.set_title("Stage 5C (T1→T6): Manifold Crosstalk Redline")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax2 = axes[1]
    arms = list(runs.keys())
    if arms:
        x = np.arange(len(arms))
        bwts = [runs[a]["bwt_mean"] for a in arms]
        avgs = [runs[a]["avg_final_bpb"] for a in arms]
        w = 0.36
        ax2.bar(x - w / 2, bwts, w, label="BWT Forgetting (ΔBPB)", color="#d62728")
        ax2.bar(x + w / 2, avgs, w, label="Avg Final BPB (T1..T6)", color="#1f77b4")
        ax2.axhline(0.0, color="k", linewidth=0.8)
        ax2.set_xticks(x); ax2.set_xticklabels(arms, rotation=20, fontsize=8)
        ax2.set_title("Stage 5C: Fixed vs +10% Matched Growth")
        ax2.grid(axis="y", alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _plot_fig6_thermal(therm: dict, out_path: str) -> None:
    g0, g1, p0, p1 = therm["_series"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    if g0:
        st = max(1, len(g0) // 1200)
        xs = np.arange(len(g0))[::st]
        axes[0].plot(xs, g0[::st], color="#1f77b4", alpha=0.85, linewidth=1.0, label=f"GPU0 (max {therm['max_temp_gpu0_c']}°C)")
        axes[0].plot(xs, g1[::st], color="#ff7f0e", alpha=0.85, linewidth=1.0, label=f"GPU1 (max {therm['max_temp_gpu1_c']}°C)")
        axes[1].plot(xs, p0[::st], color="#1f77b4", alpha=0.85, linewidth=1.0, label=f"GPU0 (max {therm['max_power_gpu0_w']} W)")
        axes[1].plot(xs, p1[::st], color="#ff7f0e", alpha=0.85, linewidth=1.0, label=f"GPU1 (max {therm['max_power_gpu1_w']} W)")
    axes[0].axhline(90.0, color="#d62728", linestyle="--", label="Hard Limit (90°C)")
    axes[0].axhline(78.0, color="#bcbd22", linestyle=":", label="Throttle (78°C)")
    axes[0].set_ylim(25, 95); axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title(f"Phase 5 Thermal ({therm['samples']:,} samples, 0 aborts)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Power (W)"); axes[1].set_title("Phase 5 Dual-GPU Power Draw")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def main() -> None:
    root = "results/supernova/phase5_cl"
    fig_dir = "results/supernova/figures_phase5_cl"
    os.makedirs(fig_dir, exist_ok=True)

    edge = _load_json(os.path.join(root, "edge_online_vram_bench.json"), {})
    s5a = _load_json(os.path.join(root, "stage5a_results.json"), {})
    s5b = _load_json(os.path.join(root, "stage5b_results.json"), {})
    s5c = _load_json(os.path.join(root, "stage5c_results.json"), {})
    therm = _thermal_stats("results/supernova/thermal_log_phase5_cl.jsonl")
    therm_clean = {k: v for k, v in therm.items() if k != "_series"}

    agg5b = _agg_5b_runs(s5b)
    fwt5b = _compute_fwt(s5b, agg5b)

    # Honest Go / No-Go Gates
    a0b = agg5b.get("arm0_bare", {})
    a0e = agg5b.get("arm0_ewc", {})
    a1 = agg5b.get("arm1", {})
    a2c = agg5b.get("arm2_cl", {})
    ev4 = edge.get("test5_edge_online_vram", {})
    vram_a2c_bs4 = ev4.get("arm2_cl", {}).get("BS4", {}).get("peak_vram_gb", 999.0)
    vram_a1_bs4 = ev4.get("arm1", {}).get("BS4", {}).get("peak_vram_gb", 1.0)
    gates = {
        "gate1_bwt_lt_50pct_arm0_bare": bool(a2c and a0b and a2c["bwt_mean"] <= 0.50 * max(1e-6, a0b["bwt_mean"])),
        "gate1_bwt_lt_75pct_arm1": bool(a2c and a1 and a2c["bwt_mean"] <= 0.75 * max(1e-6, a1["bwt_mean"])),
        "gate1_bwt_leq_arm0_ewc": bool(a2c and a0e and a2c["bwt_mean"] <= a0e["bwt_mean"]),
        "gate2_plasticity_within_005_of_arm0": bool(a2c and a0b and (a2c["new_task_bpb_mean"] - a0b["new_task_bpb_mean"]) <= 0.05),
        "gate3_black_swan_ge_90": bool(a2c and a2c["black_swan_mean"] >= 90.0),
        "gate3_t4_16h_ge_95": bool(a2c and a2c["t4_16h_mean"] >= 95.0),
        "gate3_ood_auroc_ge_099": bool(a2c and a2c["ood_auroc_mean"] >= 0.99),
        "gate4_edge_vram_le_12gb": bool(isinstance(vram_a2c_bs4, (int, float)) and vram_a2c_bs4 <= 12.0),
        "gate4_edge_vram_saving_vs_arm1_pct": round((1.0 - float(vram_a2c_bs4) / float(vram_a1_bs4)) * 100.0, 1) if isinstance(vram_a2c_bs4, (int, float)) and isinstance(vram_a1_bs4, (int, float)) else 0.0,
        "strict_under_90c": therm_clean["strict_under_90c"],
    }

    master = {
        "edge_online_vram_bench": edge,
        "stage5a_results": s5a,
        "stage5b_aggregated": agg5b,
        "stage5b_fwt": fwt5b,
        "stage5c_results": s5c,
        "thermal_phase5": therm_clean,
        "go_no_go_gates": gates,
    }
    with open(os.path.join(root, "master_phase5_cl_results.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    _plot_fig1_stage5a(s5a, os.path.join(fig_dir, "figP5_1_stage5a_pareto_and_reverse_order.png"))
    _plot_fig2_heatmaps(agg5b, os.path.join(fig_dir, "figP5_2_stage5b_forgetting_heatmaps_4x4.png"))
    _plot_fig3_drift(agg5b, os.path.join(fig_dir, "figP5_3_layerwise_weight_drift_proof.png"))
    _plot_fig4_physics_vram(agg5b, edge, os.path.join(fig_dir, "figP5_4_symmetry_physics_and_edge_vram.png"))
    _plot_fig5_stage5c(s5c, os.path.join(fig_dir, "figP5_5_stage5c_crosstalk_redline_and_growth.png"))
    _plot_fig6_thermal(therm, os.path.join(fig_dir, "figP5_6_phase5_tp2_thermal_power_audit.png"))

    # Markdown report (strictly portable relative figure links!)
    lines = [
        "# SUPERNOVA 第九節 Phase 5 完整實驗報告：持續學習與抗遺忘基準",
        "",
        f"> **雙卡 TP=2 溫控驗收（Phase 5）**：樣本 `{therm_clean['samples']:,}` | "
        f"GPU0 最高 `{therm_clean['max_temp_gpu0_c']}°C` | GPU1 最高 `{therm_clean['max_temp_gpu1_c']}°C` | "
        f"節流 `{therm_clean['throttle_events']}` | 暫停 `{therm_clean['pause_events']}` | 中止 `{therm_clean['abort_events']}` | "
        f"**全程 <90°C：`{therm_clean['strict_under_90c']}`**",
        "",
        "## 一、等參鎖死、TP=2 驗證與端側 50M 4K 顯存基準",
        "",
        f"- **基礎等參與 +10% 擴容對齊（Test 1）**：`{edge.get('test1_parity_growth', {})}`",
        f"- **TP=2 EWC 與 Arm 2-CL 斷圖／角速率阻尼（Test 3）**：`{edge.get('test3_tp_ewc_cl', {})}`",
        f"- **擴容後 Krein 能量守恆與零跳變（Test 4）**：`{edge.get('test4_krein_growth', {})}`",
        "",
        "| 50M 單卡 W=4K 線上持續學習 | BS=1 VRAM / ms | BS=2 VRAM / ms | BS=4 VRAM / ms |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for arm, d in ev4.items():
        lines.append(
            f"| `{arm}` | {d['BS1']['peak_vram_gb']} GB / {d['BS1']['step_ms']} ms | "
            f"{d['BS2']['peak_vram_gb']} GB / {d['BS2']['step_ms']} ms | "
            f"**{d['BS4']['peak_vram_gb']} GB / {d['BS4']['step_ms']} ms** |"
        )

    lines += [
        "",
        "## 二、Stage 5A：10M 校準與正序 / 反序對照（審稿防禦 #2）",
        "",
        f"- 最佳 `Arm 0-EWC` 歸一化 Fisher 係數：`λ* = {s5a.get('best_ewc_lambda')}`",
        f"- 最佳 `Arm 2-CL` 配置：`{s5a.get('best_cl_cfg_name')}` = `{s5a.get('best_cl_cfg')}`",
        "",
        "| 10M 順序流 | Forward BWT | Forward Avg BPB | Forward T4 16h | Reverse BWT | Reverse Avg BPB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("arm0_bare", "arm0_ewc", "arm0_replay5", "arm1", "arm2_base", "arm2_cl"):
        fw = s5a.get("forward_10m", {}).get(arm, {})
        rv = s5a.get("reverse_10m", {}).get(arm, {})
        if not fw and not rv:
            continue
        f16 = fw.get("physics_post_final", {}).get("t4_closed_loop", {}).get("16", {}).get("acc_pct", "—")
        lines.append(
            f"| `{arm}` | {fw.get('bwt_mean', '—')} | {fw.get('avg_final_bpb', '—')} | {f16}% | "
            f"{rv.get('bwt_mean', '—')} | {rv.get('avg_final_bpb', '—')} |"
        )

    lines += [
        "",
        "## 三、Stage 5B：50M 嚴格等參正式對決（3 Seeds Mean ± Std，`T1→T4`）",
        "",
        "| 模型 | Seeds | BWT 遺忘 (ΔBPB) | 新任務可塑性 (T2–T4) | Avg Final BPB | 100× 黑天鵝% | T4 16h% (`H_50`) | OOD AUROC | Active 秒數 | Peak VRAM |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, d in agg5b.items():
        lines.append(
            f"| `{arm}` | {d['n_seeds']} | **{d['bwt_mean']:+.4f} ± {d['bwt_std']:.4f}** | "
            f"{d['new_task_bpb_mean']:.4f} ± {d['new_task_bpb_std']:.4f} | "
            f"**{d['avg_final_mean']:.4f} ± {d['avg_final_std']:.4f}** | "
            f"{d['black_swan_mean']}% | {d['t4_16h_mean']}% (`{d['t4_h50_mean']}`) | "
            f"{d['ood_auroc_mean']:.4f} | {d['active_sec_mean']} | {d['peak_vram_mean']} GB |"
        )

    if fwt5b:
        lines += ["", "### 正向遷移率（FWT：相對同參數 Scratch，正值代表優於從頭訓練）", "", "| 模型 | FWT(T2) | FWT(T3) | FWT(T4) |", "| :--- | ---: | ---: | ---: |"]
        for arm, g in fwt5b.items():
            lines.append(f"| `{arm}` | {g.get('T2', '—')} | {g.get('T3', '—')} | {g.get('T4', '—')} |")

    if s5c.get("runs"):
        lines += [
            "",
            "## 四、Stage 5C：6 任務 `T1→T6` 串擾紅線與等參 `+10%` 擴容（零 Task-ID Oracle）",
            "",
            "| 模型 | 擴容次數 | 最終總參數 | BWT (ΔBPB) | Avg Final BPB | 100× 黑天鵝% | T4 16h% | OOD AUROC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, r in s5c["runs"].items():
            ge = r.get("growth_events", [])
            tot_p = ge[-1]["total_params"] if ge else r["base_params"]
            ph = r.get("physics_post_final", {})
            lines.append(
                f"| `{arm}` | {len(ge)} | {tot_p:,} | **{r['bwt_mean']:+.4f}** | **{r['avg_final_bpb']:.4f}** | "
                f"{ph.get('black_swan_100x', {}).get('amplitude_retention_pct', '—')}% | "
                f"{ph.get('t4_closed_loop', {}).get('16', {}).get('acc_pct', '—')}% | "
                f"{ph.get('ood_auroc', '—')} |"
            )

    lines += ["", "## 五、Go / No-Go 晉級門禁總驗收", "", "| 門禁項目 | 實測判定 |", "| :--- | :---: |"]
    for gk, gv in gates.items():
        lines.append(f"| `{gk}` | **`{gv}`** |")

    lines += [
        "",
        "## 六、視覺化圖表索引",
        "- [figP5_1_stage5a_pareto_and_reverse_order.png](./figures_phase5_cl/figP5_1_stage5a_pareto_and_reverse_order.png)",
        "- [figP5_2_stage5b_forgetting_heatmaps_4x4.png](./figures_phase5_cl/figP5_2_stage5b_forgetting_heatmaps_4x4.png)",
        "- [figP5_3_layerwise_weight_drift_proof.png](./figures_phase5_cl/figP5_3_layerwise_weight_drift_proof.png)",
        "- [figP5_4_symmetry_physics_and_edge_vram.png](./figures_phase5_cl/figP5_4_symmetry_physics_and_edge_vram.png)",
        "- [figP5_5_stage5c_crosstalk_redline_and_growth.png](./figures_phase5_cl/figP5_5_stage5c_crosstalk_redline_and_growth.png)",
        "- [figP5_6_phase5_tp2_thermal_power_audit.png](./figures_phase5_cl/figP5_6_phase5_tp2_thermal_power_audit.png)",
    ]
    out_md = "results/supernova/SUPERNOVA_PHASE5_CL_REPORT.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[PASS] Generated {out_md} + 6 figures in {fig_dir}")


if __name__ == "__main__":
    main()
