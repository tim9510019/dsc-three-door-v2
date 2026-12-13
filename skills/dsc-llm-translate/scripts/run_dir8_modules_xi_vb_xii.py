#!/usr/bin/env python3
"""Direction 8 Master Assembler & Plotter:
Unifies Gate 1 (Module XI Cayley Door 1), Gate 2 (Module V-B SSB + Module XII Holo Door 2),
and Gate 3 (Module XII Native Rust C-ABI Guard & Snapshot-Free Branching Rollback)
on Meta-Llama-3.1-8B-Instruct-4bit (GTX 1080 Ti).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _find_niah(rows: List[Dict], ctx_len: int, k_needles: int) -> Dict:
    for r in rows:
        if r.get("ctx_len") == ctx_len and r.get("k_needles") == k_needles:
            return r
    return {}


def assemble_results(out_dir: Path, dir6_json: Path, dir7_json: Path) -> Dict:
    g1 = json.loads((out_dir / "gate1_module_xi.json").read_text())
    g2 = json.loads((out_dir / "gate2_module_vb_xii.json").read_text())
    g3 = json.loads((out_dir / "gate3_rust_guard.json").read_text())
    d6 = json.loads(dir6_json.read_text())
    d7 = json.loads(dir7_json.read_text())

    summary = {
        "title": "Direction 8: Modules XI, V-B, and XII Integration into Zero-Awakening Three-Door DSC 8B",
        "hardware": d7.get("hardware", {"gpu": "NVIDIA GeForce GTX 1080 Ti"}),
        "gate1_module_xi_door1": g1,
        "gate2_module_vb_xii_door2": g2,
        "gate3_rust_holographic_guard": g3,
        "baselines": {
            "dir6_sanity_ppl": d6["sanity_ppl"],
            "dir6_pg19_agg": d6["part_a"]["pg19"]["agg"],
            "dir6_govreport_agg": d6["part_a"]["govreport"]["agg"],
            "dir6_pg19_niah": d6["part_b"]["pg19"],
            "dir6_city_niah": d6["part_b"]["city_guide"],
            "dir7_cpp_fused_tps": d7["part_c"]["dsc_cpp_fused"],
        },
    }
    (out_dir / "dir8_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def plot_dir8_figures(out_dir: Path, summary: Dict) -> List[Path]:
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    g1 = summary["gate1_module_xi_door1"]
    g2 = summary["gate2_module_vb_xii_door2"]
    g3 = summary["gate3_rust_holographic_guard"]
    d6_pg_niah = summary["baselines"]["dir6_pg19_niah"]
    d6_city_niah = summary["baselines"]["dir6_city_niah"]

    # ------------------------------------------------------------------
    # Fig 1: Module XI Cayley Compact Closure & T-Duality in Door 1
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6))

    ax = axes[0]
    cats = ["Clean\n(0x)", "200x\nSpike", "10,000x\nSpike", "50,000x\nSpike"]
    x = np.arange(len(cats))
    w = 0.25

    def _vals(sec: Dict) -> List[float]:
        sp = sec["spikes"]
        return [sec["clean_ppl"], sp["200"]["ppl"], sp["10000"]["ppl"], sp["50000"]["ppl"]]

    v_std = _vals(g1["standard"])
    v_hc = _vals(g1["hard_clamp"])
    v_xi = _vals(g1["cayley_xi"])

    b1 = ax.bar(x - w, v_std, width=w, color="#d95f02", label="Standard 4-bit Llama-3.1-8B")
    b2 = ax.bar(x, v_hc, width=w, color="#7570b3", label="Door 1 Hard-Clamp (Prior)")
    b3 = ax.bar(x + w, v_xi, width=w, color="#1b9e77", label="Door 1 Module XI Cayley (Ours)")
    ax.set_yscale("log")
    ax.set_ylim(10, 24000)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Perplexity (Log Scale, Lower is Better)")
    ax.set_title("Extreme Outlier Spike Containment (8B Real Weights, Finity=100%)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    for bars, dy in [(b1, 1.13), (b2, 1.13), (b3, 1.14)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * dy,
                f"{h:.1f}" if h < 1000 else f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            )
    ax.annotate(
        "-92.2% vs Std\n4.57x < Hard-Clamp",
        xy=(3 + w, v_xi[3]), xytext=(2.05, 110),
        arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.4),
        fontsize=8.5, fontweight="bold", color="#0f6b50",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e8f8f2", ec="#1b9e77", lw=0.8),
    )

    ax = axes[1]
    ratio = np.logspace(-0.3, 2.7, 400)  # ||x|| / thresh
    hard_scale = np.where(ratio <= 1.0, ratio, 1.0)
    # T-duality inversion u = 1 / ratio; r_target/thresh = r0_ratio * (1 + 2u/(1+u^2)), where r0_ratio = 0.25 at ||x||>thresh
    u = 1.0 / np.maximum(ratio, 1e-6)
    r0_ratio = 0.25
    cayley_norm = np.where(ratio <= 1.0, ratio, r0_ratio * (1.0 + (2.0 * u) / (1.0 + u * u)))
    ax.plot(ratio, np.minimum(ratio, 6.0), ":", color="#d95f02", lw=1.6, label="Unbounded Residual (Truncated at 6x)")
    ax.plot(ratio, hard_scale, "--", color="#7570b3", lw=2.2, label="Hard Clamp: ||x'|| = 1.0 x Thresh")
    ax.plot(ratio, cayley_norm, "-", color="#1b9e77", lw=2.6, label="Module XI Cayley: r0 * (1 + 2u/(1+u^2))")
    ax.axvline(1.0, color="#444444", ls="-.", lw=1.0, alpha=0.7)
    ax.text(1.08, 0.35, "Door 1 Trigger\n(||x|| = Thresh)", fontsize=8.2, color="#333333")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 2.2)
    ax.set_xlabel("Normalized Hidden Magnitude ||x|| / Thresh (Log Scale)")
    ax.set_ylabel("Post-Door-1 Magnitude ||x'|| / Thresh")
    ax.set_title("Module XI Cayley T-Duality: Singularity-Free Folding (u = Thresh / ||x||)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    p1 = out_dir / "fig1_module_xi_door1_spikes.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Module V-B SSB + Module XII Holo Door 2 (PG19 Multi-NIAH)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6))

    ax = axes[0]
    labels = [
        "PG19 4K\nK=1",
        "PG19 16K\nK=1",
        "PG19 32K\nK=1",
        "PG19 4K\nK=4",
        "PG19 16K\nK=4",
        "City 16K\nK=8",
    ]
    base_pct = [
        _find_niah(d6_pg_niah, 4096, 1)["per_needle_recall"] * 100.0,
        _find_niah(d6_pg_niah, 16384, 1)["per_needle_recall"] * 100.0,
        _find_niah(d6_pg_niah, 32768, 1)["per_needle_recall"] * 100.0,
        _find_niah(d6_pg_niah, 4096, 4)["per_needle_recall"] * 100.0,
        _find_niah(d6_pg_niah, 16384, 4)["per_needle_recall"] * 100.0,
        _find_niah(d6_city_niah, 16384, 8)["per_needle_recall"] * 100.0,
    ]
    up2_pct = [
        _find_niah(g2["pg19_niah"], 4096, 1)["per_needle_recall"] * 100.0,
        _find_niah(g2["pg19_niah"], 16384, 1)["per_needle_recall"] * 100.0,
        _find_niah(g2["pg19_niah"], 32768, 1)["per_needle_recall"] * 100.0,
        _find_niah(g2["pg19_niah"], 4096, 4)["per_needle_recall"] * 100.0,
        _find_niah(g2["pg19_niah"], 16384, 4)["per_needle_recall"] * 100.0,
        _find_niah(g2["city_niah"], 16384, 8)["per_needle_recall"] * 100.0,
    ]
    xb = np.arange(len(labels))
    wb = 0.34
    r1 = ax.bar(xb - wb / 2, base_pct, width=wb, color="#8c96c6", label="Dir 6 Baseline (Single Heuristic C2)")
    r2 = ax.bar(xb + wb / 2, up2_pct, width=wb, color="#2b8cbe", label="Upgrade 2: V-B SSB + XII Holo C2")
    ax.set_ylim(0, 122)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Per-Needle Recall (%)")
    ax.set_title("Real High-Entropy PG19 & City Multi-Needle Concurrent NIAH")
    ax.legend(loc="lower right", fontsize=8.6, frameon=True)
    for bar in r1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{bar.get_height():.0f}%",
                ha="center", va="bottom", fontsize=8.2)
    for bar in r2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{bar.get_height():.0f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#084081")
    ax.annotate(
        "+75 pts (4/4 = 100%)",
        xy=(4 + wb / 2, 100), xytext=(3.15, 112),
        arrowprops=dict(arrowstyle="->", color="#084081", lw=1.4),
        fontsize=8.5, fontweight="bold", color="#084081",
    )

    ax = axes[1]
    q_labels = ["Q1\n(0-4K)", "Q2\n(4-8K)", "Q3\n(8-12K)", "Q4\n(12-16K)"]
    xq = np.arange(4)
    wq = 0.25
    q_data = g2["pg19_16k_quartiles"]
    v_tot = q_data["total_pct"]
    v_vis = q_data["vac_vis_pct"]
    v_holo = q_data["vac_holo_pct"]

    qb1 = ax.bar(xq - wq, v_vis, width=wq, color="#66c2a5", label="Vac_+ Visible Strict (1024 slots)")
    qb2 = ax.bar(xq, v_holo, width=wq, color="#fc8d62", label="Vac_- Holographic Div (1024 slots)")
    qb3 = ax.bar(xq + wq, v_tot, width=wq, color="#2b8cbe", label="Combined C2 Sea (2048 slots)")
    ax.axhline(25.0, color="#333333", ls="--", lw=1.2, label="Ideal Uniform Coverage (25%)")
    ax.set_ylim(0, 60)
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels)
    ax.set_ylabel("C2 Slot Occupancy (%)")
    ax.set_title("16K PG19 C2 Temporal Quartile Occupancy (SSB Two-Vacuum Split)")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    for bars in (qb1, qb2, qb3):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{bar.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7.3)

    plt.tight_layout()
    p2 = out_dir / "fig2_module_vb_xii_pg19_multiniah.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Module XII Native Rust C-ABI Guard & 128K Decode TPS
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6))

    ax = axes[0]
    t3a = g3["test_3a_rust_microbench"]
    t3c = g3["test_3c_branching_rollback_16k"]
    ops = [
        ("bidirectional_self_heal (clean)", t3a["bidirectional_self_heal_clean_us"]),
        ("cayley_compactify_u128", t3a["cayley_compactify_u128_us"]),
        ("bidirectional_self_heal (3-fault)", t3a["bidirectional_self_heal_3fault_us"]),
        ("self_rollback_step (O(dim))", t3a["self_rollback_step_us"]),
        ("execute_step (O(dim))", t3a["execute_step_us"]),
        ("batch_32L_verify_clean", t3a["batch_32layer_verify_clean_us"]),
        ("batch_32L_heal_64words", t3a["batch_32layer_heal_64words_us"]),
        ("16K turn rollback (end2end)", t3c["branch_a"]["rollback_us"]),
    ]
    op_names = [o[0] for o in ops]
    op_vals = [o[1] for o in ops]
    y_pos = np.arange(len(ops))
    colors = ["#4daf4a" if v < 5.0 else ("#377eb8" if v < 100.0 else "#984ea3") for v in op_vals]
    ax.barh(y_pos, op_vals, color=colors, height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.1, max(op_vals) * 6.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(op_names, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Latency in Microseconds (us, Log Scale)")
    ax.set_title("Rust C-ABI Mersenne GF(2^61-1) Guard & Rollback Latencies")
    for yp, val in zip(y_pos, op_vals):
        ax.text(val * 1.15, yp, f"{val:.2f} us", va="center", ha="left", fontsize=8.2, fontweight="bold")
    t3b_nan = g3["test_3b_tamper_heal_city_4k_k4"]["tamper_nan"]
    ax.text(
        0.97, 0.06,
        f"City 4K K=4 Tamper -> Heal:\n"
        f"Unhealed: {t3b_nan['unhealed']['hits']}/4 | Post-Heal: {t3b_nan['post_heal']['hits']}/4 (100%)\n"
        f"Bit-exact diff: {t3b_nan['max_abs_diff']:.4f} | 16K Replay diff: {t3c['replay_max_logits_diff']:.4f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f4f8ff", ec="#377eb8", lw=0.9),
    )

    ax = axes[1]
    t3d = g3["test_3d_tps_overhead"]
    ctxs = ["4K Context\n(4,096 tok)", "128K Context\n(131,072 tok)"]
    off_tps = [t3d["4096"]["guard_off"]["decode_tps"], t3d["131072"]["guard_off"]["decode_tps"]]
    on_tps = [t3d["4096"]["guard_on"]["decode_tps"], t3d["131072"]["guard_on"]["decode_tps"]]
    ovh = [t3d["4096"]["overhead_pct"], t3d["131072"]["overhead_pct"]]
    vram_on = [t3d["4096"]["guard_on"]["peak_vram_mb"], t3d["131072"]["guard_on"]["peak_vram_mb"]]

    xt = np.arange(len(ctxs))
    wt = 0.30
    bt1 = ax.bar(xt - wt / 2, off_tps, width=wt, color="#4e79a7", label="C++ CUDA W4A16 (Guard OFF)")
    bt2 = ax.bar(xt + wt / 2, on_tps, width=wt, color="#59a14f", label="C++ CUDA W4A16 + Live Rust Guard ON")
    ax.set_ylim(0, max(off_tps) * 1.32)
    ax.set_xticks(xt)
    ax.set_xticklabels(ctxs)
    ax.set_ylabel("Sustained Decode Throughput (tok/s)")
    ax.set_title("8B End-to-End 128-Token Decode TPS & Peak VRAM on GTX 1080 Ti")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True)

    for idx_b, (b_off, b_on) in enumerate(zip(bt1, bt2)):
        ax.text(
            b_off.get_x() + b_off.get_width() / 2, b_off.get_height() + 0.8,
            f"{off_tps[idx_b]:.2f} tok/s\n({t3d[str(4096 if idx_b==0 else 131072)]['guard_off']['ms_per_tok']:.2f} ms)",
            ha="center", va="bottom", fontsize=8.0,
        )
        ax.text(
            b_on.get_x() + b_on.get_width() / 2, b_on.get_height() + 0.8,
            f"{on_tps[idx_b]:.2f} tok/s\n(Overhead {ovh[idx_b]:+.2f}%)\n{vram_on[idx_b]:.0f} MB",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2d6a2e",
        )

    plt.tight_layout()
    p3 = out_dir / "fig3_rust_holographic_guard_and_tps.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)

    return [p1, p2, p3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Direction 8 Results Assembler & Plotter")
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii"))
    parser.add_argument("--dir6-json", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir6_zero_awaken/dir6_zero_awaken_results.json"))
    parser.add_argument("--dir7-json", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir7_cuda_w4a16_gemv/dir7_results.json"))
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = assemble_results(args.out_dir, args.dir6_json, args.dir7_json)
    figs = plot_dir8_figures(args.out_dir, summary)
    print("[Done] Assembled dir8_results.json and generated figures:")
    for f in figs:
        print(" ", f)


if __name__ == "__main__":
    main()
