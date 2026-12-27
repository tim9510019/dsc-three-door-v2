"""Section 7 Report & Figure Generator v2 (Zero-Tail Extrapolation & Symmetry Law).

Generates:
  1. results/supernova/figures_zero_tail/figS1_multihop_extrap_and_h50.png
  2. results/supernova/figures_zero_tail/figS2_analogy_transfer_and_ood_ece.png
  3. results/supernova/figures_zero_tail/figS3_longtail_pruning_cost_curve.png
  4. results/supernova/figures_zero_tail/figS4_symmetry_law_ablation_matrix.png
  5. results/supernova/zero_tail/master_zero_tail_results.json
  6. results/supernova/SUPERNOVA_ZERO_TAIL_SYMMETRY_REPORT.md
"""
from __future__ import annotations

import json
import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {"arm0": "#1f77b4", "arm1": "#d62728", "arm2": "#2ca02c", "dtp": "#9467bd"}


def _load(p: str):
    return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None


def _load_jsonl(p: str) -> List[dict]:
    if not os.path.exists(p):
        return []
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def plot_s1(d: dict, out_path: str) -> None:
    if not d:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.8))
    hops = [2, 4, 6, 8, 12, 16]
    s1_10 = d.get("s1_10m", {})
    for k, lbl, c, ls in [
        ("arm0_10m", "Arm 0 Llama-10M", COLORS["arm0"], "--"),
        ("arm1_10m", "Arm 1 Supernova-10M", COLORS["arm1"], "-"),
        ("arm2_10m_adj", "Arm 2 Adjoint-10M", COLORS["arm2"], "-"),
        ("arm2_10m_dtp_seg", "Arm 2 DTP-Seg-10M", COLORS["dtp"], "-."),
    ]:
        if k in s1_10:
            ys = [s1_10[k]["s1a_hops"][str(h)]["acc_pct"] for h in hops]
            ax1.plot(hops, ys, marker="o", linewidth=2.1, color=c, linestyle=ls, label=lbl)
    ax1.axvline(2, color="black", linestyle=":", linewidth=1.2, label="Max Train Hop (2)")
    ax1.set_title("S1: Zero-Tail Multi-Hop Rollout (10M, P_train>=4 = 0)")
    ax1.set_xlabel("Test Hop Depth")
    ax1.set_ylabel("Closed-Loop Chain Accuracy (%)")
    ax1.set_ylim(-3, 106); ax1.legend(fontsize=7.5)

    s1_50 = d.get("s1_50m_gonogo", {})
    for k, lbl, c, ls in [
        ("arm0_50m", "Arm 0 Llama-50M", COLORS["arm0"], "--"),
        ("arm1_50m", "Arm 1 Supernova-50M", COLORS["arm1"], "-"),
        ("arm2_50m_adj", "Arm 2 Adjoint-50M", COLORS["arm2"], "-"),
    ]:
        if k in s1_50:
            ys = [s1_50[k]["s1a_hops"][str(h)]["acc_pct"] for h in hops]
            ax2.plot(hops, ys, marker="o", linewidth=2.1, color=c, linestyle=ls, label=lbl)
    ax2.axvline(2, color="black", linestyle=":", linewidth=1.2)
    ax2.set_title("S1: Zero-Tail Multi-Hop Rollout (50M Go/No-Go)")
    ax2.set_xlabel("Test Hop Depth"); ax2.set_ylim(-3, 106); ax2.legend(fontsize=8)

    labels, h50s, cols = [], [], []
    for dct, pfx in [(s1_10, "10M "), (s1_50, "50M ")]:
        for k in dct:
            labels.append(pfx + k.replace("_10m", "").replace("_50m", ""))
            h50s.append(dct[k]["h50_hops"])
            cols.append(COLORS["arm0"] if "arm0" in k else (COLORS["arm1"] if "arm1" in k else COLORS["arm2"]))
    ax3.bar(np.arange(len(labels)), h50s, color=cols)
    ax3.set_xticks(np.arange(len(labels))); ax3.set_xticklabels(labels, rotation=25, fontsize=7.5)
    ax3.set_ylabel("Hop Half-Life H_50 (hops)")
    ax3.set_title("S1: Hop Half-Life (Max Depth @ >=50% Acc)")
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


def plot_s2(d: dict, out_path: str) -> None:
    if not d:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))
    s2 = d.get("s2_10m", {})
    keys = list(s2.keys())
    x = np.arange(len(keys))
    ax1.bar(x - 0.25, [s2[k]["acc_A_2to4_pct"] for k in keys], width=0.24, label="Domain A (2-4h)", color="#1f77b4")
    ax1.bar(x, [s2[k]["acc_B_2to4_pct"] for k in keys], width=0.24, label="Domain B (2-4h, 0 comp!)", color="#2ca02c")
    ax1.bar(x + 0.25, [s2[k]["acc_B_6to8_pct"] for k in keys], width=0.24, label="Domain B (6-8h, 0 comp+tail!)", color="#d62728")
    ax1.set_xticks(x); ax1.set_xticklabels(keys, fontsize=9)
    ax1.set_ylabel("Closed-Loop Accuracy (%)"); ax1.set_ylim(0, 112)
    ax1.set_title("S2: Structural Analogy Transfer (Domain A -> Domain B)")
    ax1.legend(fontsize=7.5)

    s1_10 = d.get("s1_10m", {})
    k1 = list(s1_10.keys())
    xx = np.arange(len(k1))
    ax2.bar(xx - 0.18, [s1_10[k]["s1a_ood_ece"]["ood_auroc"] for k in k1], width=0.34, label="OOD AUROC (higher better)", color="#2ca02c")
    ax2.bar(xx + 0.18, [s1_10[k]["s1a_ood_ece"]["ood_ece"] for k in k1], width=0.34, label="OOD ECE (lower better)", color="#ff7f0e")
    ax2.set_xticks(xx); ax2.set_xticklabels(k1, rotation=15, fontsize=8)
    ax2.set_ylim(0, 1.12); ax2.set_title("S1 OOD (50/50 Balanced): Derivable 8-Hop vs Unknown")
    ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


def plot_s3(s3: dict, out_path: str) -> None:
    if not s3:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))
    lad = s3.get("ladder_10m_proportional", [])
    for arm, lbl, c in [("arm0", "Arm 0 Llama-10M", COLORS["arm0"]), ("arm1", "Arm 1 Supernova-10M", COLORS["arm1"]), ("arm2", "Arm 2 Adjoint-10M", COLORS["arm2"])]:
        rows = sorted([r for r in lad if r["arm"] == arm], key=lambda r: r["prune_pct"])
        if not rows:
            continue
        ps = [r["prune_pct"] for r in rows]
        ax1.plot(ps, [r["full_test_bpb"] for r in rows], marker="o", linewidth=2.0, color=c, label=lbl)
        ax2.plot(ps, [r["tail_only_20pct_bpb"] for r in rows], marker="s", linewidth=2.0, color=c, label=lbl)
        ax3.plot(ps, [r["gpu_hours_total"] for r in rows], marker="^", linewidth=2.0, color=c, label=lbl)
    ax1.set_title("S3: Full Untouched Test BPB vs Tail Pruning")
    ax1.set_xlabel("Long-Tail Pruned from Train (%)"); ax1.set_ylabel("Full Test BPB (lower better)"); ax1.legend(fontsize=8)
    ax2.set_title("S3: Tail-Only 20% Test BPB vs Tail Pruning")
    ax2.set_xlabel("Long-Tail Pruned from Train (%)"); ax2.set_ylabel("Tail-20% Test BPB"); ax2.legend(fontsize=8)
    ax3.set_title("S3: Active Total GPU-Hours vs Tail Pruning")
    ax3.set_xlabel("Long-Tail Pruned from Train (%)"); ax3.set_ylabel("GPU-Hours (2x GPUs)"); ax3.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


def plot_s4(d: dict, out_path: str) -> None:
    if not d or "s4_symmetry_ablation" not in d:
        return
    da = d["s4_symmetry_ablation"]["delta_acc_sym"]
    keys = ["s4_no_sym_a_codec", "s4_no_sym_b_z2", "s4_no_sym_c_time", "s4_no_sym_d_orth"]
    labels = ["(a) Break\nP/P^T Codec", "(b) Break\nJ^2=1 Z2", "(c) Break\nTime Rev", "(d) Break\nButterfly O(d)"]
    mat = np.array([[da[k]["dAcc_S1_h4"], da[k]["dAcc_S1_h8"], da[k]["dAcc_S1_h12"], da[k]["dAcc_S2_B68"]] for k in keys])
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-30, vmax=100, aspect="auto")
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["S1 4-hop\nΔAcc_sym", "S1 8-hop\nΔAcc_sym", "S1 12-hop\nΔAcc_sym", "S2 B(6-8h)\nΔAcc_sym"])
    ax.set_yticks(range(4)); ax.set_yticklabels(labels)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:+.1f}%", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_title("S4: Symmetry Law Destructive Ablation (Intact - Broken, higher = more critical)")
    plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    fig_dir = "results/supernova/figures_zero_tail"
    os.makedirs(fig_dir, exist_ok=True)
    d124 = _load("results/supernova/zero_tail/s1_s2_s4_results.json") or {}
    d3 = _load("results/supernova/zero_tail/s3_longtail_results.json") or {}

    plot_s1(d124, os.path.join(fig_dir, "figS1_multihop_extrap_and_h50.png"))
    plot_s2(d124, os.path.join(fig_dir, "figS2_analogy_transfer_and_ood_ece.png"))
    plot_s3(d3, os.path.join(fig_dir, "figS3_longtail_pruning_cost_curve.png"))
    plot_s4(d124, os.path.join(fig_dir, "figS4_symmetry_law_ablation_matrix.png"))

    rows = []
    for lp in ("results/supernova/thermal_log.jsonl", "results/supernova/thermal_log_abc.jsonl"):
        rows.extend(_load_jsonl(lp))
    t0s, t1s = [], []
    for r in rows:
        gmap = {g["index"]: g for g in r.get("gpus", [])}
        if 0 in gmap: t0s.append(gmap[0]["temp_c"])
        if 1 in gmap: t1s.append(gmap[1]["temp_c"])
    thermal = {
        "samples": len(rows),
        "max_temp_gpu0_c": round(max(t0s), 1) if t0s else 0.0,
        "max_temp_gpu1_c": round(max(t1s), 1) if t1s else 0.0,
        "pause_events": sum(1 for r in rows if r.get("action") == "PAUSE"),
        "abort_events": sum(1 for r in rows if r.get("action") == "EMERGENCY_ABORT"),
        "strict_under_90c": (max(t0s, default=0) < 90.0 and max(t1s, default=0) < 90.0),
    }

    s1_50 = d124.get("s1_50m_gonogo", {})
    gate_s1_h8 = False
    if "arm0_50m" in s1_50 and "arm2_50m_adj" in s1_50:
        gate_s1_h8 = s1_50["arm2_50m_adj"]["s1a_hops"]["8"]["acc_pct"] > s1_50["arm0_50m"]["s1a_hops"]["8"]["acc_pct"]

    arm0_full_ref = _load("results/supernova/kpis/kpis_arm0_50m.json")
    arm0_ref_bpb = arm0_full_ref["dim1_language_generalization"]["test_bpb_overall"] if arm0_full_ref else 2.9148
    arm0_ref_sec = arm0_full_ref["training_summary"]["active_compute_sec"] if arm0_full_ref else 733.2
    p50_rows = {r["arm"]: r for r in d3.get("gonogo_50m_prune50", [])}
    gate_s3_cost = bool("arm2" in p50_rows and p50_rows["arm2"]["active_sec"] < arm0_ref_sec)
    gate_s3_bpb = bool("arm2" in p50_rows and p50_rows["arm2"]["full_test_bpb"] <= arm0_ref_bpb)
    gate_s3_data_arm1 = bool("arm1" in p50_rows and p50_rows["arm1"]["full_test_bpb"] <= arm0_ref_bpb)

    master = {
        "thermal_global": thermal,
        "s1_s2_s4": d124,
        "s3": d3,
        "gonogo_gate_verdict": {
            "s1_8hop_arm2_beats_arm0_50m": gate_s1_h8,
            "s3_prune50_arm1_bpb_leq_full_arm0": gate_s3_data_arm1,
            "s3_prune50_arm2_bpb_leq_full_arm0": gate_s3_bpb,
            "s3_prune50_arm2_cost_lt_full_arm0": gate_s3_cost,
            "full_paradox_broken": (gate_s1_h8 and gate_s3_bpb and gate_s3_cost),
        },
    }
    with open("results/supernova/zero_tail/master_zero_tail_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    lines: List[str] = []
    lines.append("# SUPERNOVA 第七節補充研究：零長尾外推、對稱律與長尾悖論突破驗證報告\n")
    lines.append(f"> **全域雙卡溫控總驗收**：樣本 `{thermal['samples']:,}` | GPU0 最高 `{thermal['max_temp_gpu0_c']}°C` | "
                 f"GPU1 最高 `{thermal['max_temp_gpu1_c']}°C` | 暫停 `{thermal['pause_events']}` | "
                 f"中止 `{thermal['abort_events']}` | **全程 <90°C：`{thermal['strict_under_90c']}`**\n")

    lines.append("## 一、S1：零長尾閉迴路因果外推（`P_train(hops ≥ 4) = 0`，零 teacher forcing）\n")
    for title, dct in [("### 0. S0 前置快篩（~450K 參數）", d124.get("s0_prescreen", {})), ("### 1. 10M 等參主實驗", d124.get("s1_10m", {})), ("### 2. 50M 晉級驗證", s1_50)]:
        if not dct:
            continue
        lines.append(title)
        lines.append("| 模型 | 參數量 | 2-hop | 4-hop | 6-hop | 8-hop | 12-hop | 16-hop | `H_50` | OOD AUROC | OOD ECE |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, v in dct.items():
            hh = v["s1a_hops"]; oo = v["s1a_ood_ece"]
            lines.append(f"| `{k}` | {v['n_params']:,} | {hh['2']['acc_pct']:.1f}% | **{hh['4']['acc_pct']:.1f}%** | "
                         f"{hh['6']['acc_pct']:.1f}% | **{hh['8']['acc_pct']:.1f}%** | {hh['12']['acc_pct']:.1f}% | "
                         f"{hh['16']['acc_pct']:.1f}% | `{v['h50_hops']}` | {oo['ood_auroc']:.4f} | {oo['ood_ece']:.4f} |")
        lines.append("")

    s2 = d124.get("s2_10m", {})
    if s2:
        lines.append("## 二、S2：結構同構「觸類旁通」遷移（Domain B 僅 3% 單步映射、0 複合範例）\n")
        lines.append("| 模型 | A (2–4h) | B (2–4h, 0 複合) | 遷移率 `B24/A` | B (6–8h, 0 複合+外推) | 外推遷移率 `B68/A` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for k, v in s2.items():
            lines.append(f"| `{k}` | {v['acc_A_2to4_pct']:.1f}% | **{v['acc_B_2to4_pct']:.1f}%** | `{v['analogy_transfer_ratio']:.3f}` | "
                         f"**{v['acc_B_6to8_pct']:.1f}%** | `{v['analogy_extrap_ratio_6to8']:.3f}` |")
        lines.append("")

    s4 = d124.get("s4_symmetry_ablation", {}).get("delta_acc_sym", {})
    if s4:
        lines.append("## 三、S4：「對稱律」破壞性消融（`ΔAcc_sym = 完整 - 破壞`）\n")
        lines.append("| 破壞對稱項 | S1 4-hop ΔAcc | S1 8-hop ΔAcc | S1 12-hop ΔAcc | S2 B(6–8h) ΔAcc |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for k, v in s4.items():
            lines.append(f"| `{k}` | `{v['dAcc_S1_h4']:+.1f}%` | `{v['dAcc_S1_h8']:+.1f}%` | `{v['dAcc_S1_h12']:+.1f}%` | `{v['dAcc_S2_B68']:+.1f}%` |")
        lines.append("")

    lad = d3.get("ladder_10m_proportional", [])
    if lad:
        lines.append("## 四、S3：真實五域長尾剔除階梯（全量未見 Test ＋ Tail-20% Test）\n")
        lines.append("| 模型 | 剔除% | 訓練量 (MB) | 全量 Test BPB | Tail-20% BPB | Active 秒數 | GPU-Hours | 峰值 VRAM (GB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in lad:
            lines.append(f"| `{r['arm']}` | {r['prune_pct']}% | {r['raw_bytes_seen']/1e6:.1f} | **{r['full_test_bpb']:.4f}** | "
                         f"{r['tail_only_20pct_bpb']:.4f} | {r['active_sec']:.1f} | {r['gpu_hours_total']:.4f} | {r['peak_vram_gb_per_gpu']:.2f} |")
        lines.append("")

    if p50_rows:
        lines.append(f"### 50M `prune_50` 晉級門禁對照（基準：全量 `arm0_50m` Test BPB = `{arm0_ref_bpb:.4f}`, Active = `{arm0_ref_sec:.1f}s`）")
        lines.append("| 模型 | 訓練量 | 全量 Test BPB | Tail-20% BPB | Active 秒數 | 峰值 VRAM (GB/GPU) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for arm, r in p50_rows.items():
            lines.append(f"| `{arm}_50m_prune50` | {r['raw_bytes_seen']/1e6:.1f} MB | **{r['full_test_bpb']:.4f}** | "
                         f"{r['tail_only_20pct_bpb']:.4f} | {r['active_sec']:.1f} | {r['peak_vram_gb_per_gpu']:.2f} |")
        lines.append("")

    gv = master["gonogo_gate_verdict"]
    lines.append("## 五、第七節晉級門禁誠實裁定（Go / No-Go Verdict）\n")
    lines.append(f"- S1 8-hop 外推 `Arm 2-50M > Arm 0-50M`：**`{gv['s1_8hop_arm2_beats_arm0_50m']}`**")
    lines.append(f"- S3 砍 50% 長尾數據 `Arm 1-50M Test BPB ≤ 全量 Arm 0-50M`：**`{gv['s3_prune50_arm1_bpb_leq_full_arm0']}`**")
    lines.append(f"- S3 砍 50% 長尾數據 `Arm 2-50M Test BPB ≤ 全量 Arm 0-50M`：**`{gv['s3_prune50_arm2_bpb_leq_full_arm0']}`**")
    lines.append(f"- S3 砍 50% 長尾數據 `Arm 2-50M 牆上訓練時間 < 全量 Arm 0-50M`：**`{gv['s3_prune50_arm2_cost_lt_full_arm0']}`**")
    lines.append(f"- **完全破解長尾預訓練悖論（三項同時滿足）**：**`{gv['full_paradox_broken']}`**\n")

    lines.append("## 六、視覺化圖表索引")
    for fn in sorted(os.listdir(fig_dir)):
        if fn.endswith(".png"):
            lines.append(f"- [{fn}](file://{os.path.abspath(os.path.join(fig_dir, fn))})")

    out_md = "results/supernova/SUPERNOVA_ZERO_TAIL_SYMMETRY_REPORT.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[PASS] Generated {out_md} + 4 figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
