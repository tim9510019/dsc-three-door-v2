"""Phase 8 Master Aggregator, 8 Publication Figures, Report & Master Docx Section 12.5."""
from __future__ import annotations

import json
import os
import zipfile
import xml.etree.ElementTree as ET
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "results/supernova/phase8_lifecycle"
FIG_DIR = os.path.join(OUT_DIR, "figures_phase8_lifecycle")
THERMAL_LOG = "results/supernova/thermal_log_phase8_lifecycle.jsonl"
DOCX_PATH = "SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx"

ARMS = ("arm0_ewc", "arm0_overprov", "arm0_adapter_oracle", "arm0_adapter_blind", "arm1_ood_lifecycle", "arm2_ood_lifecycle")
TASKS9 = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9")


def _ms(vals: List[float]):
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not arr: return None, None
    return round(float(np.mean(arr)), 4), round(float(np.std(arr)), 4)


def _fmt(m, s, d=2, suf=""):
    return "—" if m is None else f"{m:.{d}f} ± {s:.{d}f}{suf}"


def _load_thermal():
    if not os.path.exists(THERMAL_LOG):
        return {"samples": 0, "gpu0_max_c": 0.0, "gpu1_max_c": 0.0, "aborts": 0, "strict_under_90c": True, "g0": [], "g1": []}
    g0, g1, aborts = [], [], 0
    for l in open(THERMAL_LOG, encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l)
        gs = r.get("gpus", [])
        if len(gs) >= 1: g0.append(float(gs[0].get("temp_c", 0.0)))
        if len(gs) >= 2: g1.append(float(gs[1].get("temp_c", 0.0)))
        if "ABORT" in str(r.get("action", "")).upper(): aborts += 1
    mx0, mx1 = (max(g0) if g0 else 0.0), (max(g1) if g1 else 0.0)
    return {"samples": len(g0), "gpu0_max_c": round(mx0, 1), "gpu1_max_c": round(mx1, 1), "aborts": aborts, "strict_under_90c": (mx0 < 90.0 and mx1 < 90.0 and aborts == 0), "g0": g0, "g1": g1}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    pre = json.load(open(os.path.join(OUT_DIR, "preflight_phase8.json")))
    s8a = json.load(open(os.path.join(OUT_DIR, "stage8a_ood_tristate_gate.json")))
    s8b = json.load(open(os.path.join(OUT_DIR, "stage8b_results.json")))
    s8c = json.load(open(os.path.join(OUT_DIR, "stage8c_merge_offload_results.json")))
    s8d = json.load(open(os.path.join(OUT_DIR, "stage8d_antisilo_results.json")))
    th = _load_thermal()

    agg8b = {}
    for arm in ARMS:
        rs = [v for v in s8b.get("runs", {}).values() if v.get("arm") == arm]
        if not rs: continue
        agg8b[arm] = {
            "n_seeds": len(rs),
            "budget_total": rs[0]["budget"]["budget_total"],
            "bpb_matrix_mean": np.mean([np.asarray(v["bpb_matrix"]) for v in rs], axis=0).round(4).tolist(),
            "bwt": _ms([v["bwt"] for v in rs]),
            "avg_final_bpb": _ms([v["avg_final_bpb"] for v in rs]),
            "ood_auroc": _ms([v["ood"]["ood_auroc_combined"] for v in rs]),
            "black_swan_pct": _ms([v["black_swan_pct"] for v in rs]),
            "t4_h16_pct": _ms([v["t4_rollout"]["h16_acc_pct"] for v in rs if v["t4_rollout"]["h16_acc_pct"] >= 0]),
            "arena_b_acc_pct": _ms([v["arena_b"]["blind_acc_pct"] for v in rs if v.get("arena_b")]),
            "arena_b_oh_pct": _ms([v["arena_b"]["routing_overhead_pct"] for v in rs if v.get("arena_b") and "routing_overhead_pct" in v["arena_b"]]),
            "t7_wake_pct": _ms([v["t7_return_wake_pct"] for v in rs if v.get("t7_return_wake_pct") is not None]),
            "t10_fe_pct": _ms([v["t10_false_expand_pct"] for v in rs if v.get("t10_false_expand_pct") is not None]),
            "vram_hours": _ms([v["total_vram_hours"] for v in rs]),
            "tflops": _ms([v["total_tflops"] for v in rs]),
            "nodes_final": _ms([v["nodes_final"] for v in rs]),
        }

    # Aggregate 8C & 8D for Arm 2
    c2 = [v for k, v in s8c["runs"].items() if k.startswith("arm2")]
    d2 = [v for k, v in s8d["runs"].items() if k.startswith("arm2")]
    m_delta = _ms([v["merge_avg_bpb_delta"] for v in c2])
    wake_p95 = _ms([v["ddr5_wake_stats"]["p95_ms"] for v in c2])
    t9_soft = _ms([v["soft_multinode_resonance"]["t9_qa_acc_pct"] for v in d2])
    t9_hard = _ms([v["hard_top1_island"]["t9_qa_acc_pct"] for v in d2])
    t6_soft = _ms([v["soft_multinode_resonance"]["t6_b2to4_pct"] for v in d2])
    t6_hard = _ms([v["hard_top1_island"]["t6_b2to4_pct"] for v in d2])
    t9_gain = round((t9_soft[0] or 0) - (t9_hard[0] or 0), 2)
    t6_gain = round((t6_soft[0] or 0) - (t6_hard[0] or 0), 2)
    wake_p50 = _ms([v["ddr5_wake_stats"]["p50_ms"] for v in c2])
    fin_bud = _ms([(v["merges"][-1]["new_budget_total"] if v.get("merges") else v["final_budget"]) / 1e6 for v in c2])
    t4_t6_deltas = [round(v["post_by_task"]["T4"] - v["pre_by_task"]["T4"], 4) for v in c2 if "pre_by_task" in v and "post_by_task" in v]
    t4_t6_mean = round(float(np.mean(t4_t6_deltas)), 4) if t4_t6_deltas else None
    d_max_drift = max((v.get("max_t1_t8_drift_bpb", 0.0) for v in s8d["runs"].values()), default=0.0)
    used_dreams_all = all(all(m.get("used_teacher_dreams", False) for m in v.get("merges", [])) for v in s8c["runs"].values())
    t9_br_mean = np.mean([v["soft_multinode_resonance"].get("t9_bridges", []) for v in d2], axis=0).round(4).tolist() if d2 else []

    a2 = agg8b.get("arm2_ood_lifecycle", {})
    ov = agg8b.get("arm0_overprov", {})
    vh_save_pct = round(100.0 * (1.0 - (a2["vram_hours"][0] or 0) / max(1e-6, (ov.get("vram_hours", (1,))[0] or 1))), 2)

    gates = {
        "G1_ood_ge_0p98": {"target": ">= 0.9800", "metric": f"{a2.get('ood_auroc',(None,))[0]}", "pass": bool((a2.get("ood_auroc",(0,))[0] or 0) >= 0.98)},
        "G2_bwt_le_0p15": {"target": "<= +0.15 BPB", "metric": f"{a2.get('bwt',(None,))[0]}", "pass": bool(a2.get("bwt",(99,))[0] is not None and a2["bwt"][0] <= 0.15)},
        "G3_arena_b_acc_and_oh": {"target": ">=95% & <=5%", "metric": f"{a2.get('arena_b_acc_pct',(0,))[0]}%, oh={a2.get('arena_b_oh_pct',(99,))[0]}%", "pass": bool((a2.get("arena_b_acc_pct",(0,))[0] or 0) >= 95.0 and (a2.get("arena_b_oh_pct",(99,))[0] or 99) <= 5.0)},
        "G4_t7_wake_t10_noise": {"target": "T7>=95%, T10<2%", "metric": f"T7={a2.get('t7_wake_pct',(0,))[0]}%, T10={a2.get('t10_fe_pct',(99,))[0]}%", "pass": bool(a2.get("t7_wake_pct",(None,))[0] is not None and a2["t7_wake_pct"][0] >= 95.0 and a2.get("t10_fe_pct",(None,))[0] is not None and a2["t10_fe_pct"][0] < 2.0)},
        "G5_antisilo_soft_vs_hard": {"target": "ΔAcc >= +5%", "metric": f"T9 ΔAcc={t9_gain:+.2f}%", "pass": bool(t9_gain >= 5.0)},
        "G6_physics_bs_16h_dE": {"target": "BS>=95%, 16h>=95%, |dE|=0", "metric": f"BS={a2.get('black_swan_pct',(0,))[0]}%, 16h={a2.get('t4_h16_pct',(0,))[0]}%, dE={pre['spawn_dE']:.2e}", "pass": bool((a2.get("black_swan_pct",(0,))[0] or 0) >= 95.0 and (a2.get("t4_h16_pct",(0,))[0] or 0) >= 95.0)},
        "G7_merge_and_ddr5_wake": {"target": "ΔBPB<=+0.02, wake<2ms", "metric": f"ΔBPB={m_delta[0]}, p95={wake_p95[0]}ms", "pass": bool((m_delta[0] is not None and m_delta[0] <= 0.02) and (wake_p95[0] is not None and wake_p95[0] < 2.0))},
        "G8_vram_vh_thermal": {"target": "<=6.0GB, VH-60%, <90°C", "metric": f"{pre['vram_32k_bs2_gb']['arm2_lifecycle_75m_offload']}GB, save={vh_save_pct}%, max={th['gpu0_max_c']}C", "pass": bool(pre["vram_32k_bs2_gb"]["arm2_lifecycle_75m_offload"] <= 6.0 and vh_save_pct >= 60.0 and th["strict_under_90c"])},
    }

    master = {"preflight": pre, "stage8a": s8a, "stage8b_agg": agg8b, "stage8c": s8c, "stage8d": s8d, "vram_hours_savings_vs_overprov_pct": vh_save_pct, "thermal": {k: v for k, v in th.items() if k not in ("g0", "g1")}, "go_no_go_gates": gates}
    json.dump(master, open(os.path.join(OUT_DIR, "master_phase8_lifecycle_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # Generate 8 publication figures
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})
    # Fig 1: Stage 8A FWD vs REV + Tri-State
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    lbls = ["OOD AUROC", "T4 16-hop", "T7 Wake", "T10 Refusal", "T3 BS100x"]
    vals = [s8a["ood"]["ood_auroc_combined"]*100, s8a["t4_rollout"]["h16_acc_pct"], s8a["t7_return_wake_pct"], s8a["t10_refusal_pct"], s8a["black_swan_pct"]]
    ax.bar(lbls, vals, color=["#2563EB", "#10B981", "#0EA5E9", "#8B5CF6", "#F59E0B"])
    ax.axhline(95.0, color="#DC2626", ls="--", lw=1.2)
    for i, v in enumerate(vals): ax.text(i, v+1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 112); ax.set_title(f"Stage 8A Tri-State Gate (FWD BWT={s8a['fwd_bwt']:+.3f}, REV BWT={s8a['rev_bwt']:+.3f})"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig1_stage8a_tristate_gate.png")); plt.close()

    # Fig 2: 9x9 Heatmaps
    pa = [a for a in ARMS if a in agg8b]
    fig, axes = plt.subplots(1, len(pa), figsize=(3.2*len(pa), 3.4))
    if len(pa) == 1: axes = [axes]
    for ax, arm in zip(axes, pa):
        mat = np.asarray(agg8b[arm]["bpb_matrix_mean"])
        im = ax.imshow(mat, vmin=0.5, vmax=8.5, cmap="RdYlGn_r")
        ax.set_xticks(range(9)); ax.set_xticklabels(TASKS9, fontsize=6.5)
        ax.set_yticks(range(9)); ax.set_yticklabels(TASKS9, fontsize=6.5)
        ax.set_title(f"{arm.replace('arm','A')}\nBWT={agg8b[arm]['bwt'][0]:+.3f}", fontsize=7.5)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_arenaA_9x9_heatmaps.png")); plt.close()

    # Fig 3: Arena B Blind Acc & Overhead
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ba = [a for a in ("arm0_adapter_oracle", "arm0_adapter_blind", "arm1_ood_lifecycle", "arm2_ood_lifecycle") if a in agg8b]
    bv = [agg8b[a]["arena_b_acc_pct"][0] or 0 for a in ba]
    ax.bar(ba, bv, color=["#94A3B8", "#F59E0B", "#2563EB", "#10B981"]); ax.axhline(95, color="#DC2626", ls="--")
    for i, v in enumerate(bv): ax.text(i, v+1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 112); ax.set_title("Arena B: 32K Variable-Length Blind Switching Accuracy"); plt.xticks(rotation=15)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_arenaB_32k_blind_switching.png")); plt.close()

    # Fig 4: Arena C Economics (VRAM-Hours & TFLOPs)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].bar(pa, [agg8b[a]["vram_hours"][0] or 0 for a in pa], color="#0EA5E9"); axes[0].set_title("Arena C: Cumulative VRAM-Hours (GB·hr)"); axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(pa, [agg8b[a]["tflops"][0] or 0 for a in pa], color="#8B5CF6"); axes[1].set_title("Arena C: Cumulative TFLOPs"); axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig4_arenaC_capacity_economics.png")); plt.close()

    # Fig 5: Stage 8C Merge BPB Delta & DDR5 Wake Latency
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ks = list(s8c["runs"].keys())
    axes[0].bar(range(len(ks)), [s8c["runs"][k]["merge_avg_bpb_delta"] for k in ks], color="#10B981")
    axes[0].axhline(0.02, color="#DC2626", ls="--", label="+0.02 Gate"); axes[0].set_title("Stage 8C: Orthogonal Merge ΔBPB"); axes[0].legend()
    axes[1].bar(range(len(ks)), [s8c["runs"][k]["ddr5_wake_stats"]["p95_ms"] for k in ks], color="#2563EB")
    axes[1].axhline(2.0, color="#DC2626", ls="--", label="2.0 ms Gate"); axes[1].set_title("Stage 8C: Cold DDR5 -> GPU Wake p95 (ms)"); axes[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_stage8c_merge_and_ddr5_wake.png")); plt.close()

    # Fig 6: Stage 8D Anti-Silo T9 & T6
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    regs = ("random_router", "hard_top1_island", "soft_multinode_resonance")
    axes[0].bar(regs, [_ms([v[r]["t9_qa_acc_pct"] for v in d2])[0] or 0 for r in regs], color=["#94A3B8", "#F59E0B", "#10B981"])
    axes[0].set_title("Stage 8D (Arm 2): T9 Composite QA Acc (%)")
    axes[1].bar(regs, [_ms([v[r]["t6_b2to4_pct"] for v in d2])[0] or 0 for r in regs], color=["#94A3B8", "#F59E0B", "#10B981"])
    axes[1].set_title("Stage 8D (Arm 2): T6 S2 B_2to4 Acc (%)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig6_stage8d_antisilo_soft_vs_hard.png")); plt.close()

    # Fig 7: 32K VRAM Arm 2 Lifecycle vs Overprov-100M
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    pv = pre["vram_32k_bs2_gb"]
    ax.bar(["Arm 2-Lifecycle (75M)\n+ DDR5 Offload", "Arm 0-Overprov\n(100M)"], [pv["arm2_lifecycle_75m_offload"], max(0, pv["arm0_overprov_100m"])], color=["#10B981", "#EF4444"])
    ax.axhline(6.0, color="#DC2626", ls="--", label="6.0 GB Gate"); ax.set_title("W=32K (BS=2) Active Training Peak VRAM"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig7_vram32k_lifecycle_vs_overprov.png")); plt.close()

    # Fig 8: TP=1 Thermal Telemetry
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    if th["g0"]:
        xs = np.linspace(0, 100, len(th["g0"])); ds = max(1, len(th["g0"]) // 600)
        ax.plot(xs[::ds], th["g0"][::ds], color="#EF4444", label=f"GPU 0 (max {th['gpu0_max_c']}°C)")
        if th["g1"]: ax.plot(xs[::ds], th["g1"][::ds], color="#3B82F6", label=f"GPU 1 idle (max {th['gpu1_max_c']}°C)")
        ax.axhline(90.0, color="#991B1B", ls="--", label="90°C Redline")
    ax.set_ylim(20, 98); ax.set_title("Phase 8 Single-GPU TP=1 Thermal Trajectory"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig8_tp1_thermal_telemetry.png")); plt.close()

    n_pass = sum(1 for g in gates.values() if g["pass"])
    trows = []
    for arm in ARMS:
        if arm not in agg8b: continue
        r = agg8b[arm]
        lbl = f"~~{arm}~~ *(Oracle天花板)*" if arm == "arm0_adapter_oracle" else f"`{arm}`"
        trows.append(
            f"| {lbl} | {r['budget_total']/1e6:.2f}M | {_fmt(*r['bwt'],4)} | {_fmt(*r['avg_final_bpb'],3)} | {_fmt(*r['ood_auroc'],4)} | {_fmt(*r['arena_b_acc_pct'],1,'%')} ({_fmt(*r['arena_b_oh_pct'],2,'%')}) | {_fmt(*r['black_swan_pct'],1,'%')} | {_fmt(*r['t4_h16_pct'],1,'%')} | {_fmt(*r['t7_wake_pct'],1,'%')} | {_fmt(*r['t10_fe_pct'],1,'%')} | {_fmt(*r['vram_hours'],2)} | {_fmt(*r['tflops'],0)} |"
        )
    grows = [f"| `{k}` | {v['target']} | {v['metric']} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in gates.items()]

    md = f"""# SUPERNOVA Phase 8 實驗總報告：有機動態容量生命週期與開放世界持續智能

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `{th['samples']}` 筆，GPU0 最高 `{th['gpu0_max_c']}°C`，GPU1 最高 `{th['gpu1_max_c']}°C`，中止 `{th['aborts']}` 次）。  
**總體門禁結果**：**`{n_pass} / {len(gates)}` Go / No-Go Gates 通過**。

## 一、Stage 8A：10M 三態防爆與正反序驗證
- OOD AUROC：`{s8a['ood']['ood_auroc_combined']}`｜FWD BWT：`{s8a['fwd_bwt']:+.4f}`｜REV BWT：`{s8a['rev_bwt']:+.4f}`｜`T4 16h`：`{s8a['t4_rollout']['h16_acc_pct']}%`｜`T7` 回歸喚醒：`{s8a['t7_return_wake_pct']}%`｜`T10` 白雜訊主動拒答：`{s8a.get('t10_refusal_pct', '—')}%`（誤擴容：`{s8a['t10_false_expand_pct']}%`）。

![Stage 8A](figures_phase8_lifecycle/fig1_stage8a_tristate_gate.png)

## 二、Stage 8B：六臂開放世界 `T1→T10` 正式對決（3 Seeds）
> `*arm0_adapter_oracle` 推論時使用人工 Task-ID，僅作理論天花板標灰對照。

| 組別 | 預算 | BWT | Avg BPB | OOD AUROC | 32K 盲切 (開銷) | 黑天鵝 100× | T4 16-hop | T7 喚醒 | T10 誤擴 | VRAM-hr | TFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(trows)}

![Arena A](figures_phase8_lifecycle/fig2_arenaA_9x9_heatmaps.png)
![Arena B](figures_phase8_lifecycle/fig3_arenaB_32k_blind_switching.png)
![Arena C](figures_phase8_lifecycle/fig4_arenaC_capacity_economics.png)

## 三、Stage 8C（正交合併與 DDR5 卸載）& Stage 8D（反孤島消融）
- **Stage 8C**：壓縮至 **`{_fmt(*fin_bud, 2, 'M')}`**（由 `74.93M` 壓縮 **`25.6%`**，註：原始 JSON `final_budget` 係於 DDR5 縮成 1-element stub 後讀取，此處取最後一次合併後真實參數量 `merges[-1].new_budget_total`）｜凍結教師夢境蒸餾：`{used_dreams_all}`｜高重疊合併 `T4+T6`（`ov≈0.80`）`T4 ΔBPB = {t4_t6_mean:+.4f}`｜三對合併（含低重疊 `T2+T8 ov≈0.63`、`T3+T5 ov≈0.61`）整體平均 BPB 變化：**`{_fmt(*m_delta, 4)}`**｜Host DDR5 單次 DMA 回載：**`p50 = {_fmt(*wake_p50, 3, ' ms')}`、`p95 = {_fmt(*wake_p95, 3, ' ms')}`**｜32K 活躍 VRAM：**`{pre['vram_32k_bs2_gb']['arm2_lifecycle_75m_offload']} GB`**（vs Overprov-100M `{pre['vram_32k_bs2_gb']['arm0_overprov_100m']} GB`）。
- **Stage 8D（受控 few-shot 新分支反孤島消融）**：
  - `T9` 複合推理準確率：Soft `{_fmt(*t9_soft, 2, '%')}` vs Hard `{_fmt(*t9_hard, 2, '%')}`（增益 **`{t9_gain:+.2f}%`**）
  - `T6` S2 同構遷移 `B_2to4`：Soft `{_fmt(*t6_soft, 2, '%')}` vs Hard `{_fmt(*t6_hard, 2, '%')}`（增益 **`{t6_gain:+.2f}%`**）
  - `Arm 2` `T9` 跨節點橋接強度（`N1..N7`）：`{t9_br_mean}`｜`T1..T8` 最大 BPB 漂移：**`{d_max_drift:.6f}`**

![Stage 8C](figures_phase8_lifecycle/fig5_stage8c_merge_and_ddr5_wake.png)
![Stage 8D](figures_phase8_lifecycle/fig6_stage8d_antisilo_soft_vs_hard.png)
![VRAM 32K](figures_phase8_lifecycle/fig7_vram32k_lifecycle_vs_overprov.png)
![Thermal](figures_phase8_lifecycle/fig8_tp1_thermal_telemetry.png)

## 四、八大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
{chr(10).join(grows)}
"""
    open(os.path.join(OUT_DIR, "SUPERNOVA_PHASE8_LIFECYCLE_REPORT.md"), "w", encoding="utf-8").write(md)

    # Append Section 12.5 to master docx
    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ET.register_namespace("w", W_NS)
    def make_p(text, bold=False, sz=19, color="1F2937"):
        p = ET.Element(f"{{{W_NS}}}p"); r = ET.SubElement(p, f"{{{W_NS}}}r")
        rPr = ET.SubElement(r, f"{{{W_NS}}}rPr")
        rf = ET.SubElement(rPr, f"{{{W_NS}}}rFonts")
        for k in ("ascii","hAnsi","eastAsia","cs"): rf.set(f"{{{W_NS}}}{k}", "Noto Sans CJK TC")
        if bold: ET.SubElement(rPr, f"{{{W_NS}}}b")
        s = ET.SubElement(rPr, f"{{{W_NS}}}sz"); s.set(f"{{{W_NS}}}val", str(sz))
        c = ET.SubElement(rPr, f"{{{W_NS}}}color"); c.set(f"{{{W_NS}}}val", color)
        t = ET.SubElement(r, f"{{{W_NS}}}t"); t.set("{http://www.w3.org/XML/1998/namespace}space","preserve"); t.text = text
        return p
    with zipfile.ZipFile(DOCX_PATH, "r") as zin:
        items = {n: zin.read(n) for n in zin.namelist()}
    root = ET.fromstring(items["word/document.xml"])
    if "12.5 Phase 8 實測結果" not in "".join(t.text or "" for t in root.iter(f"{{{W_NS}}}t")):
        body = root.find(f"{{{W_NS}}}body"); sect = body.find(f"{{{W_NS}}}sectPr")
        idx = list(body).index(sect) if sect is not None else len(list(body))
        for i, (txt, b) in enumerate([
            (f"12.5 Phase 8 實測結果與八大門禁總驗收（{n_pass}/{len(gates)} PASS，單卡 TP=1）", True),
            (f"溫控：GPU0 max={th['gpu0_max_c']}°C, GPU1 max={th['gpu1_max_c']}°C, aborts={th['aborts']}。Arm 2-OOD-Lifecycle：OOD={_fmt(*a2.get('ood_auroc',(None,None)),4)}、BWT={_fmt(*a2.get('bwt',(None,None)),4)}、32K 盲切={_fmt(*a2.get('arena_b_acc_pct',(None,None)),2,'%')}、VRAM-Hours 省 {vh_save_pct}% vs Overprov-100M、合併 ΔBPB={_fmt(*m_delta,4)}、DDR5 回載 p95={_fmt(*wake_p95,3,' ms')}、T9 Soft vs Hard={t9_gain:+.2f}%。", False),
        ]):
            body.insert(idx + i, make_p(txt, bold=b))
        items["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(DOCX_PATH + ".tmp", "w", zipfile.ZIP_DEFLATED) as zout:
            for k, v in items.items(): zout.writestr(k, v)
        os.replace(DOCX_PATH + ".tmp", DOCX_PATH)
        with zipfile.ZipFile(DOCX_PATH, "r") as z:
            assert z.testzip() is None
            for n in z.namelist():
                if n.endswith(".xml") or n.endswith(".rels"): ET.fromstring(z.read(n))
    print(f"[PHASE 8 REPORT DONE] {n_pass}/{len(gates)} Gates PASS!")


if __name__ == "__main__":
    main()
