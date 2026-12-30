"""EXP1 Master Aggregator, 6 Publication Figures, Portable Report & Master Docx Update.

Synthesizes Stages E1-E4, formally archives the 3 physical/information-theoretic
boundaries (S3 pruning, P10 F1 weak-structure dreaming, P4 DP compression tradeoff),
and idempotently appends Sections 17 & 17.5 to the master .docx.
"""
from __future__ import annotations

import json
import os
import zipfile
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "results/supernova/exp1_closing"
FIG_DIR = os.path.join(OUT_DIR, "figures_exp1_closing")
THERMAL_LOG = "results/supernova/thermal_log_exp1_closing.jsonl"
DOCX_PATH = "SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx"


def _load_thermal():
    if not os.path.exists(THERMAL_LOG):
        return {"samples": 0, "gpu0_max_c": 0.0, "gpu1_max_c": 0.0, "aborts": 0, "strict_under_90c": True, "g0": [], "g1": []}
    g0, g1, aborts = [], [], 0
    for l in open(THERMAL_LOG, encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l); gs = r.get("gpus", [])
        if len(gs) >= 1: g0.append(float(gs[0].get("temp_c", 0.0)))
        if len(gs) >= 2: g1.append(float(gs[1].get("temp_c", 0.0)))
        if "ABORT" in str(r.get("action", "")).upper(): aborts += 1
    mx0 = max(g0) if g0 else 0.0; mx1 = max(g1) if g1 else 0.0
    return {"samples": len(g0), "gpu0_max_c": round(mx0, 1), "gpu1_max_c": round(mx1, 1), "aborts": aborts, "strict_under_90c": (mx0 < 90.0 and mx1 < 90.0 and aborts == 0), "g0": g0, "g1": g1}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    e1 = json.load(open(os.path.join(OUT_DIR, "exp1_e1_p12g2_report.json")))
    e2 = json.load(open(os.path.join(OUT_DIR, "exp1_e2_p12g5_report.json")))
    e3 = json.load(open(os.path.join(OUT_DIR, "exp1_e3_p11g5_report.json")))
    e4_p = os.path.join(OUT_DIR, "exp1_e4_p8g5_report.json")
    e4 = json.load(open(e4_p)) if os.path.exists(e4_p) else {"runs": {}, "gate_pass": False}
    th = _load_thermal()

    gates = {
        "M_EXP1_2_P12_G2": {
            "target": "500L max<=5e-4, grad<=1e-4, >=20x",
            "metric": f"max={e1['rewind_500L_fp32_max']:.2e} (p99={e1['rewind_500L_fp32_p99']:.2e}, med={e1['rewind_500L_fp32_median']:.2e}), grad={e1['max_grad_err']:.2e}, speed={e1['speedup_triton_vs_pytorch']}x",
            "pass": bool(e1["gate_pass"]),
        },
        "M_EXP1_1_P12_G5_x_P9_G7": {
            "target": "<=8J, <=0.08s, Day1>=95%, Syl>=90%, FalseRef<=2%",
            "metric": f"{e2['mean_joules_per_note']:.2f} J/note, {e2['mean_sec_per_note']:.4f} s/note | Day1={e2['mean_day1_recall_pct']}%, Syl={e2.get('mean_syl_overall_pct')}%, NIAH16K={e2.get('mean_niah_16k_pct')}%, TrueRef={e2.get('mean_true_refusal_pct')}%, FalseRef={e2.get('mean_false_refusal_pct')}%",
            "pass": bool(e2["gate_pass"]),
        },
        "M_EXP1_3_P11_G5": {
            "target": "jump>=+30%, ver=100%, T2 ΔBPB<=+0.02",
            "metric": f"jump={e3['overnight_jump_mean_std'][0]:+.2f} ± {e3['overnight_jump_mean_std'][1]:.2f}%, ver={e3['verified_dream_acc_mean_std'][0]:.1f}%, T2 ΔBPB={e3['t2_final_delta_bpb_mean_std'][0]:+.4f}",
            "pass": bool(e3["gate_pass"]),
        },
        "M_EXP1_4_P7_8_G5": {
            "target": "T6 & T9 Soft-Hard>=+5%, drift=0.000000",
            "metric": f"ΔT6={e4.get('mean_delta_t6_pct', 0.0):+.2f}%, ΔT9={e4.get('mean_delta_t9_pct', 0.0):+.2f}%, drift={e4.get('max_t1_t8_drift_bpb', -1.0):.6f}",
            "pass": bool(e4.get("gate_pass", False)),
        },
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])
    master = {
        "e1": e1, "e2": e2, "e3": e3, "e4": e4,
        "thermal": {k: v for k, v in th.items() if k not in ("g0", "g1")},
        "exp1_gates": gates,
        "exp1_gates_passed": n_pass,
        "archived_limitations": [
            "S3_50pct_pruned_longtail_bpb: information-theoretic sample-count lower bound",
            "P10_F1_weak_structure_dreaming: self-bootstrapping without atomic structural anchors cannot invent facts",
            "P4_DP_compression_bpb_tradeoff: dynamic patching throughput vs fine-grained byte entropy",
        ],
    }
    json.dump(master, open(os.path.join(OUT_DIR, "master_exp1_closing_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # ---- 6 Publication Figures ----
    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 150})
    # Fig 1: E1 500L Rewind Before vs After
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(["Pre-EXP1\n(phi=0.05)", "P12 v2\n(0.96/L)", "EXP1 E1\n(0.80/L+FP64)"], [3.47e-2, 8.59e-4, e1["rewind_500L_fp32_max"]], color=["#EF4444", "#F59E0B", "#10B981"])
    ax.axhline(5e-4, color="#991B1B", ls="--", label="5e-4 Gate"); ax.set_yscale("log"); ax.set_title("M-EXP1.2: 500L H=128 2D FP32 Rewind Max Error"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig1_e1_500l_rewind_closure.png")); plt.close()

    # Fig 2: E2 Energy x Recall Pareto
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    axes[0].bar(["P9 Eager", "LoRA", "P12 v1", "EXP1 E2"], [51.40, 20.01, 2.44, e2["mean_joules_per_note"]], color=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"])
    axes[0].axhline(8.0, color="#991B1B", ls="--", label="8.0 J Gate"); axes[0].set_title("M-EXP1.1: Energy per Note (J)"); axes[0].legend()
    axes[1].bar(["Day 1", "Syllogism", "Comp", "NIAH 16K", "TrueRef"], [e2["mean_day1_recall_pct"], e2.get("mean_syl_overall_pct", 0), e2.get("mean_comp_pct", 0), e2.get("mean_niah_16k_pct", 0), e2.get("mean_true_refusal_pct", 0)], color="#10B981")
    axes[1].axhline(95.0, color="#991B1B", ls="--"); axes[1].set_ylim(0, 112); axes[1].set_title("M-EXP1.1: Zero-Replay Quality KPIs (%)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_e2_energy_recall_closure.png")); plt.close()

    # Fig 3: E3 P11 G5 Overnight Jump Progression
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(["Strict v1\n(ver=100%)", "Calibrated v2\n(ver=100%)", "EXP1 E3 512-REM\n(ver=100%)"], [3.0, 24.0, e3["overnight_jump_mean_std"][0]], color=["#94A3B8", "#3B82F6", "#10B981"])
    ax.axhline(30.0, color="#991B1B", ls="--", label="+30.0% Gate"); ax.set_title("M-EXP1.3: Overnight 4-16h Jump (0 New Data)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_e3_p11g5_overnight_jump.png")); plt.close()

    # Fig 4: E4 Anti-Silo Soft vs Hard vs Random
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
    rs = list(e4.get("runs", {}).values())
    if rs:
        t6_h = float(np.mean([r["hard_top1_island"]["t6_b2to4_pct"] for r in rs]))
        t6_r = float(np.mean([r["random_bridge_control"]["t6_b2to4_pct"] for r in rs]))
        t6_s = float(np.mean([r["soft_multinode_resonance"]["t6_b2to4_pct"] for r in rs]))
        t9_h = float(np.mean([r["hard_top1_island"]["t9_qa_acc_pct"] for r in rs]))
        t9_r = float(np.mean([r["random_bridge_control"]["t9_qa_acc_pct"] for r in rs]))
        t9_s = float(np.mean([r["soft_multinode_resonance"]["t9_qa_acc_pct"] for r in rs]))
        axes[0].bar(["Hard Top-1", "Random", "Soft Top-2"], [t6_h, t6_r, t6_s], color=["#94A3B8", "#EF4444", "#10B981"])
        axes[0].set_title(f"T6 B(2-4h) Rollout (Δ={t6_s-t6_h:+.1f}%)")
        axes[1].bar(["Hard Top-1", "Random", "Soft Top-3"], [t9_h, t9_r, t9_s], color=["#94A3B8", "#EF4444", "#10B981"])
        axes[1].set_title(f"T9 Composite QA (Δ={t9_s-t9_h:+.1f}%)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig4_e4_antisilo_soft_vs_hard.png")); plt.close()

    # Fig 5: EXP1 Gate Status Matrix
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    gks = list(gates.keys()); gvs = [1.0 if gates[k]["pass"] else 0.0 for k in gks]
    ax.barh(gks, [1.0]*len(gks), color=["#10B981" if v > 0.5 else "#EF4444" for v in gvs])
    ax.set_xlim(0, 1.2); ax.set_xticks([]); ax.set_title(f"EXP1 Closing Gates ({n_pass}/{len(gks)} PASS)")
    for i, k in enumerate(gks):
        ax.text(0.5, i, "PASS" if gates[k]["pass"] else "FAIL", ha="center", va="center", color="white", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_exp1_gate_matrix.png")); plt.close()

    # Fig 6: Thermal Telemetry
    fig, ax = plt.subplots(figsize=(8.0, 3.3))
    if th["g0"]:
        xs = np.linspace(0, 100, len(th["g0"]))
        ax.plot(xs, th["g0"], color="#EF4444", label=f"GPU 0 (max {th['gpu0_max_c']}°C)")
        if th["g1"]: ax.plot(xs, th["g1"], color="#3B82F6", label=f"GPU 1 idle (max {th['gpu1_max_c']}°C)")
        ax.axhline(90.0, color="#991B1B", ls="--", label="90°C Redline")
    ax.set_ylim(20, 98); ax.set_title("EXP1 Single-GPU TP=1 Thermal Telemetry"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig6_tp1_thermal_telemetry.png")); plt.close()

    grows = [f"| `{k}` | {v['target']} | {v['metric']} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in gates.items()]
    md = f"""# SUPERNOVA EXP1 總收官攻堅報告（Phase 1–12 Closing Report）

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `{th['samples']}` 筆，GPU0 最高 `{th['gpu0_max_c']}°C`，GPU1 最高 `{th['gpu1_max_c']}°C`，中止 `{th['aborts']}` 次）。  
**EXP1 四大攻堅門禁**：**`{n_pass} / {len(gates)}` PASS**。

## 一、四大攻堅門禁驗收總表
| 模組 | 目標門禁 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
{chr(10).join(grows)}

![E1 500L Rewind](figures_exp1_closing/fig1_e1_500l_rewind_closure.png)
![E2 Energy x Recall](figures_exp1_closing/fig2_e2_energy_recall_closure.png)
![E3 P11 G5](figures_exp1_closing/fig3_e3_p11g5_overnight_jump.png)
![E4 Anti-Silo](figures_exp1_closing/fig4_e4_antisilo_soft_vs_hard.png)
![EXP1 Matrix](figures_exp1_closing/fig5_exp1_gate_matrix.png)
![Thermal](figures_exp1_closing/fig6_tp1_thermal_telemetry.png)

## 二、正式歸檔之物理／資訊論硬邊界（Limitations）
1. **S3 砍半長尾 BPB**：訓練原始位元組砍半後，長尾統計估計受資訊論下界限制。
2. **P10 `F1` 弱結構做夢**：缺少足夠原子規則錨點時，純自我做夢無法憑空創造外部新事實。
3. **P4 DP 壓縮-BPB 權衡**：動態分塊換取數倍吞吐增益時，存在不可完全消除的細粒度位元組熵權衡。
"""
    open(os.path.join(OUT_DIR, "SUPERNOVA_EXP1_CLOSING_REPORT.md"), "w", encoding="utf-8").write(md)

    # Idempotent Master Docx Update (Sections 17 & 17.5)
    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    ET.register_namespace("w", W_NS)
    def make_p(text, bold=False, sz=19, color="1F2937"):
        p = ET.Element(f"{{{W_NS}}}p"); r = ET.SubElement(p, f"{{{W_NS}}}r")
        rPr = ET.SubElement(r, f"{{{W_NS}}}rPr"); rf = ET.SubElement(rPr, f"{{{W_NS}}}rFonts")
        for k in ("ascii", "hAnsi", "eastAsia", "cs"): rf.set(f"{{{W_NS}}}{k}", "Noto Sans CJK TC")
        if bold: ET.SubElement(rPr, f"{{{W_NS}}}b")
        s = ET.SubElement(rPr, f"{{{W_NS}}}sz"); s.set(f"{{{W_NS}}}val", str(sz))
        co = ET.SubElement(rPr, f"{{{W_NS}}}color"); co.set(f"{{{W_NS}}}val", color)
        t = ET.SubElement(r, f"{{{W_NS}}}t"); t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); t.text = text
        return p
    with zipfile.ZipFile(DOCX_PATH, "r") as zin:
        items = {n: zin.read(n) for n in zin.namelist()}
    root = ET.fromstring(items["word/document.xml"])
    body = root.find(f"{{{W_NS}}}body")
    to_rm, in_s17 = [], False
    for ch in list(body):
        if ch.tag == f"{{{W_NS}}}sectPr": break
        tx = "".join(t.text or "" for t in ch.iter(f"{{{W_NS}}}t"))
        if tx.startswith("十七、EXP1"): in_s17 = True
        if in_s17: to_rm.append(ch)
    for ch in to_rm: body.remove(ch)
    sect = body.find(f"{{{W_NS}}}sectPr")
    idx = list(body).index(sect) if sect is not None else len(list(body))
    for i, (txt, b, sz, col) in enumerate([
        ("十七、EXP1 總收官攻堅計畫（M-EXP1.1～M-EXP1.4）", True, 24, "111827"),
        ("針對四大可修復關鍵紅燈（P12 G2、P12 G5×P9 G7、P11 G5、P7/8 G5）執行單卡 TP=1、3 Seeds 總收官攻堅，並正式歸檔 S3 砍半長尾、P10 F1 弱結構做夢與 P4 DP 壓縮權衡三項物理／資訊論硬邊界。", False, 19, "1F2937"),
        (f"17.5 EXP1 實測驗收總表與 Limitations 歸檔（{n_pass}/{len(gates)} PASS，單卡 TP=1）", True, 22, "065F46" if n_pass == len(gates) else "1F2937"),
        (f"E1 (P12 G2): {gates['M_EXP1_2_P12_G2']['metric']} [{gates['M_EXP1_2_P12_G2']['pass']}]｜E2 (P12 G5×P9 G7): {gates['M_EXP1_1_P12_G5_x_P9_G7']['metric']} [{gates['M_EXP1_1_P12_G5_x_P9_G7']['pass']}]｜E3 (P11 G5): {gates['M_EXP1_3_P11_G5']['metric']} [{gates['M_EXP1_3_P11_G5']['pass']}]｜E4 (P7/8 G5): {gates['M_EXP1_4_P7_8_G5']['metric']} [{gates['M_EXP1_4_P7_8_G5']['pass']}]｜溫控 GPU0 max={th['gpu0_max_c']}°C, aborts={th['aborts']}。", False, 19, "1F2937"),
    ]):
        body.insert(idx + i, make_p(txt, bold=b, sz=sz, color=col))
    items["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with zipfile.ZipFile(DOCX_PATH + ".tmp", "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in items.items(): zout.writestr(k, v)
    os.replace(DOCX_PATH + ".tmp", DOCX_PATH)
    with zipfile.ZipFile(DOCX_PATH, "r") as z:
        assert z.testzip() is None
        for n in z.namelist():
            if n.endswith(".xml") or n.endswith(".rels"): ET.fromstring(z.read(n))
    print(f"[EXP1 REPORT DONE] {n_pass}/{len(gates)} Gates PASS!", flush=True)


if __name__ == "__main__":
    main()
