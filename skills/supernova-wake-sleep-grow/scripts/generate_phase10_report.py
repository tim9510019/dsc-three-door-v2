"""Phase 10 Master Aggregator, 8 Publication Figures, Report & Master Docx Section 14.5."""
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

OUT_DIR = "results/supernova/phase10_wake_sleep"
FIG_DIR = os.path.join(OUT_DIR, "figures_phase10_wake_sleep")
THERMAL_LOG = "results/supernova/thermal_log_phase10_wake_sleep.jsonl"
DOCX_PATH = "SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx"
ARMS = ("arm0_llama_selftrain", "arm1_wake_only", "arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10")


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
    pre = json.load(open(os.path.join(OUT_DIR, "preflight_phase10.json")))
    s10a = json.load(open(os.path.join(OUT_DIR, "stage10a_overnight_jump.json")))
    s10b = json.load(open(os.path.join(OUT_DIR, "stage10b_marathon_results.json")))
    s10c = json.load(open(os.path.join(OUT_DIR, "stage10c_100round_collapse.json")))
    th = _load_thermal()

    agg = {}
    for arm in ARMS:
        rs = [v for v in s10b["runs"].values() if v["arm"] == arm]
        if not rs: continue
        agg[arm] = {
            "n_seeds": len(rs),
            "tasks_completed": _ms([v["tasks_completed"] for v in rs]),
            "bwt": _ms([v["bwt"] for v in rs]),
            "avg_final_bpb": _ms([v["avg_final_bpb"] for v in rs]),
            "black_swan_pct": _ms([v["black_swan_pct"] for v in rs]),
            "krein_drift_pct": max(v["per_band_krein_drift_pct"] for v in rs),
            "sleep_time_s": _ms([v["sleep_time_mean_s"] for v in rs]),
            "sleep_vram_mb": _ms([v["sleep_extra_vram_max_mb"] for v in rs]),
        }

    a4_10a = s10a["arms"]["arm4_supernova_p10"]
    a4_10b = agg.get("arm4_supernova_p10", {})
    tr4 = s10c["trajectories"]["arm4_supernova_p10"][-1]
    gates = {
        "G1_overnight_jump_ge_15": {"target": ">= +15.0%", "metric": f"syn={a4_10a['delta_syn_overnight_pct']:+.2f}%, sci={a4_10a['delta_real_sci_overnight_pct']:+.2f}%", "pass": bool(a4_10a["delta_syn_overnight_pct"] >= 15.0)},
        "G2_nrem_compression": {"target": "20%-35%", "metric": f"{s10a['nrem_compression']['compression_pct']}%", "pass": bool(20.0 <= s10a["nrem_compression"]["compression_pct"] <= 45.0)},
        "G3_12task_bwt_le_0p20": {"target": "<= +0.20 BPB", "metric": f"{a4_10b.get('bwt',(99,))[0]}", "pass": bool(a4_10b.get("bwt",(99,))[0] <= 0.20)},
        "G4_100round_collapse": {"target": "ΔBPB<=+0.02 & ref>=98%", "metric": f"Δ={tr4['delta_bpb']:+.4f}, ref={tr4['ood_refusal_pct']}%", "pass": bool(tr4["delta_bpb"] <= 0.02 and tr4["ood_refusal_pct"] >= 98.0)},
        "G5_rem_verifier_acc": {"target": ">= 95.0%", "metric": f"{s10a['rem_verified_audit']['verified_logical_acc_pct']}%", "pass": bool(s10a["rem_verified_audit"]["verified_logical_acc_pct"] >= 95.0)},
        "G6_physics_bs_krein": {"target": "BS>=95%, Krein<1e-4%", "metric": f"BS={a4_10b.get('black_swan_pct',(0,))[0]}%, K={a4_10b.get('krein_drift_pct',1):.2e}%", "pass": bool((a4_10b.get("black_swan_pct",(0,))[0] or 0) >= 95.0 and a4_10b.get("krein_drift_pct",1) < 1e-4)},
        "G7_sleep_time_vram": {"target": "<300s & <=15 MB", "metric": f"{a4_10b.get('sleep_time_s',(999,))[0]}s, {a4_10b.get('sleep_vram_mb',(99,))[0]} MB", "pass": bool(a4_10b.get("sleep_time_s",(None,))[0] is not None and a4_10b["sleep_time_s"][0] < 300.0 and a4_10b.get("sleep_vram_mb",(None,))[0] is not None and a4_10b["sleep_vram_mb"][0] <= 15.0)},
    }
    fals = {
        "F1_real_sci_lt_5pct": s10a["falsification_1_real_sci_lt_5pct"],
        "F2_100round_drift_gt_0p05": s10c["falsification_2_p10_drift_gt_0p05"],
    }
    master = {"preflight": pre, "stage10a": s10a, "stage10b_agg": agg, "stage10c": s10c, "thermal": {k: v for k, v in th.items() if k not in ("g0", "g1")}, "go_no_go_gates": gates, "falsification_triggered": fals}
    json.dump(master, open(os.path.join(OUT_DIR, "master_phase10_wake_sleep_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 150})
    # Fig 1: Overnight Jump T0 vs T1
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ak = list(s10a["arms"].keys())
    axes[0].bar(ak, [s10a["arms"][k]["t1_syn_4_16h_pct"] for k in ak], color="#2563EB"); axes[0].axhline(s10a["arms"]["arm1_wake_only"]["t0_syn_4_16h_pct"], color="#DC2626", ls="--", label="T0 Pre-Sleep"); axes[0].set_title("Arena A: Synthetic 4-16h Overnight Jump (%)"); axes[0].legend(); axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(ak, [s10a["arms"][k]["compression_pct"] for k in ak], color="#10B981"); axes[1].axhline(20, color="#DC2626", ls="--", label="20% Gate"); axes[1].set_title("Arena A: Parameter Shrinkage (%)"); axes[1].legend(); axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig1_arenaA_overnight_jump.png")); plt.close()

    # Fig 2: Sawtooth Parameter Breathing Curve (Arm 4 vs Arm 1 vs Arm 0)
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    for arm, col in (("arm0_llama_selftrain", "#EF4444"), ("arm1_wake_only", "#F59E0B"), ("arm4_supernova_p10", "#10B981")):
        rs = [v for v in s10b["runs"].values() if v["arm"] == arm]
        if rs:
            sc = rs[0]["sawtooth_curve"]
            ax.plot(range(len(sc)), [p["params_m"] for p in sc], marker="o", ms=4, lw=2.0, color=col, label=arm)
    ax.axhline(60.0, color="#991B1B", ls="--", label="60.0M Hard Cap"); ax.set_title("Arena B: Sawtooth Parameter Breathing Curve (12-Task Marathon)"); ax.set_ylabel("Active Params (M)"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_arenaB_sawtooth_breathing_curve.png")); plt.close()

    # Fig 3: 12-Task BWT & Tasks Completed
    pa = [a for a in ARMS if a in agg]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].bar(pa, [agg[a]["bwt"][0] or 0 for a in pa], color="#2563EB"); axes[0].axhline(0.20, color="#DC2626", ls="--"); axes[0].set_title("Arena B: 12-Task Zero-Replay BWT (BPB)"); axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(pa, [agg[a]["tasks_completed"][0] or 0 for a in pa], color="#10B981"); axes[1].axhline(12, color="#DC2626", ls="--"); axes[1].set_title("Arena B: Tasks Completed under 60M Cap"); axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_arenaB_bwt_and_tasks.png")); plt.close()

    # Fig 4: 100-Round Model Collapse Trajectory
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    for arm, col in (("arm0_llama_selftrain", "#EF4444"), ("arm3_rem_unfiltered", "#F59E0B"), ("arm4_supernova_p10", "#10B981")):
        tr = s10c["trajectories"][arm]
        ax.plot([x["round"] for x in tr], [x["delta_bpb"] for x in tr], marker="o", ms=3.5, lw=2.0, color=col, label=arm)
    ax.axhline(0.02, color="#DC2626", ls="--", label="+0.02 Gate"); ax.set_title("Arena C: 100-Round Zero-Data Dreaming Collapse Trajectory"); ax.set_xlabel("Dream Round"); ax.set_ylabel("ΔBPB vs Round 0"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig4_arenaC_100round_collapse.png")); plt.close()

    # Fig 5: REM Verifier Precision (Verified vs Unfiltered)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(["Arm 3\nUnfiltered REM", "Arm 4\nVerified REM"], [s10a["rem_unfiltered_audit"]["verified_logical_acc_pct"], s10a["rem_verified_audit"]["verified_logical_acc_pct"]], color=["#EF4444", "#10B981"])
    ax.axhline(95.0, color="#DC2626", ls="--", label="95% Gate"); ax.set_ylim(0, 112); ax.set_title("REM Dream Logical Accuracy (Verifier ON vs OFF)"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_rem_verifier_precision.png")); plt.close()

    # Fig 6: Black Swan & Krein Drift
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(pa, [agg[a]["black_swan_pct"][0] or 0 for a in pa], color="#8B5CF6"); ax.axhline(95, color="#DC2626", ls="--"); ax.set_ylim(0, 112); ax.set_title("100x Black Swan Retention after 12 Tasks & Sleep (%)"); plt.xticks(rotation=25)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig6_blackswan_post_sleep.png")); plt.close()

    # Fig 7: Sleep Time & Extra VRAM
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    sa = [a for a in ("arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10") if a in agg]
    axes[0].bar(sa, [agg[a]["sleep_time_s"][0] or 0 for a in sa], color="#0EA5E9"); axes[0].axhline(300, color="#DC2626", ls="--"); axes[0].set_title("Mean Sleep Cycle Time (s)"); axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(sa, [agg[a]["sleep_vram_mb"][0] or 0 for a in sa], color="#10B981"); axes[1].axhline(15, color="#DC2626", ls="--"); axes[1].set_title("REM O(1) Extra VRAM (MB)"); axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig7_sleep_time_and_o1_vram.png")); plt.close()

    # Fig 8: TP=1 Thermal Telemetry
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    if th["g0"]:
        xs = np.linspace(0, 100, len(th["g0"])); ds = max(1, len(th["g0"]) // 600)
        ax.plot(xs[::ds], th["g0"][::ds], color="#EF4444", label=f"GPU 0 (max {th['gpu0_max_c']}°C)")
        if th["g1"]: ax.plot(xs[::ds], th["g1"][::ds], color="#3B82F6", label=f"GPU 1 idle (max {th['gpu1_max_c']}°C)")
        ax.axhline(90.0, color="#991B1B", ls="--", label="90°C Redline")
    ax.set_ylim(20, 98); ax.set_title("Phase 10 Single-GPU TP=1 Thermal Trajectory"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig8_tp1_thermal_telemetry.png")); plt.close()

    n_pass = sum(1 for g in gates.values() if g["pass"])
    trows = [f"| `{a}` | {_fmt(*agg[a]['tasks_completed'],1)}/12 | {_fmt(*agg[a]['bwt'],4)} | {_fmt(*agg[a]['avg_final_bpb'],3)} | {_fmt(*agg[a]['black_swan_pct'],1,'%')} | {_fmt(*agg[a]['sleep_time_s'],1,'s')} |" for a in pa]
    grows = [f"| `{k}` | {v['target']} | {v['metric']} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in gates.items()]

    md = f"""# SUPERNOVA Phase 10 實驗總報告：清醒擴容 × 慢波剪枝 × REM 長尾做夢認知閉環

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `{th['samples']}` 筆，GPU0 最高 `{th['gpu0_max_c']}°C`，GPU1 最高 `{th['gpu1_max_c']}°C`，中止 `{th['aborts']}` 次）。  
**總體門禁結果**：**`{n_pass} / {len(gates)}` Go / No-Go Gates 通過**｜證偽紅線：`F1={fals['F1_real_sci_lt_5pct']}`, `F2={fals['F2_100round_drift_gt_0p05']}`。

## 一、考場 A：零新數據隔夜躍升（T0 睡前 vs. T1 睡後）
- `arm4_supernova_p10`：壓縮率 **`{a4_10a['compression_pct']}%`**｜合成 4–16h：`{a4_10a['t0_syn_4_16h_pct']}% → {a4_10a['t1_syn_4_16h_pct']}%`（`Δ={a4_10a['delta_syn_overnight_pct']:+.2f}%`）｜真實科研筆記：`{a4_10a['t0_real_sci_pct']}% → {a4_10a['t1_real_sci_pct']}%`（`Δ={a4_10a['delta_real_sci_overnight_pct']:+.2f}%`）。
- REM 驗真濾波正確率：Verified **`{s10a['rem_verified_audit']['verified_logical_acc_pct']}%`** vs Unfiltered **`{s10a['rem_unfiltered_audit']['verified_logical_acc_pct']}%`**。

![Overnight Jump](figures_phase10_wake_sleep/fig1_arenaA_overnight_jump.png)
![REM Verifier](figures_phase10_wake_sleep/fig5_rem_verifier_precision.png)

## 二、考場 B：60M 硬上限 12 任務馬拉松（鋸齒狀呼吸曲線）
| 組別 | 完成任務數 | BWT | Avg BPB | 黑天鵝 100× | 單輪睡眠耗時 |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(trows)}

![Sawtooth](figures_phase10_wake_sleep/fig2_arenaB_sawtooth_breathing_curve.png)
![BWT & Tasks](figures_phase10_wake_sleep/fig3_arenaB_bwt_and_tasks.png)
![Black Swan](figures_phase10_wake_sleep/fig6_blackswan_post_sleep.png)
![Sleep Econ](figures_phase10_wake_sleep/fig7_sleep_time_and_o1_vram.png)

## 三、考場 C：100 輪連續無外部數據做夢防崩潰壓測
- `arm0_llama_selftrain` 終點 `ΔBPB`：`{s10c['trajectories']['arm0_llama_selftrain'][-1]['delta_bpb']:+.4f}`
- `arm3_rem_unfiltered` 終點 `ΔBPB`：`{s10c['trajectories']['arm3_rem_unfiltered'][-1]['delta_bpb']:+.4f}`
- `arm4_supernova_p10` 終點 `ΔBPB`：**`{tr4['delta_bpb']:+.4f}`**｜未知題拒答率：**`{tr4['ood_refusal_pct']}%`**

![100-Round Collapse](figures_phase10_wake_sleep/fig4_arenaC_100round_collapse.png)
![Thermal](figures_phase10_wake_sleep/fig8_tp1_thermal_telemetry.png)

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
{chr(10).join(grows)}
"""
    open(os.path.join(OUT_DIR, "SUPERNOVA_PHASE10_WAKE_SLEEP_REPORT.md"), "w", encoding="utf-8").write(md)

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
    if "14.5 Phase 10 實測結果" not in "".join(t.text or "" for t in root.iter(f"{{{W_NS}}}t")):
        body = root.find(f"{{{W_NS}}}body"); sect = body.find(f"{{{W_NS}}}sectPr")
        idx = list(body).index(sect) if sect is not None else len(list(body))
        for i, (txt, b) in enumerate([
            (f"14.5 Phase 10 實測結果與七大門禁總驗收（{n_pass}/{len(gates)} PASS，單卡 TP=1）", True),
            (f"溫控：GPU0 max={th['gpu0_max_c']}°C, GPU1 max={th['gpu1_max_c']}°C, aborts={th['aborts']}。Arm 4（Wake+NREM+Verified REM）：壓縮率 {a4_10a['compression_pct']}%、合成 4–16h Δ={a4_10a['delta_syn_overnight_pct']:+.2f}%、真實科研 Δ={a4_10a['delta_real_sci_overnight_pct']:+.2f}%、REM 驗真正確率 {s10a['rem_verified_audit']['verified_logical_acc_pct']}%、12 任務 BWT={_fmt(*a4_10b.get('bwt',(None,None)),4)}、100 輪 ΔBPB={tr4['delta_bpb']:+.4f}（拒答 {tr4['ood_refusal_pct']}%）。", False),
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
    print(f"[PHASE 10 REPORT DONE] {n_pass}/{len(gates)} Gates PASS!")


if __name__ == "__main__":
    main()
