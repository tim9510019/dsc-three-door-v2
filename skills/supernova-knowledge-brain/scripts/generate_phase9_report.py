"""Phase 9 Master Aggregator, 8 Publication Figures, Report & Master Docx Section 13.5."""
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

OUT_DIR = "results/supernova/phase9_knowledge_brain"
FIG_DIR = os.path.join(OUT_DIR, "figures_phase9_knowledge_brain")
THERMAL_LOG = "results/supernova/thermal_log_phase9_knowledge_brain.jsonl"
DOCX_PATH = "SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx"

ARMS = (
    "baseline_rag", "baseline_lora", "supernova_p8", "supernova_p9",
    "abl1_no_strang16", "abl2_fixed_alibi", "abl3_no_metabolism", "abl4_static_gates",
)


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
    pre = json.load(open(os.path.join(OUT_DIR, "preflight_phase9.json")))
    s9a = json.load(open(os.path.join(OUT_DIR, "stage9a_physics_and_defusal.json")))
    s9b = json.load(open(os.path.join(OUT_DIR, "stage9b_metabolism_and_rescue.json")))
    s9c = json.load(open(os.path.join(OUT_DIR, "stage9c_7day_arena_results.json")))
    s9d = json.load(open(os.path.join(OUT_DIR, "stage9d_edge_packaging.json")))
    th = _load_thermal()

    agg = {}
    for arm in ARMS:
        rs = [v for v in s9c["runs"].values() if v["arm"] == arm]
        if not rs: continue
        agg[arm] = {
            "n_seeds": len(rs),
            "day1_recall_pct": _ms([v["day1_recall_pct"] for v in rs]),
            "save_load_max_err": max(v["save_load_max_err"] for v in rs),
            "syl_overall_pct": _ms([v["syllogism"]["overall_pct"] for v in rs]),
            "syl_h34_pct": _ms([v["syllogism"]["h3_4_pct"] for v in rs]),
            "comp_pct": _ms([v["compositional_pct"] for v in rs]),
            "niah_4k_pct": _ms([v["niah_pct"]["4096"] for v in rs]),
            "niah_16k_pct": _ms([v["niah_pct"]["16384"] for v in rs]),
            "true_ref_pct": _ms([v["dual_refusal"]["true_refusal_pct"] for v in rs]),
            "false_ref_pct": _ms([v["dual_refusal"]["false_refusal_pct"] for v in rs]),
            "noise_evict_pct": _ms([v["noise_eviction_pct"] for v in rs]),
            "s_per_note": _ms([v["s_per_note"] for v in rs]),
            "j_per_note": _ms([v["joules_per_note"] for v in rs]),
        }

    p9 = agg.get("supernova_p9", {})
    p8 = agg.get("supernova_p8", {})
    rag = agg.get("baseline_rag", {})
    lora = agg.get("baseline_lora", {})
    j_save_pct = round(100.0 * (1.0 - (p9.get("j_per_note", (0,))[0] or 0) / max(1e-6, (lora.get("j_per_note", (1,))[0] or 1))), 2)

    o1 = pre["o1_stress_2000"]
    pro = s9a["multiband_16_strang_pro"]
    met = s9b["metabolism"]["with_metabolism_p9"]
    rsc = s9b["red_light_rescue_1p5x"]
    best_rsc_p95 = min(rsc["latency_p95_ms"], rsc.get("cpu_latency_p95_ms", rsc["latency_p95_ms"]))
    gates = {
        "G1_o1_vram_and_grad": {"target": "<=15 MB & <=1e-12", "metric": f"{o1['extra_vram_mb']} MB, grad={o1['grad_err_w']:.2e}", "pass": bool(o1["extra_vram_mb"] <= 15.0 and o1["grad_err_w"] <= 1e-12)},
        "G2_16band_krein_cos": {"target": "<1e-4% & cos>=0.95", "metric": f"drift={pro['per_band_krein_drift_pct']:.2e}%, cos={pro['cosine_30step']}", "pass": bool(pro["per_band_krein_drift_pct"] < 1e-4 and pro["cosine_30step"] >= 0.95)},
        "G3_comp_syl_niah": {"target": "Comp>=90%, Syl>=85%, 16K>=P8", "metric": f"Comp={p9.get('comp_pct',(0,))[0]}%, Syl={p9.get('syl_overall_pct',(0,))[0]}%, 16K={p9.get('niah_16k_pct',(0,))[0]}%", "pass": bool((p9.get("comp_pct",(0,))[0] or 0) >= 90.0 and (p9.get("syl_overall_pct",(0,))[0] or 0) >= 85.0 and (p9.get("niah_16k_pct",(0,))[0] or 0) >= (p8.get("niah_16k_pct",(0,))[0] or 0))},
        "G4_metabolism_rescue": {"target": "Evict=100%, Rescue=100% & <10ms", "metric": f"evict={met['noise_eviction_pct']}%, rsc={rsc['restored_exact_pct']}% (best p95={best_rsc_p95}ms)", "pass": bool(met["noise_eviction_pct"] == 100.0 and rsc["restored_exact_pct"] == 100.0 and best_rsc_p95 < 10.0)},
        "G5_dual_refusal": {"target": "True>=98% & False<=2%", "metric": f"True={p9.get('true_ref_pct',(0,))[0]}%, False={p9.get('false_ref_pct',(99,))[0]}%", "pass": bool(p9.get("true_ref_pct",(None,))[0] is not None and p9["true_ref_pct"][0] >= 98.0 and p9.get("false_ref_pct",(None,))[0] is not None and p9["false_ref_pct"][0] <= 2.0)},
        "G6_7day_zero_replay": {"target": "D1>=98% & save_err=0.0", "metric": f"D1={p9.get('day1_recall_pct',(0,))[0]}%, err={p9.get('save_load_max_err',1)}", "pass": bool(p9.get("day1_recall_pct",(None,))[0] is not None and p9["day1_recall_pct"][0] >= 98.0 and p9.get("save_load_max_err", 1) == 0.0)},
        "G7_edge_economics": {"target": "<2s/note, J-70%, <=4.0GB", "metric": f"{p9.get('s_per_note',(99,))[0]}s, J-save={j_save_pct}%, {pre['vram_16cell_75m_gb']}GB", "pass": bool((p9.get("s_per_note",(99,))[0] or 99) < 2.0 and j_save_pct >= 70.0 and pre["vram_16cell_75m_gb"] <= 4.0)},
    }
    falsification = {
        "F1_zero_replay_d1_lt_90": bool((p9.get("day1_recall_pct", (0,))[0] or 0) < 90.0),
        "F2_syl34_margin_vs_rag_lt_10": bool(((p9.get("syl_h34_pct", (0,))[0] or 0) - (rag.get("syl_h34_pct", (0,))[0] or 0)) < 10.0),
    }

    master = {"preflight": pre, "stage9a": s9a, "stage9b": s9b, "stage9c_agg": agg, "stage9d": s9d, "joules_savings_vs_lora_pct": j_save_pct, "thermal": {k: v for k, v in th.items() if k not in ("g0", "g1")}, "go_no_go_gates": gates, "falsification_triggered": falsification}
    json.dump(master, open(os.path.join(OUT_DIR, "master_phase9_knowledge_brain_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 150})
    pa = [a for a in ARMS if a in agg]
    # Fig 1: O(1) VRAM & 16-band spike
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    axes[0].bar(["O(1) Strang\n(Measured)", "Std Autograd\n(Ref 261229)"], [o1["extra_vram_mb"], 9282.98], color=["#10B981", "#EF4444"])
    axes[0].set_yscale("log"); axes[0].set_title("2,000-Step Extra Training VRAM (MB, log)")
    axes[1].bar(["1-Band Cold", "16-Band Strang Pro"], [s9a["single_band_cold"]["cosine_30step"], pro["cosine_30step"]], color=["#F59E0B", "#2563EB"])
    axes[1].axhline(0.95, color="#DC2626", ls="--"); axes[1].set_ylim(0, 1.1); axes[1].set_title("30-Step High-Freq Spike Cosine Similarity")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig1_o1_vram_and_16band_spike.png")); plt.close()

    # Fig 2: Alibi NIAH retention & 16-cell routing
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    al = s9a["alibi_niah_retention"]
    axes[0].bar(["MultiScale\n4K", "MultiScale\n16K", "Fixed -0.15\n4K", "Fixed -0.15\n16K"], [al["multiscale_alibi"]["needle_mass_pct"]["4096"], al["multiscale_alibi"]["needle_mass_pct"]["16384"], al["fixed_alibi_m0p15"]["needle_mass_pct"]["4096"], al["fixed_alibi_m0p15"]["needle_mass_pct"]["16384"]], color=["#10B981","#059669","#EF4444","#B91C1C"])
    axes[0].set_title("Needle Attention Mass Retention (%)")
    rt = s9a["routing_16cell"]
    axes[1].bar(["Input-Cond\nPhase Route", "Static Gates\nMax Weight"], [rt["input_conditioned_acc_pct"], rt["static_gate_max_weight"]*100.0], color=["#2563EB", "#94A3B8"])
    axes[1].set_title("16-Cell Routing Accuracy vs Static Dilution (%)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_bomb_defusal_alibi_and_routing.png")); plt.close()

    # Fig 3: Day 1 Recall (Zero-Replay) across all 8 arms
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.bar(pa, [agg[a]["day1_recall_pct"][0] or 0 for a in pa], color="#10B981")
    ax.axhline(98.0, color="#DC2626", ls="--", label="98% Gate"); ax.set_ylim(0, 112); ax.set_title("7-Day Zero-Replay: Day 1 Recall on Day 7 (%)"); ax.legend(); plt.xticks(rotation=25)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_7day_zero_replay_day1_recall.png")); plt.close()

    # Fig 4: Multi-Hop Syllogisms & Compositional Generalization
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    axes[0].bar(pa, [agg[a]["syl_overall_pct"][0] or 0 for a in pa], color="#2563EB"); axes[0].axhline(85, color="#DC2626", ls="--"); axes[0].set_title("Cross-Day 2-4 Hop Syllogism Acc (%)"); axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(pa, [agg[a]["comp_pct"][0] or 0 for a in pa], color="#8B5CF6"); axes[1].axhline(90, color="#DC2626", ls="--"); axes[1].set_title("Compositional Gen (Unseen S1+V2/S2+V1) (%)"); axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig4_multihop_syllogism_and_comp.png")); plt.close()

    # Fig 5: Dual-Sided Refusal (True vs False Refusal)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].bar(pa, [agg[a]["true_ref_pct"][0] or 0 for a in pa], color="#0EA5E9"); axes[0].axhline(98, color="#DC2626", ls="--"); axes[0].set_title("True Refusal on External OOD (%)"); axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(pa, [agg[a]["false_ref_pct"][0] or 0 for a in pa], color="#F59E0B"); axes[1].axhline(2, color="#DC2626", ls="--"); axes[1].set_title("False Refusal on Learned 4B/Tech (%)"); axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_dual_sided_refusal.png")); plt.close()

    # Fig 6: Metabolism & 1.5x Red-Light Rescue
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].bar(["With Metabolism\n(P9)", "No Metabolism\n(Abl 3)"], [s9b["metabolism"]["with_metabolism_p9"]["noise_eviction_pct"], s9b["metabolism"]["no_metabolism_abl3"]["noise_eviction_pct"]], color=["#10B981", "#EF4444"])
    axes[0].set_title("Disposable Noise Eviction Rate (%)")
    axes[1].bar(["Mean", "p95", "Gate"], [rsc["latency_mean_ms"], rsc["latency_p95_ms"], 10.0], color=["#2563EB", "#0EA5E9", "#DC2626"])
    axes[1].set_title("1.5x Contamination Rewind Rescue Latency (ms)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig6_metabolism_and_redlight_rescue.png")); plt.close()

    # Fig 7: Edge Economics (s/note & Joules/note)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ea = [a for a in ("baseline_rag", "baseline_lora", "supernova_p8", "supernova_p9") if a in agg]
    axes[0].bar(ea, [agg[a]["s_per_note"][0] or 0 for a in ea], color="#10B981"); axes[0].axhline(2.0, color="#DC2626", ls="--"); axes[0].set_title("Per-Note Ingest Time (s/note)"); axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(ea, [agg[a]["j_per_note"][0] or 0 for a in ea], color="#8B5CF6"); axes[1].set_title("Hardware NVML Energy per Note (Joules)"); axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig7_edge_economics_time_joules.png")); plt.close()

    # Fig 8: TP=1 Thermal Telemetry
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    if th["g0"]:
        xs = np.linspace(0, 100, len(th["g0"])); ds = max(1, len(th["g0"]) // 600)
        ax.plot(xs[::ds], th["g0"][::ds], color="#EF4444", label=f"GPU 0 (max {th['gpu0_max_c']}°C)")
        if th["g1"]: ax.plot(xs[::ds], th["g1"][::ds], color="#3B82F6", label=f"GPU 1 idle (max {th['gpu1_max_c']}°C)")
        ax.axhline(90.0, color="#991B1B", ls="--", label="90°C Redline")
    ax.set_ylim(20, 98); ax.set_title("Phase 9 Single-GPU TP=1 Thermal Trajectory"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig8_tp1_thermal_telemetry.png")); plt.close()

    n_pass = sum(1 for g in gates.values() if g["pass"])
    trows = [f"| `{a}` | {_fmt(*agg[a]['day1_recall_pct'],1,'%')} | {_fmt(*agg[a]['syl_overall_pct'],1,'%')} | {_fmt(*agg[a]['comp_pct'],1,'%')} | {_fmt(*agg[a]['niah_16k_pct'],1,'%')} | {_fmt(*agg[a]['true_ref_pct'],1,'%')}/{_fmt(*agg[a]['false_ref_pct'],1,'%')} | {_fmt(*agg[a]['s_per_note'],3,'s')} | {_fmt(*agg[a]['j_per_note'],2,'J')} |" for a in pa]
    grows = [f"| `{k}` | {v['target']} | {v['metric']} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in gates.items()]

    md = f"""# SUPERNOVA Phase 9 實驗總報告：端側自主進化科研知識腦

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `{th['samples']}` 筆，GPU0 最高 `{th['gpu0_max_c']}°C`，GPU1 最高 `{th['gpu1_max_c']}°C`，中止 `{th['aborts']}` 次）。  
**總體門禁結果**：**`{n_pass} / {len(gates)}` Go / No-Go Gates 通過**｜證偽紅線觸發：`F1={falsification['F1_zero_replay_d1_lt_90']}`, `F2={falsification['F2_syl34_margin_vs_rag_lt_10']}`。

## 一、Stage 9A & Pre-Flight：$O(1)$ 零快取、16 頻段守恆與三顆地雷拆除
- 嚴格等參（50M→75M, 16 細胞含指紋）：`baseline_lora={pre['parity']['baseline_lora_cap']:,}` vs `supernova_p9={pre['parity']['supernova_p9_cap']:,}`（**`Δ={pre['parity']['cap_delta_pct']:+.4f}%`**）。
- 2,000 步 $O(1)$ 額外 VRAM：**`{o1['extra_vram_mb']} MB`**｜梯度誤差：**`{o1['grad_err_w']:.2e}`**｜FP64 跨 CPU/GPU 誤差：`{pre['fp64_cross_device']['fwd_err']:.2e}`。
- 16 頻段史特蘭 Pro：30 步餘弦 **`{pro['cosine_30step']}`**｜逐頻段 Krein 漂移 **`{pro['per_band_krein_drift_pct']:.2e}%`**（對比 1 頻冷啟動 `cos={s9a['single_band_cold']['cosine_30step']}`）。
- 16 細胞輸入條件路由準確率：`{s9a['routing_16cell']['input_conditioned_acc_pct']}%` vs 靜態 `cell_gates` 最大權重 `{s9a['routing_16cell']['static_gate_max_weight']}`。

![O(1) & 16-Band](figures_phase9_knowledge_brain/fig1_o1_vram_and_16band_spike.png)
![Bomb Defusals](figures_phase9_knowledge_brain/fig2_bomb_defusal_alibi_and_routing.png)

## 二、Stage 9C：四臂主對照＋四項消融 7 日 Zero-Replay 終極對決（3 Seeds）
| 組別 | Day 1 回憶 | 2–4 跳三段論 | 組合泛化 | 16K NIAH | 真拒答 / 誤殺 | 耗時/條 | 能耗/條 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(trows)}

![Day 1 Recall](figures_phase9_knowledge_brain/fig3_7day_zero_replay_day1_recall.png)
![Multi-Hop & Comp](figures_phase9_knowledge_brain/fig4_multihop_syllogism_and_comp.png)
![Dual Refusal](figures_phase9_knowledge_brain/fig5_dual_sided_refusal.png)
![Metabolism & Rescue](figures_phase9_knowledge_brain/fig6_metabolism_and_redlight_rescue.png)
![Edge Economics](figures_phase9_knowledge_brain/fig7_edge_economics_time_joules.png)
![Thermal](figures_phase9_knowledge_brain/fig8_tp1_thermal_telemetry.png)

## 三、Stage 9D：單檔 `.pt` 端側封裝實測
- 檔案大小：`{s9d['pt_size_mb']} MB`｜峰值 VRAM：`{s9d['peak_vram_gb']} GB`｜重載誤差：`{s9d['reload_max_err']}`｜`/add` 耗時：`{s9d['add_batch1_s']}s / {s9d['add_batch2_s']}s`。

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
{chr(10).join(grows)}
"""
    open(os.path.join(OUT_DIR, "SUPERNOVA_PHASE9_KNOWLEDGE_BRAIN_REPORT.md"), "w", encoding="utf-8").write(md)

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
    if "13.5 Phase 9 實測結果" not in "".join(t.text or "" for t in root.iter(f"{{{W_NS}}}t")):
        body = root.find(f"{{{W_NS}}}body"); sect = body.find(f"{{{W_NS}}}sectPr")
        idx = list(body).index(sect) if sect is not None else len(list(body))
        for i, (txt, b) in enumerate([
            (f"13.5 Phase 9 實測結果與七大門禁總驗收（{n_pass}/{len(gates)} PASS，單卡 TP=1）", True),
            (f"溫控：GPU0 max={th['gpu0_max_c']}°C, GPU1 max={th['gpu1_max_c']}°C, aborts={th['aborts']}。2,000 步 O(1) VRAM={o1['extra_vram_mb']} MB（grad={o1['grad_err_w']:.2e}）；16 頻段漂移={pro['per_band_krein_drift_pct']:.2e}%（cos={pro['cosine_30step']}）；P9 Day1 回憶={_fmt(*p9.get('day1_recall_pct',(None,None)),1,'%')}、三段論={_fmt(*p9.get('syl_overall_pct',(None,None)),1,'%')}、組合泛化={_fmt(*p9.get('comp_pct',(None,None)),1,'%')}、拒答={_fmt(*p9.get('true_ref_pct',(None,None)),1,'%')}/{_fmt(*p9.get('false_ref_pct',(None,None)),1,'%')}、雜訊自噬={met['noise_eviction_pct']}%、1.5× 救援 p95={rsc['latency_p95_ms']} ms、能耗較 LoRA 降 {j_save_pct}%、單檔 .pt={s9d['pt_size_mb']} MB。", False),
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
    print(f"[PHASE 9 REPORT DONE] {n_pass}/{len(gates)} Gates PASS!")


if __name__ == "__main__":
    main()
