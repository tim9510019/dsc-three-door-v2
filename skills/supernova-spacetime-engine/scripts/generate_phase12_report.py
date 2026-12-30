"""Phase 12 Master Aggregator, 8 Publication Figures, Portable Report & Master Docx Update."""
from __future__ import annotations

import json
import os
import zipfile
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "results/supernova/phase12_spacetime"
FIG_DIR = os.path.join(OUT_DIR, "figures_phase12_spacetime")
THERMAL_LOG = "results/supernova/thermal_log_phase12_spacetime.jsonl"
DOCX_PATH = "SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx"
ARMS = ("arm0_modality_specific", "arm0_flat_byte", "arm1_p12_pytorch", "arm2_supernova_p12")


def _ms(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    arr = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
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
        r = json.loads(l); gs = r.get("gpus", [])
        if len(gs) >= 1: g0.append(float(gs[0].get("temp_c", 0.0)))
        if len(gs) >= 2: g1.append(float(gs[1].get("temp_c", 0.0)))
        if "ABORT" in str(r.get("action", "")).upper(): aborts += 1
    mx0 = max(g0) if g0 else 0.0; mx1 = max(g1) if g1 else 0.0
    return {"samples": len(g0), "gpu0_max_c": round(mx0, 1), "gpu1_max_c": round(mx1, 1), "aborts": aborts, "strict_under_90c": (mx0 < 90.0 and mx1 < 90.0 and aborts == 0), "g0": g0, "g1": g1}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    s12a = json.load(open(os.path.join(OUT_DIR, "stage12a_physics_and_triton.json"), encoding="utf-8"))
    s12b = json.load(open(os.path.join(OUT_DIR, "stage12b_p9_energy_revenge.json"), encoding="utf-8"))
    s12c = json.load(open(os.path.join(OUT_DIR, "stage12c_1d4d_arenas.json"), encoding="utf-8"))
    pre = s12a["preflight"]
    th = _load_thermal()

    agg = {}
    for arm in ARMS:
        rs = [v for v in s12c["runs"].values() if v["arm"] == arm]
        if not rs: continue
        agg[arm] = {
            "n_seeds": len(rs),
            "bwt": _ms([v["bwt"] for v in rs]),
            "avg_final_bpb": _ms([v["avg_final_bpb"] for v in rs]),
            "blind_acc_pct": _ms([v["blind_acc_pct"] for v in rs]),
            "extrap_2d_deg_pct": _ms([v["extrap_2d_deg_pct"] for v in rs]),
            "extrap_3d_deg_pct": _ms([v["extrap_3d_deg_pct"] for v in rs]),
            "black_swan_pct": _ms([v["black_swan_pct"] for v in rs]),
            "elapsed_s": _ms([v["elapsed_s"] for v in rs]),
        }

    def _val(d, k, default):
        v = d.get(k, (None,))[0]
        return default if v is None else float(v)

    a2 = agg.get("arm2_supernova_p12", {})
    a2_bwt = _val(a2, "bwt", 99.0)
    a2_blind = _val(a2, "blind_acc_pct", 0.0)
    a2_e2 = _val(a2, "extrap_2d_deg_pct", 99.0)
    a2_e3 = _val(a2, "extrap_3d_deg_pct", 99.0)
    a2_bs = _val(a2, "black_swan_pct", 0.0)
    g5_j = s12b["mean_joules_per_note"]
    g5_s = s12b["mean_sec_per_note"]
    g5_d1 = s12b["mean_day1_recall_pct"]
    g5_niah16 = s12b.get("mean_niah_16k_pct", 0.0)
    g5_tref = s12b.get("mean_true_refusal_pct", s12b.get("mean_ood_refusal_pct", 0.0))
    g5_fref = s12b.get("mean_false_refusal_pct", 0.0)
    g5_syl = s12b.get("mean_syl_overall_pct", 0.0)
    g5_comp = s12b.get("mean_comp_pct", 0.0)
    g5_sl_err = s12b.get("max_save_load_err", 0.0)
    gates = {
        "G1_subspace_closure_zero": {
            "target": "0.00e+00",
            "metric": f"max_leak={pre['max_closure_leak']:.2e}, 500L_2D={pre['leak_500L_2d']:.2e}",
            "pass": bool(pre["max_closure_leak"] == 0.0 and pre["leak_500L_2d"] == 0.0),
        },
        "G2_triton_grad_speed_rewind": {
            "target": "grad<=1e-4, >=20x, 500L<=5e-4",
            "metric": f"grad={pre['max_grad_err']:.2e}, speed={pre['speedup_triton_vs_pytorch']}x, 500L max={pre['rewind_500L_fp32']:.2e} (p99={pre.get('rewind_500L_fp32_p99', 0.0):.2e}, med={pre.get('rewind_500L_fp32_median', 0.0):.2e})",
            "pass": bool(pre["max_grad_err"] <= 1e-4 and pre["speedup_triton_vs_pytorch"] >= 20.0 and pre["rewind_500L_fp32"] <= 5e-4),
        },
        "G3_1d4d_bwt_and_blind": {
            "target": "BWT<=+0.10 & blind>=95.0%",
            "metric": f"BWT={a2_bwt:+.4f}, blind={a2_blind:.1f}%",
            "pass": bool(a2_bwt <= 0.10 and a2_blind >= 95.0),
        },
        "G4_2x_resolution_extrap": {
            "target": "deg <= 5.0%",
            "metric": f"2D_2x={a2_e2:+.2f}%, 3D_2x={a2_e3:+.2f}%",
            "pass": bool(a2_e2 <= 5.0 and a2_e3 <= 5.0),
        },
        "G5_p9_g7_energy_revenge": {
            "target": "<=8J, <=0.08s, Day1>=95%, Syl>=90%, NIAH16K>=95%, TrueRef>=95%, FalseRef<=2%",
            "metric": f"{g5_j:.2f} J/note, {g5_s:.4f} s/note | Day1={g5_d1:.1f}%, Syl={g5_syl:.1f}%, Comp={g5_comp:.1f}%, NIAH16K={g5_niah16:.1f}%, TrueRef={g5_tref:.1f}%, FalseRef={g5_fref:.1f}%, reload={g5_sl_err:.1e}",
            "pass": bool(g5_j <= 8.0 and g5_s <= 0.08 and g5_d1 >= 95.0 and g5_syl >= 90.0 and g5_niah16 >= 95.0 and g5_tref >= 95.0 and g5_fref <= 2.0),
        },
        "G6_physics_bs_krein": {
            "target": "BS>=95% & Krein<1e-4%",
            "metric": f"BS={a2_bs:.1f}%, area_drift={s12a['krein_drift_pct_fp64']:.2e}%, inner_sync={s12a.get('krein_inner_sync_drift_pct_fp64', 0.0):.2e}%",
            "pass": bool(a2_bs >= 95.0 and s12a["krein_drift_pct_fp64"] < 1e-4),
        },
        "G7_vram32k_and_thermal": {
            "target": "<= 3.5 GB & < 90°C",
            "metric": f"VRAM={pre['vram_32k_gb']:.3f} GB, GPU0={th['gpu0_max_c']}°C, aborts={th['aborts']}",
            "pass": bool(pre["vram_32k_gb"] <= 3.5 and th["strict_under_90c"]),
        },
    }
    master = {"stage12a": s12a, "stage12b": s12b, "stage12c_agg": agg, "thermal": {k: v for k, v in th.items() if k not in ("g0", "g1")}, "go_no_go_gates": gates}
    json.dump(master, open(os.path.join(OUT_DIR, "master_phase12_spacetime_results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # 8 Publication Figures
    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 150})
    cols = {"arm0_modality_specific": "#EF4444", "arm0_flat_byte": "#F59E0B", "arm1_p12_pytorch": "#3B82F6", "arm2_supernova_p12": "#10B981"}
    pa = [a for a in ARMS if a in agg]

    # Fig 1: Exact 6-param gradient error across 1D-4D topologies
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    topos = list(pre["grad_errors_by_topology"].keys())
    params = ("kappa", "bias", "omega_a", "omega_b", "gamma", "decay")
    x = np.arange(len(params)); w = 0.2
    for i, tp in enumerate(topos):
        ax.bar(x + (i - 1.5) * w, [pre["grad_errors_by_topology"][tp][p] for p in params], w, label=tp)
    ax.axhline(1e-4, color="#991B1B", ls="--", label="1e-4 Gate"); ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(params)
    ax.set_title("M12.1/M12.2 Exact Triton vs PyTorch Gradient Error (1D-4D)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig1_triton_exact_gradients_1d4d.png")); plt.close()

    # Fig 2: Triton Speedup vs PyTorch & 32K O(1) VRAM
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].bar(["PyTorch Ref", "M12.1 Triton"], [pre["pytorch_ms"], pre["triton_ms"]], color=["#3B82F6", "#10B981"])
    axes[0].set_title(f"32L H=32 N=1024 Latency ({pre['speedup_triton_vs_pytorch']}x Speedup)"); axes[0].set_ylabel("ms / step")
    axes[1].bar(["P12 32K H=128\nO(1) VRAM"], [pre["vram_32k_gb"]], color="#10B981"); axes[1].axhline(3.5, color="#991B1B", ls="--", label="3.5 GB Gate")
    axes[1].set_title("32K Window Peak VRAM (GB)"); axes[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_triton_speedup_and_32k_vram.png")); plt.close()

    # Fig 3: Phase 9 G7 Energy Revenge (Joules & Seconds per Note)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    c = s12b["comparison"]
    axes[0].bar(["P9 Eager\n(PyTorch)", "Baseline\nLoRA", "M12.4 P12\n(Triton)"], [c["old_p9_eager_joules"], c["baseline_lora_joules"], s12b["mean_joules_per_note"]], color=["#F59E0B", "#EF4444", "#10B981"])
    axes[0].axhline(10.0, color="#991B1B", ls="--", label="10.0 J Gate"); axes[0].set_title("Phase 9 G7 Revenge: Joules / Note"); axes[0].legend()
    axes[1].bar(["P9 Eager", "M12.4 Triton"], [c["old_p9_eager_s"], s12b["mean_sec_per_note"]], color=["#F59E0B", "#10B981"])
    axes[1].axhline(0.08, color="#991B1B", ls="--", label="0.08s Gate"); axes[1].set_title("Ingestion Latency (s / Note)"); axes[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_p9_g7_energy_revenge.png")); plt.close()

    # Fig 4: 1D->2D->3D->4D Zero-Replay BWT & Blind Routing
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    axes[0].bar(pa, [agg[a]["bwt"][0] or 0 for a in pa], color=[cols[a] for a in pa]); axes[0].axhline(0.10, color="#991B1B", ls="--", label="+0.10 Gate")
    axes[0].set_title("Arena 12B: 1D->4D Zero-Replay BWT"); axes[0].legend(); axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(pa, [agg[a]["blind_acc_pct"][0] or 0 for a in pa], color=[cols[a] for a in pa]); axes[1].axhline(95, color="#991B1B", ls="--", label="95% Gate")
    axes[1].set_ylim(0, 112); axes[1].set_title("Cross-Dim Blind Routing (%)"); axes[1].legend(); axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig4_1d4d_bwt_and_blind.png")); plt.close()

    # Fig 5: Zero-Shot 2x Resolution & Framerate Extrapolation
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    axes[0].bar(pa, [agg[a]["extrap_2d_deg_pct"][0] or 0 for a in pa], color=[cols[a] for a in pa]); axes[0].axhline(5.0, color="#991B1B", ls="--", label="+5% Gate")
    axes[0].set_title("2D 16x16 -> 32x32 Extrap Deg (%)"); axes[0].legend(); axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(pa, [agg[a]["extrap_3d_deg_pct"][0] or 0 for a in pa], color=[cols[a] for a in pa]); axes[1].axhline(5.0, color="#991B1B", ls="--", label="+5% Gate")
    axes[1].set_title("3D 8^3 -> 16^3 Extrap Deg (%)"); axes[1].legend(); axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_2x_resolution_extrapolation.png")); plt.close()

    # Fig 6: M12.3 N-D Dynamic Patching Ratios
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ps = s12a["nd_dynamic_patching"]
    ax.bar(list(ps.keys()), [v["compression_ratio"] for v in ps.values()], color="#0EA5E9")
    ax.set_title("M12.3 N-D Dynamic Patching Compression Ratio (P_max=4)"); ax.set_ylabel("Ratio (x)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig6_nd_dynamic_patching.png")); plt.close()

    # Fig 7: Black Swan Retention across 4 Arms
    fig, ax = plt.subplots(figsize=(7.8, 3.5))
    ax.bar(pa, [agg[a]["black_swan_pct"][0] or 0 for a in pa], color=[cols[a] for a in pa]); axes_y = ax.set_ylim(0, 112)
    ax.axhline(95.0, color="#991B1B", ls="--", label="95% Gate"); ax.set_title("100x Black Swan Retention across 1D-4D (%)"); ax.legend(); plt.xticks(rotation=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig7_blackswan_1d4d.png")); plt.close()

    # Fig 8: Thermal Telemetry
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    if th["g0"]:
        xs = np.linspace(0, 100, len(th["g0"])); ds = max(1, len(th["g0"]) // 600)
        ax.plot(xs[::ds], th["g0"][::ds], color="#EF4444", label=f"GPU 0 (max {th['gpu0_max_c']}°C)")
        if th["g1"]: ax.plot(xs[::ds], th["g1"][::ds], color="#3B82F6", label=f"GPU 1 idle (max {th['gpu1_max_c']}°C)")
        ax.axhline(90.0, color="#991B1B", ls="--", label="90°C Redline")
    ax.set_ylim(20, 98); ax.set_title("Phase 12 Single-GPU TP=1 Thermal Trajectory"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig8_tp1_thermal_telemetry.png")); plt.close()

    n_pass = sum(1 for g in gates.values() if g["pass"])
    trows = [f"| `{a}` | {_fmt(*agg[a]['bwt'],4)} | {_fmt(*agg[a]['avg_final_bpb'],3)} | {_fmt(*agg[a]['blind_acc_pct'],1,'%')} | {_fmt(*agg[a]['extrap_2d_deg_pct'],2,'%')} | {_fmt(*agg[a]['extrap_3d_deg_pct'],2,'%')} | {_fmt(*agg[a]['black_swan_pct'],1,'%')} |" for a in pa]
    grows = [f"| `{k}` | {v['target']} | {v['metric']} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in gates.items()]

    md = f"""# SUPERNOVA Phase 12 實驗總報告：無分詞器 1D–4D 統一時空幾何母架構與多頭光錐 Triton 引擎

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `{th['samples']}` 筆，GPU0 最高 `{th['gpu0_max_c']}°C`，GPU1 最高 `{th['gpu1_max_c']}°C`，中止 `{th['aborts']}` 次）。  
**總體門禁結果**：**`{n_pass} / {len(gates)}` Go / No-Go Gates 通過**。

## 一、考場 12A：子空間封閉、精確反向梯度與 Triton 加速
- **定理 7A–7C 高維泄漏**：1D/2D/3D 最大泄漏 **`{pre['max_closure_leak']:.2e}`**（500L `H=128` 2D 泄漏 **`{pre['leak_500L_2d']:.2e}`**）。
- **精確 6 參數梯度誤差（含 `decays.grad` 與 `(1-interf^2)`、`cos_lc` 隱式導數）**：最大值 **`{pre['max_grad_err']:.2e}`**（`<= 1e-4`）。
- **速度與顯存**：`32L H=32 N=1024` 加速 **`{pre['speedup_triton_vs_pytorch']}×`**（`{pre['triton_ms']} ms` vs `{pre['pytorch_ms']} ms`）；`32K` 視窗 `H=128` 峰值顯存 **`{pre['vram_32k_gb']:.3f} GB`**；500L FP32 倒帶 **`{pre['rewind_500L_fp32']:.2e}`**。

![Gradients](figures_phase12_spacetime/fig1_triton_exact_gradients_1d4d.png)
![Speedup & VRAM](figures_phase12_spacetime/fig2_triton_speedup_and_32k_vram.png)
![Dynamic Patching](figures_phase12_spacetime/fig6_nd_dynamic_patching.png)

## 二、考場 12B（M12.4）：Phase 9 G7 能耗復仇（7 日 Zero-Replay）
- **單條吸收能耗**：`{s12b['mean_joules_per_note']:.2f} J/note`（原版 P9 Eager `{c['old_p9_eager_joules']:.2f} J`、LoRA `{c['baseline_lora_joules']:.2f} J`，較 LoRA 省 **`{c['energy_ratio_vs_lora']}×`**）。
- **單條吸收耗時**：`{s12b['mean_sec_per_note']:.4f} s/note`（較原版 P9 加速 **`{c['speedup_vs_old_p9']}×`**）｜Day 1 嚴格續寫回憶率：**`{g5_d1:.1f}%`**｜三段論總準確率：**`{g5_syl:.1f}%`**｜跨句組合：**`{g5_comp:.1f}%`**｜16K NIAH：**`{g5_niah16:.1f}%`**｜真拒答/誤殺：**`{g5_tref:.1f}% / {g5_fref:.1f}%`**｜跨日重載誤差：**`{g5_sl_err:.1e}`**。

![Energy Revenge](figures_phase12_spacetime/fig3_p9_g7_energy_revenge.png)

## 三、考場 12B/12C：`1D → 2D → 3D → 4D` 四臂大考與 `2×` 解析度零樣本外推
| 組別（3 Seeds） | BWT | Avg BPB | 跨維度盲切 | 2D `2×` 退化 | 3D `2×` 退化 | 100× 黑天鵝 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(trows)}

![BWT & Blind](figures_phase12_spacetime/fig4_1d4d_bwt_and_blind.png)
![2x Extrap](figures_phase12_spacetime/fig5_2x_resolution_extrapolation.png)
![Black Swan](figures_phase12_spacetime/fig7_blackswan_1d4d.png)
![Thermal](figures_phase12_spacetime/fig8_tp1_thermal_telemetry.png)

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
{chr(10).join(grows)}
"""
    open(os.path.join(OUT_DIR, "SUPERNOVA_PHASE12_SPACETIME_REPORT.md"), "w", encoding="utf-8").write(md)

    # Idempotent Master Docx Update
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
    to_remove = []
    in_s16 = False
    for child in list(body):
        if child.tag == f"{{{W_NS}}}sectPr":
            break
        txt = "".join(t.text or "" for t in child.iter(f"{{{W_NS}}}t"))
        if txt.startswith("十六、Phase 12"):
            in_s16 = True
        if in_s16:
            to_remove.append(child)
    for child in to_remove:
        body.remove(child)
    sect = body.find(f"{{{W_NS}}}sectPr")
    idx = list(body).index(sect) if sect is not None else len(list(body))
    for i, (txt, b, sz, col) in enumerate([
        ("十六、Phase 12：無分詞器 1D–4D 統一時空幾何母架構與多頭光錐 Triton 引擎（M12.1–M12.4）", True, 24, "111827"),
        ("核心設計：統一 (raw_bytes, coords_4d, dim_mask) 張量協議、嚴格因果可插拔 MetricNeighborProvider、H×4D 本徵基底 Triton 核心（修正 cos_lc 隱式導數、decays.grad、(1-interf^2) 與反向梯度別名覆寫）、Lean 4 定理 7A–7C 零泄漏、Δφ_ctrl 外力控制插座與 NDDynamicPatcher。", False, 19, "1F2937"),
        (f"16.5 Phase 12 實測結果與七大門禁總驗收（{n_pass}/{len(gates)} PASS，單卡 TP=1）", True, 22, "065F46" if n_pass == len(gates) else "1F2937"),
        (f"溫控：GPU0 max={th['gpu0_max_c']}°C, GPU1 max={th['gpu1_max_c']}°C, aborts={th['aborts']}。洩漏={pre['max_closure_leak']:.2e}；梯度誤差={pre['max_grad_err']:.2e}；加速={pre['speedup_triton_vs_pytorch']}x；32K VRAM={pre['vram_32k_gb']:.3f} GB；Phase 9 G7 能耗復仇={s12b['mean_joules_per_note']:.2f} J/note（{s12b['mean_sec_per_note']:.4f} s/note）；1D→4D BWT={_fmt(*a2.get('bwt',(None,None)),4)}、盲切={_fmt(*a2.get('blind_acc_pct',(None,None)),1,'%')}、2× 外推 2D={_fmt(*a2.get('extrap_2d_deg_pct',(None,None)),2,'%')} / 3D={_fmt(*a2.get('extrap_3d_deg_pct',(None,None)),2,'%')}。", False, 19, "1F2937"),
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
    print(f"[PHASE 12 REPORT DONE] {n_pass}/{len(gates)} Gates PASS!", flush=True)


if __name__ == "__main__":
    main()
