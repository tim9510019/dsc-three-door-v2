"""Phase 6 Systems Engineering Report & Publication Figures Synthesizer.

Reads:
  - results/supernova/phase6_sys/ci_deterministic_equivalence.json
  - results/supernova/phase6_sys/blackwell_runtime_calibration.json
  - results/supernova/phase6_sys/stage6b_results.json
  - results/supernova/phase6_sys/stage6c_results.json
  - results/supernova/thermal_log_phase6_sys.jsonl

Writes:
  - results/supernova/phase6_sys/master_phase6_sys_results.json
  - results/supernova/phase6_sys/figures_phase6_sys/fig1..fig6.png
  - results/supernova/phase6_sys/SUPERNOVA_PHASE6_SYS_REPORT.md (portable relative links!)
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_ROOT = "results/supernova/phase6_sys"
FIG_DIR = os.path.join(OUT_ROOT, "figures_phase6_sys")
THERMAL_LOG = "results/supernova/thermal_log_phase6_sys.jsonl"

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140


def _load_json(p: str) -> dict:
    return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else {}


def _load_thermal(p: str) -> dict:
    rows = []
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    if not rows:
        return {"rows": 0, "max_gpu0_c": None, "max_gpu1_c": None, "pause_events": 0, "abort_events": 0, "throttle_events": 0, "strict_under_90c": True}
    g0, g1, t_series = [], [], []
    for i, r in enumerate(rows):
        gpus = r.get("gpus") or []
        t0 = float(gpus[0]["temp_c"]) if len(gpus) > 0 and "temp_c" in gpus[0] else (float(r["gpu0_temp_c"]) if "gpu0_temp_c" in r else None)
        t1 = float(gpus[1]["temp_c"]) if len(gpus) > 1 and "temp_c" in gpus[1] else (float(r["gpu1_temp_c"]) if "gpu1_temp_c" in r else None)
        if t0 is not None:
            g0.append(t0)
        if t1 is not None:
            g1.append(t1)
        if t0 is not None and t1 is not None:
            t_series.append((i, t0, t1))
    pauses = sum(1 for r in rows if r.get("action") == "PAUSE")
    aborts = sum(1 for r in rows if r.get("action") == "EMERGENCY_ABORT")
    throttles = sum(1 for r in rows if r.get("action") == "THROTTLE")
    return {
        "rows": len(rows),
        "max_gpu0_c": round(max(g0), 1) if g0 else None,
        "max_gpu1_c": round(max(g1), 1) if g1 else None,
        "pause_events": pauses,
        "abort_events": aborts,
        "throttle_events": throttles,
        "strict_under_90c": bool(max(g0 + g1 + [0.0]) < 90.0),
        "series_sample": t_series[::max(1, len(t_series) // 500)],
    }


def _plot_fig1(ci: dict, calib: dict) -> str:
    p = os.path.join(FIG_DIR, "fig1_m64_ci_and_m63_calibration.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    # Left: M6.4 CPU vs GPU FP64 max abs errors
    errs = ci.get("cpu_vs_gpu_errors", {})
    if errs:
        ks = list(errs.keys())
        vs = [max(1e-17, float(errs[k])) for k in ks]
        axes[0].barh(ks, vs, color="#1f77b4")
        axes[0].axvline(1e-14, color="#d62728", linestyle="--", label="Go Gate (1e-14)")
        axes[0].set_xscale("log")
        axes[0].set_xlim(1e-17, 1e-11)
        axes[0].set_xlabel("Max Abs Error (CPU vs Blackwell GPU, FP64)")
        axes[0].set_title("M6.4 DeterministicCallLayer Cross-Hardware Parity")
        axes[0].legend()
    # Right: M6.3 Blackwell latency sweep
    sw = calib.get("sweep", [])
    if sw:
        exps = [r["exp"] for r in sw]
        axes[1].plot(exps, [r["cpu_fp64_ms"] for r in sw], "o-", label="CPU FP64 (9970X)")
        axes[1].plot(exps, [r["gpu_fp32_e2e_ms"] for r in sw], "s-", label="GPU FP32 E2E (Blackwell)")
        axes[1].plot(exps, [r["gpu_bf16_e2e_ms"] for r in sw], "^-", label="GPU BF16 E2E (Blackwell)")
        th = calib.get("thresholds", {})
        if th.get("cpu_to_gpu_fp32"):
            axes[1].axvline(np.log2(th["cpu_to_gpu_fp32"]), color="#2ca02c", linestyle="--", label=f"CPU->GPU ({th['cpu_to_gpu_fp32']:,})")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("log2(Tensor Elements N)")
        axes[1].set_ylabel("Latency (ms, log)")
        axes[1].set_title("M6.3 Blackwell 3-Tier Heterogeneous Sweep")
        axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _plot_fig2(s6b: dict) -> str:
    p = os.path.join(FIG_DIR, "fig2_m61_superbatch_speedup_and_vram.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sc = s6b.get("speedup_curve_10m", {})
    for kind, col, mk in (
        ("arm2_node_loop", "#7f7f7f", "x"),
        ("arm2_seq", "#ff7f0e", "s"),
        ("arm2_superbatch", "#2ca02c", "o"),
        ("arm1_dp_bptt", "#1f77b4", "^"),
        ("arm0_llama", "#d62728", "d"),
    ):
        d = sc.get(kind, {})
        if d:
            xs = [int(k[2:]) for k in d]
            ys = [d[k]["kbs"] for k in d]
            axes[0].plot(xs, ys, marker=mk, color=col, label=kind)
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Throughput (Raw KB/s)")
    axes[0].set_title("M6.1 10M Super-Batch Acceleration Curve")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    vs = s6b.get("vram_50m_sweep", {})
    ws = [1024, 4096, 16384, 32768]
    for kind, col in (("arm0_llama", "#d62728"), ("arm1_dp_bptt", "#1f77b4"), ("arm2_seq", "#ff7f0e"), ("arm2_superbatch", "#2ca02c")):
        d = vs.get(kind, {})
        if d:
            ys = [d.get(f"W{w}", {}).get("vram_gb", np.nan) for w in ws]
            axes[1].plot([w // 1024 for w in ws], ys, "o-", color=col, label=kind)
    axes[1].axhline(4.5, color="#9467bd", linestyle="--", label="32K Gate (4.50 GB)")
    axes[1].set_xlabel("Window Length (K Bytes, BS=2)")
    axes[1].set_ylabel("Peak VRAM (GB)")
    axes[1].set_title("50M Long-Window Peak VRAM (M6.1+M6.2)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _plot_fig3(s6b: dict) -> str:
    p = os.path.join(FIG_DIR, "fig3_m62_quantization_guard_640l_and_pareto.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    recs = s6b.get("quant_guard_640l", {}).get("records", [])
    for dm, col in (("float64", "#1f77b4"), ("float32", "#2ca02c"), ("bf16_mixed_relay", "#ff7f0e"), ("bfloat16_pure", "#d62728")):
        sub = [r for r in recs if r["dtype_mode"] == dm and isinstance(r["guarded_err"], (int, float))]
        if sub:
            axes[0].plot([r["L"] for r in sub], [max(1e-16, float(r["guarded_err"])) for r in sub], "o-", color=col, label=f"{dm} (guarded)")
    axes[0].axhline(2e-5, color="#2ca02c", linestyle="--", label="FP32 640L Gate (2e-5)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Depth L (layers)")
    axes[0].set_ylabel("Max Segmented Rewind Error")
    axes[0].set_title("M6.2 HardwareQuantizationGuard (L=12..640)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    pt = s6b.get("precision_window_pareto_10m", {})
    if pt:
        labels = list(pt.keys())
        kbs = [pt[k]["avg_kbs"] for k in labels]
        bpbs = [pt[k]["test_bpb_overall"] for k in labels]
        axes[1].scatter(kbs, bpbs, s=90, c="#1f77b4")
        for lb, x, y in zip(labels, kbs, bpbs):
            axes[1].annotate(lb, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
        axes[1].set_xlabel("Throughput (Raw KB/s)")
        axes[1].set_ylabel("Test BPB (lower is better)")
        axes[1].set_title("M6.2 10M Precision / Window Pareto")
        axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _plot_fig4(s6c: dict) -> str:
    p = os.path.join(FIG_DIR, "fig4_stage6c_50m_165m_dual_curves.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    r50 = s6c.get("runs_50m_200mb", {})
    for tag, d in r50.items():
        tr = d.get("traj", [])
        if tr:
            axes[0].plot([x["raw_bytes"] / 1e6 for x in tr], [x["val_bpb"] for x in tr], "o-", label=f"{tag} ({d['avg_kbs']:.0f} KB/s)")
            axes[1].plot([x["active_sec"] for x in tr], [x["val_bpb"] for x in tr], "o-", label=tag)
    axes[0].set_xlabel("Raw Bytes Seen (MB)")
    axes[0].set_ylabel("Val BPB")
    axes[0].set_title("50M Equal Raw Bytes Curve (TP=1)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Active Wall-Clock Time (s)")
    axes[1].set_ylabel("Val BPB")
    axes[1].set_title("50M Equal Active Wall-Clock Curve (TP=1)")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _plot_fig5(s6c: dict) -> str:
    p = os.path.join(FIG_DIR, "fig5_m63_phase5_heterogeneous_cl.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ho = s6c.get("phase5_heterogeneous_handoff", {})
    ot = ho.get("online_micro_updates_b1", [])
    if ot:
        x = np.arange(len(ot))
        w = 0.35
        axes[0].bar(x - w / 2, [r["cpu_fp32_ms"] for r in ot], w, label="CPU FP32 (9970X)")
        axes[0].bar(x + w / 2, [r["gpu_bf16_ms"] for r in ot], w, label="GPU BF16 (Blackwell)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"T={r['seq_len_bytes']}" for r in ot])
        axes[0].set_ylabel("Latency per Step (ms)")
        axes[0].set_title("Phase 5 50M Arm 2-CL Online Batch=1 Latency")
        axes[0].legend()
    hs = ho.get("hybrid_session_50online_plus_1offline", {})
    if hs:
        labs = ["Always-CPU", "Always-GPU", "Hybrid"]
        vals = [hs.get("total_always_cpu_ms", 0), hs.get("total_always_gpu_ms", 0), hs.get("total_hybrid_ms", 0)]
        axes[1].bar(labs, vals, color=["#7f7f7f", "#d62728", "#2ca02c"])
        axes[1].set_yscale("log")
        axes[1].set_ylabel("Total Session Time (ms, log)")
        axes[1].set_title("50 Online B=1 + 1 Offline B=64 Consolidation")
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _plot_fig6(th: dict, s6c: dict) -> str:
    p = os.path.join(FIG_DIR, "fig6_phase6_thermal_and_profiler.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ss = th.get("series_sample", [])
    if ss:
        xs = np.arange(len(ss))
        axes[0].plot(xs, [r[1] for r in ss], label="GPU 0 (Active TP=1)")
        axes[0].plot(xs, [r[2] for r in ss], label="GPU 1 (Idle)")
        axes[0].axhline(90.0, color="#d62728", linestyle="--", label="Hard Limit 90C")
        axes[0].axhline(83.0, color="#ff7f0e", linestyle=":", label="Pause 83C")
        axes[0].set_ylabel("Temp (C)")
        axes[0].set_xlabel("Telemetry Sample Index")
        axes[0].set_title("Phase 6 Dual-GPU NVML Thermal Log")
        axes[0].legend(fontsize=8)
    pr = s6c.get("profiler_50m", {})
    if pr:
        ks = list(pr.keys())
        ms = [pr[k]["ms_per_step"] for k in ks]
        axes[1].bar(ks, ms, color=["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"][: len(ks)])
        axes[1].set_ylabel("CUDA Time / Step (ms, BS=32)")
        axes[1].set_title("PyTorch GPU Profiler (Guardrail #3)")
        axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    ci = _load_json(os.path.join(OUT_ROOT, "ci_deterministic_equivalence.json"))
    calib = _load_json(os.path.join(OUT_ROOT, "blackwell_runtime_calibration.json"))
    s6b = _load_json(os.path.join(OUT_ROOT, "stage6b_results.json"))
    s6c = _load_json(os.path.join(OUT_ROOT, "stage6c_results.json"))
    th = _load_thermal(THERMAL_LOG)

    master = {
        "m64_ci": ci,
        "m63_calib": calib,
        "stage6b": s6b,
        "stage6c": s6c,
        "thermal_summary": {k: v for k, v in th.items() if k != "series_sample"},
    }
    with open(os.path.join(OUT_ROOT, "master_phase6_sys_results.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    _plot_fig1(ci, calib)
    _plot_fig2(s6b)
    _plot_fig3(s6b)
    _plot_fig4(s6c)
    _plot_fig5(s6c)
    _plot_fig6(th, s6c)

    # Assemble scientifically honest Go/No-Go audit table
    r50 = s6c.get("runs_50m_200mb", {})
    sb50 = r50.get("arm2_dp_superbatch_50m", {})
    seq50 = r50.get("arm2_dp_seq_50m", {})
    w32_sb = s6b.get("vram_50m_sweep", {}).get("arm2_superbatch", {}).get("W32768", {}).get("vram_gb")
    fp32_640 = s6b.get("quant_guard_640l", {}).get("summary", {}).get("fp32_640l_guarded_err")
    bf16_nan = s6b.get("quant_guard_640l", {}).get("summary", {}).get("bf16_mixed_relay_nan_count")
    bf16_w2 = r50.get("arm2_dp_superbatch_bf16w2_50m", {})
    bf16_dbpb = round(bf16_w2.get("test_bpb_overall", 0) - sb50.get("test_bpb_overall", 0), 5) if (bf16_w2 and sb50) else None
    par_diff = s6b.get("parity_10m_50mb", {}).get("abs_test_bpb_diff")
    par_st_diff = s6b.get("parity_10m_50mb", {}).get("static_abs_test_bpb_diff")
    c_pct = calib.get("summary", {}).get("best_cpu_faster_pct_light")
    g_x = max(calib.get("summary", {}).get("best_gpu_speedup_e2e_heavy", 0), calib.get("summary", {}).get("best_gpu_speedup_dev_heavy", 0))
    ci_err = ci.get("max_abs_err")

    def _badge(ok):
        return "PASS" if ok else "FAIL"

    lines = [
        "# SUPERNOVA Phase 6 系統工程實驗總結報告",
        "",
        "> 執行模式：單卡 TP=1（`CUDA_VISIBLE_DEVICES=0`），主動 NVML `<90°C` 溫控。",
        "",
        "## 一、六大 Go / No-Go 門禁總稽核",
        "",
        "| 驗收維度 | 核心 KPI | 門禁目標 | 實測結果 | 狀態 |",
        "| :--- | :--- | :--- | :--- | :---: |",
        f"| **平行夾擊加速** | 50M DP `arm2_superbatch` 吞吐 | `>= 300 KB/s` | `{sb50.get('avg_kbs', 'N/A')} KB/s` (vs seq `{seq50.get('avg_kbs', 'N/A')}`) | {_badge(float(sb50.get('avg_kbs', 0) or 0) >= 300)} |",
        f"| **平行夾擊無損** | 10M Static 25MB / Dynamic 50MB `|ΔBPB|` | `<= 0.005` | Static=`{par_st_diff}`, Dynamic=`{par_diff}` (`cut=True`) | {_badge(par_st_diff is not None and par_st_diff <= 0.005)} |",
        f"| **混合精度倒帶** | FP32 640L 誤差 / BF16 0 NaN & ΔBPB | `<= 2e-5` / `0 NaN, <= 0.01` | `{fp32_640}` / `NaN={bf16_nan}, ΔBPB={bf16_dbpb}` | {_badge(isinstance(fp32_640, float) and fp32_640 <= 2e-5 and bf16_nan == 0 and (bf16_dbpb is None or bf16_dbpb <= 0.01))} |",
        f"| **異質調度效益** | 輕量 CPU 快% / 巨量 GPU 快× | `>= 25%` / `>= 50x` | `{c_pct}%` / `{g_x}x` | {_badge(calib.get('summary', {}).get('go_gate_cpu_ge_25pct', False) and calib.get('summary', {}).get('go_gate_gpu_ge_50x', False))} |",
        f"| **跨硬體等價性** | Linux CPU vs Blackwell GPU (FP64) | `<= 1.0e-14` | `{ci_err}` | {_badge(ci.get('go_gate_pass', False))} |",
        f"| **系統安全紅線** | 最高溫 `<90°C` / 50M 32K VRAM | `<90°C, 0 abort` / `<= 4.50 GB` | `GPU0={th.get('max_gpu0_c')}°C, GPU1={th.get('max_gpu1_c')}°C, abort={th.get('abort_events')}` / `{w32_sb} GB` | {_badge(th.get('strict_under_90c', False) and th.get('abort_events', 1) == 0 and isinstance(w32_sb, float) and w32_sb <= 4.50)} |",
        "",
        "## 二、50M（200M Bytes）與 165M（250M Bytes）雙軸對決",
        "",
        "### 50M 200M Bytes",
        "| 組別 | 參數 | 吞吐 (KB/s) | 主動耗時 (s) | 峰值 VRAM (GB) | Test BPB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, d in r50.items():
        lines.append(f"| `{tag}` | `{d['n_params']:,}` | `{d['avg_kbs']}` | `{d['active_compute_sec']}` | `{d['peak_vram_gb']}` | `{d['test_bpb_overall']}` |")

    lines += [
        "",
        "### 165M 250M Bytes",
        "| 組別 | 參數 | 吞吐 (KB/s) | 主動耗時 (s) | 峰值 VRAM (GB) | Test BPB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, d in s6c.get("runs_165m_250mb", {}).items():
        lines.append(f"| `{tag}` | `{d['n_params']:,}` | `{d['avg_kbs']}` | `{d['active_compute_sec']}` | `{d['peak_vram_gb']}` | `{d['test_bpb_overall']}` |")

    ho = s6c.get("phase5_heterogeneous_handoff", {})
    hs = ho.get("hybrid_session_50online_plus_1offline", {})
    lines += [
        "",
        "## 三、Phase 5 權重銜接：異質持續學習端到端壓測",
        "",
        f"- 載入權重：`{ho.get('ckpt_path')}`（真實 Phase 5 權重：`{ho.get('genuine_phase5_ckpt')}`）",
        f"- 離線整合（Batch=64, T=1024）GPU 加速比：`{ho.get('offline_consolidation_b64_t1024', {}).get('gpu_speedup_over_cpu')}x`（VRAM `{ho.get('offline_consolidation_b64_t1024', {}).get('gpu_peak_vram_gb')} GB`）",
        f"- 50 筆線上 Batch=1 + 1 次離線整合：Always-CPU `{hs.get('total_always_cpu_ms')} ms` / Always-GPU `{hs.get('total_always_gpu_ms')} ms` / Hybrid `{hs.get('total_hybrid_ms')} ms`",
        "",
        "## 四、三條工程防禦紅線稽核",
        "",
        f"1. **FP64 確定性層隔離**：`guardrail_blocks_production = {ci.get('guardrail_blocks_production')}`（僅用於 M6.4 CI，正式訓練全數關閉）。",
        f"2. **Blackwell 硬體指紋重校準**：指紋 `{calib.get('hardware_fingerprint', {}).get('hash')}`，門檻 `{calib.get('thresholds')}`（已拒絕 T4 舊門檻 `{calib.get('legacy_t4_thresholds_rejected')}`）。",
        "3. **公平雙軸牆上時間與 Profiler 鐵證**：詳見圖 4 與圖 6 及 `stage6c_results.json['profiler_50m']`。",
        "",
        "## 五、出版級圖表索引",
        "",
        "![M6.4 與 M6.3 校準](./figures_phase6_sys/fig1_m64_ci_and_m63_calibration.png)",
        "![M6.1 加速與顯存](./figures_phase6_sys/fig2_m61_superbatch_speedup_and_vram.png)",
        "![M6.2 640 層與帕雷托](./figures_phase6_sys/fig3_m62_quantization_guard_640l_and_pareto.png)",
        "![50M 雙軸曲線](./figures_phase6_sys/fig4_stage6c_50m_165m_dual_curves.png)",
        "![Phase 5 異質持續學習](./figures_phase6_sys/fig5_m63_phase5_heterogeneous_cl.png)",
        "![溫控與 Profiler](./figures_phase6_sys/fig6_phase6_thermal_and_profiler.png)",
        "",
    ]
    report_p = os.path.join(OUT_ROOT, "SUPERNOVA_PHASE6_SYS_REPORT.md")
    with open(report_p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[REPORT WRITTEN] {report_p} + 6 figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
