#!/usr/bin/env python3
"""Synthesize First-Principles, Stress Bench, Task Benchmark, Activation Telemetry,
and Parameter Audit JSONs into a structured Deep-Dive Diagnostic Report (.md).
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def _load(path: Optional[str]) -> Optional[Dict]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt(v, fmt=".4g"):
    if v is None:
        return "N/A"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    if isinstance(v, (int, float)):
        return format(v, fmt)
    return str(v)


def main():
    parser = argparse.ArgumentParser(description="Generate DSC Deep-Dive Diagnostic Dossier.")
    parser.add_argument("--first-principles", type=str, default=None)
    parser.add_argument("--stress", type=str, default=None)
    parser.add_argument("--benchmark", type=str, default=None)
    parser.add_argument("--act-primary", type=str, default=None)
    parser.add_argument("--act-baseline", type=str, default=None)
    parser.add_argument("--param-primary", type=str, default=None)
    parser.add_argument("--param-baseline", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    fp = _load(args.first_principles)
    stress = _load(args.stress)
    bench = _load(args.benchmark)
    act_p = _load(args.act_primary)
    act_b = _load(args.act_baseline)
    par_p = _load(args.param_primary)
    par_b = _load(args.param_baseline)

    flags: List[str] = []
    strengths: List[str] = []
    weaknesses: List[str] = []
    next_steps: List[str] = []
    lines: List[str] = []

    lines.append("# DSC 新架構 vs 傳統架構 Deep-Dive 綜合診斷報告")
    lines.append(f"\n> 生成時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    if bench and "hardware" in bench:
        hw = bench["hardware"]
        lines.append(f"> 實驗硬體：{hw.get('gpu_name', 'N/A')} | PyTorch {hw.get('torch_version', 'N/A')}\n")

    # 1. Task Benchmark Summary
    if bench:
        lines.append("## 1. 任務性能與硬體效率對比（Task Benchmark）\n")
        task = bench["config"].get("task", "unknown")
        lines.append(f"- **測試任務**：`{task}`（Epochs={bench['config'].get('epochs')}）\n")
        lines.append("| 模型架構 | 參數量 | 狀態 | Best Val | Final Val | OOD 極值/偏移 | Peak VRAM (MB) | 吞吐 (samp/s) |")
        lines.append("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for r in bench["results"]:
            lines.append(
                f"| `{r['model_name']}` | {r['params']:,} | {'DIVERGED' if r['diverged'] else 'OK'} | "
                f"{_fmt(r['best_val_metric'])} | {_fmt(r['final_val_metric'])} | "
                f"{_fmt(r['ood_metric'])} | {_fmt(r['peak_vram_mb'], '.1f')} | {_fmt(r['throughput_samples_s'], '.0f')} |"
            )
        lines.append("")

        # Automated comparative heuristics
        dsc_rows = [r for r in bench["results"] if "Dual" in r["model_name"] or "DSC" in r["model_name"]]
        std_rows = [r for r in bench["results"] if r not in dsc_rows]
        if dsc_rows and std_rows:
            lower_better = (task == "fc_extreme")
            valid_dsc = [r for r in dsc_rows if not r["diverged"]]
            valid_std = [r for r in std_rows if not r["diverged"]]
            if valid_dsc and valid_std:
                best_dsc = min(valid_dsc, key=lambda r: r["best_val_metric"]) if lower_better else max(valid_dsc, key=lambda r: r["best_val_metric"])
                best_std = min(valid_std, key=lambda r: r["best_val_metric"]) if lower_better else max(valid_std, key=lambda r: r["best_val_metric"])
                dsc_better = (best_dsc["best_val_metric"] < best_std["best_val_metric"]) if lower_better else (best_dsc["best_val_metric"] > best_std["best_val_metric"])
                if dsc_better:
                    strengths.append(f"在 `{task}` 驗證指標上，`{best_dsc['model_name']}` ({_fmt(best_dsc['best_val_metric'])}) 優於最佳傳統基線 `{best_std['model_name']}` ({_fmt(best_std['best_val_metric'])})。")
                else:
                    weaknesses.append(f"在 `{task}` 驗證指標上，`{best_dsc['model_name']}` ({_fmt(best_dsc['best_val_metric'])}) 暫時落後傳統基線 `{best_std['model_name']}` ({_fmt(best_std['best_val_metric'])})。")
                # Check OOD win against the best OOD traditional baseline (not just best in-dist baseline)
                ood_dsc_rows = [r for r in valid_dsc if isinstance(r.get("ood_metric"), (int, float)) and math.isfinite(r["ood_metric"])]
                ood_std_rows = [r for r in valid_std if isinstance(r.get("ood_metric"), (int, float)) and math.isfinite(r["ood_metric"])]
                if ood_dsc_rows and ood_std_rows:
                    best_ood_dsc = min(ood_dsc_rows, key=lambda r: r["ood_metric"]) if lower_better else max(ood_dsc_rows, key=lambda r: r["ood_metric"])
                    best_ood_std = min(ood_std_rows, key=lambda r: r["ood_metric"]) if lower_better else max(ood_std_rows, key=lambda r: r["ood_metric"])
                    d_ood, s_ood = best_ood_dsc["ood_metric"], best_ood_std["ood_metric"]
                    ood_win = (d_ood < s_ood) if lower_better else (d_ood > s_ood)
                    if ood_win:
                        strengths.append(f"在 OOD 極端尺度/偏移測試中，`{best_ood_dsc['model_name']}` ({_fmt(d_ood)}) 勝出最佳傳統基線 `{best_ood_std['model_name']}` ({_fmt(s_ood)})。")
                    else:
                        weaknesses.append(f"在 OOD 極端偏移/離群測試中，`{best_ood_dsc['model_name']}` ({_fmt(d_ood)}) 弱於 `{best_ood_std['model_name']}` ({_fmt(s_ood)})，建議對輸入尖峰加入對數壓縮或雙尺度門控保護。")
                # Throughput check
                if best_dsc["throughput_samples_s"] < 0.7 * best_std["throughput_samples_s"]:
                    weaknesses.append(f"`{best_dsc['model_name']}` 吞吐率（{best_dsc['throughput_samples_s']:.0f} samp/s）低於 `{best_std['model_name']}`（{best_std['throughput_samples_s']:.0f} samp/s），需優化算子融合或減少正交反射步數。")

    # 2. Extreme-Value & Ultra-Deep Stress Summary
    if stress:
        lines.append("## 2. 極值壓力測試與超深無正規化記憶體剖析\n")
        ext = stress.get("extreme_scale_stress", [])
        models_seen = list(dict.fromkeys(r["model"] for r in ext))
        lines.append("| 模型 | 通過的統一尺度 ($10^0\\sim 10^8$) | 5% 離群尖峰 ($10^4$) | $10^6$ 尺度保留比 (out/in) |")
        lines.append("| :--- | :--- | :---: | ---: |")
        for m in models_seen:
            uni = [r for r in ext if r["model"] == m and r["mode"] == "uniform_scale"]
            passed = ", ".join(f"{r['input_scale']:.0e}" for r in uni if r["status"] == "PASS") or "NONE"
            sp = next((r for r in ext if r["model"] == m and r["mode"] == "cauchy_5pct_spike" and r["input_scale"] == 1e4), None)
            r6 = next((r for r in uni if r["input_scale"] == 1e6), None)
            lines.append(
                f"| `{m}` | {passed} | {sp['status'] if sp else 'N/A'} | "
                f"{_fmt(r6['out_to_in_std_ratio'], '.2e') if (r6 and r6['status']=='PASS') else 'FAIL'} |"
            )
        lines.append("")

        ud = stress.get("ultradeep_vram_grad", [])
        if ud:
            lines.append("### 超深層 VRAM 與梯度傳播（Standard vs Reversible O(1) Memory）\n")
            lines.append("| 深度 L | 模型 | 狀態 | 單步耗時 (ms) | Peak VRAM (MB) | 首末層梯度比 |")
            lines.append("| ---: | :--- | :---: | ---: | ---: | ---: |")
            for r in ud:
                lines.append(
                    f"| {r['depth']} | `{r['model']}` | {r['status']} | "
                    f"{_fmt(r.get('step_ms'), '.2f')} | {_fmt(r.get('peak_vram_mb'), '.1f')} | "
                    f"{_fmt(r.get('first_to_last_grad_ratio'), '.2e')} |"
                )
            lines.append("")
            # Check Reversible VRAM savings at max depth
            max_d = max(r["depth"] for r in ud)
            std_ag = next((r for r in ud if r["depth"] == max_d and r["model"] == "DSC_StandardAutograd" and r["status"] == "PASS"), None)
            rev_ag = next((r for r in ud if r["depth"] == max_d and r["model"] == "DSC_ReversibleO1Mem" and r["status"] == "PASS"), None)
            if std_ag and rev_ag and rev_ag["peak_vram_mb"] < 0.75 * std_ag["peak_vram_mb"]:
                ratio = std_ag["peak_vram_mb"] / max(rev_ag["peak_vram_mb"], 1e-6)
                flags.append(f"**[GREEN] Reversible VRAM 優勢**：在深度 L={max_d}，可逆反傳將 Peak VRAM 由 {std_ag['peak_vram_mb']:.1f} MB 壓低至 {rev_ag['peak_vram_mb']:.1f} MB（節省 {ratio:.2f}x）。")
                strengths.append(f"精確可逆反向傳播在 L={max_d} 層實測節省 {ratio:.2f}x 顯存，大幅擴展 1080 Ti (11 GB) 的可訓練深度。")

    # 3. First-Principles Conservation & Mantissa Masking
    if fp:
        lines.append("## 3. 底層數學守恆與浮點數精度界線\n")
        for r in fp.get("linear_o_n_n", []):
            if r.get("catastrophic_cancellation_warning"):
                flags.append(f"**[RED] 災難性抵銷警示**：`{r['regime']}` ({r['dtype']}) 在 max_E={_fmt(r['max_sector_energy'], '.2e')} 時 Krein 漂移達 {_fmt(r['max_Q_drift'], '.2e')}。")
        masked = [r for r in fp.get("float32_dual_door_extreme", []) if r.get("mantissa_masked")]
        if masked:
            acts = sorted(set(r["activation"] for r in masked))
            flags.append(f"**[YELLOW] FP32 尾數遮蔽偵測**：激活函數 `{acts}` 在高輸入尺度下非線性更新與載波比值 `< 1e-6`，大尺度特徵會被 FP32 捨入遮蔽。")
            next_steps.append("對跨數量級極值輸入優先採用一次齊次奇對稱激活（`scale_eq_odd`）或雙尺度門控耦合，避免 `tanh`/`asinh` 在 $10^8$ 處產生尾數遮蔽。")
        lines.append(f"- $J$-對合分解重建誤差：`{_fmt(fp['j_involution']['recon_err'], '.2e')}`\n")
        lines.append(f"- 純整數雙門 4 層 Bit-Exact 可逆性：`{fp['integer_dual_door']['bit_exact_reversible']}`（4 層位元成長指數 log10：`{[g['approx_log10'] for g in fp['integer_dual_door']['growth']]}`）\n")

    # 4. Activation Telemetry Diagnosis
    if act_p:
        lines.append("## 4. Activation 分布與表徵幾何剖析\n")
        p_layers = act_p["primary"]["layers"]
        final_eff_r = p_layers[-2]["normalized_effective_rank"] if len(p_layers) >= 2 else p_layers[-1]["normalized_effective_rank"]
        max_kurt = max(r.get("excess_kurtosis", 0.0) for r in p_layers if math.isfinite(r.get("excess_kurtosis", 0.0)))
        ds_cos = [abs(r["dual_sector"]["sector_cosine_sim"]) for r in p_layers if "dual_sector" in r]
        max_ds_cos = max(ds_cos) if ds_cos else None

        lines.append(f"- **主模型 (`{act_p['primary']['label']}`) 末層正規化有效秩**：`{_fmt(final_eff_r, '.3f')}` | 最大超額峰態：`{_fmt(max_kurt, '.2f')}` | 最大扇區餘弦相似度 $|\cos(P,C)|$：`{_fmt(max_ds_cos, '.3f')}`")
        if act_b:
            b_layers = act_b["primary"]["layers"]
            b_eff_r = b_layers[-2]["normalized_effective_rank"] if len(b_layers) >= 2 else b_layers[-1]["normalized_effective_rank"]
            lines.append(f"- **基線模型 (`{act_b['primary']['label']}`) 末層正規化有效秩**：`{_fmt(b_eff_r, '.3f')}`")
            if final_eff_r > b_eff_r + 0.05:
                strengths.append(f"新架構有效秩（{final_eff_r:.3f}）顯著高於傳統基線（{b_eff_r:.3f}），表徵抗秩塌縮能力更佳。")
        lines.append("")

        if final_eff_r < 0.10:
            flags.append(f"**[RED] 表徵秩塌縮**：主模型末層有效秩僅 `{final_eff_r:.3f}` (< 0.10)。")
            weaknesses.append("深層特徵出現表徵秩塌縮現象，需檢查初始化門控 `init_gate` 與 `theta_max`。")
        if max_ds_cos is not None and max_ds_cos > 0.85:
            flags.append(f"**[YELLOW] 光錐塌縮風險**：可見扇區與暗扇區最大 $|\cos(P,C)| = {max_ds_cos:.3f} > 0.85$，兩通道趨近共線。")
            next_steps.append("啟用對稱破缺正交混合（`ortho_mode='householder'`）以旋轉光錐座標並恢復雙扇區互補性。")

    # 5. Parameter & Spectral Audit Diagnosis
    if par_p:
        lines.append("## 5. 參數頻譜與幾何約束審計\n")
        sp = par_p["summary"]
        lines.append(
            f"- **主模型 (`{par_p['label']}`)**: max $\\sigma_1$=`{_fmt(sp['max_sv_across_model'], '.3f')}`, "
            f"median stable_rank=`{_fmt(sp['median_stable_rank'], '.2f')}`, "
            f"median HTSR $\\alpha$=`{_fmt(sp['median_powerlaw_alpha'], '.2f')}`, "
            f"$\\sum|\\theta|$=`{_fmt(sp['cumulative_max_boost_theta'], '.3f')}`, "
            f"max ortho defect=`{_fmt(sp['max_ortho_defect'], '.2e')}`"
        )
        if par_b:
            sb = par_b["summary"]
            lines.append(
                f"- **基線模型 (`{par_b['label']}`)**: max $\\sigma_1$=`{_fmt(sb['max_sv_across_model'], '.3f')}`, "
                f"median stable_rank=`{_fmt(sb['median_stable_rank'], '.2f')}`, "
                f"median HTSR $\\alpha$=`{_fmt(sb['median_powerlaw_alpha'], '.2f')}`"
            )
        lines.append("")
        if sp.get("fp32_boost_cancel_risk"):
            flags.append(f"**[RED] 累積雙曲角度過大**：$\\sum|\\theta| = {sp['cumulative_max_boost_theta']:.2f} > 8.0$，FP32 存在災難性抵銷風險。")
        if sp.get("median_powerlaw_alpha") is not None and sp["median_powerlaw_alpha"] < 2.0:
            flags.append(f"**[YELLOW] 權重頻譜過度集中**：中位數 HTSR $\\alpha = {sp['median_powerlaw_alpha']:.2f} < 2.0$，建議加強權重衰減或譜正則。")

    # 6. Diagnostic Flags, Strengths, Weaknesses & Next Hypotheses
    lines.append("## 6. 自動化診斷警示燈號（Diagnostic Flags）\n")
    if flags:
        for f in flags:
            lines.append(f"- {f}")
    else:
        lines.append("- **[GREEN] 所有檢查項目皆位於健康數值區間內，未偵測到重大結構性失效。**")

    lines.append("\n## 7. 模型優點與缺點總結\n")
    lines.append("### 優勢（Strengths）")
    for s in (strengths or ["尚未提供足夠對比數據，建議執行完整 `dsc-benchmark-suite` 任務。"]):
        lines.append(f"- {s}")
    lines.append("\n### 缺點與風險（Weaknesses & Risks）")
    for w in (weaknesses or ["當前測試集未觸發明顯劣勢，建議提高深度、序列長度或資料難度進行壓力測試。"]):
        lines.append(f"- {w}")

    lines.append("\n## 8. 下一步研究假設（Next Architectural Hypotheses）\n")
    default_steps = [
        "比較 `scale_eq_odd` vs `asinh` vs 雙尺度門控在 $10^{-3}\\sim 10^{6}$ 多數量級真實任務上的泛化差距。",
        "在 `DualDoorSeqNet` 中進一步驗證無 Softmax Krein 內積檢索門對超長序列（$T=1024\\text{--}2048$）聯想記憶的擴展性。",
        "於 AMD 9950X3D 上將 `InvolutionDecompLinear` 的 $J$-宇稱比例演化繪製為訓練曲線，驗證模型是否自發產生可見/暗扇區分工。",
    ]
    for idx, st in enumerate(next_steps + default_steps, 1):
        lines.append(f"{idx}. {st}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated Deep-Dive Diagnostic Dossier -> {out_path}")


if __name__ == "__main__":
    main()
