# SUPERNOVA Phase 10 實驗總報告：清醒擴容 × 慢波剪枝 × REM 長尾做夢認知閉環

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `17404` 筆，GPU0 最高 `86.0°C`，GPU1 最高 `53.0°C`，中止 `0` 次）。  
**總體門禁結果**：**`5 / 7` Go / No-Go Gates 通過**｜證偽紅線：`F1=True`, `F2=True`。

## 一、考場 A：零新數據隔夜躍升（T0 睡前 vs. T1 睡後）
- `arm4_supernova_p10`：壓縮率 **`33.29%`**｜合成 4–16h：`0.0% → 33.0%`（`Δ=+33.00%`）｜真實科研筆記：`8.33% → 8.33%`（`Δ=+0.00%`）。
- REM 驗真濾波正確率：Verified **`100.0%`** vs Unfiltered **`62.11%`**。

![Overnight Jump](figures_phase10_wake_sleep/fig1_arenaA_overnight_jump.png)
![REM Verifier](figures_phase10_wake_sleep/fig5_rem_verifier_precision.png)

## 二、考場 B：60M 硬上限 12 任務馬拉松（鋸齒狀呼吸曲線）
| 組別 | 完成任務數 | BWT | Avg BPB | 黑天鵝 100× | 單輪睡眠耗時 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_llama_selftrain` | 12.0 ± 0.0/12 | 7.9800 ± 1.9676 | 10.318 ± 1.686 | 1.0 ± 0.0% | 0.0 ± 0.0s |
| `arm1_wake_only` | 7.0 ± 0.0/12 | 0.0000 ± 0.0000 | 4.243 ± 0.010 | 100.0 ± 0.0% | 0.0 ± 0.0s |
| `arm2_wake_nrem` | 12.0 ± 0.0/12 | 1.2620 ± 0.1208 | 5.315 ± 0.169 | 100.0 ± 0.0% | 23.6 ± 0.0s |
| `arm3_rem_unfiltered` | 12.0 ± 0.0/12 | 1.2552 ± 0.1233 | 5.311 ± 0.174 | 100.0 ± 0.0% | 23.6 ± 0.1s |
| `arm4_supernova_p10` | 12.0 ± 0.0/12 | 1.2562 ± 0.1169 | 5.308 ± 0.158 | 100.0 ± 0.0% | 23.6 ± 0.1s |

![Sawtooth](figures_phase10_wake_sleep/fig2_arenaB_sawtooth_breathing_curve.png)
![BWT & Tasks](figures_phase10_wake_sleep/fig3_arenaB_bwt_and_tasks.png)
![Black Swan](figures_phase10_wake_sleep/fig6_blackswan_post_sleep.png)
![Sleep Econ](figures_phase10_wake_sleep/fig7_sleep_time_and_o1_vram.png)

## 三、考場 C：100 輪連續無外部數據做夢防崩潰壓測
- `arm0_llama_selftrain` 終點 `ΔBPB`：`+2.6924`
- `arm3_rem_unfiltered` 終點 `ΔBPB`：`+3.0111`
- `arm4_supernova_p10` 終點 `ΔBPB`：**`+4.6679`**｜未知題拒答率：**`0.0%`**

![100-Round Collapse](figures_phase10_wake_sleep/fig4_arenaC_100round_collapse.png)
![Thermal](figures_phase10_wake_sleep/fig8_tp1_thermal_telemetry.png)

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_overnight_jump_ge_15` | >= +15.0% | syn=+33.00%, sci=+0.00% | **PASS** |
| `G2_nrem_compression` | 20%-35% | 33.29% | **PASS** |
| `G3_12task_bwt_le_0p20` | <= +0.20 BPB | 1.2562 | **FAIL** |
| `G4_100round_collapse` | ΔBPB<=+0.02 & ref>=98% | Δ=+4.6679, ref=0.0% | **FAIL** |
| `G5_rem_verifier_acc` | >= 95.0% | 100.0% | **PASS** |
| `G6_physics_bs_krein` | BS>=95%, Krein<1e-4% | BS=100.0%, K=4.79e-13% | **PASS** |
| `G7_sleep_time_vram` | <300s & <=15 MB | 23.5633s, 1.683 MB | **PASS** |
