# SUPERNOVA Phase 9 實驗總報告：端側自主進化科研知識腦

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `6763` 筆，GPU0 最高 `56.0°C`，GPU1 最高 `40.0°C`，中止 `0` 次）。  
**總體門禁結果**：**`6 / 7` Go / No-Go Gates 通過**｜證偽紅線觸發：`F1=False`, `F2=False`。

## 一、Stage 9A & Pre-Flight：$O(1)$ 零快取、16 頻段守恆與三顆地雷拆除
- 嚴格等參（50M→75M, 16 細胞含指紋）：`baseline_lora=74,872,832` vs `supernova_p9=74,869,488`（**`Δ=-0.0045%`**）。
- 2,000 步 $O(1)$ 額外 VRAM：**`7.765 MB`**｜梯度誤差：**`5.12e-14`**｜FP64 跨 CPU/GPU 誤差：`8.44e-15`。
- 16 頻段史特蘭 Pro：30 步餘弦 **`0.97615`**｜逐頻段 Krein 漂移 **`8.90e-10%`**（對比 1 頻冷啟動 `cos=0.57299`）。
- 16 細胞輸入條件路由準確率：`100.0%` vs 靜態 `cell_gates` 最大權重 `0.1237`。

![O(1) & 16-Band](figures_phase9_knowledge_brain/fig1_o1_vram_and_16band_spike.png)
![Bomb Defusals](figures_phase9_knowledge_brain/fig2_bomb_defusal_alibi_and_routing.png)

## 二、Stage 9C：四臂主對照＋四項消融 7 日 Zero-Replay 終極對決（3 Seeds）
| 組別 | Day 1 回憶 | 2–4 跳三段論 | 組合泛化 | 16K NIAH | 真拒答 / 誤殺 | 耗時/條 | 能耗/條 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_rag` | 77.3 ± 0.0% | 6.2 ± 0.0% | 0.0 ± 0.0% | 100.0 ± 0.0% | 1.7 ± 0.0%/0.0 ± 0.0% | 0.002 ± 0.000s | 0.05 ± 0.00J |
| `baseline_lora` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 73.1 ± 26.7%/8.6 ± 7.5% | 0.053 ± 0.000s | 20.01 ± 0.12J |
| `supernova_p8` | 100.0 ± 0.0% | 100.0 ± 0.0% | 91.7 ± 2.9% | 100.0 ± 0.0% | 100.0 ± 0.0%/0.0 ± 0.0% | 0.367 ± 0.001s | 56.56 ± 1.01J |
| `supernova_p9` | 100.0 ± 0.0% | 100.0 ± 0.0% | 97.2 ± 1.0% | 100.0 ± 0.0% | 100.0 ± 0.0%/0.0 ± 0.0% | 0.329 ± 0.001s | 51.40 ± 0.11J |
| `abl1_no_strang16` | 100.0 ± 0.0% | 100.0 ± 0.0% | 95.8 ± 1.7% | 100.0 ± 0.0% | 100.0 ± 0.0%/0.0 ± 0.0% | 0.479 ± 0.001s | 69.83 ± 0.08J |
| `abl2_fixed_alibi` | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 0.0 ± 0.0% | 100.0 ± 0.0%/0.0 ± 0.0% | 0.329 ± 0.000s | 51.30 ± 0.16J |
| `abl3_no_metabolism` | 100.0 ± 0.0% | 100.0 ± 0.0% | 97.2 ± 1.0% | 100.0 ± 0.0% | 100.0 ± 0.0%/0.0 ± 0.0% | 0.253 ± 0.001s | 42.12 ± 0.04J |
| `abl4_static_gates` | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 100.0 ± 0.0% | 38.1 ± 23.3%/92.5 ± 3.1% | 0.564 ± 0.000s | 88.02 ± 0.32J |

![Day 1 Recall](figures_phase9_knowledge_brain/fig3_7day_zero_replay_day1_recall.png)
![Multi-Hop & Comp](figures_phase9_knowledge_brain/fig4_multihop_syllogism_and_comp.png)
![Dual Refusal](figures_phase9_knowledge_brain/fig5_dual_sided_refusal.png)
![Metabolism & Rescue](figures_phase9_knowledge_brain/fig6_metabolism_and_redlight_rescue.png)
![Edge Economics](figures_phase9_knowledge_brain/fig7_edge_economics_time_joules.png)
![Thermal](figures_phase9_knowledge_brain/fig8_tp1_thermal_telemetry.png)

## 三、Stage 9D：單檔 `.pt` 端側封裝實測
- 檔案大小：`0.446 MB`｜峰值 VRAM：`0.033 GB`｜重載誤差：`0.0`｜`/add` 耗時：`7.0967s / 6.2211s`。

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_o1_vram_and_grad` | <=15 MB & <=1e-12 | 7.765 MB, grad=5.12e-14 | **PASS** |
| `G2_16band_krein_cos` | <1e-4% & cos>=0.95 | drift=8.90e-10%, cos=0.97615 | **PASS** |
| `G3_comp_syl_niah` | Comp>=90%, Syl>=85%, 16K>=P8 | Comp=97.2233%, Syl=100.0%, 16K=100.0% | **PASS** |
| `G4_metabolism_rescue` | Evict=100%, Rescue=100% & <10ms | evict=100.0%, rsc=100.0% (best p95=4.888ms) | **PASS** |
| `G5_dual_refusal` | True>=98% & False<=2% | True=100.0%, False=0.0% | **PASS** |
| `G6_7day_zero_replay` | D1>=98% & save_err=0.0 | D1=100.0%, err=0.0 | **PASS** |
| `G7_edge_economics` | <2s/note, J-70%, <=4.0GB | 0.329s, J-save=-156.83%, 0.317GB | **FAIL** |
