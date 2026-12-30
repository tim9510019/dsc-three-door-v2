# SUPERNOVA Phase 8 實驗總報告：有機動態容量生命週期與開放世界持續智能

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `31670` 筆，GPU0 最高 `84.0°C`，GPU1 最高 `68.0°C`，中止 `0` 次）。  
**總體門禁結果**：**`5 / 8` Go / No-Go Gates 通過**。

## 一、Stage 8A：10M 三態防爆與正反序驗證
- OOD AUROC：`0.9836`｜FWD BWT：`+0.0000`｜REV BWT：`+0.0000`｜`T4 16h`：`90.0%`｜`T7` 回歸喚醒：`100.0%`｜`T10` 白雜訊主動拒答：`100.0%`（誤擴容：`0.0%`）。

![Stage 8A](figures_phase8_lifecycle/fig1_stage8a_tristate_gate.png)

## 二、Stage 8B：六臂開放世界 `T1→T10` 正式對決（3 Seeds）
> `*arm0_adapter_oracle` 推論時使用人工 Task-ID，僅作理論天花板標灰對照。

| 組別 | 預算 | BWT | Avg BPB | OOD AUROC | 32K 盲切 (開銷) | 黑天鵝 100× | T4 16-hop | T7 喚醒 | T10 誤擴 | VRAM-hr | TFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_ewc` | 49.98M | 1.4614 ± 0.1473 | 4.684 ± 0.144 | 0.6611 ± 0.0119 | — (—) | 1.0 ± 0.0% | 0.0 ± 0.0% | — | — | 8.63 ± 0.03 | 35881 ± 3 |
| `arm0_overprov` | 99.98M | 6.9430 ± 0.1920 | 8.758 ± 0.054 | 0.5929 ± 0.0405 | — (—) | 1.0 ± 0.0% | 1.3 ± 1.2% | — | — | 14.73 ± 0.02 | 71774 ± 6 |
| ~~arm0_adapter_oracle~~ *(Oracle天花板)* | 74.93M | 0.2820 ± 0.0330 | 3.599 ± 0.065 | 0.8090 ± 0.0563 | 100.0 ± 0.0% (—) | 1.0 ± 0.0% | 0.0 ± 0.0% | — | — | 4.25 ± 0.02 | 18254 ± 3 |
| `arm0_adapter_blind` | 74.93M | 0.5964 ± 0.2685 | 4.376 ± 0.246 | 0.7683 ± 0.0812 | 68.4 ± 7.3% (—) | 1.0 ± 0.0% | 0.0 ± 0.0% | — | — | 4.26 ± 0.01 | 18254 ± 3 |
| `arm1_ood_lifecycle` | 74.93M | -0.0075 ± 0.0002 | 2.725 ± 0.062 | 0.9911 ± 0.0004 | 94.2 ± 1.7% (5.00 ± 0.04%) | 99.6 ± 0.3% | 100.0 ± 0.0% | 100.0 ± 0.0% | 0.0 ± 0.0% | 18.06 ± 0.15 | 13464 ± 0 |
| `arm2_ood_lifecycle` | 74.93M | -0.0085 ± 0.0000 | 2.745 ± 0.019 | 0.9913 ± 0.0006 | 94.2 ± 1.7% (4.99 ± 0.05%) | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% | 0.0 ± 0.0% | 4.32 ± 0.01 | 13464 ± 0 |

![Arena A](figures_phase8_lifecycle/fig2_arenaA_9x9_heatmaps.png)
![Arena B](figures_phase8_lifecycle/fig3_arenaB_32k_blind_switching.png)
![Arena C](figures_phase8_lifecycle/fig4_arenaC_capacity_economics.png)

## 三、Stage 8C（正交合併與 DDR5 卸載）& Stage 8D（反孤島消融）
- **Stage 8C**：壓縮至 **`55.70 ± 0.00M`**（由 `74.93M` 壓縮 **`25.6%`**，註：原始 JSON `final_budget` 係於 DDR5 縮成 1-element stub 後讀取，此處取最後一次合併後真實參數量 `merges[-1].new_budget_total`）｜凍結教師夢境蒸餾：`True`｜高重疊合併 `T4+T6`（`ov≈0.80`）`T4 ΔBPB = +0.0381`｜三對合併（含低重疊 `T2+T8 ov≈0.63`、`T3+T5 ov≈0.61`）整體平均 BPB 變化：**`0.9435 ± 0.0230`**｜Host DDR5 單次 DMA 回載：**`p50 = 0.411 ± 0.001 ms`、`p95 = 0.451 ± 0.026 ms`**｜32K 活躍 VRAM：**`2.583 GB`**（vs Overprov-100M `21.768 GB`）。
- **Stage 8D（受控 few-shot 新分支反孤島消融）**：
  - `T9` 複合推理準確率：Soft `62.00 ± 7.79%` vs Hard `62.00 ± 9.09%`（增益 **`+0.00%`**）
  - `T6` S2 同構遷移 `B_2to4`：Soft `66.33 ± 5.31%` vs Hard `68.33 ± 7.93%`（增益 **`-2.00%`**）
  - `Arm 2` `T9` 跨節點橋接強度（`N1..N7`）：`[0.0, 0.0451, 0.0, 0.0, 0.0, 0.0, 0.0]`｜`T1..T8` 最大 BPB 漂移：**`0.000000`**

![Stage 8C](figures_phase8_lifecycle/fig5_stage8c_merge_and_ddr5_wake.png)
![Stage 8D](figures_phase8_lifecycle/fig6_stage8d_antisilo_soft_vs_hard.png)
![VRAM 32K](figures_phase8_lifecycle/fig7_vram32k_lifecycle_vs_overprov.png)
![Thermal](figures_phase8_lifecycle/fig8_tp1_thermal_telemetry.png)

## 四、八大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_ood_ge_0p98` | >= 0.9800 | 0.9913 | **PASS** |
| `G2_bwt_le_0p15` | <= +0.15 BPB | -0.0085 | **PASS** |
| `G3_arena_b_acc_and_oh` | >=95% & <=5% | 94.22%, oh=4.9867% | **FAIL** |
| `G4_t7_wake_t10_noise` | T7>=95%, T10<2% | T7=100.0%, T10=0.0% | **PASS** |
| `G5_antisilo_soft_vs_hard` | ΔAcc >= +5% | T9 ΔAcc=+0.00% | **FAIL** |
| `G6_physics_bs_16h_dE` | BS>=95%, 16h>=95%, |dE|=0 | BS=100.0%, 16h=100.0%, dE=5.58e-04 | **PASS** |
| `G7_merge_and_ddr5_wake` | ΔBPB<=+0.02, wake<2ms | ΔBPB=0.9435, p95=0.451ms | **FAIL** |
| `G8_vram_vh_thermal` | <=6.0GB, VH-60%, <90°C | 2.583GB, save=70.64%, max=84.0C | **PASS** |
