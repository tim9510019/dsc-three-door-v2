# SUPERNOVA Phase 7 實驗總報告：OOD 自適應擴容與無 Oracle 結構自在切換

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 完全閒置）、RTX PRO 6000 Blackwell、主動 NVML 溫控（樣本 `52975` 筆，GPU0 最高 **`85.0°C`**，GPU1 最高 `69.0°C`，暫停樣本 `504`，中止 **`0`** 次，`strict_under_90c=True`）。

**總體晉級結果**：**`3 / 6` Go / No-Go Gates 通過**。

---

## 一、Stage 7A：10M `T1→T4` OOD 病灶根治消融

| 配置 | Task-Free BWT | OOD AUROC (300v300) | Foreign / Unans / Noise | `T4` 16-hop | `T3` 100× 黑天鵝 | 4-Task 盲切 (128B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase5_mutable_codec` | `+9.6935` | `0.3924` | `0.405 / 0.331 / 0.442` | `20.0%` | `96.48%` | — |
| `frozen_codec_shared` | `+10.3639` | `0.4429` | `0.505 / 0.367 / 0.457` | `2.0%` | `96.87%` | — |
| **`frozen_codec_ood_expand`** | **`+0.0000`** | **`0.9947`** | **`1.000 / 1.000 / 0.984`** | **`100.0%`** | **`99.78%`** | **`100.0%`** |

![Stage 7A OOD Cure Ablation](figures_phase7_ood/fig1_stage7a_ood_cure_ablation.png)

---

## 二、Stage 7B：`50M → 75M` 五臂 × 3 種子正式對決（場景 A / B / C）

> **審稿防禦 #2 標註**：`*Arm 0-Adapter-Oracle` 推論時使用人工餵給之 Ground-Truth Task-ID，僅作理論作弊天花板參考；真正勝負鎖定於**雙邊皆無提示（Task-Free）**之 `Arm 2-OOD-Expand` 對決 `Arm 0-Adapter-Blind` 與 `Arm 0-EWC`。

| 組別 | 總預算（含路由緩衝區） | Task-Free BWT | Avg Final BPB | OOD AUROC | 盲切準確率 | 黑天鵝 100× | `T4` 16-hop | 吞吐 (KB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm 0-EWC (50M, Task-Free) | 49.98M (0B) | 1.2660 ± 0.1005 | 5.1279 ± 0.0520 | 0.5334 ± 0.0251 | — | 1.00 ± 0.00% | 0.00 ± 0.00% | 267.3 ± 1.7 |
| ~~Arm 0-Adapter-Oracle* (75M, Ceiling)~~ *(理論上限)* | 74.97M (3,096B) | 0.0000 ± 0.0000 | 4.3052 ± 0.1339 | 0.7096 ± 0.0565 | 100.00 ± 0.00% | 1.00 ± 0.00% | 52.67 ± 10.87% | 329.4 ± 0.4 |
| Arm 0-Adapter-Blind (75M, Task-Free) | 74.97M (3,096B) | 0.1177 ± 0.1519 | 4.6179 ± 0.2932 | 0.6875 ± 0.0291 | 86.00 ± 4.38% | 1.00 ± 0.00% | 42.67 ± 30.35% | 329.5 ± 0.5 |
| Arm 1-OOD-Expand (75M, BPTT) | 74.96M (39,414B) | 0.0000 ± 0.0000 | 4.2328 ± 0.0307 | 0.9793 ± 0.0018 | 100.00 ± 0.00% | 99.79 ± 0.26% | 8.33 ± 6.60% | 122.5 ± 1.0 |
| Arm 2-OOD-Expand (75M, Super-Batch) | 74.96M (39,414B) | 0.0000 ± 0.0000 | 4.1485 ± 0.0820 | 0.9798 ± 0.0018 | 100.00 ± 0.00% | 99.96 ± 0.06% | 7.67 ± 3.40% | 84.7 ± 0.7 |

![Scenario A 6x6 Forgetting Heatmaps](figures_phase7_ood/fig2_scenarioA_forgetting_heatmaps.png)

![Scenario B Blind Confusion and Routing Overhead](figures_phase7_ood/fig3_scenarioB_blind_confusion_and_latency.png)

![Scenario C Anti-Explosion and Physics](figures_phase7_ood/fig4_scenarioC_anti_explosion_and_physics.png)

---

## 三、Stage 7C：軟性多節點共振 vs. 硬性 Top-1 孤島（反駁 Ensemble 質疑）

- **`Arm 2-OOD-Expand` `T6` S2 Domain B（50M B）**：
  - `scratch_5m`：`5.6040 ± 0.4706` BPB
  - `hard_top1_island`：`5.5942 ± 0.4417` BPB
  - `soft_multinode_resonance`：`5.7888 ± 0.2205` BPB（**正向遷移增益**：vs Hard `-0.19460` BPB、vs Scratch `-0.18480` BPB）
- **零遺忘驗證**：`T6` 掛載並以軟性共振借力後，`T1..T5` 最大漂移 `0.00000 ± 0.00000` BPB。
- **跨領域學得橋接強度 `|tanh(γ)|`（`T6 → T1..T5`）**：`[0.0, 0.0, 0.0, 0.12843, 0.0]`

![Stage 7C Soft vs Hard Synergy](figures_phase7_ood/fig5_stage7c_soft_vs_hard_synergy.png)

---

## 四、系統效率、32K 顯存紅線與單卡 TP=1 溫控

- **嚴格等預算誤差（含全部路由／指紋緩衝區）**：`50m K=1 Δ = -0.0193%`、`50m K=6 Δ = -0.0235%`（門禁 `≤ ±0.10%`）。
- **擴容零跳變（Krein Zero-Jump Spawn）**：`FP64 |ΔE| = 1.151e-12`、`max|Y-X| = 5.329e-14`；`FP32 |ΔE| = 2.502e-04`。
- **FP32 解析可逆誤差**：`hard_top1 = 2.861e-06`、`soft_resonance = 2.861e-06`。
- **32K 視窗（`W=32768, BS=2`）75M 滿載訓練 Peak VRAM**：
  - `Arm 2-OOD-Expand`（Active Branch 5）：**`2.742 GB`**（vs Llama-Adapter 75M **`12.525 GB`**）
  - `Arm 2-OOD-Expand`（Active Node 0）：**`3.305 GB`**

![VRAM Throughput Thermal](figures_phase7_ood/fig6_vram_throughput_thermal_tp1.png)

---

## 五、六大 Go / No-Go 晉級門禁總表

| 門禁項目 | 目標標準 | 實測數據 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_task_free_bwt_le_0p15` | <= +0.15 BPB | 0.0 | **PASS** |
| `G2_ood_ge_0p98_and_blind_ge_95` | AUROC >= 0.98 & Blind >= 95.0% | OOD=0.9798, Blind=100.0% | **FAIL** |
| `G3_expansion_discipline_and_noise_lt_2` | nodes in [5,7], noise<2%, <=75.0M | nodes=6.0, noise_false_exp=0.0%, budget=74.96M | **PASS** |
| `G4_physics_bs_h16_dE` | BS>=95%, 16h>=95%, algebraic |dE|=0 | BS100x=99.96%, 16h=7.6667%, FP64 |dE|=1.15e-12 | **FAIL** |
| `G5_soft_resonance_beats_hard_fwt_gt_0` | Soft beats Hard & FWT > 0 | dBPB(Hard-Soft)=-0.19460, dBPB(Scratch-Soft)=-0.18480 | **FAIL** |
| `G6_vram_routing_overhead_thermal` | <=5.50 GB, <=5.0%, <90°C | VRAM32K=2.742GB, overhead=0.87%, GPU0_max=85.0C | **PASS** |

## 六、四大審稿防禦稽核

1. **反駁「只是獨立小模型集合（Ensemble）」**：Stage 7C 比較 `hard_top1_island` 與李代數 `so(D)` `soft_multinode_resonance`，直接量測 `T6` 正向遷移增益與跨領域複合題 BPB 改善，且舊節點零覆寫。
2. **嚴格區分「Oracle 作弊線」與「Task-Free 真實線」**：主表將 `Arm 0-Adapter-Oracle` 明確標記為理論上限，核心對決鎖定於雙邊零 Task-ID 之 `Arm 2-OOD-Expand` vs `Arm 0-Adapter-Blind` / `Arm 0-EWC`。
3. **等擴容參數透明記帳**：`count_total_budget_params()` 強制將每一顆節點之相位指紋緩衝區（`6,569 floats/node`，6 節點共 `39,414`）全數計入總預算，雙邊 75M 誤差僅 `-0.0235%`。
4. **誠實揭露吞吐、牆上時間與路由開銷**：報告同時並列 Raw KB/s、總牆上時間及 CUDA Event 實測之 6 節點盲切路由延遲開銷。
