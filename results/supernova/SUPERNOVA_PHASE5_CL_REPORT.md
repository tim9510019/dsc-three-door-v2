# SUPERNOVA 第九節 Phase 5 完整實驗報告：持續學習與抗遺忘基準

> **雙卡 TP=2 溫控驗收（Phase 5）**：樣本 `92,769` | GPU0 最高 `84.0°C` | GPU1 最高 `79.0°C` | 節流 `18828` | 暫停 `7` | 中止 `0` | **全程 <90°C：`True`**

## 一、等參鎖死、TP=2 驗證與端側 50M 4K 顯存基準

- **基礎等參與 +10% 擴容對齊（Test 1）**：`{'base_10m': {'arm0': 9999552, 'arm1_2': 9991105, 'diff_pct': 0.0845}, 'base_50m': {'arm0': 49981952, 'arm1_2': 49966273, 'diff_pct': 0.0314}, 'growth_50m_plus10pct': {'arm2_grow_added': 4997888, 'arm0_adapter_added': 4995328, 'arm2_grow_pct_of_base': 10.0, 'diff_pct': 0.0512}}`
- **TP=2 EWC 與 Arm 2-CL 斷圖／角速率阻尼（Test 3）**：`{'ewc_fisher_tp_rel_err': 1.0286345915711002e-05, 'arm2_cl_tp_loss_err': 4.76837158203125e-07, 'arm2_cl_max_rms_dtheta': 0.00010000000474974513, 'arm2_cl_cut_verified': True}`
- **擴容後 Krein 能量守恆與零跳變（Test 4）**：`{'krein_rel_before': 4.291535333322827e-06, 'krein_rel_after_perturbed_bank': 4.384918611322064e-06, 'zero_jump_err': 0.0, 'auto_hook_err': 0.0, 'added_params': 1000704}`

| 50M 單卡 W=4K 線上持續學習 | BS=1 VRAM / ms | BS=2 VRAM / ms | BS=4 VRAM / ms |
| :--- | ---: | ---: | ---: |
| `arm0_bare` | 1.774 GB / 12.77 ms | 2.568 GB / 15.1 ms | **4.531 GB / 21.73 ms** |
| `arm0_ewc` | 1.921 GB / 17.06 ms | 3.039 GB / 20.72 ms | **4.915 GB / 26.95 ms** |
| `arm1` | 3.727 GB / 40.43 ms | 6.219 GB / 56.37 ms | **11.749 GB / 99.33 ms** |
| `arm2_base` | 1.448 GB / 65.09 ms | 1.871 GB / 84.63 ms | **2.72 GB / 146.41 ms** |
| `arm2_cl` | 1.647 GB / 69.14 ms | 2.07 GB / 88.14 ms | **2.921 GB / 149.9 ms** |

## 二、Stage 5A：10M 校準與正序 / 反序對照（審稿防禦 #2）

- 最佳 `Arm 0-EWC` 歸一化 Fisher 係數：`λ* = 5.0`
- 最佳 `Arm 2-CL` 配置：`cl_post_a` = `{'tau_q': 0.5, 'eta_min': 0.15, 'alpha_bot': 0.15, 'lambda_cl': 4.0, 'gamma_depth': 2.0, 'top_lambda_scale': 0.0, 'dtheta_max': 0.002}`

| 10M 順序流 | Forward BWT | Forward Avg BPB | Forward T4 16h | Reverse BWT | Reverse Avg BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `arm0_bare` | 5.434 | 7.31911 | 0.0% | 5.69927 | 7.98518 |
| `arm0_ewc` | 1.0248 | 4.99895 | 0.0% | 2.34822 | 5.5539 |
| `arm0_replay5` | 0.28824 | 3.52747 | 0.0% | — | — |
| `arm1` | 3.04708 | 6.1192 | 100.0% | 2.57587 | 5.54997 |
| `arm2_base` | 4.81096 | 7.21862 | 100.0% | 3.61024 | 6.13774 |
| `arm2_cl` | 3.7184 | 6.40453 | 95.0% | 3.54542 | 6.23633 |

## 三、Stage 5B：50M 嚴格等參正式對決（3 Seeds Mean ± Std，`T1→T4`）

| 模型 | Seeds | BWT 遺忘 (ΔBPB) | 新任務可塑性 (T2–T4) | Avg Final BPB | 100× 黑天鵝% | T4 16h% (`H_50`) | OOD AUROC | Active 秒數 | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_bare` | 3 | **+7.4919 ± 0.9328** | 3.6776 ± 0.2437 | **8.8123 ± 0.5720** | 1.0% | 2.67% (`7.25`) | 0.5448 | 672.6 | 59.298 GB |
| `arm0_ewc` | 3 | **+0.9378 ± 0.3451** | 4.1313 ± 0.0241 | **4.2380 ± 0.2573** | 1.0% | 0.0% (`0.0`) | 0.4025 | 677.0 | 59.456 GB |
| `arm0_replay5` | 3 | **+0.4566 ± 0.0091** | 4.4216 ± 0.1650 | **4.0940 ± 0.1241** | 1.0% | 100.0% (`16.0`) | 0.5641 | 770.5 | 59.298 GB |
| `arm1` | 3 | **+2.8812 ± 0.0582** | 3.9986 ± 0.0851 | **5.6704 ± 0.0322** | 90.2% | 9.67% (`8.2`) | 0.3935 | 1884.3 | 48.067 GB |
| `arm2_base` | 3 | **+4.7122 ± 0.1385** | 4.3475 ± 0.0414 | **7.2665 ± 0.0882** | 97.93% | 2.33% (`6.55`) | 0.4535 | 2477.7 | 14.218 GB |
| `arm2_cl` | 3 | **+3.8417 ± 0.3083** | 4.0261 ± 0.0497 | **6.3709 ± 0.2695** | 100.0% | 73.67% (`16.0`) | 0.4701 | 2482.4 | 14.418 GB |

### 正向遷移率（FWT：相對同參數 Scratch，正值代表優於從頭訓練）

| 模型 | FWT(T2) | FWT(T3) | FWT(T4) |
| :--- | ---: | ---: | ---: |
| `arm0_bare` | 0.193 | 0.0003 | 2.021 |
| `arm0_ewc` | -0.0696 | -1.0072 | 1.9299 |
| `arm0_replay5` | 0.2155 | 0.0002 | -0.2333 |
| `arm1` | 0.2235 | 0.0405 | 0.2562 |
| `arm2_base` | 0.1231 | -0.0052 | -0.6348 |
| `arm2_cl` | -0.0649 | -0.0794 | 0.5917 |

## 四、Stage 5C：6 任務 `T1→T6` 串擾紅線與等參 `+10%` 擴容（零 Task-ID Oracle）

| 模型 | 擴容次數 | 最終總參數 | BWT (ΔBPB) | Avg Final BPB | 100× 黑天鵝% | T4 16h% | OOD AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm2_cl_grow` | 2 | 55,464,641 | **+2.1771** | **5.3121** | 92.73% | 0.0% | 0.5279 |
| `arm2_cl_fixed` | 0 | 49,966,273 | **+2.6200** | **5.7206** | 100.0% | 0.0% | 0.6247 |
| `arm0_bare` | 0 | 49,981,952 | **+4.0705** | **6.8787** | 1.0% | 0.0% | 0.7227 |
| `arm0_adapter` | 2 | 59,972,608 | **+0.9166** | **5.1944** | 1.0% | 0.0% | 0.4318 |
| `arm1` | 0 | 49,966,273 | **+2.4141** | **5.7166** | 84.52% | 0.0% | 0.5597 |

## 五、Go / No-Go 晉級門禁總驗收

| 門禁項目 | 實測判定 |
| :--- | :---: |
| `gate1_bwt_lt_50pct_arm0_bare` | **`False`** |
| `gate1_bwt_lt_75pct_arm1` | **`False`** |
| `gate1_bwt_leq_arm0_ewc` | **`False`** |
| `gate2_plasticity_within_005_of_arm0` | **`False`** |
| `gate3_black_swan_ge_90` | **`True`** |
| `gate3_t4_16h_ge_95` | **`False`** |
| `gate3_ood_auroc_ge_099` | **`False`** |
| `gate4_edge_vram_le_12gb` | **`True`** |
| `gate4_edge_vram_saving_vs_arm1_pct` | **`75.1`** |
| `strict_under_90c` | **`True`** |

## 六、視覺化圖表索引
- [figP5_1_stage5a_pareto_and_reverse_order.png](./figures_phase5_cl/figP5_1_stage5a_pareto_and_reverse_order.png)
- [figP5_2_stage5b_forgetting_heatmaps_4x4.png](./figures_phase5_cl/figP5_2_stage5b_forgetting_heatmaps_4x4.png)
- [figP5_3_layerwise_weight_drift_proof.png](./figures_phase5_cl/figP5_3_layerwise_weight_drift_proof.png)
- [figP5_4_symmetry_physics_and_edge_vram.png](./figures_phase5_cl/figP5_4_symmetry_physics_and_edge_vram.png)
- [figP5_5_stage5c_crosstalk_redline_and_growth.png](./figures_phase5_cl/figP5_5_stage5c_crosstalk_redline_and_growth.png)
- [figP5_6_phase5_tp2_thermal_power_audit.png](./figures_phase5_cl/figP5_6_phase5_tp2_thermal_power_audit.png)
