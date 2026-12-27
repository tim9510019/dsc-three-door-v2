# SUPERNOVA 選項 A ＋ B ＋ C 完整實驗總報告（雙卡 TP=2 ＋ <90°C 主動溫控）

> **全程雙卡溫控總驗收（合併 v1 ＋ ABC）**：樣本數 `65,935` | GPU0 最高溫 `72.0°C` | GPU1 最高溫 `82.0°C` | 節流 `5441` | 降溫暫停 `0` | 緊急中止 `0` | **嚴格 < 90°C：`True`**

## 一、選項 A：搶救 `Arm 2`（TP=2 精確伴隨修復 ＋ `adjoint_sandwich` 全面收斂）

### 1. 關鍵工程修復（同時惠及 Arm 1 與 Arm 2）
- `DynamicButterflyAngleController` 切片 `ang_all` 前補上 `copy_to_tp`，修復兩卡各自遺失另一半節點梯度的問題。
- `FractalCognitiveCluster._apply_route` 改用精確伴隨 `gather_from_tp_reduce_scatter` 並為 `route_R.M` 加上 `mark_sum_grad`。
- `adjoint_sandwich` 採用零抵銷切線 MSE：`((pred - pred.detach()) + step_scale * g)^2 / (2 * step_scale)`，驗證 `init_loss_err=0.00e+00`、`max_grad_rel=4.56e-07`、`global_cos_vs_BPTT=1.000000`。

### 2. 10M 級四模式受控消融
| 模式 | 語料量 | Final Val BPB | 峰值 VRAM (GB/GPU) | 吞吐 (KB/s) | ρ | NaN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase1_arm1_bptt` | 100.0 MB | **3.2035** | 45.53 | 142.5 | None | 0 |
| `phase1_arm2_ascent_v1` | 100.0 MB | **4.9930** | 13.20 | 64.9 | 1.00265 | 0 |
| `dtp_pure` | 50.1 MB | **5.2691** | 13.51 | 49.0 | 1.0253 | 0 |
| `dtp_seg` | 50.1 MB | **4.3658** | 13.39 | 60.4 | 1.44084 | 0 |
| `adjoint_sandwich` | 50.1 MB | **3.3954** | 13.07 | 72.3 | 1.05064 | 0 |

### 3. 50M `arm2_v2_50m`（200M Bytes，逐層斷圖 `assert grad_fn is None`）六大維度結果
- **Test BPB**：**`2.8764`**（Best Val **`2.7692`**），較舊版 `arm2_50m`（`5.2021`）大幅改善 **`-2.3257 BPB`**，並勝過 `arm0_50m` Llama（`2.9148`）。
- **峰值訓練 VRAM**：**`16.53 GB/GPU`**（較 `arm0_50m` `67.25 GB` 降 **`-75.4%`**）；`W=16384` 以 `41.707 GB` 無 OOM 存活。
- **4B OOV BPB**：`2.8706`｜**NIAH 1K/4K/16K**：`8.1% / 11.9% / 11.9%`｜**Extrap 1K→8K**：`-1.0669`
- **OOD AUROC**：**`1.0000`**｜**CrossModal BPB**：**`5.1047`**｜**100× 黑天鵝保留**：`94.29%`｜**無 Clip+3×LR 存活**：`100%`

## 二、選項 B：`Arm 1` 工程化加速與精確可逆反傳

- **FlashAttention 解鎖**：修復 `z_conv` stride 並確保 `Q/K/V` 連續記憶體，確認 `FLASH_ATTENTION=True`、`CUDNN_ATTENTION=True`。
- **Blackwell `sm_120` Triton 融合 Metabolic Scan（Fwd+Bwd）**：`T=64..16384` 誤差僅 `2.38e-07`；`T=1024` **`7.88×` 加速**（`1.48→0.19 ms`），`T=4096` **`19.53×` 加速**（`3.95→0.20 ms`）。
- **Exact Reversible Backprop（TP=2）**：FP32 `loss_err=0.00e+00, grad_cos=1.000000`；BF16 `grad_cos=0.999994`。

| 50M 配置（TP=2） | 訓練 KB/s | 推論 KB/s | VRAM @1K | @4K | @16K | @32K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m` | 424.0 | 2118.3 | 0.676 | 1.508 | 4.819 | 9.584 |
| `arm1_50m_unfused` | 63.4 | 194.3 | 1.572 | 5.85 | 22.303 | 44.184 |
| `arm1_50m_fused_bptt` | 90.7 | 251.9 | 1.004 | 3.655 | 13.535 | 26.634 |
| `arm1_50m_rev_fused` | 53.0 | 251.8 | 0.492 | 1.066 | 3.255 | 6.211 |
| `arm1_50m_patch2_rev` | 90.8 | 438.0 | 0.497 | 1.248 | 3.895 | 7.439 |

**10M 50M-byte 收斂驗證**：`bptt_fused = 3.5019`（`191.4 KB/s`） vs `rev_fused = 3.4907`（`114.5 KB/s`，**零掉點！**） vs `patch2_rev = 3.6717`（`150.9 KB/s`，速度換 `+0.18 BPB`）。

## 三、選項 C：極深倒帶證明、`1B` Bytes 與 `165M` 縮放律

### 1. `L = 12..640` 極深倒帶壓測（`φ_max = 0.96 / L`）
| 精度 | 層數 L | 固定 `φ=0.08` 分段誤差 | 縮放 `0.96/L` 分段誤差 | 縮放 `0.96/L` 無錨誤差 |
| :--- | ---: | ---: | ---: | ---: |
| `float64` | 12 | `6.750e-14` | **`6.750e-14`** | `9.059e-14` |
| `float64` | 64 | `3.882e-11` | **`1.066e-13`** | `4.912e-13` |
| `float64` | 160 | `6.435e-01` | **`1.119e-13`** | `8.837e-13` |
| `float64` | 320 | `6.420e+09` | **`1.279e-13`** | `2.203e-12` |
| `float64` | 640 | `6.803e+10` | **`1.155e-13`** | `4.148e-12` |
| `float32` | 12 | `7.629e-06` | **`7.629e-06`** | `9.060e-06` |
| `float32` | 64 | `1.474e-02` | **`1.335e-05`** | `5.865e-05` |
| `float32` | 160 | `5.710e+04` | **`1.526e-05`** | `1.259e-04` |
| `float32` | 320 | `5.710e+04` | **`1.621e-05`** | `1.779e-04` |
| `float32` | 640 | `1.429e+06` | **`1.812e-05`** | `4.673e-04` |

### 2. 50M 等總參數 — 完整 `1B` Raw Bytes（4 Epochs）
| 模型 | 參數量 | Test BPB | 繁中 | 程式碼/數學 | 古籍+4B | 金融突波 | NIAH | 4B OOV BPB | 黑天鵝% | NIAH 4K% | OOD AUROC | 跨模態 BPB | 吞吐 KB/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m_1b` | 49,981,952 | **2.6913** | 2.041 | 1.609 | 2.385 | 6.977 | 1.877 | 2.896 | 1.0% | 5.2% | 0.2063 | 4.9194 | 478.1 |
| `arm1_50m_1b` | 49,966,273 | **2.7253** | 2.221 | 1.420 | 2.317 | 7.126 | 1.814 | 2.731 | 94.5% | 13.3% | 1.0000 | 5.1754 | 90.9 |

### 3. `165M` 等總參數 — `250M` 唯一位元組（1.0 Epoch）
| 模型 | 參數量 | Test BPB | 繁中 | 程式碼/數學 | 古籍+4B | 金融突波 | NIAH | 4B OOV BPB | 黑天鵝% | NIAH 4K% | OOD AUROC | 跨模態 BPB | 吞吐 KB/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_165m` | 165,700,608 | **2.8898** | 2.278 | 1.837 | 2.596 | 6.984 | 2.119 | 2.805 | 1.0% | 0.0% | 0.0617 | 4.9759 | 217.0 |
| `arm1_165m` | 165,676,545 | **2.7674** | 2.270 | 1.484 | 2.396 | 7.089 | 1.854 | 2.816 | 98.8% | 10.5% | 1.0000 | 4.9850 | 33.5 |

## 四、視覺化圖表索引
- [figA_arm2_ablation_and_convergence.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figA_arm2_ablation_and_convergence.png)
- [figB_arm1_speedup_and_vram_wall.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figB_arm1_speedup_and_vram_wall.png)
- [figC1_deep_rewind_320_640_proof.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figC1_deep_rewind_320_640_proof.png)
- [figC2_1b_bytes_convergence_and_kpis.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figC2_1b_bytes_convergence_and_kpis.png)
- [figC3_scaling_law_10m_50m_165m.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figC3_scaling_law_10m_50m_165m.png)
- [figC4_abc_thermal_power_audit.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures_abc/figC4_abc_thermal_power_audit.png)
