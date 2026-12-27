# SUPERNOVA 嚴格等參數量預訓練對照實驗完整報告（雙卡 TP=2 ＋ <90°C 主動溫控）

> 硬體：2× NVIDIA RTX PRO 6000 Blackwell (97 GB VRAM each, 600W TDP, TP=2 NCCL/PCIe P2P) + AMD Threadripper 9970X
> **雙卡溫控總驗收**：GPU0 最高溫 `70.0°C` | GPU1 最高溫 `81.0°C` | 節流事件 `5363` | 降溫暫停 `0` | 緊急中止 `0` | **全程嚴格 < 90°C：`True`**

## 一、Phase 1：10M 級快篩與獨立學習率搜尋（Reviewer Defense #1）

| 組別 | 全域參數量 | 最佳 LR | η / α_seed | 最終 Val BPB | 峰值 VRAM (GB/GPU) | Active 秒數 | 吞吐 (KB/s) | 最高溫 (°C) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `arm0` | 9,999,552 | 0.006 | BPTT | **2.9796** | 47.81 | 149.6 | 668.5 | 66.0/76.0 |
| `arm1` | 9,991,105 | 0.006 | BPTT | **3.2035** | 45.53 | 701.7 | 142.5 | 68.0/79.0 |
| `arm2` | 9,991,105 | 0.005 | 0.4 / 0.6 | **4.9930** | 13.20 | 1541.9 | 64.9 | 68.0/79.0 |

## 二、Phase 2 & 3：六大維度完整 KPI 對照矩陣（50M Total Parity & 33.6M Backbone Parity）

### 維度 1：語言建模與真實泛化能力
| 模型 | 參數量 | Test BPB (總) | 繁中 | 程式碼/數學 | 古籍+4B | 金融突波 | NIAH | 4B OOV BPB | 4B Acc% | UTF-8 閉合% | 同前綴% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m` | 49,981,952 | **2.9148** | 2.290 | 1.905 | 2.595 | 6.997 | 2.134 | 2.910 | 13.6% | 100.00% | 1.0% |
| `arm1_50m` | 49,966,273 | **2.8740** | 2.389 | 1.606 | 2.524 | 7.116 | 1.972 | 3.011 | 41.6% | 100.00% | 44.0% |
| `arm2_50m` | 49,966,273 | **5.2021** | 4.503 | 4.827 | 4.441 | 8.673 | 4.489 | 4.725 | 22.5% | 100.00% | 1.0% |
| `arm1_33m` | 33,623,233 | **2.9028** | 2.424 | 1.636 | 2.558 | 7.113 | 2.014 | 2.877 | 43.6% | 100.00% | 0.0% |
| `arm2_33m` | 33,623,233 | **5.1916** | 4.522 | 4.812 | 4.378 | 8.618 | 4.491 | 4.460 | 25.9% | 100.00% | 1.0% |

### 維度 2：訓練收斂動力學與數值穩定性
| 模型 | Active 秒數 | Cooldown 秒數 | ρ (實測 / 1-η) | 無 Clip 存活% | 3×LR 存活% | 無 Clip+3×LR% | 100× 黑天鵝振幅保留% | 100× SNR (dB) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m` | 733.2 | 0.8 | — | 100% | 100% | 100% | **1.00%** | 94.5 |
| `arm1_50m` | 2569.4 | 242.9 | — | 100% | 100% | 100% | **94.12%** | 157.7 |
| `arm2_50m` | 5892.5 | 162.0 | 1.0040 / 0.60 | 100% | 100% | 100% | **100.00%** | 157.4 |
| `arm1_33m` | 2598.5 | 273.6 | — | 100% | 100% | 100% | **94.53%** | 157.8 |
| `arm2_33m` | 5917.6 | 164.3 | 1.0043 / 0.60 | 100% | 100% | 100% | **100.00%** | 157.4 |

### 維度 3：硬體效率與顯存牆（TP=2 每卡數據，含 1B Bytes 外推）
| 模型 | VRAM @1K (GB) | VRAM @4K (GB) | VRAM @16K (GB) | 推論狀態斜率 (MB/1K) | 訓練吞吐 Triton (KB/s) | 訓練吞吐 Unfused (KB/s) | 推論吞吐 Triton (KB/s) | 1B Bytes 預估 (min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m` | 0.515 | 1.207 | 5.07 | **8.400** | 478.5 | — | 2376.8 | 34.8 |
| `arm1_50m` | 1.418 | 8.543 | OOM | **4.000** | 79.9 | 65.8 | 170.9 | 208.6 |
| `arm2_50m` | 0.538 | 3.142 | 41.753 | **4.000** | 34.9 | 29.5 | 171.0 | 477.4 |
| `arm1_33m` | 1.348 | 8.329 | OOM | **4.000** | 79.0 | 65.1 | 169.6 | 211.1 |
| `arm2_33m` | 0.454 | 3.045 | 41.678 | **4.000** | 34.7 | 29.3 | 169.7 | 480.8 |

### 維度 4：長距離記憶與動態定址
| 模型 | NIAH 1K Acc% | NIAH 4K Acc% | NIAH 16K Acc% | Extrap 1K→4K ΔBPB | Extrap 1K→8K ΔBPB | 雙溫增益 (2.0 → 1000 @4K) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `arm0_50m` | 1.8% | 6.0% | 1.7% | -0.0313 | -0.9406 | — |
| `arm1_50m` | 8.1% | 9.1% | 10.5% | -0.0502 | -1.0618 | 8.3% → 15.5% |
| `arm2_50m` | 3.3% | 5.2% | 3.8% | -0.0386 | -0.6837 | 2.4% → 0.0% |
| `arm1_33m` | 9.5% | 12.4% | 9.1% | -0.0503 | -1.0542 | 13.1% → 8.3% |
| `arm2_33m` | 3.3% | 2.4% | 3.3% | -0.0424 | -0.6990 | 3.6% → 0.0% |

### 維度 5：物理守恆與內建防幻覺能力
| 模型 | OOD 拒答 AUROC | 指標來源 | Krein 淨能量漂移 | 局部 2 層倒帶延遲 (ms) | 全前向重算 (ms) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `arm0_50m` | **0.0186** | `softmax_entropy` | None | — | — |
| `arm1_50m` | **1.0000** | `conjugate_resonance_margin` | 5.382 | 11.837 | 76.591 |
| `arm2_50m` | **0.9501** | `conjugate_resonance_margin` | 6.17394 | 11.663 | 76.426 |
| `arm1_33m` | **1.0000** | `conjugate_resonance_margin` | 5.90794 | 11.249 | 73.989 |
| `arm2_33m` | **0.9979** | `conjugate_resonance_margin` | 5.72113 | 11.276 | 73.848 |

### 維度 6：跨模態零修改聯合 BPB 與流形隔離度
| 模型 | 聯合 Cross-Modal BPB | 文字 BPB | 程式碼 BPB | PCM 音訊 BPB | 2D 影像 BPB | 平均 |cos| 隔離度 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm0_50m` | **5.1488** | 1.966 | 2.168 | 8.268 | 8.193 | 0.3895 |
| `arm1_50m` | **5.1231** | 2.099 | 1.562 | 8.450 | 8.382 | 0.3858 |
| `arm2_50m` | **7.0196** | 5.519 | 4.926 | 8.881 | 8.753 | 0.2497 |
| `arm1_33m` | **5.1475** | 2.194 | 1.607 | 8.473 | 8.315 | 0.3878 |
| `arm2_33m` | **7.0469** | 5.624 | 4.931 | 8.936 | 8.697 | 0.2551 |

## 三、審稿防禦四大檢核（Reviewer Defenses）
1. **禁止共用學習率**：Phase 1 對 Arm 0 / Arm 1 / Arm 2 分別執行獨立對數網格搜尋，各自取最佳 LR/η 進入 Phase 2（見 `phase1_lr_sweep.json`）。
2. **禁止只看 Step 數不看牆上時間**：`fig2_convergence_dual_axis.png` 同步並排「等原始位元組數」與「等 Active 牆上時間」，並實測 unfused vs Triton-fused 吞吐差距。
3. **Arm 0 不得弱化**：Arm 0 使用現代 Llama 等級架構（RoPE、RMSNorm、SwiGLU、Flash SDPA、Weight-Tied 32K BPE、Cosine Decay、Megatron TP=2）。
4. **Arm 2 徹底斷開跨層梯度圖**：每一層更新前皆強制 `detach()` 並 `assert grad_fn is None`（兩卡同步驗證），實測峰值顯存隨 L 增長大幅下降。

## 四、視覺化圖表索引
- [fig1_six_dim_radar.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig1_six_dim_radar.png)
- [fig2_convergence_dual_axis.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig2_convergence_dual_axis.png)
- [fig3_vram_and_memory_wall.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig3_vram_and_memory_wall.png)
- [fig4_niah_heatmaps_and_dualtemp.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig4_niah_heatmaps_and_dualtemp.png)
- [fig5_stability_blackswan_rewind.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig5_stability_blackswan_rewind.png)
- [fig6_parity_ablation_and_crossmodal.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig6_parity_ablation_and_crossmodal.png)
- [fig7_tp2_thermal_power_telemetry.png](file:///home/tim9510019/special/dsc-three-door-v2/results/supernova/figures/fig7_tp2_thermal_power_telemetry.png)

## 五、誠實科學診斷、數值邊界與後續研究方向
1. **Arm 0 vs Arm 1 各自真實優勢**：`arm1_50m`（`Test BPB 2.8740`）與僅 33.6M 參數的 `arm1_33m`（`2.9028`）在總 Test BPB、`code_math`（`1.606 / 1.636` vs `1.905`）、`classical_4byte`（`2.524 / 2.558` vs `2.595`）、`niah`（`1.972 / 2.014` vs `2.134`）、100× 黑天鵝振幅保留（`94.12% / 94.53%` vs `1.00%`）、KV 推論狀態斜率（`4.000` vs `8.400 MB/1K`）、NIAH 1K–16K、跨模態聯合 BPB 皆勝出；同時誠實呈現 `arm0_50m` 在 `zhtw_nl`（`2.290` vs `2.389`）、`financial_blackswan`（`6.997` vs `7.116`）、原始位元組訓練/推論吞吐（`478.5 / 2376.8 KB/s` vs `79.9 / 170.9 KB/s`）及 16K BPE 壓縮顯存（`5.07 GB`）的優勢。
2. **Arm 2（去耦合 Ascent Sandwich）顯存優勢與收斂診斷**：峰值訓練 VRAM 較 `arm0_50m` 降低 `75.2%–75.5%`（`16.71 / 16.49 GB/GPU` vs `67.25 GB/GPU`），且在 `W=16384` 以 `41.7 GB` 存活（`arm1` BPTT OOM）、黑天鵝振幅保留 `100.00%`、流形隔離度 `0.2497` 最佳；但 Val BPB 在 `39.3 MB` 達最佳 `4.83` 後緩慢回升至 `5.19–5.20`，主因實測收縮率 `ρ ≈ 1.004 > 1.0` 略大於理論 `1 - η = 0.60`，長程累積切線目標過衝（後續可改用更小 `η`、動態衰減 `alpha_seed` 或微批次多步內迴圈）。
3. **維度 5 OOD AUROC 方向性解讀**：`arm0_50m` 採用標準高熵拒答（`softmax_entropy`）測得原始 `AUROC = 0.0186`（對稱 `1 - 0.0186 = 0.9814`），因希臘/西里爾 OOD 字元觸發 32K BPE 單位元組 fallback，使模型對 UTF-8 continuation bytes 產生「低熵過度自信幻覺」；相較下 SUPERNOVA 物理共軛共振邊際（`-margin`）無分詞粒度失真，自然指向正確拒答方向（`arm1_50m/33m = 1.0000`、`arm2 = 0.9501–0.9979`）。
4. **Krein 守恆精度邊界與 320 層極深倒帶數值診斷**：真實 12 層架構（`L·φ_max = 0.96`）在 FP64 下 Krein 漂移 `2.33e-12`、倒帶誤差 `3.82e-14`，FP32 下分別為 `7.02e-4` 與 `1.14e-5`；訓練後 BF16 autocast 實測漂移 `5.38–6.17` 屬低精度捨入累積。而在合成 320 層（固定 `φ_max = 0.08`，總累積 `L·φ_max = 25.6`）壓測中，單向 Lorentz 增強使向量範數放大至 `e^{25.6} ≈ 1.3×10^{11}`，計算 `E_inv = ||Z_p||^2 - ||Z_m||^2 ~ 10^{22} - 10^{22}` 跨越 IEEE-754 FP64 災難性抵銷閾值（`L·φ_max > 18.4`），導致 `guard_True` 與 `guard_False` 皆出現明顯誤差（且 `guard_True` 維持 `tanh` 敏感線性區放大該抵銷雜訊）；未來超深層設計應依 `φ_max = O(1/L)` 縮放或在錨點快取 `E_inv`。
5. **Phase 2 訓練規模與 1B Bytes 外推**：Phase 2 實跑 `200M` 唯一原始位元組（約 238 MB 去重 Train 語料之 0.84 single epoch），並已於維度 3 表格提供基於實測 TP=2 吞吐之 1B Bytes Active 牆上時間外推（`34.8 / 208.6 / 477.4 min`）。
