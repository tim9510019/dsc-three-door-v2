# SUPERNOVA Phase 11 實驗總報告：低重疊合併防掉點 × 百輪做夢生物節律鎖精準補丁

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `10436` 筆，GPU0 最高 `84.0°C`，GPU1 最高 `53.0°C`，中止 `0` 次）。  
**總體門禁結果**：**`5 / 6` Go / No-Go Gates 通過**｜`F2` 百輪做夢崩潰解除：**`True`**。

## 一、預檢驗證（Pre-Flight）
- **等參鎖定**：`30.06M → 60.05M`（誤差 `+0.0760% ≤ ±0.10%`），指紋 **`25.66 KB/node`**。
- **`SharedTrunkGivensAdapter(rank=4)`**：參數量 **`3.96%`**（`< 5%`），零初始化誤差 **`0.00e+00`**，FP64 Krein 漂移 **`1.76e-12`**。
- **`MonotoneTriStateRouter`**：Phase 8C 既有權重 Arena B 32K 盲切準確率從 `91.84%` 修復至 **`98.98%`**。
- **`CircadianDreamLock`**：`100` 次休眠請求精準執行 **`4` 次**、攔截 **`96` 次（`100.0%`）**。

## 二、考場 11A：Phase 8C 復仇壓測與 60M 活躍上限 12 任務馬拉松
- **Phase 8C 復仇對照（Arm 2，3 Seeds）**：原版強制合併 `ΔBPB = 0.9435 ± 0.0230` → **M11.1 `ΔBPB = 0.0001 ± 0.0001`**，32K 盲切準確率 **`98.98 ± 0.00%`**，總切換開銷 **`7.42 ± 0.99%`**（DDR5 `p95 = 0.6757 ms`）。

| 組別（12 任務 3 Seeds） | BWT | Avg Final BPB | 單次最大 ΔBPB | 32K 盲切 | 切換開銷 | 100× 黑天鵝 | 峰值 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p10_unpatched` | 1.2562 ± 0.1169 | 5.3084 ± 0.1577 | 1.2562 ± 0.1169 | — | 0.00 ± 0.00% | 100.0 ± 0.0% | 2.58 ± 0.00 GB |
| `p11_patch1_only` | 0.0021 ± 0.0030 | 4.0489 ± 0.0143 | 0.0225 ± 0.0318 | 100.00 ± 0.00% | 6.80 ± 0.33% | 100.0 ± 0.0% | 5.76 ± 0.04 GB |
| `p11_patch2_only` | 1.2620 ± 0.1208 | 5.3149 ± 0.1690 | 1.2620 ± 0.1208 | — | 0.00 ± 0.00% | 100.0 ± 0.0% | 2.58 ± 0.00 GB |
| `supernova_p11` | 0.0021 ± 0.0030 | 4.0489 ± 0.0143 | 0.0225 ± 0.0318 | 100.00 ± 0.00% | 6.80 ± 0.33% | 100.0 ± 0.0% | 5.76 ± 0.04 GB |

![P8C Revenge](figures_phase11_patch/fig1_p8c_revenge_merge_vs_m11_1.png)
![Sawtooth & Tiers](figures_phase11_patch/fig2_arena11a_12task_sawtooth_and_tiers.png)
![BWT 4 Arms](figures_phase11_patch/fig3_arena11a_bwt_4arms.png)
![Blind & DDR5 Wake](figures_phase11_patch/fig4_arena11a_32k_blind_and_ddr5_wake.png)

## 三、考場 11B：雙軌百輪做夢壓力測試
| 組別（3 Seeds） | 空轉攔截率 | 隔夜 4–16h 躍升 | 夢境正確率 | 百輪 ΔBPB | 中文 OOD 拒答下限 | 英文 OOD 拒答下限 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p10_unpatched` | 0.0 ± 0.0% | 44.3 ± 8.1% | 92.7 ± 1.5% | 4.9083 ± 0.4518 | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `p11_patch1_only` | 0.0 ± 0.0% | 44.3 ± 8.1% | 92.7 ± 1.5% | 4.9083 ± 0.4518 | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `p11_patch2_only` | 100.0 ± 0.0% | 24.0 ± 9.9% | 100.0 ± 0.0% | 0.0000 ± 0.0000 | 100.0 ± 0.0% | 100.0 ± 0.0% |
| `supernova_p11` | 100.0 ± 0.0% | 24.0 ± 9.9% | 100.0 ± 0.0% | 0.0000 ± 0.0000 | 100.0 ± 0.0% | 100.0 ± 0.0% |

- **生物節律 `.pt` 持久化驗證**：檔案大小 `0.287 MB`，權重重載誤差 **`0.0`**，`dream_budget` 完全一致：**`True`**。

![Track 1](figures_phase11_patch/fig5_arena11b_track1_circadian_and_overnight.png)
![Track 2](figures_phase11_patch/fig6_arena11b_track2_100round_bpb_and_refusal.png)
![Physics](figures_phase11_patch/fig7_physics_blackswan_vram_krein.png)
![Thermal](figures_phase11_patch/fig8_tp1_thermal_telemetry.png)

## 四、六大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_merge_delta_le_0p05` | <= +0.05 BPB & 0 forced low merge | P8C=+0.0001 (old +0.9435), max_sd=+0.0225, forced_low=0 | **PASS** |
| `G2_12task_bwt_le_0p15` | <= +0.15 BPB | +0.0021 | **PASS** |
| `G3_blind_acc_and_overhead` | Blind>=95.0% & DDR5 wake OH<=5.0% | P8C=98.98% (wake=1.71%, route=5.71%, tot=7.42%, p95=0.676ms) | 12T=100.00% (wake=1.72%, tot=6.80%) | **PASS** |
| `G4_100round_zero_collapse` | ΔBPB<=+0.02 & ref>=98.0% | Δ=+0.0000, zh_ref=100.0%, ascii_ref=100.0% | **PASS** |
| `G5_overnight_jump_ge_30` | >= +30.0% & ver=100.0% | jump=+24.00%, ver=100.00%, intercept=100.0% | **FAIL** |
| `G6_physics_vram_thermal` | BS=100%, 32K active VRAM<=4.5GB, <90C | BS=100.0%, 32K_VRAM=1.041GB (bs64_train=5.758GB), GPU0=84.0°C, aborts=0 | **PASS** |
