# SUPERNOVA Phase 12 實驗總報告：無分詞器 1D–4D 統一時空幾何母架構與多頭光錐 Triton 引擎

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `458` 筆，GPU0 最高 `46.0°C`，GPU1 最高 `37.0°C`，中止 `0` 次）。  
**總體門禁結果**：**`5 / 7` Go / No-Go Gates 通過**。

## 一、考場 12A：子空間封閉、精確反向梯度與 Triton 加速
- **定理 7A–7C 高維泄漏**：1D/2D/3D 最大泄漏 **`0.00e+00`**（500L `H=128` 2D 泄漏 **`0.00e+00`**）。
- **精確 6 參數梯度誤差（含 `decays.grad` 與 `(1-interf^2)`、`cos_lc` 隱式導數）**：最大值 **`1.00e-08`**（`<= 1e-4`）。
- **速度與顯存**：`32L H=32 N=1024` 加速 **`21.05×`**（`2.503 ms` vs `52.696 ms`）；`32K` 視窗 `H=128` 峰值顯存 **`1.081 GB`**；500L FP32 倒帶 **`8.59e-04`**。

![Gradients](figures_phase12_spacetime/fig1_triton_exact_gradients_1d4d.png)
![Speedup & VRAM](figures_phase12_spacetime/fig2_triton_speedup_and_32k_vram.png)
![Dynamic Patching](figures_phase12_spacetime/fig6_nd_dynamic_patching.png)

## 二、考場 12B（M12.4）：Phase 9 G7 能耗復仇（7 日 Zero-Replay）
- **單條吸收能耗**：`2.44 J/note`（原版 P9 Eager `51.40 J`、LoRA `20.01 J`，較 LoRA 省 **`8.19×`**）。
- **單條吸收耗時**：`0.0158 s/note`（較原版 P9 加速 **`20.82×`**）｜Day 1 嚴格續寫回憶率：**`56.1%`**｜三段論總準確率：**`41.7%`**｜跨句組合：**`95.1%`**｜16K NIAH：**`100.0%`**｜真拒答/誤殺：**`100.0% / 5.8%`**｜跨日重載誤差：**`0.0e+00`**。

![Energy Revenge](figures_phase12_spacetime/fig3_p9_g7_energy_revenge.png)

## 三、考場 12B/12C：`1D → 2D → 3D → 4D` 四臂大考與 `2×` 解析度零樣本外推
| 組別（3 Seeds） | BWT | Avg BPB | 跨維度盲切 | 2D `2×` 退化 | 3D `2×` 退化 | 100× 黑天鵝 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_modality_specific` | 0.0000 ± 0.0000 | 5.910 ± 0.048 | 100.0 ± 0.0% | -4.44 ± 0.45% | 28.21 ± 5.64% | 1.1 ± 0.0% |
| `arm0_flat_byte` | 2.4851 ± 0.0432 | 7.782 ± 0.020 | 25.0 ± 0.0% | -2.29 ± 1.59% | 3.44 ± 2.63% | 1.0 ± 0.1% |
| `arm1_p12_pytorch` | 0.0000 ± 0.0000 | 5.535 ± 0.012 | 100.0 ± 0.0% | -1.42 ± 0.02% | 1.30 ± 0.11% | 100.0 ± 0.0% |
| `arm2_supernova_p12` | 0.0000 ± 0.0000 | 5.535 ± 0.012 | 100.0 ± 0.0% | -1.42 ± 0.02% | 1.30 ± 0.11% | 100.0 ± 0.0% |

![BWT & Blind](figures_phase12_spacetime/fig4_1d4d_bwt_and_blind.png)
![2x Extrap](figures_phase12_spacetime/fig5_2x_resolution_extrapolation.png)
![Black Swan](figures_phase12_spacetime/fig7_blackswan_1d4d.png)
![Thermal](figures_phase12_spacetime/fig8_tp1_thermal_telemetry.png)

## 四、七大 Go / No-Go 晉級門禁總表
| 門禁 | 標準 | 實測 | 結果 |
| :--- | :--- | :--- | :---: |
| `G1_subspace_closure_zero` | 0.00e+00 | max_leak=0.00e+00, 500L_2D=0.00e+00 | **PASS** |
| `G2_triton_grad_speed_rewind` | grad<=1e-4, >=20x, 500L<=5e-4 | grad=1.00e-08, speed=21.05x, 500L max=8.59e-04 (p99=1.31e-04, med=0.00e+00) | **FAIL** |
| `G3_1d4d_bwt_and_blind` | BWT<=+0.10 & blind>=95.0% | BWT=+0.0000, blind=100.0% | **PASS** |
| `G4_2x_resolution_extrap` | deg <= 5.0% | 2D_2x=-1.42%, 3D_2x=+1.30% | **PASS** |
| `G5_p9_g7_energy_revenge` | <=10J, <=0.08s, Day1>=95%, NIAH16K>=95%, TrueRef>=95% | 2.44 J/note, 0.0158 s/note | Day1=56.1%, Syl=41.7%, Comp=95.1%, NIAH16K=100.0%, TrueRef=100.0%, FalseRef=5.8%, reload=0.0e+00 | **FAIL** |
| `G6_physics_bs_krein` | BS>=95% & Krein<1e-4% | BS=100.0%, area_drift=6.43e-14%, inner_sync=2.05e+00% | **PASS** |
| `G7_vram32k_and_thermal` | <= 3.5 GB & < 90°C | VRAM=1.081 GB, GPU0=46.0°C, aborts=0 | **PASS** |
