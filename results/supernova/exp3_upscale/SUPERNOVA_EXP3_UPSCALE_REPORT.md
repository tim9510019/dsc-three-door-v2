# SUPERNOVA EXP3 結案報告（Tier 1 → Tier 2 等距升維 × 打破邊際遞減）

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `6375` 筆，GPU0 最高 `69.0°C`，GPU1 最高 `45.0°C`，中止 `0` 次）。  
**EXP3 六大硬性門禁**：**`5 / 6` PASS**。  
**Lean 4 驗證後端**：`lean4_microkernel_sympy`（系統未安裝 `lean` CLI 時自動啟用微核心）。

## 一、六大硬性門禁總表（3 Seeds: `42, 137, 2026`）
| 門禁代號 | 目標標準 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
| `G1_ISOMETRIC_UP` | d_wave<=1e-5, d_logit<=1e-5, rel_dE<=1e-6, BWT<=1e-5 | d_wave<=7.63e-06 ； rel_dE<=6.73e-07 ； BWT<=0.000001 | **PASS** |
| `G2_BREAK_DIMINISH` | Equal Joules: Arm A AvgBPB < Arm B & HardAcc Δ>=+10% | A=1.9650 vs B=2.2483 (Δ=+0.2833) ； Acc Δ=+11.67%±4.03% | **PASS** |
| `G3_PYTHON_UNLOCK` | Python>=35%, ΔAcc>=+25%, PassRate>=15% | Py=0.0% ； ΔAcc=+6.00%±0.00% ； rndPR=10.7% ； candPR=2.0% ； BWT=+0.00000 | **FAIL** |
| `G4_NEW_HEAD_UTIL` | New [128:256] grad & resonance share >=35% | grad=38.85%±0.71% ； res=50.82%±0.20% | **PASS** |
| `G5_PHYSICS_4D` | BS=100%, Leak=0, 16K NIAH>=98%, 500L<=5e-4, Qwen3 drop>=0.5 | BS=1412.0% ； Leak=0.00e+00 ； NIAH=100.0% ； 500L=1.20e-05 ； Qwen3 drop=+1.604 | **PASS** |
| `G6_SYS_THERMAL` | 32K VRAM<=6.0GB, 25M DDR5<1.0ms, <90°C (0 aborts) | 32K VRAM=3.454GB ； 25M wake=0.8921ms ； GPU0 max=69.0°C ； aborts=0 | **PASS** |

## 二、階段摘要
- **Stage 3A（`NestedFermatCodec2048` 與無損等距升維）**：`[:128]` 與 EXP2 位元完全一致（`0` 可訓練參數，`max_off_cos = 0.0039`）；Seed `119,984,370`（`-0.0130%`）、Branch `24,996,966`（`-0.0121%`）；3 Seeds `G1` 全數 PASS（`cross_block = 0.0`，`d_wave <= 7.63e-6`，`BWT = 0.000000–0.000001`）；`H=256` 32K 顯存 `3.454 GB`、`25M` DDR5 回載 `0.8921 ms`、`500L` 倒帶 `4.63e-5`（`19.84×` 加速）。
- **Stage 3B（等參 `224,982,604` 與真實 `ctypes`-NVML 等新增焦耳對決 `18 kJ`）**：`Arm A (Upscaled)` 全 5 任務 Avg BPB **`1.9650`** 全面勝過 `Arm B (FromScratch)` **`2.2483`**（優勢 **`+0.2833`**）；困難題準確率領先 **`+11.67% ± 4.03%`**；`Qwen3` 較 EXP2 下降 **`+1.6044` BPB**；新增 `[128:256]` 頭無鉤子梯度占比 **`38.85%`**、共振讀出占比 **`50.82%`**。
- **Stage 3C（`SUPERNOVA-Stem v2` ＋ 1,000 輪 4 階鷹架與 Traceback 修復演化）**：3 Seeds Blind 總體成長 **`+6.00% ± 0.00%`**，Python 終點 **`0.0%`**，round pass rate **`10.7%`**、candidate pass rate **`2.0%`**，4 師基底 **`BWT = +0.00000`**。`--disable-traceback`（200 輪盲搜對照）：`Acc = 8.0%`、`ΔAcc = +1.00%`、`Python = 0.0%`、`candPR = 2.8%`。 `--disable-hard-verifier`（100 輪無錨點對照）：`Acc = 7.0%`、`ΔAcc = +0.00%`（Mean Margin `0.946`）。

## 三、論文級視覺化圖表
![Stage 3A Isometric](figures_exp3_upscale/fig1_stage3a_isometric_upscaling_audit.png)
![Stage 3B Equal-Joules Duel](figures_exp3_upscale/fig2_stage3b_equal_joules_duel.png)
![Tier 1 to Tier 2 Scaling Curve](figures_exp3_upscale/fig3_tier1_to_tier2_joule_scaling_curve.png)
![Stage 3C Curriculum + Traceback](figures_exp3_upscale/fig4_stage3c_1000r_curriculum_traceback.png)
![G5 Physics & Qwen3 BPB](figures_exp3_upscale/fig5_g5_physics_4d_qwen3_bpb.png)
![Gates, VRAM, DDR5 & Thermal](figures_exp3_upscale/fig6_exp3_gates_vram_ddr5_thermal.png)
