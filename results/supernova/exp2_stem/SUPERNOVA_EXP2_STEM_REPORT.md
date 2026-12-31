# SUPERNOVA EXP2 結案報告（SUPERNOVA-Stem v1 ＋ 1,000 輪多機角色對練）

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `7426` 筆，GPU0 最高 `73.0°C`，GPU1 最高 `45.0°C`，中止 `0` 次）。  
**EXP2 六大硬性門禁**：**`5 / 6` PASS**。  
**Lean 4 驗證後端**：`lean4_microkernel_sympy`（若系統安裝 `lean` CLI 自動切換原生執行）。

## 一、六大硬性門禁總表（3 Seeds: `42, 137, 2026`）
| 門禁代號 | 目標標準 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
| `G1_TRANSFER_EFF` | <=6.0 J/note & >=80% saved vs KL | 2.458 ± 0.072 J/note (92.4% saved vs KL 32.5J) | **PASS** |
| `G2_ZERO_CONFLICT` | BWT<=+0.05 BPB & OOD AUROC>=0.98 | BWT=+0.000000 ± 0.000000 BPB | AUROC=1.0000 ± 0.0000 | **PASS** |
| `G3_STEM_DIFF` | <300s, Rec>=95%, BWT<=+0.05, TrueRef>=98%, 4B<=2% | 39.7s | Rec=100.0% ± 0.0% | BWT=+0.000000 | Ref=100.0%/0.0% | **PASS** |
| `G4_ROLEPLAY_GROW` | ΔAcc>=+20.0% & 4T BWT<=+0.05 | ΔAcc=+15.83% ± 2.95% (3 seeds) | 4T BWT=+0.00000 | **FAIL** |
| `G5_PHYSICS_4D` | 100xBS=100%, Leak=0.00e+00, 16K NIAH>=98%, 500L<=5e-4 | BS=100.00% | Leak=0.00e+00 | NIAH16K=100.0% | 500L=2.95e-04 | **PASS** |
| `G6_SYS_THERMAL` | VRAM<=6.0GB, DDR5 wake<1.0ms, <90°C (0 aborts) | maxVRAM=2.258GB | wake=0.717ms | GPU0 max=73.0°C | aborts=0 | **PASS** |

## 二、階段摘要
- **Stage 1（免蒸餾 4 師移植，零 Logits 儲存）**：依序接入 `Qwen3-8B`、`Llama-3.1-8B-Instruct`、`DeepSeek-R1-Distill-Qwen-7B`、`Qwen3-VL-8B-Instruct`（各 2,000 條，90/10 切分），平均能耗 `2.458 J/note`（較真實 GPU0 KL 蒸餾省 `92.4%`），Zero-Replay `BWT = +0.000000 BPB`，`OOD AUROC = 1.0000`。
- **Stage 2（鍛造 `SUPERNOVA-Stem v1` 與出廠門禁）**：500 題跨領域類比＋精確程式碼微調＋M11.2 節律鎖 NREM 壓縮；200 條未見台灣半導體／法學規格一鍵分化耗時 `39.7s`、回憶率 `100.0%`、原 4 師 `BWT = +0.000000`。
- **Stage 3（1,000 輪四角對練演化）**：`Challenger / Solver / Verifier / Consolidator` 3 Seeds 平均困難題與 4–16 跳長尾外推成長 `+15.83% ± 2.95%`，4 師基底 `BWT = +0.00000`。對照組（`--disable-hard-verifier`, 100 輪）：`Acc = 18.8%`、`ΔAcc = +2.50%`（Mean Margin `0.826`，無硬性外部錨點導致退化／崩潰）。

## 三、論文級視覺化圖表
![G1 & G2 Stage 1](figures_exp2_stem/fig1_stage1_multiteacher_energy_vs_kl.png)
![G3 & Routing Stage 2](figures_exp2_stem/fig2_stage2_stem_differentiation_and_routing.png)
![G4 1000-Round Evolution](figures_exp2_stem/fig3_stage3_1000r_roleplay_evolution.png)
![M11.1 VRAM & DDR5](figures_exp2_stem/fig4_m11_1_m11_2_vram_ddr5_lifecycle.png)
![G5 4D Physics & 16K NIAH](figures_exp2_stem/fig5_g5_physics_4d_and_niah.png)
![Gates & Thermal](figures_exp2_stem/fig6_exp2_gates_and_thermal.png)
