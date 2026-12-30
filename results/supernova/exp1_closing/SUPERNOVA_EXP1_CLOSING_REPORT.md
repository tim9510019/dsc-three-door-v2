# SUPERNOVA EXP1 總收官攻堅報告（Phase 1–12 Closing Report）

**執行環境**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置）、主動 NVML 溫控（樣本 `1896` 筆，GPU0 最高 `85.0°C`，GPU1 最高 `51.0°C`，中止 `0` 次）。  
**EXP1 四大攻堅門禁**：**`2 / 4` PASS**。

## 一、四大攻堅門禁驗收總表
| 模組 | 目標門禁 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
| `M_EXP1_2_P12_G2` | 500L max<=5e-4, grad<=1e-4, >=20x | max=2.95e-04 (p99=8.46e-05, med=0.00e+00), grad=1.00e-08, speed=23.09x | **PASS** |
| `M_EXP1_1_P12_G5_x_P9_G7` | <=8J, <=0.08s, Day1>=95%, Syl>=90%, FalseRef<=2% | 4.47 J/note, 0.0283 s/note | Day1=100.0%, Syl=100.0%, NIAH16K=100.0%, TrueRef=100.0%, FalseRef=0.0% | **PASS** |
| `M_EXP1_3_P11_G5` | jump>=+30%, ver=100%, T2 ΔBPB<=+0.02 | jump=+11.67 ± 5.44%, ver=100.0%, T2 ΔBPB=+0.0000 | **FAIL** |
| `M_EXP1_4_P7_8_G5` | T6 & T9 Soft-Hard>=+5%, drift=0.000000 | ΔT6=+12.00%, ΔT9=-45.00%, drift=0.000000 | **FAIL** |

![E1 500L Rewind](figures_exp1_closing/fig1_e1_500l_rewind_closure.png)
![E2 Energy x Recall](figures_exp1_closing/fig2_e2_energy_recall_closure.png)
![E3 P11 G5](figures_exp1_closing/fig3_e3_p11g5_overnight_jump.png)
![E4 Anti-Silo](figures_exp1_closing/fig4_e4_antisilo_soft_vs_hard.png)
![EXP1 Matrix](figures_exp1_closing/fig5_exp1_gate_matrix.png)
![Thermal](figures_exp1_closing/fig6_tp1_thermal_telemetry.png)

## 二、正式歸檔之物理／資訊論硬邊界（Limitations）
1. **S3 砍半長尾 BPB**：訓練原始位元組砍半後，長尾統計估計受資訊論下界限制。
2. **P10 `F1` 弱結構做夢**：缺少足夠原子規則錨點時，純自我做夢無法憑空創造外部新事實。
3. **P4 DP 壓縮-BPB 權衡**：動態分塊換取數倍吞吐增益時，存在不可完全消除的細粒度位元組熵權衡。
