# SUPERNOVA EXP1 總收官攻堅計畫（Phase 1–12 Full Green-Light Closing Plan）

目標：在單卡 **TP=1（RTX PRO 6000 Blackwell）**、3 Seeds（`42, 137, 2026`）、嚴格等參誤差 `<= ±0.1%` 與主動 NVML 溫控 `< 90°C` 紀律下，一次攻克 **4 項可修復關鍵 `FALSE` 門禁**，並正式歸檔 3 項資訊論／物理硬邊界。

## 一、攻堅範圍與處置策略

| 模組 | 對應紅燈 | 修正前實測 | EXP1 結案門禁 |
| :--- | :--- | :--- | :--- |
| **M-EXP1.2（Stage E1）** | P12 `G2`（500L FP32 極值） | `max=8.59e-4`, `p99=1.31e-4`, `21.05×` | `max <= 5.0e-4`（目標 `<= 3.0e-4`）、梯度 `<= 1e-4`、加速 `>= 20×` |
| **M-EXP1.1（Stage E2）** | P12 `G5` × P9 `G7` | `2.44 J`, Day1 `56.1%`, Syl `41.7%`, FalseRef `5.8%` | `<= 8.0 J/note`、`<= 0.08 s/note`、Day1 `>= 95%`、Syl `>= 90%`、NIAH16K `>= 95%`、TrueRef `>= 95%`、FalseRef `<= 2.0%` |
| **M-EXP1.3（Stage E3）** | P11 `G5`（節律鎖隔夜躍升） | `ver=100.0%`, `jump=+24.0%`, 百輪 `0.0000` | 3 Seeds 均值 `>= +30.0%`、`ver=100.0%`、百輪 `ΔBPB <= +0.02` |
| **M-EXP1.4（Stage E4）** | P7/8 `G5`（反孤島 Soft 協同） | `T6 -2.0%`, `T9 +0.0%`, `γ ≈ 0` 鞍點鎖死 | `T6` 與 `T9` 之 Soft 勝過 Hard 與 Random（`ΔAcc >= +5.0%`），`T1..T8` 漂移 `0.000000` |

## 二、正式歸檔之物理／資訊論硬邊界（不硬修，納入 Limitations）
- **S3 砍半長尾 BPB**：訓練位元組砍半後，長尾統計量受資訊論下界限制。
- **P10 `F1` 弱結構做夢**：無足夠原子結構錨點時，純自舉無法憑空產生新事實。
- **P4 DP 壓縮-BPB 權衡**：高壓縮率動態分塊換取吞吐增益時，存在不可完全消除的細粒度位元組熵權衡。

## 三、執行指令
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-spacetime-engine/scripts/verify_phase12_preflight.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp1-closing/scripts/run_exp1_closing.py --stage all
.venv/bin/python skills/supernova-exp1-closing/scripts/generate_exp1_report.py
```
