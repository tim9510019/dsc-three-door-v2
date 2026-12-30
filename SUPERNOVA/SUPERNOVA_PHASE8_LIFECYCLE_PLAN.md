# SUPERNOVA Phase 8：有機動態容量生命週期與開放世界持續智能對照實驗計畫

**日期**：2026-12-29  
**執行硬體與溫控紀律**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 完全閒置）、主動 NVML 溫控（`warn=78°C, pause=83°C, resume=74°C, abort=88°C`，嚴格 `< 90°C`，日誌 `results/supernova/thermal_log_phase8_lifecycle.jsonl`）。

## 一、核心四大原生機制閉環

1. **凍結全局正交座標系（Immutable Base Codec）**：鎖死費馬跳頻基底並設 `P_param = I`（`requires_grad=False`），徹底消除跨任務座標漂移（`Δcoords = 0.0`）。
2. **三態分流防爆引擎（`TriStateLifecycleRouter`）**：以 Super-Batch 平行計算 `M_k(x)` 與內在結構一致性 `S_struct(x)`，搭配滯後視窗 `W_hyst = 3`：
   - **已知結構（`KNOWN`）**：`max_k M_k >= τ_known` → 喚醒既有節點（`T7` 回歸以低 `η` 保護吸收，零重複膨脹）。
   - **未知有效結構（`GROW`）**：`max_k M_k < τ_ood` 且 `S_struct >= τ_struct` → 凍結舊節點，執行 Krein 零跳變生長（`FP64 |ΔE| < 1e-11`）。
   - **高熵白雜訊（`REFUSE_NOISE`）**：`max_k M_k < τ_ood` 且 `S_struct < τ_struct` → 主動拒答，嚴禁擴容（誤觸發 `< 2%`）。
3. **睡眠正交合併 × 記憶代謝（Sleep Orthogonal Subspace Merge）**：偵測節點子空間重疊度 `cos(U_i, U_j)`；預算超過上限（Stage 8C 壓至 `60.0M`）時執行李代數 `so(H)` 合併與無回放睡眠自我蒸餾（舊任務 BPB 惡化 `<= +0.02`）。
4. **冷熱分層卸載（Tiered Cold/Hot Host DDR5 Offload）**：GPU HBM 僅常駐活躍 Top-`K_hot = 2` 節點與全節點指紋表（`< 64 KB/節點`），冷節點卸載至 Pinned Host DDR5（BF16），喚醒延遲 `< 2.0 ms`。

## 二、六臂嚴格等預算對照矩陣（誤差 ≤ ±0.10%）

| 組別代號 | 容量配置（初始 → 上限） | 有無 Task-ID | 定位 |
| :--- | :---: | :---: | :--- |
| **Arm 0-EWC** | 固定 `50.0M` | 無 | 傳統「賭小容量＋耦合」基準 |
| **Arm 0-Overprov** | 固定 `100.0M` | 無 | 傳統「賭大容量」超配基準 |
| **Arm 0-Adapter-Oracle*** | `50.0M → 75.0M` | **有（人工）** | 傳統擴容理論天花板（主表標灰） |
| **Arm 0-Adapter-Blind** | `50.0M → 75.0M` | **無** | 最公平的傳統直球對手 |
| **Arm 1-OOD-Lifecycle** | **`30.0M → 75.0M`** | **無** | 隔離生命週期純淨貢獻（BPTT） |
| **Arm 2-OOD-Lifecycle** | **`30.0M → 75.0M`** | **無** | 完全體（Phase 6 Super-Batch 昇度局部更新） |

## 三、四大開放世界考場（Arenas A–D）與八大 Go / No-Go 門禁

- **考場 A（`T1 → T10` 零回放開放演進流）**：涵蓋突變（`T1–T6`）、回歸（`T7` 進階程式碼）、漸進漂移（`T8` 現代文 → 文言法律條文）、雙域複合推理（`T9` 繁中＋程式碼驗證＋邏輯推演）與白雜訊對抗攻擊（`T10`）。
- **考場 B（32K 變長高速盲切串流）**：`128–512B` 隨機交錯連續 `32,768B` 串流，零 Task-ID 路由準確率與延遲開銷。
- **考場 C（零先驗容量經濟學）**：累計 FLOPs、累計 VRAM-Hours（GB·hr）與最終平均 BPB 比較。
- **考場 D（反孤島與正交合併壓測）**：Stage 8C `75M → 60M` 合併與 DDR5 卸載；Stage 8D `T6`/`T9` Soft vs Hard Top-1 vs Random Router 消融。

**八大門禁**：(1) OOD AUROC `>= 0.9800`；(2) Task-Free BWT `<= +0.15 BPB`；(3) 盲切路由 `>= 95.0%` 且開銷 `<= 5%`；(4) `T7` 回歸喚醒 `>= 95%`、`T10` 誤擴容 `< 2%`、節點數誤差 `<= ±1`；(5) Stage 8D Soft 勝 Hard（`ΔAcc >= +5%`, `FWT > 0`）；(6) `T3` 黑天鵝 `>= 95%`、`T4` 16-hop `>= 95%`、擴容 `|ΔE| = 0`；(7) 合併 BPB 惡化 `<= +0.02`、DDR5 回載 `< 2.0 ms`；(8) 32K 活躍 VRAM `<= 6.0 GB`、VRAM-Hours 省 `>= 60%`、溫控 `< 90°C`。
