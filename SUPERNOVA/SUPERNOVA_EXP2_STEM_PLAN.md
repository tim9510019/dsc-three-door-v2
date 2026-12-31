# SUPERNOVA EXP2 完整實作規格書（Engineering Implementation Specification）

本規格書鎖定 EXP1（Phase 1–12 ＋ E1–E4）實測驗證之最強組件，定義從 0 建構 **SUPERNOVA-Stem v1（幹細胞母體）** 並執行 **1,000 輪多機角色對練** 的完整工程介面、資料協議、狀態機與自動化驗收管線。

## 一、鎖定底座規格與專案目錄結構

| 規格項目 | 鎖定值 | 來源依據 |
| --- | --- | --- |
| **運算環境** | 單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，RTX PRO 6000 Blackwell 96 GB）＋ Host DDR5 | EXP1 全程單卡無跨卡通訊瓶頸 |
| **溫控紅線** | NVML 主動監控，GPU 溫度嚴格低於 `90.0°C`（`84°C` 暫停降溫、`88.5°C` 緊急中止，目標 0 中止） | `thermal_monitor.py` |
| **核心算子** | `H × 4D` 多頭光錐 Triton 引擎（`phi_scale = 0.80 / L` ＋ 外層 FP64 本徵轉換） | `M-EXP1.2`（`23.09×` 加速、`max=2.95e-4`） |
| **寫入引擎** | 自適應 2–3 步早停局部昇度鎖相寫入 ＋ 4-Byte 生僻字雙區間 Margin 校準 | `M-EXP1.1`（`4.47 J/note`、回憶 `100%`） |
| **容量生命週期** | **M11.1 重疊門檻分流**（`τ_merge = 0.78`、DDR5 冷卸載）＋ **M11.2 生物節律鎖** | Phase 11（`BWT = +0.0021`、百輪 `0.0000`） |
| **跨節點路由** | **條件門控橋接**：類比遷移開 `VisibleSectorOrthogonalBridge`；精確問答／程式強制 **Top-1 Hard** | `M-EXP1.4`（取 `T6 +12%`、避 `T9 -45%`） |
| **參數鎖定** | `N0 = 50.00M ± 0.1%`（`L=24, D=512, H=128, H_ffn=1951`）；分形節點 `20.00M ± 0.1%`（`L=10, H_ffn=1866`） | 嚴格等參紀律 |
| **隨機種子** | 3 Seeds（`42, 137, 2026`），全程 **Zero-Replay** | EXP1 嚴格對照紀律 |

## 二、四位開源老師與免蒸餾協議

- `qwen3`（`Qwen/Qwen3-8B`）：繁體中文自然語言、4-Byte 古籍生僻字與邏輯推演（2,000 條，90/10 切分）
- `llama31`（`Meta-Llama-3.1-8B-Instruct`）：Python 演算法、程式碼與單元測試（2,000 條，90/10 切分）
- `deepseek_r1`（`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`）：多跳邏輯、符號數學與 Lean 4 證明骨架（2,000 條，90/10 切分）
- `qwen3_vl`（`Qwen3-VL-8B-Instruct`）：2D/3D 幾何渲染影像之座標幾何位元組軌跡（2,000 條，90/10 切分）

嚴禁儲存任何老師 Logits；所有輸出剝離 BPE 轉為統一 `SpacetimeBytePacket` 原始位元組場進入凍結 `Base Codec`。

## 三、三階段管線與六大硬性門禁

1. **Stage 1（`stage1_multiteacher_transfer.py`）**：雙師快篩（Stage 2A）→ 四師全量移植（Stage 2B）＋ 真實多師 KL 蒸餾能耗對照基準。
2. **Stage 2（`stage2_forge_stem_v1.py`）**：500 題跨領域複合＋精確程式碼微調、M11.2 節律鎖 NREM 壓縮、幹細胞出廠門禁（200 條未見台灣法學／半導體規格 `< 5 min` 吸收）、完整 `G5_PHYSICS_4D` 稽核。
3. **Stage 3（`stage3_roleplay_evolution.py`）**：`Challenger / Solver / Verifier / Consolidator` 四角 1,000 輪對練演化（隔離沙盒 Python / SymPy / Lean 4 micro-kernel），另跑 100 輪 `--disable-hard-verifier` 防崩潰對照組。

| 門禁代號 | 驗收項目 | 硬性通關標準 |
| --- | --- | --- |
| `G1_TRANSFER_EFF` | 免蒸餾遷移能耗與成本 | `<= 6.0 J/note`；較傳統多師 KL 蒸餾省 `>= 80%` |
| `G2_ZERO_CONFLICT` | 四師順序移植零衝突 | Zero-Replay `BWT <= +0.05 BPB`；`OOD AUROC >= 0.98` |
| `G3_STEM_DIFF` | 幹細胞一鍵分化能力 | 全新領域 `< 5 min` 吸收、回憶 `>= 95%`、原基底 `BWT <= +0.05`；真拒答 `>= 98%`、4B 誤殺 `<= 2%` |
| `G4_ROLEPLAY_GROW` | 1,000 輪角色對練成長 | 困難題與長尾外推單調成長 `ΔAcc >= +20.0%`，舊基礎能力零衰退 |
| `G5_PHYSICS_4D` | 物理守恆與跨維度封閉 | `100×` 黑天鵝 `100%`；1D–4D 泄漏 `0.00e+00`；`16K NIAH >= 98%`；500L FP32 `<= 5e-4` |
| `G6_SYS_THERMAL` | 系統顯存與溫控紅線 | 長程活躍 VRAM `<= 6.0 GB`；DDR5 回載 `< 1.0 ms`；全程 `< 90°C`（0 中止） |
