# SUPERNOVA EXP3 實驗計畫書：Tier 1 → Tier 2 等距升維 × 打破學習邊際遞減

## 一、研究背景與目標

延續 **EXP2（`SUPERNOVA-Stem v1`，單卡 TP=1，`5/6` 門禁 PASS，免蒸餾 4 師遷移省 `92.44%` 能耗、`BWT = +0.000000`）**，EXP3 專注解決兩大核心命題：

1. **無損等距升維（Tier 1 → Tier 2）**：將 `D=512, H=128, 50.00M` 種子骨幹無損嵌入 `D=1024, H=256, 120.00M`（`D_max=2048` 嵌套費馬母基底），保留 EXP2 全部 DDR5 冷池記憶（`20M` 分支原生掛載於 `[:128]`）且升維瞬間零跳變、零遺忘。
2. **打破邊際效用遞減與攻克 `G4` 瓶頸**：透過「等新增焦耳（Equal Added Joules）」雙臂對決證明漸進升維優於從 0 重訓；並導入 4 階鷹架出題、非洩漏 Traceback 局部修正與 2D/3D 幾何驗真器，解鎖 Python 與複雜符號推理。

## 二、五大核心模組（M3.1–M3.5）

| 模組 | 規格與設計重點 |
| :--- | :--- |
| **M3.1 嵌套母基底 `D_max=2048`** | 凍結不可訓練（`0` 參數）；`[:512]` 與 EXP2 `FrozenBaseCodec512` 位元對齊；`[512:1024]` 為 EXP3 解鎖；`[1024:2048]` 預留 EXP4。 |
| **M3.2 塊對角等距升維** | `in_proj`、`w_q/w_k`、`head_mix.M`、`w_up/w_down` 塊對角嵌入，`core[:,128:]` 恆等初始化，`SO(2)` Givens 讀出角 `theta_read=0.0`，確保瞬間 `|ΔE|=0.0`、`BWT=0.0`。升維檢核通過後再啟動 `γ_init=0.10` 對稱耦合暖啟動。 |
| **M3.3 非對稱大種子架構** | 種子 `N0`: `L=24, H=256, H_ffn=2275`（`119,984,370`, `-0.013%`）；新分形節點 `N_k`: `L=10, H=256, H_ffn=1047`（`24,996,966`, `-0.012%`）；活躍上限 `500.0M`、32K VRAM `<= 6.0 GB`。 |
| **M3.4 鷹架＋Traceback 修復** | 4 階 Curriculum Challenger ＋ 3 次嘗試（第 1 次平行探索，失敗時將精簡例外/行號 `ERR:...` 轉回饋供第 2、3 次局部修正，嚴禁洩漏標準答案）。 |
| **M3.5 2D/3D 幾何驗真器** | 除 Python / SymPy / Lean 4（微核心或 CLI）外，新增解析 2D/3D 幾何驗真器（`geom2d_dot`, `geom2d_dist2`, `geom3d_norm2`, `geom3d_dot`）。 |

## 三、等新增焦耳雙臂對照（Stage 3B）

所有實驗嚴格於單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`）、3 Seeds（`42, 137, 2026`）、NVML 溫控 `< 90.0°C`（中止 `0` 次）執行：

- **Arm A（`EXP3-Upscaled`）**：由 EXP2 `stem_v1` 等距升維至 `120M → 500M`（0 新增焦耳繼承 4 師基底與冷池），僅投入新增焦耳預算 `ΔE` 專攻 `Qwen3` 升級與 Tier 2 進階多模態推理。
- **Arm B（`EXP3-FromScratch`）**：同參 `120M → 500M` 隨機初始化重訓，由即時 20 Hz NVML 功耗積分強制停止於與 Arm A 完全相等之 `ΔE`（誤差 `<= ±1.5%`）。

## 四、六大硬性驗收門禁（G1–G6）

| 門禁代號 | 硬性通關標準 |
| :--- | :--- |
| **`G1_ISOMETRIC_UP`** | 升維瞬間 `max_wave_diff <= 1e-5`、`max_logit_diff <= 1e-5`、`|ΔE| == 0.0`、`4T BWT == 0.000000` |
| **`G2_BREAK_DIMINISH`** | 等新增焦耳下 `Arm A` 全 5 任務 Avg BPB 低於 `Arm B` 且困難題 `Acc` 領先 `>= +10.0%` |
| **`G3_PYTHON_UNLOCK`** | 1,000 輪鷹架＋Traceback 後 Python `>= 35%`、總體困難題 `ΔAcc >= +25.0%`、沙盒通過率 `>= 15%` |
| **`G4_NEW_HEAD_UTIL`** | 新增 `[128:256]` 光錐頭在未掛鉤原始梯度與共振讀出占比皆 `>= 35%` |
| **`G5_PHYSICS_4D`** | 100× 黑天鵝 `100%`、1D–4D 泄漏 `0.00e+00`、16K NIAH `>= 98%`、`H=256` 500L FP32 `<= 5e-4`、`Qwen3` BPB 較 EXP2 下降 `>= 0.5` |
| **`G6_SYS_THERMAL`** | 500M 活躍上限下 32K VRAM `<= 6.0 GB`、`25M` DDR5 回載 `< 1.0 ms`、NVML 全程 `< 90.0°C`（`0` 中止） |

## 五、四階段執行路線圖

1. **Stage 3A**：`NestedFermatCodec2048` 嵌套對齊、3 Seeds `G1` 無損升維驗證、`H=256` 物理與 `32K VRAM / 25M DDR5` 預檢。
2. **Stage 3B**：`Arm A` vs `Arm B` 等新增焦耳對決（3 Seeds），驗證 `G2`、`G4` 與 `Qwen3` BPB 降幅。
3. **Stage 3C**：鍛造 `SUPERNOVA-Stem v2` ＋ 1,000 輪 4 階鷹架與 Traceback 對練（含 `--disable-traceback` 200 輪與 `--disable-hard-verifier` 100 輪對照組）＋ `G5` 物理全檢。
4. **Stage 3D**：產出 `master_exp3_results.json`、6 張論文級圖表、`SUPERNOVA_EXP3_UPSCALE_REPORT.md` 並更新主控 DOCX 第 `十九、` 節。
