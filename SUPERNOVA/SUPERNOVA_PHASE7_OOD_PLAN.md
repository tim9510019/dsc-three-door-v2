# SUPERNOVA Phase 7：OOD 自適應擴容與無 Oracle 結構自在切換對照實驗計畫

**日期**：2026-12-28
**硬體與溫控紀律**：單卡 **TP=1**（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 完全閒置）、主動 NVML 溫控（`warn=78°C, pause=83°C, resume=74°C, abort=88°C`，嚴格 `< 90°C`，日誌 `results/supernova/thermal_log_phase7_ood.jsonl`）。

## 一、核心科學命題：打破「結構耦合僵局」

Phase 5 實測指出傳統持續學習與初代 `Arm 2-CL` 的共同死結：所有任務被迫耦合於同一組表徵與座標系（傳統組耦合於 BPE 詞表、RMSNorm 與共享權重；SUPERNOVA 初代 `Arm 2-CL` 耦合於可變動的 `codec.P_param`，導致多任務後 OOD AUROC 從 `1.0000` 跌至 `0.4701`，`BWT = +3.8417`）。

Phase 7 的三大破局機制：
1. **凍結全局正交座標系（Immutable Base Codec）**：鎖死費馬質數跳頻基底並設 `P_param = I`（`requires_grad=False`），每節點各自持有獨立 `logit_scale_k`，根除座標系漂移（`Δcoords = 0.0`）。
2. **零 Oracle 共軛相位自路由（Task-Free Phase Self-Routing）**：以不可變基底波 `W_0(x)` 萃取 `D_desc = 192` 維共軛相位描述子（`φ_0`、lag-`1/2/4/64` 共軛相關、結構統計與內在頻譜一致性 `C_coh`），每節點建立 `M_sub = 2` 子簇白化子空間指紋；推論時透過 Super-Batch 平行計算所有節點共振邊際 `M_k(x)`（額外延遲 `≤ 5%`），搭配 `C_coh` 白雜訊主動拒答門檻與滯後確認視窗（`W_hyst = 3`）。
3. **Krein 零跳變分形擴容與軟性共振協同（50.00M → 75.00M）**：未知結構（`max_k M_k < τ_OOD` 且連觸 `W_hyst` 批高一致性樣本）自動凍結舊節點並掛載 `+5.00M` 零初始化正交分支（`|ΔE| = 0.0`）；透過李代數 `so(D)` 旋轉角軟性線性疊加，維持嚴格正交與可逆性同時達成跨節點正向遷移（`FWT > 0`）。

## 二、五臂嚴格等預算對照組（50.00M → 75.00M，誤差 ≤ ±0.10%）

所有參數統計均**強制計入路由與相位指紋緩衝區（Buffers）**：

| 組別代號 | 架構與擴容機制 | 推論時有無 Task-ID | 訓練方式 | 實驗定位 |
| :--- | :--- | :---: | :--- | :--- |
| **Arm 0-EWC** | Llama（32K BPE）＋ EWC（固定 50.00M） | 無 | 全局 BPTT | 傳統「耦合型」抗遺忘基準 |
| **Arm 0-Adapter-Oracle** | Llama ＋ LoRA/Adapter（50M → 75M） | **有（人工餵給）** | 全局 BPTT | **傳統擴容理論天花板**（主表標灰） |
| **Arm 0-Adapter-Blind** | Llama ＋ LoRA/Adapter ＋ 外掛 Entropy/Prototype OOD Router（50M → 75M） | **無（Task-Free）** | 全局 BPTT | **最公平的傳統直球對手** |
| **Arm 1-OOD-Expand** | SUPERNOVA（凍結 Base Codec ＋ OOD 分形擴容 50M → 75M） | **無（Task-Free）** | 全局 BPTT | 隔離「OOD 幾何自路由擴容」純淨貢獻 |
| **Arm 2-OOD-Expand** | SUPERNOVA（凍結 Base Codec ＋ OOD 分形擴容 50M → 75M） | **無（Task-Free）** | **Phase 6 Super-Batch 昇度局部更新** | **完全體**（低顯存＋高吞吐＋零耦合切換） |

## 三、三大極限壓力測試場景

- **場景 A（T1 → T6 零回放極端異質順序流）**：`T1` 程式碼數學、`T2` 繁中＋4B 古字、`T3` 金融 100× 黑天鵝、`T4` 零長尾多跳邏輯（僅訓 1–2h，測 6–16h）、`T5` 純 8-bit PCM 聲波＋2D 光柵像素、`T6` S2 Domain B 結構同構遷移（僅含 3% 單步對映）。
- **場景 B（無預警盲切混合串流）**：六任務測試集各抽 100 段 `128B` 樣本，隨機打散拼接成 600 段連續盲切串流（零 Task-ID、零邊界提示），量測盲切路由準確率、混淆矩陣、盲切 BPB 與路由延遲開銷。
- **場景 C（假警報與白雜訊防爆壓測）**：Trap 1a（`T1` 詞彙微擾）、Trap 1b（`T2` 詞彙微擾）不應觸發擴容；Trap 2（均勻高熵白雜訊）必須觸發主動拒答（誤觸發擴容 `< 2%`）；平衡 300 ID vs 300 True OOD 評估 AUROC。

## 四、六大硬性 Go / No-Go 晉級門禁

1. **打破遺忘僵局**：`Task-Free BWT (T1..T6) <= +0.15 BPB`
2. **自在切換精度**：跨 6 任務後 OOD AUROC `>= 0.98`；場景 B 盲切零 Oracle 路由準確率 `>= 95.0%`
3. **擴容紀律防爆**：節點數精準對應 `6 ± 1`；白雜訊誤觸發擴容 `< 2%`；總參數 `<= 75.0M`（誤差 `<= ±0.10%`）
4. **物理與對稱滿血**：`T3` 100× 黑天鵝保留 `>= 95.0%`、`T4` 16-hop 外推 `>= 95.0%`、擴容跳變 `|ΔE| = 0.0`
5. **非孤島正向遷移**：Stage 7C `Soft Multi-Node Resonance` 於 `T6` 顯著優於 `Hard Top-1 Island`（`FWT > 0`）
6. **系統與顯存紅線**：32K 視窗訓練 Peak VRAM `<= 5.50 GB`；盲切路由延遲開銷 `<= 5%`；溫控全程 `< 90°C`（0 中止）

## 五、分階段執行路線圖

- **Stage 7A**：10M 規模（`T1→T4`）驗證凍結 Base Codec＋共軛相位指紋將 OOD AUROC 由 `0.47` 拉回 `>= 0.98`，並掃描 `τ_OOD`、`τ_coh` 與 `W_hyst`。
- **Stage 7B**：`50M → 75M` 五臂 × 3 隨機種子（`42, 137, 2026`）完整對決（場景 A/B/C＋32K VRAM／延遲剖析）。
- **Stage 7C**：載入 Stage 7B `T5` 權重，比較 `scratch_5m`、`hard_top1_island` 與 `soft_multinode_resonance` 於 `T6` 與跨領域複合題的正向遷移表現。
