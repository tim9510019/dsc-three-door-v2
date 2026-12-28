# SUPERNOVA 第九節（Phase 5）：持續學習與抗遺忘對照實驗完整計畫

> 對應主計畫文件：`SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx`（Section 8.4 Phase 4 實測摘要 ＋ Section 9 Phase 5）。  
> 硬體與紀律：2× NVIDIA RTX PRO 6000 Blackwell (`sm_120`, TP=2)，嚴格等參（誤差 `≤ ±0.10%`），全程 `<90°C` NVML 主動溫控。

## 一、核心科學命題與四臂＋雙基準線解耦設計

| 實驗組別 | 架構與介面 | 學習與抗遺忘機制 | 實驗定位 |
| :--- | :--- | :--- | :--- |
| **Arm 0-Bare（傳統基準）** | Llama 級 Transformer（32K BPE, RoPE, RMSNorm, SwiGLU） | 全局 BPTT ＋ AdamW（Zero-Replay） | 裸奔 BPTT 基準線 |
| **Arm 0-EWC** | 同 Arm 0 | 全局 BPTT ＋ 歸一化對角 Fisher **EWC 正則化**（Zero-Replay） | 業界最強正則化防遺忘基準 |
| **Arm 0-Replay5%** | 同 Arm 0 | 全局 BPTT ＋ **5% Experience Replay** | 業界最強回放防遺忘基準 |
| **Arm 1（架構消融組）** | SUPERNOVA 純血雙扇區引擎（0 詞表、0 解碼頭） | 全局 BPTT ＋ AdamW（Zero-Replay） | 隔離「正交與雙扇區幾何結構」的抗遺忘貢獻 |
| **Arm 2-Base（純局部組）** | SUPERNOVA 純血雙扇區引擎（同 Arm 1） | `adjoint_sandwich` 局部更新（`assert grad_fn is None`），固定 $\eta$ | 隔離「切斷跨層梯度圖、逐層局部更新」的純淨貢獻 |
| **Arm 2-CL（完全體）** | SUPERNOVA 純血雙扇區引擎（Stage 5C 含 `+10%` 分形節點掛載） | **昇度局部更新 ＋ OOD 共軛共振 $\eta$ 門控 ＋ 深度分層局部切線錨點 ＋ 頂層角速率阻尼** | 驗證選擇性可塑性＋局部更新＋無損擴容 |

## 二、四階段高干擾順序任務流（Stage 5A/5B）＋ 六任務擴展（Stage 5C）

所有任務嚴格切分 Train / Val / Test（0 洩漏），主戰場為 **Zero-Replay（0% 舊資料回放）**：

| 任務 | 領域與資料來源 | 物理與持續學習難題 |
| :---: | :--- | :--- |
| **$T_1$** | 形式化程式碼與數學（`code_math.bin`，Python / Lean 4 / LaTeX） | 嚴格符號語法與括號閉合流形（最古老記憶錨點） |
| **$T_2$** | 繁中自然語言 75% ＋ 古籍 4-Byte 生僻字 25%（`zhtw_nl` + `classical_4byte`） | ASCII → 3B/4B UTF-8 劇變，檢驗零詞表熱插拔與抗沖刷 |
| **$T_3$** | 高頻金融與 100× 黑天鵝突波時序流（`financial_blackswan.bin`, `is_utf8=False`） | 100× 異常幅值衝擊下既有語意流形存活度 |
| **$T_4$** | 零長尾深層因果邏輯鍊（Train 僅 `1–2 hop`，Val `4-hop`，Test `6–16 hop`） | 跨三輪更新後對稱律與閉迴路 16-hop 外推留存 |
| **$T_5$** | 大海撈針長距離鍵值檢索（`niah.bin`, Stage 5C） | 加壓串擾逼近固定容量紅線 |
| **$T_6$** | 結構同構類比＋8-bit PCM 音訊＋2D 空間紋理（`s2_analogy_v2` + 多模態, Stage 5C） | 異質多模態與符號遷移下 `+10%` 分形節點無損擴容 |

## 三、Arm 2-CL 三項原生防遺忘機制

1. **OOD 共軛共振 $\eta$ 門控（Margin-Gated Plasticity）**：複用 `codec.decode_logits` 之 `raw_res` 邊際 $M_t = \text{top}_1 - \text{top}_2$（零額外前向），依 $\eta_t = \eta_{\min} + (1 - \eta_{\min})\sigma((\tau_M - M_t)/s_M)$ 動態門控 `g_top`，高共振熟悉模式自動鎖死、新領域開啟高可塑性。
2. **深度分層 1 層局部切線錨點（Local Tangent Anchor）**：於任務結束時在嚴格斷圖的單層局部 VJP 內計算歸一化對角切線重要性 $\hat{\Omega}_l^{(k)}$，對底層通用語法層與 `codec.P_param` 施加較強錨定 $\rho_{\text{depth}}(l) = 1.0 + \gamma_{\text{depth}}(1 - l/(L-1))^2$。
3. **頂層 `ascent_unfold` 角速率阻尼（$\Delta\theta_{\max}$）**：限制上層（$l \ge L//2$）蝴蝶角度控制器（`down_proj`, `q_shift.thetas`）、Cayley 連通矩陣（`route_R.M`）與 `codec.P_param` 單步 RMS 旋轉幅值 $\le \Delta\theta_{\max}$。

## 四、六大核心 KPI 評估矩陣

1. **逆向遺忘率（BWT）**：$\frac{1}{K-1}\sum_{i=1}^{K-1}(\text{BPB}_{i,K} - \text{BPB}_{i,i})$（越低越好，`≤ 0` 代表零遺忘或反向增強）。
2. **正向遷移率（FWT）**：順序學習 $T_k$ 相較同參數 `Scratch` 的最終 BPB 增益與達到目標 BPB 之步數縮減率。
3. **全任務最終平均 BPB（Avg Final BPB）**：防止「拒絕學習新任務換低遺忘」之帕雷托總指標。
4. **對稱律與物理留存**：學完 $T_1 \to T_4$ 後重測 $T_3$ 100× 黑天鵝振幅保留率、$T_4$ 16-hop 閉迴路準確率、全任務 OOD AUROC。
5. **層級權重漂移（Layer-wise Drift）**：量測 $\Delta W_\ell = \|\theta_\ell^{(T_j)} - \theta_\ell^{(T_1)}\|_2 / (\|\theta_\ell^{(T_1)}\|_2 + 10^{-12})$。
6. **端側線上持續學習顯存與延遲**：單卡 50M、4K 視窗、BS=1/2/4 峰值 VRAM（GB）與單步耗時（ms）。

## 五、三階段執行路線圖

- **Stage 5A（10M 快篩＋校準＋反序）**：EWC `λ ∈ {5,25,100}` 校準、Arm 2-CL 5 點帕雷托掃描、正向 `T1→T4`（25M B/task, 6 臂＋Scratch）、反序 `T4→T1`（防禦 2）。
- **Stage 5B（50M 嚴格等參正式對決）**：50M（±0.03%），50M B/task（總 200M B），6 臂 × **3 隨機種子（42, 137, 2026）**＋Scratch 基準，輸出 `4×4` $R_{i,j}$ 熱力圖與層級漂移曲線。
- **Stage 5C（6 任務串擾紅線與無損擴容）**：50M 基礎、`T1→T6`（40M B/task，總 240M B），監測 $r_{\text{xtalk}} = ((K-1)\varepsilon_{\text{static}} + \Delta t\cdot\delta_{\text{step}})/(E_{\text{sig}}/2)$，觸發 `0.80` 紅線時掛載 `+10.0%` 分形子節點（`Arm 2-CL-Grow`）對決同等參數 `+10.0%` LoRA/Adapter（`Arm 0-Adapter`，兩者皆採零 Task-ID Oracle 之輸入餘弦原型路由器）。

## 六、Go / No-Go 硬性門禁與四大審稿防禦

- **Gate 1（抗遺忘絕對優勢）**：50M Zero-Replay 下，Arm 2-CL 平均 BWT 較 Arm 0-Bare 低 `≥ 50%`、較 Arm 1 低 `≥ 25%`，且持平或優於 Arm 0-EWC。
- **Gate 2（反裝死可塑性）**：Arm 2-CL 於新任務 `T2, T3, T4` 當下 BPB 不落後 Arm 0-Bare 超過 `+0.05 BPB`。
- **Gate 3（對稱律存活）**：學完 `T1→T4` 後，100× 黑天鵝振幅保留 `≥ 90%`、`T4` 16-hop `≥ 95%`、OOD AUROC `≥ 0.99`。
- **Gate 4（端側顯存）**：50M 4K 視窗線上持續學習 Peak VRAM `≤ 12 GB`（較 Arm 0 BPTT 省下 `≥ 65%`）。
- **四大審稿防禦**：(1) 含 EWC 與 5% Replay 雙強基線；(2) Stage 5A 反序 `T4→T1`；(3) 層級權重漂移可視化鐵證；(4) 5B 嚴格鎖死 50M、5C 同步等參擴容 `+10%` Adapter。
