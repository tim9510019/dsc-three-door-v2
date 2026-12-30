# SUPERNOVA Phase 9：端側自主進化科研知識腦實驗計畫（Edge Autonomous Evolving Research Knowledge Brain）

> **銜接階段**：Phase 8 有機動態容量生命週期完成後無縫啟動  
> **執行環境**：單卡 TP=1（`CUDA_VISIBLE_DEVICES=0`，`GPU 1` 閒置），全程 NVML 主動溫控 `< 90°C`（`warn=78°C, pause=83°C, resume=74°C, abort=88°C`），並即時積分硬體功耗（Joules）

---

## 一、研究動機（Motivation）

1. **戰略轉向「端側自主進化科研知識腦」**：避開千卡雲端通用死背戰場，直擊個人專業知識庫的雙重死局——外掛向量庫（RAG）無法閉合跨文件多跳三段論（$A\to B, B\to C \implies A\to C$）且受限 BPE 切碎 4-Byte 生僻字；參數微調（LoRA / BPTT）則受限 $O(L)$ 顯存牆、Zero-Replay 災難性遺忘與 OOD 幻覺。
2. **物理級 $O(1)$ 零快取與逐頻段精確守恆**：導入 `261229` 最新驗證之 Lean 4 光錐零快取旋量流（$Z_{t+1} = e^{j\phi}e^{i\theta}Z_t$）與史特蘭二階對稱分裂＋16 頻段光錐雙曲譜（`GaugeMultibandSpinorLayer`），將 2,000 步額外顯存壓平至水平線（$\le 15\text{ MB}$，省 $>600\times$）並達成逐頻段 Krein 漂移 $< 10^{-4}\%$。
3. **徹底拆除 `261229` 原型三顆工程地雷**：
   - **拔除隱藏全量 Replay**：刪除 `archived_notes` 全量重溫，嚴格落實 **100% Zero-Replay**（$O(1)$ 單條吸收）。
   - **拔除靜態 `cell_gates`**：改採凍結 `Base Codec` 正交座標系＋輸入條件化共軛相位指紋路由（16 細胞不稀釋）。
   - **拔除寫死 Alibi `-0.15`**：升級為**多尺度異質衰減斜率**（近距結構泛化組 $\lambda_i \in [0.05, 0.30]$＋遠距全域檢索組 $\lambda_j = 0$）。

---

## 二、核心架構模組（M9.1～M9.3）

- **M9.1 `GaugeMultibandSpinorLayer` & `StrangMultibandReversibleFunction`**：史特蘭二階對稱分裂 $B(0.5) \circ \text{Boost}_{K=16}(1.0) \circ B(0.5)$、多頻率載波基底偏置 `linspace(0.10, 0.70, 16)`、無 `if-else` 平滑作用量煞車、真正 $O(1)$ 零快取 `autograd.Function`（僅存最終終點 `(xv, xd)`）。
- **M9.2 `MultiScaleZoomSpinorCell` & `MultiHopPhasePropagator`**：弱絕對位置編碼（`0.05`）、細胞獨立變焦溫度（`init_temp=2.0`）、異質 Alibi 斜率分組與多跳相位傳遞（支撐 2～4 跳三段論推理）。
- **M9.3 `DualTierMetabolicMemory` & `RedLightRewindRescue`**：短期流動池（$\gamma = 0.86$ 自然衰減，一次性雜訊有限步自噬淘汰）、長期固化門檻（$\text{hits} \ge 2$ 且 $E \ge 0.72$，僅存 `end_snapshot` 解析倒帶還原）、前 5 位元組共軛共振邊際熔斷拒答與 $1.5\times$ 對抗污染健康快照局部倒帶救援（$< 10\text{ ms}$）。

---

## 三、四臂主對照 ＋ 四項拆彈消融組（嚴格等參 $\le \pm 0.1\%$，3 Seeds）

| 組別代號 | 架構與記憶機制 | 增量寫入與防遺忘條件 | 實驗定位 |
| :--- | :--- | :--- | :--- |
| **`baseline_rag`** | 50M Llama ＋ 外掛向量庫（Dense Embedding Top-$k$） | 寫入向量索引（不更新權重） | 業界外掛記憶基準 |
| **`baseline_lora`** | 50M $\to$ 75M Llama ＋ 增量 LoRA | **Zero-Replay** 全局 BPTT 微調 | 業界參數化增量基準 |
| **`supernova_p8`** | Phase 8 有機動態容量版（舊耦合層） | **Zero-Replay** OOD 分形擴容 | 跨階段基線 |
| **`supernova_p9`** | 光錐零快取 Pro ＋ 多尺度變焦 Alibi ＋ 雙層代謝與紅燈救援（16 細胞＋DDR5） | **Zero-Replay** 細胞分裂＋雙層代謝 | **Phase 9 完全體** |
| **`abl1_no_strang16`** | 關閉史特蘭 16 頻段（單頻＋零載波＋無史特蘭） | 同 `supernova_p9` | 消融 M9.1 |
| **`abl2_fixed_alibi`** | 關閉多尺度 Alibi（全頭寫死 `-0.15 * rel_dist`） | 同 `supernova_p9` | 消融 M9.2 / 地雷 3 |
| **`abl3_no_metabolism`** | 關閉短期代謝池（雜訊直寫長期） | 同 `supernova_p9` | 消融 M9.3 |
| **`abl4_static_gates`** | 關閉輸入條件相位路由（改靜態 `cell_gates`） | 同 `supernova_p9` | 消融地雷 2 |

---

## 四、7 日真實科研知識腦考場（Zero-Leakage）

1. **Day 1～Day 7 異質增量筆記**（每日強制磁碟 `save/load` 冷重啟，0% Replay）：Lean 4 定理與 $A\to B$、PyTorch $O(1)$ 算子與 $C\to D$、繁中筆記＋雜訊、跨日橋接 $B\to C$、4-Byte 古籍生僻字＋雜訊、黑天鵝規則與 $D\to E$、跨領域綜合規則。
2. **跨句組合泛化集**：僅訓 $(S_1, V_1)$ 與 $(S_2, V_2)$，盲測 $\ge 40$ 筆未共現 $(S_1, V_2)$、$(S_2, V_1)$（含變長主語位移）。
3. **跨日多跳三段論集**：$P_{\text{train}}(A\to C/D/E)=0$，Day 7 盲測 $\ge 40$ 條 2～4 跳鏈式推導。
4. **4K & 16K NIAH 大海撈針集**：檢驗多尺度 Alibi 與寫死 `-0.15` 對長距檢索之影響。
5. **雙邊拒答與誤殺平衡集**：$\ge 100$ 題未知外部即時問題（True Refusal $\ge 98\%$）vs. $\ge 100$ 題已學 4-Byte 生僻字／術語（False Refusal $\le 2\%$）。
6. **$1.5\times$ 對抗中段污染救援集**：驗證健康快照局部倒帶 $< 10\text{ ms}$、100% 無損還原。

---

## 五、分階段路線圖、七大 Go / No-Go 門禁與證偽條件

- **Stage 9A**（10M，開啟 FP64 `DeterministicCallLayer`）：跨 CPU/GPU 誤差 $\le 10^{-14}$、2,000 步 $O(1)$ 顯存 $\le 15\text{ MB}$ 與梯度誤差 $\le 10^{-12}$、16 頻段突波測試、多尺度 Alibi vs. `-0.15`、輸入條件路由 vs. 靜態閘門。
- **Stage 9B**（50M，關閉 `DeterministicCallLayer`）：雙層代謝（$\gamma=0.86$、$\text{hits}\ge 2$ & $E\ge 0.72$）、$1.5\times$ 紅燈污染救援、16 頻段高頻突波與 Phase 8 $\tau_{\text{OOD}}$ 校準驗證。
- **Stage 9C**（4 主臂＋4 消融 × 3 Seeds）：完整 7 日 Zero-Replay 壓測＋NVML 硬體功耗（Joules/note）。
- **Stage 9D**：單檔 `.pt` 端側知識腦封裝實測（$\le 4.0\text{ GB}$ VRAM、即時 `/add`、跨日重載 `0.0` 誤差與互動問答紀錄）。

| 門禁 | 指標 | Go Gate |
| :--- | :--- | :--- |
| **G1** | 2,000 步 $O(1)$ 額外 VRAM / 梯度誤差 | $\le 15\text{ MB}$ / $\le 10^{-12}$ |
| **G2** | 16 頻段 Krein 漂移 / 30 步餘弦 | $< 10^{-4}\%$ / $\ge 0.95$ |
| **G3** | 組合泛化 / 2–4 跳三段論 / 16K NIAH | $\ge 90\%$ / $\ge 85\%$ / 較 P8 零退化 |
| **G4** | 雜訊自噬率 / $1.5\times$ 倒帶還原與延遲 | $100\%$ / $100\%$ & $< 10\text{ ms}$ |
| **G5** | 未知題真拒答 / 已學 4B 誤殺 | $\ge 98\%$ / $\le 2\%$ |
| **G6** | Day 7 對 Day 1 回憶 / `save/load` 誤差 | $\ge 98\%$（0% Replay）/ `0.0` |
| **G7** | 單條吸收耗時 / 能耗降幅 / 16 細胞 VRAM | $< 2.0\text{ s}$ / 較 LoRA 低 $\ge 70\%$ / $\le 4.0\text{ GB}$ |

**兩條誠實證偽紅線**：
1. 拔除 `archived_notes` 全量 Replay 後，若 Day 1 回憶率 $< 90\%$，代表需升級每細胞獨立局部解碼頭或 $\le 1\%$ 生成式偽回放。
2. 跨日 3～4 跳三段論若未領先 `Baseline-RAG` 達 $+10\%$ 以上，代表需引入測試期迭代循環步（Test-Time Recurrent Steps）。
