# 第八節：Phase 4 改良實驗方案 — `SUPERNOVA-DP`（相位驚訝度動態分塊）

> 日期：2026-12-27 ｜ 目標：將原始位元組訓練／推論吞吐差距（5.2×～6.5×）壓平至接近 Arm 0，同時零損保留 S1 零長尾外推（100%）、S2 觸類旁通（71%）、100× 黑天鵝突波保留（94%～98.8%）、0 詞表優勢與嚴格等參（≤ ±0.10%）。

## 1. 核心架構：三段式「幾何保能沙漏」

1. **前端：極輕量位元組編碼器＋原生相位驚訝度探針（≤ 5% 參數、0 TP 通訊）**
   - 共享 `FermatHarmonicCodec(d_byte=128)` ＋ `n_front` 層窄因果 `FractalCognitiveCluster`（純 Metabolic $O(1)$ 掃描，無 $O(T^2)$ 注意力）。
   - **零外掛邊界偵測**：直接複用共軛相位共振信心邊際計算嚴格因果驚訝度 $S_t$：
     $$S_t = (-\mathrm{margin}(\mathrm{raw\_res\_aux}_t)) + 0.5\,(-\mathrm{raw\_res\_aux}_{t-1, x_t}) + 1.5\,\max\!\left(0, \log\frac{\|u_t^+\|}{\overline{\|u^+\|} + 10^{-6}}\right)$$
     搭配 `spike_flag = (||u_t^+|| > 8.0 * median_or_trimmed_norm)`，高驚訝／黑天鵝突波自動降回 $P = 1$ 單位元組解析度。
   - **UTF-8 語意鎖死護欄（零前瞻因果版）**：僅在 `utf8_s_after[t] == 0` 時允許關閉 Patch，並對 UTF-8 序列設 `max_len_eff = P_max - 3 = 5`（二進位 `8`），保證 100% $k \in [1,8]$ 且 0 字元腰斬。

2. **橋接層：保範正交摺疊（Isometric Orthogonal Folding）**
   - 使用固定正規化 Walsh-Hadamard 矩陣 $H_R \in O(R)$（$R = D_{\mathrm{patch}}/d_{\mathrm{byte}}$；10M/50M 為 $R=4$，165M 為 $R=8$）。
   - $R=8$ 時對所有 $k \in [1,8]$ 為嚴格線性等距變換；$R=4$ 時對 $k \le 4$ 為嚴格線性等距，對 $k \in [5,8]$ 採雙組正交摺疊並做精確範數保持縮放，保證所有 $k \in [1,8]$ 嚴格滿足 Krein 能量可加守恆：
     $$\|Z^+_{\mathrm{patch}}\|^2 = \sum_{i=1}^k \|u^+_i\|^2,\quad \|Z^-_{\mathrm{patch}}\|^2 = \sum_{i=1}^k \|u^-_i\|^2,\quad Q_{\mathrm{patch}} = \sum_{i=1}^k Q_i$$

3. **主幹：Packed Patch 級純血 SUPERNOVA 引擎（≥ 90% 參數、TP=2 切分）**
   - 採 Sequence Packing ＋ PyTorch 2.11 Blackwell `sm_120` 原生 FlashAttention `varlen_attn(cu_seqlens, window_size=(-1, 0))` ＋ 自研 Triton `packed_metabolic_scan`（Fwd+Bwd, FP32 累加）＋ `packed_causal_dwconv1d`（`doc_id` 遮蔽跨樣本洩漏），徹底消除 Padding 浪費。
   - 支援 BPTT、精確可逆反傳（`_PackedReversibleSegmentFn`）與逐層斷圖昇度伴隨夾擊（`adjoint_sandwich`, `assert grad_fn is None`）。

4. **後端：保範正交展開＋極輕量位元組解碼器（≤ 5% 參數、0 解碼頭）**
   - 以嚴格因果 `ctx_patch` 取回 Patch 狀態，經 $H_R^\top$ 與單位範數槽位權重展開，與前端波包做 $1/\sqrt{2}$ 等範融合（1 次齊次，100× 突波無衰減穿透）。
   - 經 `n_back` 層窄因果 `FractalCognitiveCluster`，最後走無參數轉置 $P^\top$ ＋ 共軛相位共振輸出 `0..255` Logits。

## 2. Phase 4 對照實驗組別（嚴格等參 ≤ ±0.10%）

| 組別 | 壓縮機制 | 目標壓縮比 $C$ | 尺度 |
| :--- | :--- | :---: | :--- |
| **Arm 0** | 32K BPE（Llama 級） | ~2.8×–3.5× | 10M / 50M / 165.7M |
| **Arm 1 / 2（P=1 原版）** | 無壓縮（逐位元組） | 1.0× | 10M / 50M / 165.7M |
| **DP-Static（消融）** | 固定 UTF-8 對齊分塊 | ~3.5×–4.0× | 10M / 50M / 165.7M |
| **SUPERNOVA-DP（完全體）** | 相位驚訝度動態分塊 $P\in[1,8]$ ＋ 保範摺疊 ＋ Triton Varlen | ~3.5×–4.0× | 10M / 50M / 165.7M |

## 3. 晉級門禁（Go / No-Go Gate）

- **訓練吞吐（50M TP=2）**：`≥ 350 KB/s`（差距壓至 ≤ 1.35×）
- **推論吞吐（50M TP=2）**：`≥ 550 KB/s`（超越 `patch2_rev` `438.0 KB/s`）
- **等位元組 Test BPB（50M 1Ep）**：`≤ 2.8850`（穩勝 Arm 0 `2.9148`）
- **等牆上時間 Test BPB**：首度打平或反超 Arm 0
- **S1 16-hop / S2 B(6-8h)**：`≥ 98.0%` / `≥ 68.0%`
- **100× 黑天鵝 / OOD AUROC**：`≥ 92.0%` / `1.0000`
- **32K 訓練 Peak VRAM（Rev）**：`≤ 5.50 GB/GPU`
- **S3 砍 50% 長尾成本曲線**：總牆上訓練時間壓低於全量 Arm 0（`733.2s`）
