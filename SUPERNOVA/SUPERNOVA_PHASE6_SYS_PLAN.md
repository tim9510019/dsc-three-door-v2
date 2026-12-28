# SUPERNOVA 第十節（Phase 6）：系統工程加速、混合精度安全倒帶、Blackwell 異質調度與跨硬體等價門禁

> 對應主計畫文件：`SUPERNOVA/SUPERNOVA_等參數量預訓練對照實驗計畫.docx`（Section 10 Phase 6）。  
> 硬體與執行紀律：單卡 TP=1（`CUDA_VISIBLE_DEVICES=0`，AMD Ryzen Threadripper 9970X 32C/64T / 251 GiB RAM ＋ NVIDIA RTX PRO 6000 Blackwell `sm_120`, 97.8 GB VRAM），全程 `<90°C` NVML 主動溫控（`warn=78°C, pause=83°C, resume=74°C, abort=88°C`），**無縫接續 Phase 5 持續學習完成後啟動**。

---

## 一、四大核心模組（M6.1～M6.4）

| 模組編號與名稱 | 核心工程設計 | 嚴格紅線與對照組 | 目標驗證假說 |
| :--- | :--- | :--- | :--- |
| **M6.1：Super-Batch 全節點平行昇度夾擊** | 將逐節點依序迴圈重構為全節點張量平行運算（`SuperBatchAscentDP` / `SuperBatchAscentEngine`），並整合 Blackwell `sm_120` 融合 Triton 算子（直出 dtype Butterfly、融合 `norm_guard`、單 GEMM `gate_up`＋`silu_mul`、融合 Krein `lorentz_boost`、批次 Cayley solve）與直接局部 VJP | 強制維持逐層斷圖（`assert grad_fn is None`）；零新增參數（`49,990,962` @ 50M, `165,700,594` @ 165M）；對照 `arm2_node_loop`、`arm2_seq`、`arm1_bptt`、`arm0_llama` | 在 Test BPB 零掉點下，消弭 Arm 2 落後 Arm 1 的 ~23% 吞吐差距，目標 50M DP 訓練吞吐 `≥ 300 KB/s` |
| **M6.2：混合精度自動存檔視窗**（`HardwareQuantizationGuard` × `φ_max=0.96/L`） | 結合硬體浮點底噪不等式 $\Delta t \cdot \gamma^{\Delta t} \cdot \eta_{\text{fp}} \cdot k_{\text{ops}} < \tau_{\text{tol}}$ 與 640 層倒帶縮放律，自動解算 Blackwell 上 `FP64` / `FP32` / `BF16-MixedRelay` / `BF16-Pure` 最大安全存檔間隔 $\Delta t^*$；搭配長視窗分塊解碼（4096-byte chunks） | 嚴格監控倒帶誤差、0 NaN 與 Krein 淨能量漂移 `|ΔE|` | 驗證 `FP32` 640 層倒帶 `≤ 2.0e-5`、`BF16` 0 NaN 且 `ΔBPB ≤ 0.01`、50M 32K (BS=2) Peak VRAM `≤ 4.50 GB` |
| **M6.3：Blackwell 專屬異質算力調度**（`CalibratedUnifiedRuntime`） | 在 Threadripper 9970X ＋ RTX PRO 6000 Blackwell 上重跑 $2^8 \sim 2^{22}$ 張量規模掃描，建立硬體指紋綁定之三段甜蜜點切換表（`CPU FP64` / `GPU FP32` / `GPU BF16-Relay`），並載入真實 Phase 5 50M `Arm 2-CL` 權重進行端到端壓測 | **嚴禁沿用 Colab Tesla T4 舊門檻**（`16,384 / 500,000`）；硬體不符自動重校準 | 驗證輕量張量 CPU 快 `≥ 25%`、巨量張量 GPU 快 `≥ 50×`，並驗證線上單筆微調＋離線批次整合端到端效益 |
| **M6.4：跨硬體絕對等價回歸門禁**（`DeterministicCallLayer`） | 封裝統一鎖定 IEEE-754 `float64`、固定種子（CPU 端先初始化再搬 GPU）、確定性算子之測試層，建立「10 步前向＋10 步倒帶＋1 步夾擊」標準回歸套件（Chain A 動態核心＋Chain B 4 層模型） | **嚴禁開啟於 50M / 165M 正式訓練與吞吐基準**（程式碼層直接拋出 `RuntimeError`） | 驗證 Linux CPU 與 Blackwell GPU 最大絕對誤差 `≤ 1.0e-14`，並匯出黃金向量雜湊供 Mac CPU 跨端驗證 |

---

## 二、核心 KPI 評估矩陣與 Go / No-Go 門禁

| 驗收維度 | 核心 KPI 指標 | 既有基準（Phase 1–4） | **Phase 6 晉級門禁（Go Gate）** |
| :--- | :--- | :--- | :--- |
| **平行夾擊加速** | Arm 2 50M DP 訓練吞吐 | `181.1 KB/s` (TP=2) | **`≥ 300 KB/s`**（追平或超越 Arm 1，逼近 Arm 0） |
| **平行夾擊無損** | Super-Batch vs. 逐節點/序列 Test BPB 誤差 | `2.8764` (P=1) / `3.1693` (DP) | **`|ΔBPB| ≤ 0.005`**，且 `assert grad_fn is None` 100% 通過 |
| **混合精度倒帶** | BF16 / FP32 短視窗倒帶誤差與穩定度 | FP32 640L `1.81e-5` | FP32 **`≤ 2.0e-5`**；BF16 0 NaN 且 **`ΔBPB ≤ 0.01`** |
| **異質調度效益** | 輕量張量 CPU 加速與巨量張量 GPU 加速 | T4 參考：CPU 35% / GPU 124.5× | 輕量 CPU 快 **`≥ 25%`**；巨量 GPU 快 **`≥ 50×`** |
| **跨硬體等價性** | Linux CPU vs. Blackwell GPU 最大誤差 | T4 參考：`8.438e-15` | 全鏈路最大絕對誤差 **`≤ 1.0e-14`** |
| **系統安全紅線** | 溫控與 32K 視窗訓練 Peak VRAM | 最高 `82°C` / `4.75 GB` | 全程 **`< 90°C`**（0 暫停、0 中止）；32K Peak VRAM **`≤ 4.50 GB`** |

---

## 三、三條不可逾越的工程防禦紅線

1. **嚴格隔離 FP64 確定性層**：`DeterministicCallLayer` 僅限 CI 回歸與原型對齊，遇到 `50m`/`150m`/`165m`/`train`/`throughput` 標籤強制拋出 `RuntimeError`。
2. **硬體校準不可跨代移植**：`CalibratedUnifiedRuntime` 三段門檻強制綁定硬體指紋 JSON，偵測到 CPU/GPU 變更自動重跑校準，絕不沿用 T4 門檻。
3. **公平牆上時間記帳與 Profiler 鐵證**：Stage 6C 同步呈現「等原始位元組數 BPB」與「等主動牆上時間 BPB」雙曲線，並附真實 `torch.profiler` 顯存/核心計數與 `assert grad_fn is None` 稽核。

---

## 四、Phase 5 → Phase 6 權重銜接規格

- Phase 5 Stage 5C 執行完 `T4` 與 `T6` 時自動於 `results/supernova/phase5_cl/ckpts/` 儲存 CPU 序列化權重（`*.pt` 受 `.gitignore` 忽略，絕不進 git）：
  - `ckpt_s5c_arm2_cl_fixed_after_T4.pt`
  - `ckpt_s5c_arm2_cl_fixed_after_T6.pt`
- 內含 `model_state`、`cl_cfg`、`R_matrix` 與 `engine_cl_state`（`cl_num_tasks`, `tau_M`, `s_M`, `omega_cum`, `anchor_p`, `codec_omega`, `codec_anchor`），供 Stage 6C `benchmark_phase5_cl_handoff` 直接載入執行「線上 CPU Batch=1 微調＋離線 GPU BF16 批次整合」端到端壓測。

---

## 五、分階段執行路線圖

- **Stage 6A**：M6.4 `DeterministicCallLayer` 跨硬體 CI 回歸門禁（匯出 `ci_deterministic_equivalence.json`）＋ M6.3 `CalibratedUnifiedRuntime` Blackwell $2^8 \sim 2^{22}$ 重校準（`blackwell_runtime_calibration.json`）。
- **Stage 6B**：M6.1 `triton_superbatch_ops` & `SuperBatchAscentDP` 單元驗證＋10M 吞吐曲線＋10M 50MB 等價訓練（`|ΔBPB| ≤ 0.005`）＋ M6.2 `HardwareQuantizationGuard` 640 層倒帶掃描＋50M 32K Peak VRAM 稽核（`≤ 4.50 GB`）＋ 50M `≥ 300 KB/s` 預檢。
- **Stage 6C**：50M（200M Bytes）與 165M（250M Bytes）雙軸 BPB/牆上時間正式對決、`torch.profiler` 鐵證、Phase 5 權重異質持續學習壓測、報告與 6 張出版圖表產出，並回填主計畫 `.docx`。
