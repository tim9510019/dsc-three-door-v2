# Dual-Sector Super-Conservation (DSC) & Ideal Three-Door V2 / V2.5

本倉庫收錄 **對偶破缺超守恆（Dual-Sector Super-Conservation, DSC）** 與 **理想三門架構（Ideal Three-Door V2 / V2.5，Directions 1–10e）** 之完整原始碼（Python / Triton SM 12.0 / CUDA SM 6.1 / C++ Driver API / Native Rust C-ABI）、8 套模組化研究 Skills（含 `.agents/skills.json` 自動註冊設定），以及全部實驗報告、量化指標 JSON 與圖表：

- **LLM（Dir 1–9）**：在 **AMD Ryzen 9 9950X3D + NVIDIA GTX 1080 Ti（11,264 MiB VRAM, WDDM 安全上限 8,500 MB）** 下，將 `Meta-Llama-3.1-8B-Instruct-4bit` 以零訓練代數轉換驗證至 128K。
- **VLM（Dir 10–10e）**：在單卡 **NVIDIA RTX PRO 6000 Blackwell Workstation Edition（96 GB VRAM, SM 12.0）** 下，將 **`Qwen/Qwen3-VL-8B-Instruct`（Native BF16）** 零訓練轉換為 **Dual-Gate 分支記憶推理引擎（Three-Door V2.5 + Blackwell Triton/CUDA-Graph + 雙極 `Vac_-` 倒帶分支 + Door 1 按需高解析放大鏡）**，在 `MMLongBench-Doc` 正式反超 Native Full-KV 至 `41.01%`，並於 `256K` 保持 `~80–93 tok/s` 與 `O(1)` 顯存。

---

## 目錄結構

```text
.
├── .agents/
│   └── skills.json                  # Agent Skills 自動載入設定
├── skills/                          # 8 套模組化研究 Skills 與完整原始碼
│   ├── README.md                    # 技能總覽與研究流程
│   ├── dsc-first-principles/        # O(n,n) / Krein 守恆、可逆性與數值精度探測
│   ├── dsc-arch-design/             # DSC / Dual-Door 基礎 PyTorch 模組庫
│   ├── dsc-activation-telemetry/    # 逐層激活分布、離群率、有效秩與 Linear CKA
│   ├── dsc-parameter-audit/         # SVD 頻譜、HTSR α、正交偏離與梯度健康度
│   ├── dsc-benchmark-suite/         # Dir 1–3 極值壓力、CNN、Transformer 基準
│   ├── dsc-deep-dive-report/        # 紅/黃/綠失敗模式診斷報告產生器
│   ├── dsc-llm-translate/           # Dir 4–10e 8B LLM/VLM 零樣本轉換、CUDA/Triton、Rust Guard 與 V2/V2.5 引擎
│   │   └── scripts/
│   │       ├── three_door_dsc_engine.py          # Ideal Three-Door V2 核心引擎 (LLM)
│   │       ├── c3_cold_archive.py                # 每 KV-head 100% 守恆 CPU INT8 冷記憶庫 C3 (LLM)
│   │       ├── three_door_qwen3_vl.py            # Qwen3-VL-8B 零訓練 2D/3D 時空三門 V2.5 核心適配器
│   │       ├── st_c3_archive.py                  # 1D/2D/3D 統一結構化 + 雙極 Vac_- CPU INT8 冷記憶庫 C3
│   │       ├── dual_gate_branching_engine.py     # Dual-Gate 樹狀分支 + Vac_- 倒帶 + 門1 按需放大鏡協調器
│   │       ├── sm120_triton_ops.py               # Blackwell SM 12.0 Triton 3.6.0 融合算子
│   │       ├── sm120_fast_decode.py              # 單 36 層 CUDA-Graph T=1 極速解碼引擎
│   │       ├── synthetic_vlm_bench_gen.py        # 2D 文件 / 3D 影片合成 Multi-NIAH 基準生成器
│   │       ├── memory_guard.py                   # WSL2 WDDM 顯存與物理 RAM 防爆守衛
│   │       ├── w4a16_cuda_ops.py                 # 批次 8-Stripe Rolling-ECC 與 C++ Decode Session
│   │       ├── w4a16_cuda_kernels/               # SM 6.1 W4A16 Fused GEMV (.cu) & C++ Runner (.cpp)
│   │       ├── rust_holographic_guard/           # GF(2^61-1) Mersenne 雙向自癒內核 (.rs)
│   │       └── run_dir*_*.py                     # Dir 4–10e 完整重現基準腳本
│   └── colab-cli/                   # Google Colab CLI 操作指南 Skill
├── results/                         # Dir 1–10e 與多尺度尖峰研究全部報告、JSON 與 PNG 圖表
│   ├── extreme_multiscale_spike_study/
│   ├── dir1_robust_gate_opt/
│   ├── dir2_cifar10_cnn/
│   ├── dir3_transformer_seq/
│   ├── dir5/ & dir5_s2048/
│   ├── dir6_long_bench/ & dir6_zero_awaken/
│   ├── dir7_cuda_w4a16_gemv/
│   ├── dir8_modules_xi_vb_xii/
│   ├── dir9_v2_final/               # Direction 9 (Ideal Three-Door V2 LLM) 最終完整報告與圖表
│   ├── dir10_vlm_qwen3_8b/          # Direction 10 (VLM Multi-NIAH 256K & BF16 Rust Guard)
│   ├── dir10b_blackwell_real_vlm/   # Direction 10b (Blackwell SM 12.0 Triton/CUDA-Graph & 真實資料集)
│   ├── dir10c_unified_v25/          # Direction 10c (統一無分支 Structural Three-Door V2.5)
│   ├── dir10d_c3_capacity_ablation/ # Direction 10d (Fixed C3=4096 vs Adaptive C3_max=4096 消融)
│   └── dir10e_dual_gate_branching/  # Direction 10e (Dual-Gate 分支記憶推理引擎 & MMLongBench 反超原生)
└── pdf/                             # 早期全實驗深度研究報告 PDF (v6.10)
```

---

## Direction 9（Ideal Three-Door V2）核心驗證成果

統一配置：`c2_exact_cap=8192`、`c2_slots=4096`（自適應雙真空 SSB `vis_ratio ∈ [0.40, 0.60]`、`door2_per_head_weight=0.50`、`door2_val_protect=True`）、100% 每 KV-head 守恆 CPU INT8 $C_3$（`P ∪ C2 ∪ C3 = [0, T)`、`span_left=16, span_right=4`）、16-split CUDA Door 3、批次 8-Stripe Rolling-ECC Rust Guard。

| Gate | 指標 | 目標 | Native 4-bit | Dir 8 (V1) | **Dir 9 (V2)** | 判定 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **9A** | PG19 `8K` Cum PPL | `<= +0.15%` | `10.8763` | `11.0014` (`+1.15%`) | **`10.8769` (`+0.005%`)** | **PASS** |
| **9A** | GovReport `8K` Cum PPL | `<= +0.15%` | `5.8357` | `5.9669` (`+2.25%`) | **`5.8356` (`-0.002%`)** | **PASS** |
| **9A** | PG19 `4K / 8K K=4`；City `4K K=4` | `100%` | `100%` | `75% / —`；`100%` | **`100% / 100%`；`100% (Joint 100%)`** | **PASS** |
| **9B** | Full PG19 (`64K/32K/32K`) / GovReport (`16Kx3`) | `<=11.23 / <=6.05` | `OOM >=16K` | `11.2332 / 6.0516` | **`10.9971 / 5.8231`** | **PASS** |
| **9B** | PG19 `16K K=4` / `32K K=4` | `100% / >=75%` | `OOM` | `100% / 0%` | **`100% / 75%`** | **PASS** |
| **9B** | City `16K K=8` / `32K K=4,8` / `64K,128K K=4` | `100 / >=75,87.5 / >=75%` | `OOM` | `75 / 75,75 / 25,50%` | **`100 / 100,100 / 75,75%`** | **PASS** |
| **9B** | Single-10% (`4K, 16K, 64K, 128K`) | `4/4 (100%)` | `OOM >=16K` | `4/4 (100%)` | **`4/4 (100%)`** | **PASS** |
| **9C** | Module XI `50,000x` Spike PPL (`triggers=4`) | `<= 430` | `5,453.0` | `425.8` | **`213.55` (`-96.1%`)** | **PASS** |
| **9D** | 8-Stripe Multi-Head Tamper → Rust Heal | `0/4 → 4/4, diff=0` | `N/A` | `1-stripe 64 words` | **`8-stripe 512 words (14.89 ms)`** | **PASS** |
| **9D** | 16K Branching Rollback | `diff=0.0, exact` | `N/A` | `1.38–1.62 ms` | **`6.78–7.74 ms, diff=0.0`** | **PASS** |
| **9D** | 128K Decode TPS (Guard ON) & Overhead | `>= 35.0, <= +0.8%` | `OOM` | `40.66 (+2.62%)` | **`35.50 tok/s (+0.342%)`** | **PASS** |
| **HW** | Peak VRAM & 128K Host RAM RSS | `< 8500 MB, <= 20 GB` | `OOM >=16K` | `5.85 GB VRAM` | **`7.33 GB VRAM / 10.63 GB RAM`** | **PASS** |

完整分析請見 [`results/dir9_v2_final/dir9_v2_final_report.md`](./results/dir9_v2_final/dir9_v2_final_report.md)。

---

## Direction 10–10e（Qwen3-VL-8B Blackwell SM 12.0 Dual-Gate 分支記憶 V2.5）核心成果

單一統一零訓練 VLM 架構（`c2_exact_cap=8192`, `c2_slots=4096` 含 `15%` Stratified Index Skeleton、雙中心查詢對比評分 + Top-Down 跨層共識路由、`36` 層融合 CUDA Graph + 6 個 Triton `3.6.0` 核心、BF16 8-Stripe Rust Guard；Dir 10e 加上 Door-3 結構直通、Module XII 倒帶 + Module V-B 雙極 `Vac_-` 與 Door-1 `1568px` 按需視覺放大鏡）：

| 基準軸 | 指標 / 情境 | Native BF16 | Dir 10c (`C3=1536`) | Dir 10d (`Fixed 4096`) | **Dir 10e (`Dual-Gate E3`)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MMLongBench-Doc** | `17` 份 PDF (`139` 題) | `51/139 (36.69%)` | `48/139 (34.53%)` | `49/139 (35.25%)` | **`57/139 (41.01%)` (+4.32%)** |
| **MMLongBench-Doc** | `ANLS` / `<=32K` / `>64K` | `38.9% / 41.2% / 33.8%` | `36.2% / 47.1% / 29.7%` | `37.4% / 41.2% / 29.7%` | **`42.9% / 52.9% / 37.8%`** |
| **MMLongBench-Doc** | Fast-Path TPS / 峰值 VRAM | `32.05 tok/s` / `39.75 GB` | `69.06` / `25.31 GB` | `66.86` / `25.73 GB` | **`93.15 tok/s` / `25.23 GB`** |
| **Video-MME Long** | `384f (~50K, 63 題)` | `66.67%` (`36.22 tok/s`) | `66.67%` (`94.57`) | **`68.25%`** (`91.25 tok/s`) | `65.08%` (`93.17 tok/s`) |
| **Video-MME Long** | `1024f (~135K)` / `1900f (~250K)` | `55.56%` (`18.9`) / `50.00%` (`11.4`) | **`66.67%` / `55.56%`** (`94.6`) | **`66.67%` / `55.56%`** (`91.3`) | `61.11%` / **`55.56%`** (`93.2`) |
| **合成 Multi-NIAH** | `Doc 2D 128K` / `Video 3D 256K` | `— / OOM` | `75% / 100%` | **`100% / 100%`** | ← 同左 (`C3=1536`) |
| **Blackwell TPS** | `4K -> 256K` (Guard ON) | `62.45 -> OOM @ 256K` | `88.54 -> 79.78 tok/s` | `88.62 -> 78.34 tok/s` | **`88.63 -> 79.56 tok/s`** |
| **雙門微基準** | Module XII 倒帶 / 門 3 直通 / Zoom | `N/A` | `N/A` | `N/A` | **`18.5 ms (diff=0)` / `2.98×` / `1.12 s`** |

各階段詳細報告：[`dir10`](./results/dir10_vlm_qwen3_8b/dir10_vlm_final_report.md) · [`dir10b`](./results/dir10b_blackwell_real_vlm/dir10b_final_report.md) · [`dir10c`](./results/dir10c_unified_v25/dir10c_final_report.md) · [`dir10d`](./results/dir10d_c3_capacity_ablation/dir10d_ablation_summary.md) · **[`dir10e`](./results/dir10e_dual_gate_branching/dir10e_final_report.md)**。

---

## 重現與自動編譯說明

1. **不含大檔權重與二進位產物**：為保持 Git 倉庫輕量（約 9 MB，可直接推送 GitHub），`.gitignore` 已排除 `data/`（`Meta-Llama-3.1-8B-Instruct-4bit` 與長文本快取）、`*.pt` 權重與編譯產物（`*.so` / `*.cubin` / `_build/`）。
2. **CUDA & Rust 自動重編**：
   - `skills/dsc-llm-translate/scripts/w4a16_cuda_ops.py` 會在首次 import 時自動透過 `nvcc` 與 `g++` 從 `.cu`/`.cpp` 編譯 SM 6.1 CUBIN 與 C++ PyBind11 擴展。
   - `skills/dsc-llm-translate/scripts/rust_holographic_guard.py` 會在首次載入時自動透過 `rustc -O --crate-type cdylib` 從 `dual_gate_kernel.rs` 編譯 `libdualgate.so`。
3. **記憶體安全執行**：所有 8B GPU 測試建議透過 `memory_guard.py` 包覆執行：
   ```bash
   PYTHONUNBUFFERED=1 python3 skills/dsc-llm-translate/scripts/memory_guard.py \
     --max-rss-gb 32 --min-avail-gb 16 -- \
     python3 skills/dsc-llm-translate/scripts/run_dir9_v2_final_bench.py \
     --phase gate9a_9c_9d --chunk-size 256 \
     --model-dir /path/to/llama31_8b_4bit \
     --cache-dir /path/to/long_bench_cache \
     --out-dir results/dir9_v2_final
   ```
4. **VLM (Dir 10–10e) 獨立環境執行（RTX PRO 6000 Blackwell）**：
   ```bash
   CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
     skills/dsc-llm-translate/scripts/run_dir10c_unified_v25_bench.py --phase all
   CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
     skills/dsc-llm-translate/scripts/run_dir10d_c3_capacity_ablation.py --phase all
   CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
     skills/dsc-llm-translate/scripts/run_dir10e_dual_gate_branching.py --phase all
   ```
5. **推送至遠端 GitHub**：
   ```bash
   git push -u origin main
   ```

---

## SUPERNOVA（無詞表雙扇區超守恆引擎：Phases 1–4 與第七節對稱律）

針對 **2× NVIDIA RTX PRO 6000 Blackwell Workstation Edition（`sm_120`, 97 GB VRAM/GPU, TP=2）** 與全程 **`<90°C` NVML 主動溫控守衛**，完成嚴格等參數量（`≤ ±0.10%`）三臂解耦預訓練對照實驗、第七節零長尾外推／對稱律消融（S1–S4），以及第八節 Phase 4 `SUPERNOVA-DP`（相位驚訝度動態分塊＋保範 Walsh-Hadamard 摺疊沙漏架構）。

- **完整實驗報告（全部使用相對圖表連結，可於 GitHub 直接檢視）**：
  - Phases 1–3 主報告：[`results/supernova/SUPERNOVA_EXPERIMENT_REPORT.md`](./results/supernova/SUPERNOVA_EXPERIMENT_REPORT.md)（7 張圖表於 `./results/supernova/figures/`）
  - 選項 A / B / C（1B Bytes / 165M / 320–640 層倒帶）：[`results/supernova/SUPERNOVA_ABC_COMPLETE_REPORT.md`](./results/supernova/SUPERNOVA_ABC_COMPLETE_REPORT.md)（6 張圖表於 `./results/supernova/figures_abc/`）
  - 第七節零長尾外推與對稱律（S0–S4）：[`results/supernova/SUPERNOVA_ZERO_TAIL_SYMMETRY_REPORT.md`](./results/supernova/SUPERNOVA_ZERO_TAIL_SYMMETRY_REPORT.md)（4 張圖表於 `./results/supernova/figures_zero_tail/`）
  - 第八節 Phase 4 `SUPERNOVA-DP`：[`results/supernova/SUPERNOVA_PHASE4_DP_REPORT.md`](./results/supernova/SUPERNOVA_PHASE4_DP_REPORT.md)（5 張圖表於 `./results/supernova/figures_phase4_dp/`）
  - 計畫書與語料切分統計：[`SUPERNOVA/SUPERNOVA_PHASE4_DP_PLAN.md`](./SUPERNOVA/SUPERNOVA_PHASE4_DP_PLAN.md) · [`results/supernova/corpus_manifest.json`](./results/supernova/corpus_manifest.json)（276.79 MB 五大異質語料，`ZERO_OVERLAP_VERIFIED`）
  - 重現性自動稽核結果：[`results/supernova/phase4_dp/reproducibility_audit.json`](./results/supernova/phase4_dp/reproducibility_audit.json)

- **已驗證執行環境**：
  `Python 3.12.3` · `PyTorch 2.11.0+cu130` · `CUDA 13.0` · `Triton 3.6.0` · `NumPy 2.5.4` · `Matplotlib 3.11.2` · `Tokenizers 0.22.2` · `PyArrow 26.0.1` · `huggingface_hub 1.33.0` · `2× RTX PRO 6000 Blackwell (driver 580.95.05)`。

### 完整重現步驟

```bash
# 1. 重建五大異質語料 (90/5/5 去重防洩漏) 與第七節零長尾資料集
.venv/bin/python skills/supernova-corpus-pipeline/scripts/build_supernova_corpus.py --out-dir data/supernova_corpus --target-mb 280 --seed 42
.venv/bin/python skills/supernova-zero-tail-symmetry/scripts/build_zero_tail_datasets.py
.venv/bin/python skills/supernova-zero-tail-symmetry/scripts/build_s1_s2_v2.py

# 2. Triton 融合核心自檢 + 架構等參數學驗證 + 自動化重現稽核
.venv/bin/python skills/supernova-ascent-trainer/scripts/triton_supernova_ops.py --self-test
.venv/bin/python skills/supernova-dynamic-patching/scripts/triton_dp_ops.py --self-test
.venv/bin/python skills/supernova-arch-parity/scripts/verify_parity_and_math.py
.venv/bin/python skills/supernova-dynamic-patching/scripts/verify_reproducibility.py

# 3. Phase 4 SUPERNOVA-DP 雙卡 TP=2 數學驗證與基準 (--skip-bench 可略過覆寫 stage4b_benchmarks.json)
.venv/bin/torchrun --nproc_per_node=2 --master_port=29701 \
  skills/supernova-dynamic-patching/scripts/verify_dp_math_and_bench.py --skip-bench

# 4. Phase 4 雙卡 TP=2 完整訓練 (Stage 4A 帕雷托掃描 + Stage 4C 50M/1B/165M/S1-S3)
.venv/bin/torchrun --nproc_per_node=2 --master_port=29702 \
  skills/supernova-dynamic-patching/scripts/run_phase4_dp_experiments.py --stage 4a
.venv/bin/torchrun --nproc_per_node=2 --master_port=29703 \
  skills/supernova-dynamic-patching/scripts/run_phase4_dp_experiments.py --stage 4c

# 5. 僅由倉庫內非模型 JSON/JSONL 數據一鍵重新產出全部 4 份報告與 22 張圖表
.venv/bin/python skills/supernova-report-synthesis/scripts/generate_supernova_report.py
.venv/bin/python skills/supernova-report-synthesis/scripts/generate_abc_report.py
.venv/bin/python skills/supernova-zero-tail-symmetry/scripts/generate_zero_tail_report.py
.venv/bin/python skills/supernova-dynamic-patching/scripts/generate_phase4_dp_report.py
```
