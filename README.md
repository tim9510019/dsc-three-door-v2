# Dual-Sector Super-Conservation (DSC) & Ideal Three-Door V2

本倉庫收錄 **對偶破缺超守恆（Dual-Sector Super-Conservation, DSC）** 與 **理想三門架構（Ideal Three-Door V2，Directions 1–9）** 之完整原始碼（Python / CUDA SM 6.1 / C++ Driver API / Native Rust C-ABI）、8 套模組化研究 Skills（含 `.agents/skills.json` 自動註冊設定），以及全部實驗報告、量化指標 JSON 與圖表。

所有 LLM 8B 實驗均在 **AMD Ryzen 9 9950X3D（WSL2 Linux, 111 GB RAM）+ NVIDIA GTX 1080 Ti（11,264 MiB VRAM, WDDM 安全上限 8,500 MB）** 硬體包絡下，以 `Meta-Llama-3.1-8B-Instruct-4bit` 免訓練零樣本（0-step Zero-Awakening）代數轉換完成驗證。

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
│   ├── dsc-llm-translate/           # Dir 4–9 8B 零樣本轉換、CUDA GEMV、Rust Guard 與 V2 引擎
│   │   └── scripts/
│   │       ├── three_door_dsc_engine.py          # Ideal Three-Door V2 核心引擎
│   │       ├── c3_cold_archive.py                # 每 KV-head 100% 守恆 CPU INT8 冷記憶庫 C3
│   │       ├── memory_guard.py                   # WSL2 WDDM 顯存與物理 RAM 防爆守衛
│   │       ├── w4a16_cuda_ops.py                 # 批次 8-Stripe Rolling-ECC 與 C++ Decode Session
│   │       ├── w4a16_cuda_kernels/               # SM 6.1 W4A16 Fused GEMV (.cu) & C++ Runner (.cpp)
│   │       ├── rust_holographic_guard/           # GF(2^61-1) Mersenne 雙向自癒內核 (.rs)
│   │       └── run_dir*_*.py                     # Dir 4–9 完整重現基準腳本
│   └── colab-cli/                   # Google Colab CLI 操作指南 Skill
├── results/                         # Dir 1–9 與多尺度尖峰研究全部報告、JSON 與 PNG 圖表
│   ├── extreme_multiscale_spike_study/
│   ├── dir1_robust_gate_opt/
│   ├── dir2_cifar10_cnn/
│   ├── dir3_transformer_seq/
│   ├── dir5/ & dir5_s2048/
│   ├── dir6_long_bench/ & dir6_zero_awaken/
│   ├── dir7_cuda_w4a16_gemv/
│   ├── dir8_modules_xi_vb_xii/
│   └── dir9_v2_final/               # Direction 9 (Ideal Three-Door V2) 最終完整報告與圖表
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
4. **推送至遠端 GitHub / GitLab**：
   ```bash
   cd /mnt/e/antiPlay/special/git
   git remote add origin <YOUR_REPO_URL>
   git push -u origin main
   ```
