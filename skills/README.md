# Dual-Sector Super-Conservation (DSC) & Dual-Door 研究技能庫

本目錄包含針對 `/mnt/e/antiPlay/special/data/261128` 衍生新架構（對偶破缺超守恆 $O(n,n)$ + 反射對合雙門 `NowDoor`/`PastDoor` + $J$-對合宇稱分解）建置的 6 套模組化研究 Skills，並已透過 [`.agents/skills.json`](../.agents/skills.json) 註冊自動載入。

所有腳本均針對 **AMD Ryzen 9 9950X3D（CPU FP64 / SVD / 大整數）+ NVIDIA GTX 1080 Ti（11 GB VRAM, GPU FP32）** 最佳化分工。

## Skills 總覽與推薦研究流程

| 順序 | Skill 名稱 | 核心任務 | 關鍵腳本 |
| :---: | :--- | :--- | :--- |
| 1 | [`dsc-first-principles`](./dsc-first-principles/SKILL.md) | 底層數學原理：Krein 守恆漂移、FP64/FP32 災難性抵銷、尾數遮蔽、Jacobian 譜與 Lyapunov 指數 | `verify_conservation_and_reversibility.py`, `probe_dynamics_jacobian.py` |
| 2 | [`dsc-arch-design`](./dsc-arch-design/SKILL.md) | 統一 PyTorch 模組庫：取代 FC (`DualSectorMLP`)、CNN (`DualDoorConvNet`)、Transformer (`DualDoorSeqNet`) 與傳統對照基線 | `dsc_modules.py`, `verify_modules_smoke.py` |
| 3 | [`dsc-activation-telemetry`](./dsc-activation-telemetry/SKILL.md) | 逐層 Activation 分布、峰態、離群率、有效秩（Effective Rank）、Krein 雙扇區能量與 Linear CKA | `collect_activation_stats.py`, `plot_activation_report.py` |
| 4 | [`dsc-parameter-audit`](./dsc-parameter-audit/SKILL.md) | 權重 SVD 頻譜、HTSR $\alpha$、穩定秩、正交偏離度、$J$-可見/暗權重比、雙曲角 $\theta$ 與梯度健康比 | `audit_parameters.py`, `plot_parameter_audit.py` |
| 5 | [`dsc-benchmark-suite`](./dsc-benchmark-suite/SKILL.md) | 極值壓力掃描 ($10^0\sim 10^8$)、超深無正規化 $O(1)$ 可逆顯存測試，以及 FC / CNN / Sequence 端到端訓練對比 | `run_extreme_stress_bench.py`, `run_task_benchmark.py` |
| 6 | [`dsc-deep-dive-report`](./dsc-deep-dive-report/SKILL.md) | 彙整上述全部 JSON，自動執行紅/黃/綠失敗模式診斷，產出優缺點評估與下一步研究假設報告 | `generate_deep_dive_report.py` |
| 7 | [`dsc-llm-translate`](./dsc-llm-translate/SKILL.md) | 免蒸餾零樣本 LLM→DSC 代數轉換引擎（Llama 3.1 / Qwen2.5 / Qwen3：`INT4→反量化FP32→代數轉換→重打包INT4`）與 8B 長文本 128K 顯存／TPS 基準 | `llm2dsc_engine.py`, `run_dir4_llm2dsc_bench.py` |
