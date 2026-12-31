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

## SUPERNOVA 嚴格等參數量預訓練對照實驗 Skills（雙卡 TP=2 ＋ <90°C 主動溫控）

| 順序 | Skill 名稱 | 核心任務 | 關鍵腳本 |
| :---: | :--- | :--- | :--- |
| 1 | [`supernova-arch-parity`](./supernova-arch-parity/SKILL.md) | Arm 0 (Llama 32K BPE) 與 Arm 1/2 (無詞表 SUPERNOVA) 雙軌等參鎖死（≤±0.1%）、三角恆等解碼、原生 TP=2 與數學驗證 | `supernova_models.py`, `verify_parity_and_math.py` |
| 2 | [`supernova-corpus-pipeline`](./supernova-corpus-pipeline/SKILL.md) | 五大真實異質語料（40/25/10/15/10）去重切分、32K BPE 訓練、對齊 BPB Dataloader 與 5 套專項測試集 | `build_supernova_corpus.py`, `aligned_dataloader.py` |
| 3 | [`supernova-ascent-trainer`](./supernova-ascent-trainer/SKILL.md) | 雙卡 TP=2 訓練引擎、Blackwell Triton 融合蝴蝶算子 (9.19x 加速)、Arm 2 昇度雙向夾擊＋O(M) 倒帶與 **<90°C NVML 鎖步溫控器** | `tp2_parallel.py`, `thermal_monitor.py`, `triton_supernova_ops.py`, `ascent_sandwich_engine.py`, `train_supernova_arms.py` |
| 4 | [`supernova-kpi-evaluator`](./supernova-kpi-evaluator/SKILL.md) | Phase 3 六大維度完整 KPI 與極限壓力評估（BPB、4B OOV、UTF-8、100x 黑天鵝、VRAM/KV 斜率、NIAH 1K–16K、OOD AUROC、320 層倒帶、跨模態） | `eval_all_kpis.py` |
| 5 | [`supernova-report-synthesis`](./supernova-report-synthesis/SKILL.md) | 自動彙整實驗結果與雙卡溫度功耗遙測，繪製 7 張出版級圖表並產出四大審稿防禦稽核報告 | `generate_supernova_report.py`, `generate_abc_report.py` |
| 6 | [`supernova-zero-tail-symmetry`](./supernova-zero-tail-symmetry/SKILL.md) | 第七節零長尾邏輯鍊外推（S1）、結構同構遷移（S2）、長尾剔除臨界點（S3）與對稱律破壞性消融（S4） | `build_zero_tail_datasets.py`, `run_s1_s2_s4_benchmark.py`, `run_s3_longtail_pruning.py`, `generate_zero_tail_report.py` |
| 7 | [`supernova-dynamic-patching`](./supernova-dynamic-patching/SKILL.md) | 第八節 Phase 4 `SUPERNOVA-DP` 相位驚訝度動態分塊、保範 Walsh-Hadamard 摺疊、Blackwell `varlen_attn`＋Triton Packed Metabolic Scan 與 S1/S2/S3 重驗 | `triton_dp_ops.py`, `supernova_dp_models.py`, `verify_dp_math_and_bench.py`, `run_phase4_dp_experiments.py`, `generate_phase4_dp_report.py` |
| 8 | [`supernova-continual-learning`](./supernova-continual-learning/SKILL.md) | 第九節 Phase 5 持續學習與抗遺忘基準（四臂＋EWC/5%-Replay、`T1→T4` / `T4→T1` / `T1→T6`、OOD η 門控、頂層阻尼、串擾紅線與 `+10%` 分形無損擴容） | `cl_task_stream.py`, `cl_engines.py`, `verify_cl_math_and_mechanics.py`, `run_phase5_cl_experiments.py`, `generate_phase5_cl_report.py` |
| 9 | [`supernova-system-engineering`](./supernova-system-engineering/SKILL.md) | 第十節 Phase 6 系統工程加速（M6.1 Super-Batch 平行昇度夾擊、M6.2 混合精度自動存檔視窗、M6.3 Blackwell 異質調度＋Phase 5 銜接、M6.4 FP64 跨硬體確定性回歸門禁） | `deterministic_call_layer.py`, `hardware_quantization_guard.py`, `calibrated_unified_runtime.py`, `run_phase6_sys_experiments.py`, `generate_phase6_sys_report.py` |
| 10 | [`supernova-ood-routing`](./supernova-ood-routing/SKILL.md) | 第十一節 Phase 7 OOD 自適應擴容與無 Oracle 結構自在切換（凍結 Base Codec、共軛相位指紋自路由、50M→75M 零跳變擴容、場景 A/B/C 與軟性共振協同消融） | `phase7_task_streams.py`, `ood_routing_engines.py`, `verify_phase7_math_and_parity.py`, `run_phase7_ood_experiments.py`, `generate_phase7_ood_report.py` |
| 11 | [`supernova-organic-lifecycle`](./supernova-organic-lifecycle/SKILL.md) | 第十二節 Phase 8 有機動態容量生命週期與開放世界持續智能（30M→75M vs 100M Overprov、三態防爆、睡眠正交合併、Host DDR5 冷熱卸載、T1→T10 與四大壓力考場） | `phase8_openworld_streams.py`, `organic_lifecycle_engines.py`, `verify_phase8_lifecycle.py`, `run_phase8_lifecycle_experiments.py`, `generate_phase8_lifecycle_report.py` |
| 12 | [`supernova-knowledge-brain`](./supernova-knowledge-brain/SKILL.md) | 第十三節 Phase 9 端側自主進化科研知識腦（`GaugeMultibandSpinorLayer` O(1) 零快取＋16 頻段史特蘭分裂、多尺度 Alibi＋多跳相位傳遞、雙層記憶代謝＋紅燈 1.5× 倒帶救援、7 日 Zero-Replay 壓測） | `phase9_research_arena.py`, `phase9_spinor_brain.py`, `verify_phase9_preflight.py`, `run_phase9_experiments.py`, `generate_phase9_report.py` |
| 13 | [`supernova-wake-sleep-grow`](./supernova-wake-sleep-grow/SKILL.md) | 第十四節 Phase 10 清醒擴容 × 慢波剪枝 × REM 長尾做夢認知閉環（30M→60M 硬天花板五臂對決、隔夜零新數據躍升、12 任務鋸齒呼吸、100 輪防模型崩潰壓測） | `phase10_cognitive_arenas.py`, `wake_sleep_grow_engines.py`, `verify_phase10_preflight.py`, `run_phase10_experiments.py`, `generate_phase10_report.py` |
| 14 | [`supernova-precision-patch`](./supernova-precision-patch/SKILL.md) | 第十五節 Phase 11 低重疊合併防掉點 × 百輪做夢生物節律鎖精準補丁（M11.1 三級重疊分流＋低秩 Givens 殘差＋DDR5 冷卸載、單調破平手路由、M11.2 生物節律鎖＋邊界凍結 REM） | `precision_patch_engines.py`, `verify_phase11_preflight.py`, `run_phase11_experiments.py`, `generate_phase11_report.py` |
| 15 | [`supernova-spacetime-engine`](./supernova-spacetime-engine/SKILL.md) | 第十六節 Phase 12 無分詞器 1D–4D 統一時空幾何母架構與多頭光錐 Triton 引擎（`H×4D` 本徵基底＋定理 7A–7C 零泄漏、`MetricNeighborProvider`＋精確 `decays.grad`、Phase 9 G7 能耗復仇與 1D→4D 持續學習／2× 解析度外推） | `multihead_lightcone_triton.py`, `spacetime_datasets_and_arms.py`, `verify_phase12_preflight.py`, `run_phase12_experiments.py`, `generate_phase12_report.py` |
| 16 | [`supernova-exp1-closing`](./supernova-exp1-closing/SKILL.md) | 第十七節 EXP1 總收官攻堅計畫（M-EXP1.1~1.4 一舉攻克 P12 `G2`、P12 `G5`×P9 `G7`、P11 `G5`、P7/8 `G5` 四大可修復關鍵紅燈並正式歸檔物理／資訊論硬邊界） | `exp1_engines.py`, `run_exp1_closing.py`, `generate_exp1_report.py` |
| 17 | [`supernova-exp2-stem`](./supernova-exp2-stem/SKILL.md) | 第十八節 EXP2 `SUPERNOVA-Stem v1` 幹細胞母體與 1,000 輪多機角色對練（免蒸餾 4 師移植、50M 種子＋20M 分形冷卸載、`DualSpeedPhaseLockWriter`、`ConditionalGatedBridge`、M11.1/M11.2 閉環、Python/SymPy/Lean 4 沙盒驗真） | `exp2_contracts.py`, `exp2_core_engine.py`, `exp2_lifecycle_manager.py`, `verifier_sandbox.py`, `stage1_multiteacher_transfer.py`, `stage2_forge_stem_v1.py`, `stage3_roleplay_evolution.py`, `generate_exp2_report.py` |
| 18 | [`supernova-exp3-upscale`](./supernova-exp3-upscale/SKILL.md) | 第十九節 EXP3 Tier 1 → Tier 2 等距升維（`NestedFermatCodec2048`、`120M` 種子＋`25M` 分形冷池、`500M` 上限）、等新增焦耳雙臂對決（Upscaled vs FromScratch）與 1,000 輪 4 階鷹架＋Traceback 修復演化（含 2D/3D 幾何驗真） | `exp3_codec_and_engine.py`, `exp3_verifiers.py`, `stage3a_isometric_verify.py`, `stage3b_equal_joules_duel.py`, `stage3c_curriculum_traceback.py`, `generate_exp3_report.py` |
