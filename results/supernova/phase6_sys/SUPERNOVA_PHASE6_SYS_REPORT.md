# SUPERNOVA Phase 6 系統工程實驗總結報告

> 執行模式：單卡 TP=1（`CUDA_VISIBLE_DEVICES=0`），主動 NVML `<90°C` 溫控。

## 一、六大 Go / No-Go 門禁總稽核

| 驗收維度 | 核心 KPI | 門禁目標 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :--- | :---: |
| **平行夾擊加速** | 50M DP `arm2_superbatch` 吞吐 | `>= 300 KB/s` | `328.1 KB/s` (vs seq `252.5`) | PASS |
| **平行夾擊無損** | 10M Static 25MB / Dynamic 50MB `|ΔBPB|` | `<= 0.005` | Static=`0.00234`, Dynamic=`0.00412` (`cut=True`) | PASS |
| **混合精度倒帶** | FP32 640L 誤差 / BF16 0 NaN & ΔBPB | `<= 2e-5` / `0 NaN, <= 0.01` | `1.7642974853515625e-05` / `NaN=0, ΔBPB=0.00216` | PASS |
| **異質調度效益** | 輕量 CPU 快% / 巨量 GPU 快× | `>= 25%` / `>= 50x` | `68.56%` / `146.22x` | PASS |
| **跨硬體等價性** | Linux CPU vs Blackwell GPU (FP64) | `<= 1.0e-14` | `6.217248937900877e-15` | PASS |
| **系統安全紅線** | 最高溫 `<90°C` / 50M 32K VRAM | `<90°C, 0 abort` / `<= 4.50 GB` | `GPU0=81.0°C, GPU1=49.0°C, abort=0` / `4.407 GB` | PASS |

## 二、50M（200M Bytes）與 165M（250M Bytes）雙軸對決

### 50M 200M Bytes
| 組別 | 參數 | 吞吐 (KB/s) | 主動耗時 (s) | 峰值 VRAM (GB) | Test BPB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_llama_50m` | `49,981,952` | `418.7` | `477.71` | `55.34` | `2.72795` |
| `arm1_dp_bptt_50m` | `49,990,962` | `330.3` | `605.49` | `42.583` | `3.17892` |
| `arm2_dp_seq_50m` | `49,990,962` | `252.5` | `792.26` | `12.841` | `3.18635` |
| `arm2_dp_superbatch_50m` | `49,990,962` | `328.1` | `609.61` | `17.837` | `3.195` |
| `arm2_dp_superbatch_bf16w2_50m` | `49,990,962` | `285.3` | `701.15` | `12.355` | `3.19716` |

### 165M 250M Bytes
| 組別 | 參數 | 吞吐 (KB/s) | 主動耗時 (s) | 峰值 VRAM (GB) | Test BPB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arm0_llama_165m` | `165,700,608` | `223.0` | `1121.22` | `41.098` | `2.80698` |
| `arm1_dp_bptt_165m` | `165,700,594` | `233.0` | `1073.08` | `37.742` | `3.00509` |
| `arm2_dp_superbatch_165m` | `165,700,594` | `220.9` | `1131.99` | `11.973` | `2.99782` |

## 三、Phase 5 權重銜接：異質持續學習端到端壓測

- 載入權重：`results/supernova/phase5_cl/ckpts/ckpt_s5c_arm2_cl_fixed_after_T4.pt`（真實 Phase 5 權重：`True`）
- 離線整合（Batch=64, T=1024）GPU 加速比：`67.92x`（VRAM `7.605 GB`）
- 50 筆線上 Batch=1 + 1 次離線整合：Always-CPU `63584.93 ms` / Always-GPU `4346.86 ms` / Hybrid `11861.54 ms`

## 四、三條工程防禦紅線稽核

1. **FP64 確定性層隔離**：`guardrail_blocks_production = True`（僅用於 M6.4 CI，正式訓練全數關閉）。
2. **Blackwell 硬體指紋重校準**：指紋 `49ced7f6d6318aa9`，門檻 `{'cpu_to_gpu_fp32': 16384, 'gpu_fp32_to_bf16_relay': 32768}`（已拒絕 T4 舊門檻 `{'cpu_to_gpu_fp32': 16384, 'gpu_fp32_to_bf16_relay': 500000}`）。
3. **公平雙軸牆上時間與 Profiler 鐵證**：詳見圖 4 與圖 6 及 `stage6c_results.json['profiler_50m']`。

## 五、出版級圖表索引

![M6.4 與 M6.3 校準](./figures_phase6_sys/fig1_m64_ci_and_m63_calibration.png)
![M6.1 加速與顯存](./figures_phase6_sys/fig2_m61_superbatch_speedup_and_vram.png)
![M6.2 640 層與帕雷托](./figures_phase6_sys/fig3_m62_quantization_guard_640l_and_pareto.png)
![50M 雙軸曲線](./figures_phase6_sys/fig4_stage6c_50m_165m_dual_curves.png)
![Phase 5 異質持續學習](./figures_phase6_sys/fig5_m63_phase5_heterogeneous_cl.png)
![溫控與 Profiler](./figures_phase6_sys/fig6_phase6_thermal_and_profiler.png)
