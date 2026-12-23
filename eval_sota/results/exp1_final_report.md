# Exp1 Final Consolidated Report — ThreeDoor SOTA Showdown (RTX PRO 6000 Blackwell)

Strict single-GPU sequential execution (`CUDA_VISIBLE_DEVICES=0`). All paired tests use exact two-tailed McNemar and 5,000× nonparametric bootstrap 95% CIs.

## 1D RULER (13 Tasks, Mean Acc %)

| Policy | 4K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| `native_bf16` | 84.6 | 83.1 | 81.5 | 78.5 | 78.5 |
| `streamingllm` | 84.6 | 30.8 | 16.9 | 9.2 | 9.2 |
| `quest` | 81.5 | 78.5 | 76.9 | 70.8 | 75.4 |
| `shadowkv` | 81.5 | 75.4 | 72.3 | 61.5 | 43.1 |
| `threedoor_static` | 52.3 | 24.6 | 9.2 | 6.2 | 0.0 |
| `threedoor_elastic` | 84.6 | 73.8 | 64.6 | 50.8 | 40.0 |
| `threedoor_elastic_span16` | 84.6 | 80.0 | 73.8 | 66.2 | 66.2 |

## 1D LongBench (8 Core English Tasks, Mean Score)

| Policy | Mean |
|---|---:|
| `native_bf16` | 15.32 |
| `streamingllm` | 13.50 |
| `quest` | 14.83 |
| `shadowkv` | 15.50 |
| `threedoor_elastic` | 15.73 |

## 1D Long-Context PPL

| Policy | 8K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| `native_bf16` | 5.71 | 4.80 | 8.30 | 5.74 | 7.05 |
| `streamingllm` | 5.69 | 4.85 | 8.39 | 5.64 | 12.45 |
| `quest` | 5.70 | 4.78 | 8.40 | 5.74 | 7.30 |
| `shadowkv` | 5.70 | 4.83 | 8.55 | 5.81 | 7.17 |
| `threedoor_static` | 5.70 | 4.94 | 9.18 | 5.78 | 13.63 |
| `threedoor_elastic` | 5.71 | 4.84 | 8.51 | 5.80 | 7.18 |
| `awq_w4a16` | 6.12 | 4.91 | 8.40 | - | - |
| `quarot_w4a16` | 6.00 | 5.06 | 8.63 | - | - |

## 1D WikiText-2 PPL & Zero-Shot QA

| Config | WT2 PPL | QA Mean % |
|---|---:|---:|
| `native_bf16` | 6.6637 | 55.50 |
| `awq_w4a16` | 7.0925 | 57.00 |
| `quarot_w4a16` | 7.2664 | 55.50 |
| `threedoor_elastic` | 6.8624 | 55.00 |

## 4D World Model (`Llama-V-JEPA-LM-Qwen3-8B`)

| Config | Wt (GB) | TC % | TC Disj % | VG Pair % | Bridge CKA | TTFT (ms) | TPS | VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_bf16` | 17.168 | 79.30 | 77.94 | 75.40 | 1.0000 | 258.0 | 59.2 | 18.29 |
| `uniform_int8` | 10.034 | 79.43 | 78.02 | 76.00 | 0.9999 | 369.8 | 64.8 | 11.15 |
| `uniform_int4` | 6.33 | 78.67 | 77.20 | 70.80 | 0.9951 | 422.2 | 50.8 | 7.44 |
| `awq_w4a16_g128` | 5.175 | 79.43 | 78.24 | 73.20 | 0.9965 | 325.6 | 15.5 | 6.24 |
| `quarot_w4a16_hadamard` | 5.175 | 78.10 | 76.76 | 72.80 | 0.9964 | 338.0 | 15.2 | 6.30 |
| `threedoor_spectral` | 6.008 | 78.61 | 77.35 | 75.40 | 0.9965 | 223.9 | 90.7 | 7.28 |
| `threedoor_ultra` | 6.008 | 74.50 | 73.82 | 80.00 | 0.9965 | 233.2 | 14.5 | 3.82 |
| `naive_bf16_offload_ref` | 17.168 | - | - | - | - | 3939.4 | 0.28 | 3.22 |

## 2D MMLongBench-Doc (Full Corpus)

| Arm | QAs | Acc % | Score % | None % | OOM Docs | Peak VRAM (MB) | Mean q (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_bf16` | 1091 | 44.82 | 48.15 | 76.23 | 0 | 51425 | 198.9 |
| `streamingllm_8k` | 1091 | 24.38 | 24.91 | 93.85 | 0 | 26501 | 100.0 |
| `vstar_zoom_only` | 1091 | 26.40 | 26.72 | 95.08 | 0 | 20665 | 240.0 |
| `threedoor_cachebase` | 1091 | 44.73 | 44.73 | 75.82 | 0 | 21918 | 771.3 |
| `threedoor_exact_unif4` | 1091 | 47.02 | 50.14 | 75.00 | 0 | 21909 | 769.8 |
| `threedoor_exact_main` | 1091 | 46.75 | 49.93 | 74.59 | 0 | 21918 | 771.3 |

## 3D Video-MME Long (w/o sub, 300 videos)

| Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |
|---|---:|---:|---:|---:|
| `native_bf16_32f` | 900 | 54.89 | 21389 | 0.0 |
| `rekv_384f` | 900 | 58.89 | 30234 | 0.0 |
| `threedoor_exact_main` | 900 | 61.44 | 21696 | 367.4 |

## 3D Video-MME Long (w/ sub, 300 videos)

| Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |
|---|---:|---:|---:|---:|
| `native_bf16_32f` | 900 | 54.78 | 21389 | 0.0 |
| `rekv_384f` | 900 | 59.11 | 30234 | 0.0 |
| `threedoor_exact_main` | 900 | 59.44 | 23996 | 492.7 |

## 3D Video-MME Dense Scaling (6 videos × 1024f / 1900f, J2 vs J3)

| Frames | Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |
|---|---|---:|---:|---:|---:|
| `1024f` | `threedoor_exact_main` | 18 | 77.78 | 20745 | 822.9 |
| `1024f` | `threedoor_cluster_j3` | 18 | 77.78 | 20745 | 382.9 |
| `1900f` | `threedoor_exact_main` | 18 | 72.22 | 20582 | 1679.3 |
| `1900f` | `threedoor_cluster_j3` | 18 | 72.22 | 20520 | 480.8 |

## 3D Video-MME g64 Ablation (30 videos)

| Arm | QAs | Acc % | Peak VRAM (MB) | Mean Scan (ms) |
|---|---:|---:|---:|---:|
| `threedoor_exact_g64` | 90 | 64.44 | 21646 | 361.7 |
| `threedoor_exact_main` | 90 | 64.44 | 21643 | 362.5 |

## Generated Figures
- `fig_1d_batch_wall_128k.png`
- `fig_1d_batch_wall_128k.pdf`
- `fig_1d_scaling_8k_256k.png`
- `fig_1d_scaling_8k_256k.pdf`
- `fig_exp1_sota_overview.png`
- `fig_exp1_sota_overview.pdf`

## Paired Significance Tests (Exact McNemar + 5,000× Bootstrap 95% CI)

| Comparison | N | A% | B% | Δpp | 95% CI | Exact p | Sig (p<0.05) |
|---|---:|---:|---:|---:|---|---:|:---:|
| `1d_ruler_128k_td_vs_native_bf16` | 65 | 40.00 | 78.46 | -38.46 | [-50.77, -26.15] | 5.96e-08 | YES |
| `1d_ruler_128k_td_vs_streamingllm` | 65 | 40.00 | 9.23 | +30.77 | [+18.46, +43.08] | 1.097e-05 | YES |
| `1d_ruler_128k_td_vs_quest` | 65 | 40.00 | 75.38 | -35.38 | [-47.69, -23.08] | 1.55e-06 | YES |
| `1d_ruler_128k_td_vs_shadowkv` | 65 | 40.00 | 43.08 | -3.08 | [-12.31, +6.15] | 0.7539 | no |
| `1d_ruler_128k_td_vs_threedoor_static` | 65 | 40.00 | 0.00 | +40.00 | [+27.69, +52.31] | 2.98e-08 | YES |
| `1d_ruler_128k_td_span16_vs_native_bf16` | 65 | 66.15 | 78.46 | -12.31 | [-21.54, -4.62] | 0.007813 | YES |
| `1d_ruler_128k_td_span16_vs_streamingllm` | 65 | 66.15 | 9.23 | +56.92 | [+44.62, +69.23] | 1.455e-11 | YES |
| `1d_ruler_128k_td_span16_vs_quest` | 65 | 66.15 | 75.38 | -9.23 | [-18.46, -1.54] | 0.07031 | no |
| `1d_ruler_128k_td_span16_vs_shadowkv` | 65 | 66.15 | 43.08 | +23.08 | [+10.77, +33.85] | 0.0007286 | YES |
| `1d_ruler_128k_td_span16_vs_threedoor_static` | 65 | 66.15 | 0.00 | +66.15 | [+53.85, +76.92] | 2.274e-13 | YES |
| `1d_ruler_128k_td_span16_vs_threedoor_elastic` | 65 | 66.15 | 40.00 | +26.15 | [+13.85, +38.46] | 0.0002213 | YES |
| `1d_t4_zeroshot_td_vs_native_bf16` | 600 | 55.00 | 55.50 | -0.50 | [-2.33, +1.17] | 0.7111 | no |
| `1d_t4_zeroshot_td_vs_awq_w4a16` | 600 | 55.00 | 57.00 | -2.00 | [-4.33, +0.17] | 0.1114 | no |
| `1d_t4_zeroshot_td_vs_quarot_w4a16` | 600 | 55.00 | 55.50 | -0.50 | [-3.17, +2.00] | 0.8013 | no |
| `1d_longbench_td_vs_native_bf16` | - | - | - | +0.42 | [+0.00, +0.92] | - | - |
| `1d_longbench_td_vs_streamingllm` | - | - | - | +2.23 | [+0.64, +3.92] | - | - |
| `1d_longbench_td_vs_quest` | - | - | - | +0.91 | [+0.20, +1.70] | - | - |
| `1d_longbench_td_vs_shadowkv` | - | - | - | +0.24 | [-0.13, +0.65] | - | - |
| `4d_tc_td_vs_native_bf16` | 1580 | 78.61 | 79.30 | -0.70 | [-1.39, +0.00] | 0.08953 | no |
| `4d_vg_td_vs_native_bf16` | 500 | 75.40 | 75.40 | +0.00 | [-2.20, +2.20] | 1 | no |
| `4d_tc_td_vs_uniform_int8` | 1580 | 78.61 | 79.43 | -0.82 | [-1.58, -0.06] | 0.04703 | YES |
| `4d_vg_td_vs_uniform_int8` | 500 | 75.40 | 76.00 | -0.60 | [-3.00, +1.60] | 0.7283 | no |
| `4d_tc_td_vs_uniform_int4` | 1580 | 78.61 | 78.67 | -0.06 | [-1.01, +0.89] | 1 | no |
| `4d_vg_td_vs_uniform_int4` | 500 | 75.40 | 70.80 | +4.60 | [+2.00, +7.20] | 0.001403 | YES |
| `4d_tc_td_vs_awq_w4a16_g128` | 1580 | 78.61 | 79.43 | -0.82 | [-1.77, +0.13] | 0.1112 | no |
| `4d_vg_td_vs_awq_w4a16_g128` | 500 | 75.40 | 73.20 | +2.20 | [-0.60, +4.80] | 0.169 | no |
| `4d_tc_td_vs_quarot_w4a16_hadamard` | 1580 | 78.61 | 78.10 | +0.51 | [-0.44, +1.46] | 0.3663 | no |
| `4d_vg_td_vs_quarot_w4a16_hadamard` | 500 | 75.40 | 72.80 | +2.60 | [-0.40, +5.60] | 0.1112 | no |
| `2d_doc1091_td_vs_native_bf16` | 1091 | 46.75 | 44.82 | +1.92 | [+0.00, +3.85] | 0.06171 | no |
| `2d_doc1091_td_vs_streamingllm_8k` | 1091 | 46.75 | 24.38 | +22.36 | [+19.16, +25.57] | 6.864e-40 | YES |
| `2d_doc1091_td_vs_vstar_zoom_only` | 1091 | 46.75 | 26.40 | +20.35 | [+17.23, +23.37] | 8.8e-36 | YES |
| `2d_doc1091_td_vs_threedoor_cachebase` | 1091 | 46.75 | 44.73 | +2.02 | [+0.55, +3.48] | 0.01034 | YES |
| `2d_doc1091_td_vs_threedoor_exact_unif4` | 1091 | 46.75 | 47.02 | -0.27 | [-1.01, +0.46] | 0.6291 | no |
| `3d_vmme_wo_sub_td_vs_native_bf16_32f` | 900 | 61.44 | 54.89 | +6.56 | [+4.00, +9.22] | 2.844e-06 | YES |
| `3d_vmme_wo_sub_td_vs_rekv_384f` | 900 | 61.44 | 58.89 | +2.56 | [+0.33, +4.89] | 0.03631 | YES |
| `3d_vmme_with_sub_td_vs_native_bf16_32f` | 900 | 59.44 | 54.78 | +4.67 | [+2.33, +7.00] | 0.000158 | YES |
| `3d_vmme_with_sub_td_vs_rekv_384f` | 900 | 59.44 | 59.11 | +0.33 | [-2.00, +2.56] | 0.8454 | no |
