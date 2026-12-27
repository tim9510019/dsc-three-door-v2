---
name: supernova-zero-tail-symmetry
description: >-
  Use this skill to construct zero-leakage datasets and run the Section 7
  SUPERNOVA Zero-Tail Extrapolation & Symmetry Law supplemental benchmarks
  (S0 pre-screen, S1 multi-hop zero-tail extrapolation & H_50/OOD ECE,
  S2 structural analogy transfer, S3 real 5-domain long-tail pruning cost
  curves, and S4 destructive symmetry-law ablations) in Dual-GPU TP=2 mode
  under active <90°C NVML thermal monitoring.
---

# SUPERNOVA Zero-Tail Extrapolation & Symmetry Law Benchmark (S1–S4)

Tests whether the **Long-Tail Pretraining Paradox** can be broken by reversible dual-sector symmetry conservation:
- **S1**: Zero-tail multi-hop causal chain (`P_train(hops >= 4) = 0`) + unary repeated composition + `H_50` hop half-life + OOD ECE / AUROC (`derivable 8-hop` vs `unanswerable broken-graph/noise`).
- **S2**: Structural isomorphism analogy transfer (`Domain A` physics/algebra composite rules → `Domain B` disjoint financial/legal vocab with only `3%` 1-hop lexicon mappings and `0` composite examples).
- **S3**: Real 5-domain long-tail pruning ladder (`prune_0 / 20 / 50 / 80 / 95` with strictly-on-pruned-Train fresh 32K BPE), evaluated on the **untouched full Test split** + **Tail-Only 20% Test subset** (tracking bytes, GPU-hours, and VRAM-hours).
- **S4**: Destructive single-symmetry ablations (`sym_codec_tie`, `sym_dual_sector_z2`, `sym_bidirectional_time`, `sym_butterfly_orth`) measuring `ΔAcc_sym` on S1 and S2.

## Key Scripts

- [build_zero_tail_datasets.py](./scripts/build_zero_tail_datasets.py): CPU builder for S1, S2, and S3 zero-leakage datasets and fresh pruned 32K BPE tokenizers.
- [run_s1_s2_s4_benchmark.py](./scripts/run_s1_s2_s4_benchmark.py): Dual-GPU TP=2 trainer/evaluator for S0 pre-screen, S1, S2, S4, and 50M S1 Go/No-Go verification.
- [run_s3_longtail_pruning.py](./scripts/run_s3_longtail_pruning.py): Dual-GPU TP=2 S3 long-tail pruning ladder (10M + 50M `prune_50` Go/No-Go).
- [generate_zero_tail_report.py](./scripts/generate_zero_tail_report.py): Generates 4 figures in `results/supernova/figures_zero_tail/`, `master_zero_tail_results.json`, and `SUPERNOVA_ZERO_TAIL_SYMMETRY_REPORT.md`.
