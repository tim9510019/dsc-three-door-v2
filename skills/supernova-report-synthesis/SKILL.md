---
name: supernova-report-synthesis
description: >-
  Use this skill to synthesize Phase 1, Phase 2, Phase 3 KPI JSONs and Dual-GPU
  thermal telemetry into publication-grade figures (including GPU thermal/power
  plots) and a comprehensive Traditional Chinese SUPERNOVA experiment report with
  all four reviewer defenses audited explicitly.
---

# SUPERNOVA Report Synthesis & Visualization Suite

## Core Reference

Read [reviewer_defense_checklist.md](./references/reviewer_defense_checklist.md) to verify every required bias control and Go/No-Go gate before publishing conclusions.

## Key Scripts

- [generate_supernova_report.py](./scripts/generate_supernova_report.py): Generates 7 high-DPI charts in `results/supernova/figures/`, `master_results.json`, and `SUPERNOVA_EXPERIMENT_REPORT.md` (Phase 1–3 v1 baseline).
- [generate_abc_report.py](./scripts/generate_abc_report.py): Synthesizes Options A, B, and C (Arm 2 v2 rescue, FlashAttention + Triton Metabolic Scan + Reversible Backprop + Patch-2 benchmarks, `L=12..640` rewind proof, 1B-byte 50M comparison, 10M→50M→165M scaling law, and combined `<90°C` thermal audit) into 6 figures in `results/supernova/figures_abc/`, `master_results_abc.json`, and `SUPERNOVA_ABC_COMPLETE_REPORT.md`.

## Usage

```bash
.venv/bin/python skills/supernova-report-synthesis/scripts/generate_supernova_report.py \
  --results-dir results/supernova \
  --out-md results/supernova/SUPERNOVA_EXPERIMENT_REPORT.md
```
