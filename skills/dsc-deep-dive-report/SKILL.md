---
name: dsc-deep-dive-report
description: >-
  Use this skill to synthesize outputs from dsc-first-principles,
  dsc-activation-telemetry, dsc-parameter-audit, and dsc-benchmark-suite into a
  comprehensive Deep-Dive Model Diagnostic Report identifying strengths,
  weaknesses, numerical failure modes, operating envelopes, and concrete next
  architectural research hypotheses.
---

# DSC Deep-Dive Synthesis & Automated Model Diagnosis

Use this skill at the conclusion of any experiment cycle to turn raw telemetry, spectral audits, and benchmark logs into an actionable **Research Dossier** (strengths, weaknesses, failure-mode alerts, and architectural next steps).

## Core Reference

Read [diagnostic_rubric.md](./references/diagnostic_rubric.md) for the complete decision matrix mapping failure signatures (catastrophic cancellation, mantissa masking, rank collapse, light-cone collapse, spectral blowup, VRAM/compute Pareto gaps) to mathematical root causes and fixes.

## Full Research Loop Orchestration

When the user asks for a complete Deep Dive on a new architectural variant vs a traditional baseline:
1. Run `dsc-first-principles` (`verify_conservation_and_reversibility.py`, `probe_dynamics_jacobian.py`) if the mathematical coupling law changed.
2. Run `dsc-benchmark-suite` (`run_extreme_stress_bench.py` and `run_task_benchmark.py --run-audits`) on GTX 1080 Ti.
3. Generate visual diagnostics with `dsc-activation-telemetry` (`plot_activation_report.py`) and `dsc-parameter-audit` (`plot_parameter_audit.py`).
4. Synthesize everything with [generate_deep_dive_report.py](./scripts/generate_deep_dive_report.py):

```bash
python3 /mnt/e/antiPlay/special/skills/dsc-deep-dive-report/scripts/generate_deep_dive_report.py \
  --first-principles results/first_principles_conservation.json \
  --stress results/stress_bench.json \
  --benchmark results/bench_fc/benchmark_summary.json \
  --act-primary results/bench_fc/act_DualSectorMLP_DSC.json \
  --act-baseline results/bench_fc/act_StandardMLP_LN.json \
  --param-primary results/bench_fc/param_DualSectorMLP_DSC.json \
  --param-baseline results/bench_fc/param_StandardMLP_LN.json \
  --out results/deep_dive_dossier.md
```

## Validation Criteria

- Confirm the generated Markdown dossier contains:
  1. Executive scorecard across all provided evidence files.
  2. Automated Red/Yellow/Green diagnostic flags with concrete threshold evidence.
  3. Explicit **優點（Strengths）**, **缺點與風險（Weaknesses & Risks）**, and **下一步架構改進假設（Next Hypotheses）**.
