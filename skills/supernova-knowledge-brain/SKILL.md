---
name: supernova-knowledge-brain
description: Execute SUPERNOVA Phase 9 Edge Autonomous Evolving Research Knowledge Brain benchmark (50M->75M <=+-0.10% parity across baseline_rag, baseline_lora, supernova_p8, supernova_p9 + 4 ablations x 3 seeds). Implements GaugeMultibandSpinorLayer with Strang splitting and 16-band light-cone O(1) zero-cache autograd, Multi-Scale Heterogeneous Alibi + Multi-Hop Phase Propagation, Dual-Tier Metabolic Memory (gamma=0.86, hits>=2 & E>=0.72) + Red-Light 1.5x contamination rewind rescue (<10ms), defuses all 3 prototype landmines (Zero-Replay, input-conditioned phase routing, multi-scale Alibi), and runs the 7-Day Zero-Replay Arena strictly on Single-GPU TP=1 under <90C NVML thermal & Joule telemetry.
---

# SUPERNOVA Phase 9: Edge Autonomous Evolving Research Knowledge Brain

Phase 9 pivots SUPERNOVA to an **edge autonomous evolving personal research brain** built on `GaugeMultibandSpinorLayer` (Strang splitting + 16-band light-cone spectrum, true $O(1)$ zero-cache autograd), **Multi-Scale Heterogeneous Alibi + Multi-Hop Phase Propagation**, and **Dual-Tier Metabolic Memory + Red-Light Rewind Rescue** — strictly defusing the 3 engineering landmines of the `261229` prototype.

## Three Defused Landmines

1. **Zero-Replay (`0% archived_notes` replay)**: Removes $O(N^2)$ full replay; achieves $O(1)$ per-note updates via frozen `Base Codec` + isolated per-cell state & readout heads.
2. **Input-Conditioned Conjugate Phase Routing**: Replaces static `cell_gates` (which dilute to $1/N$ at 16–32 cells) with per-cell `< 64 KB` phase fingerprints + Super-Batch parallel resonance scoring.
3. **Multi-Scale Heterogeneous Alibi**: Replaces hardcoded `-0.15 * rel_dist` with Local Generalization heads ($\lambda_i \in [0.05, 0.30]$) + Global Retrieval heads ($\lambda_j = 0.0$) so compositional generalization and 16K NIAH coexist.

## Scripts

- `scripts/phase9_research_arena.py` — Zero-leakage 7-Day Research Brain Arena (Day 1–7 notes, variable-length compositional gen, cross-day 2–4 hop syllogisms, 4K/16K NIAH, balanced dual-sided refusal, 1.5× adversarial contamination).
- `scripts/phase9_spinor_brain.py` — M9.1 `GaugeMultibandSpinorLayer` + `StrangMultibandReversibleFunction`, M9.2 `MultiScaleZoomSpinorCell` + `MultiHopPhasePropagator`, M9.3 `DualTierMetabolicMemory` + `RedLightRewindRescue`, 4 main arms (`baseline_rag`, `baseline_lora`, `supernova_p8`, `supernova_p9`) + 4 ablations (`abl1_no_strang16`, `abl2_fixed_alibi`, `abl3_no_metabolism`, `abl4_static_gates`), and single-file `.pt` edge brain packaging.
- `scripts/verify_phase9_preflight.py` — Parity (`<= ±0.10%`), FP64 CPU/GPU determinism (`<= 1e-14`), 2,000-step `O(1)` VRAM (`<= 15 MB`) & gradient equivalence (`<= 1e-12`), and 16-band Krein drift (`< 1e-4%`).
- `scripts/run_phase9_experiments.py` — Resumable TP=1 runner for Stages `9a / 9b / 9c / 9d` under active `<90°C` NVML thermal & hardware Joule power integration.
- `scripts/generate_phase9_report.py` — Synthesizes `master_phase9_knowledge_brain_results.json`, 8 PNGs, `SUPERNOVA_PHASE9_KNOWLEDGE_BRAIN_REPORT.md` (auditing 7 Go/No-Go Gates + 2 Falsification Criteria), and syncs Section 13.5 to the master `.docx`.

## Execution Discipline (Single-GPU TP=1)

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/verify_phase9_preflight.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9b
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9c
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9d
.venv/bin/python skills/supernova-knowledge-brain/scripts/generate_phase9_report.py
```
