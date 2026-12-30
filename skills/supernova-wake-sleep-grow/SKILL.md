---
name: supernova-wake-sleep-grow
description: Execute SUPERNOVA Phase 10 Wake-Sleep-Grow Cognitive Lifecycle benchmark (30M->60M hard ceiling <=+-0.10% parity across 5 arms x 3 seeds: arm0_llama_selftrain, arm1_wake_only, arm2_wake_nrem, arm3_rem_unfiltered, arm4_supernova_p10). Combines M10.1 Wake Grow, M10.2 NREM Prune & Orthogonal Merge Compression (20%-35% shrinkage, ΔBPB<=+0.015), and M10.3 REM Margin+Krein+Cycle-Consistency Verified Long-Tail Dreaming across Arenas A (Overnight Zero-Data Jump), B (12-Task 60M Marathon Sawtooth Breathing), and C (100-Round Model Collapse Stress) strictly on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA Phase 10: Wake-Sleep-Grow Cognitive Lifecycle

Phase 10 chains SUPERNOVA's physics weapons into a complete mammalian-like cognitive lifecycle: **Wake (Grow) → NREM (Prune & Compress) → REM (Margin+Krein-Verified Long-Tail Dreaming)** — testing whether a model can *shrink* its parameters (`>= 20%`) with **zero new external data** while achieving an **Overnight Intelligence Jump (`>= +15%`)** and surviving **100 consecutive dream rounds without Model Collapse**.

## Three Modules

- **M10.1 Wake (`Grow`)**: Immutable frozen `Base Codec`, Tri-State Anti-Explosion Router, Krein zero-jump branch spawning (`30M -> 60M` hard ceiling).
- **M10.2 NREM (`Prune & Compress`)**: Prunes low-resonance pathways (`|θ_s|`, metabolic energy `γ=0.86`) and performs Lie-algebra `so(H)` orthogonal subspace merge (`20%–35%` compression, `ΔBPB <= +0.015`).
- **M10.3 REM (`Dream & Generalize`)**: Cross-cell orthogonal recombination + `O(1)` reversible rollout of 4–16 hop long-tail chains & `100×` Black Swan counterfactuals, filtered by the 3-gate **Dream Verifier** (16-band Krein drift `< 1e-4%`, conjugate margin `M(x) >= τ_dream`, analytic rewind cycle-consistency).

## Scripts

- `scripts/phase10_cognitive_arenas.py` — Zero-leakage Arenas A (Overnight Zero-Data Jump split into synthetic vs real scientific notes), B (12-task `60M` marathon), and C (100-round collapse stress).
- `scripts/wake_sleep_grow_engines.py` — 5 parity-locked arms (`30M -> 60M` cap), NREM merge/prune engine, REM Dream Verifier & `O(1)` distillation, and Wake/Sleep `.pt` packaging.
- `scripts/verify_phase10_preflight.py` — 5-arm parity (`<= ±0.10%`), NREM compression ratio, REM `O(1)` extra VRAM (`<= 15 MB`), and `assert grad_fn is None`.
- `scripts/run_phase10_experiments.py` — Resumable TP=1 runner for Stages `10a / 10b / 10c` under active `<90°C` NVML thermal monitoring.
- `scripts/generate_phase10_report.py` — Synthesizes `master_phase10_wake_sleep_results.json`, 8 PNGs (incl. Sawtooth Breathing Curve & 100-Round Collapse Curve), `SUPERNOVA_PHASE10_WAKE_SLEEP_REPORT.md`, and syncs Section 14.5 to the master `.docx`.
