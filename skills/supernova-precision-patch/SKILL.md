---
name: supernova-precision-patch
description: Execute SUPERNOVA Phase 11 Precision Patching benchmark (M11.1 Overlap-Gated Merge-or-Offload with SharedTrunkGivensAdapter <5% & MonotoneTriStateRouter + M11.2 Circadian Dream Lock & Boundary-Frozen REM with 92% entropy early-stop) across 4 arms x 3 seeds (p10_unpatched, p11_patch1_only, p11_patch2_only, supernova_p11) under 30M->60M active GPU ceiling on Single-GPU TP=1 with <90C NVML thermal monitoring. Closes Phase 8C (G7) and Phase 10B/10C (G3/G4) gaps.
---

# SUPERNOVA Phase 11: Precision Patching (Merge-or-Offload & Circadian Dream Lock)

Phase 11 surgically patches the only two structural gaps remaining after Phases 8 and 10:

1. **M11.1 Overlap-Gated Merge-or-Offload** (closes Phase 8C `G7` & Phase 10B `G3`):
   - `MonotoneTriStateRouter`: fixes the `margin = 1.0` plateau tie-break bug (`excess = (dist - d_med).clamp_min(0.0)`) using strictly monotone `score = exp(-0.5 * excess^2) - 0.01 * (dist / d_med)`.
   - Tier 1 (`cos >= 0.78`): energy-preserving `so(H)` orthogonal merge + dual-teacher dream KL self-verification guard.
   - Tier 2 (`0.65 <= cos < 0.78` or escalated from Tier 1): frozen shared trunk + exact Krein-conserving `SharedTrunkGivensAdapter` (`rank=4`, **`3.96%` of branch params `< 5%`**).
   - Tier 3 (`cos < 0.65` or escalated from Tier 2): **never force-merge**; offload LRU cold branch to pinned Host DDR5 BF16 slab (`~0.41 ms` single-DMA wake) while keeping `< 26 KB` fingerprint resident in HBM.

2. **M11.2 Circadian Dream Lock & Boundary-Frozen REM** (closes Phase 10C `G4` & `F2`):
   - `CircadianDreamLock`: `dream_budget` initializes locked at `0`; unlocks to `1` only after absorbing a new OOD node or `>= ΔB_ext` external bytes, then locks back to `0` after 1 sleep cycle (persisted in `.pt`).
   - `BoundaryFrozenREMGuard`: freezes all `ConjugatePhaseFingerprint` buffers, `τ_OOD`, and `cell.log_temp` during REM, anchors to pre-sleep `end_snapshot` with phase-dispersion regularization, and triggers early-stop when entropy or dispersion drops below `92%` of pre-sleep baseline.

## Scripts

- `scripts/precision_patch_engines.py` — `MonotoneTriStateRouter`, `SharedTrunkGivensAdapter`, `PatchedWakeSleepSupernova`, `CircadianDreamLock`, and `BoundaryFrozenREMGuard`.
- `scripts/verify_phase11_preflight.py` — Pre-flight verifier for active GPU parity (`<= 60.05M`), `< 5%` Givens adapter Krein conservation (`FP64 |ΔE| < 1e-11`), monotone router fix (`>= 98%` on Arena B), `CircadianDreamLock` (`4/100` executed, `96/100` blocked), and frozen OOD boundaries.
- `scripts/run_phase11_experiments.py` — Resumable Single-GPU TP=1 runner for Stages `11a` (Phase 8C revenge + 12-task 60M marathon × 4 arms × 3 seeds) and `11b` (Track 1 circadian + Track 2 forced 100-round stress × 4 arms × 3 seeds) under active `< 90°C` NVML thermal monitoring.
- `scripts/generate_phase11_report.py` — Synthesizes `master_phase11_precision_patch_results.json`, 8 PNG figures, portable `SUPERNOVA_PHASE11_PRECISION_PATCH_REPORT.md`, and idempotently updates the master `.docx` with Phase 8–10 summary table + Section 15 + Section 15.5.

## Execution Discipline (Single-GPU TP=1)

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-precision-patch/scripts/verify_phase11_preflight.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-precision-patch/scripts/run_phase11_experiments.py --stage 11a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-precision-patch/scripts/run_phase11_experiments.py --stage 11b
.venv/bin/python skills/supernova-precision-patch/scripts/generate_phase11_report.py
```
