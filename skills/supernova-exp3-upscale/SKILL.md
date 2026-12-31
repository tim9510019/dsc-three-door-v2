---
name: supernova-exp3-upscale
description: Perform lossless Tier 1 (50M, H=128) to Tier 2 (120M, H=256) isometric upscaling via NestedFermatCodec2048, run equal-added-joules duel (Arm A Upscaled vs Arm B FromScratch), and execute 1,000-round 4-stage curriculum + non-leaking traceback-guided repair evolution (Python/SymPy/Lean 4/2D-3D Geometry) on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA EXP3: Tier 1 → Tier 2 Isometric Upscaling & Curriculum Traceback Evolution

Upgrades **EXP2 (`SUPERNOVA-Stem v1`, `50M, H=128`)** losslessly to **EXP3 (`SUPERNOVA-Stem v2`, `120M, H=256`, `500M` active cap)** on a nested immutable `D_max=2048` Fermat prime-hopping mother codec, proves scaling efficiency via an **equal-added-joules duel**, and unlocks Python & high-dimensional reasoning via **4-stage curriculum + 3-step Traceback-guided repair**.

## Config & Scripts

- `configs/exp3_base.yaml` — Locked Tier 2 parity (`N0=119,984,370`, `N_k=24,996,966`), `d_max=2048`, `active_param_cap=500M`, `gamma_init=0.10`, thermal thresholds, and `G1..G6` gates.
- `scripts/exp3_codec_and_engine.py` — `NestedFermatCodec2048`, `StemLightConeBlock256` (active-plane-only + `q_blk=128` 32K chunking), `StemSeedBackboneT2`, `FractalStemNodeT2`, `SUPERNOVAUpscaledEngine`, `upscale_tier1_to_tier2`, and `activate_tier2_warmstart`.
- `scripts/exp3_verifiers.py` — Non-leaking diagnostic sandboxes (`verify_python_with_traceback`, `verify_sympy_with_feedback`, `verify_lean4_with_feedback`, `verify_geometry_2d3d`) with `--self-test`.
- `scripts/stage3a_isometric_verify.py` — Stage 3A: `NestedFermatCodec2048` bit-exact alignment, 3-seed `G1_ISOMETRIC_UP`, `H=256` physics, `500L` rewind, `25M` DDR5 wake, and `32K` VRAM check.
- `scripts/stage3b_equal_joules_duel.py` — Stage 3B: Live-NVML equal-added-joules duel (`Arm A` vs `Arm B`, 3 seeds) and unhooked raw `G4_NEW_HEAD_UTIL`.
- `scripts/stage3c_curriculum_traceback.py` — Stage 3C: `SUPERNOVA-Stem v2` foundation forge + 1,000-round 4-stage curriculum & Traceback repair evolution (`--disable-traceback`, `--disable-hard-verifier` controls) + `G5_PHYSICS_4D` audit.
- `scripts/generate_exp3_report.py` — Stage 3D: Aggregates `master_exp3_results.json`, 6 PNGs (incl. Tier 1 → Tier 2 Joule scaling curve), portable `SUPERNOVA_EXP3_UPSCALE_REPORT.md`, and idempotent DOCX Section `19` / `19.5`.

## Standard Execution (Single-GPU TP=1)

```bash
.venv/bin/python skills/supernova-exp3-upscale/scripts/exp3_verifiers.py --self-test
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp3-upscale/scripts/stage3a_isometric_verify.py --seeds 42,137,2026
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp3-upscale/scripts/stage3b_equal_joules_duel.py --seeds 42,137,2026
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp3-upscale/scripts/stage3c_curriculum_traceback.py --seed 42 --rounds 1000
.venv/bin/python skills/supernova-exp3-upscale/scripts/generate_exp3_report.py
```
