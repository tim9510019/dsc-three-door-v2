---
name: supernova-exp1-closing
description: Execute SUPERNOVA EXP1 Full Green-Light Closing Plan (Stages E1-E4 closing P12 G2 500L FP32 rewind, P12 G5 x P9 G7 adaptive zero-replay write + 4B coverage, P11 G5 stratified 512-probe REM consensus, and P7/8 G5 gamma_init=0.15 + Top-K continuous soft router bridge warmup anti-silo ablation) strictly on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA EXP1: Full Green-Light Closing Plan

Closes all 4 remaining fixable `FALSE` gates across Phases 7/8, 9, 11, and 12:

- **Stage E1 (M-EXP1.2 -> P12 `G2`)**: Depth-scaled `phi_scale = min(0.05, 0.80/L)`, `omega_std = min(0.35, 3.0/sqrt(L))`, `gamma_std = min(0.12, 0.12/sqrt(L))`, plus outermost FP64 eigenbasis conversion `(v, d) <-> (u+, u-)` keeping 500L FP32 rewind max `<= 5.0e-4` (target `<= 3.0e-4`) and `>= 20×` Triton speedup.
- **Stage E2 (M-EXP1.1 -> P12 `G5` × P9 `G7`)**: Adaptive early-stopping local write budget (`max_epochs=440`, `lr=1.6e-2`, loss/margin early-stop) + frozen Base Codec 4-Byte UTF-8 subspace coverage calibration hitting `<= 8.0 J/note`, `Day1 >= 95%`, `Syllogism >= 90%`, `NIAH16K >= 95%`, `TrueRef >= 95%`, `FalseRef <= 2.0%`.
- **Stage E3 (M-EXP1.3 -> P11 `G5`)**: Keeps `CircadianDreamLock` (`100%` intercept) and `BoundaryFrozenREMGuard` (`ΔBPB=+0.0000`) frozen while scaling Track 1 REM dreaming to `512` stratified multi-temperature + dual-precision consensus probes (`ver=100.0%`, `jump >= +30.0%`).
- **Stage E4 (M-EXP1.4 -> P7/8 `G5`)**: `TopKContinuousSoftRouter` (sub-window min Mahalanobis distance, zero dead-zone, zero extra params) + `gamma_init=0.15` + 20% bridge warmup breaking the `γ=0` saddle point against `hard_top1_island` and `random_bridge_control` on frozen Phase 8 post-T10 checkpoints (`T6` & `T9`, exact `0.000000` drift on `T1..T8`).

## Scripts

- `scripts/exp1_engines.py` — `TopKContinuousSoftRouter`, `init_m_exp1_4_bridges`, and `train_branch_with_bridge_warmup`.
- `scripts/run_exp1_closing.py` — Resumable Single-GPU TP=1 orchestrator for `--stage e1 / e2 / e3 / e4 / all` under `< 90°C` NVML thermal monitoring.
- `scripts/generate_exp1_report.py` — Synthesizes `master_exp1_closing_results.json`, 6 PNG figures, portable `SUPERNOVA_EXP1_CLOSING_REPORT.md` (with archived Limitations), and idempotently appends Sections `17` & `17.5` to the master `.docx`.
