---
name: supernova-exp2-stem
description: Build SUPERNOVA-Stem v1 (50.00M seed + 20.00M fractal nodes, Hx4D multi-head light-cone Triton engine, DualSpeedPhaseLockWriter, ConditionalGatedBridge, M11.1 DDR5 cold offload & M11.2 circadian dream lock) via distillation-free 4-teacher transfer, one-click differentiation gate, and 1,000-round multi-role verified evolution strictly on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA EXP2: Stem v1 & 1,000-Round Multi-Role Evolution

Locks in the verified EXP1 winners (Phases 1–12 + E1–E4) to construct **SUPERNOVA-Stem v1** from scratch without storing teacher logits and evolve it through 1,000 externally verified rounds of four-role self-play (`Challenger / Solver / Verifier / Consolidator`).

## Architecture & Configs

- `configs/exp2_base.yaml` — Backbone parity (`N0=50.00M`, `L=24, D=512, H=128, H_ffn=1951`; branch `20.00M`, `L=10, H_ffn=1866`), `phi_scale=0.80/24`, `DualSpeedPhaseLockWriter`, `M11.1`/`M11.2`, and thermal caps (`warn=78°C, pause=84°C, resume=74°C, abort=88.5°C`).
- `configs/teachers_manifest.yaml` — 4 open-source teachers (`qwen3`, `llama31`, `deepseek_r1`, `qwen3_vl`), 2,000 trajectories each (90/10 split, zero logits).

## Scripts

- `scripts/exp2_contracts.py` — Unified 1D–4D `SpacetimeBytePacket`, `TeacherTrajectory`, `RoleplayTrace`, JSONL I/O, and 4D coordinate builders.
- `scripts/exp2_core_engine.py` — Immutable Fermat `Base Codec`, `StemLightConeBlock`, `StemSeedBackbone (50M)`, `FractalStemNode (20M)`, `DualSpeedPhaseLockWriter`, `ConditionalGatedBridge`, and `SUPERNOVAStemEngine`.
- `scripts/exp2_lifecycle_manager.py` — Tri-State OOD FSM (`W_hyst=4`), M11.1 3-tier Merge / Givens / CUDA Pinned DDR5 Offload (`cold_ddr5_pool/`), and M11.2 `CircadianDreamLock`.
- `scripts/verifier_sandbox.py` — Isolated `python`, `sympy`, and `lean4` (auto-CLI with sound micro-kernel fallback) verifier sandbox with `--self-test`.
- `scripts/stage1_multiteacher_transfer.py` — Stage 2A (dual) / Stage 2B (all 4 teachers) distillation-free extraction + real KL distillation baseline + Zero-Replay transfer.
- `scripts/stage2_forge_stem_v1.py` — 500-problem targeted cross-domain/exact fine-tuning, M11.2 NREM cycle, One-Click Differentiation Gate, and `G5_PHYSICS_4D` audit.
- `scripts/stage3_roleplay_evolution.py` — 1,000-round 4-role evolution (`--resume`) + 100-round `--disable-hard-verifier` collapse control.
- `scripts/generate_exp2_report.py` — Generates `master_exp2_results.json`, 6 PNG figures, portable `SUPERNOVA_EXP2_STEM_REPORT.md`, and idempotently appends Sections `18` & `18.5` to the master `.docx`.

## Standard Execution (Single-GPU TP=1)

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp2-stem/scripts/stage1_multiteacher_transfer.py --teachers qwen3,llama31 --seeds 42,137,2026 --thermal-cap 90
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp2-stem/scripts/stage1_multiteacher_transfer.py --teachers all --seeds 42,137,2026 --thermal-cap 90
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp2-stem/scripts/stage2_forge_stem_v1.py --seeds 42,137,2026 --run-differentiation-gate
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-exp2-stem/scripts/stage3_roleplay_evolution.py --stem-ckpt results/supernova/exp2_stem/ckpts/stem_v1_seed42.pt --rounds 1000 --verifier python,lean4,sympy --max-active-vram-gb 6.0
.venv/bin/python skills/supernova-exp2-stem/scripts/generate_exp2_report.py
```
