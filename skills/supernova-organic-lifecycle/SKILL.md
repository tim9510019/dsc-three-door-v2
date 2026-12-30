---
name: supernova-organic-lifecycle
description: Execute SUPERNOVA Phase 8 Organic Dynamic-Capacity Lifecycle & Open-World Continual Intelligence benchmark (30M seed -> 75M cap vs 50M EWC / 100M Overprov / 50M->75M Llama Adapters, <=+-0.10% parity including all router/fingerprint buffers). Combines Immutable Base Codec, Tri-State Anti-Explosion Router (KNOWN/GROW/REFUSE_NOISE), Krein zero-jump fractal branch growth (|dE|=0), Sleep Orthogonal Subspace Merge (75M->60M), Tiered Cold/Hot Host DDR5 Offload (<2ms wake), Multi-Node Soft Resonance on T6 & T9, and Arenas A/B/C/D across 6 arms x 3 seeds strictly on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA Phase 8: Organic Dynamic-Capacity Lifecycle & Open-World Continual Intelligence

Phase 8 upgrades Phase 7's one-way OOD expansion into a complete **Grow × Collaborate × Merge × Cold/Hot Offload** continual intelligence lifecycle, solving the Static Capacity Dilemma, coupled forgetting, Task-Free router collapse, and unbounded memory growth.

## Core Four-Mechanism Closed Loop

1. **Immutable Base Codec**: Freezes `codec.P_param = I` (`requires_grad=False`) on the Fermat prime-hopping harmonic wave `W_0(x)` (`Δcoords = 0.0`).
2. **Tri-State Anti-Explosion Router (`TriStateLifecycleRouter`)**:
   - Uses Phase 7's verified `D_desc = 192` `ConjugatePhaseExtractor` (`phi_0 * 2.5`, 2B/3B/4B UTF-8 classes, lag-`1/2/4/64`, `ac`, `chi2/df`, `mad_dx`, `S_struct`) with `M_sub = 2` Pythagorean subspace fingerprints (`26.3 KB/node < 64 KB`).
   - Three states:
     - `KNOWN` (`max_k M_k >= τ_known`): wakes node `k*` (low-`η` protected absorption on `T7` domain return).
     - `GROW` (`max_k M_k < τ_ood` & `S_struct >= τ_struct` for `W_hyst = 3` windows): spawns Krein zero-jump `+7.50M` branch (`FP64 |ΔE| < 1e-11`).
     - `REFUSE_NOISE` (`max_k M_k < τ_ood` & `S_struct < τ_struct`): active refusal on `T10` white/adversarial noise (`< 2%` false expand).
3. **Sleep Orthogonal Subspace Merge**: Computes pairwise subspace overlap `cos(U_i, U_j)` across frozen nodes; when active budget exceeds `60.0M` (Stage 8C), merges the most overlapping pair via Lie-algebra `so(H)` Cayley generator averaging + Sleep Self-Distillation (no raw task replay), preserving Krein conservation (`FP64 |ΔE| < 1e-11`) and old-task BPB (`<= +0.02 BPB`).
4. **Tiered Cold/Hot Host DDR5 Offload**: Keeps all fingerprints (`< 64 KB/node`) + top-`K_hot = 2` active nodes in GPU HBM; cold nodes live in pinned Host DDR5 (`BF16`) with `< 2.0 ms` PCIe wake latency.

## Scripts

- `scripts/phase8_openworld_streams.py` — Zero-leakage 10-stage open-world stream `T1..T10` (`T7` domain return, `T8` 5-phase gradual drift to Classical-Legal Chinese, `T9` multi-domain composite reasoning with exact answer accuracy, `T10` white/adversarial noise), Arena B `32K` variable-length blind stream, and balanced `450 ID vs 450 OOD` suite.
- `scripts/organic_lifecycle_engines.py` — 6 parity-locked arms (`arm0_ewc`, `arm0_overprov`, `arm0_adapter_oracle`, `arm0_adapter_blind`, `arm1_ood_lifecycle`, `arm2_ood_lifecycle`), `TriStateLifecycleRouter`, `SleepOrthogonalMerge`, and `TieredColdHotOffloadManager`.
- `scripts/verify_phase8_lifecycle.py` — Pre-flight verifier for 6-arm parity (`<= ±0.10%`), `< 64 KB/node` fingerprints, Krein zero-jump spawn & merge, `assert grad_fn is None`, DDR5 wake latency (`< 2.0 ms`), and 32K active VRAM (`<= 6.0 GB`).
- `scripts/run_phase8_lifecycle_experiments.py` — Resumable TP=1 runner for Stages `8A` / `8B` / `8C` / `8D` under active `<90°C` NVML thermal monitoring.
- `scripts/generate_phase8_lifecycle_report.py` — Aggregates results into `master_phase8_lifecycle_results.json`, 8 publication PNGs, `SUPERNOVA_PHASE8_LIFECYCLE_REPORT.md`, and syncs Section 12.5 to the master `.docx`.

## Execution Discipline (Single-GPU TP=1)

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/verify_phase8_lifecycle.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8a
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8b
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8c
CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8d
.venv/bin/python skills/supernova-organic-lifecycle/scripts/generate_phase8_lifecycle_report.py
```
