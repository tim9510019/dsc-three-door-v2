---
name: supernova-ood-routing
description: Execute SUPERNOVA Phase 7 OOD-Triggered Adaptive Expansion & Task-Free Structural Routing (50M->75M, <=+-0.10% parity including all router/fingerprint params). Freezes the Fermat prime-hopping orthogonal codec, builds per-node multi-scale Conjugate Phase Fingerprints with Super-Batch parallel routing, hysteresis anti-explosion gating, Krein zero-jump fractal branch spawning (|dE|=0.0), Soft Multi-Node Resonance Lie-algebra composition, and benchmarks Scenarios A/B/C across 5 arms (EWC, Adapter-Oracle ceiling, Adapter-Blind, Arm 1-OOD-Expand, Arm 2-OOD-Expand) strictly on Single-GPU TP=1 under <90C NVML thermal monitoring.
---

# SUPERNOVA Phase 7: OOD-Triggered Adaptive Expansion & Task-Free Structural Routing

This skill implements and runs **Phase 7** of the SUPERNOVA benchmark, curing Phase 5's shared-coordinate coupling deadlock (where mutable `codec.P_param` drove post-`T4` OOD AUROC from `1.0000` down to `0.47` and `BWT = +3.84`).

## Core Architecture

1. **Immutable Base Codec (`freeze_codec_mode="frozen"`)**:
   - Locks `codec.P_param.thetas = 0` (`requires_grad=False`, exact identity `P = I`) on the fixed Fermat prime-hopping harmonic wave `W_0(x)`.
   - Assigns each expanded node its own scalar `logit_scale_k`, eliminating cross-task coordinate drift (`Δcoords = 0.0`, `0.0` router forgetting).
2. **Per-Node `ConjugatePhaseFingerprint` & Super-Batch `TaskFreePhaseRouter`**:
   - Computes deterministic `D_desc = 192` phase descriptors (`φ_0`, lag-`1/2/4/64` conjugate complex products, UTF-8/structural stats, intrinsic spectral coherence `C_coh`) directly from `W_0(x)`.
   - Calibrates `M_sub = 2` whitened subspace prototypes per node strictly on multi-scale (`128B` & `256B`) sub-windows of that node's train split.
   - Executes all `K` nodes' resonance margin scoring `M_k(x)` in one batched `einsum` / GEMM (`<= 5%` latency overhead).
   - Coherence gate (`C_coh < τ_coh`) actively refuses uniform high-entropy white noise (`< 2%` false spawn). Hysteresis confirmation window (`W_hyst = 3`) prevents single-batch false spawns on lexical perturbations (`Trap 1`).
   - EVERY router & fingerprint buffer is explicitly counted inside `count_total_budget_params()`.
3. **Krein Zero-Jump Fractal Structural Expansion (`50.00M -> 75.00M`, `<= ±0.10%`)**:
   - Base (`Node 0`): `SupernovaModel` (`49.98M`, frozen after `T1`).
   - Up to 5 expanded `FractalStructuralBranch` nodes (`+5.00M` each, 12 orthogonal layers, initialized `down_proj=0, route_R.M=0, bridge_gamma=0`) giving exact **`|ΔE| = 0.0`** at spawn.
   - **Soft Multi-Node Resonance (Stage 7C)**: Composes active Givens angles with soft-resonating frozen prior nodes inside the Lie algebra `so(D)` (`θ_eff = θ_k + Σ_{j<k} tanh(γ_{l,j}) w_j(x) θ_j^{frozen}`), preserving exact `O(D)` orthogonality & analytical reversibility while enabling cross-node positive transfer (`FWT > 0`) on `T6`.
4. **`SuperBatchOODAscentTrainer` (`Arm 2-OOD-Expand`)**:
   - Uses Phase 6 `SuperBatch` fused Triton kernels, strictly decoupled 1-layer `adjoint_sandwich` (`assert grad_fn is None`), M6.2 `ckpt_interval`, and 4096-byte chunked decode so `W = 32,768, BS = 2` training Peak VRAM at full `75M` capacity stays **`<= 5.50 GB`**.

## Scripts

- `scripts/phase7_task_streams.py` — Zero-leakage `T1..T6` loaders (`T5` = pure PCM + 2D raster; `T6` = S2 Domain B with exact 3% 1-hop mappings), Task-Free UTF-8 validity detector, Scenario B blind `128B` interleaved stream, Scenario C Traps (`Trap 1a/1b`, `Trap 2` white noise, 300 ID vs 300 OOD suite), and Stage 7C cross-domain composites.
- `scripts/ood_routing_engines.py` — `ConjugatePhaseFingerprint`, `TaskFreePhaseRouter`, `FractalStructuralBranch`, `OODAdaptiveSupernova`, `SuperBatchOODAscentTrainer`, `LlamaAdaptiveAdapterModel`, and `LlamaBlindOODRouter`.
- `scripts/verify_phase7_math_and_parity.py` — Pre-flight verifier for budget parity (`<= ±0.10%`), spawn `|ΔE| == 0.0`, FP32 analytical reversibility (Hard & Soft), `assert grad_fn is None`, routing latency overhead (`<= 5%`), and 32K BS=2 Peak VRAM (`<= 5.50 GB`).
- `scripts/run_phase7_ood_experiments.py` — Resumable TP=1 runner for Stages 7A, 7B, and 7C with active `<90°C` NVML thermal monitoring.
- `scripts/generate_phase7_ood_report.py` — Aggregates JSON + thermal logs into `master_phase7_ood_results.json`, 6 publication PNGs, `SUPERNOVA_PHASE7_OOD_REPORT.md`, and syncs Section 11.5 to the master `.docx`.

## Mandatory Execution Discipline

- **Single-GPU TP=1 only**: Always run with `CUDA_VISIBLE_DEVICES=0` so `GPU 1` stays completely idle.
- **Thermal limit**: Always run under `DualGPUThermalMonitor` (`warn=78°C, pause=83°C, resume=74°C, abort=88°C`), logging to `results/supernova/thermal_log_phase7_ood.jsonl`.
- **Fair ceiling reporting**: Always gray/badge `Arm 0-Adapter-Oracle` as the Task-ID theoretical ceiling; primary competition is strictly Task-Free (`Arm 2-OOD-Expand` vs `Arm 0-Adapter-Blind` and `Arm 0-EWC`).
- **Pre-flight & Run**:
  ```bash
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/verify_phase7_math_and_parity.py
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7a
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7b
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7c
  .venv/bin/python skills/supernova-ood-routing/scripts/generate_phase7_ood_report.py
  ```
