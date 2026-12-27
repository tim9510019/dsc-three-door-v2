---
name: supernova-arch-parity
description: >-
  Use this skill to instantiate, mathematically verify, and strictly parameter-lock
  (<= +/-0.1%) SUPERNOVA architectures (Arm 1 / Arm 2 pure-blood tokenizer-free
  dual-sector engines) against a modern Llama-grade baseline (Arm 0, 32K BPE)
  in both single-GPU and Dual-GPU Tensor Parallelism (TP=2) modes.
---

# SUPERNOVA Architecture & Strict Parameter Parity

Implements the exact architecture mapping from `SUPERNOVA/通用型ai設計.py` and the 4 Lean 4 verification suites (`CoreMinimalVerification.lean`, `AdvancedMultiHeadAddressing.lean`, `FractalNodeClusterVerification.lean`, `FastButterflyVerification.lean`) with native **Dual-GPU TP=2** support.

## Core Reference

Read [supernova_architecture_spec.md](./references/supernova_architecture_spec.md) for mathematical definitions, parameter-parity tables (10M, 50M Total, 33.6M Backbone-Only), and TP=2 sharding topology.

## Key Scripts

- [supernova_models.py](./scripts/supernova_models.py): `FermatHarmonicCodec` (exact trig de-rotation zero-head decoder + Three-Tier $Z_2$ potential), `ConjugatePhaseMirror` (single-stream `K=V=x`, contiguous V for Blackwell FlashAttention/cuDNN SDPA, hoisted RoPE, Dual-Temp switching), `MetabolicCausalRecurrence` (Theorem 13 $O(1)$ state backed by Blackwell Triton fused 2-level scan), `DynamicButterflyAngleController` (Theorem 10B guard + exact TP=2 `copy_to_tp` gradient adjoint), `FractalCognitiveCluster` (exact Krein conservation, single Cayley solve per cluster, exact `gather_from_tp_reduce_scatter` + `mark_sum_grad`, `phi_max_for_depth(L, 0.96)`, `cached_e_inv` anchor support, `_ReversibleSegmentFn` Exact Reversible Backprop), `SupernovaModel`, `LlamaBaselineTransformer` (Arm 0, Megatron TP=2), and `get_parity_configs()` covering **`10m`, `50m`, and `150m` (`165.7M`)** parity.
- [supernova_patch2_ablation.py](./scripts/supernova_patch2_ablation.py): Parameter-locked tokenizer-free `P=2` byte-patch SUPERNOVA ablation (`Patch2SupernovaModel`).
- [verify_parity_and_math.py](./scripts/verify_parity_and_math.py): Single-GPU math verification + `--verify-tp2` Dual-GPU equivalence check.

## Verification

```bash
.venv/bin/python skills/supernova-arch-parity/scripts/verify_parity_and_math.py --device cuda:0
.venv/bin/torchrun --nproc_per_node=2 --master_port=29501 skills/supernova-arch-parity/scripts/verify_parity_and_math.py --verify-tp2
```

Confirm:
1. All configs (`10m`, `50m`, `33.6m` backbone, `150m`/`165m` total & `132.9m` backbone) lock global parameter parity to `<= +/-0.10%`.
2. Fast trig `decode_logits` matches naive `(B, T, 257, D)` reference to `< 1e-5`.
3. FP64 Krein drift `< 1e-11`, FP64 rewind error `< 1e-12` (including `L=320/640` via `phi_max = 0.96 / L`), strict causality `0.00e+00`, and TP=2 matches single-GPU to `< 1e-4`.
4. Exact Reversible Backprop matches BPTT in TP=2: FP32 `grad_cos=1.000000`, BF16 `grad_cos>=0.9999`.
