# SUPERNOVA Architecture & Parameter Parity Specification

## Three-Arm Decoupled Experimental Design

| Arm | Backbone | I/O Interface | Optimization | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 0** | Decoder-Only Transformer (RoPE, RMSNorm, SwiGLU, Flash SDPA) | 32K ByteLevel BPE + Weight-Tied LM Head | BPTT + AdamW | Modern industry baseline (Megatron TP=2) |
| **Arm 1** | Pure-blood SUPERNOVA (Fermat Hopping + FastButterfly + Cayley + Fractal Cluster) | 0-vocab (0..255 bytes) + 0-head (Trig De-rotation Resonance) | BPTT + AdamW | Isolates geometric architecture contribution |
| **Arm 2** | Same as Arm 1 | Same as Arm 1 | Ascent Sandwich + $O(M)$ Rewind (strictly detached layers) | Evaluates full gradient-free local learning |

## Exact Parameter Parity Tables (<= +/-0.10%)

| Config | `arm0` (Total / Emb / Backbone) | `arm1` / `arm2` Total Parity | `arm1` / `arm2` Backbone-Only |
| :--- | :--- | :--- | :--- |
| **10M** | 9,999,552 (6,144,000 + 3,855,552) | 10,008,865 (+0.093%) | — |
| **50M** | 49,981,952 (16,384,000 + 33,597,952) | 49,966,273 (-0.031%) | 33,602,593 (+0.014%) |

## Dual-GPU TP=2 Sharding Topology

- **Arm 0 (Megatron TP=2)**: `VocabParallelEmbedding` shards 32K -> 16K/GPU with exact `vocab_parallel_cross_entropy`; Attention shards `n_heads` evenly across 2 GPUs; SwiGLU shards `d_ff` evenly with `RowParallelLinear` all-reduce.
- **Arm 1 / Arm 2 (Fractal-Node-Sharded TP=2)**: Each GPU owns `H_local = H / 2 = 4` independent cognitive nodes (zero TP communication inside controllers, convs, mirrors, metabolic recurrences, and butterflies!). Only 1 tiny scalar-per-token Krein invariant `all_reduce` and 1 `all_gather` for the replicated Cayley $R \in O(H)$ connectome occur per layer.

## Exact Trigonometric Zero-Head Decoding Identity

To avoid materializing `(B, T, 257, D)` (137 GB at $T=16\text{K}$), `FermatHarmonicCodec.decode_raw_resonance` applies the exact angle-addition identity:
$$\cos(\alpha + \psi) u_c + \sin(\alpha + \psi) u_s = \cos(\alpha)(u_c \cos\psi + u_s \sin\psi) + \sin(\alpha)(-u_c \sin\psi + u_s \cos\psi)$$
reducing decoding to a single `(B, T, D) @ (D, 257)` GEMM with `< 3e-6` numerical discrepancy vs the naive tensor expansion.
