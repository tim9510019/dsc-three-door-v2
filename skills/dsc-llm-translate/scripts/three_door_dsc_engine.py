#!/usr/bin/env python3
"""Three-Door Dual-Sector Super-Conservation (DSC) Engine for Llama-3.1-8B (4-bit).

Implements Route B (Zero-Distillation Algebraic Translation + Phantom Initialization
+ Ultra-Freezing + Stage 4 Synthetic Haystack Awakening) directly from MLX affine
4-bit safetensors (`mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, group_size=64).

Architecture Topology (3 Doors):
  - Door 1 (P -> C1 Anomaly Quarantine): deadbolted >= 100x calibrated clean median
    at the Visible Sector P entry; 0% distortion on normal text, absorbs extreme spikes.
  - Door 2 (P, C1 -> C2 Causal Memory Write): always ON; compresses tokens evicted
    past the 256-token local sliding window via offline FP32 SVD projections (top 85%
    principal energy) and learnable salience gating into an O(1) Krein Deep Memory Sea C2.
  - Door 3 (C2 -> P Long-Range Readout & Logic Decoder F3): FFN weights redirected 1:1
    using exact J-parity hyperbolic SwiGLU (0.5*u + 0.5*u*tanh(0.5*u)). Readout matrix
    is Phantom-locked at exact 0.0 pre-awakening and unlocked (< 15 MB trainable FP32)
    with Krein hyperbolic boost theta during Stage 4 awakening.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors import safe_open

from c3_cold_archive import C3ColdArchive

try:
    from w4a16_cuda_ops import (
        w4a16_gemv_f16 as _cuda_w4a16_gemv_f16,
        w4a16_gemv_f32 as _cuda_w4a16_gemv_f32,
        w4a16_dequant_f16 as _cuda_w4a16_dequant_f16,
        door3_c2_readout_t1 as _cuda_door3_c2_readout_t1,
    )
    _HAS_W4A16_CUDA = True
except Exception:
    _HAS_W4A16_CUDA = False


# ---------------------------------------------------------------------------
# Hardware & WDDM Spillover Guard
# ---------------------------------------------------------------------------
HARD_VRAM_LIMIT_MB = 8500.0  # Stay safely inside GTX 1080 Ti 11,264 MiB & avoid WSL2 WDDM spill


def vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024.0 * 1024.0)


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# MLX 4-bit Affine Dequantization & Split-Half Packed 4-bit Modules
# ---------------------------------------------------------------------------
def dequantize_mlx_u32_to_fp32(
    w_u32_np: np.ndarray,
    scales_np: np.ndarray,
    biases_np: np.ndarray,
    group_size: int = 64,
) -> torch.Tensor:
    """Unpack MLX affine 4-bit uint32 weights (little-endian nibbles) to FP32 tensor.

    MLX stores 8 consecutive 4-bit weights per uint32: nibble 0 in bits 0..3,
    nibble 1 in bits 4..7, ..., nibble 7 in bits 28..31. Viewed as uint8 on
    little-endian hosts, byte b holds nibble (2b) in low bits and (2b+1) in high bits.
    """
    out_f, packed_in = w_u32_np.shape
    in_f = packed_in * 8
    u8 = np.ascontiguousarray(w_u32_np).view(np.uint8)  # (out_f, in_f // 2)
    lo = (u8 & 0x0F).astype(np.float32)
    hi = ((u8 >> 4) & 0x0F).astype(np.float32)
    u4 = np.stack([lo, hi], axis=-1).reshape(out_f, in_f // group_size, group_size)
    sc = scales_np.astype(np.float32)[..., None]
    bi = biases_np.astype(np.float32)[..., None]
    w_fp32 = (u4 * sc + bi).reshape(out_f, in_f)
    return torch.from_numpy(np.ascontiguousarray(w_fp32))


def quantize_fp32_to_split_w4(
    w_fp32: torch.Tensor, group_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an FP32 2D weight matrix (out_f, in_f) into split-half 4-bit affine form.

    Split-half packing stores group[:half_g] in low nibbles and group[half_g:] in high
    nibbles so GPU forward dequantization avoids expensive interleave concatenation.
    """
    out_f, in_f = w_fp32.shape
    assert in_f % group_size == 0, f"in_f={in_f} must be divisible by group_size={group_size}"
    num_g = in_f // group_size
    half_g = group_size // 2

    wg = w_fp32.detach().to(torch.float32).reshape(out_f, num_g, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-8)
    biases = w_min
    q = torch.round((wg - biases) / scales).clamp(0, 15).to(torch.uint8)
    lo = q[:, :, :half_g]
    hi = q[:, :, half_g:]
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)  # (out_f, num_g, half_g) uint8
    return (
        packed.contiguous(),
        scales.squeeze(-1).to(torch.float16).contiguous(),
        biases.squeeze(-1).to(torch.float16).contiguous(),
    )


def repack_mlx_u32_to_split_w4(
    w_u32_np: np.ndarray, group_size: int = 64
) -> torch.Tensor:
    """Losslessly bit-repack MLX interleaved uint32 weights into split-half uint8 without float math."""
    out_f, packed_in = w_u32_np.shape
    in_f = packed_in * 8
    num_g = in_f // group_size
    half_g = group_size // 2
    u8 = np.ascontiguousarray(w_u32_np).view(np.uint8).reshape(out_f, num_g, half_g)
    u4 = np.empty((out_f, num_g, group_size), dtype=np.uint8)
    u4[:, :, 0::2] = u8 & 0x0F
    u4[:, :, 1::2] = (u8 >> 4) & 0x0F
    packed = (u4[:, :, :half_g] & 0x0F) | ((u4[:, :, half_g:] & 0x0F) << 4)
    return torch.from_numpy(np.ascontiguousarray(packed))


def _dequantize_split_w4(
    qw: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    sc = scales.to(dtype).unsqueeze(-1)
    bi = biases.to(dtype).unsqueeze(-1)
    lo = (qw & 0x0F).to(dtype) * sc + bi
    hi = (qw >> 4).to(dtype) * sc + bi
    return torch.cat([lo, hi], dim=-1).reshape(out_features, in_features)


class _QuantLinearW4Fn(torch.autograd.Function):
    """Memory-safe 4-bit Linear autograd: saves ONLY persistent 4-bit buffers for backward
    and row-chunks oversized projections (e.g. 128K lm_head) to avoid >2 GB scratch spikes."""

    CHUNK_OUT = 16384

    @staticmethod
    def forward(ctx, x, qw, scales, biases, out_features: int, in_features: int):
        ctx.save_for_backward(qw, scales, biases)
        ctx.out_features = out_features
        ctx.in_features = in_features
        if out_features <= _QuantLinearW4Fn.CHUNK_OUT:
            w = _dequantize_split_w4(qw, scales, biases, out_features, in_features, x.dtype)
            return F.linear(x, w)
        outs = []
        for s in range(0, out_features, _QuantLinearW4Fn.CHUNK_OUT):
            e = min(out_features, s + _QuantLinearW4Fn.CHUNK_OUT)
            w_c = _dequantize_split_w4(qw[s:e], scales[s:e], biases[s:e], e - s, in_features, x.dtype)
            outs.append(F.linear(x, w_c))
        return torch.cat(outs, dim=-1)

    @staticmethod
    def backward(ctx, grad_output):
        qw, scales, biases = ctx.saved_tensors
        out_f, in_f = ctx.out_features, ctx.in_features
        if out_f <= _QuantLinearW4Fn.CHUNK_OUT:
            w = _dequantize_split_w4(qw, scales, biases, out_f, in_f, grad_output.dtype)
            grad_x = torch.matmul(grad_output, w)
        else:
            grad_x = torch.zeros(
                (*grad_output.shape[:-1], in_f), device=grad_output.device, dtype=grad_output.dtype
            )
            for s in range(0, out_f, _QuantLinearW4Fn.CHUNK_OUT):
                e = min(out_f, s + _QuantLinearW4Fn.CHUNK_OUT)
                w_c = _dequantize_split_w4(qw[s:e], scales[s:e], biases[s:e], e - s, in_f, grad_output.dtype)
                grad_x = grad_x + torch.matmul(grad_output[..., s:e], w_c)
        return grad_x, None, None, None, None, None


class QuantLinearW4Affine(nn.Module):
    """Frozen 4-bit group-wise affine quantized Linear layer with fast GPU unpack."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 64):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = in_features // group_size
        self.half_g = group_size // 2
        self.use_cuda_gemv: bool = False

        self.register_buffer(
            "qweight",
            torch.zeros(out_features, self.num_groups, self.half_g, dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones(out_features, self.num_groups, dtype=torch.float16),
        )
        self.register_buffer(
            "biases",
            torch.zeros(out_features, self.num_groups, dtype=torch.float16),
        )
        self.register_buffer("absorbed_col_scale", None)

    def set_absorbed_col_scale(self, gamma: torch.Tensor) -> None:
        """Fold RMSNorm gamma losslessly into input scaling without 4-bit double quantization."""
        self.register_buffer(
            "absorbed_col_scale",
            gamma.detach().to(dtype=torch.float32, device=self.qweight.device).contiguous(),
        )

    @classmethod
    def from_fp32(cls, w_fp32: torch.Tensor, group_size: int = 64) -> "QuantLinearW4Affine":
        out_f, in_f = w_fp32.shape
        mod = cls(in_f, out_f, group_size=group_size)
        q, sc, bi = quantize_fp32_to_split_w4(w_fp32, group_size=group_size)
        mod.qweight.copy_(q)
        mod.scales.copy_(sc)
        mod.biases.copy_(bi)
        return mod

    def dequantize(self, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return _dequantize_split_w4(
            self.qweight, self.scales, self.biases, self.out_features, self.in_features, dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not torch.is_grad_enabled()) and self.use_cuda_gemv and _HAS_W4A16_CUDA and x.is_cuda and (self.in_features % 64 == 0):
            if x.numel() == self.in_features:
                if x.dtype == torch.float16:
                    return _cuda_w4a16_gemv_f16(x, self.qweight, self.scales, self.biases, self.absorbed_col_scale)
                if x.dtype == torch.float32:
                    return _cuda_w4a16_gemv_f32(x, self.qweight, self.scales, self.biases, self.absorbed_col_scale)
            elif x.dtype == torch.float16:
                if self.absorbed_col_scale is not None:
                    x = (x.float() * self.absorbed_col_scale).to(x.dtype)
                if self.out_features <= _QuantLinearW4Fn.CHUNK_OUT:
                    return F.linear(x, _cuda_w4a16_dequant_f16(self.qweight, self.scales, self.biases))
                outs = []
                for s in range(0, self.out_features, _QuantLinearW4Fn.CHUNK_OUT):
                    e = min(self.out_features, s + _QuantLinearW4Fn.CHUNK_OUT)
                    w_c = _cuda_w4a16_dequant_f16(self.qweight[s:e], self.scales[s:e], self.biases[s:e])
                    outs.append(F.linear(x, w_c))
                return torch.cat(outs, dim=-1)

        if self.absorbed_col_scale is not None:
            x = (x.float() * self.absorbed_col_scale).to(x.dtype)
        return _QuantLinearW4Fn.apply(
            x, self.qweight, self.scales, self.biases, self.out_features, self.in_features
        )


class QuantEmbeddingW4Affine(nn.Module):
    """Frozen 4-bit group-wise affine Embedding layer with slice dequantization."""

    def __init__(self, num_embeddings: int, embedding_dim: int, group_size: int = 64):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.group_size = group_size
        self.num_groups = embedding_dim // group_size
        self.half_g = group_size // 2

        self.register_buffer(
            "qweight",
            torch.zeros(num_embeddings, self.num_groups, self.half_g, dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones(num_embeddings, self.num_groups, dtype=torch.float16),
        )
        self.register_buffer(
            "biases",
            torch.zeros(num_embeddings, self.num_groups, dtype=torch.float16),
        )

    @classmethod
    def from_fp32(cls, w_fp32: torch.Tensor, group_size: int = 64) -> "QuantEmbeddingW4Affine":
        v, d = w_fp32.shape
        mod = cls(v, d, group_size=group_size)
        q, sc, bi = quantize_fp32_to_split_w4(w_fp32, group_size=group_size)
        mod.qweight.copy_(q)
        mod.scales.copy_(sc)
        mod.biases.copy_(bi)
        return mod

    def forward(self, input_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        qw = self.qweight[input_ids]
        sc = self.scales[input_ids].to(dtype).unsqueeze(-1)
        bi = self.biases[input_ids].to(dtype).unsqueeze(-1)
        lo = (qw & 0x0F).to(dtype) * sc + bi
        hi = (qw >> 4).to(dtype) * sc + bi
        return torch.cat([lo, hi], dim=-1).reshape(*input_ids.shape, self.embedding_dim)


# ---------------------------------------------------------------------------
# Llama-3.1 RoPE Scaling
# ---------------------------------------------------------------------------
def build_llama31_rope_inv_freq(cfg: dict, device: torch.device) -> torch.Tensor:
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    base = float(cfg.get("rope_theta", 500000.0))
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))

    rs = cfg.get("rope_scaling") or {}
    if rs.get("rope_type") == "llama3":
        factor = float(rs["factor"])
        low_freq_factor = float(rs["low_freq_factor"])
        high_freq_factor = float(rs["high_freq_factor"])
        old_ctx = float(rs["original_max_position_embeddings"])
        low_wavelen = old_ctx / low_freq_factor
        high_wavelen = old_ctx / high_freq_factor

        wavelen = 2.0 * math.pi / inv_freq
        inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed_inv_freq = (1.0 - smooth_factor) * (inv_freq_llama / factor) + smooth_factor * inv_freq_llama
        is_medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        inv_freq = torch.where(is_medium, smoothed_inv_freq, inv_freq_llama)
    return inv_freq


def compute_rope_cos_sin(
    inv_freq: torch.Tensor, pos_start: int, seq_len: int, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(pos_start, pos_start + seq_len, device=inv_freq.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: (B, H, T, D), cos/sin: (T, D)
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * c) + (rotate_half(q) * s)
    k_embed = (k * c) + (rotate_half(k) * s)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d).reshape(b, n_kv * n_rep, t, d)


def rms_norm_param_free(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Zero-parameter RMS normalization at Visible Sector P entry."""
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def j_parity_hyperbolic_silu(u: torch.Tensor) -> torch.Tensor:
    """Exact J-parity decomposition of SiLU: 0.5*u + 0.5*u*tanh(u/2) directly in activation dtype."""
    return 0.5 * u + 0.5 * u * torch.tanh(0.5 * u)


# ---------------------------------------------------------------------------
# Stage 1 CPU/RAM SVD Helper (Top-K Keeping >=85% Spectral Energy)
# ---------------------------------------------------------------------------
def compute_svd_memory_basis(
    w_fp32: torch.Tensor, energy_keep: float = 0.85, max_rank: int = 128
) -> Tuple[torch.Tensor, int, float]:
    """Compute right-singular memory basis via randomized SVD keeping >= energy_keep variance."""
    out_f, in_f = w_fp32.shape
    # Perform fast SVD on CPU in FP32
    q_dim = min(max_rank, min(out_f, in_f))
    if min(out_f, in_f) <= 512:
        _, S, Vh = torch.linalg.svd(w_fp32, full_matrices=False)
    else:
        # Randomized SVD for fast 4096-dim CPU decomposition
        torch.manual_seed(42)
        omega = torch.randn(in_f, q_dim + 16, dtype=torch.float32)
        y = w_fp32 @ omega
        q, _ = torch.linalg.qr(y, mode="reduced")
        b = q.t() @ w_fp32
        _, S, Vh = torch.linalg.svd(b, full_matrices=False)
    e = S.pow(2)
    total_e = e.sum().clamp(min=1e-12)
    cum = torch.cumsum(e, dim=0) / total_e
    idx = int((cum >= energy_keep).nonzero(as_tuple=False)[0].item()) + 1 if (cum >= energy_keep).any() else len(S)
    rank = max(1, min(idx, max_rank))
    captured_ratio = float(cum[rank - 1].item())
    # Return orthogonal key compression basis (in_f, rank)
    basis = Vh[:rank, :].t().contiguous()
    return basis, rank, captured_ratio


# ---------------------------------------------------------------------------
# Config Dataclass & Layer Definitions
# ---------------------------------------------------------------------------
@dataclass
class ThreeDoorConfig:
    window_size: int = 256
    sink_size: int = 0
    svd_energy_keep: float = 0.85
    c2_svd_rank: int = 128
    c2_slots: int = 128
    c2_span_k: int = 24
    c2_dedup: bool = True
    c2_dedup_thresh: float = 0.80
    c2_dedup_penalty: float = 25.0
    door2_imp_weight: float = 0.0
    door2_mode: str = "legacy"  # "legacy" | "ssb_holo" | "v2_elastic"
    door2_holo_dim: int = 32
    door2_holo_weight: float = 0.6
    door2_ssb_vis_ratio: float = 0.50
    door2_strict_dedup_thresh: float = 0.80
    door2_strict_dedup_penalty: float = 25.0
    door2_holo_dedup_thresh: float = 0.92
    door2_holo_dedup_penalty: float = 10.0
    c2_exact_cap: int = 8192
    door2_adaptive_ssb: bool = True
    door2_per_head_weight: float = 0.50
    door2_val_protect: bool = True
    enable_c3_archive: bool = True
    c3_recall_slots: int = 256
    c3_recall_max_chunk: int = 128
    door3_rank: int = 8
    door3_exact_passthrough: bool = False
    door1_sigma_mult: float = 100.0
    door1_mode: str = "cayley_xi"  # "hard_clamp" | "cayley_xi" (Module XI compact closure + T-duality)
    layer_outlier_clamp_kappa: float = 0.0  # Keep 0.0 so LLM residual outlier channels stay untouched
    rms_eps: float = 1e-5
    group_size: int = 64
    compute_dtype: torch.dtype = torch.float16
    c2_decay: float = 1.0  # Exact Krein lossless conservation across 128K context
    use_cuda_gemv: bool = True


class StandardLlama4BitLayer(nn.Module):
    """Baseline Standard Llama-3.1-8B 4-bit Decoder Layer with explicit KV-cache."""

    def __init__(self, cfg: dict, group_size: int = 64):
        super().__init__()
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = h // self.num_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-5))

        self.q_proj = QuantLinearW4Affine(h, self.num_heads * self.head_dim, group_size)
        self.k_proj = QuantLinearW4Affine(h, self.num_kv_heads * self.head_dim, group_size)
        self.v_proj = QuantLinearW4Affine(h, self.num_kv_heads * self.head_dim, group_size)
        self.o_proj = QuantLinearW4Affine(self.num_heads * self.head_dim, h, group_size)

        self.gate_proj = QuantLinearW4Affine(h, inter, group_size)
        self.up_proj = QuantLinearW4Affine(h, inter, group_size)
        self.down_proj = QuantLinearW4Affine(inter, h, group_size)

        self.register_buffer("input_layernorm", torch.ones(h, dtype=torch.float32))
        self.register_buffer("post_attention_layernorm", torch.ones(h, dtype=torch.float32))

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return (y * w.to(x32.dtype)).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, t, h = x.shape
        normed = self._rms(x, self.input_layernorm)
        q = self.q_proj(normed).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None and kv_cache[0].numel() > 0:
            k_all = torch.cat([kv_cache[0], k], dim=2)
            v_all = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_all, v_all = k, v

        k_rep = repeat_kv(k_all, self.n_rep)
        v_rep = repeat_kv(v_all, self.n_rep)

        if t == 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        else:
            t_kv = k_rep.shape[2]
            if t_kv == t:
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
            else:
                past_len = t_kv - t
                mask = torch.ones((t, t_kv), dtype=torch.bool, device=x.device).tril(diagonal=past_len)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, h)
        x = x + self.o_proj(attn_out)

        mlp_in = self._rms(x, self.post_attention_layernorm)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in))
        x = x + mlp_out
        return x, (k_all, v_all)


class ThreeDoorDSC4BitLayer(nn.Module):
    """Three-Door Dual-Sector 4-bit Decoder Layer (Route B).

    - Visible Sector P: parameter-free RMSNorm + weight-folded 256-window GQA + F3 (J-SwiGLU).
    - Door 2 (P, C1 -> C2): O(1) deep memory sea C2 updated on evicted tokens via SVD M_write.
    - Door 3 (C2 -> P): Phantom-locked (exact 0.0 pre-awakening) trainable readout + Krein boost.
    """

    def __init__(self, cfg: dict, tcfg: ThreeDoorConfig, layer_idx: int = 0):
        super().__init__()
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = h // self.num_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.tcfg = tcfg
        self.layer_idx = layer_idx
        self.use_cuda_gemv: bool = tcfg.use_cuda_gemv

        # Stage 1: Weight-folded frozen 4-bit backbone (NO learnable RMSNorm)
        self.q_proj = QuantLinearW4Affine(h, self.num_heads * self.head_dim, tcfg.group_size)
        self.k_proj = QuantLinearW4Affine(h, self.num_kv_heads * self.head_dim, tcfg.group_size)
        self.v_proj = QuantLinearW4Affine(h, self.num_kv_heads * self.head_dim, tcfg.group_size)
        self.o_proj = QuantLinearW4Affine(self.num_heads * self.head_dim, h, tcfg.group_size)

        # Door 3 F3 Global Logic Decoder (redirected FFN)
        self.f3_gate = QuantLinearW4Affine(h, inter, tcfg.group_size)
        self.f3_up = QuantLinearW4Affine(h, inter, tcfg.group_size)
        self.f3_down = QuantLinearW4Affine(inter, h, tcfg.group_size)

        # Stage 1 SVD M_write spectral stats (metadata) + orthogonal projection for C2 write
        self.register_buffer("m_write_k", torch.eye(self.head_dim, dtype=torch.float32))
        # Module XII Holographic orthogonal projection H: (2*D, holo_dim) over dual sector [k_svd, v]
        g_holo = torch.Generator().manual_seed(20261202 + layer_idx * 97)
        h_rand = torch.randn(2 * self.head_dim, tcfg.door2_holo_dim, generator=g_holo, dtype=torch.float32)
        h_q, _ = torch.linalg.qr(h_rand, mode="reduced")
        self.register_buffer("holo_H", h_q.contiguous())
        self.svd_rank_k: int = self.head_dim
        self.svd_energy_k: float = 1.0

        # Stage 3 Ultra-Freezing: ONLY tiny FP32 parameters unlocked (< 15 MB across 32 layers)
        # Trainable params per layer (with door3_rank=8):
        #   door3_alpha:   (32,)       -> 32 floats    (Phantom-locked exact 0.0)
        #   door3_gate_w:  (32, 128)   -> 4096 floats  (Query-conditioned retrieval gate)
        #   door3_gate_b:  (32,)       -> 32 floats    (init +1.0)
        #   door3_read_A:  (32, 128, 8)-> 32768 floats
        #   door3_read_B:  (32, 8, 128)-> 32768 floats (Phantom-locked exact 0.0)
        #   krein_theta:   (32,)       -> 32 floats    (0.0 -> boost exp(theta))
        #   door2_sal_dk:  (8, 128, 8) -> 8192 floats  (Head-space Door 2 K_unit salience)
        #   door2_sal_dv:  (8, 128, 8) -> 8192 floats  (Head-space Door 2 V salience)
        #   door2_sal_up:  (8, 8)      -> 64 floats    (init 0.0 -> Step-0 pure SVD novelty)
        #   door2_sal_b:   (8,)        -> 8 floats
        # Total = 86,184 floats/layer * 32 layers = 2,757,888 floats = 10.52 MiB FP32!
        r = tcfg.door3_rank
        self.door3_alpha = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.door3_gate_w = nn.Parameter(torch.zeros(self.num_heads, self.head_dim, dtype=torch.float32))
        self.door3_gate_b = nn.Parameter(torch.full((self.num_heads,), 3.0, dtype=torch.float32))
        a_init = torch.randn(self.num_heads, self.head_dim, r, dtype=torch.float32) / math.sqrt(self.head_dim)
        self.door3_read_A = nn.Parameter(a_init)
        self.door3_read_B = nn.Parameter(torch.zeros(self.num_heads, r, self.head_dim, dtype=torch.float32))
        self.krein_theta = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.door2_sal_dk = nn.Parameter(
            torch.randn(self.num_kv_heads, self.head_dim, r, dtype=torch.float32) / math.sqrt(self.head_dim)
        )
        self.door2_sal_dv = nn.Parameter(
            torch.randn(self.num_kv_heads, self.head_dim, r, dtype=torch.float32) / math.sqrt(self.head_dim)
        )
        self.door2_sal_up = nn.Parameter(torch.zeros(self.num_kv_heads, r, dtype=torch.float32))
        self.door2_sal_b = nn.Parameter(torch.zeros(self.num_kv_heads, dtype=torch.float32))

    def trainable_byte_count(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters() if p.requires_grad)

    def _score_door2_salience(self, k_unit: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Head-space Door 2 salience MLP on (k_unit, v): (B, n_kv, N, D) -> (B, n_kv, N)."""
        h_low = F.silu(
            torch.matmul(k_unit.float(), self.door2_sal_dk.unsqueeze(0))
            + torch.matmul(v.float(), self.door2_sal_dv.unsqueeze(0))
        )
        sal = (h_low * self.door2_sal_up.view(1, self.num_kv_heads, 1, -1)).sum(dim=-1)
        return sal + self.door2_sal_b.view(1, self.num_kv_heads, 1)

    def _causal_span_pool(
        self, cur: torch.Tensor, prev_tail: Optional[torch.Tensor], span_k: int, include_avg_relu: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal left-padded pooling over [prev_tail, cur], returning (score, next_tail)."""
        n_ev = cur.shape[-1]
        cat = torch.cat([prev_tail, cur], dim=-1) if prev_tail is not None else cur
        pad_len = span_k - 1
        span_max = F.max_pool1d(F.pad(cat, (pad_len, 0), value=-1e4), kernel_size=span_k, stride=1)[..., -n_ev:]
        if include_avg_relu:
            pos_cur = F.relu(cat)
            span_sum = F.avg_pool1d(F.pad(pos_cur, (pad_len, 0), value=0.0), kernel_size=span_k, stride=1)[..., -n_ev:]
            out = 0.25 * cur + 0.50 * span_max + 2.0 * span_sum
        else:
            out = span_max
        next_tail = cat[..., -(span_k - 1):].detach()
        return out, next_tail

    def _door2_evict_into_c2(
        self,
        k_evict: torch.Tensor,
        kp_evict: torch.Tensor,
        v_evict: torch.Tensor,
        pos_evict: torch.Tensor,
        st: Dict[str, Optional[torch.Tensor]],
        imp_evict: Optional[torch.Tensor] = None,
    ) -> None:
        """Door 2 (always ON): compress evicted tokens into O(1) Top-S anti-duplicate C2 bank."""
        sink_n = self.tcfg.sink_size
        if sink_n > 0:
            keep_ev = pos_evict >= sink_n
            if not keep_ev.any():
                return
            if not keep_ev.all():
                k_evict = k_evict[:, :, keep_ev, :]
                kp_evict = kp_evict[:, :, keep_ev, :]
                v_evict = v_evict[:, :, keep_ev, :]
                pos_evict = pos_evict[keep_ev]
                if imp_evict is not None:
                    imp_evict = imp_evict[:, :, keep_ev]

        b, n_kv, n_ev, d = kp_evict.shape
        if n_ev == 0:
            return
        d2_mode = getattr(self.tcfg, "door2_mode", "legacy")
        if d2_mode == "ssb_holo":
            self._door2_evict_ssb_holo(k_evict, kp_evict, v_evict, pos_evict, st, imp_evict)
            return
        if d2_mode == "v2_elastic":
            self._door2_evict_v2_elastic(k_evict, kp_evict, v_evict, pos_evict, st, imp_evict)
            return

        # 1. Position-invariant Krein novelty score in top-85% SVD subspace (exclude BOS sink pos==0)
        k_svd = torch.matmul(kp_evict.float(), self.m_write_k.to(torch.float32))
        k_unit = F.normalize(k_svd, dim=-1, eps=1e-6)
        sal_evict = self._score_door2_salience(k_unit.detach(), v_evict.detach())

        non_bos = pos_evict > 0
        k_stat = k_svd[:, :, non_bos, :] if non_bos.any() else k_svd
        v_stat = v_evict.float()[:, :, non_bos, :] if non_bos.any() else v_evict.float()
        k_ema = st["k_ema"]
        v_ema = st["v_ema"]
        if k_ema is None:
            k_ema = k_stat.mean(dim=2, keepdim=True)
            v_ema = v_stat.mean(dim=2, keepdim=True)
        else:
            k_ema = 0.95 * k_ema + 0.05 * k_stat.mean(dim=2, keepdim=True)
            v_ema = 0.95 * v_ema + 0.05 * v_stat.mean(dim=2, keepdim=True)
        st["k_ema"] = k_ema.detach()
        st["v_ema"] = v_ema.detach()

        k_nov = (k_svd - k_ema).norm(dim=-1)
        v_nov = (v_evict.float() - v_ema).norm(dim=-1)
        kn_s = k_nov[:, :, non_bos] if non_bos.any() else k_nov
        vn_s = v_nov[:, :, non_bos] if non_bos.any() else v_nov
        if st["k_nov_mean"] is None:
            st["k_nov_mean"] = kn_s.mean(dim=-1, keepdim=True).detach()
            st["k_nov_var"] = kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            st["v_nov_mean"] = vn_s.mean(dim=-1, keepdim=True).detach()
            st["v_nov_var"] = vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
        elif kn_s.shape[2] >= 16:
            st["k_nov_mean"] = (0.9 * st["k_nov_mean"] + 0.1 * kn_s.mean(dim=-1, keepdim=True)).detach()
            st["k_nov_var"] = (0.9 * st["k_nov_var"] + 0.1 * kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            st["v_nov_mean"] = (0.9 * st["v_nov_mean"] + 0.1 * vn_s.mean(dim=-1, keepdim=True)).detach()
            st["v_nov_var"] = (0.9 * st["v_nov_var"] + 0.1 * vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()

        k_z = (k_nov - st["k_nov_mean"]) / torch.sqrt(st["k_nov_var"] + 1e-5)
        v_z = (v_nov - st["v_nov_mean"]) / torch.sqrt(st["v_nov_var"] + 1e-5)
        raw_tok = (k_z + v_z).mean(dim=1, keepdim=True)  # (B, 1, n_ev)

        # Anti-duplicate semantic novelty vs already-stored C2 keys (prevents filler clones!)
        if self.tcfg.c2_dedup and st["c2_ku"] is not None:
            sim = torch.matmul(k_unit.half(), st["c2_ku"].transpose(-2, -1)).float()
            max_sim = sim.amax(dim=-1).mean(dim=1, keepdim=True)
            dup_penalty = F.relu(max_sim - self.tcfg.c2_dedup_thresh) * self.tcfg.c2_dedup_penalty
            raw_tok = raw_tok - dup_penalty

        # Zero-training per-KV-head Heavy-Hitter local attention importance
        if self.tcfg.door2_imp_weight > 0.0 and imp_evict is not None:
            log_imp = torch.log1p(imp_evict.float().clamp(min=0.0))
            if st["imp_mean"] is None:
                st["imp_mean"] = log_imp.mean(dim=-1, keepdim=True).detach()
                st["imp_var"] = log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            elif log_imp.shape[2] >= 16:
                st["imp_mean"] = (0.9 * st["imp_mean"] + 0.1 * log_imp.mean(dim=-1, keepdim=True)).detach()
                st["imp_var"] = (0.9 * st["imp_var"] + 0.1 * log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            imp_z = (log_imp - st["imp_mean"]) / torch.sqrt(st["imp_var"] + 1e-5)
            raw_tok = raw_tok.expand(-1, n_kv, -1) + self.tcfg.door2_imp_weight * imp_z

        # 2. Causal span propagation (locks full sentence & passcode span coherently into C2!)
        tok_score, raw_tail_next = self._causal_span_pool(
            raw_tok, st["raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True
        )
        st["raw_tail"] = raw_tail_next

        sal_span, sal_tail_next = self._causal_span_pool(
            sal_evict, st["sal_tail"], 16, include_avg_relu=False
        )
        st["sal_tail"] = sal_tail_next

        # Pin BOS sink in C2 ONLY if sink_size==0 (when sink_size>0, sinks stay in Visible Sector P)
        if sink_n == 0:
            bos_boost = (pos_evict == 0).float().view(1, 1, n_ev) * 1e4
            score = tok_score.expand(-1, n_kv, -1) + 0.5 * torch.tanh(sal_span) + bos_boost
        else:
            score = tok_score.expand(-1, n_kv, -1) + 0.5 * torch.tanh(sal_span)

        pos_ev_mat = pos_evict.to(torch.int32).view(1, 1, n_ev).expand(b, n_kv, n_ev)

        # Fast T=1 steady-state eviction: when C2 bank is full, only clone+replace min slot if score > min_sc
        ku_half = k_unit.half()
        if (
            (not torch.is_grad_enabled())
            and n_ev == 1
            and st["c2_k"] is not None
            and st["c2_k"].shape[2] == self.tcfg.c2_slots
        ):
            min_sc, min_idx = st["c2_sc"].min(dim=2, keepdim=True)
            better = score > min_sc
            if bool(better.any().item()):
                c2_k_n = st["c2_k"].clone()
                c2_v_n = st["c2_v"].clone()
                c2_sc_n = st["c2_sc"].clone()
                c2_sal_n = st["c2_sal"].clone()
                c2_ku_n = st["c2_ku"].clone()
                c2_pos_n = st["c2_pos"].clone() if st["c2_pos"] is not None else None
                for bi_idx in range(b):
                    for kv_idx in range(n_kv):
                        if better[bi_idx, kv_idx, 0]:
                            sl = int(min_idx[bi_idx, kv_idx, 0].item())
                            c2_k_n[bi_idx, kv_idx, sl] = k_evict[bi_idx, kv_idx, 0].detach()
                            c2_v_n[bi_idx, kv_idx, sl] = v_evict[bi_idx, kv_idx, 0].detach()
                            c2_sc_n[bi_idx, kv_idx, sl] = score[bi_idx, kv_idx, 0].detach()
                            c2_sal_n[bi_idx, kv_idx, sl] = sal_evict[bi_idx, kv_idx, 0].detach()
                            c2_ku_n[bi_idx, kv_idx, sl] = ku_half[bi_idx, kv_idx, 0].detach()
                            if c2_pos_n is not None:
                                c2_pos_n[bi_idx, kv_idx, sl] = pos_ev_mat[bi_idx, kv_idx, 0].detach()
                st["c2_k"], st["c2_v"], st["c2_sc"] = c2_k_n, c2_v_n, c2_sc_n
                st["c2_sal"], st["c2_ku"], st["c2_pos"] = c2_sal_n, c2_ku_n, c2_pos_n
            return

        # 3. Merge into fixed-capacity O(1) Top-S C2 bank
        if st["c2_k"] is None:
            cand_k, cand_v, cand_sc, cand_sal, cand_ku, cand_pos = (
                k_evict, v_evict, score, sal_evict, ku_half, pos_ev_mat
            )
        else:
            cand_k = torch.cat([st["c2_k"], k_evict], dim=2)
            cand_v = torch.cat([st["c2_v"], v_evict], dim=2)
            cand_sc = torch.cat([st["c2_sc"], score], dim=2)
            cand_sal = torch.cat([st["c2_sal"], sal_evict], dim=2)
            cand_ku = torch.cat([st["c2_ku"], ku_half], dim=2)
            cand_pos = torch.cat([st["c2_pos"], pos_ev_mat], dim=2)

        k_keep = min(self.tcfg.c2_slots, cand_sc.shape[2])
        top_sc, top_idx = torch.topk(cand_sc, k=k_keep, dim=2)
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        st["c2_k"] = torch.gather(cand_k, 2, idx_d).detach()
        st["c2_v"] = torch.gather(cand_v, 2, idx_d).detach()
        st["c2_sc"] = top_sc.detach()
        st["c2_sal"] = torch.gather(cand_sal, 2, top_idx).detach()
        st["c2_ku"] = torch.gather(cand_ku, 2, idx_d).detach()
        st["c2_pos"] = torch.gather(cand_pos, 2, top_idx).detach()

    @staticmethod
    def _merge_ssb_vacuum(
        vac: Optional[Dict[str, torch.Tensor]],
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        new_sc: torch.Tensor,
        new_sal: torch.Tensor,
        new_ku: torch.Tensor,
        new_syn_u: torch.Tensor,
        new_pos: torch.Tensor,
        cap: int,
        new_alt_sc: Optional[torch.Tensor] = None,
        return_evicted: bool = False,
    ):
        """Merge candidate entries into a fixed-capacity vacuum basin keeping Top-cap."""
        if vac is None:
            ck, cv, csc, csal, cku, csyn, cpos = (
                new_k, new_v, new_sc, new_sal, new_ku, new_syn_u, new_pos
            )
            calt = new_alt_sc
        else:
            ck = torch.cat([vac["k"], new_k], dim=2)
            cv = torch.cat([vac["v"], new_v], dim=2)
            csc = torch.cat([vac["sc"], new_sc], dim=2)
            csal = torch.cat([vac["sal"], new_sal], dim=2)
            cku = torch.cat([vac["ku"], new_ku], dim=2)
            csyn = torch.cat([vac["syn_u"], new_syn_u], dim=2)
            cpos = torch.cat([vac["pos"], new_pos], dim=2)
            if new_alt_sc is not None:
                old_alt = vac["sc_m"] if ("sc_m" in vac and vac["sc_m"] is not None) else vac["sc"]
                calt = torch.cat([old_alt, new_alt_sc], dim=2)
            else:
                calt = None

        n_tot = csc.shape[2]
        k_keep = min(cap, n_tot)
        if return_evicted:
            sorted_sc, sorted_idx = torch.sort(csc, dim=2, descending=True)
            top_sc = sorted_sc[:, :, :k_keep]
            top_idx = sorted_idx[:, :, :k_keep]
            evict_idx = sorted_idx[:, :, k_keep:] if n_tot > k_keep else None
        else:
            top_sc, top_idx = torch.topk(csc, k=k_keep, dim=2)
            evict_idx = None

        d = ck.shape[-1]
        hd = csyn.shape[-1]
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_h = top_idx.unsqueeze(-1).expand(-1, -1, -1, hd)
        kept: Dict[str, torch.Tensor] = {
            "k": torch.gather(ck, 2, idx_d).detach(),
            "v": torch.gather(cv, 2, idx_d).detach(),
            "sc": top_sc.detach(),
            "sal": torch.gather(csal, 2, top_idx).detach(),
            "ku": torch.gather(cku, 2, idx_d).detach(),
            "syn_u": torch.gather(csyn, 2, idx_h).detach(),
            "pos": torch.gather(cpos, 2, top_idx).detach(),
        }
        if calt is not None:
            kept["sc_m"] = torch.gather(calt, 2, top_idx).detach()

        if not return_evicted:
            return kept

        if evict_idx is None:
            return kept, None

        ev_idx_d = evict_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        ev_idx_h = evict_idx.unsqueeze(-1).expand(-1, -1, -1, hd)
        ev_sc = (
            torch.gather(calt, 2, evict_idx).detach()
            if calt is not None
            else sorted_sc[:, :, k_keep:].detach()
        )
        evicted: Dict[str, torch.Tensor] = {
            "k": torch.gather(ck, 2, ev_idx_d).detach(),
            "v": torch.gather(cv, 2, ev_idx_d).detach(),
            "sc": ev_sc,
            "sal": torch.gather(csal, 2, evict_idx).detach(),
            "ku": torch.gather(cku, 2, ev_idx_d).detach(),
            "syn_u": torch.gather(csyn, 2, ev_idx_h).detach(),
            "pos": torch.gather(cpos, 2, evict_idx).detach(),
        }
        return kept, evicted

    def _door2_evict_ssb_holo(
        self,
        k_evict: torch.Tensor,
        kp_evict: torch.Tensor,
        v_evict: torch.Tensor,
        pos_evict: torch.Tensor,
        st: Dict[str, Optional[torch.Tensor]],
        imp_evict: Optional[torch.Tensor] = None,
    ) -> None:
        """Module V-B (Dual-Phase SSB Vacuum) + Module XII (Balanced Holographic Syndrome) Door 2."""
        b, n_kv, n_ev, d = kp_evict.shape
        sink_n = self.tcfg.sink_size
        k_svd = torch.matmul(kp_evict.float(), self.m_write_k.to(torch.float32))
        k_unit = F.normalize(k_svd, dim=-1, eps=1e-6)
        v_f = v_evict.float()
        v_unit = F.normalize(v_f, dim=-1, eps=1e-6)
        ku_half = k_unit.half()
        sal_evict = self._score_door2_salience(k_unit.detach(), v_evict.detach())

        # 1. Module XII Balanced Dual-Sector Holographic Syndrome [k_unit || v_unit] @ H
        psi_bal = torch.cat([k_unit, v_unit], dim=-1)
        syn = torch.matmul(psi_bal, self.holo_H.to(torch.float32))  # (B, n_kv, n_ev, H_dim)

        non_bos = pos_evict > 0
        k_stat = k_svd[:, :, non_bos, :] if non_bos.any() else k_svd
        v_stat = v_f[:, :, non_bos, :] if non_bos.any() else v_f
        s_stat = syn[:, :, non_bos, :] if non_bos.any() else syn

        if st["k_ema"] is None:
            st["k_ema"] = k_stat.mean(dim=2, keepdim=True).detach()
            st["v_ema"] = v_stat.mean(dim=2, keepdim=True).detach()
            st["holo_ema"] = s_stat.mean(dim=2, keepdim=True).detach()
        else:
            st["k_ema"] = (0.95 * st["k_ema"] + 0.05 * k_stat.mean(dim=2, keepdim=True)).detach()
            st["v_ema"] = (0.95 * st["v_ema"] + 0.05 * v_stat.mean(dim=2, keepdim=True)).detach()
            st["holo_ema"] = (0.95 * st["holo_ema"] + 0.05 * s_stat.mean(dim=2, keepdim=True)).detach()

        k_nov = (k_svd - st["k_ema"]).norm(dim=-1)
        v_nov = (v_f - st["v_ema"]).norm(dim=-1)
        dsyn = syn - st["holo_ema"]
        syn_u = F.normalize(dsyn, dim=-1, eps=1e-6).half()
        syn_nov = dsyn.norm(dim=-1)

        kn_s = k_nov[:, :, non_bos] if non_bos.any() else k_nov
        vn_s = v_nov[:, :, non_bos] if non_bos.any() else v_nov
        sn_s = syn_nov[:, :, non_bos] if non_bos.any() else syn_nov
        if st["k_nov_mean"] is None:
            st["k_nov_mean"] = kn_s.mean(dim=-1, keepdim=True).detach()
            st["k_nov_var"] = kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            st["v_nov_mean"] = vn_s.mean(dim=-1, keepdim=True).detach()
            st["v_nov_var"] = vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            st["holo_nov_mean"] = sn_s.mean(dim=-1, keepdim=True).detach()
            st["holo_nov_var"] = sn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
        elif kn_s.shape[2] >= 16:
            st["k_nov_mean"] = (0.9 * st["k_nov_mean"] + 0.1 * kn_s.mean(dim=-1, keepdim=True)).detach()
            st["k_nov_var"] = (0.9 * st["k_nov_var"] + 0.1 * kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            st["v_nov_mean"] = (0.9 * st["v_nov_mean"] + 0.1 * vn_s.mean(dim=-1, keepdim=True)).detach()
            st["v_nov_var"] = (0.9 * st["v_nov_var"] + 0.1 * vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            st["holo_nov_mean"] = (0.9 * st["holo_nov_mean"] + 0.1 * sn_s.mean(dim=-1, keepdim=True)).detach()
            st["holo_nov_var"] = (0.9 * st["holo_nov_var"] + 0.1 * sn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()

        k_z = (k_nov - st["k_nov_mean"]) / torch.sqrt(st["k_nov_var"] + 1e-5)
        v_z = (v_nov - st["v_nov_mean"]) / torch.sqrt(st["v_nov_var"] + 1e-5)
        syn_z = (syn_nov - st["holo_nov_mean"]) / torch.sqrt(st["holo_nov_var"] + 1e-5)
        base_tok = (k_z + v_z + self.tcfg.door2_holo_weight * syn_z).mean(dim=1, keepdim=True)

        if self.tcfg.door2_imp_weight > 0.0 and imp_evict is not None:
            log_imp = torch.log1p(imp_evict.float().clamp(min=0.0))
            if st["imp_mean"] is None:
                st["imp_mean"] = log_imp.mean(dim=-1, keepdim=True).detach()
                st["imp_var"] = log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            elif log_imp.shape[2] >= 16:
                st["imp_mean"] = (0.9 * st["imp_mean"] + 0.1 * log_imp.mean(dim=-1, keepdim=True)).detach()
                st["imp_var"] = (0.9 * st["imp_var"] + 0.1 * log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            imp_z = (log_imp - st["imp_mean"]) / torch.sqrt(st["imp_var"] + 1e-5)
        else:
            imp_z = torch.zeros_like(k_z)

        vac_vis = st["c2_vac_vis"]
        vac_holo = st["c2_vac_holo"]

        # 2. Vacuum +v (Strict Anti-Prose Compression Basin: k_unit dedup th_strict=0.80)
        raw_p = base_tok
        if self.tcfg.c2_dedup and vac_vis is not None:
            sim_p = torch.matmul(ku_half, vac_vis["ku"].transpose(-2, -1)).float().amax(dim=-1).mean(dim=1, keepdim=True)
            raw_p = raw_p - F.relu(sim_p - self.tcfg.door2_strict_dedup_thresh) * self.tcfg.door2_strict_dedup_penalty
        raw_p_full = raw_p.expand(-1, n_kv, -1) + self.tcfg.door2_imp_weight * imp_z
        sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)

        # 3. Vacuum -v (Holographic Multi-Entity Basin: unified max_sim(prev, self) over joint [ku, syn_u] @ th=0.92)
        max_sim_m = torch.zeros(b, 1, n_ev, device=kp_evict.device, dtype=torch.float32)
        if self.tcfg.c2_dedup and vac_holo is not None:
            sim_mk = torch.matmul(ku_half, vac_holo["ku"].transpose(-2, -1)).float()
            sim_ms = torch.matmul(syn_u, vac_holo["syn_u"].transpose(-2, -1)).float()
            sim_prev = (0.5 * sim_mk + 0.5 * sim_ms).amax(dim=-1).mean(dim=1, keepdim=True)
            max_sim_m = torch.maximum(max_sim_m, sim_prev)
        if self.tcfg.c2_dedup and n_ev > 1:
            tril = torch.ones((n_ev, n_ev), device=kp_evict.device, dtype=torch.bool).tril(diagonal=-1).view(1, 1, n_ev, n_ev)
            ss = (0.5 * torch.matmul(ku_half, ku_half.transpose(-2, -1)).float() + 0.5 * torch.matmul(syn_u, syn_u.transpose(-2, -1)).float()).masked_fill(~tril, -1e4)
            max_sim_m = torch.maximum(max_sim_m, ss.amax(dim=-1).mean(dim=1, keepdim=True))
        dup_pen_m = F.relu(max_sim_m - self.tcfg.door2_holo_dedup_thresh) * self.tcfg.door2_holo_dedup_penalty
        raw_m = base_tok - dup_pen_m
        raw_m_full = raw_m.expand(-1, n_kv, -1) + self.tcfg.door2_imp_weight * imp_z
        sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_m_full, st["holo_raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)

        sal_span, st["sal_tail"] = self._causal_span_pool(sal_evict, st["sal_tail"], 16, include_avg_relu=False)
        bos_boost = (pos_evict == 0).float().view(1, 1, n_ev) * 1e4 if sink_n == 0 else 0.0
        sc_p = sc_p + 0.5 * torch.tanh(sal_span) + bos_boost
        sc_m = sc_m + 0.5 * torch.tanh(sal_span) + bos_boost
        pos_ev_mat = pos_evict.to(torch.int32).view(1, 1, n_ev).expand(b, n_kv, n_ev)

        s_vis = max(1, int(round(self.tcfg.c2_slots * self.tcfg.door2_ssb_vis_ratio)))
        s_holo = max(1, self.tcfg.c2_slots - s_vis)

        vac_vis = self._merge_ssb_vacuum(
            vac_vis, k_evict, v_evict, sc_p, sal_evict, ku_half, syn_u, pos_ev_mat, s_vis
        )

        # Enforce strict disjointness: Vac_+ ∩ Vac_- = empty
        in_vis = (pos_ev_mat.unsqueeze(-1) == vac_vis["pos"].unsqueeze(-2)).any(dim=-1)
        sc_m_disj = sc_m.masked_fill(in_vis, -1e9)
        if vac_holo is not None:
            old_in_vis = (vac_holo["pos"].unsqueeze(-1) == vac_vis["pos"].unsqueeze(-2)).any(dim=-1)
            if old_in_vis.any():
                vac_holo = dict(vac_holo)
                vac_holo["sc"] = vac_holo["sc"].masked_fill(old_in_vis, -1e9)

        vac_holo = self._merge_ssb_vacuum(
            vac_holo, k_evict, v_evict, sc_m_disj, sal_evict, ku_half, syn_u, pos_ev_mat, s_holo
        )
        valid_h = vac_holo["sc"] > -1e8
        if not valid_h.all():
            n_vh = int(valid_h.float().sum(dim=-1).min().item())
            vac_holo = ({kk: vv[:, :, :n_vh] for kk, vv in vac_holo.items()} if n_vh > 0 else None)

        if vac_holo is None:
            for kk in ("k", "v", "sc", "sal", "ku", "pos"):
                st[f"c2_{kk}"] = vac_vis[kk]
        else:
            n_vis = vac_vis["k"].shape[2]
            for kk in ("k", "v", "sc", "sal", "ku", "pos"):
                cat_t = torch.cat([vac_vis[kk], vac_holo[kk]], dim=2)
                st[f"c2_{kk}"] = cat_t
                vac_vis[kk] = cat_t[:, :, :n_vis]
                vac_holo[kk] = cat_t[:, :, n_vis:]

        st["c2_vac_vis"] = vac_vis
        st["c2_vac_holo"] = vac_holo
        if st.get("c2_recall_k") is not None and st.get("c2_k") is not None:
            st["c2_k_eff"] = torch.cat([st["c2_k"], st["c2_recall_k"]], dim=2)
            st["c2_v_eff"] = torch.cat([st["c2_v"], st["c2_recall_v"]], dim=2)
            st["c2_pos_eff"] = torch.cat([st["c2_pos"], st["c2_recall_pos"]], dim=2)

    @staticmethod
    def _merge_ssb_vacuum_v2(
        vac: Optional[Dict[str, torch.Tensor]],
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        new_sc: torch.Tensor,
        new_sal: torch.Tensor,
        new_ku_i8: torch.Tensor,
        new_syn_i8: torch.Tensor,
        new_pos: torch.Tensor,
        cap: int,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        """Merge entries into V2 INT8-indexed vacuum basin, returning (kept, evicted)."""
        n_old = 0 if vac is None else int(vac["k"].shape[2])
        if vac is None:
            ck, cv, csc, csal, cku, csyn, cpos = (
                new_k, new_v, new_sc, new_sal, new_ku_i8, new_syn_i8, new_pos
            )
        else:
            ck = torch.cat([vac["k"], new_k], dim=2)
            cv = torch.cat([vac["v"], new_v], dim=2)
            csc = torch.cat([vac["sc"], new_sc], dim=2)
            csal = torch.cat([vac["sal"], new_sal], dim=2)
            cku = torch.cat([vac["ku_i8"], new_ku_i8], dim=2)
            csyn = torch.cat([vac["syn_i8"], new_syn_i8], dim=2)
            cpos = torch.cat([vac["pos"], new_pos], dim=2)

        n_tot = csc.shape[2]
        k_keep = min(cap, n_tot)
        sorted_sc, sorted_idx = torch.sort(csc, dim=2, descending=True)
        top_sc = sorted_sc[:, :, :k_keep]
        top_idx = sorted_idx[:, :, :k_keep]
        d = ck.shape[-1]
        hd = csyn.shape[-1]
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_h = top_idx.unsqueeze(-1).expand(-1, -1, -1, hd)
        kept = {
            "k": torch.gather(ck, 2, idx_d).detach(),
            "v": torch.gather(cv, 2, idx_d).detach(),
            "sc": top_sc.detach(),
            "sal": torch.gather(csal, 2, top_idx).detach(),
            "ku_i8": torch.gather(cku, 2, idx_d).detach(),
            "syn_i8": torch.gather(csyn, 2, idx_h).detach(),
            "pos": torch.gather(cpos, 2, top_idx).detach(),
        }
        if n_tot <= k_keep:
            return kept, None

        ev_idx = sorted_idx[:, :, k_keep:]
        ev_idx_d = ev_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        evicted = {
            "k": torch.gather(ck, 2, ev_idx_d).detach(),
            "v": torch.gather(cv, 2, ev_idx_d).detach(),
            "pos": torch.gather(cpos, 2, ev_idx).detach(),
            "sc": sorted_sc[:, :, k_keep:].detach(),
            "from_old": (ev_idx < n_old).detach(),
        }
        return kept, evicted

    def _door2_evict_v2_elastic(
        self,
        k_evict: torch.Tensor,
        kp_evict: torch.Tensor,
        v_evict: torch.Tensor,
        pos_evict: torch.Tensor,
        st: Dict[str, Optional[torch.Tensor]],
        imp_evict: Optional[torch.Tensor] = None,
    ) -> None:
        """Direction 9 V2 Elastic Door 2:
        - Phase A (evicted <= c2_exact_cap): exact lossless append (0% <= 8K PPL/NIAH loss).
        - Phase B (> c2_exact_cap): adaptive SSB dual-vacuum + per-head novelty + val-protected dedup
          + CPU INT8 C3ColdArchive for all evicted entries.
        """
        b, n_kv, n_ev, d = kp_evict.shape
        sink_n = self.tcfg.sink_size
        k_svd = torch.matmul(kp_evict.float(), self.m_write_k.to(torch.float32))
        k_unit = F.normalize(k_svd, dim=-1, eps=1e-6)
        v_f = v_evict.float()
        v_unit = F.normalize(v_f, dim=-1, eps=1e-6)
        ku_half = k_unit.half()
        ku_i8 = torch.round(k_unit * 127.0).clamp(-127, 127).to(torch.int8)
        sal_evict = self._score_door2_salience(k_unit.detach(), v_evict.detach())

        psi_bal = torch.cat([k_unit, v_unit], dim=-1)
        syn = torch.matmul(psi_bal, self.holo_H.to(torch.float32))

        if st["k_ema"] is None:
            non_bos = pos_evict > 0
            has_nb = bool(non_bos.any().item())
            k_stat = k_svd[:, :, non_bos, :] if has_nb else k_svd
            v_stat = v_f[:, :, non_bos, :] if has_nb else v_f
            s_stat = syn[:, :, non_bos, :] if has_nb else syn
        else:
            has_nb = False
            non_bos = None
            k_stat, v_stat, s_stat = k_svd, v_f, syn

        if st["k_ema"] is None:
            st["k_ema"] = k_stat.mean(dim=2, keepdim=True).detach()
            st["v_ema"] = v_stat.mean(dim=2, keepdim=True).detach()
            st["holo_ema"] = s_stat.mean(dim=2, keepdim=True).detach()
        else:
            st["k_ema"] = (0.95 * st["k_ema"] + 0.05 * k_stat.mean(dim=2, keepdim=True)).detach()
            st["v_ema"] = (0.95 * st["v_ema"] + 0.05 * v_stat.mean(dim=2, keepdim=True)).detach()
            st["holo_ema"] = (0.95 * st["holo_ema"] + 0.05 * s_stat.mean(dim=2, keepdim=True)).detach()

        k_nov = (k_svd - st["k_ema"]).norm(dim=-1)
        v_nov = (v_f - st["v_ema"]).norm(dim=-1)
        dsyn = syn - st["holo_ema"]
        syn_u = F.normalize(dsyn, dim=-1, eps=1e-6).half()
        syn_i8 = torch.round(syn_u.float() * 127.0).clamp(-127, 127).to(torch.int8)
        syn_nov = dsyn.norm(dim=-1)

        if non_bos is not None and has_nb:
            kn_s = k_nov[:, :, non_bos]
            vn_s = v_nov[:, :, non_bos]
            sn_s = syn_nov[:, :, non_bos]
        else:
            kn_s, vn_s, sn_s = k_nov, v_nov, syn_nov
        if st["k_nov_mean"] is None:
            st["k_nov_mean"] = kn_s.mean(dim=-1, keepdim=True).detach()
            st["k_nov_var"] = kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            st["v_nov_mean"] = vn_s.mean(dim=-1, keepdim=True).detach()
            st["v_nov_var"] = vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            st["holo_nov_mean"] = sn_s.mean(dim=-1, keepdim=True).detach()
            st["holo_nov_var"] = sn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
        elif kn_s.shape[2] >= 16:
            st["k_nov_mean"] = (0.9 * st["k_nov_mean"] + 0.1 * kn_s.mean(dim=-1, keepdim=True)).detach()
            st["k_nov_var"] = (0.9 * st["k_nov_var"] + 0.1 * kn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            st["v_nov_mean"] = (0.9 * st["v_nov_mean"] + 0.1 * vn_s.mean(dim=-1, keepdim=True)).detach()
            st["v_nov_var"] = (0.9 * st["v_nov_var"] + 0.1 * vn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            st["holo_nov_mean"] = (0.9 * st["holo_nov_mean"] + 0.1 * sn_s.mean(dim=-1, keepdim=True)).detach()
            st["holo_nov_var"] = (0.9 * st["holo_nov_var"] + 0.1 * sn_s.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()

        k_z = (k_nov - st["k_nov_mean"]) / torch.sqrt(st["k_nov_var"] + 1e-5)
        v_z = (v_nov - st["v_nov_mean"]) / torch.sqrt(st["v_nov_var"] + 1e-5)
        syn_z = (syn_nov - st["holo_nov_mean"]) / torch.sqrt(st["holo_nov_var"] + 1e-5)
        raw_head = k_z + v_z + self.tcfg.door2_holo_weight * syn_z
        w_ph = float(getattr(self.tcfg, "door2_per_head_weight", 0.5))
        base_head = (1.0 - w_ph) * raw_head.mean(dim=1, keepdim=True) + w_ph * raw_head

        if self.tcfg.door2_imp_weight > 0.0 and imp_evict is not None:
            log_imp = torch.log1p(imp_evict.float().clamp(min=0.0))
            if st["imp_mean"] is None:
                st["imp_mean"] = log_imp.mean(dim=-1, keepdim=True).detach()
                st["imp_var"] = log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            elif log_imp.shape[2] >= 16:
                st["imp_mean"] = (0.9 * st["imp_mean"] + 0.1 * log_imp.mean(dim=-1, keepdim=True)).detach()
                st["imp_var"] = (0.9 * st["imp_var"] + 0.1 * log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            imp_z = (log_imp - st["imp_mean"]) / torch.sqrt(st["imp_var"] + 1e-5)
        else:
            imp_z = torch.zeros_like(k_z)

        sal_span, st["sal_tail"] = self._causal_span_pool(sal_evict, st["sal_tail"], 16, include_avg_relu=False)
        bos_boost = (pos_evict == 0).float().view(1, 1, n_ev) * 1e4 if sink_n == 0 else 0.0
        pos_ev_mat = pos_evict.to(torch.int32).view(1, 1, n_ev).expand(b, n_kv, n_ev)

        exact_cap = int(getattr(self.tcfg, "c2_exact_cap", 8192))
        cur_n = 0 if st["c2_k"] is None else int(st["c2_k"].shape[2])

        # Clear cached C3 recall only on large prefill chunks (n_ev >= 64);
        # preserve active C3 recall across short query/decode steps (n_ev < 64).
        if n_ev >= 64:
            st["c2_recall_k"] = None
            st["c2_recall_v"] = None
            st["c2_recall_pos"] = None
            st["c2_k_eff"] = None
            st["c2_v_eff"] = None
            st["c2_pos_eff"] = None

        # Phase A: Exact No-Eviction Mode (0% <= 8K loss)
        if st.get("c2_exact_mode", True) and (cur_n + n_ev <= exact_cap):
            raw_p_full = base_head + self.tcfg.door2_imp_weight * imp_z
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_p_full, st["holo_raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)
            sc_p = sc_p + 0.5 * torch.tanh(sal_span) + bos_boost
            sc_m = sc_m + 0.5 * torch.tanh(sal_span) + bos_boost

            kv_u8 = torch.cat([ku_i8, syn_i8], dim=-1).detach().cpu()
            ku_cpu, syn_cpu = kv_u8[..., :d], kv_u8[..., d:]
            if st["c2_k"] is None:
                st["c2_k"] = k_evict.detach()
                st["c2_v"] = v_evict.detach()
                st["c2_sc"] = sc_p.detach()
                st["c2_sc_m"] = sc_m.detach()
                st["c2_sal"] = sal_evict.detach()
                st["c2_ku_chunks"] = [ku_cpu]
                st["c2_syn_chunks"] = [syn_cpu]
                st["c2_ku_i8"] = None
                st["c2_syn_i8"] = None
                st["c2_pos"] = pos_ev_mat.detach()
            else:
                st["c2_k"] = torch.cat([st["c2_k"], k_evict], dim=2).detach()
                st["c2_v"] = torch.cat([st["c2_v"], v_evict], dim=2).detach()
                st["c2_sc"] = torch.cat([st["c2_sc"], sc_p], dim=2).detach()
                st["c2_sc_m"] = torch.cat([st["c2_sc_m"], sc_m], dim=2).detach()
                st["c2_sal"] = torch.cat([st["c2_sal"], sal_evict], dim=2).detach()
                ku_chunks = st.get("c2_ku_chunks")
                syn_chunks = st.get("c2_syn_chunks")
                if ku_chunks is None:
                    ku_chunks = [st["c2_ku_i8"].cpu()] if st.get("c2_ku_i8") is not None else []
                    syn_chunks = [st["c2_syn_i8"].cpu()] if st.get("c2_syn_i8") is not None else []
                    st["c2_ku_i8"] = None
                    st["c2_syn_i8"] = None
                st["c2_ku_chunks"] = ku_chunks + [ku_cpu]
                st["c2_syn_chunks"] = syn_chunks + [syn_cpu]
                st["c2_pos"] = torch.cat([st["c2_pos"], pos_ev_mat], dim=2).detach()
            return

        if self.tcfg.enable_c3_archive and st["c3_archive"] is None:
            st["c3_archive"] = C3ColdArchive(self.num_kv_heads, d)

        # Transition from Exact Mode -> Compressed O(1) Dual-Vacuum + C3 Cold Archive
        if st.get("c2_exact_mode", True):
            raw_p_full = base_head + self.tcfg.door2_imp_weight * imp_z
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_p_full, st["holo_raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)
            sc_p = sc_p + 0.5 * torch.tanh(sal_span) + bos_boost
            sc_m = sc_m + 0.5 * torch.tanh(sal_span) + bos_boost

            all_k = torch.cat([st["c2_k"], k_evict], dim=2) if st["c2_k"] is not None else k_evict
            all_v = torch.cat([st["c2_v"], v_evict], dim=2) if st["c2_v"] is not None else v_evict
            all_scp = torch.cat([st["c2_sc"], sc_p], dim=2) if st["c2_sc"] is not None else sc_p
            all_scm = torch.cat([st["c2_sc_m"], sc_m], dim=2) if st["c2_sc_m"] is not None else sc_m
            all_sal = torch.cat([st["c2_sal"], sal_evict], dim=2) if st["c2_sal"] is not None else sal_evict
            all_pos = torch.cat([st["c2_pos"], pos_ev_mat], dim=2) if st["c2_pos"] is not None else pos_ev_mat

            ku_chunks = st.get("c2_ku_chunks")
            syn_chunks = st.get("c2_syn_chunks")
            if ku_chunks is not None:
                all_ku = torch.cat(ku_chunks + [ku_i8.detach().cpu()], dim=2)
                all_syn = torch.cat(syn_chunks + [syn_i8.detach().cpu()], dim=2)
            else:
                all_ku = torch.cat([st["c2_ku_i8"].cpu(), ku_i8.detach().cpu()], dim=2) if st["c2_ku_i8"] is not None else ku_i8.detach().cpu()
                all_syn = torch.cat([st["c2_syn_i8"].cpu(), syn_i8.detach().cpu()], dim=2) if st["c2_syn_i8"] is not None else syn_i8.detach().cpu()

            # Release Phase A tensors immediately to trim transition peak VRAM
            st["c2_k"] = st["c2_v"] = st["c2_sc"] = st["c2_sc_m"] = st["c2_sal"] = st["c2_pos"] = None
            st["c2_ku_chunks"] = st["c2_syn_chunks"] = st["c2_ku_i8"] = st["c2_syn_i8"] = None

            vis_ratio = float(self.tcfg.door2_ssb_vis_ratio)
            s_vis = max(1, int(round(self.tcfg.c2_slots * vis_ratio)))
            s_holo = max(1, self.tcfg.c2_slots - s_vis)

            _, sort_p = torch.sort(all_scp, dim=2, descending=True)
            vis_idx = sort_p[:, :, :s_vis]
            rem_idx = sort_p[:, :, s_vis:]

            idx_vd = vis_idx.unsqueeze(-1).expand(-1, -1, -1, d)
            idx_vh_cpu = vis_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, all_syn.shape[-1])
            idx_vd_cpu = vis_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, d)
            vac_vis = {
                "k": torch.gather(all_k, 2, idx_vd).detach(),
                "v": torch.gather(all_v, 2, idx_vd).detach(),
                "sc": torch.gather(all_scp, 2, vis_idx).detach(),
                "sal": torch.gather(all_sal, 2, vis_idx).detach(),
                "ku_i8": torch.gather(all_ku, 2, idx_vd_cpu).to(device=k_evict.device).detach(),
                "syn_i8": torch.gather(all_syn, 2, idx_vh_cpu).to(device=k_evict.device).detach(),
                "pos": torch.gather(all_pos, 2, vis_idx).detach(),
            }

            if rem_idx.shape[2] > 0:
                rem_scm = torch.gather(all_scm, 2, rem_idx)
                _, sort_m = torch.sort(rem_scm, dim=2, descending=True)
                keep_m = min(s_holo, sort_m.shape[2])
                holo_idx = torch.gather(rem_idx, 2, sort_m[:, :, :keep_m])
                idx_hd = holo_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                idx_hd_cpu = holo_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, d)
                idx_hh_cpu = holo_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, all_syn.shape[-1])
                vac_holo = {
                    "k": torch.gather(all_k, 2, idx_hd).detach(),
                    "v": torch.gather(all_v, 2, idx_hd).detach(),
                    "sc": torch.gather(all_scm, 2, holo_idx).detach(),
                    "sal": torch.gather(all_sal, 2, holo_idx).detach(),
                    "ku_i8": torch.gather(all_ku, 2, idx_hd_cpu).to(device=k_evict.device).detach(),
                    "syn_i8": torch.gather(all_syn, 2, idx_hh_cpu).to(device=k_evict.device).detach(),
                    "pos": torch.gather(all_pos, 2, holo_idx).detach(),
                }
                if sort_m.shape[2] > keep_m and st["c3_archive"] is not None:
                    cold_idx = torch.gather(rem_idx, 2, sort_m[:, :, keep_m:])
                    idx_cd = cold_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                    st["c3_archive"].append_evicted(
                        torch.gather(all_k, 2, idx_cd),
                        torch.gather(all_v, 2, idx_cd),
                        torch.gather(all_pos, 2, cold_idx),
                    )
            else:
                vac_holo = None

            del all_k, all_v, all_scp, all_scm, all_sal, all_ku, all_syn, all_pos
            st["c2_exact_mode"] = False
        else:
            # Phase B: Steady-State Adaptive SSB Dual-Vacuum + Value-Protected Dedup + C3 Archive
            vac_vis = st["c2_vac_vis"]
            vac_holo = st["c2_vac_holo"]

            raw_p = base_head
            if self.tcfg.c2_dedup and vac_vis is not None:
                v_ku = vac_vis["ku_i8"].half() * (1.0 / 127.0)
                sim_p = torch.matmul(ku_half, v_ku.transpose(-2, -1)).float().amax(dim=-1).mean(dim=1, keepdim=True)
                if st["redundancy_ema"] is None or n_ev >= 128:
                    sim_mean = float(sim_p.mean().item())
                    st["redundancy_ema"] = sim_mean if st["redundancy_ema"] is None else (0.9 * st["redundancy_ema"] + 0.1 * sim_mean)
                pen_p = F.relu(sim_p - self.tcfg.door2_strict_dedup_thresh) * self.tcfg.door2_strict_dedup_penalty
                if getattr(self.tcfg, "door2_val_protect", True):
                    protect = 1.0 - 0.55 * torch.sigmoid(syn_z.mean(dim=1, keepdim=True) - 1.0)
                    pen_p = pen_p * protect
                raw_p = raw_p - pen_p
            raw_p_full = raw_p + self.tcfg.door2_imp_weight * imp_z
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)

            max_sim_m = torch.zeros(b, 1, n_ev, device=kp_evict.device, dtype=torch.float32)
            if self.tcfg.c2_dedup and vac_holo is not None:
                h_ku = vac_holo["ku_i8"].half() * (1.0 / 127.0)
                h_syn = vac_holo["syn_i8"].half() * (1.0 / 127.0)
                sim_mk = torch.matmul(ku_half, h_ku.transpose(-2, -1)).float()
                sim_ms = torch.matmul(syn_u, h_syn.transpose(-2, -1)).float()
                sim_prev = (0.5 * sim_mk + 0.5 * sim_ms).amax(dim=-1).mean(dim=1, keepdim=True)
                max_sim_m = torch.maximum(max_sim_m, sim_prev)
            if self.tcfg.c2_dedup and n_ev > 1:
                tril = torch.ones((n_ev, n_ev), device=kp_evict.device, dtype=torch.bool).tril(diagonal=-1).view(1, 1, n_ev, n_ev)
                ss = (0.5 * torch.matmul(ku_half, ku_half.transpose(-2, -1)).float() + 0.5 * torch.matmul(syn_u, syn_u.transpose(-2, -1)).float()).masked_fill(~tril, -1e4)
                max_sim_m = torch.maximum(max_sim_m, ss.amax(dim=-1).mean(dim=1, keepdim=True))
            dup_pen_m = F.relu(max_sim_m - self.tcfg.door2_holo_dedup_thresh) * self.tcfg.door2_holo_dedup_penalty
            raw_m = base_head - dup_pen_m
            raw_m_full = raw_m + self.tcfg.door2_imp_weight * imp_z
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_m_full, st["holo_raw_tail"], self.tcfg.c2_span_k, include_avg_relu=True)

            sc_p = sc_p + 0.5 * torch.tanh(sal_span) + bos_boost
            sc_m = sc_m + 0.5 * torch.tanh(sal_span) + bos_boost

            if getattr(self.tcfg, "door2_adaptive_ssb", True) and st["redundancy_ema"] is not None:
                t_adapt = max(0.0, min(1.0, (st["redundancy_ema"] - 0.60) / 0.25))
                vis_ratio = 0.40 + 0.20 * t_adapt
            else:
                vis_ratio = float(self.tcfg.door2_ssb_vis_ratio)
            s_vis = max(1, int(round(self.tcfg.c2_slots * vis_ratio)))
            s_holo = max(1, self.tcfg.c2_slots - s_vis)

            prev_holo_n = 0 if vac_holo is None else int(vac_holo["k"].shape[2])
            vac_vis, ev_vis = self._merge_ssb_vacuum_v2(
                vac_vis, k_evict, v_evict, sc_p, sal_evict, ku_i8, syn_i8, pos_ev_mat, s_vis
            )

            # vac_holo_old ∩ vac_vis_new = empty by induction (disjoint prior + monotonic pos_ev)
            in_vis = (pos_ev_mat.unsqueeze(-1) == vac_vis["pos"].unsqueeze(-2)).any(dim=-1)
            sc_m_disj = sc_m.masked_fill(in_vis, -1e9)

            vac_holo, ev_holo = self._merge_ssb_vacuum_v2(
                vac_holo, k_evict, v_evict, sc_m_disj, sal_evict, ku_i8, syn_i8, pos_ev_mat, s_holo
            )

            if st["c3_archive"] is not None:
                ev_ks, ev_vs, ev_ps = [], [], []
                if ev_vis is not None:
                    is_old = ev_vis["from_old"]
                    max_old = int(is_old.sum(dim=-1).max().item())
                    if max_old > 0:
                        _, p_idx = torch.sort(is_old.to(torch.int8), dim=2, descending=True)
                        p_idx = p_idx[:, :, :max_old]
                        p_idx_d = p_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        m_old = torch.gather(is_old, 2, p_idx)
                        ev_ks.append(torch.gather(ev_vis["k"], 2, p_idx_d))
                        ev_vs.append(torch.gather(ev_vis["v"], 2, p_idx_d))
                        ev_ps.append(torch.gather(ev_vis["pos"], 2, p_idx).masked_fill(~m_old, -1))
                if ev_holo is not None:
                    is_val = ev_holo["sc"] > -1e8
                    max_val = int(is_val.sum(dim=-1).max().item())
                    if max_val > 0:
                        _, p_idx = torch.sort(is_val.to(torch.int8), dim=2, descending=True)
                        p_idx = p_idx[:, :, :max_val]
                        p_idx_d = p_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        m_val = torch.gather(is_val, 2, p_idx)
                        ev_ks.append(torch.gather(ev_holo["k"], 2, p_idx_d))
                        ev_vs.append(torch.gather(ev_holo["v"], 2, p_idx_d))
                        ev_ps.append(torch.gather(ev_holo["pos"], 2, p_idx).masked_fill(~m_val, -1))
                if ev_ks:
                    ck_ev = torch.cat(ev_ks, dim=2) if len(ev_ks) > 1 else ev_ks[0]
                    cv_ev = torch.cat(ev_vs, dim=2) if len(ev_vs) > 1 else ev_vs[0]
                    cp_ev = torch.cat(ev_ps, dim=2) if len(ev_ps) > 1 else ev_ps[0]
                    st["c3_archive"].append_evicted(ck_ev, cv_ev, cp_ev)

            if prev_holo_n < s_holo:
                valid_h = vac_holo["sc"] > -1e8
                if not valid_h.all():
                    n_vh = int(valid_h.float().sum(dim=-1).min().item())
                    vac_holo = ({kk: vv[:, :, :n_vh] for kk, vv in vac_holo.items()} if n_vh > 0 else None)

        if vac_holo is None:
            for kk in ("k", "v", "sc", "sal", "ku_i8", "syn_i8", "pos"):
                key_st = f"c2_{kk}"
                st[key_st] = vac_vis[kk]
        else:
            n_vis = vac_vis["k"].shape[2]
            for kk in ("k", "v", "sc", "sal", "ku_i8", "syn_i8", "pos"):
                cat_t = torch.cat([vac_vis[kk], vac_holo[kk]], dim=2)
                st[f"c2_{kk}"] = cat_t
                vac_vis[kk] = cat_t[:, :, :n_vis]
                vac_holo[kk] = cat_t[:, :, n_vis:]

        st["c2_vac_vis"] = vac_vis
        st["c2_vac_holo"] = vac_holo
        if st.get("c2_recall_k") is not None and st.get("c2_k") is not None:
            st["c2_k_eff"] = torch.cat([st["c2_k"], st["c2_recall_k"]], dim=2)
            st["c2_v_eff"] = torch.cat([st["c2_v"], st["c2_recall_v"]], dim=2)
            st["c2_pos_eff"] = torch.cat([st["c2_pos"], st["c2_recall_pos"]], dim=2)

    def _door3_readout(
        self,
        q: torch.Tensor,
        q_pre: torch.Tensor,
        attn_loc: torch.Tensor,
        lse_loc: torch.Tensor,
        st: Dict[str, Optional[torch.Tensor]],
        recompute_c2_sal: bool = False,
        pos_cur: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Door 3 (C2 -> P): Exact online-softmax delta readout.

        Supports both Stage-4 learned adapters (door3_exact_passthrough=False) and
        0-step Zero-Awakening exact online-softmax passthrough (door3_exact_passthrough=True).
        """
        c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st["c2_k"]
        if c2_k is None:
            z = torch.zeros(q.shape[0], q.shape[2], self.num_heads * self.head_dim, device=q.device, dtype=q.dtype)
            return z + (0.0 * (self.door3_alpha.sum() + self.door3_read_B.sum())).to(q.dtype)

        if (
            (not self.tcfg.door3_exact_passthrough)
            and (not recompute_c2_sal)
            and self.door3_alpha.abs().max().item() == 0.0
            and self.door3_read_B.abs().max().item() == 0.0
        ):
            return torch.zeros(q.shape[0], q.shape[2], self.num_heads * self.head_dim, device=q.device, dtype=q.dtype)

        b, _, t, d = q.shape
        c2_v = st.get("c2_v_eff") if st.get("c2_v_eff") is not None else st["c2_v"]

        # Fused SM 6.1 CUDA C2 readout for single-token decode (T=1, B=1, D=128)
        if (
            (not torch.is_grad_enabled())
            and t == 1
            and b == 1
            and self.use_cuda_gemv
            and _HAS_W4A16_CUDA
            and q.is_cuda
            and q.dtype == torch.float16
            and d == 128
        ):
            if self.tcfg.door3_exact_passthrough:
                attn_c2, lse_c2 = _cuda_door3_c2_readout_t1(q, c2_k, c2_v, None, None)
                delta_d3 = torch.sigmoid(lse_c2 - lse_loc.float()) * (attn_c2 - attn_loc.float())
                return delta_d3.transpose(1, 2).contiguous().view(b, t, self.num_heads * d).to(q.dtype)
            c2_sal = st["c2_sal"]
            attn_c2, lse_c2 = _cuda_door3_c2_readout_t1(q, c2_k, c2_v, c2_sal, self.krein_theta)
            delta_d3 = torch.sigmoid(lse_c2 - lse_loc.float()) * (attn_c2 - attn_loc.float())
            g_alpha = torch.tanh(15.0 * self.door3_alpha.clamp(min=0.0)).view(1, self.num_heads, 1, 1)
            g_read = torch.sigmoid(
                (q_pre.float() * self.door3_gate_w.view(1, self.num_heads, 1, d)).sum(dim=-1)
                + self.door3_gate_b.view(1, self.num_heads, 1)
            ).unsqueeze(-1)
            proj_r = torch.matmul(delta_d3, self.door3_read_A.unsqueeze(0))
            low_rank = torch.matmul(proj_r, self.door3_read_B.unsqueeze(0))
            d3_head = g_alpha * (delta_d3 * g_read + 0.1 * low_rank)
            return d3_head.transpose(1, 2).contiguous().view(b, t, self.num_heads * d).to(q.dtype)

        # GQA-native reshaped C2 attention (avoids 4x repeat_kv memory amplification)
        if self.tcfg.door3_exact_passthrough:
            s_c2 = torch.matmul(
                q.float().reshape(b, self.num_kv_heads, self.n_rep * t, d),
                c2_k.float().transpose(-2, -1),
            ).reshape(b, self.num_heads, t, -1) * (1.0 / math.sqrt(d))
            # Enforce P ∩ C2 = empty & strict causality during multi-token chunks (t > 1)
            c2_pos = st.get("c2_pos_eff") if st.get("c2_pos_eff") is not None else st["c2_pos"]
            if t > 1 and c2_pos is not None and pos_cur is not None:
                c2_p = (
                    c2_pos if self.n_rep == 1 else
                    c2_pos[:, :, None, :].expand(b, self.num_kv_heads, self.n_rep, -1).reshape(b, self.num_heads, -1)
                ).unsqueeze(2)  # (B, H, 1, S)
                q_lim = (pos_cur.to(torch.int32) - self.tcfg.window_size).view(1, 1, t, 1)
                s_c2 = s_c2.masked_fill(c2_p > q_lim, -1e9)

            lse_c2 = torch.logsumexp(s_c2, dim=-1, keepdim=True)
            w_c2 = F.softmax(s_c2, dim=-1)
            w_c2_gqa = w_c2.reshape(b, self.num_kv_heads, self.n_rep * t, -1)
            attn_c2 = torch.matmul(w_c2_gqa, c2_v.float()).reshape(b, self.num_heads, t, d)
            delta_d3 = torch.sigmoid(lse_c2 - lse_loc.float()) * (attn_c2 - attn_loc.float())
            return delta_d3.transpose(1, 2).contiguous().view(b, t, self.num_heads * d).to(q.dtype)

        c2_ku = st["c2_ku"]
        if recompute_c2_sal and c2_ku is not None:
            c2_sal = self._score_door2_salience(c2_ku.detach(), c2_v.detach())
        else:
            c2_sal = st["c2_sal"]

        boost = torch.exp(self.krein_theta.clamp(-0.5, 1.5)).view(1, self.num_heads, 1, 1)
        q_gqa = q.float().reshape(b, self.num_kv_heads, self.n_rep * t, d)
        s_c2 = (
            torch.matmul(q_gqa, c2_k.float().transpose(-2, -1))
            .reshape(b, self.num_heads, t, -1)
            * (1.0 / math.sqrt(d))
            * boost
        )
        if self.n_rep == 1:
            sal_bias = 0.5 * torch.tanh(c2_sal).unsqueeze(2)
        else:
            sal_bias = (
                0.5
                * torch.tanh(c2_sal)[:, :, None, :]
                .expand(b, self.num_kv_heads, self.n_rep, -1)
                .reshape(b, self.num_heads, 1, -1)
            )
        s_c2 = s_c2 + sal_bias
        lse_c2 = torch.logsumexp(s_c2, dim=-1, keepdim=True)
        w_c2 = F.softmax(s_c2, dim=-1)
        w_c2_gqa = w_c2.reshape(b, self.num_kv_heads, self.n_rep * t, -1)
        attn_c2 = torch.matmul(w_c2_gqa, c2_v.float()).reshape(b, self.num_heads, t, d)

        # Exact Online-Softmax correction delta relative to local P window
        delta_d3 = torch.sigmoid(lse_c2 - lse_loc.float()) * (attn_c2 - attn_loc.float())

        # Strictly non-negative monotonic opening [0, 1); closed heads stay exact 0.0
        g_alpha = torch.tanh(15.0 * self.door3_alpha.clamp(min=0.0)).view(1, self.num_heads, 1, 1)
        g_read = torch.sigmoid(
            (q_pre.float() * self.door3_gate_w.view(1, self.num_heads, 1, d)).sum(dim=-1)
            + self.door3_gate_b.view(1, self.num_heads, 1)
        ).unsqueeze(-1)

        proj_r = torch.matmul(delta_d3, self.door3_read_A.unsqueeze(0))
        low_rank = torch.matmul(proj_r, self.door3_read_B.unsqueeze(0))
        d3_head = g_alpha * (delta_d3 * g_read + 0.1 * low_rank)  # Exact 0.0 at Step 0 Phantom Lock!
        return d3_head.transpose(1, 2).contiguous().view(b, t, self.num_heads * d).to(q.dtype)

    @staticmethod
    def _init_state() -> Dict[str, Optional[torch.Tensor]]:
        return {
            "k_win": None, "kp_win": None, "v_win": None, "pos_win": None, "imp_win": None,
            "k_sink": None, "v_sink": None, "pos_sink": None,
            "c2_k": None, "c2_v": None, "c2_sc": None, "c2_sal": None, "c2_ku": None, "c2_pos": None,
            "k_ema": None, "v_ema": None, "holo_ema": None,
            "k_nov_mean": None, "k_nov_var": None, "v_nov_mean": None, "v_nov_var": None,
            "holo_nov_mean": None, "holo_nov_var": None,
            "imp_mean": None, "imp_var": None,
            "raw_tail": None, "holo_raw_tail": None, "sal_tail": None,
            "c2_vac_vis": None, "c2_vac_holo": None,
            "c2_exact_mode": True, "c2_sc_m": None, "c2_ku_i8": None, "c2_syn_i8": None,
            "c2_ku_chunks": None, "c2_syn_chunks": None,
            "redundancy_ema": None, "c3_archive": None,
            "c2_recall_k": None, "c2_recall_v": None, "c2_recall_pos": None,
            "c2_k_eff": None, "c2_v_eff": None, "c2_pos_eff": None,
        }

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: Optional[Dict[str, Optional[torch.Tensor]]] = None,
        pos_start: int = 0,
        keep_c2_x: bool = False,
        recompute_c2_sal: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Forward pass maintaining strictly O(1) state: [sink_size] + window<=256 + Top-S C2 bank."""
        b, t, h = x.shape
        win = self.tcfg.window_size
        sink_n = self.tcfg.sink_size
        normed = rms_norm_param_free(x, self.tcfg.rms_eps)
        st = dict(state) if state is not None else self._init_state()

        q_pre = self.q_proj(normed).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k_pre = self.k_proj(normed).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q_pre, k_pre, cos, sin)

        pos_cur = torch.arange(pos_start, pos_start + t, device=x.device, dtype=torch.long)

        # Capture persistent BOS attention sinks (pos < sink_size) into Visible Sector P
        if sink_n > 0 and (st["pos_sink"] is None or st["pos_sink"].shape[0] < sink_n):
            cur_s_mask = pos_cur < sink_n
            if cur_s_mask.any():
                ks_new = k[:, :, cur_s_mask, :].detach()
                vs_new = v[:, :, cur_s_mask, :].detach()
                ps_new = pos_cur[cur_s_mask].detach()
                if st["k_sink"] is None:
                    st["k_sink"], st["v_sink"], st["pos_sink"] = ks_new, vs_new, ps_new
                else:
                    st["k_sink"] = torch.cat([st["k_sink"], ks_new], dim=2)[:, :, :sink_n, :]
                    st["v_sink"] = torch.cat([st["v_sink"], vs_new], dim=2)[:, :, :sink_n, :]
                    st["pos_sink"] = torch.cat([st["pos_sink"], ps_new], dim=0)[:sink_n]

        use_imp = self.tcfg.door2_imp_weight > 0.0
        if st["k_win"] is not None and st["k_win"].numel() > 0:
            k_buf = torch.cat([st["k_win"], k], dim=2)
            kp_buf = torch.cat([st["kp_win"], k_pre], dim=2)
            v_buf = torch.cat([st["v_win"], v], dim=2)
            pos_buf = torch.cat([st["pos_win"], pos_cur], dim=0)
            if use_imp:
                imp_cur = torch.zeros(b, self.num_kv_heads, t, device=x.device, dtype=torch.float32)
                imp_buf = torch.cat([st["imp_win"], imp_cur], dim=2) if st["imp_win"] is not None else torch.zeros(b, self.num_kv_heads, k_buf.shape[2], device=x.device, dtype=torch.float32)
            else:
                imp_buf = None
        else:
            k_buf, kp_buf, v_buf, pos_buf = k, k_pre, v, pos_cur
            imp_buf = torch.zeros(b, self.num_kv_heads, k_buf.shape[2], device=x.device, dtype=torch.float32) if use_imp else None

        t_buf = k_buf.shape[2]
        s_loc_off = max(0, t_buf - win - t + 1) if t_buf > win else 0
        k_att = k_buf[:, :, s_loc_off:, :]
        v_att = v_buf[:, :, s_loc_off:, :]
        pos_att = pos_buf[s_loc_off:]

        n_miss = 0
        if sink_n > 0 and st["pos_sink"] is not None:
            miss_mask = st["pos_sink"] < pos_att[0]
            if miss_mask.any():
                n_miss = int(miss_mask.sum().item())
                k_att = torch.cat([st["k_sink"][:, :, miss_mask, :], k_att], dim=2)
                v_att = torch.cat([st["v_sink"][:, :, miss_mask, :], v_att], dim=2)
                pos_att = torch.cat([st["pos_sink"][miss_mask], pos_att], dim=0)

        t_kv = k_att.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        if t == 1:
            # GQA-native T=1 local attention (avoids 4x repeat_kv copies per decoded token)
            q_gqa = q.float().reshape(b, self.num_kv_heads, self.n_rep, self.head_dim)
            s_loc = torch.matmul(q_gqa, k_att.float().transpose(-2, -1)).reshape(b, self.num_heads, 1, t_kv) * scale
            lse_loc = torch.logsumexp(s_loc, dim=-1, keepdim=True)
            w_loc = F.softmax(s_loc, dim=-1)
            attn_loc = torch.matmul(
                w_loc.reshape(b, self.num_kv_heads, self.n_rep, t_kv), v_att.float()
            ).reshape(b, self.num_heads, 1, self.head_dim)
        else:
            k_rep = repeat_kv(k_att, self.n_rep)
            v_rep = repeat_kv(v_att, self.n_rep)
            s_loc = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
            q_idx = pos_cur.unsqueeze(1)
            k_idx = pos_att.unsqueeze(0)
            if sink_n > 0:
                local_mask = (k_idx <= q_idx) & ((q_idx - k_idx < win) | (k_idx < sink_n))
            else:
                local_mask = (k_idx <= q_idx) & (q_idx - k_idx < win)
            s_loc = s_loc.masked_fill(~local_mask.unsqueeze(0).unsqueeze(0), -1e9)
            lse_loc = torch.logsumexp(s_loc, dim=-1, keepdim=True)
            w_loc = F.softmax(s_loc, dim=-1).to(v_rep.dtype)
            attn_loc = torch.matmul(w_loc, v_rep)

        # Door 2 eviction runs BEFORE adding current-chunk w_loc importance so current chunk tokens
        # never leak into earlier eviction decisions (strict causality when chunk_size <= window_size).
        n_ev = max(0, t_buf - win)
        if n_ev > 0:
            k_ev = k_buf[:, :, :n_ev, :]
            kp_ev = kp_buf[:, :, :n_ev, :]
            v_ev = v_buf[:, :, :n_ev, :]
            pos_ev = pos_buf[:n_ev]
            imp_ev = imp_buf[:, :, :n_ev] if imp_buf is not None else None

            self._door2_evict_into_c2(k_ev, kp_ev, v_ev, pos_ev, st, imp_evict=imp_ev)

            st["k_win"] = k_buf[:, :, n_ev:, :].detach()
            st["kp_win"] = kp_buf[:, :, n_ev:, :].detach()
            st["v_win"] = v_buf[:, :, n_ev:, :].detach()
            st["pos_win"] = pos_buf[n_ev:].detach()
            imp_rem = imp_buf[:, :, n_ev:].detach() if imp_buf is not None else None
        else:
            st["k_win"] = k_buf.detach()
            st["kp_win"] = kp_buf.detach()
            st["v_win"] = v_buf.detach()
            st["pos_win"] = pos_buf.detach()
            imp_rem = imp_buf.detach() if imp_buf is not None else None

        if use_imp and imp_rem is not None:
            w_recv = (
                w_loc.float()
                .reshape(b, self.num_kv_heads, self.n_rep, t, t_kv)
                .mean(dim=2)
                .sum(dim=2)
            )
            if n_miss > 0:
                w_recv = w_recv[:, :, n_miss:]
            rem_skip = n_ev - s_loc_off
            imp_rem = imp_rem + w_recv[:, :, rem_skip:]
        st["imp_win"] = imp_rem.detach() if imp_rem is not None else None

        # On-demand CPU C3 Cold Archive recall for query chunks (1 < t <= c3_recall_max_chunk)
        if (
            getattr(self.tcfg, "door2_mode", "legacy") == "v2_elastic"
            and getattr(self.tcfg, "enable_c3_archive", True)
            and st.get("c3_archive") is not None
            and st["c3_archive"].total_tokens > 0
            and 1 < t <= int(getattr(self.tcfg, "c3_recall_max_chunk", 128))
            and st.get("c2_k") is not None
        ):
            rk, rv, rp = st["c3_archive"].recall_topk(
                q,
                top_k=int(getattr(self.tcfg, "c3_recall_slots", 256)),
                span_left=16,
                span_right=4,
                exclude_pos=st.get("c2_pos"),
            )
            st["c2_recall_k"], st["c2_recall_v"], st["c2_recall_pos"] = rk, rv, rp
            if rk is not None:
                st["c2_k_eff"] = torch.cat([st["c2_k"], rk], dim=2)
                st["c2_v_eff"] = torch.cat([st["c2_v"], rv], dim=2)
                st["c2_pos_eff"] = torch.cat([st["c2_pos"], rp], dim=2)
            else:
                st["c2_k_eff"] = None
                st["c2_v_eff"] = None
                st["c2_pos_eff"] = None

        # Door 3 online-softmax C2 readout (exact passthrough or learned adapter; routed inside frozen o_proj)
        d3_out = self._door3_readout(
            q, q_pre, attn_loc, lse_loc, st, recompute_c2_sal=recompute_c2_sal, pos_cur=pos_cur
        )
        attn_flat = attn_loc.transpose(1, 2).contiguous().view(b, t, h)
        x = x + self.o_proj(attn_flat + d3_out)

        # Door 3 F3 Global Logic Decoder (redirected FFN with exact J-parity hyperbolic SiLU)
        mlp_in = rms_norm_param_free(x, self.tcfg.rms_eps)
        f3_act = j_parity_hyperbolic_silu(self.f3_gate(mlp_in)) * self.f3_up(mlp_in)
        x = x + self.f3_down(f3_act)
        return x, st


# ---------------------------------------------------------------------------
# Full Llama-3.1-8B 4-bit Model Container (Standard OR Three-Door DSC)
# ---------------------------------------------------------------------------
class Llama31Model4Bit(nn.Module):
    """Loads MLX Meta-Llama-3.1-8B-Instruct-4bit into either Standard or Three-Door DSC mode."""

    def __init__(
        self,
        cfg: dict,
        tcfg: ThreeDoorConfig,
        mode: str = "standard",
    ):
        super().__init__()
        assert mode in ("standard", "three_door")
        self.cfg = cfg
        self.tcfg = tcfg
        self.mode = mode
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.vocab_size = int(cfg["vocab_size"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-5))

        self.embed_tokens = QuantEmbeddingW4Affine(self.vocab_size, self.hidden_size, tcfg.group_size)
        if mode == "standard":
            self.layers = nn.ModuleList([StandardLlama4BitLayer(cfg, tcfg.group_size) for _ in range(self.num_layers)])
            self.register_buffer("norm", torch.ones(self.hidden_size, dtype=torch.float32))
        else:
            self.layers = nn.ModuleList([ThreeDoorDSC4BitLayer(cfg, tcfg, layer_idx=i) for i in range(self.num_layers)])
        self.lm_head = QuantLinearW4Affine(self.hidden_size, self.vocab_size, tcfg.group_size)

        # Door 1 calibrated baseline median token L2 norm (for >= 100x anomaly containment)
        self.register_buffer("door1_median_norm", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("door1_activations", torch.tensor(0, dtype=torch.long))
        self.register_buffer("inv_freq", build_llama31_rope_inv_freq(cfg, torch.device("cpu")))

        self.translation_stats: Dict[str, object] = {}
        self.set_cuda_gemv(tcfg.use_cuda_gemv)

    def set_cuda_gemv(self, enabled: bool) -> None:
        """Toggle SM 6.1 CUDA Packed W4A16 Fused GEMV / Dequant / Door 3 T=1 kernels."""
        self.tcfg.use_cuda_gemv = enabled
        for mod in self.modules():
            if isinstance(mod, (QuantLinearW4Affine, ThreeDoorDSC4BitLayer)):
                mod.use_cuda_gemv = enabled

    def _door1_anomaly_quarantine(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Door 1 (P -> C1): deadbolted >= 100x calibrated median; 0% distortion on clean text.

        Uses overflow-proof FP32 max-abs norm scaling and Module XI Cayley compact closure
        (`cayley_T_duality_size_inversion`) when `tcfg.door1_mode == 'cayley_xi'`.
        """
        r0 = self.door1_median_norm.to(x.device).clamp(min=1e-4)
        thresh = r0 * self.tcfg.door1_sigma_mult
        x32 = x.float()
        m = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        norms = m * (x32 / m).norm(dim=-1, keepdim=True).clamp(min=1e-8)
        over = norms > thresh
        n_trig = int(over.sum().item())
        if n_trig == 0:
            return x, 0
        if getattr(self.tcfg, "door1_mode", "cayley_xi") == "cayley_xi":
            # T-duality inverse ratio u = thresh / ||x|| in (0, 1] -> denom 1 + u^2 in [1, 2], never overflows
            u = (thresh / norms).clamp(min=0.0, max=1.0)
            cayley_sin = (2.0 * u) / (1.0 + u * u)
            r_target = r0 * (1.0 + cayley_sin)
            scale = torch.where(over, r_target / norms, torch.ones_like(norms))
        else:
            scale = torch.where(over, thresh / norms, torch.ones_like(norms))
        # Excess (1 - scale)*x is shunted into C1 anomaly isolation buffer (discarded from P)
        self.door1_activations += n_trig
        return (x32 * scale).to(x.dtype), n_trig

    def calibrate_door1_median(self, token_ids: torch.Tensor) -> float:
        with torch.no_grad():
            x = self.embed_tokens(token_ids.to(self.embed_tokens.qweight.device), dtype=torch.float32)
            med = float(x.norm(dim=-1).median().item())
            self.door1_median_norm.fill_(max(med, 1e-4))
        return float(self.door1_median_norm.item())

    def calibrate_spike_guard_threshold(self, scale_factor: float = 100.0) -> None:
        self.tcfg.door1_sigma_mult = scale_factor

    @classmethod
    def from_mlx_dir(
        cls,
        model_dir: Path,
        mode: str = "three_door",
        tcfg: Optional[ThreeDoorConfig] = None,
        device: torch.device = torch.device("cuda"),
        verbose: bool = True,
    ) -> "Llama31Model4Bit":
        t0 = time.perf_counter()
        cfg = json.loads((model_dir / "config.json").read_text())
        if tcfg is None:
            tcfg = ThreeDoorConfig()

        # Always construct on CPU first so Stage 1 FP32 dequant + SVD runs in host RAM
        model = cls(cfg, tcfg, mode=mode)
        sf_path = model_dir / "model.safetensors"
        gs = int(cfg.get("quantization", {}).get("group_size", 64))

        svd_ranks: List[int] = []
        svd_energies: List[float] = []

        with safe_open(str(sf_path), framework="np") as f_np, safe_open(str(sf_path), framework="pt") as f_pt:
            def _load_direct_repack(prefix: str, target) -> None:
                w_u32 = f_np.get_tensor(f"{prefix}.weight")
                sc = f_pt.get_tensor(f"{prefix}.scales").to(torch.float16)
                bi = f_pt.get_tensor(f"{prefix}.biases").to(torch.float16)
                target.qweight.copy_(repack_mlx_u32_to_split_w4(w_u32, group_size=gs))
                target.scales.copy_(sc)
                target.biases.copy_(bi)

            def _load_folded_quant_linear(
                prefix: str, target: QuantLinearW4Affine, col_scale: torch.Tensor, return_fp32: bool = False
            ) -> Optional[torch.Tensor]:
                w_u32 = f_np.get_tensor(f"{prefix}.weight")
                sc = f_pt.get_tensor(f"{prefix}.scales").to(torch.float32).numpy()
                bi = f_pt.get_tensor(f"{prefix}.biases").to(torch.float32).numpy()
                # Process in chunks to keep RAM tiny & accelerate quantization on CUDA if available
                out_f = w_u32.shape[0]
                chunk_rows = 16384
                q_dev = device if (device.type == "cuda" and return_fp32 is False) else torch.device("cpu")
                col_s_dev = col_scale.view(1, -1).to(q_dev)
                w_parts = []
                for s in range(0, out_f, chunk_rows):
                    e = min(out_f, s + chunk_rows)
                    w_c = dequantize_mlx_u32_to_fp32(w_u32[s:e], sc[s:e], bi[s:e], group_size=gs).to(q_dev)
                    w_c = w_c * col_s_dev
                    q_c, sc_c, bi_c = quantize_fp32_to_split_w4(w_c, group_size=gs)
                    target.qweight[s:e].copy_(q_c.cpu())
                    target.scales[s:e].copy_(sc_c.cpu())
                    target.biases[s:e].copy_(bi_c.cpu())
                    if return_fp32:
                        w_parts.append(w_c.cpu())
                    del w_c, q_c, sc_c, bi_c
                return torch.cat(w_parts, dim=0) if return_fp32 else None

            if verbose:
                print(f"[Load:{mode}] Loading embeddings & lm_head...", flush=True)
            _load_direct_repack("model.embed_tokens", model.embed_tokens)

            final_norm_w = f_pt.get_tensor("model.norm.weight").to(torch.float32)
            if mode == "standard":
                model.norm.copy_(final_norm_w)
                _load_direct_repack("lm_head", model.lm_head)
            else:
                # Route B Stage 1 (Lossless Absorbed Folding): zero 4-bit double-quantization error!
                _load_direct_repack("lm_head", model.lm_head)
                model.lm_head.set_absorbed_col_scale(final_norm_w)

            num_layers = int(cfg["num_hidden_layers"])
            for i in range(num_layers):
                lp = f"model.layers.{i}"
                in_ln = f_pt.get_tensor(f"{lp}.input_layernorm.weight").to(torch.float32)
                post_ln = f_pt.get_tensor(f"{lp}.post_attention_layernorm.weight").to(torch.float32)
                layer = model.layers[i]

                if mode == "standard":
                    layer.input_layernorm.copy_(in_ln)
                    layer.post_attention_layernorm.copy_(post_ln)
                    _load_direct_repack(f"{lp}.self_attn.q_proj", layer.q_proj)
                    _load_direct_repack(f"{lp}.self_attn.k_proj", layer.k_proj)
                    _load_direct_repack(f"{lp}.self_attn.v_proj", layer.v_proj)
                    _load_direct_repack(f"{lp}.self_attn.o_proj", layer.o_proj)
                    _load_direct_repack(f"{lp}.mlp.gate_proj", layer.gate_proj)
                    _load_direct_repack(f"{lp}.mlp.up_proj", layer.up_proj)
                    _load_direct_repack(f"{lp}.mlp.down_proj", layer.down_proj)
                else:
                    # Route B Stage 1: Lossless RMSNorm Absorption + Attention SVD Memory Mapping + FFN -> Door 3 F3
                    _load_direct_repack(f"{lp}.self_attn.q_proj", layer.q_proj)
                    layer.q_proj.set_absorbed_col_scale(in_ln)
                    _load_direct_repack(f"{lp}.self_attn.k_proj", layer.k_proj)
                    layer.k_proj.set_absorbed_col_scale(in_ln)
                    _load_direct_repack(f"{lp}.self_attn.v_proj", layer.v_proj)
                    layer.v_proj.set_absorbed_col_scale(in_ln)
                    _load_direct_repack(f"{lp}.self_attn.o_proj", layer.o_proj)

                    # Exact FP32 SVD spectral decomposition via head covariance -> top-85% principal projector
                    head_dim = layer.head_dim
                    wk = _dequantize_split_w4(
                        layer.k_proj.qweight,
                        layer.k_proj.scales,
                        layer.k_proj.biases,
                        layer.num_kv_heads * head_dim,
                        model.hidden_size,
                        torch.float32,
                    ) * in_ln.view(1, -1)
                    wk_heads = wk.view(layer.num_kv_heads, head_dim, model.hidden_size).mean(dim=0)  # (head_dim, H)
                    u_k, evals, _ = torch.linalg.svd(wk_heads @ wk_heads.t(), full_matrices=True)
                    cum_e = torch.cumsum(evals, dim=0) / evals.sum().clamp(min=1e-12)
                    rk = int((cum_e >= tcfg.svd_energy_keep).nonzero(as_tuple=False)[0].item()) + 1 if (cum_e >= tcfg.svd_energy_keep).any() else head_dim
                    ek = float(cum_e[rk - 1].item())
                    p_svd = u_k[:, :rk] @ u_k[:, :rk].t()
                    layer.m_write_k.copy_(p_svd)
                    layer.svd_rank_k = rk
                    layer.svd_energy_k = ek
                    svd_ranks.append(rk)
                    svd_energies.append(ek)
                    del wk, wk_heads, u_k, p_svd, evals, cum_e

                    _load_direct_repack(f"{lp}.mlp.gate_proj", layer.f3_gate)
                    layer.f3_gate.set_absorbed_col_scale(post_ln)
                    _load_direct_repack(f"{lp}.mlp.up_proj", layer.f3_up)
                    layer.f3_up.set_absorbed_col_scale(post_ln)
                    _load_direct_repack(f"{lp}.mlp.down_proj", layer.f3_down)

                if verbose and (i % 8 == 0 or i == num_layers - 1):
                    print(f"[Load:{mode}] Layer {i+1:2d}/{num_layers} processed ({time.perf_counter()-t0:.1f}s)", flush=True)

        if mode == "three_door":
            # Stage 3 Ultra-Freezing: freeze 99.9%+ backbone; keep ONLY Door 2/3 adapter + Krein theta trainable
            model.freeze_backbone_ultra()
            model.translation_stats = {
                "svd_avg_rank_k": float(np.mean(svd_ranks)) if svd_ranks else 0.0,
                "svd_avg_energy_k": float(np.mean(svd_energies)) if svd_energies else 0.0,
                "trainable_bytes": model.trainable_bytes(),
                "trainable_mb": model.trainable_bytes() / (1024.0 * 1024.0),
                "total_params": sum(p.numel() for p in model.parameters()),
                "total_buffers_bytes": sum(b.numel() * b.element_size() for b in model.buffers()),
            }

        model = model.to(device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if verbose:
            print(
                f"[Load:{mode}] Ready on {device} in {time.perf_counter()-t0:.1f}s | "
                f"VRAM={vram_mb():.1f} MB",
                flush=True,
            )
        return model

    def freeze_backbone_ultra(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        if self.mode == "three_door":
            for layer in self.layers:
                layer.door3_alpha.requires_grad = True
                layer.door3_gate_w.requires_grad = True
                layer.door3_gate_b.requires_grad = True
                layer.door3_read_A.requires_grad = True
                layer.door3_read_B.requires_grad = True
                layer.krein_theta.requires_grad = True
                layer.door2_sal_dk.requires_grad = True
                layer.door2_sal_dv.requires_grad = True
                layer.door2_sal_up.requires_grad = True
                layer.door2_sal_b.requires_grad = True

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.trainable_parameters())

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if p.requires_grad:
                out[name] = p.detach().cpu().clone()
        out["door1_median_norm"] = self.door1_median_norm.detach().cpu().clone()
        return out

    def load_adapter_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        cur = dict(self.named_parameters())
        for k, v in sd.items():
            if k == "door1_median_norm":
                self.door1_median_norm.copy_(v.to(self.door1_median_norm.device))
            elif k in cur:
                cur[k].data.copy_(v.to(cur[k].device))

    def _final_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "three_door":
            return rms_norm_param_free(x, self.rms_eps)
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return (y * self.norm.to(x32.dtype)).to(x.dtype)

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        states: Optional[List] = None,
        pos_start: int = 0,
        last_only: bool = False,
        chunk_size: int = 512,
        enable_door1_guard: bool = True,
        detach_states_between_chunks: bool = True,
        keep_c2_x: bool = False,
        inplace_states: bool = False,
    ) -> Tuple[torch.Tensor, List]:
        """Forward streaming through chunked sequences (O(1) memory for Three-Door DSC)."""
        device = self.embed_tokens.qweight.device
        dtype = self.tcfg.compute_dtype
        b, seq_len = input_ids.shape
        states = [None] * self.num_layers if states is None else (states if inplace_states else list(states))

        logits_chunks: List[torch.Tensor] = []
        inv_freq = self.inv_freq.to(device)

        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            ids_c = input_ids[:, start:end].to(device)
            x = self.embed_tokens(ids_c, dtype=dtype)
            if self.mode == "three_door" and enable_door1_guard:
                x, _ = self._door1_anomaly_quarantine(x)

            cos, sin = compute_rope_cos_sin(inv_freq, pos_start + start, end - start, dtype)
            for li, layer in enumerate(self.layers):
                st = states[li]
                states[li] = None  # Release previous chunk's layer-li state as soon as layer finishes
                if self.mode == "three_door":
                    if detach_states_between_chunks and st is not None:
                        st = {
                            k: (
                                {sk: (sv.detach() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
                                if isinstance(v, dict)
                                else (v.detach() if isinstance(v, torch.Tensor) else v)
                            )
                            for k, v in st.items()
                        }
                    x, nst = layer(x, cos, sin, st, pos_start=pos_start + start, keep_c2_x=keep_c2_x)
                else:
                    x, nst = layer(x, cos, sin, st)
                states[li] = nst
                del st

            if (not last_only) or (end == seq_len):
                h_out = self._final_norm(x[:, -1:, :] if last_only else x)
                logits_chunks.append(self.lm_head(h_out))

        logits = logits_chunks[-1] if last_only else torch.cat(logits_chunks, dim=1)
        return logits, states

    def forward_logits_with_c2_grad_tail(
        self,
        prefix_ids: torch.Tensor,
        tail_ids: torch.Tensor,
        needle_slice: Optional[Tuple[int, int]] = None,
        chunk_size: int = 512,
        enable_door1_guard: bool = True,
        use_grad_checkpoint: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stage 4 awakening pass with O(1) Top-S C2 bank and direct Door 2 + Door 3 gradients.

        1. Streams `prefix_ids` in `torch.no_grad()` storing `(c2_k, c2_v, c2_ku)` inside O(1) slots.
        2. Evaluates `tail_ids` with full grad through Door 3 online-softmax readout AND live
           re-scoring of `door2_sal_dk/dv/up/b` across `(c2_ku, c2_v)` slots with per-layer
           activation checkpointing so 32-layer S=2048 backward fits cleanly inside GTX 1080 Ti.
        """
        assert self.mode == "three_door"
        device = self.embed_tokens.qweight.device
        dtype = self.tcfg.compute_dtype
        inv_freq = self.inv_freq.to(device)
        p_len = prefix_ids.shape[1]

        with torch.no_grad():
            _, states = self.forward_logits(
                prefix_ids,
                states=None,
                pos_start=0,
                last_only=True,
                chunk_size=chunk_size,
                enable_door1_guard=enable_door1_guard,
                detach_states_between_chunks=True,
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t_len = tail_ids.shape[1]
        x = self.embed_tokens(tail_ids.to(device), dtype=dtype)
        if enable_door1_guard:
            x, _ = self._door1_anomaly_quarantine(x)
        cos, sin = compute_rope_cos_sin(inv_freq, p_len, t_len, dtype)

        def _make_ckpt_fn(
            layer_mod: ThreeDoorDSC4BitLayer, st_in: Dict[str, Optional[torch.Tensor]], pos_s: int
        ):
            def _fn(x_in: torch.Tensor, cos_in: torch.Tensor, sin_in: torch.Tensor) -> torch.Tensor:
                x_out, _ = layer_mod(x_in, cos_in, sin_in, st_in, pos_start=pos_s, recompute_c2_sal=True)
                return x_out

            return _fn

        d3_norms = []
        for li, layer in enumerate(self.layers):
            st = states[li]
            if use_grad_checkpoint:
                x = grad_checkpoint(_make_ckpt_fn(layer, st, p_len), x, cos, sin, use_reentrant=False)
            else:
                x, _ = layer(x, cos, sin, st, pos_start=p_len, recompute_c2_sal=True)
            d3_norms.append(layer.door3_alpha.abs().mean() + layer.door3_read_B.abs().mean())
        h_out = self._final_norm(x)
        tail_logits = self.lm_head(h_out)
        d3_mag = torch.stack(d3_norms).mean()
        return tail_logits, d3_mag
