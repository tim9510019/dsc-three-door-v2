#!/usr/bin/env python3
"""Direction 11b: Blackwell SM 12.0 Fused Dual-Sector Kernels (FP8 E4M3 + Group-64 INT4),
Single-CUDA-Graph T=1 Decode Engine for Llama-V-JEPA-LM-Qwen3-8B, and Mode B
CPU-Pinned C3-Weight Cold-Archive with Sliced-Stripe Rust GF(2^61-1) Guard.

Strictly non-invasive: does NOT modify any Dir 1-11 files.
Uses Triton 3.6.0 SM 12.0 + Blackwell native FP8 `torch._scaled_mm` + `torch.cuda.CUDAGraph`
(no `nvcc` required).
"""
from __future__ import annotations

import ctypes
import math
import sys
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rust_holographic_guard import (  # noqa: E402
    load_rust_lib,
    pack_u16_to_u64_48bit,
    unpack_u64_48bit_to_u16,
)
from sm120_triton_ops import (  # noqa: E402
    triton_advance_state_t1,
    triton_qknorm_mrope_scatter_t1,
    triton_residual_add_rmsnorm_bf16,
    triton_rmsnorm_door1_bf16,
    triton_swiglu_bf16,
    triton_three_door_flash_decode_t1,
)

FP8_E4M3_MAX = 448.0


# =============================================================================
# 1. Shared O(1) GPU FP8 Workspace & Fast Dynamic Row-Wise FP8 Quantization
# =============================================================================
_FP8_WS_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def get_fp8_workspace(device: torch.device, min_numel: int) -> torch.Tensor:
    """Return a single shared O(1) FP8 E4M3 GPU scratch buffer (<= ~100 MB peak)."""
    dev_idx = int(device.index or 0)
    key = (dev_idx, 0)
    buf = _FP8_WS_CACHE.get(key)
    if buf is None or buf.numel() < min_numel:
        alloc = max(min_numel, 24576 * 4096)  # ~100.6 MB handles largest fused Qwen3 gate+up
        buf = torch.empty((alloc,), device=device, dtype=torch.float8_e4m3fn)
        _FP8_WS_CACHE[key] = buf
    return buf


@triton.jit
def _quant_fp8_rowwise_kernel(
    x_ptr,          # [M, K] bf16
    q_ptr,          # [M, K] fp8_e4m3fn
    sc_ptr,         # [M] float32
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(sc_ptr + row, sc)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        qv = tl.clamp(xv * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * stride_qm + offs * stride_qk, qv, mask=mask)


@triton.jit
def _quant_fp8_rowwise_scaled_kernel(
    x_ptr,          # [M, K] bf16
    inv_s_ptr,      # [K] bf16 (smooth AWQ pre-scale)
    q_ptr,          # [M, K] fp8_e4m3fn
    sc_ptr,         # [M] float32
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(inv_s_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv * sv), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-12)
    inv_sc = 1.0 / sc
    tl.store(sc_ptr + row, sc)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(x_ptr + row * stride_xm + offs * stride_xk, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(inv_s_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        qv = tl.clamp((xv * sv) * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * stride_qm + offs * stride_qk, qv, mask=mask)


def quant_fp8_rowwise_triton(
    x2: torch.Tensor,
    inv_s: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, K = int(x2.shape[0]), int(x2.shape[1])
    q = torch.empty((M, K), device=x2.device, dtype=torch.float8_e4m3fn)
    sc = torch.empty((M, 1), device=x2.device, dtype=torch.float32)
    bk = 1024 if K >= 1024 else 512
    nw = 8 if bk == 1024 else 4
    if inv_s is None:
        _quant_fp8_rowwise_kernel[(M,)](
            x2, q, sc, M, K,
            x2.stride(0), x2.stride(1), q.stride(0), q.stride(1),
            BLOCK_K=bk, num_warps=nw,
        )
    else:
        _quant_fp8_rowwise_scaled_kernel[(M,)](
            x2, inv_s, q, sc, M, K,
            x2.stride(0), x2.stride(1), q.stride(0), q.stride(1),
            BLOCK_K=bk, num_warps=nw,
        )
    return q, sc


# =============================================================================
# 2. Asymmetric Group-64 INT4 Pack/Unpack Helpers (Split-Half-Group Layout)
# =============================================================================
def pack_int4_asym_split_half(
    w: torch.Tensor, group_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] weight into asymmetric INT4 (q in 0..15): w_hat = q * sc + bi."""
    N, K = w.shape
    assert K % group_size == 0 and group_size % 2 == 0
    ng = K // group_size
    hg = group_size // 2
    wf = w.detach().float().view(N, ng, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    rng = (w_max - w_min).clamp_min(1e-8)
    sc = (rng / 15.0).to(torch.bfloat16)
    bi = w_min.to(torch.bfloat16)
    q = torch.clamp(torch.round((wf - bi.float()) / sc.float().clamp_min(1e-12)), 0, 15).to(torch.uint8)
    lo = q[:, :, :hg]
    hi = q[:, :, hg:]
    packed = (lo | (hi << 4)).contiguous().view(N, K // 2)
    return packed, sc.squeeze(-1).contiguous(), bi.squeeze(-1).contiguous()


def unpack_int4_asym_split_half(
    qw: torch.Tensor, sc: torch.Tensor, bi: torch.Tensor, group_size: int = 64, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    N = qw.shape[0]
    K = qw.shape[1] * 2
    ng = K // group_size
    hg = group_size // 2
    pk = qw.view(N, ng, hg)
    scf = sc.to(dtype).unsqueeze(-1)
    bif = bi.to(dtype).unsqueeze(-1)
    lo = (pk & 0x0F).to(dtype) * scf + bif
    hi = ((pk >> 4) & 0x0F).to(dtype) * scf + bif
    return torch.cat([lo, hi], dim=-1).reshape(N, K)


# =============================================================================
# 3. Fused FP8 E4M3 Linear for V-JEPA 2.1 ViT-g & lm_head (Blackwell SM 12.0)
# =============================================================================
class FusedFP8LinearSM120(nn.Module):
    """Row-wise FP8 E4M3 linear using Blackwell native `torch._scaled_mm`."""

    def __init__(self, orig: nn.Linear, add_bias: bool = True):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        w = orig.weight.detach().float()
        sw = (w.abs().amax(dim=-1, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12)  # [N, 1]
        wq = torch.clamp(w / sw, -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()  # [N, K]
        self.register_buffer("w_fp8", wq)
        self.register_buffer("w_scale", sw.t().contiguous().to(torch.float32))  # [1, N]
        if add_bias and orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(self.w_fp8.numel() * 1 + self.w_scale.numel() * 4 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = int(orig_shape[-1])
        x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
        xq, sx = quant_fp8_rowwise_triton(x2)
        y = torch._scaled_mm(
            xq, self.w_fp8.t(),
            scale_a=sx, scale_b=self.w_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)


# =============================================================================
# 4. Triton Fused Dual-Sector Kernels (Prefill Unpack->FP8 + Decode GEMV)
# =============================================================================
@triton.jit
def _dual_sector_unpack_to_fp8_kernel(
    qw_ptr,         # [N, K//2] uint8 (split-half group-64)
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    w_scale_ptr,    # [N] float32 (precomputed row amax / 448.0)
    out_ptr,        # [N, K] fp8_e4m3fn
    N, K,
    stride_qwn, stride_qwk,
    stride_scn, stride_sck,
    stride_on, stride_ok,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, HALF_G)
    mask_n = offs_n < N

    pk = tl.load(
        qw_ptr + offs_n[:, None] * stride_qwn + (pid_g * HALF_G + offs_h[None, :]) * stride_qwk,
        mask=mask_n[:, None],
        other=0,
    )
    sc = tl.load(sc_ptr + offs_n * stride_scn + pid_g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
    bi = tl.load(bi_ptr + offs_n * stride_scn + pid_g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
    inv_wsc = 1.0 / tl.maximum(tl.load(w_scale_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32), 1e-12)

    w_lo = ((pk & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]) * inv_wsc[:, None]
    w_hi = (((pk >> 4) & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]) * inv_wsc[:, None]

    q_lo = tl.clamp(w_lo, -448.0, 448.0).to(tl.float8e4nv)
    q_hi = tl.clamp(w_hi, -448.0, 448.0).to(tl.float8e4nv)

    k_lo = pid_g * GROUP_SIZE + offs_h
    k_hi = k_lo + HALF_G
    tl.store(out_ptr + offs_n[:, None] * stride_on + k_lo[None, :] * stride_ok, q_lo, mask=mask_n[:, None])
    tl.store(out_ptr + offs_n[:, None] * stride_on + k_hi[None, :] * stride_ok, q_hi, mask=mask_n[:, None])


@triton.jit
def _scatter_hot_cols_to_fp8_kernel(
    w_hot_ptr,      # [N, K_hot] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_scale_ptr,    # [N] float32
    out_ptr,        # [N, K] fp8_e4m3fn
    N, K_hot,
    stride_hn, stride_hh,
    stride_on, stride_ok,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    col = tl.load(hot_idx_ptr + pid_h)
    hv = tl.load(w_hot_ptr + offs_n * stride_hn + pid_h * stride_hh, mask=mask_n, other=0.0).to(tl.float32)
    inv_wsc = 1.0 / tl.maximum(tl.load(w_scale_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32), 1e-12)
    qh = tl.clamp(hv * inv_wsc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_ptr + offs_n * stride_on + col * stride_ok, qh, mask=mask_n)


@triton.jit
def _dual_sector_gemv_sm120_kernel(
    x_ptr,          # [K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8 (split-half group-64)
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16 (optional)
    y_ptr,          # [N] bf16
    N, K,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
):
    """Single-launch fused dual-sector GEMV (Group-64 asym INT4 W_- + BF16 hot W_+ + AWQ inv_s).
    Zero intermediate BF16 materialization, zero 2x kernel launch!
    """
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_h = tl.arange(0, HALF_G)
    offs_bg = tl.arange(0, BLOCK_G)

    num_groups = K // GROUP_SIZE
    stride_qwn = K // 2
    stride_scn = num_groups
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    # Stream cold INT4 W_- with coalesced BLOCK_G groups per iteration
    for g0 in range(0, num_groups, BLOCK_G):
        g_idx = g0 + offs_bg  # [BLOCK_G]
        # Flattened k_lo / k_hi indices: [BLOCK_G * HALF_G]
        k_lo = (g_idx[:, None] * GROUP_SIZE + offs_h[None, :])  # [BLOCK_G, HALF_G]
        k_hi = k_lo + HALF_G
        pk_off = (g_idx[:, None] * HALF_G + offs_h[None, :])    # [BLOCK_G, HALF_G]

        x_lo = tl.load(x_ptr + k_lo).to(tl.float32)
        x_hi = tl.load(x_ptr + k_hi).to(tl.float32)
        if HAS_INV_S:
            x_lo = x_lo * tl.load(inv_s_ptr + k_lo).to(tl.float32)
            x_hi = x_hi * tl.load(inv_s_ptr + k_hi).to(tl.float32)

        # Algebraic factoring per group: sum(x * (q*sc + bi)) = sc * sum(x*q) + bi * sum(x)
        x_sum = tl.sum(x_lo + x_hi, axis=1)  # [BLOCK_G]

        for ri in tl.static_range(0, ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + ri
            if row < N:
                pk = tl.load(qw_ptr + row * stride_qwn + pk_off)
                q_lo = (pk & 0x0F).to(tl.float32)
                q_hi = ((pk >> 4) & 0x0F).to(tl.float32)
                sc = tl.load(sc_ptr + row * stride_scn + g_idx).to(tl.float32)
                bi = tl.load(bi_ptr + row * stride_scn + g_idx).to(tl.float32)
                g_dot = tl.sum(q_lo * x_lo + q_hi * x_hi, axis=1)  # [BLOCK_G]
                r_sum = tl.sum(g_dot * sc + x_sum * bi, axis=0)
                acc = tl.where(tl.arange(0, ROWS_PER_PROG) == ri, acc + r_sum, acc)

    # Fused hot-sector W_+ (BF16) accumulation in the EXACT SAME kernel launch!
    if K_HOT > 0:
        for h0 in range(0, K_HOT, HOT_BLOCK):
            oh = h0 + tl.arange(0, HOT_BLOCK)
            mh = oh < K_HOT
            col = tl.load(hot_idx_ptr + oh, mask=mh, other=0)
            xh = tl.load(x_ptr + col, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                xh = xh * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            wh = tl.load(
                w_hot_ptr + offs_n[:, None] * K_HOT + oh[None, :],
                mask=mask_n[:, None] & mh[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wh * xh[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _dual_sector_gemv_vec_kernel(
    x_ptr,          # [K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16
    y_ptr,          # [N] bf16
    N, K,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    HOT_BLOCK: tl.constexpr,
):
    """High-bandwidth 2D-vectorized single-launch dual-sector GEMV (all ROWS_PER_PROG loaded in parallel)."""
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_h = tl.arange(0, HALF_G)
    num_groups = K // GROUP_SIZE
    stride_qwn = K // 2
    stride_scn = num_groups
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    for g in range(0, num_groups):
        k_lo = g * GROUP_SIZE + offs_h
        k_hi = k_lo + HALF_G
        x_lo = tl.load(x_ptr + k_lo).to(tl.float32)
        x_hi = tl.load(x_ptr + k_hi).to(tl.float32)
        if HAS_INV_S:
            x_lo = x_lo * tl.load(inv_s_ptr + k_lo).to(tl.float32)
            x_hi = x_hi * tl.load(inv_s_ptr + k_hi).to(tl.float32)
        x_sum = tl.sum(x_lo + x_hi, axis=0)
        pk = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_h[None, :]),
            mask=mask_n[:, None],
            other=0,
        )
        sc = tl.load(sc_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
        bi = tl.load(bi_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
        q_lo = (pk & 0x0F).to(tl.float32)
        q_hi = ((pk >> 4) & 0x0F).to(tl.float32)
        g_dot = tl.sum(q_lo * x_lo[None, :] + q_hi * x_hi[None, :], axis=1)
        acc += g_dot * sc + x_sum * bi

    if K_HOT > 0:
        for h0 in range(0, K_HOT, HOT_BLOCK):
            oh = h0 + tl.arange(0, HOT_BLOCK)
            mh = oh < K_HOT
            col = tl.load(hot_idx_ptr + oh, mask=mh, other=0)
            xh = tl.load(x_ptr + col, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                xh = xh * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            wh = tl.load(
                w_hot_ptr + offs_n[:, None] * K_HOT + oh[None, :],
                mask=mask_n[:, None] & mh[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wh * xh[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _dual_sector_gemv_1warp_u32_kernel(
    x_ptr,          # [K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8  -> viewed as [N, K//8] uint32
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16
    y_ptr,          # [N] bf16
    N, K,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    UNROLL_G: tl.constexpr,
):
    """Blackwell SM 12.0 coalesced u32-packed dual-sector GEMV (group_size=64, 4 bytes/lane => 8 weights/lane)."""
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_b = tl.arange(0, 32)  # 32 bytes per group-64 -> 100% coalesced warp transaction!
    num_g = K // 64
    stride_qwn = K // 2
    stride_scn = num_g
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    for g0 in range(0, num_g, UNROLL_G):
        for gi in tl.static_range(0, UNROLL_G):
            g = g0 + gi
            if g < num_g:
                kl = g * 64 + offs_b
                kh = kl + 32
                xl = tl.load(x_ptr + kl).to(tl.float32)
                xh = tl.load(x_ptr + kh).to(tl.float32)
                if HAS_INV_S:
                    xl = xl * tl.load(inv_s_ptr + kl).to(tl.float32)
                    xh = xh * tl.load(inv_s_ptr + kh).to(tl.float32)
                xsum = tl.sum(xl + xh, axis=0)
                pk = tl.load(qw_ptr + offs_n[:, None] * stride_qwn + (g * 32 + offs_b[None, :]), mask=mask_n[:, None], other=0)
                sc = tl.load(sc_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
                bi = tl.load(bi_ptr + offs_n * stride_scn + g, mask=mask_n, other=0.0).to(tl.float32)
                ql = (pk & 0x0F).to(tl.float32)
                qh = ((pk >> 4) & 0x0F).to(tl.float32)
                acc += tl.sum(ql * xl[None, :] + qh * xh[None, :], axis=1) * sc + xsum * bi

    if K_HOT > 0:
        oh = tl.arange(0, 64)
        for h0 in range(0, K_HOT, 64):
            h_idx = h0 + oh
            mh = h_idx < K_HOT
            col = tl.load(hot_idx_ptr + h_idx, mask=mh, other=0)
            xv = tl.load(x_ptr + col, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                xv = xv * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            wh = tl.load(w_hot_ptr + offs_n[:, None] * K_HOT + h_idx[None, :], mask=mask_n[:, None] & mh[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(wh * xv[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


# Fast Triton W4A16+Hot GEMV launcher (supports both M==1 and small M<=32)
def _launch_dual_sector_gemv(
    x2: torch.Tensor,
    inv_s: Optional[torch.Tensor],
    qw_u4: torch.Tensor,
    sc: torch.Tensor,
    bi: torch.Tensor,
    hot_idx: torch.Tensor,
    w_hot: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    rows_per_prog: int = 4,
    num_warps: int = 4,
    num_stages: int = 2,
    use_u32_unroll: bool = False,
) -> None:
    M, K = int(x2.shape[0]), int(x2.shape[1])
    N = int(qw_u4.shape[0])
    k_hot = int(hot_idx.numel())
    has_inv = inv_s is not None
    has_bias = bias is not None
    is_ptr = inv_s if has_inv else x2
    b_ptr = bias if has_bias else out
    hot_blk = 64 if k_hot >= 64 else max(16, triton.next_power_of_2(max(1, k_hot)))
    grid = (triton.cdiv(N, rows_per_prog),)
    for m in range(M):
        if use_u32_unroll:
            _dual_sector_gemv_1warp_u32_kernel[grid](
                x2[m], is_ptr, qw_u4, sc, bi, hot_idx, w_hot, b_ptr, out[m],
                N, K,
                K_HOT=k_hot, HAS_INV_S=has_inv, HAS_BIAS=has_bias,
                ROWS_PER_PROG=rows_per_prog, UNROLL_G=4,
                num_warps=num_warps, num_stages=num_stages,
            )
        else:
            _dual_sector_gemv_vec_kernel[grid](
                x2[m], is_ptr, qw_u4, sc, bi, hot_idx, w_hot, b_ptr, out[m],
                N, K,
                K_HOT=k_hot, HAS_INV_S=has_inv, HAS_BIAS=has_bias,
                GROUP_SIZE=64, HALF_G=32,
                ROWS_PER_PROG=rows_per_prog, HOT_BLOCK=hot_blk,
                num_warps=num_warps, num_stages=num_stages,
            )


def _dual_sector_unpack_to_fp8_ws(
    qw_u4: torch.Tensor,
    sc: torch.Tensor,
    bi: torch.Tensor,
    hot_idx: torch.Tensor,
    w_hot: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    out_ws: torch.Tensor,
) -> torch.Tensor:
    """Materialize dual-sector weight directly into ONE shared FP8 E4M3 workspace (no BF16 intermediate!)."""
    N = int(qw_u4.shape[0])
    K = int(qw_u4.shape[1]) * 2
    ng = K // 64
    w_fp8 = out_ws[: N * K].view(N, K)
    bn = 16
    grid = (triton.cdiv(N, bn), ng)
    _dual_sector_unpack_to_fp8_kernel[grid](
        qw_u4, sc, bi, w_fp8_scale, w_fp8,
        N, K,
        qw_u4.stride(0), qw_u4.stride(1),
        sc.stride(0), sc.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        GROUP_SIZE=64, HALF_G=32, BLOCK_N=bn,
        num_warps=4, num_stages=2,
    )
    k_hot = int(hot_idx.numel())
    if k_hot > 0:
        bn_h = 64
        _scatter_hot_cols_to_fp8_kernel[(triton.cdiv(N, bn_h), k_hot)](
            w_hot, hot_idx, w_fp8_scale, w_fp8,
            N, k_hot,
            w_hot.stride(0), w_hot.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            BLOCK_N=bn_h, num_warps=4,
        )
    return w_fp8


# =============================================================================
# 5. FusedDualSectorLinearSM120 (S5 Hot BF16 W_+ + Cold Asym INT4 g=64 W_-)
# =============================================================================
class FusedDualSectorLinearSM120(nn.Module):
    """Unified dual-sector linear with smooth AWQ `inv_s`, hot BF16 `W_+` channels,
    and cold asymmetric group-64 INT4 `W_-`.

    - Prefill (`M > 32`): single-pass unpack directly to shared FP8 E4M3 workspace +
      Blackwell native `torch._scaled_mm` (zero BF16 materialization, faster than BF16 W0!).
    - Decode (`M <= 32`): single-launch fused Triton GEMV streaming `W_-` INT4 and `W_+` BF16
      into the same FP32 register accumulator!
    """

    def __init__(
        self,
        weight: torch.Tensor,
        hot_idx: torch.Tensor,
        inv_s: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 64,
    ):
        super().__init__()
        N, K = int(weight.shape[0]), int(weight.shape[1])
        assert K % group_size == 0 and group_size == 64
        self.in_features = K
        self.out_features = N
        self.group_size = group_size

        wf = weight.detach().float()
        if inv_s is not None:
            s_vec = (1.0 / inv_s.detach().float().clamp_min(1e-8)).view(1, K)
            wf = wf * s_vec  # fold smooth scale s into W so runtime does (x * inv_s) @ (W * s)^T
            self.register_buffer("inv_s", inv_s.detach().to(torch.bfloat16).contiguous())
        else:
            self.inv_s = None

        # Precompute row-wise FP8 scale on folded W (zero runtime amax reduction!)
        w_sc = (wf.abs().amax(dim=-1, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12).to(torch.float32)  # [N, 1]
        self.register_buffer("w_fp8_scale", w_sc.t().contiguous())  # [1, N]

        # Extract hot sector W_+ (BF16) and zero those columns in W_- before INT4 packing
        hi = hot_idx.detach().to(torch.int32).contiguous()
        hi_l = hi.to(torch.int64)
        k_hot = int(hi.numel())
        if k_hot > 0:
            w_hot = wf.index_select(1, hi_l).to(torch.bfloat16).contiguous()
            w_cold = wf.clone()
            w_cold.index_fill_(1, hi_l, 0.0)
        else:
            w_hot = torch.empty((N, 0), device=weight.device, dtype=torch.bfloat16)
            w_cold = wf

        qw, sc, bi = pack_int4_asym_split_half(w_cold, group_size=group_size)
        self.register_buffer("hot_idx", hi)
        self.register_buffer("w_hot", w_hot)
        self.register_buffer("qw_u4", qw)
        self.register_buffer("sc", sc)
        self.register_buffer("bi", bi)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

        # Transient staging views for Mode B CPU C3-Weight async offload
        self._staged_qw_u4: Optional[torch.Tensor] = None
        self._staged_sc: Optional[torch.Tensor] = None
        self._staged_bi: Optional[torch.Tensor] = None
        self.cold_bypass: bool = False
        self.gemv_rows_per_prog: int = 8
        self.gemv_num_warps: int = 4
        self.gemv_num_stages: int = 2
        self.gemv_use_u32: bool = False

    @classmethod
    def from_linear(
        cls,
        orig: nn.Linear,
        hot_idx: torch.Tensor,
        inv_s: Optional[torch.Tensor] = None,
        group_size: int = 64,
    ) -> "FusedDualSectorLinearSM120":
        return cls(orig.weight, hot_idx=hot_idx, inv_s=inv_s, bias=orig.bias, group_size=group_size)

    @classmethod
    def fuse_list(cls, mods: Sequence["FusedDualSectorLinearSM120"]) -> "FusedDualSectorLinearSM120":
        """Vertically fuse multiple FusedDualSectorLinearSM120 sharing the same `inv_s` and `hot_idx`."""
        ref = mods[0]
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = ref.in_features
        obj.out_features = sum(m.out_features for m in mods)
        obj.group_size = ref.group_size
        obj.register_buffer("inv_s", ref.inv_s.clone() if ref.inv_s is not None else None)
        obj.register_buffer("hot_idx", ref.hot_idx.clone())
        obj.register_buffer("w_fp8_scale", torch.cat([m.w_fp8_scale for m in mods], dim=1).contiguous())
        obj.register_buffer("w_hot", torch.cat([m.w_hot for m in mods], dim=0).contiguous())
        obj.register_buffer("qw_u4", torch.cat([m.qw_u4 for m in mods], dim=0).contiguous())
        obj.register_buffer("sc", torch.cat([m.sc for m in mods], dim=0).contiguous())
        obj.register_buffer("bi", torch.cat([m.bi for m in mods], dim=0).contiguous())
        if any(m.bias is not None for m in mods):
            b_list = [m.bias if m.bias is not None else torch.zeros((m.out_features,), device=ref.qw_u4.device, dtype=torch.bfloat16) for m in mods]
            obj.register_buffer("bias", torch.cat(b_list, dim=0).contiguous())
        else:
            obj.bias = None
        obj._staged_qw_u4 = None
        obj._staged_sc = None
        obj._staged_bi = None
        obj.cold_bypass = False
        obj.gemv_rows_per_prog = ref.gemv_rows_per_prog
        obj.gemv_num_warps = ref.gemv_num_warps
        obj.gemv_num_stages = ref.gemv_num_stages
        obj.gemv_use_u32 = ref.gemv_use_u32
        return obj

    def nbytes_hot(self) -> int:
        return int(
            self.w_hot.numel() * 2
            + self.hot_idx.numel() * 4
            + (self.inv_s.numel() * 2 if self.inv_s is not None else 0)
            + self.w_fp8_scale.numel() * 4
            + (self.bias.numel() * 2 if self.bias is not None else 0)
        )

    def nbytes_cold(self) -> int:
        return int(self.qw_u4.numel() * 1 + self.sc.numel() * 2 + self.bi.numel() * 2)

    def nbytes_weight(self) -> int:
        return self.nbytes_hot() + self.nbytes_cold()

    def forward_into(self, x2: torch.Tensor, out: torch.Tensor) -> None:
        """Graph-safe single-launch T=1 (or small M) decode writing directly into `out`."""
        qu = self._staged_qw_u4 if self._staged_qw_u4 is not None else self.qw_u4
        sc = self._staged_sc if self._staged_sc is not None else self.sc
        bi = self._staged_bi if self._staged_bi is not None else self.bi
        if self.cold_bypass:
            xs = x2 * self.inv_s if self.inv_s is not None else x2
            xh = xs.index_select(1, self.hot_idx.to(torch.int64))
            torch.mm(xh, self.w_hot.t(), out=out)
            if self.bias is not None:
                out.add_(self.bias)
            return
        _launch_dual_sector_gemv(
            x2, self.inv_s, qu, sc, bi, self.hot_idx, self.w_hot, self.bias, out,
            rows_per_prog=self.gemv_rows_per_prog,
            num_warps=self.gemv_num_warps,
            num_stages=self.gemv_num_stages,
            use_u32_unroll=self.gemv_use_u32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = int(orig_shape[-1])
        x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
        M = int(x2.shape[0])

        if self.cold_bypass:
            xs = x2 * self.inv_s if self.inv_s is not None else x2
            xh = xs.index_select(1, self.hot_idx.to(torch.int64))
            y = F.linear(xh, self.w_hot, self.bias)
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)

        qu = self._staged_qw_u4 if self._staged_qw_u4 is not None else self.qw_u4
        sc = self._staged_sc if self._staged_sc is not None else self.sc
        bi = self._staged_bi if self._staged_bi is not None else self.bi

        if M <= 16:
            y = torch.empty((M, self.out_features), device=x.device, dtype=torch.bfloat16)
            _launch_dual_sector_gemv(
                x2, self.inv_s, qu, sc, bi, self.hot_idx, self.w_hot, self.bias, y,
                rows_per_prog=self.gemv_rows_per_prog,
                num_warps=self.gemv_num_warps,
                num_stages=self.gemv_num_stages,
                use_u32_unroll=self.gemv_use_u32,
            )
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)

        # Prefill: unpack directly to shared O(1) FP8 workspace -> Blackwell native _scaled_mm!
        ws = get_fp8_workspace(x.device, self.out_features * K)
        w_fp8 = _dual_sector_unpack_to_fp8_ws(
            qu, sc, bi, self.hot_idx, self.w_hot, self.w_fp8_scale.view(-1), ws
        )
        xq, sx = quant_fp8_rowwise_triton(x2, inv_s=self.inv_s)
        y = torch._scaled_mm(
            xq, w_fp8.t(),
            scale_a=sx, scale_b=self.w_fp8_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)


class _FusedSliceView(nn.Module):
    """Lightweight view forwarding through a fused QKV/GateUp `FusedDualSectorLinearSM120` slice."""

    def __init__(self, fused: FusedDualSectorLinearSM120, row_start: int, row_end: int):
        super().__init__()
        self._fused_ref = weakref.ref(fused)
        self.row_start = int(row_start)
        self.row_end = int(row_end)
        self.out_features = self.row_end - self.row_start
        self.in_features = fused.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self._fused_ref()
        assert f is not None
        return f(x)[..., self.row_start : self.row_end]


def fuse_s5_qwen3_projections(model: nn.Module) -> int:
    """Fuse [q,k,v] -> `_fused_qkv` and [gate,up] -> `_fused_gu` on every Qwen3 layer (7 -> 4 launches/layer!)."""
    layers = model.language_model.model.layers
    n_fused = 0
    for layer in layers:
        if hasattr(layer, "_fused_qkv"):
            continue
        attn = layer.self_attn
        if (
            isinstance(attn.q_proj, FusedDualSectorLinearSM120)
            and isinstance(attn.k_proj, FusedDualSectorLinearSM120)
            and isinstance(attn.v_proj, FusedDualSectorLinearSM120)
        ):
            fq = FusedDualSectorLinearSM120.fuse_list([attn.q_proj, attn.k_proj, attn.v_proj])
            nq, nk, nv = attn.q_proj.out_features, attn.k_proj.out_features, attn.v_proj.out_features
            layer._fused_qkv = fq
            # Keep standalone slices for standard HF eager forward; free duplicate raw buffers!
            attn.q_proj = _FusedSliceView(fq, 0, nq)
            attn.k_proj = _FusedSliceView(fq, nq, nq + nk)
            attn.v_proj = _FusedSliceView(fq, nq + nk, nq + nk + nv)
            n_fused += 1
        mlp = layer.mlp
        if (
            isinstance(mlp.gate_proj, FusedDualSectorLinearSM120)
            and isinstance(mlp.up_proj, FusedDualSectorLinearSM120)
        ):
            fg = FusedDualSectorLinearSM120.fuse_list([mlp.gate_proj, mlp.up_proj])
            ng, nu = mlp.gate_proj.out_features, mlp.up_proj.out_features
            layer._fused_gu = fg
            mlp.gate_proj = _FusedSliceView(fg, 0, ng)
            mlp.up_proj = _FusedSliceView(fg, ng, ng + nu)
            n_fused += 1
    # Note: make Qwen3 eager attention compute QKV in ONE shot via pre-hook if needed!
    torch.cuda.empty_cache()
    return n_fused


def install_fused_eager_hooks(model: nn.Module) -> List[Any]:
    """Ensure eager HF `Qwen3Attention` / `Qwen3MLP` call `_fused_qkv` and `_fused_gu` ONCE per layer."""
    handles: List[Any] = []
    layers = model.language_model.model.layers

    def _make_cached_qkv(fq: FusedDualSectorLinearSM120, nq: int, nk: int, nv: int):
        cache: Dict[str, Any] = {"x": None, "y": None}

        def _pre(mod, inp):
            cache["x"] = inp[0]
            cache["y"] = fq(inp[0])

        class _CachedSlice(nn.Module):
            def __init__(self, r0: int, r1: int):
                super().__init__()
                self.r0, self.r1 = r0, r1
                self.out_features = r1 - r0
                self.in_features = fq.in_features

            def forward(self, x):
                y = cache["y"] if (cache["y"] is not None and cache["x"] is x) else fq(x)
                return y[..., self.r0 : self.r1]

        return _pre, _CachedSlice(0, nq), _CachedSlice(nq, nq + nk), _CachedSlice(nq + nk, nq + nk + nv)

    def _make_cached_gu(fg: FusedDualSectorLinearSM120, ng: int, nu: int):
        cache: Dict[str, Any] = {"x": None, "y": None}

        def _pre(mod, inp):
            cache["x"] = inp[0]
            cache["y"] = fg(inp[0])

        class _CachedSlice(nn.Module):
            def __init__(self, r0: int, r1: int):
                super().__init__()
                self.r0, self.r1 = r0, r1
                self.out_features = r1 - r0
                self.in_features = fg.in_features

            def forward(self, x):
                y = cache["y"] if (cache["y"] is not None and cache["x"] is x) else fg(x)
                return y[..., self.r0 : self.r1]

        return _pre, _CachedSlice(0, ng), _CachedSlice(ng, ng + nu)

    for layer in layers:
        if hasattr(layer, "_fused_qkv") and isinstance(layer.self_attn.q_proj, _FusedSliceView):
            fq = layer._fused_qkv
            nq = layer.self_attn.q_proj.out_features
            nk = layer.self_attn.k_proj.out_features
            nv = layer.self_attn.v_proj.out_features
            fn_pre, sq, sk, sv = _make_cached_qkv(fq, nq, nk, nv)
            # Trigger on norm output just inside attention via q_proj cache? Easier: wrap forward of q/k/v sequentially!
            _cache = {"y": None}

            def _q_fwd(x, _fq=fq, _c=_cache, _nq=nq):
                y = _fq(x)
                _c["y"] = y
                return y[..., :_nq]

            def _k_fwd(x, _c=_cache, _nq=nq, _nk=nk):
                return _c["y"][..., _nq : _nq + _nk]

            def _v_fwd(x, _c=_cache, _nq=nq, _nk=nk, _nv=nv):
                out = _c["y"][..., _nq + _nk : _nq + _nk + _nv]
                _c["y"] = None
                return out

            layer.self_attn.q_proj.forward = _q_fwd  # type: ignore[assignment]
            layer.self_attn.k_proj.forward = _k_fwd  # type: ignore[assignment]
            layer.self_attn.v_proj.forward = _v_fwd  # type: ignore[assignment]

        if hasattr(layer, "_fused_gu") and isinstance(layer.mlp.gate_proj, _FusedSliceView):
            fg = layer._fused_gu
            ng = layer.mlp.gate_proj.out_features
            nu = layer.mlp.up_proj.out_features
            _cg = {"y": None}

            def _g_fwd(x, _fg=fg, _c=_cg, _ng=ng):
                y = _fg(x)
                _c["y"] = y
                return y[..., :_ng]

            def _u_fwd(x, _c=_cg, _ng=ng, _nu=nu):
                out = _c["y"][..., _ng : _ng + _nu]
                _c["y"] = None
                return out

            layer.mlp.gate_proj.forward = _g_fwd  # type: ignore[assignment]
            layer.mlp.up_proj.forward = _u_fwd  # type: ignore[assignment]
    return handles


# =============================================================================
# 6. Single-CUDA-Graph T=1 Decode Engine for S5 JEPA-Qwen3-8B (SM 12.0)
# =============================================================================
class JepaBlackwellFastDecodeEngine:
    """Single-CUDA-Graph 36-layer T=1 decode engine for S5-fused Llama-V-JEPA-LM-Qwen3-8B.

    Reuses `sm120_triton_ops.py` read-only for RMSNorm, QK-Norm+RoPE, Flash Decode, SwiGLU,
    and executes `FusedDualSectorLinearSM120.forward_into()` inside the SAME CUDA Graph!
    """

    def __init__(
        self,
        jepa_model: nn.Module,
        max_p_slots: int = 1280,
        max_c2_eff: int = 4096,
        p_splits: int = 4,
        c2_splits: int = 8,
        block_n: int = 64,
    ) -> None:
        self.model = jepa_model
        self.lm = jepa_model.language_model
        self.text_cfg = self.lm.config
        self.device = next(self.lm.parameters()).device if any(True for _ in self.lm.parameters()) else torch.device("cuda:0")
        self.dtype = torch.bfloat16

        self.num_layers = int(self.text_cfg.num_hidden_layers)
        self.hidden_size = int(self.text_cfg.hidden_size)
        self.num_heads = int(self.text_cfg.num_attention_heads)
        self.num_kv_heads = int(self.text_cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.text_cfg, "head_dim", self.hidden_size // self.num_heads))
        self.n_rep = self.num_heads // self.num_kv_heads
        self.inter_size = int(self.text_cfg.intermediate_size)
        self.vocab_size = int(self.text_cfg.vocab_size)
        self.rms_eps = float(self.text_cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.max_p_slots = int(max_p_slots)
        self.max_c2_eff = int(max_c2_eff)
        self.p_splits = int(p_splits)
        self.c2_splits = int(c2_splits)
        self.block_n = int(block_n)

        # Static KV cache buffers (single 1-layer scratch for unused 1D-RoPE kp saves ~140 MB VRAM!)
        self.p_k_buf = torch.zeros((self.num_layers, self.num_kv_heads, self.max_p_slots, self.head_dim), device=self.device, dtype=self.dtype)
        self.p_v_buf = torch.zeros_like(self.p_k_buf)
        self._p_kp_scratch = torch.empty((self.num_kv_heads, self.max_p_slots, self.head_dim), device=self.device, dtype=self.dtype)
        self.c2_k_buf = torch.zeros((self.num_layers, self.num_kv_heads, self.max_c2_eff, self.head_dim), device=self.device, dtype=self.dtype)
        self.c2_v_buf = torch.zeros_like(self.c2_k_buf)

        # Shared activation buffers
        self.x_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.norm_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.qkv_buf = torch.empty((1, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim), device=self.device, dtype=self.dtype)
        self.q_buf = torch.empty((self.num_heads, self.head_dim), device=self.device, dtype=self.dtype)
        self.attn_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.o_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.gu_buf = torch.empty((1, 2 * self.inter_size), device=self.device, dtype=self.dtype)
        self.swiglu_buf = torch.empty((1, self.inter_size), device=self.device, dtype=self.dtype)
        self.mlp_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.logits_buf = torch.empty((1, self.vocab_size), device=self.device, dtype=self.dtype)
        self.mid_o_buf = torch.empty((self.num_kv_heads, self.p_splits + self.c2_splits, self.n_rep, self.head_dim), device=self.device, dtype=torch.float32)
        self.mid_lse_buf = torch.empty((self.num_kv_heads, self.p_splits + self.c2_splits, self.n_rep), device=self.device, dtype=torch.float32)

        # Graph-safe 1-element scalar pointers
        self.tok_id_buf = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.pos_seq_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.pos_rope_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.p_len_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.c2_lens_buf = torch.zeros((self.num_layers, 1), device=self.device, dtype=torch.int32)

        self.inv_freq_half = self.lm.model.rotary_emb.inv_freq.detach().to(device=self.device, dtype=torch.float32).contiguous()
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._base_p_len: int = 0
        self._base_pos_seq: int = 0

    def _run_embed_lookup(self) -> None:
        emb_m = self.lm.model.embed_tokens
        if hasattr(emb_m, "qweight") and hasattr(emb_m, "scales"):
            q = torch.index_select(emb_m.qweight, 0, self.tok_id_buf).to(self.dtype)
            s = torch.index_select(emb_m.scales, 0, self.tok_id_buf)
            torch.mul(q, s, out=self.x_buf)
        else:
            torch.index_select(emb_m.weight, 0, self.tok_id_buf, out=self.x_buf)

    def _run_lm_head(self) -> None:
        head = self.lm.lm_head
        if isinstance(head, FusedFP8LinearSM120):
            xq, sx = quant_fp8_rowwise_triton(self.norm_buf)
            y = torch._scaled_mm(xq, head.w_fp8.t(), scale_a=sx, scale_b=head.w_scale, bias=head.bias, out_dtype=torch.bfloat16)
            self.logits_buf.copy_(y)
        else:
            torch.mm(self.norm_buf, head.weight.t(), out=self.logits_buf)

    def _run_graph_body(self) -> None:
        self._run_embed_lookup()
        layers = self.lm.model.layers
        for li in range(self.num_layers):
            layer = layers[li]
            attn = layer.self_attn
            triton_rmsnorm_door1_bf16(self.x_buf, layer.input_layernorm.weight, self.norm_buf, eps=self.rms_eps, door1_enabled=False)

            if hasattr(layer, "_fused_qkv"):
                layer._fused_qkv.forward_into(self.norm_buf, self.qkv_buf)
            else:
                q_n = self.num_heads * self.head_dim
                kv_n = self.num_kv_heads * self.head_dim
                torch.mm(self.norm_buf, attn.q_proj.weight.t(), out=self.qkv_buf[:, :q_n])
                torch.mm(self.norm_buf, attn.k_proj.weight.t(), out=self.qkv_buf[:, q_n : q_n + kv_n])
                torch.mm(self.norm_buf, attn.v_proj.weight.t(), out=self.qkv_buf[:, q_n + kv_n :])

            triton_qknorm_mrope_scatter_t1(
                self.qkv_buf[0],
                attn.q_norm.weight,
                attn.k_norm.weight,
                self.inv_freq_half,
                self.pos_rope_buf,
                self.p_len_buf,
                self.q_buf,
                self.p_k_buf[li],
                self.p_v_buf[li],
                self._p_kp_scratch,
                eps=self.rms_eps,
            )

            triton_three_door_flash_decode_t1(
                self.q_buf,
                self.p_k_buf[li],
                self.p_v_buf[li],
                self.p_len_buf,
                self.c2_k_buf[li],
                self.c2_v_buf[li],
                self.c2_lens_buf[li],
                self.mid_o_buf,
                self.mid_lse_buf,
                self.attn_out_buf[0],
                scale=self.scale,
                p_splits=self.p_splits,
                c2_splits=self.c2_splits,
                block_n=self.block_n,
            )

            if isinstance(attn.o_proj, FusedDualSectorLinearSM120):
                attn.o_proj.forward_into(self.attn_out_buf, self.o_buf)
            else:
                torch.mm(self.attn_out_buf, attn.o_proj.weight.t(), out=self.o_buf)

            triton_residual_add_rmsnorm_bf16(self.x_buf, self.o_buf, layer.post_attention_layernorm.weight, self.norm_buf, eps=self.rms_eps)

            if hasattr(layer, "_fused_gu"):
                layer._fused_gu.forward_into(self.norm_buf, self.gu_buf)
            else:
                torch.mm(self.norm_buf, layer.mlp.gate_proj.weight.t(), out=self.gu_buf[:, : self.inter_size])
                torch.mm(self.norm_buf, layer.mlp.up_proj.weight.t(), out=self.gu_buf[:, self.inter_size :])

            triton_swiglu_bf16(self.gu_buf[0], self.swiglu_buf[0], inter_size=self.inter_size, use_j_parity=False)

            if isinstance(layer.mlp.down_proj, FusedDualSectorLinearSM120):
                layer.mlp.down_proj.forward_into(self.swiglu_buf, self.mlp_out_buf)
            else:
                torch.mm(self.swiglu_buf, layer.mlp.down_proj.weight.t(), out=self.mlp_out_buf)

            self.x_buf.add_(self.mlp_out_buf)

        triton_rmsnorm_door1_bf16(self.x_buf, self.lm.model.norm.weight, self.norm_buf, eps=self.rms_eps, door1_enabled=False)
        self._run_lm_head()
        torch.argmax(self.logits_buf, dim=-1, out=self.tok_id_buf)
        triton_advance_state_t1(self.pos_seq_buf, self.pos_rope_buf, self.p_len_buf)

    @torch.no_grad()
    def ensure_graph_captured(self) -> None:
        if self._graph is not None:
            return
        self.tok_id_buf.fill_(0)
        self.pos_seq_buf.fill_(0)
        self.pos_rope_buf.fill_(0)
        self.p_len_buf.fill_(min(1041, self.max_p_slots - 128))
        self.c2_lens_buf.fill_(0)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_graph_body()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_graph_body()
        torch.cuda.synchronize(self.device)
        self._graph = g

    @torch.no_grad()
    def load_kv_from_past(self, past_key_values: Any, first_tok: int) -> None:
        """Load HF `DynamicCache` prefill KV directly into static `p_k_buf` / `p_v_buf`."""
        self.ensure_graph_captured()
        # Support transformers 5.x DynamicCache (layers list or key_cache/value_cache)
        if hasattr(past_key_values, "layers"):
            n_seq = int(past_key_values.layers[0].keys.shape[2])
            assert n_seq < self.max_p_slots - 2, f"Prompt len {n_seq} exceeds max_p_slots {self.max_p_slots}"
            for li in range(self.num_layers):
                lk = past_key_values.layers[li].keys[0]
                lv = past_key_values.layers[li].values[0]
                self.p_k_buf[li, :, :n_seq, :].copy_(lk)
                self.p_v_buf[li, :, :n_seq, :].copy_(lv)
        else:
            n_seq = int(past_key_values.key_cache[0].shape[2])
            assert n_seq < self.max_p_slots - 2, f"Prompt len {n_seq} exceeds max_p_slots {self.max_p_slots}"
            for li in range(self.num_layers):
                self.p_k_buf[li, :, :n_seq, :].copy_(past_key_values.key_cache[li][0])
                self.p_v_buf[li, :, :n_seq, :].copy_(past_key_values.value_cache[li][0])
        self.tok_id_buf.fill_(int(first_tok))
        self.pos_seq_buf.fill_(n_seq)
        self.pos_rope_buf.fill_(n_seq)
        self.p_len_buf.fill_(n_seq)
        self.c2_lens_buf.fill_(0)
        self._base_p_len = n_seq
        self._base_pos_seq = n_seq

    @torch.no_grad()
    def reset_to_anchor_h0(self) -> float:
        """O(1) zero-copy pointer reset (< 0.05 ms)."""
        t0 = time.perf_counter()
        self.pos_seq_buf.fill_(self._base_pos_seq)
        self.pos_rope_buf.fill_(self._base_pos_seq)
        self.p_len_buf.fill_(self._base_p_len)
        self.c2_lens_buf.fill_(0)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def generate(self, max_new_tokens: int = 64) -> Tuple[List[int], float]:
        assert self._graph is not None
        out_ids: List[int] = []
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            self._graph.replay()
            out_ids.append(int(self.tok_id_buf.item()))
        torch.cuda.synchronize(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        return out_ids, ms

    @torch.no_grad()
    def generate_fast_nosync(self, max_new_tokens: int = 64) -> Tuple[int, float]:
        """Measure pure GPU CUDA-Graph decode TPS without per-token host sync."""
        assert self._graph is not None
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            self._graph.replay()
        torch.cuda.synchronize(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        return int(self.tok_id_buf.item()), ms


# =============================================================================
# 7. Mode B: S5C3WeightColdArchive (CPU Pinned Cold W_- + Rust GF(2^61-1) Guard)
# =============================================================================
class S5C3WeightColdArchive:
    """Offloads cold INT4 tensors (`qw_u4`, `sc`, `bi`) of `FusedDualSectorLinearSM120`
    across all Qwen3-8B layers to page-locked CPU Host RAM (`pin_memory=True`) with:
      - ONE contiguous DMA slab per layer
      - Fixed O(1) 2-slot Ping-Pong GPU staging buffer
      - Stage-aware async prefetch tracking (`_prefetched_pos[slot]` -> guaranteed 0-flip parity)
      - Sliced-stripe Module XII Rust `GF(2^61-1)` 8-stripe Cold-Weight Guard (< 2.5 ms verify)
    """

    def __init__(self, device: torch.device, guard_stripes: int = 8):
        self.device = device
        self.guard_stripes = int(guard_stripes)
        self.blocks: List[Dict[str, Any]] = []
        self.max_slab_bytes: int = 0
        self.staging_gpu: List[torch.Tensor] = []
        self.prefetch_stream: Optional[torch.cuda.Stream] = None
        self.prefetch_done: List[torch.cuda.Event] = []
        self.compute_done: List[torch.cuda.Event] = []
        self._guard_lib = None
        self._guards: List[List[Tuple[Any, int, int]]] = []
        self.total_cold_bytes: int = 0
        self.total_hot_bytes: int = 0
        self._hook_handles: List[Any] = []
        self._prefetched_pos: List[int] = [-1, -1]
        self.cold_bypass_all: bool = False

    def register_layers(self, layer_modules: Sequence[nn.Module]) -> Dict[str, Any]:
        self.blocks.clear()
        self.max_slab_bytes = 0
        self.total_cold_bytes = 0
        self.total_hot_bytes = 0
        self._prefetched_pos = [-1, -1]

        for bi, blk in enumerate(layer_modules):
            # Gather unique FusedDualSectorLinearSM120 objects (handles both fused & unfused!)
            seen_ids = set()
            specs: List[FusedDualSectorLinearSM120] = []
            for mod in blk.modules():
                if isinstance(mod, FusedDualSectorLinearSM120) and id(mod) not in seen_ids:
                    seen_ids.add(id(mod))
                    specs.append(mod)
            if not specs:
                continue
            for sp in specs:
                self.total_hot_bytes += sp.nbytes_hot()

            entries: List[Dict[str, Any]] = []
            cur = 0
            # Pack all `qw_u4` FIRST (contiguous prefix for Rust Guard), then `sc`, then `bi`
            for sp in specs:
                nb = int(sp.qw_u4.numel())
                entries.append({"sp": sp, "q_off": cur, "q_bytes": nb, "q_shape": tuple(sp.qw_u4.shape)})
                cur += (nb + 255) & ~255
            q_end = cur
            for e in entries:
                sp = e["sp"]
                nb = int(sp.sc.numel() * 2)
                e["s_off"] = cur
                e["s_bytes"] = nb
                e["s_shape"] = tuple(sp.sc.shape)
                cur += (nb + 255) & ~255
            for e in entries:
                sp = e["sp"]
                nb = int(sp.bi.numel() * 2)
                e["b_off"] = cur
                e["b_bytes"] = nb
                e["b_shape"] = tuple(sp.bi.shape)
                cur += (nb + 255) & ~255

            slab_cpu = torch.zeros((cur,), dtype=torch.uint8, pin_memory=True)
            for e in entries:
                sp = e["sp"]
                slab_cpu[e["q_off"] : e["q_off"] + e["q_bytes"]].copy_(sp.qw_u4.detach().cpu().reshape(-1))
                slab_cpu[e["s_off"] : e["s_off"] + e["s_bytes"]].copy_(sp.sc.detach().cpu().contiguous().view(torch.uint8).reshape(-1))
                slab_cpu[e["b_off"] : e["b_off"] + e["b_bytes"]].copy_(sp.bi.detach().cpu().contiguous().view(torch.uint8).reshape(-1))
                # Release GPU tensors immediately!
                sp.qw_u4 = torch.empty((0,), device=self.device, dtype=torch.uint8)
                sp.sc = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
                sp.bi = torch.empty((0,), device=self.device, dtype=torch.bfloat16)

            self.total_cold_bytes += cur
            self.max_slab_bytes = max(self.max_slab_bytes, cur)
            self.blocks.append({
                "block_id": bi,
                "module": blk,
                "specs": specs,
                "entries": entries,
                "slab_cpu": slab_cpu,
                "slab_bytes": cur,
                "q_end_bytes": q_end,
            })

        if self.max_slab_bytes > 0:
            self.staging_gpu = [
                torch.empty((self.max_slab_bytes,), device=self.device, dtype=torch.uint8),
                torch.empty((self.max_slab_bytes,), device=self.device, dtype=torch.uint8),
            ]
            self.prefetch_stream = torch.cuda.Stream(device=self.device)
            self.prefetch_done = [torch.cuda.Event(), torch.cuda.Event()]
            self.compute_done = [torch.cuda.Event(), torch.cuda.Event()]
            torch.cuda.empty_cache()

        return {
            "n_cold_layers": len(self.blocks),
            "max_slab_mb": round(self.max_slab_bytes / (1024**2), 2),
            "pingpong_vram_mb": round(2 * self.max_slab_bytes / (1024**2), 2),
            "total_cold_ram_mb": round(self.total_cold_bytes / (1024**2), 2),
            "total_hot_vram_mb": round(self.total_hot_bytes / (1024**2), 2),
        }

    def _bind(self, info: Dict[str, Any], slot_buf: torch.Tensor) -> None:
        for e in info["entries"]:
            sp = e["sp"]
            sp._staged_qw_u4 = slot_buf[e["q_off"] : e["q_off"] + e["q_bytes"]].view(e["q_shape"])
            sp._staged_sc = slot_buf[e["s_off"] : e["s_off"] + e["s_bytes"]].view(torch.bfloat16).view(e["s_shape"])
            sp._staged_bi = slot_buf[e["b_off"] : e["b_off"] + e["b_bytes"]].view(torch.bfloat16).view(e["b_shape"])

    def _clear(self, info: Dict[str, Any]) -> None:
        for e in info["entries"]:
            sp = e["sp"]
            sp._staged_qw_u4 = None
            sp._staged_sc = None
            sp._staged_bi = None

    def _enqueue(self, pos: int) -> None:
        info = self.blocks[pos]
        slot = pos & 1
        nb = info["slab_bytes"]
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetch_stream.wait_event(self.compute_done[slot])
            self.staging_gpu[slot][:nb].copy_(info["slab_cpu"][:nb], non_blocking=True)
            self.prefetch_done[slot].record(self.prefetch_stream)
        self._prefetched_pos[slot] = pos

    def attach_async_hooks(self) -> None:
        self.detach_hooks()
        idx_by_mod = {id(b["module"]): i for i, b in enumerate(self.blocks)}
        n_b = len(self.blocks)
        self._prefetched_pos = [-1, -1]

        def _pre(mod: nn.Module, inp):
            if self.cold_bypass_all:
                return
            pos = idx_by_mod[id(mod)]
            slot = pos & 1
            cur_s = torch.cuda.current_stream(self.device)
            if self._prefetched_pos[slot] != pos:
                self.compute_done[slot].record(cur_s)
                self._enqueue(pos)
            cur_s.wait_event(self.prefetch_done[slot])
            self._bind(self.blocks[pos], self.staging_gpu[slot])
            nxt = pos + 1
            if nxt < n_b and self._prefetched_pos[nxt & 1] != nxt:
                self._enqueue(nxt)

        def _post(mod: nn.Module, inp, out):
            if self.cold_bypass_all:
                return
            pos = idx_by_mod[id(mod)]
            slot = pos & 1
            cur_s = torch.cuda.current_stream(self.device)
            self.compute_done[slot].record(cur_s)
            self._clear(self.blocks[pos])

        for b in self.blocks:
            self._hook_handles.append(b["module"].register_forward_pre_hook(_pre))
            self._hook_handles.append(b["module"].register_forward_hook(_post))

    def detach_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def stage_layer(self, pos: int) -> None:
        """Manually stage one cold layer into GPU ping-pong slot (for custom `_layer_step` callers)."""
        if self.cold_bypass_all or pos < 0 or pos >= len(self.blocks):
            return
        slot = pos & 1
        cur_s = torch.cuda.current_stream(self.device)
        if self._prefetched_pos[slot] != pos:
            self.compute_done[slot].record(cur_s)
            self._enqueue(pos)
        cur_s.wait_event(self.prefetch_done[slot])
        self._bind(self.blocks[pos], self.staging_gpu[slot])
        nxt = pos + 1
        if nxt < len(self.blocks) and self._prefetched_pos[nxt & 1] != nxt:
            self._enqueue(nxt)

    def unstage_layer(self, pos: int) -> None:
        """Release one manually staged cold layer slot after compute completes."""
        if self.cold_bypass_all or pos < 0 or pos >= len(self.blocks):
            return
        slot = pos & 1
        cur_s = torch.cuda.current_stream(self.device)
        self.compute_done[slot].record(cur_s)
        self._clear(self.blocks[pos])

    def seal_cold_blocks_rust(self) -> Dict[str, Any]:
        lib = load_rust_lib()
        self._guard_lib = lib
        self._free_guards()
        t0 = time.perf_counter()
        total_words = 0
        for b in self.blocks:
            q_bytes = int(b["q_end_bytes"])
            n_u16 = (q_bytes // 6) * 3
            n_w = n_u16 // 3
            raw_u16 = b["slab_cpu"][: n_u16 * 2].numpy().view(np.uint16)
            stripe_sz = 64
            n_s = min(self.guard_stripes, max(1, n_w // stripe_sz))
            g_list = []
            for si in range(n_s):
                off = int((si * (n_w - stripe_sz)) // max(1, n_s - 1)) if n_s > 1 else 0
                u0, u1 = off * 3, (off + stripe_sz) * 3
                sub = np.ascontiguousarray(pack_u16_to_u64_48bit(raw_u16[u0:u1]), dtype=np.uint64)
                gp = lib.rust_page_guard_create(ctypes.c_size_t(stripe_sz))
                rc = lib.rust_page_guard_seal_u64(
                    gp, sub.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(stripe_sz)
                )
                assert rc == 0, f"Rust seal rc={rc}"
                g_list.append((gp, off, stripe_sz))
                total_words += stripe_sz
            self._guards.append(g_list)
        return {
            "sealed_layers": len(self._guards),
            "stripes_per_layer": self.guard_stripes,
            "total_guarded_u64_words": total_words,
            "seal_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def verify_and_heal_all_rust(self) -> Dict[str, Any]:
        assert self._guard_lib is not None
        lib = self._guard_lib
        t0 = time.perf_counter()
        healed = 0
        checked = 0
        for b, g_list in zip(self.blocks, self._guards):
            q_bytes = int(b["q_end_bytes"])
            n_u16 = (q_bytes // 6) * 3
            raw_u16 = b["slab_cpu"][: n_u16 * 2].numpy().view(np.uint16)
            for gp, off, sz in g_list:
                u0, u1 = off * 3, (off + sz) * 3
                sub = np.ascontiguousarray(pack_u16_to_u64_48bit(raw_u16[u0:u1]), dtype=np.uint64)
                rc = lib.rust_page_guard_verify_heal_u64(
                    gp, sub.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(sz)
                )
                checked += 1
                if rc > 0:
                    raw_u16[u0:u1] = unpack_u64_48bit_to_u16(sub)
                    healed += int(rc)
        return {"checked_stripes": checked, "healed_words": healed, "verify_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def verify_and_heal_tamper_test(self, layer_idx: int = 0) -> Dict[str, Any]:
        b = self.blocks[layer_idx]
        g_list = self._guards[layer_idx]
        q_bytes = int(b["q_end_bytes"])
        n_u16 = (q_bytes // 6) * 3
        orig = b["slab_cpu"][: n_u16 * 2].clone()
        raw_u16 = b["slab_cpu"][: n_u16 * 2].numpy().view(np.uint16)
        tampered = 0
        for _, off, _ in g_list:
            for wr in (0, 7):
                raw_u16[(off + wr) * 3] ^= np.uint16(0x00FF)
                tampered += 1
        before = int((b["slab_cpu"][: n_u16 * 2] != orig).sum().item())
        res = self.verify_and_heal_all_rust()
        after = int((b["slab_cpu"][: n_u16 * 2] != orig).sum().item())
        return {
            "layer_idx": layer_idx,
            "tampered_positions": tampered,
            "corrupted_bytes_before": before,
            "healed_words": res["healed_words"],
            "corrupted_bytes_after": after,
            "bit_exact_healed": (after == 0),
            "verify_ms": res["verify_ms"],
        }

    def _free_guards(self) -> None:
        if self._guard_lib is not None:
            for gl in self._guards:
                for gp, _, _ in gl:
                    self._guard_lib.rust_page_guard_free(gp)
        self._guards.clear()

    def close(self) -> None:
        self.detach_hooks()
        self._free_guards()
        self.staging_gpu.clear()
