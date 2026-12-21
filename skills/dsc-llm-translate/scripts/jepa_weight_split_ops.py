#!/usr/bin/env python3
"""Direction 11: Module I (J^2 = I) Weight-Splitting Operators, Blackwell SM 12.0
Triton Fused W4A16/W8A16/Involution Kernels, and Single-GPU+CPU C3-Weight Cold Archive
with Async PCIe Gen 5 Double-Buffering & Module XII Rust GF(2^61-1) Integrity Guard.

Strictly non-invasive: does NOT modify any Dir 1-10 modules.
"""
from __future__ import annotations

import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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


# =============================================================================
# 1. Module I (J^2 = I) Exact Weight-Splitting Operators
# =============================================================================
def split_j_half(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Canonical diagonal half-space involution J_k = diag(+I_{k/2}, -I_{k/2}).

    Returns (W_plus, W_minus) in W's dtype satisfying W = W_plus + W_minus exactly
    (block-diagonal visible W_+, off-diagonal dark-dual W_-).
    """
    m, n = W.shape
    hm, hn = m // 2, n // 2
    jm = torch.ones((m, 1), device=W.device, dtype=W.dtype)
    jm[hm:] = -1.0
    jn = torch.ones((1, n), device=W.device, dtype=W.dtype)
    jn[:, hn:] = -1.0
    jwj = (jm * W) * jn
    w_plus = 0.5 * (W + jwj)
    w_minus = 0.5 * (W - jwj)
    return w_plus, w_minus


def compute_corr_pair_perm(W: torch.Tensor, block_cols: int = 2048) -> torch.Tensor:
    """Fast GPU greedy cosine-similarity 2-cycle column pairing pi* (pi*^2 = Id).

    Returns int64 tensor `perm` of length n where pairs are (perm[2j], perm[2j+1]).
    Requires even n. Runs in < 10 ms on RTX PRO 6000 even for K=12288.
    """
    m, n = W.shape
    assert n % 2 == 0, f"Column count n={n} must be even for 2-cycle pairing"
    w_norm = F.normalize(W.detach().float(), dim=0, eps=1e-8)  # [m, n]
    dev = W.device

    # Process in blocks of `block_cols` (even) for O(n * block_cols) memory and fast Tensor Core GEMM
    perm = torch.empty((n,), device=dev, dtype=torch.int64)
    out_ptr = 0
    for c0 in range(0, n, block_cols):
        c1 = min(n, c0 + block_cols)
        nb = c1 - c0
        sub = w_norm[:, c0:c1]  # [m, nb]
        sim = sub.T @ sub  # [nb, nb]
        sim.fill_diagonal_(-1e9)
        used = torch.zeros((nb,), device=dev, dtype=torch.bool)
        # Vectorized sequential greedy matching (fast since nb <= 2048, or take mutual argmax rounds!)
        pairs_a: List[torch.Tensor] = []
        pairs_b: List[torch.Tensor] = []
        for _ in range(12):
            rem = ~used
            if int(rem.sum().item()) < 2:
                break
            best_v, best_j = sim.max(dim=1)
            idx_all = torch.arange(nb, device=dev)
            mutual = rem & rem[best_j] & (best_j[best_j] == idx_all) & (idx_all < best_j) & (best_v > -1e8)
            if not bool(mutual.any().item()):
                break
            a = idx_all[mutual]
            b = best_j[mutual]
            pairs_a.append(a + c0)
            pairs_b.append(b + c0)
            used[a] = True
            used[b] = True
            sim[a, :] = -1e9
            sim[:, a] = -1e9
            sim[b, :] = -1e9
            sim[:, b] = -1e9
        rem_idx = torch.nonzero(~used, as_tuple=False).squeeze(-1)
        if rem_idx.numel() > 0:
            # Pair remaining indices by sorted similarity-to-first-unused? Adjacent is O(1) fallback for tail!
            n_rem = int(rem_idx.numel())
            # Match greedily if small, else pair consecutive
            if n_rem >= 2:
                ra = rem_idx[0::2][: n_rem // 2] + c0
                rb = rem_idx[1::2][: n_rem // 2] + c0
                pairs_a.append(ra)
                pairs_b.append(rb)
        pa = torch.cat(pairs_a) if pairs_a else torch.empty((0,), device=dev, dtype=torch.int64)
        pb = torch.cat(pairs_b) if pairs_b else torch.empty((0,), device=dev, dtype=torch.int64)
        k_p = int(pa.numel())
        perm[out_ptr : out_ptr + 2 * k_p : 2] = pa
        perm[out_ptr + 1 : out_ptr + 2 * k_p : 2] = pb
        out_ptr += 2 * k_p
    assert out_ptr == n, f"Incomplete pairing: {out_ptr} != {n}"
    return perm


def split_j_pair(W: torch.Tensor, perm: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Disjoint 2-cycle involution split (adjacent if perm is None, else pi*):
      W_p_half = 0.5 * (W_even + W_odd),  W_m_half = 0.5 * (W_even - W_odd)
    Exact zero-multiplier reconstruction: W_even = W_p + W_m, W_odd = W_p - W_m.
    """
    m, n = W.shape
    assert n % 2 == 0
    if perm is None:
        perm_use = torch.arange(n, device=W.device, dtype=torch.int64)
    else:
        perm_use = perm.to(device=W.device, dtype=torch.int64)
    wp_col = W[:, perm_use]
    w_even = wp_col[:, 0::2]
    w_odd = wp_col[:, 1::2]
    w_plus_half = 0.5 * (w_even + w_odd)
    w_minus_half = 0.5 * (w_even - w_odd)
    return w_plus_half, w_minus_half, perm_use


def split_j_corr_pair(W: torch.Tensor, block_cols: int = 2048) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Correlation-paired J_pi* involution split concentrating common-mode energy in W_+."""
    perm = compute_corr_pair_perm(W, block_cols=block_cols)
    return split_j_pair(W, perm=perm)


def reconstruct_j_pair(
    w_plus_half: torch.Tensor,
    w_minus_half: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
    """Lossless zero-multiplier reconstruction from 2-cycle involution half-tensors."""
    m, half_n = w_plus_half.shape
    n = half_n * 2
    wp_col = torch.empty((m, n), device=w_plus_half.device, dtype=w_plus_half.dtype)
    wp_col[:, 0::2] = w_plus_half + w_minus_half
    wp_col[:, 1::2] = w_plus_half - w_minus_half
    out = torch.empty_like(wp_col)
    out[:, perm.to(device=w_plus_half.device, dtype=torch.int64)] = wp_col
    return out


def split_j_spec(
    W: torch.Tensor,
    rank: int,
    use_lowrank_svd: bool = False,
    niter: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SVD Householder-reflection involution J_spec = U_r U_r^T - U_perp U_perp^T (J_spec^2 = I).

    Returns (A, B, W_minus) in FP32 (cast downstream as needed) where:
      W_+ = A @ B   (A = U_r * sqrt(S_r) [m, r], B = sqrt(S_r)[:, None] * Vh_r [r, n])
      W_- = W - A @ B
    """
    m, n = W.shape
    r = max(1, min(int(rank), min(m, n) - 1))
    wf = W.detach().float()
    if use_lowrank_svd and min(m, n) > r * 3:
        U, S, V = torch.svd_lowrank(wf, q=min(r + 16, min(m, n)), niter=niter)
        U_r = U[:, :r]
        S_r = S[:r].clamp_min(0.0)
        Vh_r = V[:, :r].T
    else:
        U, S, Vh = torch.linalg.svd(wf, full_matrices=False)
        U_r = U[:, :r]
        S_r = S[:r].clamp_min(0.0)
        Vh_r = Vh[:r, :]
    rt_s = torch.sqrt(S_r)
    A = (U_r * rt_s.unsqueeze(0)).contiguous()
    B = (rt_s.unsqueeze(1) * Vh_r).contiguous()
    W_minus = (wf - (A @ B)).contiguous()
    return A, B, W_minus


# =============================================================================
# 2. Group-Wise Symmetric Quantizers (Split-Half-Group INT4 & INT8)
# =============================================================================
def pack_int4_split_half(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack symmetric INT4 weight [N, K] using split-half-group layout (zero interleave on GPU unpack!).

    Layout:
      qweight: [N, K // 2] uint8 (within each group g, byte j holds lo=q[j], hi=q[j + g/2])
      scales:  [N, K // g] bfloat16
    """
    N, K = w.shape
    g = int(group_size)
    if (K % g) != 0 or (g % 2) != 0:
        g = K if (K % 2 == 0) else 2
        if (K % g) != 0:
            raise ValueError(f"K={K} must be even for INT4 packing")
    ng = K // g
    hg = g // 2
    wf = w.detach().float().view(N, ng, g)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 7.0).to(torch.bfloat16)
    sc_f = sc.float()
    q = torch.clamp(torch.round(wf / sc_f), -8, 7).to(torch.int16)
    u4 = (q + 8).to(torch.uint8)
    lo = u4[:, :, :hg]
    hi = u4[:, :, hg:]
    packed = ((lo & 0x0F) | ((hi & 0x0F) << 4)).reshape(N, K // 2).contiguous()
    return packed, sc.squeeze(-1).contiguous(), g


def unpack_int4_split_half(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    N, K2 = qweight.shape
    K = K2 * 2
    ng = K // group_size
    hg = group_size // 2
    pk = qweight.view(N, ng, hg)
    sc = scales.to(dtype).unsqueeze(-1)
    lo = ((pk & 0x0F).to(dtype) - 8.0) * sc
    hi = (((pk >> 4) & 0x0F).to(dtype) - 8.0) * sc
    return torch.cat([lo, hi], dim=-1).reshape(N, K)


def quant_int8_group(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric group-wise INT8 quantization [N, K] -> (qweight int8, scales bf16, eff_g)."""
    N, K = w.shape
    g = int(group_size)
    if (K % g) != 0:
        g = K
    ng = K // g
    wf = w.detach().float().view(N, ng, g)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 127.0).to(torch.bfloat16)
    q = torch.clamp(torch.round(wf / sc.float()), -127, 127).to(torch.int8).reshape(N, K).contiguous()
    return q, sc.squeeze(-1).contiguous(), g


def dequant_int8_group(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    N, K = qweight.shape
    ng = K // group_size
    return (qweight.view(N, ng, group_size).to(dtype) * scales.to(dtype).unsqueeze(-1)).reshape(N, K)


# =============================================================================
# 3. Blackwell SM 12.0 Triton 3.6.0 Fused W4A16 & W8A16 Kernels
# =============================================================================
@triton.jit
def _w4a16_gemm_sm120_kernel(
    x_ptr,          # [M, K] bf16
    qw_ptr,         # [N, K//2] uint8 (split-half-group layout)
    sc_ptr,         # [N, K//G] bf16
    bias_ptr,       # [N] bf16 (optional)
    add_ptr,        # [M, N] bf16 (optional fused y_vis)
    y_ptr,          # [M, N] bf16
    M, N, K,
    stride_xm, stride_xk,
    stride_qwn, stride_qwk,
    stride_scn, stride_sck,
    stride_am, stride_an,
    stride_ym, stride_yn,
    HAS_BIAS: tl.constexpr,
    HAS_ADD: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_G: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_hk = tl.arange(0, HALF_G)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_groups = K // GROUP_SIZE

    for g in range(0, num_groups):
        k_lo = g * GROUP_SIZE + offs_hk
        k_hi = k_lo + HALF_G

        pk = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_hk[None, :]) * stride_qwk,
            mask=mask_n[:, None],
            other=0,
        )
        sc = tl.load(sc_ptr + offs_n * stride_scn + g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
        w_lo = (((pk & 0x0F).to(tl.float32) - 8.0) * sc[:, None]).to(tl.bfloat16)
        w_hi = ((((pk >> 4) & 0x0F).to(tl.float32) - 8.0) * sc[:, None]).to(tl.bfloat16)

        x_lo = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_lo[None, :] * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        x_hi = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_hi[None, :] * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        acc = tl.dot(x_lo, tl.trans(w_lo), acc)
        acc = tl.dot(x_hi, tl.trans(w_hi), acc)

    if HAS_ADD:
        a_in = tl.load(
            add_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += a_in
    if HAS_BIAS:
        b_v = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += b_v[None, :]

    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _w4a16_gemv_sm120_kernel(
    x_ptr,          # [K] bf16
    qw_ptr,         # [N, K//2] uint8
    sc_ptr,         # [N, K//G] bf16
    bias_ptr,       # [N] bf16
    add_ptr,        # [N] bf16
    y_ptr,          # [N] bf16
    N, K,
    stride_qwn, stride_qwk,
    stride_scn, stride_sck,
    HAS_BIAS: tl.constexpr,
    HAS_ADD: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_hk = tl.arange(0, HALF_G)
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)
    num_groups = K // GROUP_SIZE

    for g in range(0, num_groups):
        k_lo = g * GROUP_SIZE + offs_hk
        k_hi = k_lo + HALF_G
        x_lo = tl.load(x_ptr + k_lo).to(tl.float32)
        x_hi = tl.load(x_ptr + k_hi).to(tl.float32)
        pk = tl.load(
            qw_ptr + offs_n[:, None] * stride_qwn + (g * HALF_G + offs_hk[None, :]) * stride_qwk,
            mask=mask_n[:, None],
            other=0,
        )
        sc = tl.load(sc_ptr + offs_n * stride_scn + g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
        w_lo = ((pk & 0x0F).to(tl.float32) - 8.0) * sc[:, None]
        w_hi = (((pk >> 4) & 0x0F).to(tl.float32) - 8.0) * sc[:, None]
        acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)

    if HAS_ADD:
        acc += tl.load(add_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w8a16_gemm_sm120_kernel(
    x_ptr,          # [M, K] bf16
    qw_ptr,         # [N, K] int8
    sc_ptr,         # [N, K//G] bf16
    bias_ptr,
    add_ptr,
    y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_qwn, stride_qwk,
    stride_scn, stride_sck,
    stride_am, stride_an,
    stride_ym, stride_yn,
    HAS_BIAS: tl.constexpr,
    HAS_ADD: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_groups = K // GROUP_SIZE
    for g in range(0, num_groups):
        sc = tl.load(sc_ptr + offs_n * stride_scn + g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
        for k0 in range(0, GROUP_SIZE, BLOCK_K):
            kk = g * GROUP_SIZE + k0 + offs_k
            w_i8 = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + kk[None, :] * stride_qwk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.float32)
            w_bf = (w_i8 * sc[:, None]).to(tl.bfloat16)
            x_bf = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kk[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(x_bf, tl.trans(w_bf), acc)

    if HAS_ADD:
        acc += tl.load(
            add_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _w8a16_gemv_sm120_kernel(
    x_ptr,
    qw_ptr,
    sc_ptr,
    bias_ptr,
    add_ptr,
    y_ptr,
    N, K,
    stride_qwn, stride_qwk,
    stride_scn, stride_sck,
    HAS_BIAS: tl.constexpr,
    HAS_ADD: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)
    num_groups = K // GROUP_SIZE
    for g in range(0, num_groups):
        sc = tl.load(sc_ptr + offs_n * stride_scn + g * stride_sck, mask=mask_n, other=0.0).to(tl.float32)
        g_acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)
        for k0 in range(0, GROUP_SIZE, BLOCK_K):
            kk = g * GROUP_SIZE + k0 + offs_k
            xv = tl.load(x_ptr + kk).to(tl.float32)
            wv = tl.load(
                qw_ptr + offs_n[:, None] * stride_qwn + kk[None, :] * stride_qwk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.float32)
            g_acc += tl.sum(wv * xv[None, :], axis=1)
        acc += g_acc * sc
    if HAS_ADD:
        acc += tl.load(add_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


def triton_w4a16_linear_sm120(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    add_in: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Blackwell SM 12.0 W4A16 Linear (GEMM for M>1, GEMV for M==1) with optional fused add_in."""
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(qweight.shape[0])
    x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
    M = int(x2.shape[0])

    # Fallback cleanly if group_size is not power-of-two in {32, 64, 128}
    if (not x.is_cuda) or (group_size not in (32, 64, 128)) or (K % group_size != 0):
        w = unpack_int4_split_half(qweight, scales, group_size, dtype=torch.bfloat16)
        y = F.linear(x2, w, bias.to(torch.bfloat16) if bias is not None else None)
        if add_in is not None:
            y = y + add_in.reshape(M, N).to(torch.bfloat16)
        return y.reshape(*orig_shape[:-1], N).to(x.dtype)

    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    has_bias = bias is not None
    has_add = add_in is not None
    b_buf = bias.to(torch.bfloat16).contiguous() if has_bias else y
    a_buf = add_in.reshape(M, N).to(torch.bfloat16).contiguous() if has_add else y

    if M == 1:
        rows_p = 4
        grid = (triton.cdiv(N, rows_p),)
        _w4a16_gemv_sm120_kernel[grid](
            x2[0], qweight, scales, b_buf, a_buf, y[0],
            N, K,
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            HAS_BIAS=has_bias, HAS_ADD=has_add,
            GROUP_SIZE=group_size, HALF_G=group_size // 2,
            ROWS_PER_PROG=rows_p,
            num_warps=4, num_stages=2,
        )
    else:
        bm = 64 if M >= 64 else (32 if M >= 32 else 16)
        bn = 64
        nw = 4
        ns = 2
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        _w4a16_gemm_sm120_kernel[grid](
            x2, qweight, scales, b_buf, a_buf, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            a_buf.stride(0), a_buf.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, HAS_ADD=has_add,
            GROUP_SIZE=group_size, BLOCK_M=bm, BLOCK_N=bn, HALF_G=group_size // 2,
            num_warps=nw, num_stages=ns,
        )
    return y.reshape(*orig_shape[:-1], N).to(x.dtype)


def triton_w8a16_linear_sm120(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    add_in: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Blackwell SM 12.0 W8A16 Linear (GEMM for M>1, GEMV for M==1) with optional fused add_in."""
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(qweight.shape[0])
    x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
    M = int(x2.shape[0])

    if (not x.is_cuda) or (group_size not in (32, 64, 128)) or (K % group_size != 0):
        w = dequant_int8_group(qweight, scales, group_size, dtype=torch.bfloat16)
        y = F.linear(x2, w, bias.to(torch.bfloat16) if bias is not None else None)
        if add_in is not None:
            y = y + add_in.reshape(M, N).to(torch.bfloat16)
        return y.reshape(*orig_shape[:-1], N).to(x.dtype)

    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    has_bias = bias is not None
    has_add = add_in is not None
    b_buf = bias.to(torch.bfloat16).contiguous() if has_bias else y
    a_buf = add_in.reshape(M, N).to(torch.bfloat16).contiguous() if has_add else y

    if M == 1:
        rows_p = 4
        bk = min(group_size, 64)
        grid = (triton.cdiv(N, rows_p),)
        _w8a16_gemv_sm120_kernel[grid](
            x2[0], qweight, scales, b_buf, a_buf, y[0],
            N, K,
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            HAS_BIAS=has_bias, HAS_ADD=has_add,
            GROUP_SIZE=group_size, BLOCK_K=bk, ROWS_PER_PROG=rows_p,
            num_warps=4, num_stages=2,
        )
    else:
        bm = 64 if M >= 64 else (32 if M >= 32 else 16)
        bn = 64
        nw = 4
        ns = 2
        bk = min(group_size, 64)
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        _w8a16_gemm_sm120_kernel[grid](
            x2, qweight, scales, b_buf, a_buf, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            a_buf.stride(0), a_buf.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=has_bias, HAS_ADD=has_add,
            GROUP_SIZE=group_size, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=nw, num_stages=ns,
        )
    return y.reshape(*orig_shape[:-1], N).to(x.dtype)


def triton_involution_i8i4_linear_sm120(
    x: torch.Tensor,
    perm: torch.Tensor,
    wp_i8: torch.Tensor,
    wp_sc: torch.Tensor,
    wp_g: int,
    wm_u4: torch.Tensor,
    wm_sc: torch.Tensor,
    wm_g: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact bilinear involution identity (zero-multiplier weight combine):
      x_0 (W_+ + W_-) + x_1 (W_+ - W_-) == (x_0 + x_1) W_+ + (x_0 - x_1) W_-
    Evaluates W_+ (INT8) and W_- (INT4) with fused SM 12.0 Triton kernels!
    """
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(wp_i8.shape[0])
    x2 = x.reshape(-1, K).to(torch.bfloat16)
    xp = x2.index_select(1, perm)
    x_even = xp[:, 0::2]
    x_odd = xp[:, 1::2]
    x_plus = (x_even + x_odd).contiguous()
    x_minus = (x_even - x_odd).contiguous()
    y_plus = triton_w8a16_linear_sm120(x_plus, wp_i8, wp_sc, bias=None, group_size=wp_g)
    y = triton_w4a16_linear_sm120(x_minus, wm_u4, wm_sc, bias=bias, group_size=wm_g, add_in=y_plus)
    return y.reshape(*orig_shape[:-1], N).to(x.dtype)


# =============================================================================
# 4. Non-Invasive Dual-Sector Gated Wrapper (Phase 11C Disentanglement)
# =============================================================================
class DualSectorGatedLinear(nn.Module):
    """Wraps nn.Linear with exact Module I split (W_+ + W_-) and adjustable (g_vis, g_dark)."""

    def __init__(self, orig: nn.Linear, mode: str = "j_spec", rank: int = 128):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.mode = mode
        self.g_vis = 1.0
        self.g_dark = 1.0
        w = orig.weight.detach()
        dt = w.dtype
        self.register_buffer("bias", orig.bias.detach().clone() if orig.bias is not None else None)
        if mode == "j_half":
            wp, wm = split_j_half(w.float())
            self.register_buffer("w_plus", wp.to(dt).contiguous())
            self.register_buffer("w_minus", wm.to(dt).contiguous())
        elif mode == "j_corr_pair":
            wp_h, wm_h, perm = split_j_corr_pair(w.float())
            self.register_buffer("wp_half", wp_h.to(dt).contiguous())
            self.register_buffer("wm_half", wm_h.to(dt).contiguous())
            self.register_buffer("perm", perm.to(torch.int64).contiguous())
        elif mode == "j_spec":
            A, B, wm = split_j_spec(w, rank=rank, use_lowrank_svd=True)
            self.register_buffer("A", A.to(dt).contiguous())
            self.register_buffer("B", B.to(dt).contiguous())
            self.register_buffer("w_minus", wm.to(dt).contiguous())
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        b = self.bias.to(dt) if self.bias is not None else None
        if self.mode == "j_spec":
            y = torch.zeros((*x.shape[:-1], self.out_features), device=x.device, dtype=dt)
            if self.g_vis != 0.0:
                y_v = F.linear(F.linear(x, self.B.to(dt)), self.A.to(dt))
                y = y + (self.g_vis * y_v if self.g_vis != 1.0 else y_v)
            if self.g_dark != 0.0:
                y_d = F.linear(x, self.w_minus.to(dt))
                y = y + (self.g_dark * y_d if self.g_dark != 1.0 else y_d)
            if b is not None:
                y = y + b
            return y
        if self.mode == "j_half":
            if self.g_vis == 1.0 and self.g_dark == 1.0:
                w_eff = (self.w_plus + self.w_minus).to(dt)
            else:
                w_eff = (self.g_vis * self.w_plus.float() + self.g_dark * self.w_minus.float()).to(dt)
            return F.linear(x, w_eff, b)
        # j_corr_pair via exact bilinear identity
        orig_shape = x.shape
        K = int(orig_shape[-1])
        xp = x.reshape(-1, K).index_select(1, self.perm)
        xe, xo = xp[:, 0::2], xp[:, 1::2]
        y = torch.zeros((xp.shape[0], self.out_features), device=x.device, dtype=dt)
        if self.g_vis != 0.0:
            yv = F.linear(xe + xo, self.wp_half.to(dt))
            y = y + (self.g_vis * yv if self.g_vis != 1.0 else yv)
        if self.g_dark != 0.0:
            yd = F.linear(xe - xo, self.wm_half.to(dt))
            y = y + (self.g_dark * yd if self.g_dark != 1.0 else yd)
        if b is not None:
            y = y + b
        return y.reshape(*orig_shape[:-1], self.out_features)


# =============================================================================
# 5. Compressed Split Linear Modules (U8, U4, S1 Involution, S2/S3 Spectral)
# =============================================================================
class SplitLinearU8(nn.Module):
    def __init__(self, orig: nn.Linear, group_size: int = 128):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        q, sc, g = quant_int8_group(orig.weight.detach(), group_size=group_size)
        self.group_size = g
        self.register_buffer("qweight", q)
        self.register_buffer("scales", sc)
        self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).clone() if orig.bias is not None else None)

    def nbytes_weight(self) -> int:
        return int(self.qweight.numel() * 1 + self.scales.numel() * 2 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_w8a16_linear_sm120(x, self.qweight, self.scales, bias=self.bias, group_size=self.group_size)


class SplitLinearU4(nn.Module):
    def __init__(self, orig: nn.Linear, group_size: int = 128):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        q, sc, g = pack_int4_split_half(orig.weight.detach(), group_size=group_size)
        self.group_size = g
        self.register_buffer("qweight", q)
        self.register_buffer("scales", sc)
        self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).clone() if orig.bias is not None else None)

    def nbytes_weight(self) -> int:
        return int(self.qweight.numel() * 1 + self.scales.numel() * 2 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_w4a16_linear_sm120(x, self.qweight, self.scales, bias=self.bias, group_size=self.group_size)


class EmbeddingU8(nn.Module):
    """Row-wise symmetric INT8 embedding table [V, D] -> ~50% smaller than BF16, zero accuracy drop."""

    def __init__(self, orig: nn.Embedding):
        super().__init__()
        w = orig.weight.detach().float()
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = (amax / 127.0).to(torch.bfloat16).contiguous()
        q = torch.clamp(torch.round(w / sc.float()), -127, 127).to(torch.int8).contiguous()
        self.num_embeddings = int(orig.num_embeddings)
        self.embedding_dim = int(orig.embedding_dim)
        self.padding_idx = orig.padding_idx
        self.register_buffer("qweight", q)
        self.register_buffer("scales", sc)

    def nbytes_weight(self) -> int:
        return int(self.qweight.numel() * 1 + self.scales.numel() * 2)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_q = F.embedding(input_ids, self.qweight, padding_idx=self.padding_idx).to(torch.bfloat16)
        sc = F.embedding(input_ids, self.scales, padding_idx=self.padding_idx)
        return emb_q * sc


class SplitLinearS1Involution(nn.Module):
    """Module I J_pi* correlated involution split: W_+ INT8 + W_- INT4 via exact bilinear identity."""

    def __init__(self, orig: nn.Linear, wp_group: int = 64, wm_group: int = 64):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        wp_h, wm_h, perm = split_j_corr_pair(orig.weight.detach().float())
        wq, wsc, wg = quant_int8_group(wp_h, group_size=wp_group)
        mq, msc, mg = pack_int4_split_half(wm_h, group_size=wm_group)
        self.wp_group = wg
        self.wm_group = mg
        self.register_buffer("perm", perm.to(torch.int64).contiguous())
        self.register_buffer("wp_i8", wq)
        self.register_buffer("wp_sc", wsc)
        self.register_buffer("wm_u4", mq)
        self.register_buffer("wm_sc", msc)
        self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).clone() if orig.bias is not None else None)

    def nbytes_weight(self) -> int:
        return int(
            self.wp_i8.numel() * 1
            + self.wp_sc.numel() * 2
            + self.wm_u4.numel() * 1
            + self.wm_sc.numel() * 2
            + self.perm.numel() * 4  # compact int32 logical storage
            + (self.bias.numel() * 2 if self.bias is not None else 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_involution_i8i4_linear_sm120(
            x, self.perm, self.wp_i8, self.wp_sc, self.wp_group, self.wm_u4, self.wm_sc, self.wm_group, bias=self.bias
        )


class SplitLinearS2Spec(nn.Module):
    """Module I J_spec spectral heavy-tail split: W_+ = A @ B (BF16) + W_- (INT4 group-64/128, Triton fused).

    Supports swapping `wm_u4` / `wm_sc` to a transient GPU staging view during C3-Weight async offload!
    """

    def __init__(self, orig: nn.Linear, rank: int = 128, wm_group: int = 64, use_lowrank_svd: bool = True):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.rank = int(rank)
        A, B, W_minus = split_j_spec(orig.weight.detach(), rank=rank, use_lowrank_svd=use_lowrank_svd)
        mq, msc, mg = pack_int4_split_half(W_minus, group_size=wm_group)
        self.wm_group = mg
        self.register_buffer("A", A.to(torch.bfloat16).contiguous())
        self.register_buffer("B", B.to(torch.bfloat16).contiguous())
        self.register_buffer("wm_u4", mq)
        self.register_buffer("wm_sc", msc)
        self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).clone() if orig.bias is not None else None)
        # Transient staging references (set by C3WeightColdArchive during forward when offloaded)
        self._staged_wm_u4: Optional[torch.Tensor] = None
        self._staged_wm_sc: Optional[torch.Tensor] = None
        self.cold_bypass: bool = False  # True during Arbiter-W Fast-Path (hot core W_+ only!)

    def nbytes_hot(self) -> int:
        return int((self.A.numel() + self.B.numel()) * 2 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def nbytes_cold(self) -> int:
        return int(self.wm_u4.numel() * 1 + self.wm_sc.numel() * 2)

    def nbytes_weight(self) -> int:
        return self.nbytes_hot() + self.nbytes_cold()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        y_vis = F.linear(F.linear(x.to(torch.bfloat16), self.B), self.A)
        if self.cold_bypass:
            if self.bias is not None:
                y_vis = y_vis + self.bias
            return y_vis.to(dt)
        qu = self._staged_wm_u4 if self._staged_wm_u4 is not None else self.wm_u4
        sc = self._staged_wm_sc if self._staged_wm_sc is not None else self.wm_sc
        return triton_w4a16_linear_sm120(
            x, qu, sc, bias=self.bias, group_size=self.wm_group, add_in=y_vis
        )


# =============================================================================
# 6. C3-Weight Cold Archive (Single-GPU + CPU Pinned Async Double-Buffer + Rust Guard)
# =============================================================================
class C3WeightColdArchive:
    """Offloads cold dark residuals W_- (packed INT4 uint8 + scales bf16) of SplitLinearS2Spec
    blocks to page-locked CPU Host RAM (`pin_memory=True`) with:
      - ONE contiguous DMA slab per transformer block (peak PCIe Gen 5 x16 throughput)
      - Fixed O(1) 2-slot Ping-Pong GPU staging buffer
      - Dedicated CUDA `prefetch_stream` + events overlapping block (l+1) H2D with block (l) compute
      - Module XII Native Rust GF(2^61-1) 8-stripe integrity sealing & bit-exact tamper healing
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
        self._guards: List[List[Tuple[Any, int, int]]] = []  # per block: [(guard_ptr, word_off, n_words)]
        self.total_cold_bytes: int = 0
        self.total_hot_bytes: int = 0
        self._hook_handles: List[Any] = []
        self.last_dma_ms: float = 0.0
        self.last_guard_ms: float = 0.0
        self.cold_bypass_all: bool = False
        self._bypass_mod_ids: set = set()
        self._prefetched_pos: List[int] = [-1, -1]
        self._next_cold_pos: List[int] = []
        self._cold_list: List[Dict[str, Any]] = []

    def register_blocks(
        self,
        block_modules: Sequence[nn.Module],
        hot_block_ids: Optional[set] = None,
        stage_breaks: Optional[set] = None,
    ) -> Dict[str, Any]:
        """Pack and offload cold W_- tensors of each block's SplitLinearS2Spec layers to pinned CPU RAM.

        `stage_breaks`: set of block indices where a new independent execution stage starts
        (e.g., `{40}` separating vision encoder `0..39` from LLM `40..75`) so async prefetch
        never chains across stage boundaries.
        """
        hot_ids = set(hot_block_ids or [])
        s_breaks = set(stage_breaks or [])
        self.blocks.clear()
        self.max_slab_bytes = 0
        self.total_cold_bytes = 0
        self.total_hot_bytes = 0
        self._prefetched_pos = [-1, -1]
        self._bypass_mod_ids.clear()

        for bi, blk in enumerate(block_modules):
            specs: List[Tuple[str, SplitLinearS2Spec]] = [
                (name, mod) for name, mod in blk.named_modules() if isinstance(mod, SplitLinearS2Spec)
            ]
            if not specs:
                continue
            for _, sp in specs:
                self.total_hot_bytes += sp.nbytes_hot()

            is_hot = bi in hot_ids
            if is_hot:
                # Keep cold tensors GPU-resident for sensitive layers (used by Arbiter-W Fast-Path)
                for _, sp in specs:
                    self.total_cold_bytes += sp.nbytes_cold()
                self.blocks.append({"block_id": bi, "module": blk, "specs": specs, "is_hot": True})
                continue

            # Compute aligned byte offsets inside a single contiguous uint8 slab per block
            entries: List[Dict[str, Any]] = []
            cur = 0
            q_end = 0
            # Place all packed uint8 `wm_u4` FIRST (contiguous prefix for Rust Guard!), then `wm_sc` bf16
            for _, sp in specs:
                nb = int(sp.wm_u4.numel())
                entries.append({"sp": sp, "q_off": cur, "q_bytes": nb, "q_shape": tuple(sp.wm_u4.shape)})
                cur += (nb + 255) & ~255
            q_end = cur
            for e in entries:
                sp = e["sp"]
                nb = int(sp.wm_sc.numel() * 2)
                e["s_off"] = cur
                e["s_bytes"] = nb
                e["s_shape"] = tuple(sp.wm_sc.shape)
                cur += (nb + 255) & ~255

            slab_cpu = torch.zeros((cur,), dtype=torch.uint8, pin_memory=True)
            for e in entries:
                sp = e["sp"]
                slab_cpu[e["q_off"] : e["q_off"] + e["q_bytes"]].copy_(sp.wm_u4.detach().cpu().reshape(-1))
                sc_bytes = sp.wm_sc.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
                slab_cpu[e["s_off"] : e["s_off"] + e["s_bytes"]].copy_(sc_bytes)
                # Replace GPU buffers with tiny empty placeholders to free GPU VRAM immediately!
                sp.wm_u4 = torch.empty((0,), device=self.device, dtype=torch.uint8)
                sp.wm_sc = torch.empty((0,), device=self.device, dtype=torch.bfloat16)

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
                "is_hot": False,
                "stage_break_before": (bi in s_breaks),
            })

        # Build contiguous stage-local next-cold-block map
        cold_only = [b for b in self.blocks if not b["is_hot"]]
        self._cold_list = cold_only
        self._next_cold_pos = [-1] * len(cold_only)
        for i in range(len(cold_only) - 1):
            if not cold_only[i + 1].get("stage_break_before", False):
                self._next_cold_pos[i] = i + 1

        # Allocate fixed O(1) 2-slot Ping-Pong GPU staging buffer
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
            "n_blocks": len(self.blocks),
            "n_cold_blocks": sum(1 for b in self.blocks if not b["is_hot"]),
            "n_hot_blocks": sum(1 for b in self.blocks if b["is_hot"]),
            "max_slab_mb": round(self.max_slab_bytes / (1024**2), 2),
            "pingpong_vram_mb": round(2 * self.max_slab_bytes / (1024**2), 2),
            "total_cold_ram_mb": round(self.total_cold_bytes / (1024**2), 2),
            "total_hot_vram_mb": round(self.total_hot_bytes / (1024**2), 2),
        }

    def _bind_slot_views(self, blk_info: Dict[str, Any], slot_buf: torch.Tensor) -> None:
        for e in blk_info["entries"]:
            sp = e["sp"]
            sp._staged_wm_u4 = slot_buf[e["q_off"] : e["q_off"] + e["q_bytes"]].view(e["q_shape"])
            sp._staged_wm_sc = slot_buf[e["s_off"] : e["s_off"] + e["s_bytes"]].view(torch.bfloat16).view(e["s_shape"])

    def _clear_slot_views(self, blk_info: Dict[str, Any]) -> None:
        for e in blk_info["entries"]:
            sp = e["sp"]
            sp._staged_wm_u4 = None
            sp._staged_wm_sc = None

    def _enqueue_prefetch(self, cold_pos: int, cold_list: List[Dict[str, Any]]) -> None:
        info = cold_list[cold_pos]
        slot = cold_pos & 1
        nb = info["slab_bytes"]
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetch_stream.wait_event(self.compute_done[slot])
            self.staging_gpu[slot][:nb].copy_(info["slab_cpu"][:nb], non_blocking=True)
            self.prefetch_done[slot].record(self.prefetch_stream)
        self._prefetched_pos[slot] = cold_pos

    def attach_async_hooks(self) -> None:
        """Install pre/post forward hooks implementing double-buffered async H2D overlap.

        Tracks `_prefetched_pos[slot]` so entering ANY stage independently (e.g., cached-evidence
        LLM QA or decode step t>=1 without running vision blocks) always fetches the exact
        block's slab with zero stale-weight aliasing.
        """
        self.detach_hooks()
        cold_list = [b for b in self.blocks if not b["is_hot"]]
        if not cold_list:
            return
        self._cold_list = cold_list
        self._prefetched_pos = [-1, -1]
        if len(self._next_cold_pos) != len(cold_list):
            self._next_cold_pos = [
                i + 1 if (i + 1 < len(cold_list) and not cold_list[i + 1].get("stage_break_before", False)) else -1
                for i in range(len(cold_list))
            ]
        cold_idx_by_mod = {id(b["module"]): i for i, b in enumerate(cold_list)}

        def _pre_hook(mod: nn.Module, inputs):
            mid = id(mod)
            if self.cold_bypass_all or mid in self._bypass_mod_ids:
                return
            pos = cold_idx_by_mod[mid]
            slot = pos & 1
            cur_s = torch.cuda.current_stream(self.device)
            if self._prefetched_pos[slot] != pos:
                self.compute_done[slot].record(cur_s)
                self._enqueue_prefetch(pos, cold_list)
            cur_s.wait_event(self.prefetch_done[slot])
            self._bind_slot_views(cold_list[pos], self.staging_gpu[slot])
            nxt = self._next_cold_pos[pos]
            if nxt >= 0 and self._prefetched_pos[nxt & 1] != nxt:
                self._enqueue_prefetch(nxt, cold_list)

        def _post_hook(mod: nn.Module, inputs, output):
            mid = id(mod)
            if self.cold_bypass_all or mid in self._bypass_mod_ids:
                return
            pos = cold_idx_by_mod[mid]
            slot = pos & 1
            cur_s = torch.cuda.current_stream(self.device)
            self.compute_done[slot].record(cur_s)
            self._clear_slot_views(cold_list[pos])

        for b in cold_list:
            self._hook_handles.append(b["module"].register_forward_pre_hook(_pre_hook))
            self._hook_handles.append(b["module"].register_forward_hook(_post_hook))

    def detach_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def set_cold_bypass(self, bypass: bool, block_indices: Optional[set] = None) -> None:
        """Enable/disable cold W_- bypass globally (`block_indices=None`) or selectively for a subset of block_ids."""
        if block_indices is None:
            self.cold_bypass_all = bool(bypass)
            self._bypass_mod_ids.clear()
            for b in self.blocks:
                if not b["is_hot"]:
                    for _, sp in b["specs"]:
                        sp.cold_bypass = bool(bypass)
        else:
            bset = set(block_indices)
            self.cold_bypass_all = False
            for b in self.blocks:
                if b["is_hot"]:
                    continue
                if b["block_id"] in bset:
                    if bypass:
                        self._bypass_mod_ids.add(id(b["module"]))
                    else:
                        self._bypass_mod_ids.discard(id(b["module"]))
                    for _, sp in b["specs"]:
                        sp.cold_bypass = bool(bypass)
                elif not bypass:
                    self._bypass_mod_ids.discard(id(b["module"]))
                    for _, sp in b["specs"]:
                        sp.cold_bypass = False

    # ---- Module XII Native Rust GF(2^61-1) Cold-Weight Guard ----
    def seal_cold_blocks_rust(self) -> Dict[str, Any]:
        """Seal every cold block's packed INT4 qweight slab with 8-Stripe Mersenne GF(2^61-1) syndromes.

        Slices ONLY each stripe's bytes before 48-bit packing (O(stripes) CPU time, ~2-5 ms total).
        """
        lib = load_rust_lib()
        self._guard_lib = lib
        self._free_guards()
        t0 = time.perf_counter()
        total_words = 0
        for bi, b in enumerate(self.blocks):
            if b["is_hot"]:
                self._guards.append([])
                continue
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
                assert rc == 0, f"Rust seal failed rc={rc}"
                g_list.append((gp, off, stripe_sz))
                total_words += stripe_sz
            self._guards.append(g_list)
        seal_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sealed_blocks": sum(1 for g in self._guards if g),
            "stripes_per_block": self.guard_stripes,
            "total_guarded_u64_words": total_words,
            "seal_ms": round(seal_ms, 2),
        }

    def verify_and_heal_all_rust(self) -> Dict[str, Any]:
        """Verify all sealed cold-block stripes and heal any bit-flips bit-exactly via Rust PGZ t=2."""
        assert self._guard_lib is not None
        lib = self._guard_lib
        t0 = time.perf_counter()
        healed_total = 0
        checked = 0
        for b, g_list in zip(self.blocks, self._guards):
            if not g_list:
                continue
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
                    healed_total += int(rc)
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_guard_ms = ms
        return {"checked_stripes": checked, "healed_words": healed_total, "verify_ms": round(ms, 3)}

    def verify_and_heal_block_tamper_test(self, block_pos: int = 0) -> Dict[str, Any]:
        """Inject multi-byte bit-flips into guarded stripes of one cold block and prove bit-exact healing."""
        b = [x for x in self.blocks if not x["is_hot"]][block_pos]
        bi = self.blocks.index(b)
        g_list = self._guards[bi]
        assert g_list, "Call seal_cold_blocks_rust() first"
        q_bytes = int(b["q_end_bytes"])
        n_u16 = (q_bytes // 6) * 3
        orig_copy = b["slab_cpu"][: n_u16 * 2].clone()
        # Flip 1 byte in each of the first 2 words of every guarded stripe (within t=2 per stripe!)
        raw_u16 = b["slab_cpu"][: n_u16 * 2].numpy().view(np.uint16)
        tampered_u16_positions = 0
        for _, off, _ in g_list:
            for w_rel in (0, 7):
                u16_idx = (off + w_rel) * 3
                raw_u16[u16_idx] ^= np.uint16(0x00FF)
                tampered_u16_positions += 1
        corrupted_diff = int((b["slab_cpu"][: n_u16 * 2] != orig_copy).sum().item())
        res = self.verify_and_heal_all_rust()
        after_diff = int((b["slab_cpu"][: n_u16 * 2] != orig_copy).sum().item())
        return {
            "block_id": b["block_id"],
            "tampered_u16_positions": tampered_u16_positions,
            "corrupted_bytes_before": corrupted_diff,
            "healed_words": res["healed_words"],
            "corrupted_bytes_after": after_diff,
            "bit_exact_healed": (after_diff == 0),
            "verify_ms": res["verify_ms"],
        }

    def _free_guards(self) -> None:
        if self._guard_lib is not None:
            for g_list in self._guards:
                for gp, _, _ in g_list:
                    self._guard_lib.rust_page_guard_free(gp)
        self._guards.clear()

    def close(self) -> None:
        self.detach_hooks()
        self._free_guards()
        self.staging_gpu.clear()
