#!/usr/bin/env python3
"""Blackwell SM 12.0 CUDA-Graph-Safe Triton Fused Kernels for Three-Door V2 (Qwen3-VL-8B BF16).

Implements 6 fused kernels with 1-element GPU scalar pointers so an entire 36-layer
decode step (including dynamic P and C2 lengths) can be captured in a single CUDA Graph:
  1. triton_rmsnorm_door1_bf16         : Fused L2-norm + Module XI Cayley Door 1 + RMSNorm
  2. triton_residual_add_rmsnorm_bf16  : Fused residual x += delta + RMSNorm
  3. triton_qknorm_mrope_scatter_t1    : Fused QK-Norm + T=1 M-RoPE + P-cache scatter
  4. triton_three_door_flash_decode_t1 : Unified Split-K Online-Softmax over P and C2 U C3_recall
  5. triton_swiglu_bf16                : Fused SiLU/J-parity-SwiGLU on contiguous [gate | up]
  6. triton_advance_state_t1           : Single-thread GPU scalar increment (pos_seq, pos_rope, p_len)
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_door1_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps: tl.constexpr,
    r0: tl.constexpr,
    thresh: tl.constexpr,
    DOOR1_ENABLED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_H)
    x = tl.load(x_ptr + offs).to(tl.float32)

    if DOOR1_ENABLED:
        abs_x = tl.abs(x)
        m = tl.maximum(tl.max(abs_x, axis=0), 1e-8)
        scaled = x / m
        norm = m * tl.sqrt(tl.maximum(tl.sum(scaled * scaled, axis=0), 1e-16))
        if norm > thresh:
            u = tl.minimum(1.0, thresh / norm)
            cayley_sin = (2.0 * u) / (1.0 + u * u)
            r_target = r0 * (1.0 + cayley_sin)
            x = x * (r_target / norm)
            tl.store(x_ptr + offs, x.to(tl.bfloat16))

    var = tl.sum(x * x, axis=0) / BLOCK_H
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs).to(tl.float32)
    out = (x * inv_rms) * w
    tl.store(out_ptr + offs, out.to(tl.bfloat16))


@triton.jit
def _residual_add_rmsnorm_kernel(
    x_ptr,
    delta_ptr,
    w_ptr,
    out_ptr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_H)
    x = tl.load(x_ptr + offs).to(tl.float32) + tl.load(delta_ptr + offs).to(tl.float32)
    tl.store(x_ptr + offs, x.to(tl.bfloat16))
    var = tl.sum(x * x, axis=0) / BLOCK_H
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, ((x * inv_rms) * w).to(tl.bfloat16))


@triton.jit
def _qknorm_mrope_scatter_t1_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    inv_freq_ptr,
    pos_rope_ptr,
    p_len_ptr,
    q_out_ptr,
    p_k_buf_ptr,
    p_v_buf_ptr,
    p_kp_buf_ptr,
    p_stride_h: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HALF_D: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, HALF_D)
    p_slot = tl.load(p_len_ptr)

    if pid < NUM_Q_HEADS:
        qh = pid
        src = qkv_ptr + qh * (2 * HALF_D)
        x_lo = tl.load(src + offs).to(tl.float32)
        x_hi = tl.load(src + HALF_D + offs).to(tl.float32)
        ss = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
        inv_rms = tl.rsqrt(ss / (2 * HALF_D) + eps)
        w_lo = tl.load(q_norm_w_ptr + offs).to(tl.float32)
        w_hi = tl.load(q_norm_w_ptr + HALF_D + offs).to(tl.float32)
        nx_lo = (x_lo * inv_rms) * w_lo
        nx_hi = (x_hi * inv_rms) * w_hi

        pos_r = tl.load(pos_rope_ptr).to(tl.float32)
        invf = tl.load(inv_freq_ptr + offs).to(tl.float32)
        ang = pos_r * invf
        c = tl.cos(ang)
        s = tl.sin(ang)
        rx_lo = nx_lo * c - nx_hi * s
        rx_hi = nx_hi * c + nx_lo * s

        dst = q_out_ptr + qh * (2 * HALF_D)
        tl.store(dst + offs, rx_lo.to(tl.bfloat16))
        tl.store(dst + HALF_D + offs, rx_hi.to(tl.bfloat16))
    elif pid < NUM_Q_HEADS + NUM_KV_HEADS:
        kh = pid - NUM_Q_HEADS
        src = qkv_ptr + (NUM_Q_HEADS + kh) * (2 * HALF_D)
        x_lo = tl.load(src + offs).to(tl.float32)
        x_hi = tl.load(src + HALF_D + offs).to(tl.float32)
        ss = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
        inv_rms = tl.rsqrt(ss / (2 * HALF_D) + eps)
        w_lo = tl.load(k_norm_w_ptr + offs).to(tl.float32)
        w_hi = tl.load(k_norm_w_ptr + HALF_D + offs).to(tl.float32)
        nx_lo = (x_lo * inv_rms) * w_lo
        nx_hi = (x_hi * inv_rms) * w_hi

        dst_kp = p_kp_buf_ptr + kh * p_stride_h + p_slot * (2 * HALF_D)
        tl.store(dst_kp + offs, nx_lo.to(tl.bfloat16))
        tl.store(dst_kp + HALF_D + offs, nx_hi.to(tl.bfloat16))

        pos_r = tl.load(pos_rope_ptr).to(tl.float32)
        invf = tl.load(inv_freq_ptr + offs).to(tl.float32)
        ang = pos_r * invf
        c = tl.cos(ang)
        s = tl.sin(ang)
        rx_lo = nx_lo * c - nx_hi * s
        rx_hi = nx_hi * c + nx_lo * s

        dst_k = p_k_buf_ptr + kh * p_stride_h + p_slot * (2 * HALF_D)
        tl.store(dst_k + offs, rx_lo.to(tl.bfloat16))
        tl.store(dst_k + HALF_D + offs, rx_hi.to(tl.bfloat16))
    else:
        vh = pid - NUM_Q_HEADS - NUM_KV_HEADS
        src = qkv_ptr + (NUM_Q_HEADS + NUM_KV_HEADS + vh) * (2 * HALF_D)
        v_lo = tl.load(src + offs)
        v_hi = tl.load(src + HALF_D + offs)
        dst_v = p_v_buf_ptr + vh * p_stride_h + p_slot * (2 * HALF_D)
        tl.store(dst_v + offs, v_lo)
        tl.store(dst_v + HALF_D + offs, v_hi)


@triton.jit
def _three_door_flash_stage1_kernel(
    q_ptr,
    p_k_ptr,
    p_v_ptr,
    p_len_ptr,
    c2_k_ptr,
    c2_v_ptr,
    c2_len_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    p_stride_h: tl.constexpr,
    c2_stride_h: tl.constexpr,
    scale: tl.constexpr,
    N_REP: tl.constexpr,
    P_SPLITS: tl.constexpr,
    C2_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    kv_h = tl.program_id(0)
    sp = tl.program_id(1)
    total_splits = P_SPLITS + C2_SPLITS

    if sp < P_SPLITS:
        total_n = tl.load(p_len_ptr) + 1
        n_sp = P_SPLITS
        sp_loc = sp
        k_base = p_k_ptr + kv_h * p_stride_h
        v_base = p_v_ptr + kv_h * p_stride_h
    else:
        total_n = tl.load(c2_len_ptr)
        n_sp = C2_SPLITS
        sp_loc = sp - P_SPLITS
        k_base = c2_k_ptr + kv_h * c2_stride_h
        v_base = c2_v_ptr + kv_h * c2_stride_h

    chunk = tl.cdiv(total_n, n_sp)
    s_lo = sp_loc * chunk
    s_hi = tl.minimum(total_n, s_lo + chunk)

    offs_q = tl.arange(0, Q_PAD)
    offs_d = tl.arange(0, HEAD_DIM)

    if s_lo >= s_hi:
        lse_off = (kv_h * total_splits + sp) * N_REP + offs_q
        tl.store(mid_lse_ptr + lse_off, tl.full((Q_PAD,), -1e9, dtype=tl.float32), mask=offs_q < N_REP)
        o_off = ((kv_h * total_splits + sp) * N_REP + offs_q[:, None]) * HEAD_DIM + offs_d[None, :]
        tl.store(mid_o_ptr + o_off, tl.zeros((Q_PAD, HEAD_DIM), dtype=tl.float32), mask=(offs_q[:, None] < N_REP))
        return

    # Load [Q_PAD, HEAD_DIM] BF16 (only rows 0..N_REP-1 active)
    q_ptrs = q_ptr + (kv_h * N_REP + offs_q[:, None]) * HEAD_DIM + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=(offs_q[:, None] < N_REP), other=0.0).to(tl.bfloat16)

    m_i = tl.full((Q_PAD,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((Q_PAD,), dtype=tl.float32)
    acc = tl.zeros((Q_PAD, HEAD_DIM), dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(s_lo, s_hi, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < s_hi
        # Load K_T: [HEAD_DIM, BLOCK_N] for direct tl.dot(q_tile, k_t)
        k_ptrs = k_base + n_idx[None, :] * HEAD_DIM + offs_d[:, None]
        k_t = tl.load(k_ptrs, mask=n_mask[None, :], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q_tile, k_t, out_dtype=tl.float32) * scale
        qk = tl.where(n_mask[None, :], qk, -1e9)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = v_base + n_idx[:, None] * HEAD_DIM + offs_d[None, :]
        v_tile = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    acc = acc * inv_l[:, None]
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))

    lse_off = (kv_h * total_splits + sp) * N_REP + offs_q
    tl.store(mid_lse_ptr + lse_off, lse, mask=offs_q < N_REP)
    o_off = ((kv_h * total_splits + sp) * N_REP + offs_q[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(mid_o_ptr + o_off, acc, mask=(offs_q[:, None] < N_REP))


@triton.jit
def _three_door_flash_stage2_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    out_ptr,
    N_REP: tl.constexpr,
    TOTAL_SPLITS: tl.constexpr,
    PAD_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    qh = tl.program_id(0)
    kv_h = qh // N_REP
    r_h = qh % N_REP

    offs_s = tl.arange(0, PAD_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    s_mask = offs_s < TOTAL_SPLITS

    lse_ptrs = mid_lse_ptr + (kv_h * TOTAL_SPLITS + offs_s) * N_REP + r_h
    lse_vec = tl.load(lse_ptrs, mask=s_mask, other=-1e9)
    m_max = tl.max(lse_vec, axis=0)
    w = tl.where(s_mask & (lse_vec > -1e8), tl.exp(lse_vec - m_max), 0.0)
    w_sum = tl.maximum(tl.sum(w, axis=0), 1e-12)

    o_ptrs = mid_o_ptr + ((kv_h * TOTAL_SPLITS + offs_s[:, None]) * N_REP + r_h) * HEAD_DIM + offs_d[None, :]
    o_vals = tl.load(o_ptrs, mask=s_mask[:, None], other=0.0)
    out_vec = tl.sum(w[:, None] * o_vals, axis=0) / w_sum
    tl.store(out_ptr + qh * HEAD_DIM + offs_d, out_vec.to(tl.bfloat16))


@triton.jit
def _swiglu_kernel(
    gu_ptr,
    out_ptr,
    INTER_SIZE: tl.constexpr,
    USE_J_PARITY: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = offs < INTER_SIZE
    g = tl.load(gu_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + INTER_SIZE + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_J_PARITY:
        # Exact J-parity hyperbolic identity: SiLU(g) === 0.5*g + 0.5*g*tanh(0.5*g)
        # where tanh(0.5*g) === 2*sigmoid(g) - 1 (overflow-free)
        half_g = 0.5 * g
        tanh_hg = 2.0 * tl.sigmoid(g) - 1.0
        act = half_g + half_g * tanh_hg
    else:
        act = g * tl.sigmoid(g)
    tl.store(out_ptr + offs, (act * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _advance_state_t1_kernel(pos_seq_ptr, pos_rope_ptr, p_len_ptr):
    tl.store(pos_seq_ptr, tl.load(pos_seq_ptr) + 1)
    tl.store(pos_rope_ptr, tl.load(pos_rope_ptr) + 1)
    tl.store(p_len_ptr, tl.load(p_len_ptr) + 1)


# ---------------------------------------------------------------------------
# Python Launch Wrappers (Zero Host Sync, CUDA-Graph Capture Safe)
# ---------------------------------------------------------------------------
def triton_rmsnorm_door1_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
    r0: float = 1.0,
    thresh: float = 1e6,
    door1_enabled: bool = False,
) -> None:
    _rmsnorm_door1_kernel[(1,)](
        x,
        weight,
        out,
        eps=eps,
        r0=float(r0),
        thresh=float(thresh),
        DOOR1_ENABLED=bool(door1_enabled),
        BLOCK_H=4096,
        num_warps=16,
    )


def triton_residual_add_rmsnorm_bf16(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    _residual_add_rmsnorm_kernel[(1,)](
        x,
        delta,
        weight,
        out,
        eps=eps,
        BLOCK_H=4096,
        num_warps=16,
    )


def triton_qknorm_mrope_scatter_t1(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_freq: torch.Tensor,
    pos_rope_ptr: torch.Tensor,
    p_len_ptr: torch.Tensor,
    q_out: torch.Tensor,
    p_k_buf: torch.Tensor,
    p_v_buf: torch.Tensor,
    p_kp_buf: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    _qknorm_mrope_scatter_t1_kernel[(48,)](
        qkv,
        q_norm_w,
        k_norm_w,
        inv_freq,
        pos_rope_ptr,
        p_len_ptr,
        q_out,
        p_k_buf,
        p_v_buf,
        p_kp_buf,
        p_stride_h=p_k_buf.shape[1] * 128,
        NUM_Q_HEADS=32,
        NUM_KV_HEADS=8,
        HALF_D=64,
        eps=eps,
        num_warps=2,
    )


def triton_three_door_flash_decode_t1(
    q: torch.Tensor,
    p_k: torch.Tensor,
    p_v: torch.Tensor,
    p_len_ptr: torch.Tensor,
    c2_k: torch.Tensor,
    c2_v: torch.Tensor,
    c2_len_ptr: torch.Tensor,
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    out: torch.Tensor,
    scale: float = 1.0 / math.sqrt(128.0),
    p_splits: int = 2,
    c2_splits: int = 16,
    block_n: int = 64,
) -> None:
    _three_door_flash_stage1_kernel[(8, p_splits + c2_splits)](
        q,
        p_k,
        p_v,
        p_len_ptr,
        c2_k,
        c2_v,
        c2_len_ptr,
        mid_o,
        mid_lse,
        p_stride_h=p_k.shape[1] * 128,
        c2_stride_h=c2_k.shape[1] * 128,
        scale=scale,
        N_REP=4,
        P_SPLITS=p_splits,
        C2_SPLITS=c2_splits,
        HEAD_DIM=128,
        BLOCK_N=block_n,
        Q_PAD=16,
        num_warps=4,
        num_stages=2,
    )
    _three_door_flash_stage2_kernel[(32,)](
        mid_o,
        mid_lse,
        out,
        N_REP=4,
        TOTAL_SPLITS=p_splits + c2_splits,
        PAD_SPLITS=32,
        HEAD_DIM=128,
        num_warps=4,
    )


def triton_swiglu_bf16(
    gate_up: torch.Tensor,
    out: torch.Tensor,
    inter_size: int = 12288,
    use_j_parity: bool = False,
) -> None:
    block_i = 256
    _swiglu_kernel[(triton.cdiv(inter_size, block_i),)](
        gate_up,
        out,
        INTER_SIZE=inter_size,
        USE_J_PARITY=bool(use_j_parity),
        BLOCK_I=block_i,
        num_warps=4,
    )


def triton_advance_state_t1(
    pos_seq_ptr: torch.Tensor, pos_rope_ptr: torch.Tensor, p_len_ptr: torch.Tensor
) -> None:
    _advance_state_t1_kernel[(1,)](pos_seq_ptr, pos_rope_ptr, p_len_ptr, num_warps=1)


# ---------------------------------------------------------------------------
# Standalone Unit Verification & Blackwell SM 12.0 Microbenchmark
# ---------------------------------------------------------------------------
def run_unit_test_and_microbench() -> None:
    import time
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    dt = torch.bfloat16
    torch.manual_seed(0)

    # 1. RMSNorm + Door 1 (clean & 50,000x spike)
    x = torch.randn(1, 4096, device=dev, dtype=dt)
    w = torch.randn(4096, device=dev, dtype=dt)
    out = torch.empty_like(x)
    triton_rmsnorm_door1_bf16(x, w, out, eps=1e-6, r0=11.7, thresh=1170.0, door1_enabled=True)
    ref_norm = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(dt)
    diff_rms = (out.float() - ref_norm.float()).abs().max().item()
    assert diff_rms < 5e-2, f"RMSNorm diff={diff_rms}"

    x_sp = x.clone()
    x_sp[0, :4] = 500000.0
    x_sp_ref = x_sp.clone()
    triton_rmsnorm_door1_bf16(x_sp, w, out, eps=1e-6, r0=11.7, thresh=1170.0, door1_enabled=True)
    assert float(x_sp.float().norm().item()) < 30.0, "Door 1 failed to contain spike!"

    # 2. Residual + RMSNorm
    delta = torch.randn(1, 4096, device=dev, dtype=dt)
    x_res = x.clone()
    triton_residual_add_rmsnorm_bf16(x_res, delta, w, out, eps=1e-6)
    ref_x = x + delta
    ref_out = (ref_x.float() * torch.rsqrt(ref_x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(dt)
    assert (out.float() - ref_out.float()).abs().max().item() < 5e-2

    # 3. QK-Norm + T=1 M-RoPE + Scatter
    qkv = torch.randn(6144, device=dev, dtype=dt)
    qn_w = torch.randn(128, device=dev, dtype=dt)
    kn_w = torch.randn(128, device=dev, dtype=dt)
    inv_freq = 1.0 / (5000000.0 ** (torch.arange(0, 128, 2, device=dev, dtype=torch.float32) / 128.0))
    pos_rope = torch.tensor([1234], device=dev, dtype=torch.int32)
    p_len = torch.tensor([260], device=dev, dtype=torch.int32)
    q_out = torch.empty(32, 128, device=dev, dtype=dt)
    p_k = torch.randn(8, 324, 128, device=dev, dtype=dt)
    p_v = torch.randn(8, 324, 128, device=dev, dtype=dt)
    p_kp = torch.randn(8, 324, 128, device=dev, dtype=dt)

    triton_qknorm_mrope_scatter_t1(qkv, qn_w, kn_w, inv_freq, pos_rope, p_len, q_out, p_k, p_v, p_kp, eps=1e-6)
    # PyTorch reference
    q_raw = qkv[:4096].view(32, 128).float()
    q_n = q_raw * torch.rsqrt(q_raw.pow(2).mean(-1, keepdim=True) + 1e-6) * qn_w.float()
    ang = 1234.0 * inv_freq
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    rot_q = (q_n * cos) + (torch.cat([-q_n[:, 64:], q_n[:, :64]], dim=-1) * sin)
    q_cos = float(F.cosine_similarity(q_out.float().flatten(), rot_q.flatten(), dim=0).item())
    assert q_cos > 0.9999, f"Q cos={q_cos}"

    # 4. Three-Door Flash Decode T=1 (P=261 + C2=4608)
    c2_k = torch.randn(8, 8704, 128, device=dev, dtype=dt)
    c2_v = torch.randn(8, 8704, 128, device=dev, dtype=dt)
    c2_len = torch.tensor([4608], device=dev, dtype=torch.int32)
    mid_o = torch.empty(8, 18, 4, 128, device=dev, dtype=torch.float32)
    mid_lse = torch.empty(8, 18, 4, device=dev, dtype=torch.float32)
    attn_out = torch.empty(1, 4096, device=dev, dtype=dt)

    triton_three_door_flash_decode_t1(q_out, p_k, p_v, p_len, c2_k, c2_v, c2_len, mid_o, mid_lse, attn_out)
    # Reference exact online softmax over P[:261] U C2[:4608]
    k_all = torch.cat([p_k[:, :261, :], c2_k[:, :4608, :]], dim=1).float()
    v_all = torch.cat([p_v[:, :261, :], c2_v[:, :4608, :]], dim=1).float()
    sc = torch.matmul(q_out.view(8, 4, 128).float(), k_all.transpose(-2, -1)) * (1.0 / math.sqrt(128.0))
    ref_a = torch.matmul(F.softmax(sc, dim=-1), v_all).reshape(1, 4096)
    a_cos = float(F.cosine_similarity(attn_out.float().flatten(), ref_a.flatten(), dim=0).item())
    a_diff = float((attn_out.float() - ref_a).abs().max().item())
    assert a_cos > 0.9999 and a_diff < 2e-2, f"Attn cos={a_cos}, diff={a_diff}"

    # 5. SwiGLU & J-parity SwiGLU
    gu = torch.randn(24576, device=dev, dtype=dt)
    sw_out = torch.empty(12288, device=dev, dtype=dt)
    triton_swiglu_bf16(gu, sw_out, use_j_parity=False)
    ref_sw = F.silu(gu[:12288].float()) * gu[12288:].float()
    assert float(F.cosine_similarity(sw_out.float(), ref_sw, dim=0).item()) > 0.9999
    triton_swiglu_bf16(gu, sw_out, use_j_parity=True)
    assert float(F.cosine_similarity(sw_out.float(), ref_sw, dim=0).item()) > 0.9999

    # 6. Microbenchmark Flash Decode T=1 (P=261, C2=4608) for block_n in (64, 128)
    for bn in (64, 128):
        for _ in range(20):
            triton_three_door_flash_decode_t1(
                q_out, p_k, p_v, p_len, c2_k, c2_v, c2_len, mid_o, mid_lse, attn_out, block_n=bn
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(300):
            triton_three_door_flash_decode_t1(
                q_out, p_k, p_v, p_len, c2_k, c2_v, c2_len, mid_o, mid_lse, attn_out, block_n=bn
            )
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) / 300 * 1e6
        print(f"triton_three_door_flash_decode_t1 (P=261, C2=4608, BLOCK_N={bn}): {us:.2f} us/layer -> 36L={us*36/1000:.2f} ms")

    print(f"SM120_TRITON_UNIT_TESTS_PASSED: q_cos={q_cos:.6f}, attn_cos={a_cos:.6f}, attn_max_diff={a_diff:.5f}")


if __name__ == "__main__":
    run_unit_test_and_microbench()
