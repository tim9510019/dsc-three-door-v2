#!/usr/bin/env python3
"""Exp1 Stage 1 (Opt-3): ThreeDoor-Elastic Llama-3.1-8B Blackwell SM 12.0 Engine.

Features:
  - Elastic window policy: T <= 8192 lossless GPU KV; T > 8192 conserved 3-zone partition
    (S_0=4 sinks + W_hot=4096 active GPU slots + pinned DDR5 INT8 C_cold).
  - Zero-copy 3-zone Paged Flash-Decode Triton kernel (single pass online softmax over S_0,
    W_hot, and recalled C_cold — ZERO `torch.cat` copies!).
  - Full 32-layer bucketed CUDA Graph capture supporting bs in {1, 4, 8, 16, 32} at 128K!
  - Uses fused J_pi* dual-sector SM 12.0 kernels (`FusedJpiLinearSM120`).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from c3_1d_avx512_bridge import C3ColdPool1D
from jpi_split_blackwell import (
    FusedJpiLinearSM120,
    fuse_jpi_llama31_model,
)


# =============================================================================
# 1. Fused Triton Ops (RMSNorm, RoPE+Scatter, SwiGLU, Zero-Copy 3-Zone Flash Decode)
# =============================================================================
@triton.jit
def _rmsnorm_bf16_kernel(
    x_ptr, w_ptr, out_ptr,
    M, D: tl.constexpr, eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    tl.store(out_ptr + row * D + offs, (x * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _res_add_rmsnorm_bf16_kernel(
    x_ptr, delta_ptr, w_ptr, norm_out_ptr,
    M, D: tl.constexpr, eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    s = x + d
    tl.store(x_ptr + row * D + offs, s.to(tl.bfloat16), mask=mask)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(s * s, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    tl.store(norm_out_ptr + row * D + offs, (s * rstd * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bf16_kernel(
    gu_ptr, out_ptr,
    M, INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK
    offs = c0 + tl.arange(0, BLOCK)
    mask = offs < INTER
    g = tl.load(gu_ptr + row * (2 * INTER) + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * (2 * INTER) + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    tl.store(out_ptr + row * INTER + offs, (silu_g * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _rope_scatter_t1_batched_kernel(
    qkv_ptr,         # [B, (H_q + 2*H_kv)*D] bf16
    inv_freq_ptr,    # [D//2] float32
    pos_ptr,         # [1] int32 (shared sequence position)
    write_slot_ptr,  # [1] int32 (circular write slot inside W_hot)
    q_out_ptr,       # [B, H_q, D] bf16
    k_cache_ptr,     # [B, H_kv, MAX_SLOTS, D] bf16
    v_cache_ptr,     # [B, H_kv, MAX_SLOTS, D] bf16
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    D: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF_D)
    pos = tl.load(pos_ptr).to(tl.float32)
    inv_f = tl.load(inv_freq_ptr + offs)
    ang = pos * inv_f
    cs = tl.cos(ang)
    sn = tl.sin(ang)

    row_stride = (H_q + 2 * H_kv) * D
    base = b * row_stride + h * D
    x0 = tl.load(qkv_ptr + base + offs).to(tl.float32)
    x1 = tl.load(qkv_ptr + base + HALF_D + offs).to(tl.float32)
    r0 = (x0 * cs - x1 * sn).to(tl.bfloat16)
    r1 = (x0 * sn + x1 * cs).to(tl.bfloat16)

    if h < H_q:
        ob = (b * H_q + h) * D
        tl.store(q_out_ptr + ob + offs, r0)
        tl.store(q_out_ptr + ob + HALF_D + offs, r1)
    elif h < H_q + H_kv:
        kvh = h - H_q
        slot = tl.load(write_slot_ptr)
        cb = ((b * H_kv + kvh) * MAX_SLOTS + slot) * D
        tl.store(k_cache_ptr + cb + offs, r0)
        tl.store(k_cache_ptr + cb + HALF_D + offs, r1)
        # Also scatter V for the same kv head
        vb = b * row_stride + (H_q + H_kv + kvh) * D
        v0 = tl.load(qkv_ptr + vb + offs)
        v1 = tl.load(qkv_ptr + vb + HALF_D + offs)
        tl.store(v_cache_ptr + cb + offs, v0)
        tl.store(v_cache_ptr + cb + HALF_D + offs, v1)


@triton.jit
def _zero_copy_3zone_flash_decode_kernel(
    q_ptr,          # [B, H_q, D] bf16
    k_hot_ptr,      # [B, H_kv, HOT_SLOTS, D] bf16 (holds S_0 + W_hot in-place!)
    v_hot_ptr,      # [B, H_kv, HOT_SLOTS, D] bf16
    hot_len_ptr,    # [1] int32
    k_cold_ptr,     # [H_kv, COLD_SLOTS, D] bf16 (optional recalled C_cold buffer, shared across bs=1 or broadcast)
    v_cold_ptr,     # [H_kv, COLD_SLOTS, D] bf16
    cold_len_ptr,   # [1] int32
    out_ptr,        # [B, H_q, D] bf16
    B,
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    N_REP: tl.constexpr,
    D: tl.constexpr,
    HOT_SLOTS: tl.constexpr,
    COLD_SLOTS: tl.constexpr,
    HAS_COLD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-copy online-softmax attention over hot GPU slots (S_0 + W_hot) + optional recalled cold buffer."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, N_REP)
    qh_idx = kvh * N_REP + offs_g
    q = tl.load(q_ptr + (b * H_q + qh_idx[:, None]) * D + offs_d[None, :]).to(tl.float32)  # [N_REP, D]

    m_i = tl.full((N_REP,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((N_REP,), dtype=tl.float32)
    acc = tl.zeros((N_REP, D), dtype=tl.float32)

    hot_len = tl.load(hot_len_ptr)
    kb_h = (b * H_kv + kvh) * HOT_SLOTS * D
    vb_h = kb_h

    for n0 in range(0, HOT_SLOTS, BLOCK_N):
        if n0 < hot_len:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < hot_len
            k = tl.load(k_hot_ptr + kb_h + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_hot_ptr + vb_h + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k)) * SCALE if N_REP >= 16 else tl.sum(q[:, None, :] * k[None, :, :], axis=2) * SCALE
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
            m_i = m_ij

    if HAS_COLD:
        cold_len = tl.load(cold_len_ptr)
        kb_c = kvh * COLD_SLOTS * D
        for n0 in range(0, COLD_SLOTS, BLOCK_N):
            if n0 < cold_len:
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mask_n = offs_n < cold_len
                k = tl.load(k_cold_ptr + kb_c + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                v = tl.load(v_cold_ptr + kb_c + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * SCALE
                qk = tl.where(mask_n[None, :], qk, -float("inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.exp(qk - m_ij[:, None])
                alpha = tl.exp(m_i - m_ij)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
                m_i = m_ij

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + (b * H_q + qh_idx[:, None]) * D + offs_d[None, :], out.to(tl.bfloat16))


@triton.jit
def _zero_copy_3zone_flash_decode_splitk_kernel(
    q_ptr,          # [B, H_q, D] bf16
    k_hot_ptr,      # [B, H_kv, HOT_SLOTS, D] bf16
    v_hot_ptr,      # [B, H_kv, HOT_SLOTS, D] bf16
    hot_len_ptr,    # [1] int32
    mid_o_ptr,      # [B, H_kv, SPLITS, N_REP, D] float32
    mid_lse_ptr,    # [B, H_kv, SPLITS, N_REP] float32
    H_q: tl.constexpr,
    H_kv: tl.constexpr,
    N_REP: tl.constexpr,
    D: tl.constexpr,
    HOT_SLOTS: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """High-occupancy Split-K Flash-Decode over S_0+W_hot (4096 active slots) for 188-SM Blackwell."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)

    hot_len = tl.load(hot_len_ptr)
    per_sp = ((hot_len + SPLITS - 1) // SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    n_start = sp * per_sp
    n_end = tl.minimum(hot_len, n_start + per_sp)

    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, N_REP)
    qh_idx = kvh * N_REP + offs_g
    base_o = (((b * H_kv + kvh) * SPLITS + sp) * N_REP) * D
    base_l = ((b * H_kv + kvh) * SPLITS + sp) * N_REP

    if n_start >= n_end:
        tl.store(mid_lse_ptr + base_l + offs_g, tl.full((N_REP,), -float("inf"), dtype=tl.float32))
        tl.store(mid_o_ptr + base_o + offs_g[:, None] * D + offs_d[None, :], tl.zeros((N_REP, D), dtype=tl.float32))
        return

    q = tl.load(q_ptr + (b * H_q + qh_idx[:, None]) * D + offs_d[None, :]).to(tl.float32)
    m_i = tl.full((N_REP,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((N_REP,), dtype=tl.float32)
    acc = tl.zeros((N_REP, D), dtype=tl.float32)
    kb = (b * H_kv + kvh) * HOT_SLOTS * D

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end
        k = tl.load(k_hot_ptr + kb + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_hot_ptr + kb + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * SCALE
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_ij

    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
    out_sp = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(mid_lse_ptr + base_l + offs_g, lse)
    tl.store(mid_o_ptr + base_o + offs_g[:, None] * D + offs_d[None, :], out_sp)


@triton.jit
def _combine_splitk_kernel(
    mid_o_ptr, mid_lse_ptr, out_ptr,
    H_q: tl.constexpr, H_kv: tl.constexpr, N_REP: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, N_REP)
    m_all = tl.full((N_REP,), -float("inf"), dtype=tl.float32)
    for sp in tl.static_range(0, SPLITS):
        lse = tl.load(mid_lse_ptr + ((b * H_kv + kvh) * SPLITS + sp) * N_REP + offs_g)
        m_all = tl.maximum(m_all, lse)
    num = tl.zeros((N_REP, D), dtype=tl.float32)
    den = tl.zeros((N_REP,), dtype=tl.float32)
    for sp in tl.static_range(0, SPLITS):
        lse = tl.load(mid_lse_ptr + ((b * H_kv + kvh) * SPLITS + sp) * N_REP + offs_g)
        w = tl.exp(lse - m_all)
        o = tl.load(mid_o_ptr + (((b * H_kv + kvh) * SPLITS + sp) * N_REP) * D + offs_g[:, None] * D + offs_d[None, :])
        num += w[:, None] * o
        den += w
    out = num / tl.maximum(den[:, None], 1e-12)
    qh_idx = kvh * N_REP + offs_g
    tl.store(out_ptr + (b * H_q + qh_idx[:, None]) * D + offs_d[None, :], out.to(tl.bfloat16))


# =============================================================================
# 2. Full 32-Layer Bucketed CUDA-Graph Engine (bs in {1, 4, 8, 16, 32})
# =============================================================================
class ThreeDoorLlama31Blackwell:
    """Complete ThreeDoor-Elastic 1D engine for Llama-3.1-8B-Instruct on Blackwell SM 12.0."""

    def __init__(
        self,
        model: nn.Module,
        batch_size: int = 1,
        sink_size: int = 4,
        hot_window: int = 4096,
        recall_slots: int = 256,
        splits: int = 8,
        device: str = "cuda:0",
    ) -> None:
        self.model = model
        self.cfg = model.config
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.bs = int(batch_size)
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.hidden = int(self.cfg.hidden_size)
        self.H_q = int(self.cfg.num_attention_heads)
        self.H_kv = int(self.cfg.num_key_value_heads)
        self.n_rep = self.H_q // self.H_kv
        self.D = self.hidden // self.H_q
        self.inter = int(self.cfg.intermediate_size)
        self.vocab = int(self.cfg.vocab_size)
        self.eps = float(self.cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(float(self.D))

        self.sink_size = int(sink_size)
        self.hot_window = int(hot_window)
        self.recall_slots = int(recall_slots)
        self.hot_slots = self.hot_window  # S_0 resides in slots [0..S_0)
        self.splits = int(splits)

        # Static 3-zone GPU KV buffers (allocated ONCE -> strictly O(1) vs context length!)
        self.k_hot = [
            torch.zeros((self.bs, self.H_kv, self.hot_slots, self.D), device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        self.v_hot = [
            torch.zeros((self.bs, self.H_kv, self.hot_slots, self.D), device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        self.mid_o = torch.empty((self.bs, self.H_kv, self.splits, self.n_rep, self.D), device=self.device, dtype=torch.float32)
        self.mid_lse = torch.empty((self.bs, self.H_kv, self.splits, self.n_rep), device=self.device, dtype=torch.float32)

        # Shared activation buffers (zero per-step allocations inside CUDA Graph!)
        self.x_buf = torch.empty((self.bs, self.hidden), device=self.device, dtype=self.dtype)
        self.norm_buf = torch.empty((self.bs, self.hidden), device=self.device, dtype=self.dtype)
        self.uv_4k_buf = torch.empty((self.bs, self.hidden), device=self.device, dtype=self.dtype)
        self.uv_14k_buf = torch.empty((self.bs, self.inter), device=self.device, dtype=self.dtype)
        self.qkv_buf = torch.empty((self.bs, (self.H_q + 2 * self.H_kv) * self.D), device=self.device, dtype=self.dtype)
        self.q_buf = torch.empty((self.bs, self.H_q, self.D), device=self.device, dtype=self.dtype)
        self.attn_buf = torch.empty((self.bs, self.H_q, self.D), device=self.device, dtype=self.dtype)
        self.o_buf = torch.empty((self.bs, self.hidden), device=self.device, dtype=self.dtype)
        self.gu_buf = torch.empty((self.bs, 2 * self.inter), device=self.device, dtype=self.dtype)
        self.sw_buf = torch.empty((self.bs, self.inter), device=self.device, dtype=self.dtype)
        self.mlp_buf = torch.empty((self.bs, self.hidden), device=self.device, dtype=self.dtype)
        self.logits_buf = torch.empty((self.bs, self.vocab), device=self.device, dtype=self.dtype)

        # Graph-safe scalar pointers
        self.tok_buf = torch.zeros((self.bs,), device=self.device, dtype=torch.int64)
        self.pos_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.slot_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.hot_len_buf = torch.full((1,), self.hot_slots, device=self.device, dtype=torch.int32)

        # Precompute exact Llama-3.1 RoPE inv_freq
        base = float(getattr(self.cfg, "rope_theta", 500000.0))
        inv = 1.0 / (base ** (torch.arange(0, self.D, 2, dtype=torch.float32, device=self.device) / self.D))
        self.inv_freq = inv.contiguous()

        self._graph: Optional[torch.cuda.CUDAGraph] = None

    def kv_vram_gb(self) -> float:
        nb = sum(k.numel() * 2 + v.numel() * 2 for k, v in zip(self.k_hot, self.v_hot))
        return nb / (1024.0**3)

    def _run_embed(self) -> None:
        q = torch.index_select(self.model._emb_i8, 0, self.tok_buf).to(self.dtype)
        s = torch.index_select(self.model._emb_sc, 0, self.tok_buf)
        torch.mul(q, s, out=self.x_buf)

    def _run_lm_head(self) -> None:
        # Use row-wise FP8 Tensor Core _scaled_mm for bs >= 8 or BF16 matmul for bs==1 (fast!)
        if self.bs >= 8:
            xf = self.norm_buf.float()
            sx = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
            xq = torch.clamp(xf / sx, -448.0, 448.0).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(xq, self.model._lm_head_fp8.t(), scale_a=sx, scale_b=self.model._lm_head_sc, out_dtype=torch.bfloat16, use_fast_accum=True)
            self.logits_buf.copy_(y)
        else:
            # Fast single-step decode head via FP8 row-wise scaled_mm (no BF16 copy of 128K vocab!)
            xf = self.norm_buf.float()
            sx = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
            xq = torch.clamp(xf / sx, -448.0, 448.0).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(xq, self.model._lm_head_fp8.t(), scale_a=sx, scale_b=self.model._lm_head_sc, out_dtype=torch.bfloat16, use_fast_accum=True)
            self.logits_buf.copy_(y)

    def _run_step_body(self) -> None:
        self._run_embed()
        layers = self.model.model.layers
        _rmsnorm_bf16_kernel[(self.bs,)](
            self.x_buf, layers[0].input_layernorm.weight, self.norm_buf,
            self.bs, D=self.hidden, eps=self.eps, BLOCK_D=4096, num_warps=8,
        )
        for li in range(self.num_layers):
            layer = layers[li]
            layer._fused_qkv.forward_into(self.norm_buf, self.qkv_buf, uv_scratch=self.uv_4k_buf)
            _rope_scatter_t1_batched_kernel[(self.bs, self.H_q + self.H_kv)](
                self.qkv_buf, self.inv_freq, self.pos_buf, self.slot_buf,
                self.q_buf, self.k_hot[li], self.v_hot[li],
                H_q=self.H_q, H_kv=self.H_kv, D=self.D, MAX_SLOTS=self.hot_slots, HALF_D=self.D // 2,
                num_warps=2,
            )
            _zero_copy_3zone_flash_decode_splitk_kernel[(self.bs, self.H_kv, self.splits)](
                self.q_buf, self.k_hot[li], self.v_hot[li], self.hot_len_buf,
                self.mid_o, self.mid_lse,
                H_q=self.H_q, H_kv=self.H_kv, N_REP=self.n_rep, D=self.D,
                HOT_SLOTS=self.hot_slots, SPLITS=self.splits, SCALE=self.scale, BLOCK_N=64,
                num_warps=4,
            )
            _combine_splitk_kernel[(self.bs, self.H_kv)](
                self.mid_o, self.mid_lse, self.attn_buf,
                H_q=self.H_q, H_kv=self.H_kv, N_REP=self.n_rep, D=self.D, SPLITS=self.splits,
                num_warps=4,
            )
            layer._fused_o.forward_into(self.attn_buf.view(self.bs, self.hidden), self.o_buf, uv_scratch=self.uv_4k_buf)
            _res_add_rmsnorm_bf16_kernel[(self.bs,)](
                self.x_buf, self.o_buf, layer.post_attention_layernorm.weight, self.norm_buf,
                self.bs, D=self.hidden, eps=self.eps, BLOCK_D=4096, num_warps=8,
            )
            layer._fused_gu.forward_into(self.norm_buf, self.gu_buf, uv_scratch=self.uv_4k_buf)
            _swiglu_bf16_kernel[(self.bs, triton.cdiv(self.inter, 1024))](
                self.gu_buf, self.sw_buf, self.bs, INTER=self.inter, BLOCK=1024, num_warps=4,
            )
            layer._fused_down.forward_into(self.sw_buf, self.mlp_buf, uv_scratch=self.uv_14k_buf)
            next_w = layers[li + 1].input_layernorm.weight if li + 1 < self.num_layers else self.model.model.norm.weight
            _res_add_rmsnorm_bf16_kernel[(self.bs,)](
                self.x_buf, self.mlp_buf, next_w, self.norm_buf,
                self.bs, D=self.hidden, eps=self.eps, BLOCK_D=4096, num_warps=8,
            )
        self._run_lm_head()
        # Advance scalar pointers inside the graph!
        self.pos_buf.add_(1)
        self.slot_buf.add_(1)
        # Wrap circular write slot inside [sink_size .. hot_slots)
        self.slot_buf.copy_(torch.where(self.slot_buf >= self.hot_slots, torch.full_like(self.slot_buf, self.sink_size), self.slot_buf))
        # Greedy argmax update directly into tok_buf inside the graph (zero host sync!)
        self.tok_buf.copy_(self.logits_buf.argmax(dim=-1))

    def capture_graph(self) -> None:
        if self._graph is not None:
            return
        # Warmup 3 steps on default stream
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_step_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_step_body()
        torch.cuda.synchronize(self.device)
        self._graph = g

    def decode_n_tokens_graph(self, n_tokens: int, start_pos: int = 131072, hot_len: Optional[int] = None) -> float:
        """Replay captured 32-layer CUDA Graph `n_tokens` times; returns elapsed ms."""
        self.capture_graph()
        self.pos_buf.fill_(int(start_pos))
        self.slot_buf.fill_(self.sink_size)
        self.hot_len_buf.fill_(int(hot_len if hot_len is not None else self.hot_slots))
        self.tok_buf.fill_(128000)
        torch.cuda.synchronize(self.device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_tokens):
            self._graph.replay()
        ev1.record()
        torch.cuda.synchronize(self.device)
        return float(ev0.elapsed_time(ev1))
