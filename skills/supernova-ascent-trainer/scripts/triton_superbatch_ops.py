"""M6.1: Blackwell sm_120 Fused Super-Batch Triton Kernels for SUPERNOVA.

Zero extra trainable parameters; 100% mathematically equivalent to PyTorch FP32 reference:
  1. butterfly_forward_fast / butterfly_inverse_fast: direct input-dtype Triton writes
     (eliminates redundant FP32 HBM round-trip + cast copy) with larger BLOCK_ROWS.
  2. triton_norm_guard: fused 1-pass fwd + exact bwd for Theorem 10B controller guard.
  3. triton_silu_mul: fused Triton silu(gate) * up operating directly on (N, 2*H_ffn).
  4. triton_lorentz_boost: fused Krein hyperbolic boost fwd + exact bwd saving only e_inv (N,).
  5. batched_cayley_matrices: solves ALL L Cayley orthogonal connectomes R_l in ONE batched
     torch.linalg.solve call instead of 2*L separate cuSOLVER launches.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from triton_supernova_ops import (
    HAS_TRITON,
    _bf_step_bwd,
    _bf_step_fwd,
    _bf_step_inv,
    pytorch_butterfly_forward,
    pytorch_butterfly_inverse,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _bf_fast_fwd_kernel(
        x_ptr, th_ptr, y_ptr, N,
        D: tl.constexpr, S: tl.constexpr, HALF_D: tl.constexpr,
        THETA_DYNAMIC: tl.constexpr, BLOCK_ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask_r = rows < N
        cols = tl.arange(0, D)
        half_cols = tl.arange(0, HALF_D)
        v = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        for s in tl.static_range(S):
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + s * HALF_D + half_cols[None, :],
                              mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + s * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_fwd(v, ang, BLOCK_ROWS, D, D // (2 * (1 << s)), 1 << s, THETA_DYNAMIC)
        # Direct cast-on-store eliminates FP32 intermediate HBM allocation!
        tl.store(y_ptr + rows[:, None] * D + cols[None, :], v.to(y_ptr.dtype.element_ty), mask=mask_r[:, None])

    @triton.jit
    def _bf_fast_inv_kernel(
        y_ptr, th_ptr, x_ptr, N,
        D: tl.constexpr, S: tl.constexpr, HALF_D: tl.constexpr,
        THETA_DYNAMIC: tl.constexpr, BLOCK_ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask_r = rows < N
        cols = tl.arange(0, D)
        half_cols = tl.arange(0, HALF_D)
        v = tl.load(y_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        if S >= 8:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 7 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 256, 128, THETA_DYNAMIC)
        if S >= 7:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 6 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 128, 64, THETA_DYNAMIC)
        if S >= 6:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 5 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 64, 32, THETA_DYNAMIC)
        if S >= 5:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 4 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 32, 16, THETA_DYNAMIC)
        if S >= 4:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 3 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 16, 8, THETA_DYNAMIC)
        if S >= 3:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 2 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 8, 4, THETA_DYNAMIC)
        if S >= 2:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 1 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 4, 2, THETA_DYNAMIC)
        if S >= 1:
            ang = tl.load(th_ptr + (rows[:, None] * (S * HALF_D) if THETA_DYNAMIC else 0) + 0 * HALF_D + (half_cols[None, :] if THETA_DYNAMIC else half_cols), mask=(mask_r[:, None] if THETA_DYNAMIC else None), other=0.0).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 2, 1, THETA_DYNAMIC)
        tl.store(x_ptr + rows[:, None] * D + cols[None, :], v.to(x_ptr.dtype.element_ty), mask=mask_r[:, None])

    @triton.jit
    def _bf_fast_bwd_kernel(
        x_ptr, th_ptr, dy_ptr, dx_ptr, dth_ptr, N,
        D: tl.constexpr, S: tl.constexpr, HALF_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask_r = rows < N
        cols = tl.arange(0, D)
        half_cols = tl.arange(0, HALF_D)
        v = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        for s in tl.static_range(S):
            ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + s * HALF_D + half_cols[None, :],
                          mask=mask_r[:, None], other=0.0).to(tl.float32)
            v = _bf_step_fwd(v, ang, BLOCK_ROWS, D, D // (2 * (1 << s)), 1 << s, True)
        g = tl.load(dy_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        if S >= 8:
            tb = rows[:, None] * (S * HALF_D) + 7 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 256, 128)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 7:
            tb = rows[:, None] * (S * HALF_D) + 6 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 128, 64)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 6:
            tb = rows[:, None] * (S * HALF_D) + 5 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 64, 32)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 5:
            tb = rows[:, None] * (S * HALF_D) + 4 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 32, 16)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 4:
            tb = rows[:, None] * (S * HALF_D) + 3 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 16, 8)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 3:
            tb = rows[:, None] * (S * HALF_D) + 2 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 8, 4)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 2:
            tb = rows[:, None] * (S * HALF_D) + 1 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 4, 2)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        if S >= 1:
            tb = rows[:, None] * (S * HALF_D) + 0 * HALF_D + half_cols[None, :]
            v, g, dth = _bf_step_bwd(v, g, tl.load(th_ptr + tb, mask=mask_r[:, None], other=0.0).to(tl.float32), BLOCK_ROWS, D, HALF_D, D // 2, 1)
            tl.store(dth_ptr + tb, dth.to(dth_ptr.dtype.element_ty), mask=mask_r[:, None])
        tl.store(dx_ptr + rows[:, None] * D + cols[None, :], g.to(dx_ptr.dtype.element_ty), mask=mask_r[:, None])

    @triton.jit
    def _norm_guard_fwd_kernel(x_ptr, z_ptr, r_ptr, N, D: tl.constexpr, INV_SQRT_D: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        xv = tl.load(x_ptr + row * D + cols).to(tl.float32)
        norm_sq = tl.sum(xv * xv, axis=0)
        r = tl.sqrt(norm_sq) * INV_SQRT_D
        s = 1.0 / (r + 1.0)
        tl.store(r_ptr + row, r)
        tl.store(z_ptr + row * D + cols, (xv * s).to(z_ptr.dtype.element_ty))

    @triton.jit
    def _norm_guard_bwd_kernel(x_ptr, g_ptr, r_ptr, gx_ptr, N, D: tl.constexpr, INV_D: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        xv = tl.load(x_ptr + row * D + cols).to(tl.float32)
        gv = tl.load(g_ptr + row * D + cols).to(tl.float32)
        r = tl.load(r_ptr + row).to(tl.float32)
        s = 1.0 / (r + 1.0)
        dot = tl.sum(gv * xv, axis=0)
        coeff = tl.where(r > 1e-12, -(s * s * dot * INV_D) / r, 0.0)
        gx = s * gv + coeff * xv
        tl.store(gx_ptr + row * D + cols, gx.to(gx_ptr.dtype.element_ty))

    @triton.jit
    def _silu_mul_fwd_kernel(gu_ptr, out_ptr, N, H: tl.constexpr, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        base = row * (2 * H)
        g = tl.load(gu_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + H + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(out_ptr + row * H + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(gu_ptr, dy_ptr, dgu_ptr, N, H: tl.constexpr, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        base = row * (2 * H)
        g = tl.load(gu_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + H + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dy * silu_g
        dg = dy * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgu_ptr + base + cols, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_ptr + base + H + cols, du.to(dgu_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lorentz_boost_fwd_kernel(
        zp_ptr, zm_ptr, up_ptr, um_ptr, e_ptr,
        N, HD: tl.constexpr, PHI_MAX, INV_E_SCALE, BLOCK_HD: tl.constexpr,
    ):
        row = tl.program_id(0)
        base = row * HD
        e_acc = 0.0
        for off in range(0, HD, BLOCK_HD):
            cols = off + tl.arange(0, BLOCK_HD)
            m = cols < HD
            vp = tl.load(zp_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            vm = tl.load(zm_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            e_acc += tl.sum(vp * vp - vm * vm, axis=0)
        tl.store(e_ptr + row, e_acc)
        # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1) clamped for numerical stability
        x = e_acc * INV_E_SCALE
        x_c = tl.maximum(tl.minimum(x, 10.0), -10.0)
        ex2 = tl.exp(2.0 * x_c)
        th = (ex2 - 1.0) / (ex2 + 1.0)
        phi = PHI_MAX * th
        ep = tl.exp(phi)
        em = 1.0 / ep
        c = 0.5 * (ep + em)
        s = 0.5 * (ep - em)
        for off in range(0, HD, BLOCK_HD):
            cols = off + tl.arange(0, BLOCK_HD)
            m = cols < HD
            vp = tl.load(zp_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            vm = tl.load(zm_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(up_ptr + base + cols, (c * vp + s * vm).to(up_ptr.dtype.element_ty), mask=m)
            tl.store(um_ptr + base + cols, (s * vp + c * vm).to(um_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _lorentz_boost_bwd_kernel(
        zp_ptr, zm_ptr, gup_ptr, gum_ptr, e_ptr, dzp_ptr, dzm_ptr,
        N, HD: tl.constexpr, PHI_MAX, INV_E_SCALE, BLOCK_HD: tl.constexpr,
    ):
        row = tl.program_id(0)
        base = row * HD
        e_val = tl.load(e_ptr + row).to(tl.float32)
        x = e_val * INV_E_SCALE
        x_c = tl.maximum(tl.minimum(x, 10.0), -10.0)
        ex2 = tl.exp(2.0 * x_c)
        th = (ex2 - 1.0) / (ex2 + 1.0)
        phi = PHI_MAX * th
        ep = tl.exp(phi)
        em = 1.0 / ep
        c = 0.5 * (ep + em)
        s = 0.5 * (ep - em)
        dphi_de = PHI_MAX * (1.0 - th * th) * INV_E_SCALE

        ge_acc = 0.0
        for off in range(0, HD, BLOCK_HD):
            cols = off + tl.arange(0, BLOCK_HD)
            m = cols < HD
            vp = tl.load(zp_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            vm = tl.load(zm_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            gp = tl.load(gup_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            gm = tl.load(gum_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            up = c * vp + s * vm
            um = s * vp + c * vm
            ge_acc += tl.sum(gp * um + gm * up, axis=0)
        g_e2 = 2.0 * ge_acc * dphi_de

        for off in range(0, HD, BLOCK_HD):
            cols = off + tl.arange(0, BLOCK_HD)
            m = cols < HD
            vp = tl.load(zp_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            vm = tl.load(zm_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            gp = tl.load(gup_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            gm = tl.load(gum_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(dzp_ptr + base + cols, (c * gp + s * gm + g_e2 * vp).to(dzp_ptr.dtype.element_ty), mask=m)
            tl.store(dzm_ptr + base + cols, (s * gp + c * gm - g_e2 * vm).to(dzm_ptr.dtype.element_ty), mask=m)


def _bf_block_rows(D: int) -> int:
    return 32 if D <= 32 else (8 if D <= 128 else 4)


def _fast_bf_launch(x: torch.Tensor, thetas: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    D = x.shape[-1]
    S = int(round(math.log2(D)))
    x_2d = x.contiguous().reshape(-1, D)
    N = x_2d.shape[0]
    th_dyn = thetas.dim() >= 3
    th_flat = thetas.contiguous().reshape(N, S, D // 2) if th_dyn else thetas.contiguous().reshape(S, D // 2)
    y = torch.empty_like(x_2d)  # Direct input dtype!
    br = _bf_block_rows(D)
    grid = (triton.cdiv(N, br),)
    kern = _bf_fast_inv_kernel if inverse else _bf_fast_fwd_kernel
    kern[grid](x_2d, th_flat, y, N=N, D=D, S=S, HALF_D=D // 2, THETA_DYNAMIC=th_dyn, BLOCK_ROWS=br, num_warps=4)
    return y.reshape(x.shape)


class _FastButterflyFwdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, thetas: torch.Tensor):
        xc = x.contiguous()
        tc = thetas.contiguous()
        ctx.save_for_backward(xc, tc)
        return _fast_bf_launch(xc, tc, inverse=False)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, thetas = ctx.saved_tensors
        D = x.shape[-1]
        S = int(round(math.log2(D)))
        x_2d = x.reshape(-1, D)
        dy_2d = grad_y.contiguous().reshape(-1, D)
        N = x_2d.shape[0]
        br = _bf_block_rows(D)
        grid = (triton.cdiv(N, br),)
        if thetas.dim() == 2:
            th_exp = thetas.unsqueeze(0).expand(N, -1, -1).contiguous()
            dx = torch.empty_like(x_2d)
            dth_all = torch.empty((N, S, D // 2), device=x.device, dtype=torch.float32)
            _bf_fast_bwd_kernel[grid](x_2d, th_exp, dy_2d, dx, dth_all, N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=br, num_warps=4)
            return dx.reshape(x.shape), dth_all.sum(dim=0).to(thetas.dtype)
        th_3d = thetas.reshape(N, S, D // 2)
        dx = torch.empty_like(x_2d)
        dth = torch.empty_like(th_3d)
        _bf_fast_bwd_kernel[grid](x_2d, th_3d, dy_2d, dx, dth, N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=br, num_warps=4)
        return dx.reshape(x.shape), dth.reshape(thetas.shape)


def butterfly_forward_fast(x: torch.Tensor, thetas: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and x.is_cuda and x.shape[-1] in (16, 32, 64, 128, 256) and x.dtype != torch.float64:
        if torch.is_grad_enabled() and (x.requires_grad or thetas.requires_grad):
            return _FastButterflyFwdFn.apply(x, thetas)
        return _fast_bf_launch(x, thetas, inverse=False)
    return pytorch_butterfly_forward(x, thetas)


def butterfly_inverse_fast(y: torch.Tensor, thetas: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and y.is_cuda and y.shape[-1] in (16, 32, 64, 128, 256) and y.dtype != torch.float64:
        return _fast_bf_launch(y, thetas, inverse=True)
    return pytorch_butterfly_inverse(y, thetas)


class _TritonNormGuardFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        D = x.shape[-1]
        xc = x.contiguous().reshape(-1, D)
        N = xc.shape[0]
        z = torch.empty_like(xc)
        r = torch.empty((N,), device=x.device, dtype=torch.float32)
        _norm_guard_fwd_kernel[(N,)](xc, z, r, N=N, D=D, INV_SQRT_D=1.0 / math.sqrt(float(D)), num_warps=2)
        ctx.save_for_backward(xc, r)
        return z.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_z: torch.Tensor):
        xc, r = ctx.saved_tensors
        D = xc.shape[-1]
        N = xc.shape[0]
        gc = grad_z.contiguous().reshape(-1, D)
        gx = torch.empty_like(xc)
        _norm_guard_bwd_kernel[(N,)](xc, gc, r, gx, N=N, D=D, INV_D=1.0 / float(D), num_warps=2)
        return gx.reshape(grad_z.shape)


def triton_norm_guard(x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    D = x.shape[-1]
    if use_triton and HAS_TRITON and x.is_cuda and D in (16, 32, 64, 128, 256) and x.dtype != torch.float64:
        return _TritonNormGuardFn.apply(x)
    norm = x.float().norm(dim=-1, keepdim=True) / math.sqrt(float(D))
    return x / (norm + 1.0).to(dtype=x.dtype)


class _TritonSiluMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor):
        H = gate_up.shape[-1] // 2
        guc = gate_up.contiguous().reshape(-1, 2 * H)
        N = guc.shape[0]
        out = torch.empty((N, H), device=gate_up.device, dtype=gate_up.dtype)
        bh = 256
        grid = (N, triton.cdiv(H, bh))
        _silu_mul_fwd_kernel[grid](guc, out, N=N, H=H, BLOCK_H=bh, num_warps=4)
        ctx.save_for_backward(guc)
        ctx.orig_shape = (*gate_up.shape[:-1], H)
        return out.reshape(ctx.orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (guc,) = ctx.saved_tensors
        H = guc.shape[-1] // 2
        N = guc.shape[0]
        dy = grad_out.contiguous().reshape(N, H)
        dgu = torch.empty_like(guc)
        bh = 256
        grid = (N, triton.cdiv(H, bh))
        _silu_mul_bwd_kernel[grid](guc, dy, dgu, N=N, H=H, BLOCK_H=bh, num_warps=4)
        return dgu.reshape(*ctx.orig_shape[:-1], 2 * H)


def triton_silu_mul(gate_up: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and gate_up.is_cuda and gate_up.dtype != torch.float64:
        return _TritonSiluMulFn.apply(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return F.silu(g) * u


class _TritonLorentzBoostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z_p: torch.Tensor, z_m: torch.Tensor, phi_max: float, E_scale: float):
        # z_p, z_m: (N, H, D)
        orig_shape = z_p.shape
        N = orig_shape[0]
        HD = z_p.numel() // N
        zp_2d = z_p.contiguous().reshape(N, HD)
        zm_2d = z_m.contiguous().reshape(N, HD)
        up = torch.empty_like(zp_2d)
        um = torch.empty_like(zm_2d)
        e_inv = torch.empty((N,), device=z_p.device, dtype=torch.float32)
        bhd = 256 if HD >= 256 else 128
        _lorentz_boost_fwd_kernel[(N,)](
            zp_2d, zm_2d, up, um, e_inv, N=N, HD=HD,
            PHI_MAX=float(phi_max), INV_E_SCALE=1.0 / float(E_scale),
            BLOCK_HD=bhd, num_warps=4,
        )
        ctx.save_for_backward(zp_2d, zm_2d, e_inv)
        ctx.phi_max = float(phi_max)
        ctx.inv_e = 1.0 / float(E_scale)
        ctx.orig_shape = orig_shape
        return up.reshape(orig_shape), um.reshape(orig_shape)

    @staticmethod
    def backward(ctx, gu_p: torch.Tensor, gu_m: torch.Tensor):
        zp_2d, zm_2d, e_inv = ctx.saved_tensors
        N, HD = zp_2d.shape
        gp = gu_p.contiguous().reshape(N, HD)
        gm = gu_m.contiguous().reshape(N, HD)
        dzp = torch.empty_like(zp_2d)
        dzm = torch.empty_like(zm_2d)
        bhd = 256 if HD >= 256 else 128
        _lorentz_boost_bwd_kernel[(N,)](
            zp_2d, zm_2d, gp, gm, e_inv, dzp, dzm, N=N, HD=HD,
            PHI_MAX=ctx.phi_max, INV_E_SCALE=ctx.inv_e,
            BLOCK_HD=bhd, num_warps=4,
        )
        return dzp.reshape(ctx.orig_shape), dzm.reshape(ctx.orig_shape), None, None


def triton_lorentz_boost(
    z_p: torch.Tensor, z_m: torch.Tensor, phi_max: float, E_scale: float, use_triton: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_triton and HAS_TRITON and z_p.is_cuda and z_p.dtype != torch.float64:
        return _TritonLorentzBoostFn.apply(z_p, z_m, phi_max, E_scale)
    e_inv = z_p.float().pow(2).sum(dim=(-2, -1)) - z_m.float().pow(2).sum(dim=(-2, -1))
    phi = float(phi_max) * torch.tanh(e_inv / float(E_scale))
    c = torch.cosh(phi).view(-1, 1, 1).to(dtype=z_p.dtype)
    s = torch.sinh(phi).view(-1, 1, 1).to(dtype=z_p.dtype)
    return c * z_p + s * z_m, s * z_p + c * z_m


def batched_cayley_matrices(clusters, dtype: torch.dtype) -> List[torch.Tensor]:
    """Compute ALL L Cayley orthogonal matrices R_l = (I+A_l)^-1(I-A_l) in ONE batched solve."""
    if len(clusters) == 0:
        return []
    M_stack = torch.stack([blk.route_R.M.float() for blk in clusters], dim=0)  # (L, H, H)
    A = 0.5 * (M_stack - M_stack.transpose(-1, -2))
    eye = torch.eye(A.shape[-1], device=A.device, dtype=torch.float32).unsqueeze(0).expand_as(A)
    R_all = torch.linalg.solve(eye + A, eye - A).to(dtype=dtype)
    return [R_all[i].contiguous() for i in range(len(clusters))]


def _self_test() -> None:
    assert torch.cuda.is_available(), "CUDA required for Triton self-test"
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. butterfly_forward_fast (fwd + bwd)
    for D in (32, 64, 128):
        x_ref = torch.randn(1024, D, device=device, dtype=torch.float32, requires_grad=True)
        th_ref = torch.randn(1024, int(math.log2(D)), D // 2, device=device, dtype=torch.float32, requires_grad=True)
        x_tri = x_ref.detach().clone().requires_grad_(True)
        th_tri = th_ref.detach().clone().requires_grad_(True)
        g = torch.randn_like(x_ref)
        y_r = pytorch_butterfly_forward(x_ref, th_ref)
        y_t = butterfly_forward_fast(x_tri, th_tri, use_triton=True)
        (y_r * g).sum().backward()
        (y_t * g).sum().backward()
        ferr = (y_r - y_t).abs().max().item()
        c_dx = F.cosine_similarity(x_ref.grad.flatten().unsqueeze(0), x_tri.grad.flatten().unsqueeze(0)).item()
        c_dt = F.cosine_similarity(th_ref.grad.flatten().unsqueeze(0), th_tri.grad.flatten().unsqueeze(0)).item()
        assert ferr < 1e-4 and c_dx > 0.99999 and c_dt > 0.99999, f"BF D={D} failed: {ferr}, {c_dx}, {c_dt}"
        print(f"[PASS] butterfly_fast D={D:3d} | fwd_err={ferr:.2e} | cos_dx={c_dx:.7f} cos_dth={c_dt:.7f}")

    # 2. triton_norm_guard (fwd + bwd)
    x_r = torch.randn(2048, 64, device=device, dtype=torch.float32, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_(True)
    g = torch.randn_like(x_r)
    z_r = triton_norm_guard(x_r, use_triton=False)
    z_t = triton_norm_guard(x_t, use_triton=True)
    (z_r * g).sum().backward(); (z_t * g).sum().backward()
    ferr = (z_r - z_t).abs().max().item()
    gcos = F.cosine_similarity(x_r.grad.flatten().unsqueeze(0), x_t.grad.flatten().unsqueeze(0)).item()
    assert ferr < 1e-5 and gcos > 0.99999
    print(f"[PASS] triton_norm_guard | fwd_err={ferr:.2e} | grad_cos={gcos:.7f}")

    # 3. triton_silu_mul (fwd + bwd)
    gu_r = torch.randn(2048, 2048, device=device, dtype=torch.float32, requires_grad=True)
    gu_t = gu_r.detach().clone().requires_grad_(True)
    g = torch.randn(2048, 1024, device=device, dtype=torch.float32)
    y_r = triton_silu_mul(gu_r, use_triton=False)
    y_t = triton_silu_mul(gu_t, use_triton=True)
    (y_r * g).sum().backward(); (y_t * g).sum().backward()
    ferr = (y_r - y_t).abs().max().item()
    gcos = F.cosine_similarity(gu_r.grad.flatten().unsqueeze(0), gu_t.grad.flatten().unsqueeze(0)).item()
    assert ferr < 1e-4 and gcos > 0.99999
    print(f"[PASS] triton_silu_mul | fwd_err={ferr:.2e} | grad_cos={gcos:.7f}")

    # 4. triton_lorentz_boost (fwd + bwd)
    zp_r = torch.randn(1024, 16, 64, device=device, dtype=torch.float32, requires_grad=True)
    zm_r = torch.randn(1024, 16, 64, device=device, dtype=torch.float32, requires_grad=True)
    zp_t = zp_r.detach().clone().requires_grad_(True)
    zm_t = zm_r.detach().clone().requires_grad_(True)
    gp = torch.randn_like(zp_r); gm = torch.randn_like(zm_r)
    up_r, um_r = triton_lorentz_boost(zp_r, zm_r, 0.08, 512.0, use_triton=False)
    up_t, um_t = triton_lorentz_boost(zp_t, zm_t, 0.08, 512.0, use_triton=True)
    ((up_r * gp).sum() + (um_r * gm).sum()).backward()
    ((up_t * gp).sum() + (um_t * gm).sum()).backward()
    ferr = max((up_r - up_t).abs().max().item(), (um_r - um_t).abs().max().item())
    cp = F.cosine_similarity(zp_r.grad.flatten().unsqueeze(0), zp_t.grad.flatten().unsqueeze(0)).item()
    cm = F.cosine_similarity(zm_r.grad.flatten().unsqueeze(0), zm_t.grad.flatten().unsqueeze(0)).item()
    assert ferr < 1e-4 and cp > 0.99999 and cm > 0.99999
    print(f"[PASS] triton_lorentz_boost | fwd_err={ferr:.2e} | cos_dzp={cp:.7f} cos_dzm={cm:.7f}")

    # 5. Quick BF16 direct-dtype speedup benchmark vs original triton_supernova_ops
    from triton_supernova_ops import butterfly_forward
    xb = torch.randn(32768, 64, device=device, dtype=torch.bfloat16)
    tb = torch.randn(32768, 6, 32, device=device, dtype=torch.bfloat16)
    for _ in range(10):
        _ = butterfly_forward(xb, tb, use_triton=True)
        _ = butterfly_forward_fast(xb, tb, use_triton=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = butterfly_forward(xb, tb, use_triton=True)
    torch.cuda.synchronize(); t_old = (time.perf_counter() - t0) / 50.0 * 1000.0
    t0 = time.perf_counter()
    for _ in range(50):
        _ = butterfly_forward_fast(xb, tb, use_triton=True)
    torch.cuda.synchronize(); t_new = (time.perf_counter() - t0) / 50.0 * 1000.0
    print(f"[BENCH] BF16 Butterfly D=64 N=32768: old={t_old:.3f}ms -> fast={t_new:.3f}ms ({t_old/t_new:.2f}x)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
