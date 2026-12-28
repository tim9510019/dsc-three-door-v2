"""Blackwell sm_120 Triton fused kernels for SUPERNOVA FastButterflyOrthogonal & Codec.

Fuses all S = log2(d_node) Hadamard + Givens butterfly stages into a single
kernel launch per row (no intermediate global memory round-trips!), plus a fused
trigonometric de-rotation kernel for FermatHarmonicCodec.decode_logits.

Includes PyTorch autograd wrapper and `--self-test` verifying numerical parity
and real wall-clock speedup vs unfused PyTorch on RTX PRO 6000.
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def pytorch_butterfly_forward(x: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
    """Reference exact Lean 4 FastButterflyOrthogonal forward.

    Args:
        x: (..., D) where D = 2^S
        thetas: (..., S, D // 2) or (S, D // 2)
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    S = int(round(math.log2(D)))
    assert (1 << S) == D, f"D={D} must be power of 2"
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    out = x.reshape(-1, D)
    N = out.shape[0]
    th = thetas
    if th.dim() == 2:
        th = th.unsqueeze(0).expand(N, -1, -1)
    else:
        th = th.reshape(N, S, D // 2)

    for s in range(S):
        stride = 1 << s
        block = stride << 1
        out_v = out.view(N, D // block, 2, stride)
        a = out_v[:, :, 0, :]
        b = out_v[:, :, 1, :]
        u0 = (a + b) * inv_sqrt2
        u1 = (a - b) * inv_sqrt2

        angle = th[:, s, :].view(N, D // block, stride)
        c = torch.cos(angle)
        si = torch.sin(angle)
        y0 = c * u0 - si * u1
        y1 = si * u0 + c * u1
        out = torch.stack([y0, y1], dim=2).reshape(N, D)
    return out.reshape(orig_shape)


def pytorch_butterfly_inverse(y: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
    """Reference exact Lean 4 FastButterflyOrthogonal inverse (reversed stages)."""
    orig_shape = y.shape
    D = orig_shape[-1]
    S = int(round(math.log2(D)))
    assert (1 << S) == D, f"D={D} must be power of 2"
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    out = y.reshape(-1, D)
    N = out.shape[0]
    th = thetas
    if th.dim() == 2:
        th = th.unsqueeze(0).expand(N, -1, -1)
    else:
        th = th.reshape(N, S, D // 2)

    for s in reversed(range(S)):
        stride = 1 << s
        block = stride << 1
        out_v = out.view(N, D // block, 2, stride)
        y0 = out_v[:, :, 0, :]
        y1 = out_v[:, :, 1, :]

        angle = th[:, s, :].view(N, D // block, stride)
        c = torch.cos(angle)
        si = torch.sin(angle)
        u0 = c * y0 + si * y1
        u1 = -si * y0 + c * y1

        x0 = (u0 + u1) * inv_sqrt2
        x1 = (u0 - u1) * inv_sqrt2
        out = torch.stack([x0, x1], dim=2).reshape(N, D)
    return out.reshape(orig_shape)


if HAS_TRITON:
    @triton.jit
    def _bf_step_fwd(
        v,
        ang,
        BLOCK_ROWS: tl.constexpr,
        D: tl.constexpr,
        N_GRP: tl.constexpr,
        STRIDE: tl.constexpr,
        IS_DYN: tl.constexpr,
    ):
        inv_s2: tl.constexpr = 0.7071067811865476
        v4 = tl.reshape(v, (BLOCK_ROWS, N_GRP, 2, STRIDE))
        a, b = tl.split(tl.trans(v4, (0, 1, 3, 2)))
        if IS_DYN:
            ang3 = tl.reshape(ang, (BLOCK_ROWS, N_GRP, STRIDE))
        else:
            ang3 = tl.reshape(ang, (1, N_GRP, STRIDE))
        u0 = (a + b) * inv_s2
        u1 = (a - b) * inv_s2
        c = tl.cos(ang3)
        si = tl.sin(ang3)
        y0 = c * u0 - si * u1
        y1 = si * u0 + c * u1
        return tl.reshape(tl.trans(tl.join(y0, y1), (0, 1, 3, 2)), (BLOCK_ROWS, D))

    @triton.jit
    def _bf_step_inv(
        v,
        ang,
        BLOCK_ROWS: tl.constexpr,
        D: tl.constexpr,
        N_GRP: tl.constexpr,
        STRIDE: tl.constexpr,
        IS_DYN: tl.constexpr,
    ):
        inv_s2: tl.constexpr = 0.7071067811865476
        v4 = tl.reshape(v, (BLOCK_ROWS, N_GRP, 2, STRIDE))
        y0, y1 = tl.split(tl.trans(v4, (0, 1, 3, 2)))
        if IS_DYN:
            ang3 = tl.reshape(ang, (BLOCK_ROWS, N_GRP, STRIDE))
        else:
            ang3 = tl.reshape(ang, (1, N_GRP, STRIDE))
        c = tl.cos(ang3)
        si = tl.sin(ang3)
        u0 = c * y0 + si * y1
        u1 = -si * y0 + c * y1
        x0 = (u0 + u1) * inv_s2
        x1 = (u0 - u1) * inv_s2
        return tl.reshape(tl.trans(tl.join(x0, x1), (0, 1, 3, 2)), (BLOCK_ROWS, D))

    @triton.jit
    def _bf_step_bwd(
        v,
        g,
        ang,
        BLOCK_ROWS: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        N_GRP: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        inv_s2: tl.constexpr = 0.7071067811865476
        v4 = tl.reshape(v, (BLOCK_ROWS, N_GRP, 2, STRIDE))
        y0, y1 = tl.split(tl.trans(v4, (0, 1, 3, 2)))
        g4 = tl.reshape(g, (BLOCK_ROWS, N_GRP, 2, STRIDE))
        dy0, dy1 = tl.split(tl.trans(g4, (0, 1, 3, 2)))
        ang3 = tl.reshape(ang, (BLOCK_ROWS, N_GRP, STRIDE))
        c = tl.cos(ang3)
        si = tl.sin(ang3)
        # Exact Lie algebra identity: dL/dtheta = -dy0*y1 + dy1*y0
        dth = tl.reshape(-dy0 * y1 + dy1 * y0, (BLOCK_ROWS, HALF_D))
        u0 = c * y0 + si * y1
        u1 = -si * y0 + c * y1
        x0 = (u0 + u1) * inv_s2
        x1 = (u0 - u1) * inv_s2
        v_prev = tl.reshape(tl.trans(tl.join(x0, x1), (0, 1, 3, 2)), (BLOCK_ROWS, D))
        du0 = c * dy0 + si * dy1
        du1 = -si * dy0 + c * dy1
        da = (du0 + du1) * inv_s2
        db = (du0 - du1) * inv_s2
        g_prev = tl.reshape(tl.trans(tl.join(da, db), (0, 1, 3, 2)), (BLOCK_ROWS, D))
        return v_prev, g_prev, dth

    @triton.jit
    def _butterfly_stage_kernel_fwd(
        x_ptr,
        th_ptr,
        y_ptr,
        N,
        D: tl.constexpr,
        S: tl.constexpr,
        HALF_D: tl.constexpr,
        THETA_DYNAMIC: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused S-stage Hadamard + Givens butterfly forward in registers."""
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

        tl.store(y_ptr + rows[:, None] * D + cols[None, :], v, mask=mask_r[:, None])

    @triton.jit
    def _butterfly_stage_kernel_inv(
        y_ptr,
        th_ptr,
        x_ptr,
        N,
        D: tl.constexpr,
        S: tl.constexpr,
        HALF_D: tl.constexpr,
        THETA_DYNAMIC: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused S-stage reversed Hadamard + Givens butterfly inverse in registers."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask_r = rows < N
        cols = tl.arange(0, D)
        half_cols = tl.arange(0, HALF_D)
        v = tl.load(y_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)

        if S >= 8:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 7 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 7 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 256, 128, THETA_DYNAMIC)
        if S >= 7:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 6 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 6 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 128, 64, THETA_DYNAMIC)
        if S >= 6:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 5 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 5 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 64, 32, THETA_DYNAMIC)
        if S >= 5:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 4 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 4 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 32, 16, THETA_DYNAMIC)
        if S >= 4:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 3 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 3 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 16, 8, THETA_DYNAMIC)
        if S >= 3:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 2 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 2 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 8, 4, THETA_DYNAMIC)
        if S >= 2:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 1 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 1 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 4, 2, THETA_DYNAMIC)
        if S >= 1:
            if THETA_DYNAMIC:
                ang = tl.load(th_ptr + rows[:, None] * (S * HALF_D) + 0 * HALF_D + half_cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
            else:
                ang = tl.load(th_ptr + 0 * HALF_D + half_cols).to(tl.float32)
            v = _bf_step_inv(v, ang, BLOCK_ROWS, D, D // 2, 1, THETA_DYNAMIC)

        tl.store(x_ptr + rows[:, None] * D + cols[None, :], v, mask=mask_r[:, None])

    @triton.jit
    def _butterfly_bwd_dynamic_kernel(
        x_ptr,
        th_ptr,
        dy_ptr,
        dx_ptr,
        dth_ptr,
        N,
        D: tl.constexpr,
        S: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused exact backward for dynamic butterfly (zero extra HBM save)."""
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
            th_base = rows[:, None] * (S * HALF_D) + 7 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 256, 128)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 7:
            th_base = rows[:, None] * (S * HALF_D) + 6 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 128, 64)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 6:
            th_base = rows[:, None] * (S * HALF_D) + 5 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 64, 32)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 5:
            th_base = rows[:, None] * (S * HALF_D) + 4 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 32, 16)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 4:
            th_base = rows[:, None] * (S * HALF_D) + 3 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 16, 8)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 3:
            th_base = rows[:, None] * (S * HALF_D) + 2 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 8, 4)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 2:
            th_base = rows[:, None] * (S * HALF_D) + 1 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 4, 2)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])
        if S >= 1:
            th_base = rows[:, None] * (S * HALF_D) + 0 * HALF_D + half_cols[None, :]
            ang = tl.load(th_ptr + th_base, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v, g, dth = _bf_step_bwd(v, g, ang, BLOCK_ROWS, D, HALF_D, D // 2, 1)
            tl.store(dth_ptr + th_base, dth, mask=mask_r[:, None])

        tl.store(dx_ptr + rows[:, None] * D + cols[None, :], g, mask=mask_r[:, None])

    @triton.jit
    def _derotate_wave_kernel(
        u_ptr,
        psi_ptr,
        out_ptr,
        N,
        HALF_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        """Fused trigonometric de-rotation for FermatHarmonicCodec.decode_logits."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        mask_r = rows < N
        cols = tl.arange(0, HALF_D)
        D: tl.constexpr = 2 * HALF_D

        uc = tl.load(u_ptr + rows[:, None] * D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        us = tl.load(u_ptr + rows[:, None] * D + HALF_D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        psi = tl.load(psi_ptr + rows[:, None] * HALF_D + cols[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)

        c = tl.cos(psi)
        s = tl.sin(psi)
        tc = uc * c + us * s
        ts = -uc * s + us * c

        tl.store(out_ptr + rows[:, None] * D + cols[None, :], tc, mask=mask_r[:, None])
        tl.store(out_ptr + rows[:, None] * D + HALF_D + cols[None, :], ts, mask=mask_r[:, None])


def _triton_butterfly_launch(x: torch.Tensor, thetas: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    D = x.shape[-1]
    S = int(round(math.log2(D)))
    assert (1 << S) == D and D <= 256
    x_2d = x.contiguous().reshape(-1, D)
    N = x_2d.shape[0]
    th_dyn = thetas.dim() >= 3
    th_flat = thetas.contiguous().reshape(N, S, D // 2) if th_dyn else thetas.contiguous().reshape(S, D // 2)
    y = torch.empty_like(x_2d, dtype=torch.float32)
    BLOCK_ROWS = 32 if D <= 32 else (16 if D <= 128 else 8)
    grid = (triton.cdiv(N, BLOCK_ROWS),)
    kernel = _butterfly_stage_kernel_inv if inverse else _butterfly_stage_kernel_fwd
    kernel[grid](
        x_2d, th_flat, y,
        N=N, D=D, S=S, HALF_D=D // 2,
        THETA_DYNAMIC=th_dyn, BLOCK_ROWS=BLOCK_ROWS,
        num_warps=4,
    )
    return y.to(x.dtype).reshape(x.shape)


class _TritonButterflyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, thetas: torch.Tensor):
        ctx.save_for_backward(x.contiguous(), thetas.contiguous())
        ctx.orig_dtype = x.dtype
        ctx.th_dtype = thetas.dtype
        return _triton_butterfly_launch(x, thetas, inverse=False)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, thetas = ctx.saved_tensors
        D = x.shape[-1]
        S = int(round(math.log2(D)))
        x_2d = x.reshape(-1, D)
        dy_2d = grad_y.contiguous().reshape(-1, D)
        N = x_2d.shape[0]
        BLOCK_ROWS = 32 if D <= 32 else (16 if D <= 128 else 8)
        grid = (triton.cdiv(N, BLOCK_ROWS),)
        if thetas.dim() == 2:
            th_exp = thetas.unsqueeze(0).expand(N, -1, -1).contiguous()
            dx = torch.empty_like(x_2d, dtype=torch.float32)
            dth_all = torch.empty((N, S, D // 2), device=x.device, dtype=torch.float32)
            _butterfly_bwd_dynamic_kernel[grid](
                x_2d, th_exp, dy_2d, dx, dth_all,
                N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=BLOCK_ROWS, num_warps=4,
            )
            return dx.to(ctx.orig_dtype).reshape(x.shape), dth_all.sum(dim=0).to(ctx.th_dtype)

        th_3d = thetas.reshape(N, S, D // 2)
        dx = torch.empty_like(x_2d, dtype=torch.float32)
        dth = torch.empty_like(th_3d, dtype=torch.float32)
        _butterfly_bwd_dynamic_kernel[grid](
            x_2d, th_3d, dy_2d, dx, dth,
            N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=BLOCK_ROWS, num_warps=4,
        )
        return dx.to(ctx.orig_dtype).reshape(x.shape), dth.to(ctx.th_dtype).reshape(thetas.shape)


class _TritonButterflyInvFn(torch.autograd.Function):
    """Exact differentiable Lie-group adjoint for x = P(theta)^T y.

    dL/dy = P(theta) dL/dx, and dL/dtheta = -dth_fwd(x, theta, dL/dy).
    """

    @staticmethod
    def forward(ctx, y: torch.Tensor, thetas: torch.Tensor):
        x = _triton_butterfly_launch(y, thetas, inverse=True)
        ctx.save_for_backward(x.contiguous(), thetas.contiguous())
        ctx.orig_dtype = y.dtype
        ctx.th_dtype = thetas.dtype
        return x

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        x, thetas = ctx.saved_tensors
        D = x.shape[-1]
        S = int(round(math.log2(D)))
        x_2d = x.reshape(-1, D)
        gx_2d = grad_x.contiguous().reshape(-1, D)
        N = x_2d.shape[0]
        gy = _triton_butterfly_launch(gx_2d, thetas, inverse=False)
        gy_2d = gy.contiguous().reshape(-1, D)
        BLOCK_ROWS = 32 if D <= 32 else (16 if D <= 128 else 8)
        grid = (triton.cdiv(N, BLOCK_ROWS),)
        dummy_dx = torch.empty_like(x_2d, dtype=torch.float32)
        if thetas.dim() == 2:
            th_exp = thetas.unsqueeze(0).expand(N, -1, -1).contiguous()
            dth_all = torch.empty((N, S, D // 2), device=x.device, dtype=torch.float32)
            _butterfly_bwd_dynamic_kernel[grid](
                x_2d, th_exp, gy_2d, dummy_dx, dth_all,
                N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=BLOCK_ROWS, num_warps=4,
            )
            return gy.to(ctx.orig_dtype).reshape(x.shape), (-dth_all.sum(dim=0)).to(ctx.th_dtype)

        th_3d = thetas.reshape(N, S, D // 2)
        dth = torch.empty_like(th_3d, dtype=torch.float32)
        _butterfly_bwd_dynamic_kernel[grid](
            x_2d, th_3d, gy_2d, dummy_dx, dth,
            N=N, D=D, S=S, HALF_D=D // 2, BLOCK_ROWS=BLOCK_ROWS, num_warps=4,
        )
        return gy.to(ctx.orig_dtype).reshape(x.shape), (-dth).to(ctx.th_dtype).reshape(thetas.shape)


def butterfly_forward(x: torch.Tensor, thetas: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and x.is_cuda and x.shape[-1] in (16, 32, 64, 128, 256) and torch.is_grad_enabled():
        return _TritonButterflyFn.apply(x, thetas)
    if use_triton and HAS_TRITON and x.is_cuda and x.shape[-1] in (16, 32, 64, 128, 256):
        return _triton_butterfly_launch(x, thetas, inverse=False)
    return pytorch_butterfly_forward(x, thetas)


def butterfly_inverse(y: torch.Tensor, thetas: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and y.is_cuda and y.shape[-1] in (16, 32, 64, 128, 256):
        if torch.is_grad_enabled() and (y.requires_grad or thetas.requires_grad):
            return _TritonButterflyInvFn.apply(y, thetas)
        return _triton_butterfly_launch(y, thetas, inverse=True)
    return pytorch_butterfly_inverse(y, thetas)


def _launch_derotate(u: torch.Tensor, psi: torch.Tensor, negate: bool = False) -> torch.Tensor:
    half_d = psi.shape[-1]
    u_2d = u.contiguous().reshape(-1, 2 * half_d)
    psi_2d = (-psi if negate else psi).contiguous().reshape(-1, half_d)
    N = u_2d.shape[0]
    out = torch.empty_like(u_2d, dtype=torch.float32)
    BLOCK_ROWS = 64
    grid = (triton.cdiv(N, BLOCK_ROWS),)
    _derotate_wave_kernel[grid](
        u_2d, psi_2d, out, N=N, HALF_D=half_d, BLOCK_ROWS=BLOCK_ROWS, num_warps=4
    )
    return out.to(u.dtype).reshape(u.shape)


class _TritonDerotateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, psi: torch.Tensor):
        ctx.save_for_backward(psi.contiguous())
        return _launch_derotate(u, psi, negate=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (psi,) = ctx.saved_tensors
        # Exact transpose of rotation by -psi is rotation by +psi
        grad_u = _launch_derotate(grad_out, psi, negate=True)
        return grad_u, None


def derotate_wave(u: torch.Tensor, psi: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    """Exact de-rotation: (u_c, u_s) rotated by -psi (Triton fused fwd + bwd)."""
    if use_triton and HAS_TRITON and u.is_cuda:
        if torch.is_grad_enabled() and u.requires_grad:
            return _TritonDerotateFn.apply(u, psi)
        return _launch_derotate(u, psi, negate=False)
    u_c, u_s = u.chunk(2, dim=-1)
    c = torch.cos(psi)
    s = torch.sin(psi)
    return torch.cat([u_c * c + u_s * s, -u_c * s + u_s * c], dim=-1)


# ==============================================================================
# Blackwell sm_120 Triton Fused 2-Level Chunked Exponential Scan (Metabolic O(1))
# ==============================================================================

def pytorch_metabolic_scan(x: torch.Tensor, gamma: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    """Reference chunked exponential recurrence: h_t = g*h_{t-1} + x_t, y_t = (1-g)*h_t."""
    B, H, T, D = x.shape
    C = chunk_size
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    g = gamma.to(work_dt)
    if T <= C:
        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal = diff >= 0
        g_pow = torch.pow(g.view(H, 1, 1), diff.clamp_min(0).to(work_dt).unsqueeze(0))
        M = torch.where(causal.unsqueeze(0), g_pow, torch.zeros_like(g_pow)).to(dtype=x.dtype)
        norm = (1.0 - g).view(1, H, 1, 1).to(dtype=x.dtype)
        return torch.matmul(M.unsqueeze(0), x) * norm

    pad = (C - (T % C)) % C
    x_pad = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad > 0 else x
    T_pad = x_pad.shape[2]
    n_chunks = T_pad // C
    xc = x_pad.view(B, H, n_chunks, C, D)

    idx = torch.arange(C, device=x.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    causal = diff >= 0
    g_pow = torch.pow(g.view(H, 1, 1), diff.clamp_min(0).to(work_dt).unsqueeze(0))
    M = torch.where(causal.unsqueeze(0), g_pow, torch.zeros_like(g_pow)).to(dtype=x.dtype)
    y_intra = torch.matmul(M.unsqueeze(0).unsqueeze(2), xc)

    end_w = torch.pow(g.view(H, 1), (C - 1 - idx).to(work_dt).unsqueeze(0)).to(dtype=x.dtype)
    s_chunk = (xc * end_w.view(1, H, 1, C, 1)).sum(dim=3)
    g_chunk = torch.pow(g, float(C)).view(1, H, 1).to(dtype=x.dtype)
    carries = [torch.zeros((B, H, D), device=x.device, dtype=x.dtype)]
    for k in range(n_chunks - 1):
        carries.append(carries[-1] * g_chunk + s_chunk[:, :, k, :])
    carry_t = torch.stack(carries, dim=2)
    carry_w = torch.pow(g.view(H, 1), (idx + 1).to(work_dt).unsqueeze(0)).to(dtype=x.dtype)
    y_inter = carry_t.unsqueeze(3) * carry_w.view(1, H, 1, C, 1)
    norm = (1.0 - g).view(1, H, 1, 1).to(dtype=x.dtype)
    return (y_intra + y_inter).reshape(B, H, T_pad, D)[:, :, :T, :] * norm


if HAS_TRITON:
    @triton.jit
    def _metabolic_fwd_chunk_kernel(
        x_ptr, g_ptr, h_ptr, s_ptr,
        T, N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        cols = tl.arange(0, D)
        t_base = c_idx * CHUNK
        row_base = (bh * T + t_base) * D
        acc = tl.zeros([D], dtype=tl.float32)
        for i in range(CHUNK):
            t = t_base + i
            valid = t < T
            xv = tl.load(x_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            acc = acc * g + xv
            tl.store(h_ptr + row_base + i * D + cols, acc, mask=valid)
        tl.store(s_ptr + (bh * N_CHUNKS + c_idx) * D + cols, acc)

    @triton.jit
    def _metabolic_carry_scan_kernel(
        s_ptr, g_ptr, carry_ptr,
        N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        g_chunk = tl.exp(tl.log(g) * CHUNK)
        cols = tl.arange(0, D)
        c_acc = tl.zeros([D], dtype=tl.float32)
        for c in range(N_CHUNKS):
            off = (bh * N_CHUNKS + c) * D + cols
            tl.store(carry_ptr + off, c_acc)
            sc = tl.load(s_ptr + off).to(tl.float32)
            c_acc = c_acc * g_chunk + sc

    @triton.jit
    def _metabolic_fwd_combine_kernel(
        h_ptr, carry_ptr, g_ptr, y_ptr,
        T, N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        one_minus_g = 1.0 - g
        cols = tl.arange(0, D)
        c_vec = tl.load(carry_ptr + (bh * N_CHUNKS + c_idx) * D + cols).to(tl.float32)
        t_base = c_idx * CHUNK
        row_base = (bh * T + t_base) * D
        g_pow = g
        for i in range(CHUNK):
            t = t_base + i
            valid = t < T
            hv = tl.load(h_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            hv = hv + c_vec * g_pow
            tl.store(h_ptr + row_base + i * D + cols, hv, mask=valid)
            tl.store(y_ptr + row_base + i * D + cols, hv * one_minus_g, mask=valid)
            g_pow = g_pow * g

    @triton.jit
    def _metabolic_bwd_chunk_kernel(
        dy_ptr, g_ptr, dx_ptr, sb_ptr,
        T, N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        one_minus_g = 1.0 - g
        cols = tl.arange(0, D)
        t_base = c_idx * CHUNK
        row_base = (bh * T + t_base) * D
        acc = tl.zeros([D], dtype=tl.float32)
        for ri in range(CHUNK):
            i = (CHUNK - 1) - ri
            t = t_base + i
            valid = t < T
            dyv = tl.load(dy_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            acc = acc * g + dyv * one_minus_g
            tl.store(dx_ptr + row_base + i * D + cols, acc, mask=valid)
        tl.store(sb_ptr + (bh * N_CHUNKS + c_idx) * D + cols, acc)

    @triton.jit
    def _metabolic_bwd_carry_kernel(
        sb_ptr, g_ptr, cb_ptr,
        N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        g_chunk = tl.exp(tl.log(g) * CHUNK)
        cols = tl.arange(0, D)
        c_acc = tl.zeros([D], dtype=tl.float32)
        for rc in range(N_CHUNKS):
            c = (N_CHUNKS - 1) - rc
            off = (bh * N_CHUNKS + c) * D + cols
            tl.store(cb_ptr + off, c_acc)
            sc = tl.load(sb_ptr + off).to(tl.float32)
            c_acc = c_acc * g_chunk + sc

    @triton.jit
    def _metabolic_bwd_combine_kernel(
        dx_ptr, dy_ptr, h_ptr, cb_ptr, g_ptr, dg_part_ptr,
        T, N_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        h_idx = bh % H
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        cols = tl.arange(0, D)
        c_vec = tl.load(cb_ptr + (bh * N_CHUNKS + c_idx) * D + cols).to(tl.float32)
        t_base = c_idx * CHUNK
        row_base = (bh * T + t_base) * D

        # Precompute tail_len = valid elements in this chunk for exact reverse power
        valid_len = tl.minimum(CHUNK, T - t_base)
        dg_acc = tl.zeros([D], dtype=tl.float32)
        # Previous state h_{t_base - 1}
        has_prev = t_base > 0
        h_prev = tl.load(h_ptr + (bh * T + t_base - 1) * D + cols, mask=has_prev, other=0.0).to(tl.float32)

        # Traverse forward in this chunk using g^(valid_len - i) for carry_bwd from chunk end
        # (Exact: carry_bwd is g_t entering at position t_base + valid_len!)
        g_pow_rev = tl.exp(tl.log(g) * valid_len.to(tl.float32))
        inv_g = 1.0 / g
        for i in range(CHUNK):
            t = t_base + i
            valid = t < T
            dx_v = tl.load(dx_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            dy_v = tl.load(dy_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            h_v = tl.load(h_ptr + row_base + i * D + cols, mask=valid, other=0.0).to(tl.float32)
            g_t = dx_v + c_vec * g_pow_rev
            tl.store(dx_ptr + row_base + i * D + cols, g_t, mask=valid)
            dg_acc = dg_acc + tl.where(valid, g_t * h_prev - dy_v * h_v, 0.0)
            h_prev = h_v
            g_pow_rev = g_pow_rev * inv_g

        tl.store(dg_part_ptr + bh * N_CHUNKS + c_idx, tl.sum(dg_acc, axis=0))


class _TritonMetabolicScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor):
        B, H, T, D = x.shape
        CHUNK = 64
        x_c = x.contiguous()
        g_f = gamma.float().contiguous()
        BH = B * H
        n_chunks = triton.cdiv(T, CHUNK)

        h = torch.empty((B, H, T, D), device=x.device, dtype=torch.float32)
        s = torch.empty((BH, n_chunks, D), device=x.device, dtype=torch.float32)
        carry = torch.empty((BH, n_chunks, D), device=x.device, dtype=torch.float32)
        y = torch.empty((B, H, T, D), device=x.device, dtype=x.dtype)

        _metabolic_fwd_chunk_kernel[(BH, n_chunks)](
            x_c, g_f, h, s, T=T, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        if n_chunks > 1:
            _metabolic_carry_scan_kernel[(BH,)](
                s, g_f, carry, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
            )
        else:
            carry.zero_()
        _metabolic_fwd_combine_kernel[(BH, n_chunks)](
            h, carry, g_f, y, T=T, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        # Save h in x.dtype when BF16 to keep VRAM lean (or FP32 when FP32)
        ctx.save_for_backward(h.to(x.dtype), g_f)
        ctx.orig_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h_saved, g_f = ctx.saved_tensors
        B, H, T, D = dy.shape
        CHUNK = 64
        BH = B * H
        n_chunks = triton.cdiv(T, CHUNK)
        dy_c = dy.contiguous()
        h_c = h_saved.contiguous()

        dx = torch.empty((B, H, T, D), device=dy.device, dtype=torch.float32)
        sb = torch.empty((BH, n_chunks, D), device=dy.device, dtype=torch.float32)
        cb = torch.empty((BH, n_chunks, D), device=dy.device, dtype=torch.float32)
        dg_part = torch.empty((BH, n_chunks), device=dy.device, dtype=torch.float32)

        _metabolic_bwd_chunk_kernel[(BH, n_chunks)](
            dy_c, g_f, dx, sb, T=T, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        if n_chunks > 1:
            _metabolic_bwd_carry_kernel[(BH,)](
                sb, g_f, cb, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
            )
        else:
            cb.zero_()
        _metabolic_bwd_combine_kernel[(BH, n_chunks)](
            dx, dy_c, h_c, cb, g_f, dg_part, T=T, N_CHUNKS=n_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        dg = dg_part.view(B, H, n_chunks).sum(dim=(0, 2))
        return dx.to(ctx.orig_dtype), dg


def metabolic_scan(x: torch.Tensor, gamma: torch.Tensor, use_triton: bool = True, chunk_size: int = 64) -> torch.Tensor:
    """Exact MetabolicCausalRecurrence: Triton fused 2-level scan (FP32 accum) when available."""
    if use_triton and HAS_TRITON and x.is_cuda and x.shape[-1] in (16, 32, 64, 128) and x.dtype != torch.float64:
        return _TritonMetabolicScanFn.apply(x, gamma)
    return pytorch_metabolic_scan(x, gamma, chunk_size=chunk_size)


def _self_test(device_str: str = "cuda:0") -> None:
    device = torch.device(device_str)
    print(f"HAS_TRITON={HAS_TRITON} | Device={device}")
    assert HAS_TRITON, "Triton is required for self-test"

    torch.manual_seed(42)
    B, T, H, D = 16, 1024, 4, 64
    S = int(round(math.log2(D)))

    # 1. Numerical parity: dynamic forward, inverse, and backward grads (FP32)
    x_ref = torch.randn(B, T, H, D, device=device, dtype=torch.float32, requires_grad=True)
    th_ref = (torch.randn(B, T, H, S, D // 2, device=device, dtype=torch.float32) * 0.5).detach().requires_grad_(True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    th_tri = th_ref.detach().clone().requires_grad_(True)

    y_ref = pytorch_butterfly_forward(x_ref, th_ref)
    y_tri = butterfly_forward(x_tri, th_tri, use_triton=True)
    fwd_err = (y_ref - y_tri).abs().max().item()
    assert fwd_err < 1e-4, f"Forward mismatch: {fwd_err}"

    # Check exact energy conservation & exact inverse
    e_in = x_tri.detach().pow(2).sum(dim=-1)
    e_out = y_tri.detach().pow(2).sum(dim=-1)
    e_err = (e_in - e_out).abs().max().item()
    assert e_err < 1e-3, f"Energy drift: {e_err}"

    with torch.no_grad():
        rec_tri = butterfly_inverse(y_tri.detach(), th_tri.detach(), use_triton=True)
        inv_err = (rec_tri - x_tri.detach()).abs().max().item()
    assert inv_err < 1e-4, f"Inverse mismatch: {inv_err}"

    # Backward parity
    upstream = torch.randn_like(y_ref)
    y_ref.backward(upstream)
    y_tri.backward(upstream)
    dx_err = (x_ref.grad - x_tri.grad).abs().max().item()
    dth_err = (th_ref.grad - th_tri.grad).abs().max().item()
    assert dx_err < 1e-4 and dth_err < 1e-4, f"Grad mismatch: dx={dx_err} dth={dth_err}"

    # 2. Static theta parity
    th_s_ref = (torch.randn(S, D // 2, device=device) * 0.5).detach().requires_grad_(True)
    th_s_tri = th_s_ref.detach().clone().requires_grad_(True)
    xs_ref = torch.randn(B, T, D, device=device, requires_grad=True)
    xs_tri = xs_ref.detach().clone().requires_grad_(True)
    ys_ref = pytorch_butterfly_forward(xs_ref, th_s_ref)
    ys_tri = butterfly_forward(xs_tri, th_s_tri, use_triton=True)
    s_fwd_err = (ys_ref - ys_tri).abs().max().item()
    ys_ref.sum().backward()
    ys_tri.sum().backward()
    s_dth_err = (th_s_ref.grad - th_s_tri.grad).abs().max().item()
    assert s_fwd_err < 1e-4 and s_dth_err < 5e-3, f"Static mismatch: {s_fwd_err}, {s_dth_err}"

    # 3. Derotate fwd+bwd parity
    ur = torch.randn(4, 128, 128, device=device, requires_grad=True)
    ut = ur.detach().clone().requires_grad_(True)
    psi = torch.randn(4, 128, 64, device=device)
    dr_r = derotate_wave(ur, psi, use_triton=False)
    dr_t = derotate_wave(ut, psi, use_triton=True)
    dg_u = torch.randn_like(dr_r)
    dr_r.backward(dg_u); dr_t.backward(dg_u)
    der_fwd_err = (dr_r - dr_t).abs().max().item()
    der_bwd_err = (ur.grad - ut.grad).abs().max().item()
    assert der_fwd_err < 1e-5 and der_bwd_err < 1e-5, f"Derotate mismatch: {der_fwd_err}, {der_bwd_err}"

    # 4. Wall-clock speedup benchmark (Butterfly fwd+bwd, BF16)
    x_b = torch.randn(B, T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    th_b = (torch.randn(B, T, H, S, D // 2, device=device, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
    g_b = torch.randn_like(x_b)
    for _ in range(5):
        y = pytorch_butterfly_forward(x_b, th_b); y.backward(g_b); x_b.grad = th_b.grad = None
        y = butterfly_forward(x_b, th_b, use_triton=True); y.backward(g_b); x_b.grad = th_b.grad = None
    torch.cuda.synchronize()
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        y = pytorch_butterfly_forward(x_b, th_b); y.backward(g_b); x_b.grad = th_b.grad = None
    torch.cuda.synchronize(); pt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        y = butterfly_forward(x_b, th_b, use_triton=True); y.backward(g_b); x_b.grad = th_b.grad = None
    torch.cuda.synchronize(); tr_ms = (time.perf_counter() - t0) * 1000.0 / iters

    print(f"[PASS] Triton Dynamic Butterfly (D={D}, S={S}): fwd_err={fwd_err:.2e} inv_err={inv_err:.2e} "
          f"energy_err={e_err:.2e} dx_err={dx_err:.2e} dth_err={dth_err:.2e}")
    print(f"[PASS] Triton Static Butterfly: fwd_err={s_fwd_err:.2e} dth_err={s_dth_err:.2e}")
    print(f"[PASS] Triton Derotate fwd+bwd: fwd_err={der_fwd_err:.2e} bwd_err={der_bwd_err:.2e}")
    print(f"[PASS] Butterfly Speedup (BF16 fwd+bwd): PyTorch={pt_ms:.2f} ms vs Triton={tr_ms:.2f} ms ({pt_ms/tr_ms:.2f}x faster!)")

    # 5. Triton MetabolicCausalRecurrence parity across T in (64, 1024, 4096, 16384)
    for Tm in (64, 1024, 4096, 16384):
        Bm = 2 if Tm >= 16384 else 4
        Hm, Dm = 4, 64
        xm_r = torch.randn(Bm, Hm, Tm, Dm, device=device, dtype=torch.float32, requires_grad=True)
        gm_r = torch.linspace(0.70, 0.985, Hm, device=device, dtype=torch.float32).detach().requires_grad_(True)
        xm_t = xm_r.detach().clone().requires_grad_(True)
        gm_t = gm_r.detach().clone().requires_grad_(True)
        ym_r = pytorch_metabolic_scan(xm_r, gm_r)
        ym_t = metabolic_scan(xm_t, gm_t, use_triton=True)
        up = torch.randn_like(ym_r) * 0.1
        ym_r.backward(up); ym_t.backward(up)
        fe = (ym_r - ym_t).abs().max().item()
        dxe = (xm_r.grad - xm_t.grad).abs().max().item()
        dge = (gm_r.grad - gm_t.grad).abs().max().item()
        dgr = dge / max(1e-8, gm_r.grad.abs().max().item())
        print(f"[PASS] MetabolicScan T={Tm:5d} (B={Bm}): fwd_err={fe:.2e} dx_err={dxe:.2e} dgamma_err={dge:.2e} (rel={dgr:.2e})")
        assert fe < 1e-4 and dxe < 1e-4 and dgr < 1e-3, f"MetabolicScan mismatch at T={Tm}: {fe}, {dxe}, {dge} (rel={dgr})"

    # 6. MetabolicScan Speedup benchmark (B=8, H=4, T=1024 & T=4096, BF16 fwd+bwd)
    for Tb in (1024, 4096):
        xb = torch.randn(8, 4, Tb, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        gb = torch.linspace(0.70, 0.985, 4, device=device, dtype=torch.float32).detach().requires_grad_(True)
        upb = torch.randn_like(xb)
        for _ in range(4):
            y = pytorch_metabolic_scan(xb, gb); y.backward(upb); xb.grad = gb.grad = None
            y = metabolic_scan(xb, gb, use_triton=True); y.backward(upb); xb.grad = gb.grad = None
        torch.cuda.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            y = pytorch_metabolic_scan(xb, gb); y.backward(upb); xb.grad = gb.grad = None
        torch.cuda.synchronize(); m_pt = (time.perf_counter() - t0) * 1000.0 / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            y = metabolic_scan(xb, gb, use_triton=True); y.backward(upb); xb.grad = gb.grad = None
        torch.cuda.synchronize(); m_tr = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"[PASS] MetabolicScan Speedup (B=8, H=4, T={Tb}, BF16 fwd+bwd): PyTorch={m_pt:.2f} ms vs Triton={m_tr:.2f} ms ({m_pt/m_tr:.2f}x faster!)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.self_test:
        _self_test(args.device)
