#!/usr/bin/env python3
"""Direction 12 (M0): Optimized Blackwell SM 12.0 Dual-Sector J_pi* Kernels,
Fast Row-Wise FP8 GEMV (`lm_head`), Uniform-INT4 Control (`A2`), and
Single-CUDA-Graph T=1 Decode Session for Qwen3-VL-8B (`Dir12DualSectorBlackwellFastSession`).

Strictly non-invasive: NEVER modifies any Dir 1-11d script or existing tensor layout.
Reuses `FusedDualSectorLinearSM120`, `FusedFP8LinearSM120`, `EmbeddingU8`, and
`sm120_triton_ops` read-only.
"""
from __future__ import annotations

import math
import sys
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fused_dual_sector_kernel import (  # noqa: E402
    FP8_E4M3_MAX,
    FusedDualSectorLinearSM120,
    FusedFP8LinearSM120,
    _FusedSliceView,
    get_fp8_workspace,
    pack_int4_asym_split_half,
    quant_fp8_rowwise_triton,
)
from sm120_fast_decode import ThreeDoorBlackwellFastSession  # noqa: E402
from sm120_triton_ops import (  # noqa: E402
    triton_advance_state_t1,
    triton_qknorm_mrope_scatter_t1,
    triton_residual_add_rmsnorm_bf16,
    triton_rmsnorm_door1_bf16,
    triton_swiglu_bf16,
    triton_three_door_flash_decode_t1,
)

# =============================================================================
# 1. Pre-allocated O(1) Split-K Partial & BF16 Prefill Workspaces
# =============================================================================
_SPLITK_PART_CACHE: Dict[int, torch.Tensor] = {}
_BF16_WS_CACHE: Dict[int, torch.Tensor] = {}
_HAD64_F32_CACHE: Dict[int, torch.Tensor] = {}
_HAD64_BF16_CACHE: Dict[int, torch.Tensor] = {}
_HAD128_F32_CACHE: Dict[int, torch.Tensor] = {}
_HAD128_BF16_CACHE: Dict[int, torch.Tensor] = {}


def get_had64(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Return cached exact normalized Block-64 Walsh-Hadamard involution H_64 (H_64^T = H_64, H_64^2 = I)."""
    dev_idx = int(device.index or 0)
    h32 = _HAD64_F32_CACHE.get(dev_idx)
    if h32 is None:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        for _ in range(6):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h32 = (h / 8.0).contiguous()
        _HAD64_F32_CACHE[dev_idx] = h32
    if dtype == torch.float32:
        return h32
    if dtype == torch.bfloat16:
        hb = _HAD64_BF16_CACHE.get(dev_idx)
        if hb is None:
            hb = h32.to(torch.bfloat16).contiguous()
            _HAD64_BF16_CACHE[dev_idx] = hb
        return hb
    return h32.to(dtype)


def apply_block_had64(x: torch.Tensor) -> torch.Tensor:
    """Apply exact Block-64 Walsh-Hadamard involution along the last dimension (zero extra weight bytes)."""
    shape = x.shape
    K = int(shape[-1])
    assert K % 64 == 0, f"apply_block_had64 requires last dim divisible by 64, got {K}"
    H = get_had64(x.device, x.dtype)
    return (x.reshape(*shape[:-1], K // 64, 64) @ H).reshape(shape)


def get_had128(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Return cached exact normalized Block-128 Walsh-Hadamard involution H_128 (H_128^T = H_128, H_128^2 = I)."""
    dev_idx = int(device.index or 0)
    h32 = _HAD128_F32_CACHE.get(dev_idx)
    if h32 is None:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        for _ in range(7):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h32 = (h / math.sqrt(128.0)).contiguous()
        _HAD128_F32_CACHE[dev_idx] = h32
    if dtype == torch.float32:
        return h32
    if dtype == torch.bfloat16:
        hb = _HAD128_BF16_CACHE.get(dev_idx)
        if hb is None:
            hb = h32.to(torch.bfloat16).contiguous()
            _HAD128_BF16_CACHE[dev_idx] = hb
        return hb
    return h32.to(dtype)


def apply_block_had128(x: torch.Tensor) -> torch.Tensor:
    """Apply exact Block-128 Walsh-Hadamard involution along the last dimension (zero extra weight bytes)."""
    shape = x.shape
    K = int(shape[-1])
    assert K % 128 == 0, f"apply_block_had128 requires last dim divisible by 128, got {K}"
    H = get_had128(x.device, x.dtype)
    return (x.reshape(*shape[:-1], K // 128, 128) @ H).reshape(shape)


def _get_splitk_buf(device: torch.device, min_numel: int) -> torch.Tensor:
    dev_idx = int(device.index or 0)
    buf = _SPLITK_PART_CACHE.get(dev_idx)
    if buf is None or buf.numel() < min_numel:
        alloc = max(int(min_numel), 8 * 57344)  # ~1.8 MB covers 70B fused gate+up split_k=8
        buf = torch.empty((alloc,), device=device, dtype=torch.float32)
        _SPLITK_PART_CACHE[dev_idx] = buf
    return buf


def get_bf16_workspace(device: torch.device, min_numel: int) -> torch.Tensor:
    """Return a shared O(1) BF16 GPU workspace for exact prefill unpacking."""
    dev_idx = int(device.index or 0)
    buf = _BF16_WS_CACHE.get(dev_idx)
    if buf is None or buf.numel() < min_numel:
        # 24576*4096 (~201 MB) for 8B; auto-grows to 57344*8192 (~940 MB) for 70B.
        alloc = max(int(min_numel), 24576 * 4096)
        buf = torch.empty((alloc,), device=device, dtype=torch.bfloat16)
        _BF16_WS_CACHE[dev_idx] = buf
    return buf


@triton.jit
def _unpack_u4_g64_to_bf16_kernel(
    qw_ptr,         # [N, K//2] uint8 (split-half group-64)
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    out_ptr,        # [N, K] bf16
    N, K,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, 32)
    mn = offs_n < N
    num_g = K // 64
    pk = tl.load(
        qw_ptr + offs_n[:, None] * (K // 2) + (pid_g * 32 + offs_h[None, :]),
        mask=mn[:, None],
        other=0,
    )
    sc = tl.load(sc_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    bi = tl.load(bi_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    w_lo = ((pk & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]).to(tl.bfloat16)
    w_hi = (((pk >> 4) & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]).to(tl.bfloat16)
    k_lo = pid_g * 64 + offs_h
    tl.store(out_ptr + offs_n[:, None] * K + k_lo[None, :], w_lo, mask=mn[:, None])
    tl.store(out_ptr + offs_n[:, None] * K + (k_lo + 32)[None, :], w_hi, mask=mn[:, None])


@triton.jit
def _add_hot_delta_bf16_kernel(
    w_hot_ptr,      # [N, K_hot] bf16 (exact residual delta!)
    hot_idx_ptr,    # [K_hot] int32
    out_ptr,        # [N, K] bf16
    N, K, K_hot,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    col = tl.load(hot_idx_ptr + pid_h)
    cur = tl.load(out_ptr + offs_n * K + col, mask=mn, other=0.0).to(tl.float32)
    dh = tl.load(w_hot_ptr + offs_n * K_hot + pid_h, mask=mn, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n * K + col, (cur + dh).to(tl.bfloat16), mask=mn)


def unpack_dual_sector_to_bf16(
    qw_u4: torch.Tensor,
    sc: torch.Tensor,
    bi: torch.Tensor,
    hot_idx: torch.Tensor,
    w_hot_delta: torch.Tensor,
    out_ws: torch.Tensor,
) -> torch.Tensor:
    """Unpack split-half group-64 INT4 W_- + exact BF16 hot residual W_+ into shared BF16 workspace."""
    N = int(qw_u4.shape[0])
    K = int(qw_u4.shape[1]) * 2
    w_bf16 = out_ws[: N * K].view(N, K)
    bn = 16
    _unpack_u4_g64_to_bf16_kernel[(triton.cdiv(N, bn), K // 64)](
        qw_u4, sc, bi, w_bf16, N, K, BLOCK_N=bn, num_warps=4, num_stages=2,
    )
    k_hot = int(hot_idx.numel())
    if k_hot > 0:
        bn_h = 64
        _add_hot_delta_bf16_kernel[(triton.cdiv(N, bn_h), k_hot)](
            w_hot_delta, hot_idx, w_bf16, N, K, k_hot, BLOCK_N=bn_h, num_warps=4,
        )
    return w_bf16


@torch.no_grad()
def compute_hinv_from_hessian(H: torch.Tensor, damp_pct: float = 0.01) -> torch.Tensor:
    """Compute upper-triangular Cholesky factor of damped inverse Hessian H^{-1} in float32."""
    K = int(H.shape[0])
    Hf = H.detach().float().clone()
    diag_idx = torch.arange(K, device=Hf.device)
    diag_v = Hf[diag_idx, diag_idx]
    dead = diag_v == 0
    if dead.any():
        Hf[dead, dead] = 1.0
    damp = damp_pct * float(Hf[diag_idx, diag_idx].mean().clamp_min(1e-6).item())
    Hf[diag_idx, diag_idx] += damp
    try:
        L = torch.linalg.cholesky(Hf)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except Exception:
        Hf[diag_idx, diag_idx] += damp * 10.0
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
        except Exception:
            # Ultimate safeguard for pathological rank-deficient inputs
            Hf[diag_idx, diag_idx] += damp * 100.0
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
    del L, Hf
    return Hinv.contiguous()


@torch.no_grad()
def prepare_gptq_desc_act(
    H: torch.Tensor, damp_pct: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (Hinv_p, diag_h, perm, invperm) ordered by descending diag(H) (`desc_act`)."""
    diag_h = torch.diag(H).detach().float().clamp_min(1e-8).contiguous()
    perm = torch.argsort(diag_h, descending=True).contiguous()
    invperm = torch.argsort(perm).contiguous()
    Hp = H.index_select(0, perm).index_select(1, perm)
    Hinv_p = compute_hinv_from_hessian(Hp, damp_pct=damp_pct)
    del Hp
    return Hinv_p, diag_h, perm, invperm


@torch.no_grad()
def build_dual_sector_gptq_linear(
    orig: nn.Linear,
    Hinv: torch.Tensor,
    hot_idx: torch.Tensor,
    inv_s: Optional[torch.Tensor] = None,
    group_size: int = 64,
    diag_h: Optional[torch.Tensor] = None,
    perm: Optional[torch.Tensor] = None,
    invperm: Optional[torch.Tensor] = None,
    use_opt_clip: bool = False,
    use_had64: bool = False,
) -> FusedDualSectorLinearSM120:
    """Exact Dual-Sector J_pi*-GPTQ linear (ZERO phantom hot-channel error, 0 extra bytes!).

    - Keeps `hot_idx` columns strictly exact in BF16 (zero quant error during GPTQ).
    - Computes group-64 `(w_min, w_max)` strictly over cold columns so hot outliers
      never inflate cold group scales.
    - When `perm`/`invperm` and/or `use_opt_clip=True` are passed, uses static group-64
      vectorized activation-weighted MSE clipping + `desc_act` column ordering.
    - When `use_had64=True`, rotates `W0` with exact Block-64 Walsh-Hadamard involution
      `H_64` (`H_64^2 = I`, 0 extra weight bytes) before scale/clip/GPTQ.
    - Stores the EXACT residual `w_hot_delta = Q_full[:, hot_idx] - w_cold_hat[:, hot_idx]`
      in `ds.w_hot`, so both Decode GEMV (`cold + w_hot_delta`) and Prefill BF16 (`unpack + w_hot_delta`)
      reconstruct `Q_full` identically with zero double-counting!
    """
    assert group_size == 64
    from fused_dual_sector_kernel import unpack_int4_asym_split_half

    dev = orig.weight.device
    W0 = orig.weight.detach().float()
    N, K = int(W0.shape[0]), int(W0.shape[1])
    assert K % group_size == 0

    if inv_s is not None:
        s_vec = (1.0 / inv_s.detach().to(dev, dtype=torch.float32).clamp_min(1e-8)).view(1, K)
        W0 = W0 * s_vec
    if use_had64:
        W0 = apply_block_had64(W0)

    hi = hot_idx.detach().to(dev, dtype=torch.int32).contiguous()
    hi_l = hi.to(torch.int64)
    hi_mask = torch.zeros((K,), device=dev, dtype=torch.bool)
    if hi_l.numel() > 0:
        hi_mask[hi_l] = True

    if perm is None and not use_opt_clip:
        W = W0.clone()
        Q_full = torch.empty((N, K), device=dev, dtype=torch.float32)
        sc_all = torch.empty((N, K // 64), device=dev, dtype=torch.bfloat16)
        bi_all = torch.empty((N, K // 64), device=dev, dtype=torch.bfloat16)
        q_int = torch.empty((N, K), device=dev, dtype=torch.uint8)

        for i1 in range(0, K, 64):
            i2 = i1 + 64
            g = i1 // 64
            W1 = W[:, i1:i2].clone()
            Hinv1 = Hinv[i1:i2, i1:i2]
            Err1 = torch.zeros_like(W1)

            g_hi = hi_mask[i1:i2]
            g_cold = ~g_hi
            wc_g = W1[:, g_cold] if g_cold.any() else W1
            w_min = wc_g.amin(dim=-1, keepdim=True)
            w_max = wc_g.amax(dim=-1, keepdim=True)
            sc = (w_max - w_min).clamp_min(1e-8).div(15.0).to(torch.bfloat16)
            bi = w_min.to(torch.bfloat16)
            scf = sc.float().clamp_min(1e-12).squeeze(-1)
            bif = bi.float().squeeze(-1)
            sc_all[:, g] = sc.squeeze(-1)
            bi_all[:, g] = bi.squeeze(-1)

            g_hi_list = g_hi.tolist()
            for i in range(64):
                w_col = W1[:, i]
                q_u = torch.clamp(torch.round((w_col - bif) / scf), 0, 15).to(torch.uint8)
                q_int[:, i1 + i] = q_u
                if g_hi_list[i]:
                    # Exact bypass: preserved losslessly via w_hot_delta!
                    Q_full[:, i1 + i] = w_col
                    Err1[:, i] = 0.0
                else:
                    q_hat = q_u.float() * scf + bif
                    Q_full[:, i1 + i] = q_hat
                    d = Hinv1[i, i].clamp_min(1e-8)
                    err1 = (w_col - q_hat) / d
                    if i + 1 < 64:
                        W1[:, i + 1 :] -= err1.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)
                    Err1[:, i] = err1

            if i2 < K:
                W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        del W
    else:
        # Vectorized static group-64 (sc_all, bi_all) over cold columns + optional MSE clipping
        ng = K // 64
        Wv = W0.view(N, ng, 64)
        cold_m = (~hi_mask).view(1, ng, 64)
        all_hot_g = (~cold_m.any(dim=-1, keepdim=True)).expand(N, ng, 64)
        use_m = cold_m | all_hot_g
        w_min0 = Wv.masked_fill(~use_m, float("inf")).amin(dim=-1, keepdim=True)
        w_max0 = Wv.masked_fill(~use_m, float("-inf")).amax(dim=-1, keepdim=True)

        if not use_opt_clip:
            sc_all = (w_max0 - w_min0).clamp_min(1e-8).div(15.0).to(torch.bfloat16).squeeze(-1).contiguous()
            bi_all = w_min0.to(torch.bfloat16).squeeze(-1).contiguous()
        else:
            if diag_h is not None:
                xr = diag_h.to(dev, dtype=torch.float32).clone()
            else:
                xr = torch.ones((K,), device=dev, dtype=torch.float32)
            if hi_l.numel() > 0:
                xr[hi_l] = 0.0
            xr_g = xr.view(1, ng, 64)
            mid = 0.5 * (w_min0 + w_max0)
            half0 = 0.5 * (w_max0 - w_min0)
            best_e = torch.full((N, ng, 1), float("inf"), device=dev, dtype=torch.float32)
            sc_best = torch.empty((N, ng, 1), device=dev, dtype=torch.bfloat16)
            bi_best = torch.empty((N, ng, 1), device=dev, dtype=torch.bfloat16)
            for cr in (1.0, 0.92, 0.85, 0.78):
                half = half0 * cr
                wm = mid - half
                s_c = (2.0 * half).clamp_min(1e-8).div(15.0).to(torch.bfloat16)
                b_c = wm.to(torch.bfloat16)
                sf = s_c.float().clamp_min(1e-12)
                bf = b_c.float()
                q = torch.clamp(torch.round((Wv - bf) / sf), 0, 15)
                err = ((Wv - (q * sf + bf)).pow(2) * xr_g).sum(dim=-1, keepdim=True)
                imp = err < best_e
                best_e = torch.where(imp, err, best_e)
                sc_best = torch.where(imp, s_c, sc_best)
                bi_best = torch.where(imp, b_c, bi_best)
            sc_all = sc_best.squeeze(-1).contiguous()
            bi_all = bi_best.squeeze(-1).contiguous()
            del mid, half0, best_e, sc_best, bi_best, xr, xr_g

        # Block-128 GPTQ in `perm` order (static group-64 lookup per column)
        if perm is not None:
            perm_d = perm.to(dev, dtype=torch.int64)
            invperm_d = invperm.to(dev, dtype=torch.int64) if invperm is not None else torch.argsort(perm_d)
            W = W0.index_select(1, perm_d).clone()
            hi_p = hi_mask.index_select(0, perm_d).tolist()
            grp_p = (perm_d // 64).tolist()
        else:
            perm_d = None
            invperm_d = None
            W = W0.clone()
            hi_p = hi_mask.tolist()
            grp_p = [c // 64 for c in range(K)]

        Q_p = torch.empty((N, K), device=dev, dtype=torch.float32)
        q_int_p = torch.empty((N, K), device=dev, dtype=torch.uint8)
        sc_f = sc_all.float().clamp_min(1e-12)
        bi_f = bi_all.float()
        bs = 128
        for i1 in range(0, K, bs):
            i2 = min(i1 + bs, K)
            cnt = i2 - i1
            W1 = W[:, i1:i2].clone()
            Hinv1 = Hinv[i1:i2, i1:i2]
            Err1 = torch.zeros_like(W1)
            for i in range(cnt):
                col_p = i1 + i
                g = grp_p[col_p]
                scf = sc_f[:, g]
                bif = bi_f[:, g]
                w_col = W1[:, i]
                q_u = torch.clamp(torch.round((w_col - bif) / scf), 0, 15).to(torch.uint8)
                q_int_p[:, col_p] = q_u
                if hi_p[col_p]:
                    Q_p[:, col_p] = w_col
                    Err1[:, i] = 0.0
                else:
                    q_hat = q_u.float() * scf + bif
                    Q_p[:, col_p] = q_hat
                    d = Hinv1[i, i].clamp_min(1e-8)
                    err1 = (w_col - q_hat) / d
                    if i + 1 < cnt:
                        W1[:, i + 1 :] -= err1.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)
                    Err1[:, i] = err1
            if i2 < K:
                W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        del W, sc_f, bi_f

        if invperm_d is not None:
            Q_full = Q_p.index_select(1, invperm_d).contiguous()
            q_int = q_int_p.index_select(1, invperm_d).contiguous()
            del Q_p, q_int_p
        else:
            Q_full = Q_p
            q_int = q_int_p

    q_v = q_int.view(N, K // 64, 64)
    qw = (q_v[:, :, :32] | (q_v[:, :, 32:] << 4)).contiguous().view(N, K // 2)
    sc_c = sc_all.contiguous()
    bi_c = bi_all.contiguous()

    if hi_l.numel() > 0:
        w_cold_hat = unpack_int4_asym_split_half(qw, sc_c, bi_c, group_size=64, dtype=torch.float32)
        w_hot_delta = (Q_full.index_select(1, hi_l) - w_cold_hat.index_select(1, hi_l)).to(torch.bfloat16).contiguous()
        del w_cold_hat
    else:
        w_hot_delta = torch.empty((N, 0), device=dev, dtype=torch.bfloat16)

    del Q_full, q_int, q_v

    ds = FusedDualSectorLinearSM120.__new__(FusedDualSectorLinearSM120)
    nn.Module.__init__(ds)
    ds.in_features = K
    ds.out_features = N
    ds.group_size = group_size
    if inv_s is not None:
        ds.register_buffer("inv_s", inv_s.detach().to(dev, dtype=torch.bfloat16).contiguous())
    else:
        ds.inv_s = None
    ds.register_buffer("w_fp8_scale", torch.ones((1, N), device=dev, dtype=torch.float32))
    ds.register_buffer("hot_idx", hi)
    ds.register_buffer("w_hot", w_hot_delta)
    ds.register_buffer("qw_u4", qw)
    ds.register_buffer("sc", sc_c)
    ds.register_buffer("bi", bi_c)
    if orig.bias is not None:
        ds.register_buffer("bias", orig.bias.detach().to(dev, dtype=torch.bfloat16).contiguous())
    else:
        ds.bias = None
    ds._staged_qw_u4 = None
    ds._staged_sc = None
    ds._staged_bi = None
    ds.cold_bypass = False
    ds.gemv_rows_per_prog = 8
    ds.gemv_num_warps = 4
    ds.gemv_num_stages = 2
    ds.gemv_use_u32 = False
    ds.use_had64 = bool(use_had64)
    return ds


# =============================================================================
# 2. High-Bandwidth Blackwell SM 12.0 Dual-Sector GEMV (Split-K + G_TILE)
# =============================================================================
@triton.jit
def _dual_sector_gemv_fast_kernel(
    x_ptr,          # [K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8 (split-half group-64: 32 bytes/group)
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16
    out_ptr,        # [N] bf16 (when SPLIT_K==1) or [SPLIT_K, N] fp32 (when SPLIT_K>1)
    N, K,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    G_TILE: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    """Coalesced 2D [G_TILE, 32] group-64 INT4 + BF16 hot-sector GEMV for Blackwell SM 12.0.

    Each threadblock processes `ROWS_PER_PROG` rows across `1/SPLIT_K` of the K groups.
    Memory reads on `qw_ptr` are 32-byte contiguous chunks along axis 1 (fully coalesced).
    Hot columns `W_+` are accumulated exactly once by `pid_k == 0`.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N

    num_g = K // 64
    g_per_split = tl.cdiv(num_g, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(num_g, g_start + g_per_split)

    stride_qwn = K // 2
    stride_scn = num_g
    offs_g_t = tl.arange(0, G_TILE)
    offs_b = tl.arange(0, 32)
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    for g0 in range(g_start, g_end, G_TILE):
        g_idx = g0 + offs_g_t  # [G_TILE]
        mg = g_idx < g_end
        kl = g_idx[:, None] * 64 + offs_b[None, :]  # [G_TILE, 32]
        kh = kl + 32
        pk_off = g_idx[:, None] * 32 + offs_b[None, :]

        xl = tl.load(x_ptr + kl, mask=mg[:, None], other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + kh, mask=mg[:, None], other=0.0).to(tl.float32)
        if HAS_INV_S:
            xl = xl * tl.load(inv_s_ptr + kl, mask=mg[:, None], other=0.0).to(tl.float32)
            xh = xh * tl.load(inv_s_ptr + kh, mask=mg[:, None], other=0.0).to(tl.float32)
        xsum = tl.sum(xl + xh, axis=1)  # [G_TILE]

        for ri in tl.static_range(0, ROWS_PER_PROG):
            row = pid_n * ROWS_PER_PROG + ri
            if row < N:
                pk = tl.load(qw_ptr + row * stride_qwn + pk_off, mask=mg[:, None], other=0)
                sc = tl.load(sc_ptr + row * stride_scn + g_idx, mask=mg, other=0.0).to(tl.float32)
                bi = tl.load(bi_ptr + row * stride_scn + g_idx, mask=mg, other=0.0).to(tl.float32)
                ql = (pk & 0x0F).to(tl.float32)
                qh = ((pk >> 4) & 0x0F).to(tl.float32)
                g_dot = tl.sum(ql * xl + qh * xh, axis=1)  # [G_TILE]
                r_sum = tl.sum(g_dot * sc + xsum * bi, axis=0)
                acc = tl.where(tl.arange(0, ROWS_PER_PROG) == ri, acc + r_sum, acc)

    if pid_k == 0 and K_HOT > 0:
        oh = tl.arange(0, 64)
        for h0 in range(0, K_HOT, 64):
            h_idx = h0 + oh
            mh = h_idx < K_HOT
            col = tl.load(hot_idx_ptr + h_idx, mask=mh, other=0)
            xv = tl.load(x_ptr + col, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                xv = xv * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            wh = tl.load(
                w_hot_ptr + offs_n[:, None] * K_HOT + h_idx[None, :],
                mask=mask_n[:, None] & mh[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wh * xv[None, :], axis=1)

    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)
    else:
        tl.store(out_ptr + pid_k * N + offs_n, acc, mask=mask_n)


@triton.jit
def _dual_sector_gemv_row1_kernel(
    x_ptr,          # [K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16
    out_ptr,        # [N] bf16 (SPLIT_K==1) or [SPLIT_K, N] fp32 (SPLIT_K>1)
    N, K,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    G_TILE: tl.constexpr,
):
    """Dedicated 1-row-per-program (or 1-row-per-split) pure-coalesced HBM streaming GEMV."""
    row = tl.program_id(0)
    pid_k = tl.program_id(1)
    if row >= N:
        return
    num_g = K // 64
    g_per_split = tl.cdiv(num_g, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(num_g, g_start + g_per_split)

    stride_qwn = K // 2
    stride_scn = num_g
    offs_g = tl.arange(0, G_TILE)
    offs_b = tl.arange(0, 32)
    acc = 0.0

    for g0 in range(g_start, g_end, G_TILE):
        g_idx = g0 + offs_g
        mg = g_idx < g_end
        kl = g_idx[:, None] * 64 + offs_b[None, :]
        kh = kl + 32
        pk_off = g_idx[:, None] * 32 + offs_b[None, :]

        xl = tl.load(x_ptr + kl, mask=mg[:, None], other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + kh, mask=mg[:, None], other=0.0).to(tl.float32)
        if HAS_INV_S:
            xl = xl * tl.load(inv_s_ptr + kl, mask=mg[:, None], other=0.0).to(tl.float32)
            xh = xh * tl.load(inv_s_ptr + kh, mask=mg[:, None], other=0.0).to(tl.float32)
        pk = tl.load(qw_ptr + row * stride_qwn + pk_off, mask=mg[:, None], other=0)
        sc = tl.load(sc_ptr + row * stride_scn + g_idx, mask=mg, other=0.0).to(tl.float32)
        bi = tl.load(bi_ptr + row * stride_scn + g_idx, mask=mg, other=0.0).to(tl.float32)

        ql = (pk & 0x0F).to(tl.float32)
        qh = ((pk >> 4) & 0x0F).to(tl.float32)
        g_dot = tl.sum(ql * xl + qh * xh, axis=1)
        xsum = tl.sum(xl + xh, axis=1)
        acc += tl.sum(g_dot * sc + xsum * bi, axis=0)

    if pid_k == 0 and K_HOT > 0:
        oh = tl.arange(0, 64)
        for h0 in range(0, K_HOT, 64):
            h_idx = h0 + oh
            mh = h_idx < K_HOT
            col = tl.load(hot_idx_ptr + h_idx, mask=mh, other=0)
            xv = tl.load(x_ptr + col, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                xv = xv * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            wh = tl.load(w_hot_ptr + row * K_HOT + h_idx, mask=mh, other=0.0).to(tl.float32)
            acc += tl.sum(wh * xv, axis=0)

    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(bias_ptr + row).to(tl.float32)
        tl.store(out_ptr + row, acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr + pid_k * N + row, acc)


@triton.jit
def _dual_sector_gemv_2d_ws_kernel(
    x_ptr,          # [M, K] bf16
    inv_s_ptr,      # [K] bf16
    qw_ptr,         # [N, K//2] uint8
    sc_ptr,         # [N, K//64] bf16
    bi_ptr,         # [N, K//64] bf16
    hot_idx_ptr,    # [K_hot] int32
    w_hot_ptr,      # [N, K_hot] bf16
    bias_ptr,       # [N] bf16
    out_ptr,        # [M, N] bf16 (SPLIT_K==1)
    M, N, K,
    stride_xm, stride_ym,
    K_HOT: tl.constexpr,
    HAS_INV_S: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    G_TILE: tl.constexpr,
):
    """Weight-stationary small-batch (M in 2..16) dual-sector GEMM: loads INT4 W_- ONCE for all M!"""
    row = tl.program_id(0)
    if row >= N:
        return
    num_g = K // 64
    stride_qwn = K // 2
    stride_scn = num_g
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_b = tl.arange(0, 32)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for g in range(0, num_g):
        kl = g * 64 + offs_b
        kh = kl + 32
        pk = tl.load(qw_ptr + row * stride_qwn + g * 32 + offs_b)
        sc = tl.load(sc_ptr + row * stride_scn + g).to(tl.float32)
        bi = tl.load(bi_ptr + row * stride_scn + g).to(tl.float32)
        wl = ((pk & 0x0F).to(tl.float32) * sc + bi)      # [32]
        wh = (((pk >> 4) & 0x0F).to(tl.float32) * sc + bi)  # [32]
        if HAS_INV_S:
            wl = wl * tl.load(inv_s_ptr + kl).to(tl.float32)
            wh = wh * tl.load(inv_s_ptr + kh).to(tl.float32)
        xl = tl.load(x_ptr + offs_m[:, None] * stride_xm + kl[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + offs_m[:, None] * stride_xm + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(xl * wl[None, :] + xh * wh[None, :], axis=1)

    if K_HOT > 0:
        oh = tl.arange(0, 64)
        for h0 in range(0, K_HOT, 64):
            h_idx = h0 + oh
            mh = h_idx < K_HOT
            col = tl.load(hot_idx_ptr + h_idx, mask=mh, other=0)
            wh_v = tl.load(w_hot_ptr + row * K_HOT + h_idx, mask=mh, other=0.0).to(tl.float32)
            if HAS_INV_S:
                wh_v = wh_v * tl.load(inv_s_ptr + col, mask=mh, other=1.0).to(tl.float32)
            xv = tl.load(x_ptr + offs_m[:, None] * stride_xm + col[None, :], mask=mask_m[:, None] & mh[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(xv * wh_v[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + row).to(tl.float32)
    tl.store(out_ptr + offs_m * stride_ym + row, acc.to(tl.bfloat16), mask=mask_m)


@triton.jit
def _splitk_reduce_bf16_kernel(
    part_ptr,       # [SPLIT_K, N] fp32
    bias_ptr,       # [N] bf16
    out_ptr,        # [N] bf16
    N,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(part_ptr + sk * N + offs_n, mask=mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask)


# Autotuned shape table from M0 SM 12.0 roofline sweep (`m0_kernel_roofline_report.json`)
_SHAPE_CFG: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {
    # (N, K): (rows_per_prog, split_k, g_tile, num_warps, num_stages)
    # Qwen3-VL-8B
    (6144, 4096): (2, 2, 8, 4, 2),
    (4096, 4096): (1, 1, 8, 4, 2),
    (24576, 4096): (2, 2, 8, 4, 2),
    (4096, 12288): (2, 2, 8, 4, 2),
    # Llama-3.3-70B
    (10240, 8192): (2, 2, 8, 4, 2),
    (8192, 8192): (2, 2, 8, 4, 2),
    (57344, 8192): (2, 2, 8, 4, 2),
    (8192, 28672): (2, 2, 8, 4, 2),
}


def launch_dual_sector_gemv_fast(
    x2: torch.Tensor,
    inv_s: Optional[torch.Tensor],
    qw_u4: torch.Tensor,
    sc: torch.Tensor,
    bi: torch.Tensor,
    hot_idx: torch.Tensor,
    w_hot: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    cfg: Optional[Tuple[int, int, int, int, int]] = None,
) -> None:
    """Fast CUDA-Graph-safe SM 12.0 launcher for M in [1..16] dual-sector linear."""
    M, K = int(x2.shape[0]), int(x2.shape[1])
    N = int(qw_u4.shape[0])
    k_hot = int(hot_idx.numel())
    has_inv = inv_s is not None
    has_bias = bias is not None
    is_ptr = inv_s if has_inv else x2
    b_ptr = bias if has_bias else out

    if M > 1:
        bm = 4 if M <= 4 else (8 if M <= 8 else 16)
        _dual_sector_gemv_2d_ws_kernel[(N,)](
            x2, is_ptr, qw_u4, sc, bi, hot_idx, w_hot, b_ptr, out,
            M, N, K, x2.stride(0), out.stride(0),
            K_HOT=k_hot, HAS_INV_S=has_inv, HAS_BIAS=has_bias,
            BLOCK_M=bm, G_TILE=1,
            num_warps=2 if bm <= 4 else 4, num_stages=2,
        )
        return

    rpp, split_k, g_tile, nw, ns = cfg if cfg is not None else _SHAPE_CFG.get((N, K), (1, 1, 8, 4, 2))
    target = out[0]
    if split_k > 1:
        part = _get_splitk_buf(x2.device, split_k * N)[: split_k * N]
        dst = part
    else:
        dst = target

    if rpp == 1:
        _dual_sector_gemv_row1_kernel[(N, split_k)](
            x2[0], is_ptr, qw_u4, sc, bi, hot_idx, w_hot, b_ptr, dst,
            N, K,
            K_HOT=k_hot, HAS_INV_S=has_inv, HAS_BIAS=has_bias,
            SPLIT_K=split_k, G_TILE=g_tile,
            num_warps=nw, num_stages=ns,
        )
    else:
        _dual_sector_gemv_fast_kernel[(triton.cdiv(N, rpp), split_k)](
            x2[0], is_ptr, qw_u4, sc, bi, hot_idx, w_hot, b_ptr, dst,
            N, K,
            K_HOT=k_hot, HAS_INV_S=has_inv, HAS_BIAS=has_bias,
            SPLIT_K=split_k, G_TILE=g_tile, ROWS_PER_PROG=rpp,
            num_warps=nw, num_stages=ns,
        )

    if split_k > 1:
        _splitk_reduce_bf16_kernel[(triton.cdiv(N, 256),)](
            dst, b_ptr, target, N,
            SPLIT_K=split_k, HAS_BIAS=has_bias, BLOCK_N=256,
            num_warps=4,
        )


# =============================================================================
# 3. Fast Row-Wise FP8 E4M3 GEMV for `lm_head` (Eliminates `_scaled_mm` M=1 Pad)
# =============================================================================
@triton.jit
def _fp8_rowwise_gemv_sm120_kernel(
    x_ptr,          # [K] bf16
    w_fp8_ptr,      # [N, K] float8_e4m3fn
    w_scale_ptr,    # [N] float32
    bias_ptr,       # [N] bf16
    out_ptr,        # [N] bf16
    N, K,
    HAS_BIAS: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        ki = k0 + offs_k
        mk = ki < K
        xv = tl.load(x_ptr + ki, mask=mk, other=0.0).to(tl.float32)
        wf = tl.load(
            w_fp8_ptr + offs_n[:, None] * K + ki[None, :],
            mask=mask_n[:, None] & mk[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wf * xv[None, :], axis=1)

    wsc = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
    acc = acc * wsc
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


def launch_fp8_gemv_fast(
    x2: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    rows_per_prog: int = 4,
    block_k: int = 512,
    num_warps: int = 8,
) -> None:
    """CUDA-Graph-safe M=1 fast row-wise FP8 E4M3 GEMV (ideal for large-vocab `lm_head`)."""
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    has_bias = bias is not None
    b_ptr = bias if has_bias else out
    _fp8_rowwise_gemv_sm120_kernel[(triton.cdiv(N, rows_per_prog),)](
        x2[0], w_fp8, w_scale.view(-1), b_ptr, out[0],
        N, K,
        HAS_BIAS=has_bias, ROWS_PER_PROG=rows_per_prog, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=2,
    )


# =============================================================================
# 4. Non-Invasive Patcher & Eager-Hook Fuser for Qwen3-VL / Llama-3.3
# =============================================================================
def set_shape_cfg(shape_cfg: Dict[Tuple[int, int], Tuple[int, int, int, int, int]]) -> None:
    _SHAPE_CFG.update(shape_cfg)


def patch_dual_sector_fast_gemv(model: nn.Module, exact_bf16_prefill: bool = True) -> int:
    """Bind fast SM 12.0 Split-K GEMV (M<=16) and exact BF16 prefill (M>16) onto all FusedDualSectorLinearSM120 modules."""
    n_patched = 0
    seen = set()
    for mod in model.modules():
        if id(mod) in seen:
            continue
        if isinstance(mod, FusedDualSectorLinearSM120):
            seen.add(id(mod))
            cfg = _SHAPE_CFG.get((mod.out_features, mod.in_features))
            mod._dir12_cfg = cfg  # type: ignore[attr-defined]

            def _fwd_into(x2: torch.Tensor, out: torch.Tensor, _m=mod) -> None:
                if getattr(_m, "use_had64", False):
                    x2 = apply_block_had64(x2)
                qu = _m._staged_qw_u4 if _m._staged_qw_u4 is not None else _m.qw_u4
                sc = _m._staged_sc if _m._staged_sc is not None else _m.sc
                bi = _m._staged_bi if _m._staged_bi is not None else _m.bi
                if _m.cold_bypass:
                    xs = x2 * _m.inv_s if _m.inv_s is not None else x2
                    xh = xs.index_select(1, _m.hot_idx.to(torch.int64))
                    torch.mm(xh, _m.w_hot.t(), out=out)
                    if _m.bias is not None:
                        out.add_(_m.bias)
                    return
                launch_dual_sector_gemv_fast(
                    x2, _m.inv_s, qu, sc, bi, _m.hot_idx, _m.w_hot, _m.bias, out,
                    cfg=getattr(_m, "_dir12_cfg", None),
                )

            def _fwd(x: torch.Tensor, _m=mod, _fi=_fwd_into, _ebf=exact_bf16_prefill) -> torch.Tensor:
                orig_shape = x.shape
                K = int(orig_shape[-1])
                x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
                M = int(x2.shape[0])
                if M <= 16:
                    y = torch.empty((M, _m.out_features), device=x.device, dtype=torch.bfloat16)
                    _fi(x2, y)
                    return y.reshape(*orig_shape[:-1], _m.out_features).to(x.dtype)
                if getattr(_m, "use_had64", False):
                    x2 = apply_block_had64(x2)
                if _ebf and not _m.cold_bypass:
                    qu = _m._staged_qw_u4 if _m._staged_qw_u4 is not None else _m.qw_u4
                    sc = _m._staged_sc if _m._staged_sc is not None else _m.sc
                    bi = _m._staged_bi if _m._staged_bi is not None else _m.bi
                    ws = get_bf16_workspace(x.device, _m.out_features * K)
                    w_bf16 = unpack_dual_sector_to_bf16(qu, sc, bi, _m.hot_idx, _m.w_hot, ws)
                    xs = (x2 * _m.inv_s) if _m.inv_s is not None else x2
                    y = F.linear(xs, w_bf16, _m.bias)
                    return y.reshape(*orig_shape[:-1], _m.out_features).to(x.dtype)
                if getattr(_m, "use_had64", False):
                    x = x2.reshape(*orig_shape).to(x.dtype)
                return FusedDualSectorLinearSM120.forward(_m, x)

            mod.forward_into = _fwd_into  # type: ignore[assignment]
            mod.forward = _fwd  # type: ignore[assignment]
            n_patched += 1
    return n_patched


def install_fused_eager_hooks_for_layers(layers: Sequence[nn.Module]) -> None:
    """Ensure eager HF Attention/MLP call `_fused_qkv` and `_fused_gu` ONCE per layer."""
    for layer in layers:
        if hasattr(layer, "_fused_qkv") and isinstance(layer.self_attn.q_proj, _FusedSliceView):
            fq = layer._fused_qkv
            nq = layer.self_attn.q_proj.out_features
            nk = layer.self_attn.k_proj.out_features
            nv = layer.self_attn.v_proj.out_features
            _c: Dict[str, Any] = {"y": None}

            def _q_fwd(x, _fq=fq, _c=_c, _nq=nq):
                y = _fq(x)
                _c["y"] = y
                return y[..., :_nq]

            def _k_fwd(x, _c=_c, _nq=nq, _nk=nk):
                return _c["y"][..., _nq : _nq + _nk]

            def _v_fwd(x, _c=_c, _nq=nq, _nk=nk, _nv=nv):
                out = _c["y"][..., _nq + _nk : _nq + _nk + _nv]
                _c["y"] = None
                return out

            layer.self_attn.q_proj.forward = _q_fwd  # type: ignore[assignment]
            layer.self_attn.k_proj.forward = _k_fwd  # type: ignore[assignment]
            layer.self_attn.v_proj.forward = _v_fwd  # type: ignore[assignment]

        if hasattr(layer, "_fused_gu") and isinstance(layer.mlp.gate_proj, _FusedSliceView):
            fg = layer._fused_gu
            ng = layer.mlp.gate_proj.out_features
            _cg: Dict[str, Any] = {"y": None}

            def _g_fwd(x, _fg=fg, _c=_cg, _ng=ng):
                y = _fg(x)
                _c["y"] = y
                return y[..., :_ng]

            def _u_fwd(x, _c=_cg, _ng=ng):
                out = _c["y"][..., _ng:]
                _c["y"] = None
                return out

            layer.mlp.gate_proj.forward = _g_fwd  # type: ignore[assignment]
            layer.mlp.up_proj.forward = _u_fwd  # type: ignore[assignment]


def fuse_layers_qkv_gu(layers: Sequence[nn.Module], mod_cls=FusedDualSectorLinearSM120) -> int:
    """Vertically fuse [q,k,v] -> `_fused_qkv` and [gate,up] -> `_fused_gu` on generic DecoderLayers."""
    n_fused = 0
    for layer in layers:
        attn = layer.self_attn
        if (
            not hasattr(layer, "_fused_qkv")
            and isinstance(attn.q_proj, mod_cls)
            and isinstance(attn.k_proj, mod_cls)
            and isinstance(attn.v_proj, mod_cls)
        ):
            fq = mod_cls.fuse_list([attn.q_proj, attn.k_proj, attn.v_proj])
            h_flags_qkv = [bool(getattr(m, "use_had64", False)) for m in (attn.q_proj, attn.k_proj, attn.v_proj)]
            if len(set(h_flags_qkv)) != 1:
                raise ValueError(f"Mismatched use_had64 flags in q/k/v fuse: {h_flags_qkv}")
            fq.use_had64 = h_flags_qkv[0]
            nq, nk, nv = attn.q_proj.out_features, attn.k_proj.out_features, attn.v_proj.out_features
            layer._fused_qkv = fq
            attn.q_proj = _FusedSliceView(fq, 0, nq)
            attn.k_proj = _FusedSliceView(fq, nq, nq + nk)
            attn.v_proj = _FusedSliceView(fq, nq + nk, nq + nk + nv)
            n_fused += 1
        mlp = layer.mlp
        if (
            not hasattr(layer, "_fused_gu")
            and isinstance(mlp.gate_proj, mod_cls)
            and isinstance(mlp.up_proj, mod_cls)
        ):
            fg = mod_cls.fuse_list([mlp.gate_proj, mlp.up_proj])
            h_flags_gu = [bool(getattr(m, "use_had64", False)) for m in (mlp.gate_proj, mlp.up_proj)]
            if len(set(h_flags_gu)) != 1:
                raise ValueError(f"Mismatched use_had64 flags in gate/up fuse: {h_flags_gu}")
            fg.use_had64 = h_flags_gu[0]
            ng, nu = mlp.gate_proj.out_features, mlp.up_proj.out_features
            layer._fused_gu = fg
            mlp.gate_proj = _FusedSliceView(fg, 0, ng)
            mlp.up_proj = _FusedSliceView(fg, ng, ng + nu)
            n_fused += 1
    install_fused_eager_hooks_for_layers(layers)
    return n_fused


# =============================================================================
# 5. Track A `A2` Control: Uniform Asymmetric Group-128 INT4 (K_hot=0, inv_s=None)
# =============================================================================
def pack_int4_asym_g128(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] into asymmetric INT4 group-128 (split-half 64/64)."""
    return pack_int4_asym_split_half(w, group_size=128)


@triton.jit
def _uniform_int4_g128_gemv_kernel(
    x_ptr, qw_ptr, sc_ptr, bi_ptr, bias_ptr, out_ptr,
    N, K,
    HAS_BIAS: tl.constexpr,
    G_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    num_g = K // 128
    stride_qwn = K // 2
    offs_b = tl.arange(0, 64)
    acc = 0.0
    for g0 in range(0, num_g, G_TILE):
        for gi in tl.static_range(0, G_TILE):
            g = g0 + gi
            if g < num_g:
                kl = g * 128 + offs_b
                kh = kl + 64
                xl = tl.load(x_ptr + kl).to(tl.float32)
                xh = tl.load(x_ptr + kh).to(tl.float32)
                pk = tl.load(qw_ptr + row * stride_qwn + g * 64 + offs_b)
                sc = tl.load(sc_ptr + row * num_g + g).to(tl.float32)
                bi = tl.load(bi_ptr + row * num_g + g).to(tl.float32)
                ql = (pk & 0x0F).to(tl.float32)
                qh = ((pk >> 4) & 0x0F).to(tl.float32)
                acc += tl.sum(ql * xl + qh * xh, axis=0) * sc + tl.sum(xl + xh, axis=0) * bi
    if HAS_BIAS:
        acc += tl.load(bias_ptr + row).to(tl.float32)
    tl.store(out_ptr + row, acc.to(tl.bfloat16))


@triton.jit
def _unpack_u4_g128_to_fp8_kernel(
    qw_ptr, sc_ptr, bi_ptr, w_scale_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, 64)
    mn = offs_n < N
    num_g = K // 128
    pk = tl.load(qw_ptr + offs_n[:, None] * (K // 2) + (pid_g * 64 + offs_h[None, :]), mask=mn[:, None], other=0)
    sc = tl.load(sc_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    bi = tl.load(bi_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    inv_wsc = 1.0 / tl.maximum(tl.load(w_scale_ptr + offs_n, mask=mn, other=1.0).to(tl.float32), 1e-12)
    w_lo = ((pk & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]) * inv_wsc[:, None]
    w_hi = (((pk >> 4) & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]) * inv_wsc[:, None]
    k_lo = pid_g * 128 + offs_h
    tl.store(out_ptr + offs_n[:, None] * K + k_lo[None, :], tl.clamp(w_lo, -448.0, 448.0).to(tl.float8e4nv), mask=mn[:, None])
    tl.store(out_ptr + offs_n[:, None] * K + (k_lo + 64)[None, :], tl.clamp(w_hi, -448.0, 448.0).to(tl.float8e4nv), mask=mn[:, None])


@triton.jit
def _unpack_u4_g128_to_bf16_kernel(
    qw_ptr, sc_ptr, bi_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, 64)
    mn = offs_n < N
    num_g = K // 128
    pk = tl.load(qw_ptr + offs_n[:, None] * (K // 2) + (pid_g * 64 + offs_h[None, :]), mask=mn[:, None], other=0)
    sc = tl.load(sc_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    bi = tl.load(bi_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    w_lo = ((pk & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]).to(tl.bfloat16)
    w_hi = (((pk >> 4) & 0x0F).to(tl.float32) * sc[:, None] + bi[:, None]).to(tl.bfloat16)
    k_lo = pid_g * 128 + offs_h
    tl.store(out_ptr + offs_n[:, None] * K + k_lo[None, :], w_lo, mask=mn[:, None])
    tl.store(out_ptr + offs_n[:, None] * K + (k_lo + 64)[None, :], w_hi, mask=mn[:, None])


class Dir12UniformInt4Linear(nn.Module):
    """Uniform Group-128 asymmetric INT4 (no hot channels, no AWQ smoothing) for Track A `A2`."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        super().__init__()
        N, K = int(weight.shape[0]), int(weight.shape[1])
        assert K % 128 == 0
        self.in_features = K
        self.out_features = N
        wf = weight.detach().float()
        w_sc = (wf.abs().amax(dim=-1, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12).to(torch.float32)
        self.register_buffer("w_fp8_scale", w_sc.t().contiguous())
        qw, sc, bi = pack_int4_asym_g128(wf)
        self.register_buffer("qw_u4", qw)
        self.register_buffer("sc", sc)
        self.register_buffer("bi", bi)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, orig: nn.Linear) -> "Dir12UniformInt4Linear":
        return cls(orig.weight, bias=orig.bias)

    @classmethod
    def fuse_list(cls, mods: Sequence["Dir12UniformInt4Linear"]) -> "Dir12UniformInt4Linear":
        ref = mods[0]
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = ref.in_features
        obj.out_features = sum(m.out_features for m in mods)
        obj.register_buffer("w_fp8_scale", torch.cat([m.w_fp8_scale for m in mods], dim=1).contiguous())
        obj.register_buffer("qw_u4", torch.cat([m.qw_u4 for m in mods], dim=0).contiguous())
        obj.register_buffer("sc", torch.cat([m.sc for m in mods], dim=0).contiguous())
        obj.register_buffer("bi", torch.cat([m.bi for m in mods], dim=0).contiguous())
        if any(m.bias is not None for m in mods):
            b_list = [m.bias if m.bias is not None else torch.zeros((m.out_features,), device=ref.qw_u4.device, dtype=torch.bfloat16) for m in mods]
            obj.register_buffer("bias", torch.cat(b_list, dim=0).contiguous())
        else:
            obj.bias = None
        return obj

    def nbytes_weight(self) -> int:
        return int(self.qw_u4.numel() + self.sc.numel() * 2 + self.bi.numel() * 2 + self.w_fp8_scale.numel() * 4 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward_into(self, x2: torch.Tensor, out: torch.Tensor) -> None:
        M, K = int(x2.shape[0]), int(x2.shape[1])
        N = self.out_features
        has_bias = self.bias is not None
        b_ptr = self.bias if has_bias else out
        for m in range(M):
            _uniform_int4_g128_gemv_kernel[(N,)](
                x2[m], self.qw_u4, self.sc, self.bi, b_ptr, out[m],
                N, K, HAS_BIAS=has_bias, G_TILE=4, num_warps=4, num_stages=2,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = int(orig_shape[-1])
        x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
        M = int(x2.shape[0])
        if M <= 16:
            y = torch.empty((M, self.out_features), device=x.device, dtype=torch.bfloat16)
            self.forward_into(x2, y)
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)
        # Match A3 exact BF16 prefill path so A2 vs A3 strictly isolates J_pi* + GPTQ!
        ws = get_bf16_workspace(x.device, self.out_features * K)
        w_bf16 = ws[: self.out_features * K].view(self.out_features, K)
        bn = 16
        _unpack_u4_g128_to_bf16_kernel[(triton.cdiv(self.out_features, bn), K // 128)](
            self.qw_u4, self.sc, self.bi, w_bf16,
            self.out_features, K, BLOCK_N=bn, num_warps=4, num_stages=2,
        )
        y = F.linear(x2, w_bf16, self.bias)
        return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)


# =============================================================================
# 6. Dir12DualSectorBlackwellFastSession (Drop-in CUDA-Graph T=1 for Qwen3-VL)
# =============================================================================
class Dir12DualSectorBlackwellFastSession(ThreeDoorBlackwellFastSession):
    """Single-CUDA-Graph 36-layer T=1 decode engine for J_pi* quantized Qwen3-VL-8B.

    Drop-in compatible with `DualGateBranchingEngine` and `run_dir10j_bench` / `run_dir10h_bench`.
    Does NOT call `fuse_qwen3_vl_weights_inplace` (uses `_fused_qkv` / `_fused_gu` directly!).
    """

    def __init__(
        self,
        adapter,
        max_c2_eff: Optional[int] = None,
        flush_slack: int = 380,
        p_splits: int = 2,
        c2_splits: int = 16,
        block_n: int = 64,
    ) -> None:
        # Deliberately bypass ThreeDoorBlackwellFastSession.__init__ (which calls BF16 weight fuse!)
        self.adapter = adapter
        self.model = adapter.model
        self.tcfg = adapter.tcfg
        self.device = adapter.device
        self.dtype = adapter.dtype

        self.num_layers = adapter.num_layers
        self.hidden_size = adapter.hidden_size
        self.num_heads = adapter.num_heads
        self.num_kv_heads = adapter.num_kv_heads
        self.head_dim = adapter.head_dim
        self.inter_size = int(adapter.text_cfg.intermediate_size)
        self.vocab_size = int(adapter.text_cfg.vocab_size)
        self.rms_eps = float(adapter.text_cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.sink_size = int(self.tcfg.sink_size)
        self.window_size = int(self.tcfg.window_size)
        self.flush_slack = int(flush_slack)
        self.max_p_slots = self.sink_size + self.window_size + self.flush_slack
        if max_c2_eff is None:
            max_c2_eff = max(int(self.tcfg.c2_exact_cap), int(self.tcfg.c2_slots) + int(self.tcfg.c3_recall_slots)) + 256
        self.max_c2_eff = int(max_c2_eff)
        self.p_splits = int(p_splits)
        self.c2_splits = int(c2_splits)
        self.block_n = int(block_n)

        # Static per-layer KV buffers
        self.p_k_buf = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.max_p_slots, self.head_dim),
            device=self.device, dtype=self.dtype,
        )
        self.p_v_buf = torch.zeros_like(self.p_k_buf)
        self.p_kp_buf = torch.zeros_like(self.p_k_buf)
        self.c2_k_buf = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.max_c2_eff, self.head_dim),
            device=self.device, dtype=self.dtype,
        )
        self.c2_v_buf = torch.zeros_like(self.c2_k_buf)

        # Shared activation scratch buffers
        self.x_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.norm_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.qkv_buf = torch.empty(
            (1, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim), device=self.device, dtype=self.dtype
        )
        self.q_buf = torch.empty((self.num_heads, self.head_dim), device=self.device, dtype=self.dtype)
        self.attn_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.o_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.gu_buf = torch.empty((1, 2 * self.inter_size), device=self.device, dtype=self.dtype)
        self.swiglu_buf = torch.empty((1, self.inter_size), device=self.device, dtype=self.dtype)
        self.mlp_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.logits_buf = torch.empty((1, self.vocab_size), device=self.device, dtype=self.dtype)

        self.mid_o_buf = torch.empty(
            (self.num_kv_heads, self.p_splits + self.c2_splits, adapter.n_rep, self.head_dim),
            device=self.device, dtype=torch.float32,
        )
        self.mid_lse_buf = torch.empty(
            (self.num_kv_heads, self.p_splits + self.c2_splits, adapter.n_rep),
            device=self.device, dtype=torch.float32,
        )

        # Graph-safe 1-element scalar pointers
        self.tok_id_buf = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.pos_seq_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.pos_rope_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.p_len_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.c2_lens_buf = torch.zeros((self.num_layers, 1), device=self.device, dtype=torch.int32)

        self.inv_freq_half = self.model.model.language_model.rotary_emb.inv_freq.detach().to(
            device=self.device, dtype=torch.float32
        ).contiguous()

        self._active_state = None
        self._p_len_host: int = 0
        self._c2_lens_host: List[int] = [0] * self.num_layers
        self._pos_seq_host: int = 0
        self._decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_j_parity: Optional[bool] = None
        self._captured_door1: Optional[bool] = None

        self._pinned_anchor_id: Optional[int] = None
        self._pinned_anchor_wref: Optional[weakref.ReferenceType] = None
        self._base_p_len: int = 0
        self._base_c2_lens: List[int] = [0] * self.num_layers
        self._base_c2_lens_buf = torch.zeros((self.num_layers, 1), device=self.device, dtype=torch.int32)
        self._base_pos_seq: int = 0
        self._base_rope_delta: int = 0
        self._p_anchor_dirty: bool = False
        self._c2_anchor_dirty: bool = False

    def _run_embed_lookup(self) -> None:
        emb_m = self.model.get_input_embeddings()
        if hasattr(emb_m, "qweight") and hasattr(emb_m, "scales"):
            q = torch.index_select(emb_m.qweight, 0, self.tok_id_buf).to(self.dtype)
            s = torch.index_select(emb_m.scales, 0, self.tok_id_buf)
            torch.mul(q, s, out=self.x_buf)
        else:
            torch.index_select(emb_m.weight, 0, self.tok_id_buf, out=self.x_buf)

    def _run_lm_head(self) -> None:
        head = self.model.lm_head
        if isinstance(head, FusedFP8LinearSM120):
            launch_fp8_gemv_fast(self.norm_buf, head.w_fp8, head.w_scale, head.bias, self.logits_buf)
        elif hasattr(head, "forward_into"):
            head.forward_into(self.norm_buf, self.logits_buf)
        else:
            torch.mm(self.norm_buf, head.weight.t(), out=self.logits_buf)

    def _run_graph_body(self) -> None:
        lm = self.model.model.language_model
        layers = lm.layers
        r0 = max(1e-4, float(self.adapter.door1_median_norm))
        thresh = r0 * float(self.tcfg.door1_sigma_mult)
        use_j = bool(self.tcfg.verify_j_parity_swiglu)

        self._run_embed_lookup()

        for li in range(self.num_layers):
            layer = layers[li]
            attn = layer.self_attn
            triton_rmsnorm_door1_bf16(
                self.x_buf, layer.input_layernorm.weight, self.norm_buf,
                eps=self.rms_eps, r0=r0, thresh=thresh, door1_enabled=(li == 0),
            )

            if hasattr(layer, "_fused_qkv") and hasattr(layer._fused_qkv, "forward_into"):
                layer._fused_qkv.forward_into(self.norm_buf, self.qkv_buf)
            else:
                q_n = self.num_heads * self.head_dim
                kv_n = self.num_kv_heads * self.head_dim
                torch.mm(self.norm_buf, attn.q_proj.weight.t(), out=self.qkv_buf[:, :q_n])
                torch.mm(self.norm_buf, attn.k_proj.weight.t(), out=self.qkv_buf[:, q_n : q_n + kv_n])
                torch.mm(self.norm_buf, attn.v_proj.weight.t(), out=self.qkv_buf[:, q_n + kv_n :])

            triton_qknorm_mrope_scatter_t1(
                self.qkv_buf[0],
                attn.q_norm.weight, attn.k_norm.weight,
                self.inv_freq_half, self.pos_rope_buf, self.p_len_buf,
                self.q_buf, self.p_k_buf[li], self.p_v_buf[li], self.p_kp_buf[li],
                eps=self.rms_eps,
            )

            triton_three_door_flash_decode_t1(
                self.q_buf,
                self.p_k_buf[li], self.p_v_buf[li], self.p_len_buf,
                self.c2_k_buf[li], self.c2_v_buf[li], self.c2_lens_buf[li],
                self.mid_o_buf, self.mid_lse_buf, self.attn_out_buf[0],
                scale=self.scale, p_splits=self.p_splits, c2_splits=self.c2_splits, block_n=self.block_n,
            )

            if hasattr(attn.o_proj, "forward_into"):
                attn.o_proj.forward_into(self.attn_out_buf, self.o_buf)
            else:
                torch.mm(self.attn_out_buf, attn.o_proj.weight.t(), out=self.o_buf)

            triton_residual_add_rmsnorm_bf16(
                self.x_buf, self.o_buf, layer.post_attention_layernorm.weight, self.norm_buf, eps=self.rms_eps,
            )

            if hasattr(layer, "_fused_gu") and hasattr(layer._fused_gu, "forward_into"):
                layer._fused_gu.forward_into(self.norm_buf, self.gu_buf)
            else:
                torch.mm(self.norm_buf, layer.mlp.gate_proj.weight.t(), out=self.gu_buf[:, : self.inter_size])
                torch.mm(self.norm_buf, layer.mlp.up_proj.weight.t(), out=self.gu_buf[:, self.inter_size :])

            triton_swiglu_bf16(self.gu_buf[0], self.swiglu_buf[0], inter_size=self.inter_size, use_j_parity=use_j)

            if hasattr(layer.mlp.down_proj, "forward_into"):
                layer.mlp.down_proj.forward_into(self.swiglu_buf, self.mlp_out_buf)
            else:
                torch.mm(self.swiglu_buf, layer.mlp.down_proj.weight.t(), out=self.mlp_out_buf)

            self.x_buf.add_(self.mlp_out_buf)

        triton_rmsnorm_door1_bf16(self.x_buf, lm.norm.weight, self.norm_buf, eps=self.rms_eps, door1_enabled=False)
        self._run_lm_head()
        torch.argmax(self.logits_buf, dim=-1, out=self.tok_id_buf)
        triton_advance_state_t1(self.pos_seq_buf, self.pos_rope_buf, self.p_len_buf)


# =============================================================================
# 7. Dir 12B v4: Zero-Workspace FP8-Blk128 & Dual-Sector Bit-Plane (4b / 4b+1b)
#    with Block-128 Walsh-Hadamard Involution H_128 (H_128^2 = I)
# =============================================================================
from dir11d_s5plus_and_hybrid import _dequant_fp8_blk128_to_bf16_kernel  # noqa: E402


class Dir12FP8Blk128LinearSM120(nn.Module):
    """Block-128 FP8 E4M3 linear with ZERO persistent VRAM workspace (optimal 128K prefill peak)."""

    def __init__(self, orig: nn.Linear, blk: int = 128, add_bias: bool = True):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.blk = int(blk)
        assert self.blk == 128 and self.in_features % 128 == 0
        N, K = self.out_features, self.in_features
        w = orig.weight.detach().float().view(N, K // 128, 128)
        sw = (w.abs().amax(dim=-1, keepdim=True) / FP8_E4M3_MAX).clamp_min(1e-12)
        wq = torch.clamp(w / sw, -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(N, K).contiguous()
        self.register_buffer("w_fp8", wq)
        self.register_buffer("w_scale", sw.squeeze(-1).to(torch.bfloat16).contiguous())
        if add_bias and orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(
            self.w_fp8.numel() * 1
            + self.w_scale.numel() * 2
            + (self.bias.numel() * 2 if self.bias is not None else 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, K = self.out_features, self.in_features
        orig_shape = x.shape
        x_in = x.reshape(-1, K)
        M = int(x_in.shape[0])
        w_bf16 = torch.empty((N, K), device=x.device, dtype=torch.bfloat16)
        _dequant_fp8_blk128_to_bf16_kernel[(triton.cdiv(N, 16), K // 128)](
            self.w_fp8, self.w_scale, w_bf16, N, K,
            NUM_BLK=K // 128, BLOCK_N=16, num_warps=4, num_stages=2,
        )
        if x_in.dtype == torch.bfloat16 or M <= 8192:
            y = F.linear(x_in.to(torch.bfloat16), w_bf16, self.bias)
        else:
            y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
            for m0 in range(0, M, 8192):
                m1 = min(M, m0 + 8192)
                y[m0:m1] = F.linear(x_in[m0:m1].to(torch.bfloat16), w_bf16, self.bias)
        del w_bf16
        return y.reshape(*orig_shape[:-1], N).to(x.dtype)


@triton.jit
def _unpack_bitplane_to_bf16_kernel(
    qw_u4_ptr,      # [N, K//2] uint8 (split-half group: lo [0..hg-1] | hi [hg..2hg-1] << 4)
    qw_b1_ptr,      # [N, K//8] uint8 (split-half packed 5th bit-plane, unused if not HAS_B1)
    sc_fp8_ptr,     # [N, K//GROUP_SIZE] float8_e4m3fn
    row_sc_ptr,     # [N] float32
    out_ptr,        # [N, K] bf16
    N, K,
    HAS_B1: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    BPG: tl.constexpr,
    HBPG: tl.constexpr,
    HALF_OFF: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, HALF_G)
    mn = offs_n < N
    num_g = K // GROUP_SIZE

    pk = tl.load(
        qw_u4_ptr + offs_n[:, None] * (K // 2) + (pid_g * HALF_G + offs_h[None, :]),
        mask=mn[:, None],
        other=0,
    )
    sc_g = tl.load(sc_fp8_ptr + offs_n * num_g + pid_g, mask=mn, other=0.0).to(tl.float32)
    rsc = tl.load(row_sc_ptr + offs_n, mask=mn, other=0.0)
    sc = sc_g * rsc

    ql = (pk & 0x0F).to(tl.float32)
    qh = ((pk >> 4) & 0x0F).to(tl.float32)
    if HAS_B1:
        byte_off = pid_g * BPG + (offs_h[None, :] >> 3)
        bit_sh = offs_h[None, :] & 7
        b1_lo = tl.load(qw_b1_ptr + offs_n[:, None] * (K // 8) + byte_off, mask=mn[:, None], other=0)
        b1_hi = tl.load(qw_b1_ptr + offs_n[:, None] * (K // 8) + (byte_off + HBPG), mask=mn[:, None], other=0)
        ql = ql + ((b1_lo >> bit_sh) & 1).to(tl.float32) * 16.0
        qh = qh + ((b1_hi >> bit_sh) & 1).to(tl.float32) * 16.0

    w_lo = ((ql - HALF_OFF) * sc[:, None]).to(tl.bfloat16)
    w_hi = ((qh - HALF_OFF) * sc[:, None]).to(tl.bfloat16)
    k_lo = pid_g * GROUP_SIZE + offs_h
    tl.store(out_ptr + offs_n[:, None] * K + k_lo[None, :], w_lo, mask=mn[:, None])
    tl.store(out_ptr + offs_n[:, None] * K + (k_lo + HALF_G)[None, :], w_hi, mask=mn[:, None])


@triton.jit
def _bitplane_gemv_m1_kernel(
    x_ptr,          # [K] bf16
    qw_u4_ptr,      # [N, K//2] uint8
    qw_b1_ptr,      # [N, K//8] uint8
    sc_fp8_ptr,     # [N, K//GROUP_SIZE] float8_e4m3fn
    row_sc_ptr,     # [N] float32
    bias_ptr,       # [N] bf16
    out_ptr,        # [N] bf16 (SPLIT_K==1) or [SPLIT_K, N] fp32 (SPLIT_K>1)
    N, K,
    HAS_B1: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    BPG: tl.constexpr,
    HBPG: tl.constexpr,
    HALF_OFF: tl.constexpr,
    G_TILE: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    mask_n = offs_n < N

    num_g = K // GROUP_SIZE
    g_per_split = tl.cdiv(num_g, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(num_g, g_start + g_per_split)

    stride_qwn = K // 2
    stride_b1n = K // 8
    stride_scn = num_g
    offs_g_t = tl.arange(0, G_TILE)
    offs_h = tl.arange(0, HALF_G)
    acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

    for g0 in range(g_start, g_end, G_TILE):
        g_idx = g0 + offs_g_t
        mg = g_idx < g_end
        kl = g_idx[:, None] * GROUP_SIZE + offs_h[None, :]
        kh = kl + HALF_G
        pk_off = g_idx[:, None] * HALF_G + offs_h[None, :]
        xl = tl.load(x_ptr + kl, mask=mg[:, None], other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + kh, mask=mg[:, None], other=0.0).to(tl.float32)
        xsum = tl.sum(xl + xh, axis=1)

        if HAS_B1:
            b1_off_lo = g_idx[:, None] * BPG + (offs_h[None, :] >> 3)
            b1_off_hi = b1_off_lo + HBPG
            bit_sh = offs_h[None, :] & 7

        for ri in tl.static_range(0, ROWS_PER_PROG):
            row = pid_n * ROWS_PER_PROG + ri
            if row < N:
                rsc = tl.load(row_sc_ptr + row)
                pk = tl.load(qw_u4_ptr + row * stride_qwn + pk_off, mask=mg[:, None], other=0)
                sc_g = tl.load(sc_fp8_ptr + row * stride_scn + g_idx, mask=mg, other=0.0).to(tl.float32) * rsc
                ql = (pk & 0x0F).to(tl.float32)
                qh = ((pk >> 4) & 0x0F).to(tl.float32)
                if HAS_B1:
                    b1_lo = tl.load(qw_b1_ptr + row * stride_b1n + b1_off_lo, mask=mg[:, None], other=0)
                    b1_hi = tl.load(qw_b1_ptr + row * stride_b1n + b1_off_hi, mask=mg[:, None], other=0)
                    ql = ql + ((b1_lo >> bit_sh) & 1).to(tl.float32) * 16.0
                    qh = qh + ((b1_hi >> bit_sh) & 1).to(tl.float32) * 16.0
                g_dot = tl.sum(ql * xl + qh * xh, axis=1)
                r_sum = tl.sum((g_dot - HALF_OFF * xsum) * sc_g, axis=0)
                acc = tl.where(tl.arange(0, ROWS_PER_PROG) == ri, acc + r_sum, acc)

    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)
    else:
        tl.store(out_ptr + pid_k * N + offs_n, acc, mask=mask_n)


@triton.jit
def _bitplane_gemv_2d_ws_kernel(
    x_ptr,          # [M, K] bf16
    qw_u4_ptr,      # [N, K//2] uint8
    qw_b1_ptr,      # [N, K//8] uint8
    sc_fp8_ptr,     # [N, K//GROUP_SIZE] float8_e4m3fn
    row_sc_ptr,     # [N] float32
    bias_ptr,       # [N] bf16
    out_ptr,        # [M, N] bf16
    M, N, K,
    stride_xm, stride_ym,
    HAS_B1: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_G: tl.constexpr,
    BPG: tl.constexpr,
    HBPG: tl.constexpr,
    HALF_OFF: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Weight-stationary small-batch (M in 2..16) dual bit-plane GEMM."""
    row = tl.program_id(0)
    if row >= N:
        return
    num_g = K // GROUP_SIZE
    stride_qwn = K // 2
    stride_b1n = K // 8
    stride_scn = num_g
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_h = tl.arange(0, HALF_G)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    rsc = tl.load(row_sc_ptr + row)

    if HAS_B1:
        b1_sh = offs_h & 7
        b1_by = offs_h >> 3

    for g in range(0, num_g):
        kl = g * GROUP_SIZE + offs_h
        kh = kl + HALF_G
        pk = tl.load(qw_u4_ptr + row * stride_qwn + g * HALF_G + offs_h)
        sc = tl.load(sc_fp8_ptr + row * stride_scn + g).to(tl.float32) * rsc
        ql = (pk & 0x0F).to(tl.float32)
        qh = ((pk >> 4) & 0x0F).to(tl.float32)
        if HAS_B1:
            b1_lo = tl.load(qw_b1_ptr + row * stride_b1n + g * BPG + b1_by)
            b1_hi = tl.load(qw_b1_ptr + row * stride_b1n + g * BPG + HBPG + b1_by)
            ql = ql + ((b1_lo >> b1_sh) & 1).to(tl.float32) * 16.0
            qh = qh + ((b1_hi >> b1_sh) & 1).to(tl.float32) * 16.0
        wl = (ql - HALF_OFF) * sc
        wh = (qh - HALF_OFF) * sc
        xl = tl.load(x_ptr + offs_m[:, None] * stride_xm + kl[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        xh = tl.load(x_ptr + offs_m[:, None] * stride_xm + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(xl * wl[None, :] + xh * wh[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + row).to(tl.float32)
    tl.store(out_ptr + offs_m * stride_ym + row, acc.to(tl.bfloat16), mask=mask_m)


class FusedDualSectorBitPlaneSM120(nn.Module):
    """Mid-riser symmetric dual bit-plane linear (4-bit cold base + optional 1-bit hot refinement plane)
    with FP8 E4M3 group scales × FP32 row super-scale and exact Block-128 Hadamard involution H_128.
    Zero persistent BF16 workspace -> minimum 128K prefill peak VRAM!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: int,
        use_had128: bool,
        qw_u4: torch.Tensor,
        sc_fp8: torch.Tensor,
        row_sc: torch.Tensor,
        qw_b1: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        assert bits in (4, 5)
        assert group_size in (64, 128)
        assert in_features % group_size == 0
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.use_had128 = bool(use_had128)
        self.register_buffer("qw_u4", qw_u4)
        self.register_buffer("sc_fp8", sc_fp8)
        self.register_buffer("row_sc", row_sc)
        if qw_b1 is not None:
            self.register_buffer("qw_b1", qw_b1)
        else:
            self.qw_b1 = None
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def nbytes_cold(self) -> int:
        return int(self.qw_u4.numel() + self.sc_fp8.numel() + self.row_sc.numel() * 4)

    def nbytes_hot(self) -> int:
        b1_b = int(self.qw_b1.numel()) if self.qw_b1 is not None else 0
        bi_b = int(self.bias.numel() * 2) if self.bias is not None else 0
        return b1_b + bi_b

    def nbytes_weight(self) -> int:
        return self.nbytes_cold() + self.nbytes_hot()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = self.in_features
        N = self.out_features
        has_b1 = self.bits == 5
        has_bias = self.bias is not None
        gs = self.group_size
        hg = gs // 2
        bpg = gs // 8
        hbpg = hg // 8
        half_off = 15.5 if has_b1 else 7.5
        b1_ptr = self.qw_b1 if has_b1 else self.qw_u4
        b_ptr = self.bias if has_bias else self.qw_u4

        x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
        M = int(x2.shape[0])

        if M <= 16:
            if self.use_had128:
                x2 = apply_block_had128(x2)
            out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
            if M == 1:
                rpp = 2
                split_k = 2
                g_tile = 8 if gs == 64 else 4
                part = _get_splitk_buf(x.device, split_k * N)[: split_k * N]
                _bitplane_gemv_m1_kernel[(triton.cdiv(N, rpp), split_k)](
                    x2[0], self.qw_u4, b1_ptr, self.sc_fp8, self.row_sc, b_ptr, part,
                    N, K,
                    HAS_B1=has_b1, HAS_BIAS=has_bias, SPLIT_K=split_k,
                    GROUP_SIZE=gs, HALF_G=hg, BPG=bpg, HBPG=hbpg, HALF_OFF=half_off,
                    G_TILE=g_tile, ROWS_PER_PROG=rpp,
                    num_warps=4, num_stages=2,
                )
                _splitk_reduce_bf16_kernel[(triton.cdiv(N, 256),)](
                    part, b_ptr if has_bias else out[0], out[0], N,
                    SPLIT_K=split_k, HAS_BIAS=has_bias, BLOCK_N=256, num_warps=4,
                )
            else:
                bm = 4 if M <= 4 else (8 if M <= 8 else 16)
                _bitplane_gemv_2d_ws_kernel[(N,)](
                    x2, self.qw_u4, b1_ptr, self.sc_fp8, self.row_sc, b_ptr, out,
                    M, N, K, x2.stride(0), out.stride(0),
                    HAS_B1=has_b1, HAS_BIAS=has_bias,
                    GROUP_SIZE=gs, HALF_G=hg, BPG=bpg, HBPG=hbpg, HALF_OFF=half_off,
                    BLOCK_M=bm,
                    num_warps=2 if bm <= 4 else 4, num_stages=2,
                )
            return out.reshape(*orig_shape[:-1], N).to(x.dtype)

        # Prefill: allocate local w_bf16 (ZERO persistent workspace!) + chunk M > 8192
        w_bf16 = torch.empty((N, K), device=x.device, dtype=torch.bfloat16)
        _unpack_bitplane_to_bf16_kernel[(triton.cdiv(N, 16), K // gs)](
            self.qw_u4, b1_ptr, self.sc_fp8, self.row_sc, w_bf16,
            N, K,
            HAS_B1=has_b1, GROUP_SIZE=gs, HALF_G=hg, BPG=bpg, HBPG=hbpg, HALF_OFF=half_off,
            BLOCK_N=16, num_warps=4, num_stages=2,
        )
        if M <= 8192:
            xr = apply_block_had128(x2) if self.use_had128 else x2
            y = F.linear(xr, w_bf16, self.bias)
        else:
            y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
            for m0 in range(0, M, 8192):
                m1 = min(M, m0 + 8192)
                xc = apply_block_had128(x2[m0:m1]) if self.use_had128 else x2[m0:m1]
                y[m0:m1] = F.linear(xc, w_bf16, self.bias)
        del w_bf16
        return y.reshape(*orig_shape[:-1], N).to(x.dtype)


@torch.no_grad()
def build_dual_sector_bitplane_gptq(
    orig: nn.Linear,
    Hinv_p: Optional[torch.Tensor] = None,
    perm: Optional[torch.Tensor] = None,
    invperm: Optional[torch.Tensor] = None,
    bits: int = 5,
    group_size: int = 64,
    use_had128: bool = True,
) -> FusedDualSectorBitPlaneSM120:
    """Build mid-riser symmetric dual bit-plane (4b cold + optional 1b hot refinement) linear
    with FP8 E4M3 group scales × FP32 row super-scale, optional Block-128 Hadamard H_128,
    and optional `desc_act` GPTQ (clip = 1.00, NO clipping!).
    """
    assert bits in (4, 5)
    assert group_size in (64, 128)
    dev = orig.weight.device
    W0 = orig.weight.detach().float()
    N, K = int(W0.shape[0]), int(W0.shape[1])
    assert K % group_size == 0
    if use_had128:
        W0 = apply_block_had128(W0)

    qmax = (1 << bits) - 1
    half_off = (1 << (bits - 1)) - 0.5  # 7.5 for 4-bit, 15.5 for 5-bit
    ng = K // group_size
    hg = group_size // 2

    Wv = W0.view(N, ng, group_size)
    sc_raw = (Wv.abs().amax(dim=-1) / half_off).clamp_min(1e-8)  # [N, ng]
    row_sc = (sc_raw.amax(dim=-1) / FP8_E4M3_MAX).clamp_min(1e-12).to(torch.float32).contiguous()  # [N]
    sc_fp8 = torch.clamp(sc_raw / row_sc.unsqueeze(-1), -FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    sc_eff = (sc_fp8.float() * row_sc.unsqueeze(-1)).clamp_min(1e-12)  # [N, ng]

    if Hinv_p is None:
        q_int = torch.clamp(torch.round(Wv / sc_eff.unsqueeze(-1) + half_off), 0, qmax).to(torch.uint8).reshape(N, K)
    else:
        if perm is not None:
            perm_d = perm.to(dev, dtype=torch.int64)
            invperm_d = invperm.to(dev, dtype=torch.int64) if invperm is not None else torch.argsort(perm_d)
            W = W0.index_select(1, perm_d).clone()
            grp_p = (perm_d // group_size).tolist()
        else:
            perm_d = None
            invperm_d = None
            W = W0.clone()
            grp_p = [c // group_size for c in range(K)]

        q_int_p = torch.empty((N, K), device=dev, dtype=torch.uint8)
        bs = 128
        for i1 in range(0, K, bs):
            i2 = min(i1 + bs, K)
            cnt = i2 - i1
            W1 = W[:, i1:i2].clone()
            Hinv1 = Hinv_p[i1:i2, i1:i2]
            Err1 = torch.zeros_like(W1)
            for i in range(cnt):
                col_p = i1 + i
                scf = sc_eff[:, grp_p[col_p]]
                w_col = W1[:, i]
                q_u = torch.clamp(torch.round(w_col / scf + half_off), 0, qmax).to(torch.uint8)
                q_int_p[:, col_p] = q_u
                q_hat = (q_u.float() - half_off) * scf
                d = Hinv1[i, i].clamp_min(1e-8)
                err1 = (w_col - q_hat) / d
                if i + 1 < cnt:
                    W1[:, i + 1 :] -= err1.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)
                Err1[:, i] = err1
            if i2 < K:
                W[:, i2:] -= Err1 @ Hinv_p[i1:i2, i2:]
        del W
        if invperm_d is not None:
            q_int = q_int_p.index_select(1, invperm_d).contiguous()
            del q_int_p
        else:
            q_int = q_int_p

    q_v = q_int.view(N, ng, group_size)
    lo = q_v[:, :, :hg]
    hi = q_v[:, :, hg:]
    qw_u4 = ((lo & 0x0F) | ((hi & 0x0F) << 4)).contiguous().view(N, K // 2)
    qw_b1: Optional[torch.Tensor] = None
    if bits == 5:
        shifts = torch.arange(8, device=dev, dtype=torch.uint8).view(1, 1, 1, 8)
        b1_lo = (((lo >> 4) & 1).view(N, ng, hg // 8, 8) << shifts).sum(dim=-1).to(torch.uint8)
        b1_hi = (((hi >> 4) & 1).view(N, ng, hg // 8, 8) << shifts).sum(dim=-1).to(torch.uint8)
        qw_b1 = torch.cat([b1_lo, b1_hi], dim=-1).contiguous().view(N, K // 8)
    bias_t = orig.bias.detach().to(dev, dtype=torch.bfloat16).contiguous() if orig.bias is not None else None
    del W0, Wv, sc_raw, sc_eff, q_int, q_v, lo, hi
    return FusedDualSectorBitPlaneSM120(
        in_features=K,
        out_features=N,
        bits=bits,
        group_size=group_size,
        use_had128=use_had128,
        qw_u4=qw_u4,
        sc_fp8=sc_fp8,
        row_sc=row_sc,
        qw_b1=qw_b1,
        bias=bias_t,
    )
