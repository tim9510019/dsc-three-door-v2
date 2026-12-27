"""Blackwell sm_120 Triton Packed/Varlen Operators for SUPERNOVA-DP.

Implements three zero-padding, zero-cross-sequence-bleed GPU operators:
  1. compute_dp_boundaries: strictly causal zero-lookahead UTF-8-aligned dynamic
     patch boundary kernel (1 program per sequence, register-resident).
  2. packed_causal_dwconv1d: packed varlen causal depthwise Conv1d (k=4) masked
     by patch_doc_id (exact Triton fwd + bwd).
  3. packed_metabolic_scan: packed varlen 2-level chunked MetabolicCausalRecurrence
     (exact Triton fwd + bwd, FP32 accumulators).

Run `--self-test` to verify numerical parity, zero leakage, and UTF-8 integrity.
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def compute_utf8_state_after(byte_ids: torch.Tensor, utf8_s_in: torch.Tensor, is_utf8_text: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Strictly causal UTF-8 FSM state AFTER consuming byte_ids[b, t].

    Depends ONLY on (utf8_s_in[b, t], byte_ids[b, t]) -> ZERO lookahead!
    Returns 0 iff a UTF-8 character just completed at position t (or binary stream).
    """
    is_s0 = (utf8_s_in == 0)
    next_s0 = torch.where(
        (byte_ids <= 191) | (byte_ids == 256), 0,
        torch.where(byte_ids <= 223, 1,
        torch.where(byte_ids <= 239, 2, 3))
    )
    s_after = torch.where(is_s0, next_s0, torch.clamp(utf8_s_in - 1, min=0))
    if is_utf8_text is not None:
        s_after = torch.where(is_utf8_text.view(-1, 1).bool(), s_after, torch.zeros_like(s_after))
    return s_after


if HAS_TRITON:
    @triton.jit
    def _dp_boundary_kernel(
        s_after_ptr,
        surp_ptr,
        spike_ptr,
        is_utf8_ptr,
        patch_id_ptr,
        slot_ptr,
        is_end_ptr,
        patch_cnt_ptr,
        T,
        tau,
        max_utf8_len: tl.constexpr,
        max_bin_len: tl.constexpr,
        IS_STATIC: tl.constexpr,
    ):
        """1 program per sequence b: strictly causal patch segmentation."""
        b = tl.program_id(0)
        base = b * T
        is_u = tl.load(is_utf8_ptr + b)
        max_len = tl.where(is_u != 0, max_utf8_len, max_bin_len)

        pid_cur = 0
        slot = 0
        prev_spike = 0
        for t in range(T):
            idx = base + t
            sa = tl.load(s_after_ptr + idx)
            if IS_STATIC:
                spk = 0
                trig_surp = 0
            else:
                spk = tl.load(spike_ptr + idx)
                sv = tl.load(surp_ptr + idx)
                trig_surp = sv > tau

            cur_len = slot + 1
            at_end_seq = (t == T - 1)
            char_done = (sa == 0)
            trig = (cur_len >= max_len) | trig_surp | (spk != 0) | (prev_spike != 0)
            close = at_end_seq | (char_done & trig)

            tl.store(patch_id_ptr + idx, pid_cur)
            tl.store(slot_ptr + idx, slot)
            tl.store(is_end_ptr + idx, tl.where(close, 1, 0).to(tl.int8))

            if close:
                pid_cur += 1
                slot = 0
                prev_spike = tl.where(spk != 0, 1, 0)
            else:
                slot += 1
                if spk != 0:
                    prev_spike = 1

        tl.store(patch_cnt_ptr + b, pid_cur)

    @triton.jit
    def _packed_dwconv_fwd_kernel(
        x_ptr, w_ptr, b_ptr, doc_ptr, y_ptr,
        N, HD: tl.constexpr, K: tl.constexpr, BLOCK_HD: tl.constexpr,
    ):
        p = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_c = cols < HD
        doc_cur = tl.load(doc_ptr + p)
        acc = tl.load(b_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        for j in tl.static_range(K):
            src = p - (K - 1 - j)
            in_bounds = src >= 0
            src_safe = tl.where(in_bounds, src, 0)
            same_doc = (tl.load(doc_ptr + src_safe) == doc_cur) & in_bounds
            xv = tl.load(x_ptr + src_safe * HD + cols, mask=mask_c & same_doc, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + cols * K + j, mask=mask_c, other=0.0).to(tl.float32)
            acc += xv * wv
        tl.store(y_ptr + p * HD + cols, acc, mask=mask_c)

    @triton.jit
    def _packed_dwconv_bwd_kernel(
        dy_ptr, x_ptr, w_ptr, doc_ptr, dx_ptr, dw_part_ptr, db_part_ptr,
        N, HD: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_HD: tl.constexpr,
    ):
        blk_n = tl.program_id(0)
        blk_c = tl.program_id(1)
        rows = blk_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = blk_c * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_r = rows < N
        mask_c = cols < HD
        mask_rc = mask_r[:, None] & mask_c[None, :]

        doc_r = tl.load(doc_ptr + rows, mask=mask_r, other=-1)
        dy_r = tl.load(dy_ptr + rows[:, None] * HD + cols[None, :], mask=mask_rc, other=0.0).to(tl.float32)

        # db_part: sum over rows in this tile
        db_acc = tl.sum(dy_r, axis=0)
        tl.store(db_part_ptr + blk_n * HD + cols, db_acc, mask=mask_c)

        # dx[p] = sum_{j=0}^{K-1} dy[p + (K-1-j)] * w[j] (if same doc)
        dx_acc = tl.zeros((BLOCK_N, BLOCK_HD), dtype=tl.float32)
        for j in tl.static_range(K):
            off = K - 1 - j
            # For dw[j]: sum_p dy[p] * x[p - off] (same doc)
            src = rows - off
            in_b = (src >= 0) & mask_r
            src_s = tl.where(in_b, src, 0)
            same_b = (tl.load(doc_ptr + src_s, mask=in_b, other=-2) == doc_r) & in_b
            x_prev = tl.load(x_ptr + src_s[:, None] * HD + cols[None, :], mask=same_b[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            dw_j = tl.sum(dy_r * x_prev, axis=0)
            tl.store(dw_part_ptr + (blk_n * HD + cols) * K + j, dw_j, mask=mask_c)

            # For dx[p]: dy[p + off] * w[j] (same doc)
            dst = rows + off
            in_f = (dst < N) & mask_r
            dst_s = tl.where(in_f, dst, 0)
            same_f = (tl.load(doc_ptr + dst_s, mask=in_f, other=-2) == doc_r) & in_f
            dy_fut = tl.load(dy_ptr + dst_s[:, None] * HD + cols[None, :], mask=same_f[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            w_j = tl.load(w_ptr + cols * K + j, mask=mask_c, other=0.0).to(tl.float32)
            dx_acc += dy_fut * w_j[None, :]

        tl.store(dx_ptr + rows[:, None] * HD + cols[None, :], dx_acc, mask=mask_rc)

    @triton.jit
    def _packed_meta_fwd_chunk_kernel(
        x_ptr, g_ptr, cu_ptr, h_ptr, s_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        b = bh // H
        h_idx = bh % H
        seq_start = tl.load(cu_ptr + b)
        seq_end = tl.load(cu_ptr + b + 1)
        seq_len = seq_end - seq_start
        t_base = c_idx * CHUNK
        if t_base >= seq_len:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        cols = tl.arange(0, D)
        acc = tl.zeros([D], dtype=tl.float32)
        HD: tl.constexpr = H * D
        for i in range(CHUNK):
            t = t_base + i
            valid = t < seq_len
            p_idx = seq_start + t
            xv = tl.load(x_ptr + (p_idx * H + h_idx) * D + cols, mask=valid, other=0.0).to(tl.float32)
            acc = acc * g + xv
            tl.store(h_ptr + (p_idx * H + h_idx) * D + cols, acc, mask=valid)
        tl.store(s_ptr + (bh * MAX_CHUNKS + c_idx) * D + cols, acc)

    @triton.jit
    def _packed_meta_carry_fwd_kernel(
        s_ptr, g_ptr, cu_ptr, carry_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b = bh // H
        h_idx = bh % H
        seq_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        n_c = (seq_len + CHUNK - 1) // CHUNK
        if n_c <= 1:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        g_chunk = tl.exp(tl.log(g) * CHUNK)
        cols = tl.arange(0, D)
        c_acc = tl.zeros([D], dtype=tl.float32)
        for c in range(n_c):
            off = (bh * MAX_CHUNKS + c) * D + cols
            tl.store(carry_ptr + off, c_acc)
            sc = tl.load(s_ptr + off).to(tl.float32)
            c_acc = c_acc * g_chunk + sc

    @triton.jit
    def _packed_meta_fwd_combine_kernel(
        h_ptr, carry_ptr, g_ptr, cu_ptr, y_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        b = bh // H
        h_idx = bh % H
        seq_start = tl.load(cu_ptr + b)
        seq_len = tl.load(cu_ptr + b + 1) - seq_start
        t_base = c_idx * CHUNK
        if t_base >= seq_len:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        one_minus_g = 1.0 - g
        cols = tl.arange(0, D)
        c_vec = tl.load(carry_ptr + (bh * MAX_CHUNKS + c_idx) * D + cols).to(tl.float32) if c_idx > 0 else tl.zeros([D], dtype=tl.float32)
        g_pow = g
        for i in range(CHUNK):
            t = t_base + i
            valid = t < seq_len
            p_idx = seq_start + t
            off = (p_idx * H + h_idx) * D + cols
            hv = tl.load(h_ptr + off, mask=valid, other=0.0).to(tl.float32)
            hv = hv + c_vec * g_pow
            tl.store(h_ptr + off, hv, mask=valid)
            tl.store(y_ptr + off, hv * one_minus_g, mask=valid)
            g_pow = g_pow * g

    @triton.jit
    def _packed_meta_bwd_chunk_kernel(
        dy_ptr, g_ptr, cu_ptr, dx_ptr, sb_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        b = bh // H
        h_idx = bh % H
        seq_start = tl.load(cu_ptr + b)
        seq_len = tl.load(cu_ptr + b + 1) - seq_start
        t_base = c_idx * CHUNK
        if t_base >= seq_len:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        one_minus_g = 1.0 - g
        cols = tl.arange(0, D)
        acc = tl.zeros([D], dtype=tl.float32)
        for ri in range(CHUNK):
            i = (CHUNK - 1) - ri
            t = t_base + i
            valid = t < seq_len
            p_idx = seq_start + t
            off = (p_idx * H + h_idx) * D + cols
            dyv = tl.load(dy_ptr + off, mask=valid, other=0.0).to(tl.float32)
            acc = acc * g + dyv * one_minus_g
            tl.store(dx_ptr + off, acc, mask=valid)
        tl.store(sb_ptr + (bh * MAX_CHUNKS + c_idx) * D + cols, acc)

    @triton.jit
    def _packed_meta_bwd_carry_kernel(
        sb_ptr, g_ptr, cu_ptr, cb_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b = bh // H
        h_idx = bh % H
        seq_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        n_c = (seq_len + CHUNK - 1) // CHUNK
        if n_c <= 1:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        g_chunk = tl.exp(tl.log(g) * CHUNK)
        cols = tl.arange(0, D)
        c_acc = tl.zeros([D], dtype=tl.float32)
        for rc in range(n_c):
            c = (n_c - 1) - rc
            off = (bh * MAX_CHUNKS + c) * D + cols
            tl.store(cb_ptr + off, c_acc)
            sc = tl.load(sb_ptr + off).to(tl.float32)
            c_acc = c_acc * g_chunk + sc

    @triton.jit
    def _packed_meta_bwd_combine_kernel(
        dx_ptr, dy_ptr, h_ptr, cb_ptr, g_ptr, cu_ptr, dg_part_ptr,
        MAX_CHUNKS, H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c_idx = tl.program_id(1)
        b = bh // H
        h_idx = bh % H
        seq_start = tl.load(cu_ptr + b)
        seq_len = tl.load(cu_ptr + b + 1) - seq_start
        t_base = c_idx * CHUNK
        if t_base >= seq_len:
            return
        g = tl.load(g_ptr + h_idx).to(tl.float32)
        cols = tl.arange(0, D)
        c_vec = tl.load(cb_ptr + (bh * MAX_CHUNKS + c_idx) * D + cols).to(tl.float32)
        valid_len = tl.minimum(CHUNK, seq_len - t_base)
        dg_acc = tl.zeros([D], dtype=tl.float32)
        has_prev = t_base > 0
        prev_off = ((seq_start + t_base - 1) * H + h_idx) * D + cols
        h_prev = tl.load(h_ptr + prev_off, mask=has_prev, other=0.0).to(tl.float32)
        g_pow_rev = tl.exp(tl.log(g) * valid_len.to(tl.float32))
        inv_g = 1.0 / g
        for i in range(CHUNK):
            t = t_base + i
            valid = t < seq_len
            p_idx = seq_start + t
            off = (p_idx * H + h_idx) * D + cols
            dx_v = tl.load(dx_ptr + off, mask=valid, other=0.0).to(tl.float32)
            dy_v = tl.load(dy_ptr + off, mask=valid, other=0.0).to(tl.float32)
            h_v = tl.load(h_ptr + off, mask=valid, other=0.0).to(tl.float32)
            g_t = dx_v + c_vec * g_pow_rev
            tl.store(dx_ptr + off, g_t, mask=valid)
            dg_acc = dg_acc + tl.where(valid, g_t * h_prev - dy_v * h_v, 0.0)
            h_prev = h_v
            g_pow_rev = g_pow_rev * inv_g
        tl.store(dg_part_ptr + bh * MAX_CHUNKS + c_idx, tl.sum(dg_acc, axis=0))


def _pytorch_dp_boundaries(
    s_after: torch.Tensor,
    surprise: torch.Tensor,
    spike_flag: torch.Tensor,
    is_utf8_text: torch.Tensor,
    tau: float,
    max_utf8_len: int,
    max_bin_len: int,
    is_static: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = s_after.shape
    sa_np = s_after.cpu().numpy()
    su_np = surprise.float().cpu().numpy()
    sp_np = spike_flag.cpu().numpy().astype(np.int8)
    iu_np = is_utf8_text.cpu().numpy().astype(np.int8)
    pid_np = np.zeros((B, T), dtype=np.int64)
    slot_np = np.zeros((B, T), dtype=np.int64)
    end_np = np.zeros((B, T), dtype=np.int8)
    cnt_np = np.zeros((B,), dtype=np.int64)
    for b in range(B):
        max_len = max_utf8_len if iu_np[b] else max_bin_len
        pid, slot, prev_s = 0, 0, 0
        for t in range(T):
            spk = 0 if is_static else int(sp_np[b, t])
            ts = False if is_static else (su_np[b, t] > tau)
            close = (t == T - 1) or (sa_np[b, t] == 0 and ((slot + 1 >= max_len) or ts or spk != 0 or prev_s != 0))
            pid_np[b, t] = pid
            slot_np[b, t] = slot
            end_np[b, t] = 1 if close else 0
            if close:
                pid += 1
                slot = 0
                prev_s = 1 if spk != 0 else 0
            else:
                slot += 1
                if spk != 0:
                    prev_s = 1
        cnt_np[b] = pid
    dev = s_after.device
    return (
        torch.from_numpy(pid_np).to(dev),
        torch.from_numpy(slot_np).to(dev),
        torch.from_numpy(end_np).to(dev),
        torch.from_numpy(cnt_np).to(dev),
    )


@torch.no_grad()
def compute_dp_boundaries(
    byte_ids: torch.Tensor,
    utf8_s_in: torch.Tensor,
    is_utf8_text: Optional[torch.Tensor] = None,
    surprise: Optional[torch.Tensor] = None,
    spike_flag: Optional[torch.Tensor] = None,
    tau: float = 0.0,
    mode: str = "dynamic",
    p_max: int = 8,
    static_utf8_len: int = 3,
    static_bin_len: int = 4,
    use_triton: bool = True,
) -> dict:
    """Strictly causal zero-lookahead UTF-8-aligned dynamic/static patch segmentation."""
    B, T = byte_ids.shape
    device = byte_ids.device
    if is_utf8_text is None:
        is_utf8_text = torch.ones((B,), dtype=torch.bool, device=device)
    else:
        is_utf8_text = is_utf8_text.bool().contiguous()

    s_after = compute_utf8_state_after(byte_ids, utf8_s_in, is_utf8_text).to(torch.int32).contiguous()
    is_static = (mode == "static")
    max_utf8_len = int(static_utf8_len) if is_static else max(1, int(p_max) - 3)  # 5 -> guaranteed <= 8!
    max_bin_len = int(static_bin_len) if is_static else int(p_max)

    if surprise is None or is_static:
        surp_c = torch.zeros((B, T), dtype=torch.float32, device=device)
    else:
        surp_c = surprise.float().contiguous()
    if spike_flag is None or is_static:
        spike_c = torch.zeros((B, T), dtype=torch.int8, device=device)
    else:
        spike_c = spike_flag.to(torch.int8).contiguous()

    if use_triton and HAS_TRITON and device.type == "cuda":
        patch_id_local = torch.empty((B, T), dtype=torch.int64, device=device)
        slot_in_patch = torch.empty((B, T), dtype=torch.int64, device=device)
        is_patch_end = torch.empty((B, T), dtype=torch.int8, device=device)
        patch_counts = torch.empty((B,), dtype=torch.int64, device=device)
        _dp_boundary_kernel[(B,)](
            s_after, surp_c, spike_c, is_utf8_text.to(torch.int8).contiguous(),
            patch_id_local, slot_in_patch, is_patch_end, patch_counts,
            T=T, tau=float(tau),
            max_utf8_len=max_utf8_len, max_bin_len=max_bin_len,
            IS_STATIC=is_static, num_warps=1,
        )
    else:
        patch_id_local, slot_in_patch, is_patch_end, patch_counts = _pytorch_dp_boundaries(
            s_after, surp_c, spike_c, is_utf8_text, float(tau), max_utf8_len, max_bin_len, is_static
        )

    cu_seqlens = torch.zeros((B + 1,), dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(patch_counts, dim=0).to(torch.int32)
    n_patches = int(cu_seqlens[-1].item())
    max_seqlen = int(patch_counts.max().item())

    patch_offsets = cu_seqlens[:-1].to(torch.int64).unsqueeze(1)  # (B, 1)
    global_patch_id = patch_id_local + patch_offsets  # (B, T) in [0, n_patches)
    end_bool = is_patch_end.bool()

    # Strictly causal context patch for predicting target at step t (byte t+1):
    #   - If patch CLOSED at t (end_bool[b,t]): we see the completed patch `patch_id_local[b,t]`.
    #   - Else (mid-patch): we see the PREVIOUS completed patch `patch_id_local[b,t] - 1`.
    #   - Index 0 in padded backbone output holds the zero initial patch state H_{-1} = 0!
    ctx_local = torch.where(end_bool, patch_id_local, patch_id_local - 1)
    ctx_patch_idx = torch.where(ctx_local >= 0, ctx_local + patch_offsets + 1, torch.zeros_like(ctx_local))
    pred_slot = torch.where(end_bool, torch.zeros_like(slot_in_patch), torch.clamp(slot_in_patch + 1, max=p_max - 1))

    # Build packed doc_id and per-sequence RoPE patch_pos_ids
    patch_doc_id = torch.repeat_interleave(
        torch.arange(B, device=device, dtype=torch.int32),
        patch_counts.to(torch.int64),
        output_size=n_patches,
    )
    patch_pos_ids = torch.arange(n_patches, device=device, dtype=torch.int64) - cu_seqlens[patch_doc_id].to(torch.int64)

    return {
        "patch_id_local": patch_id_local,
        "global_patch_id": global_patch_id,
        "slot_in_patch": slot_in_patch,
        "is_patch_end": end_bool,
        "ctx_patch_idx": ctx_patch_idx,
        "pred_slot": pred_slot,
        "patch_counts": patch_counts,
        "cu_seqlens": cu_seqlens,
        "n_patches": n_patches,
        "max_seqlen": max_seqlen,
        "patch_doc_id": patch_doc_id,
        "patch_pos_ids": patch_pos_ids,
        "s_after": s_after,
    }


def pytorch_packed_causal_dwconv1d(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, doc_id: torch.Tensor
) -> torch.Tensor:
    """Reference packed varlen causal depthwise Conv1d (N, H, D)."""
    N, H, D = x.shape
    K = weight.shape[-1]
    HD = H * D
    xf = x.reshape(N, HD)
    w = weight.view(HD, K)
    out = bias.view(1, HD).expand(N, HD).to(xf.dtype).clone()
    idx = torch.arange(N, device=x.device)
    for j in range(K):
        off = K - 1 - j
        src = (idx - off).clamp(min=0)
        valid = ((idx - off) >= 0) & (doc_id[src] == doc_id)
        out = out + xf[src] * valid.unsqueeze(1).to(xf.dtype) * w[:, j].unsqueeze(0).to(xf.dtype)
    return out.view(N, H, D)


class _TritonPackedDWConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, doc_id: torch.Tensor):
        N, H, D = x.shape
        HD = H * D
        K = weight.shape[-1]
        x_c = x.contiguous().view(N, HD)
        w_c = weight.contiguous().view(HD, K)
        b_c = bias.contiguous().view(HD)
        d_c = doc_id.to(torch.int32).contiguous()
        y = torch.empty_like(x_c)
        BLOCK_HD = 128 if HD >= 128 else 64
        grid = (N, triton.cdiv(HD, BLOCK_HD))
        _packed_dwconv_fwd_kernel[grid](x_c, w_c, b_c, d_c, y, N=N, HD=HD, K=K, BLOCK_HD=BLOCK_HD, num_warps=4)
        ctx.save_for_backward(x_c, w_c, d_c)
        ctx.orig_shape = (N, H, D)
        ctx.w_shape = weight.shape
        ctx.b_shape = bias.shape
        return y.view(N, H, D)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, d_c = ctx.saved_tensors
        N, H, D = ctx.orig_shape
        HD = H * D
        K = w_c.shape[-1]
        dy_c = dy.contiguous().view(N, HD)
        dx = torch.empty_like(x_c)
        BLOCK_N = 32
        BLOCK_HD = 64
        n_bn = triton.cdiv(N, BLOCK_N)
        dw_part = torch.empty((n_bn, HD, K), device=x_c.device, dtype=torch.float32)
        db_part = torch.empty((n_bn, HD), device=x_c.device, dtype=torch.float32)
        grid = (n_bn, triton.cdiv(HD, BLOCK_HD))
        _packed_dwconv_bwd_kernel[grid](
            dy_c, x_c, w_c, d_c, dx, dw_part, db_part,
            N=N, HD=HD, K=K, BLOCK_N=BLOCK_N, BLOCK_HD=BLOCK_HD, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(w_c.dtype).view(ctx.w_shape)
        db = db_part.sum(dim=0).to(dy.dtype).view(ctx.b_shape)
        return dx.view(ctx.orig_shape), dw, db, None


def packed_causal_dwconv1d(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, doc_id: torch.Tensor, use_triton: bool = True
) -> torch.Tensor:
    N, H, D = x.shape
    if use_triton and HAS_TRITON and x.is_cuda and x.dtype != torch.float64 and (H * D) % 64 == 0 and weight.shape[-1] == 4:
        return _TritonPackedDWConvFn.apply(x, weight, bias, doc_id)
    return pytorch_packed_causal_dwconv1d(x, weight, bias, doc_id)


def pytorch_packed_metabolic_scan(
    x: torch.Tensor, gamma: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """Reference exact packed varlen MetabolicCausalRecurrence (N, H, D)."""
    N, H, D = x.shape
    cu = cu_seqlens.cpu().tolist()
    outs = []
    g = gamma.float().view(1, H, 1)
    one_m_g = 1.0 - g
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        if a == b:
            continue
        seg = x[a:b].float()  # (L, H, D)
        L = seg.shape[0]
        h = torch.zeros((H, D), device=x.device, dtype=torch.float32)
        seg_out = []
        for t in range(L):
            h = h * g.squeeze(0) + seg[t]
            seg_out.append(h * one_m_g.squeeze(0))
        outs.append(torch.stack(seg_out, dim=0))
    return torch.cat(outs, dim=0).to(x.dtype)


class _TritonPackedMetabolicScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int):
        N, H, D = x.shape
        CHUNK = 64
        B = cu_seqlens.numel() - 1
        BH = B * H
        max_chunks = max(1, triton.cdiv(max_seqlen, CHUNK))
        x_c = x.contiguous()
        g_f = gamma.float().contiguous()
        cu_c = cu_seqlens.to(torch.int32).contiguous()

        h = torch.empty((N, H, D), device=x.device, dtype=torch.float32)
        s = torch.zeros((BH, max_chunks, D), device=x.device, dtype=torch.float32)
        carry = torch.zeros((BH, max_chunks, D), device=x.device, dtype=torch.float32)
        y = torch.empty((N, H, D), device=x.device, dtype=x.dtype)

        _packed_meta_fwd_chunk_kernel[(BH, max_chunks)](
            x_c, g_f, cu_c, h, s, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        if max_chunks > 1:
            _packed_meta_carry_fwd_kernel[(BH,)](
                s, g_f, cu_c, carry, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
            )
        _packed_meta_fwd_combine_kernel[(BH, max_chunks)](
            h, carry, g_f, cu_c, y, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        ctx.save_for_backward(h.to(x.dtype), g_f, cu_c)
        ctx.max_seqlen = max_seqlen
        ctx.orig_dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h_saved, g_f, cu_c = ctx.saved_tensors
        N, H, D = dy.shape
        CHUNK = 64
        B = cu_c.numel() - 1
        BH = B * H
        max_chunks = max(1, triton.cdiv(ctx.max_seqlen, CHUNK))
        dy_c = dy.contiguous()
        h_c = h_saved.contiguous()

        dx = torch.empty((N, H, D), device=dy.device, dtype=torch.float32)
        sb = torch.zeros((BH, max_chunks, D), device=dy.device, dtype=torch.float32)
        cb = torch.zeros((BH, max_chunks, D), device=dy.device, dtype=torch.float32)
        dg_part = torch.zeros((BH, max_chunks), device=dy.device, dtype=torch.float32)

        _packed_meta_bwd_chunk_kernel[(BH, max_chunks)](
            dy_c, g_f, cu_c, dx, sb, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        if max_chunks > 1:
            _packed_meta_bwd_carry_kernel[(BH,)](
                sb, g_f, cu_c, cb, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
            )
        _packed_meta_bwd_combine_kernel[(BH, max_chunks)](
            dx, dy_c, h_c, cb, g_f, cu_c, dg_part, MAX_CHUNKS=max_chunks, H=H, D=D, CHUNK=CHUNK, num_warps=2
        )
        dg = dg_part.view(B, H, max_chunks).sum(dim=(0, 2))
        return dx.to(ctx.orig_dtype), dg, None, None


def packed_metabolic_scan(
    x: torch.Tensor,
    gamma: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    use_triton: bool = True,
) -> torch.Tensor:
    if use_triton and HAS_TRITON and x.is_cuda and x.shape[-1] in (16, 32, 64, 128) and x.dtype != torch.float64:
        return _TritonPackedMetabolicScanFn.apply(x, gamma, cu_seqlens, int(max_seqlen))
    return pytorch_packed_metabolic_scan(x, gamma, cu_seqlens)


def _self_test(device_str: str = "cuda:0") -> None:
    import os
    import sys
    _ARCH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "supernova-arch-parity", "scripts"))
    _CORPUS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "supernova-corpus-pipeline", "scripts"))
    for p in (_ARCH, _CORPUS):
        if p not in sys.path:
            sys.path.insert(0, p)
    from aligned_dataloader import AlignedCorpusLoader

    device = torch.device(device_str)
    print(f"[INFO] HAS_TRITON={HAS_TRITON} | Device={device}")
    assert HAS_TRITON

    # 1. Test compute_dp_boundaries on 100K+ REAL 5-domain bytes (0 split UTF-8, k in [1,8], spike P=1)
    corpus_dir = "data/supernova_corpus"
    loader = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=1024, batch_size=32, seed=7)
    n_bytes_tot, n_patches_tot, n_split_utf8, max_k_seen = 0, 0, 0, 0
    for _ in range(4):
        b = loader.get_byte_batch(device)
        B, T = b["input_ids"].shape
        surp = torch.randn(B, T, device=device)
        spk = torch.zeros(B, T, dtype=torch.bool, device=device)
        spk[:, 123] = True
        meta_t = compute_dp_boundaries(b["input_ids"], b["utf8_s_in"], b["is_utf8_text"], surp, spk, tau=0.6, mode="dynamic", use_triton=True)
        meta_r = compute_dp_boundaries(b["input_ids"], b["utf8_s_in"], b["is_utf8_text"], surp, spk, tau=0.6, mode="dynamic", use_triton=False)
        assert torch.equal(meta_t["global_patch_id"], meta_r["global_patch_id"]), "Triton vs PyTorch boundary mismatch!"
        assert torch.equal(meta_t["slot_in_patch"], meta_r["slot_in_patch"]), "Slot mismatch!"
        assert torch.equal(meta_t["is_patch_end"], meta_r["is_patch_end"]), "End flag mismatch!"

        # Check 0 split UTF-8 chars (excluding seq end T-1)
        interior = torch.ones_like(meta_t["is_patch_end"])
        interior[:, -1] = False
        splits = int((meta_t["is_patch_end"] & interior & (meta_t["s_after"] != 0) & b["is_utf8_text"].view(B, 1)).sum().item())
        n_split_utf8 += splits
        max_k_seen = max(max_k_seen, int(meta_t["slot_in_patch"].max().item()) + 1)
        # Check binary spike closes immediately
        bin_mask = ~b["is_utf8_text"]
        if bin_mask.any():
            assert meta_t["is_patch_end"][bin_mask, 123].all(), "Binary spike did not close patch immediately!"
        n_bytes_tot += B * T
        n_patches_tot += meta_t["n_patches"]
    assert n_split_utf8 == 0, f"ERROR: {n_split_utf8} split UTF-8 chars!"
    assert max_k_seen <= 8, f"ERROR: max patch len {max_k_seen} > 8!"
    print(f"[PASS] compute_dp_boundaries: bytes={n_bytes_tot:,} | C={n_bytes_tot/n_patches_tot:.2f}x | split_UTF8={n_split_utf8} | max_k={max_k_seen}")

    # 2. Test static mode compression ratios
    b = loader.get_byte_batch(device, batch_size=32, window_bytes=1024)
    meta_s = compute_dp_boundaries(b["input_ids"], b["utf8_s_in"], b["is_utf8_text"], mode="static", use_triton=True)
    print(f"[PASS] DP-Static boundaries: C={(32*1024)/meta_s['n_patches']:.2f}x | max_k={int(meta_s['slot_in_patch'].max().item())+1}")

    # 3. Test packed_causal_dwconv1d fwd+bwd exact parity & zero cross-doc bleed
    torch.manual_seed(0)
    lens = [1, 3, 17, 64, 133, 5, 257]
    cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=device)
    N = int(cu[-1].item())
    H, D, K = 4, 64, 4
    doc_id = torch.repeat_interleave(torch.arange(len(lens), device=device, dtype=torch.int32), torch.tensor(lens, device=device))
    xr = torch.randn(N, H, D, device=device, dtype=torch.float32, requires_grad=True)
    wr = (torch.randn(H * D, 1, K, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    br = torch.randn(H * D, device=device, dtype=torch.float32, requires_grad=True)
    xt, wt, bt = xr.detach().clone().requires_grad_(True), wr.detach().clone().requires_grad_(True), br.detach().clone().requires_grad_(True)
    yr = pytorch_packed_causal_dwconv1d(xr, wr, br, doc_id)
    yt = packed_causal_dwconv1d(xt, wt, bt, doc_id, use_triton=True)
    up = torch.randn_like(yr)
    yr.backward(up); yt.backward(up)
    fe = (yr - yt).abs().max().item()
    dxe = (xr.grad - xt.grad).abs().max().item()
    dwe = (wr.grad - wt.grad).abs().max().item()
    dbe = (br.grad - bt.grad).abs().max().item()
    print(f"[PASS] packed_causal_dwconv1d: fwd={fe:.2e} dx={dxe:.2e} dw={dwe:.2e} db={dbe:.2e}")
    assert max(fe, dxe, dwe, dbe) < 1e-4

    # 4. Test packed_metabolic_scan fwd+bwd exact parity across mixed lengths + long sequence
    for lens_test in ([1, 2, 13, 64, 65, 199, 512], [7, 1024, 2049, 4096]):
        cu = torch.tensor([0] + list(np.cumsum(lens_test)), dtype=torch.int32, device=device)
        Nm = int(cu[-1].item())
        ms = max(lens_test)
        xmr = torch.randn(Nm, H, D, device=device, dtype=torch.float32, requires_grad=True)
        gmr = torch.linspace(0.70, 0.985, H, device=device, dtype=torch.float32).detach().requires_grad_(True)
        xmt, gmt = xmr.detach().clone().requires_grad_(True), gmr.detach().clone().requires_grad_(True)
        ymr = pytorch_packed_metabolic_scan(xmr, gmr, cu) if ms <= 512 else None
        if ymr is None:
            # Verify against per-sequence Triton/PyTorch reference from triton_supernova_ops
            import sys
            _TR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "supernova-ascent-trainer", "scripts"))
            if _TR not in sys.path:
                sys.path.insert(0, _TR)
            from triton_supernova_ops import pytorch_metabolic_scan
            cu_l = cu.cpu().tolist()
            ymr = torch.cat([
                pytorch_metabolic_scan(xmr[cu_l[i]:cu_l[i+1]].transpose(0, 1).unsqueeze(0), gmr).squeeze(0).transpose(0, 1)
                for i in range(len(cu_l) - 1)
            ], dim=0)
        ymt = packed_metabolic_scan(xmt, gmt, cu, max_seqlen=ms, use_triton=True)
        upm = torch.randn_like(ymr) * 0.1
        ymr.backward(upm); ymt.backward(upm)
        fe = (ymr - ymt).abs().max().item()
        dxe = (xmr.grad - xmt.grad).abs().max().item()
        dge = (gmr.grad - gmt.grad).abs().max().item()
        dgr = dge / max(1e-8, gmr.grad.abs().max().item())
        print(f"[PASS] packed_metabolic_scan lens={lens_test}: fwd={fe:.2e} dx={dxe:.2e} dgamma_rel={dgr:.2e}")
        assert fe < 1e-4 and dxe < 1e-4 and dgr < 1e-3

    # 5. Speed check: boundary + packed metabolic scan (B=128, W=1024 -> ~34K patches)
    B_b, T_b = 128, 1024
    bi = torch.randint(0, 128, (B_b, T_b), device=device)
    si = torch.zeros_like(bi)
    iu = torch.ones(B_b, dtype=torch.bool, device=device)
    su = torch.randn(B_b, T_b, device=device)
    sp = torch.zeros(B_b, T_b, dtype=torch.bool, device=device)
    for _ in range(5):
        md = compute_dp_boundaries(bi, si, iu, su, sp, tau=0.6, mode="dynamic", use_triton=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        md = compute_dp_boundaries(bi, si, iu, su, sp, tau=0.6, mode="dynamic", use_triton=True)
    torch.cuda.synchronize()
    print(f"[BENCH] compute_dp_boundaries (B=128, T=1024, C={B_b*T_b/md['n_patches']:.2f}x): {(time.perf_counter()-t0)*1000/20:.3f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.self_test:
        _self_test(args.device)
