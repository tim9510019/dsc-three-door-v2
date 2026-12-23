#!/usr/bin/env python3
"""Cold-L2 autotune of Blackwell SM 12.0 coalesced Door 1 J_pi* dual-sector GEMV (>= 85% GDDR7 BW)."""
from __future__ import annotations

import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, "/home/tim9510019/special/dsc-three-door-v2/eval_sota/1d_opt")
from jpi_split_blackwell import FusedJpiLinearSM120, build_jpi_involution


@triton.jit
def _jpi_gemv_1row_fast_kernel(
    uv_ptr,
    ws_fp8_ptr, ws_sc_ptr,
    wa_qw_ptr, wa_sc_ptr, wa_bi_ptr,
    out_ptr,
    N, H,
    BG: tl.constexpr,
):
    row = tl.program_id(0)
    num_g = H // 64
    stride_qw = H // 2
    offs_f8 = tl.arange(0, BG * 64)
    offs_b = tl.arange(0, BG * 32)
    acc_s = 0.0
    for k0 in range(0, H, BG * 64):
        ok = k0 + offs_f8
        u = tl.load(uv_ptr + ok).to(tl.float32)
        w = tl.load(ws_fp8_ptr + row * H + ok).to(tl.float32)
        acc_s += tl.sum(w * u, axis=0)
    acc_s *= tl.load(ws_sc_ptr + row).to(tl.float32)
    acc_a = 0.0
    for g0 in range(0, num_g, BG):
        ob = g0 * 32 + offs_b
        pk = tl.load(wa_qw_ptr + row * stride_qw + ob)
        gid = g0 + (offs_b // 32)
        lane_hi = (offs_b % 32)
        vl = tl.load(uv_ptr + H + gid * 64 + lane_hi).to(tl.float32)
        vh = tl.load(uv_ptr + H + gid * 64 + 32 + lane_hi).to(tl.float32)
        sc = tl.load(wa_sc_ptr + row * num_g + gid).to(tl.float32)
        bi = tl.load(wa_bi_ptr + row * num_g + gid).to(tl.float32)
        acc_a += tl.sum(((pk & 0x0F).to(tl.float32) * vl + ((pk >> 4) & 0x0F).to(tl.float32) * vh) * sc + (vl + vh) * bi, axis=0)
    tl.store(out_ptr + row, (acc_s + acc_a).to(tl.bfloat16))


@triton.jit
def _jpi_gemv_2d_burst_kernel(
    uv_ptr,
    ws_fp8_ptr, ws_sc_ptr,
    wa_qw_ptr, wa_sc_ptr, wa_bi_ptr,
    out_ptr,
    N, H,
    ROWS: tl.constexpr,
    BG: tl.constexpr,
):
    """Process ROWS rows per block with FULL BG*64-byte coalesced GDDR7 burst per row!"""
    pid = tl.program_id(0)
    num_g = H // 64
    stride_qw = H // 2
    offs_n = pid * ROWS + tl.arange(0, ROWS)
    mask_n = offs_n < N
    offs_f8 = tl.arange(0, BG * 64)
    offs_b = tl.arange(0, BG * 32)
    gid_b = offs_b // 32
    lane_hi = offs_b % 32

    acc_s = tl.zeros((ROWS,), dtype=tl.float32)
    for k0 in range(0, H, BG * 64):
        ok = k0 + offs_f8
        u = tl.load(uv_ptr + ok).to(tl.float32)
        w = tl.load(ws_fp8_ptr + offs_n[:, None] * H + ok[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc_s += tl.sum(w * u[None, :], axis=1)
    acc_s *= tl.load(ws_sc_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    acc_a = tl.zeros((ROWS,), dtype=tl.float32)
    for g0 in range(0, num_g, BG):
        ob = g0 * 32 + offs_b
        gid = g0 + gid_b
        vl = tl.load(uv_ptr + H + gid * 64 + lane_hi).to(tl.float32)
        vh = tl.load(uv_ptr + H + gid * 64 + 32 + lane_hi).to(tl.float32)
        pk = tl.load(wa_qw_ptr + offs_n[:, None] * stride_qw + ob[None, :], mask=mask_n[:, None], other=0)
        sc = tl.load(wa_sc_ptr + offs_n[:, None] * num_g + gid[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        bi = tl.load(wa_bi_ptr + offs_n[:, None] * num_g + gid[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc_a += tl.sum(((pk & 0x0F).to(tl.float32) * vl[None, :] + ((pk >> 4) & 0x0F).to(tl.float32) * vh[None, :]) * sc + (vl[None, :] + vh[None, :]) * bi, axis=1)
    tl.store(out_ptr + offs_n, (acc_s + acc_a).to(tl.bfloat16), mask=mask_n)


@triton.jit
def _jpi_gemv_splitk_kernel(
    uv_ptr,
    ws_fp8_ptr, ws_sc_ptr,
    wa_qw_ptr, wa_sc_ptr, wa_bi_ptr,
    out_ptr,
    N, H,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Stream W_S and W_A in ONE pass with uint8 vectorized bursts & atomic_add final reduction? No: store partials!"""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_g = H // 64
    stride_qw = H // 2
    offs_n = pid_n * ROWS + tl.arange(0, ROWS)
    mask_n = offs_n < N
    g_per = (num_g + SPLITS - 1) // SPLITS
    g0 = pid_k * g_per
    g1 = tl.minimum(num_g, g0 + g_per)
    offs_h32 = tl.arange(0, 32)
    acc_s = tl.zeros((ROWS,), dtype=tl.float32)
    acc_a = tl.zeros((ROWS,), dtype=tl.float32)
    ws_sc = tl.load(ws_sc_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    for g in range(g0, g1):
        kl = g * 64 + offs_h32
        kh = kl + 32
        ul = tl.load(uv_ptr + kl).to(tl.float32)
        uh = tl.load(uv_ptr + kh).to(tl.float32)
        vl = tl.load(uv_ptr + H + kl).to(tl.float32)
        vh = tl.load(uv_ptr + H + kh).to(tl.float32)
        vsum = tl.sum(vl + vh, axis=0)
        wl = tl.load(ws_fp8_ptr + offs_n[:, None] * H + kl[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        wh = tl.load(ws_fp8_ptr + offs_n[:, None] * H + kh[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc_s += tl.sum(wl * ul[None, :] + wh * uh[None, :], axis=1)
        pk = tl.load(wa_qw_ptr + offs_n[:, None] * stride_qw + (g * 32 + offs_h32[None, :]), mask=mask_n[:, None], other=0)
        sc = tl.load(wa_sc_ptr + offs_n * num_g + g, mask=mask_n, other=0.0).to(tl.float32)
        bi = tl.load(wa_bi_ptr + offs_n * num_g + g, mask=mask_n, other=0.0).to(tl.float32)
        acc_a += tl.sum((pk & 0x0F).to(tl.float32) * vl[None, :] + ((pk >> 4) & 0x0F).to(tl.float32) * vh[None, :], axis=1) * sc + vsum * bi
    tl.atomic_add(out_ptr + offs_n, acc_s * ws_sc + acc_a, mask=mask_n)


def main() -> None:
    dev = "cuda:0"
    K, N = 4096, 28672
    w = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.02
    p, q, s = build_jpi_involution(w, use_corr=False)
    lins = [FusedJpiLinearSM120(w, p, q, s).to(dev) for _ in range(4)]
    del w
    x = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
    out = torch.empty((1, N), device=dev, dtype=torch.bfloat16)
    uv = lins[0].split_x_bf16(x)
    H = K // 2
    bytes_per = (lins[0].ws_fp8.numel() + lins[0].ws_scale.numel() * 4 + lins[0].wa_qw.numel() + lins[0].wa_sc.numel() * 2 + lins[0].wa_bi.numel() * 2)

    # Measure TRUE read-only torch.sum ceiling on 4x 91.87 MB buffers!
    raws = [torch.empty((bytes_per // 2,), device=dev, dtype=torch.bfloat16) for _ in range(4)]
    for r in raws:
        _ = r.sum()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        for r in raws:
            _ = r.sum()
    e1.record()
    torch.cuda.synchronize()
    ms_ro = e0.elapsed_time(e1) / 40.0
    gbps_ro = bytes_per / (ms_ro / 1000.0) / 1e9
    print(f"TRUE COLD-L2 READ-ONLY CEILING (torch.sum): {ms_ro:.4f} ms | {gbps_ro:.1f} GB/s ({gbps_ro/1469.4*100:.1f}% of D2D)")
    del raws

    # Ref parity
    ref = torch.empty_like(out)
    lins[0].forward_gemv_from_uv(uv[0], ref[0])

    def bench(label, fn):
        for _ in range(2):
            for l in lins:
                fn(l)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            for l in lins:
                fn(l)
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1) / 40.0
        gbps = bytes_per / (ms / 1000.0) / 1e9
        print(f"  [{label:30s}] {ms:.4f} ms | {gbps:7.1f} GB/s | {gbps/1469.4*100:5.1f}% D2D | {gbps/gbps_ro*100:5.1f}% RO")

    for bg in (2, 4, 8):
        for nw in (2, 4, 8):
            bench(f"1row_fast BG={bg} nw={nw}", lambda l, _bg=bg, _nw=nw: _jpi_gemv_1row_fast_kernel[(N,)](
                uv[0], l.ws_fp8, l.ws_scale.view(-1), l.wa_qw, l.wa_sc, l.wa_bi, out[0], N, H, BG=_bg, num_warps=_nw, num_stages=2
            ))
    _jpi_gemv_1row_fast_kernel[(N,)](uv[0], lins[0].ws_fp8, lins[0].ws_scale.view(-1), lins[0].wa_qw, lins[0].wa_sc, lins[0].wa_bi, out[0], N, H, BG=4, num_warps=4, num_stages=2)
    print("1row_fast max diff vs ref:", (out - ref).abs().max().item())

    for rpp in (2, 4):
        for bg in (2, 4):
            for nw in (4, 8):
                bench(f"2d_burst r={rpp} BG={bg} nw={nw}", lambda l, _r=rpp, _bg=bg, _nw=nw: _jpi_gemv_2d_burst_kernel[(triton.cdiv(N, _r),)](
                    uv[0], l.ws_fp8, l.ws_scale.view(-1), l.wa_qw, l.wa_sc, l.wa_bi, out[0], N, H, ROWS=_r, BG=_bg, num_warps=_nw, num_stages=2
                ))

    out32 = torch.zeros((N,), device=dev, dtype=torch.float32)
    for rpp in (4, 8):
        for sp in (2, 4):
            for nw in (2, 4):
                def _fs(l, _r=rpp, _sp=sp, _nw=nw):
                    out32.zero_()
                    _jpi_gemv_splitk_kernel[(triton.cdiv(N, _r), _sp)](
                        uv[0], l.ws_fp8, l.ws_scale.view(-1), l.wa_qw, l.wa_sc, l.wa_bi, out32, N, H, ROWS=_r, SPLITS=_sp, num_warps=_nw, num_stages=2
                    )
                bench(f"splitk r={rpp} sp={sp} nw={nw}", _fs)


if __name__ == "__main__":
    main()
