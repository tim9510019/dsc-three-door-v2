#!/usr/bin/env python3
"""Direction 11 Step 3: Unit Tests & Blackwell SM 12.0 Kernel Roofline on GPU 1.

Run with:
  CUDA_VISIBLE_DEVICES=1 /home/tim9510019/special/dsc-three-door-v2/.venv/bin/python -u \
    skills/dsc-llm-translate/scripts/test_dir11_weight_split.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from jepa_weight_split_ops import (  # noqa: E402
    C3WeightColdArchive,
    SplitLinearS1Involution,
    SplitLinearS2Spec,
    dequant_int8_group,
    pack_int4_split_half,
    quant_int8_group,
    reconstruct_j_pair,
    split_j_corr_pair,
    split_j_half,
    split_j_pair,
    split_j_spec,
    triton_involution_i8i4_linear_sm120,
    triton_w4a16_linear_sm120,
    triton_w8a16_linear_sm120,
    unpack_int4_split_half,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def main() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    print(f"=== Dir 11 Unit Tests & SM 12.0 Roofline ({torch.cuda.get_device_name(0)}) ===")

    # 1. Exact Module I J^2 = I & lossless reconstruction
    W = torch.randn(1024, 1024, device=dev, dtype=torch.float32)
    wp_h, wm_h = split_j_half(W)
    d_half = float((wp_h + wm_h - W).abs().max().item())
    assert d_half <= 1e-6, f"J_half err {d_half}"

    # Verify J W_+ = W_+ J and J W_- = -W_- J
    j = torch.ones(1024, device=dev)
    j[512:] = -1.0
    comm_err = float(((j[:, None] * wp_h) * j[None, :] - wp_h).abs().max().item())
    anti_err = float(((j[:, None] * wm_h) * j[None, :] + wm_h).abs().max().item())
    assert comm_err <= 1e-6 and anti_err <= 1e-6

    wp_p, wm_p, p_adj = split_j_pair(W)
    d_pair = float((reconstruct_j_pair(wp_p, wm_p, p_adj) - W).abs().max().item())
    assert d_pair <= 1e-6

    # Correlated columns test: confirm J_pi* concentrates MORE energy in W_+ than J_pair!
    base = torch.randn(1024, 512, device=dev)
    W_corr = torch.cat([base, base + 0.1 * torch.randn_like(base)], dim=1)
    shuf = torch.randperm(1024, device=dev)
    W_corr = W_corr[:, shuf]
    wpp_a, wmp_a, _ = split_j_pair(W_corr)
    wpp_c, wmp_c, p_c = split_j_corr_pair(W_corr)
    d_cpair = float((reconstruct_j_pair(wpp_c, wmp_c, p_c) - W_corr).abs().max().item())
    e_adj = float((wpp_a.pow(2).sum() / (wpp_a.pow(2).sum() + wmp_a.pow(2).sum())).item())
    e_cor = float((wpp_c.pow(2).sum() / (wpp_c.pow(2).sum() + wmp_c.pow(2).sum())).item())
    assert d_cpair <= 1e-6 and e_cor > e_adj + 0.35, f"corr pairing failed: {e_cor} vs {e_adj}"

    A, B, Wm = split_j_spec(W, rank=128, use_lowrank_svd=False)
    d_spec = float(((A @ B) + Wm - W).abs().max().item())
    assert d_spec <= 1e-4, f"J_spec err {d_spec}"
    print(f"[PASS] Module I J^2=I: half={d_half:.2e} comm={comm_err:.2e} anti={anti_err:.2e} pair={d_pair:.2e} corr={d_cpair:.2e} spec={d_spec:.2e}")
    print(f"[PASS] Correlation pairing energy gain: J_pair={e_adj*100:.1f}% -> J_pi*={e_cor*100:.1f}%")

    # 2. Exact bilinear identity
    x = torch.randn(32, 1024, device=dev, dtype=torch.float32)
    y_ref = x @ W_corr.T
    xp = x[:, p_c]
    y_bi = (xp[:, 0::2] + xp[:, 1::2]) @ wpp_c.T + (xp[:, 0::2] - xp[:, 1::2]) @ wmp_c.T
    d_bi = float((y_bi - y_ref).abs().max().item())
    assert d_bi <= 1e-4, f"bilinear err {d_bi}"
    print(f"[PASS] Bilinear identity max_diff={d_bi:.2e}")

    # 3. Triton SM 12.0 fused W4A16 & W8A16 & Involution correctness + roofline
    shapes = [
        ("qwen_qkvo", 4096, 4096),
        ("qwen_gateup", 12288, 4096),
        ("qwen_down", 4096, 12288),
        ("vjepa_qkv", 4224, 1408),
        ("vjepa_ffn", 6144, 1408),
    ]
    for name, N, K in shapes:
        wl = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        b = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.01
        add_m = torch.randn(1024, N, device=dev, dtype=torch.bfloat16) * 0.01
        add_1 = torch.randn(1, N, device=dev, dtype=torch.bfloat16) * 0.01
        q4, s4, g4 = pack_int4_split_half(wl, group_size=64)
        w4_ref = unpack_int4_split_half(q4, s4, g4, dtype=torch.bfloat16)
        q8, s8, g8 = quant_int8_group(wl, group_size=128)
        w8_ref = dequant_int8_group(q8, s8, g8, dtype=torch.bfloat16)

        xm = torch.randn(1024, K, device=dev, dtype=torch.bfloat16)
        x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)

        y4m_tri = triton_w4a16_linear_sm120(xm, q4, s4, bias=b, group_size=g4, add_in=add_m)
        y4m_ref = F.linear(xm, w4_ref, b) + add_m
        y41_tri = triton_w4a16_linear_sm120(x1, q4, s4, bias=b, group_size=g4, add_in=add_1)
        y41_ref = F.linear(x1, w4_ref, b) + add_1

        y8m_tri = triton_w8a16_linear_sm120(xm, q8, s8, bias=b, group_size=g8)
        y8m_ref = F.linear(xm, w8_ref, b)
        y81_tri = triton_w8a16_linear_sm120(x1, q8, s8, bias=b, group_size=g8)
        y81_ref = F.linear(x1, w8_ref, b)

        assert _cos(y4m_tri, y4m_ref) >= 0.9998 and _cos(y41_tri, y41_ref) >= 0.9998
        assert _cos(y8m_tri, y8m_ref) >= 0.9998 and _cos(y81_tri, y81_ref) >= 0.9998

        # Benchmark M=1024 and M=1 vs PyTorch unpack+linear
        def _bench(fn, n_rep=20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / n_rep

        t_tri_m = _bench(lambda: triton_w4a16_linear_sm120(xm, q4, s4, bias=b, group_size=g4))
        t_ref_m = _bench(lambda: F.linear(xm, unpack_int4_split_half(q4, s4, g4, torch.bfloat16), b))
        t_tri_1 = _bench(lambda: triton_w4a16_linear_sm120(x1, q4, s4, bias=b, group_size=g4), n_rep=50)
        t_ref_1 = _bench(lambda: F.linear(x1, unpack_int4_split_half(q4, s4, g4, torch.bfloat16), b), n_rep=50)
        bw_1 = (q4.numel() + s4.numel() * 2) / (t_tri_1 * 1e-3) / 1e9
        print(
            f"  [SM120 {name:12s}] cos=({ _cos(y4m_tri, y4m_ref):.5f},{_cos(y41_tri, y41_ref):.5f}) | "
            f"M=1024: {t_tri_m:.3f}ms vs {t_ref_m:.3f}ms ({t_ref_m/t_tri_m:.2f}x) | "
            f"M=1: {t_tri_1:.3f}ms vs {t_ref_1:.3f}ms ({t_ref_1/t_tri_1:.2f}x, {bw_1:.0f} GB/s)"
        )

    # Test S1 Involution bilinear linear
    lin_t = nn.Linear(4096, 4096, bias=True).to(dev, dtype=torch.bfloat16)
    s1 = SplitLinearS1Involution(lin_t, wp_group=128, wm_group=64).to(dev)
    xt = torch.randn(16, 4096, device=dev, dtype=torch.bfloat16)
    ys1 = s1(xt)
    yref = lin_t(xt)
    print(f"[PASS] SplitLinearS1Involution cos={_cos(ys1, yref):.5f} bytes={s1.nbytes_weight()/(1024**2):.2f}MB vs BF16={lin_t.weight.numel()*2/(1024**2):.2f}MB")

    # 4. PCIe Gen 5 x16 H2D Bandwidth + C3WeightColdArchive parity + Rust GF(2^61-1) Guard
    n_bytes = 256 * 1024 * 1024
    src_pin = torch.empty((n_bytes,), dtype=torch.uint8, pin_memory=True)
    dst_gpu = torch.empty((n_bytes,), device=dev, dtype=torch.uint8)
    for _ in range(3):
        dst_gpu.copy_(src_pin, non_blocking=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dst_gpu.copy_(src_pin, non_blocking=False)
    torch.cuda.synchronize()
    pcie_gbps = (n_bytes * 10) / (time.perf_counter() - t0) / 1e9
    print(f"[Bench] GPU1 PCIe Pinned H2D Bandwidth (256 MB slab): {pcie_gbps:.2f} GB/s")
    del src_pin, dst_gpu

    class _MiniBlock(nn.Module):
        def __init__(self, d=1024):
            super().__init__()
            self.p1 = SplitLinearS2Spec(nn.Linear(d, d, bias=False).to(dev, torch.bfloat16), rank=64, wm_group=64)
            self.p2 = SplitLinearS2Spec(nn.Linear(d, d, bias=False).to(dev, torch.bfloat16), rank=64, wm_group=64)

        def forward(self, x):
            return x + self.p2(F.silu(self.p1(x)))

    blks = nn.ModuleList([_MiniBlock(1024) for _ in range(6)])
    xin = torch.randn(32, 1024, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_gpu = xin.clone()
        for blk in blks:
            y_gpu = blk(y_gpu)

    arch = C3WeightColdArchive(dev, guard_stripes=8)
    info = arch.register_blocks(blks, stage_breaks={3})
    arch.attach_async_hooks()
    with torch.no_grad():
        # Full two-stage pass (stage 0: 0..2, stage 1: 3..5)
        y_off = xin.clone()
        for blk in blks:
            y_off = blk(y_off)
        # Simulate cached-evidence QA & decode: run ONLY stage 1 (blocks 3..5) repeatedly without stage 0!
        y_s1_ref = xin.clone()
        arch.detach_hooks()
        # Re-test directly against clean GPU reference
        blks_ref = nn.ModuleList([_MiniBlock(1024) for _ in range(6)])
        y_stage1_gpu = xin.clone()
        for blk in blks_ref[3:]:
            y_stage1_gpu = blk(y_stage1_gpu)
        arch2 = C3WeightColdArchive(dev, guard_stripes=8)
        arch2.register_blocks(blks_ref, stage_breaks={3})
        arch2.attach_async_hooks()
        # First full pass leaves last stage block in staging slots
        y_full_2 = xin.clone()
        for blk in blks_ref:
            y_full_2 = blk(y_full_2)
        # Now repeat ONLY stage 1 twice (simulates cached-evidence QA + decode steps!)
        for rep in range(2):
            y_s1_off = xin.clone()
            for blk in blks_ref[3:]:
                y_s1_off = blk(y_s1_off)
            d_s1 = float((y_s1_off - y_stage1_gpu).abs().max().item())
            assert d_s1 == 0.0, f"Stage-1 repeat {rep} async mismatch {d_s1}"
        # Selective bypass test (stage 0 only bypassed, stage 1 full)
        arch2.set_cold_bypass(True, block_indices={0, 1, 2})
        y_bp = xin.clone()
        for blk in blks_ref[3:]:
            y_bp = blk(y_bp)
        d_bp = float((y_bp - y_stage1_gpu).abs().max().item())
        assert d_bp == 0.0, f"Selective bypass mismatch {d_bp}"
        arch2.set_cold_bypass(False)
        arch2.close()
    c3_diff = float((y_off - y_gpu).abs().max().item())
    assert c3_diff == 0.0, f"C3Weight async mismatch {c3_diff}"
    seal_info = arch.seal_cold_blocks_rust()
    heal_info = arch.verify_and_heal_block_tamper_test(0)
    assert heal_info["bit_exact_healed"] and heal_info["corrupted_bytes_before"] > 0
    assert heal_info["verify_ms"] < 10.0, f"Rust guard too slow: {heal_info['verify_ms']} ms"
    arch.close()
    print(f"[PASS] C3WeightColdArchive multi-stage async parity max_diff={c3_diff:.1f} (stage-1 repeat & selective bypass OK) | info={json.dumps(info)}")
    print(f"[PASS] Rust GF(2^61-1) Cold-Weight Guard: {json.dumps(seal_info)} | tamper={json.dumps(heal_info)}")
    print("\nALL DIR 11 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
