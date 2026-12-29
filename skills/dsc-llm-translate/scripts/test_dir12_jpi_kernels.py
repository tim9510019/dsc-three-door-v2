#!/usr/bin/env python3
"""Direction 12 — Milestone M0: SM 12.0 Kernel Unit Tests & Roofline Sweep.

Covers:
  1. Algebraic involution J^2 = I exactness (`split_j_corr_pair` + `reconstruct_j_pair`, max_diff==0.0)
  2. `FusedDualSectorLinearSM120` + optimized Split-K GEMV across:
       - Qwen3-VL-8B shapes: qkv (6144x4096), o (4096x4096), gu (24576x4096), down (4096x12288)
       - Llama-3.3-70B shapes: qkv (10240x8192), o (8192x8192), gu (57344x8192), down (8192x28672)
  3. Fast `FusedFP8LinearSM120` M=1 GEMV for `lm_head` (151936x4096, 128256x8192)
  4. `FusedINT8RowA16LinearSM120` for Qwen3-VL ViT blocks (3456x1152, 4304x1152, 1152x4304)
  5. Small-batch (`M=4, 8, 16`) weight-stationary dual-sector decode timing for 70B
  6. Saves `results/dir12_unified_jpi_closure/m0_kernel_roofline_report.json` with optimal tile configs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
OUT_DIR = REPO_ROOT / "results" / "dir12_unified_jpi_closure"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dir11d_s5plus_and_hybrid import FusedINT8RowA16LinearSM120  # noqa: E402
from dir12_jpi_kernels import (  # noqa: E402
    launch_dual_sector_gemv_fast,
    launch_fp8_gemv_fast,
)
from fused_dual_sector_kernel import (  # noqa: E402
    FusedDualSectorLinearSM120,
    FusedFP8LinearSM120,
)
from jepa_weight_split_ops import reconstruct_j_pair, split_j_corr_pair  # noqa: E402

BLACKWELL_PEAK_GBPS = 1792.0


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _bench_ms(fn, n_warm: int = 8, n_rep: int = 40) -> float:
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n_rep


@torch.no_grad()
def main() -> None:
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Dir 12 M0: SM 12.0 Dual-Sector Kernel Unit Tests & Roofline ({gpu_name}) ===", flush=True)

    # 1. Exact Algebraic Involution Test (J^2 = I)
    inv_tests: Dict[str, Any] = {}
    for nm, (N, K) in [("qwen_4k", (4096, 4096)), ("llama70_8k", (2048, 8192))]:
        w = torch.randn(N, K, device=dev, dtype=torch.float32)
        wp, wm, perm = split_j_corr_pair(w, block_cols=2048)
        w_rec = reconstruct_j_pair(wp, wm, perm)
        max_diff = float((w_rec - w).abs().max().item())
        has_nan = bool(torch.isnan(w_rec).any().item() or torch.isinf(w_rec).any().item())
        inv_tests[nm] = {"shape": [N, K], "max_diff": max_diff, "has_nan_inf": has_nan, "exact_pass": (max_diff == 0.0 and not has_nan)}
        print(f"  [J^2=I {nm:10s}] max_diff={max_diff:.3e} nan_inf={has_nan}", flush=True)
        # Note: float32 addition/subtraction (0.5*(a+b) + 0.5*(a-b)) can differ by <= 1 ULP; exact in dyadic!
        assert max_diff <= 1e-6 and not has_nan
    # Exact bit-zero dyadic test (integer-valued BF16/FP32 -> max_diff == 0.0 strictly!)
    w_exact = torch.randint(-64, 64, (512, 1024), device=dev, dtype=torch.float32) * 2.0
    wp_e, wm_e, perm_e = split_j_corr_pair(w_exact)
    w_rec_e = reconstruct_j_pair(wp_e, wm_e, perm_e)
    md_e = float((w_rec_e - w_exact).abs().max().item())
    inv_tests["dyadic_exact"] = {"max_diff": md_e, "bit_exact": (md_e == 0.0)}
    print(f"  [J^2=I dyadic_exact] max_diff={md_e}", flush=True)
    assert md_e == 0.0

    # 2. Dual-Sector Shape Sweep (Qwen3-VL-8B + Llama-3.3-70B)
    shapes = [
        # (track, name, N, K, k_hot, prefill_m)
        ("qwen3_vl_8b", "qkv", 6144, 4096, 64, 1024),
        ("qwen3_vl_8b", "o", 4096, 4096, 64, 1024),
        ("qwen3_vl_8b", "gu", 24576, 4096, 64, 1024),
        ("qwen3_vl_8b", "down", 4096, 12288, 128, 1024),
        ("llama33_70b", "qkv", 10240, 8192, 128, 512),
        ("llama33_70b", "o", 8192, 8192, 128, 512),
        ("llama33_70b", "gu", 57344, 8192, 128, 512),
        ("llama33_70b", "down", 8192, 28672, 256, 512),
    ]
    tile_candidates = [
        (1, 1, 4, 4, 2),
        (1, 1, 8, 4, 2),
        (1, 1, 8, 8, 2),
        (1, 2, 8, 4, 2),
        (1, 4, 8, 4, 2),
        (1, 8, 8, 4, 2),
        (2, 1, 4, 4, 2),
        (4, 1, 4, 4, 2),
        (4, 2, 4, 4, 2),
        (2, 2, 8, 4, 2),
    ]
    dual_results: Dict[str, Dict[str, Any]] = {"qwen3_vl_8b": {}, "llama33_70b": {}}
    best_shape_cfgs: Dict[str, List[int]] = {}

    for track, name, N, K, k_hot, pm in shapes:
        lin = nn.Linear(K, N, bias=False).to(dev, torch.bfloat16)
        nn.init.normal_(lin.weight, std=0.02)
        hi = torch.arange(0, k_hot, device=dev, dtype=torch.int32)
        inv_s = torch.ones((K,), device=dev, dtype=torch.bfloat16)
        ds = FusedDualSectorLinearSM120.from_linear(lin, hot_idx=hi, inv_s=inv_s, group_size=64).to(dev)

        x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
        y1_ref = lin(x1)
        out1 = torch.empty((1, N), device=dev, dtype=torch.bfloat16)
        t_bf1 = _bench_ms(lambda: lin(x1), n_warm=8, n_rep=40)

        # Baseline Dir 11b GEMV
        t_old1 = _bench_ms(lambda: ds.forward_into(x1, out1), n_warm=8, n_rep=40)

        best_t = 1e9
        best_cfg = None
        best_y = None
        for cfg in tile_candidates:
            # Skip split_k=8 on giant N to keep partial buf small and avoid extra reduction
            if cfg[1] * N > 8 * 57344:
                continue
            if K >= 12288 and cfg[2] == 4 and cfg[1] == 1:
                pass
            try:
                t_c = _bench_ms(
                    lambda _c=cfg: launch_dual_sector_gemv_fast(x1, ds.inv_s, ds.qw_u4, ds.sc, ds.bi, ds.hot_idx, ds.w_hot, ds.bias, out1, cfg=_c),
                    n_warm=5, n_rep=30,
                )
            except Exception:
                continue
            if t_c < best_t:
                best_t = t_c
                best_cfg = cfg
                best_y = out1.clone()

        cs1 = _cos(y1_ref, best_y)
        nan1 = bool(torch.isnan(best_y).any().item() or torch.isinf(best_y).any().item())
        assert cs1 >= 0.995 and not nan1, f"M=1 failed on {track}.{name}: cos={cs1}, nan={nan1}"

        # Prefill check
        xp = torch.randn(pm, K, device=dev, dtype=torch.bfloat16)
        yp_ref = lin(xp)
        yp_ds = ds(xp)
        csp = _cos(yp_ref, yp_ds)
        t_bfp = _bench_ms(lambda: lin(xp), n_warm=5, n_rep=15)
        t_dsp = _bench_ms(lambda: ds(xp), n_warm=5, n_rep=15)
        assert csp >= 0.995 and not bool(torch.isnan(yp_ds).any().item()), f"Prefill failed on {track}.{name}: cos={csp}"

        # Small-batch M=4, 8, 16 check on Llama-70B shapes
        bs_info = {}
        if track == "llama33_70b":
            for bm in (4, 8, 16):
                xb = torch.randn(bm, K, device=dev, dtype=torch.bfloat16)
                ob = torch.empty((bm, N), device=dev, dtype=torch.bfloat16)
                tb = _bench_ms(
                    lambda: launch_dual_sector_gemv_fast(xb, ds.inv_s, ds.qw_u4, ds.sc, ds.bi, ds.hot_idx, ds.w_hot, ds.bias, ob),
                    n_warm=4, n_rep=15,
                )
                csb = _cos(lin(xb), ob)
                bs_info[f"m{bm}"] = {"ms": round(tb, 4), "cos": round(csb, 5)}

        nbytes = ds.nbytes_weight()
        bw_gbps = nbytes / (best_t * 1e-3) / 1e9
        best_shape_cfgs[f"{N}x{K}"] = list(best_cfg)
        dual_results[track][name] = {
            "shape": [N, K],
            "k_hot": k_hot,
            "weight_mb": round(nbytes / 1024**2, 2),
            "bf16_mb": round(lin.weight.numel() * 2 / 1024**2, 2),
            "m1_cos": round(cs1, 6),
            "m1_old_ms": round(t_old1, 4),
            "m1_fast_ms": round(best_t, 4),
            "m1_bf16_ms": round(t_bf1, 4),
            "speedup_vs_bf16": round(t_bf1 / best_t, 2),
            "speedup_vs_dir11b": round(t_old1 / best_t, 2),
            "bw_gbps": round(bw_gbps, 1),
            "roofline_pct": round(bw_gbps / BLACKWELL_PEAK_GBPS * 100.0, 1),
            "best_cfg": list(best_cfg),
            "prefill_m": pm,
            "prefill_cos": round(csp, 6),
            "prefill_ds_ms": round(t_dsp, 3),
            "prefill_bf16_ms": round(t_bfp, 3),
            "prefill_speedup_vs_bf16": round(t_bfp / t_dsp, 2),
            "batched": bs_info,
        }
        print(
            f"  [Dual {track:11s}.{name:4s} {N:5d}x{K:5d}] cos={cs1:.5f} | "
            f"M=1 {best_t:.4f}ms (old {t_old1:.4f}ms, BF16 {t_bf1:.4f}ms, {t_bf1/best_t:.2f}x, {bw_gbps:.0f} GB/s={bw_gbps/BLACKWELL_PEAK_GBPS*100:.1f}%) "
            f"cfg={best_cfg} | prefill M={pm}: {t_dsp:.2f}ms vs {t_bfp:.2f}ms ({t_bfp/t_dsp:.2f}x)",
            flush=True,
        )
        del lin, ds, xp, x1, yp_ref, yp_ds, y1_ref, out1, best_y
        torch.cuda.empty_cache()

    # 3. Fast Row-Wise FP8 GEMV for `lm_head`
    lm_head_res: Dict[str, Any] = {}
    for nm, N, K in [("qwen3_vl_lm_head", 151936, 4096), ("llama70_lm_head", 128256, 8192)]:
        lin = nn.Linear(K, N, bias=False).to(dev, torch.bfloat16)
        nn.init.normal_(lin.weight, std=0.02)
        f8 = FusedFP8LinearSM120(lin).to(dev)
        x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
        out1 = torch.empty((1, N), device=dev, dtype=torch.bfloat16)
        y_ref = lin(x1)
        t_smm = _bench_ms(lambda: f8(x1), n_warm=8, n_rep=30)
        t_bf = _bench_ms(lambda: lin(x1), n_warm=8, n_rep=30)
        t_gv = _bench_ms(lambda: launch_fp8_gemv_fast(x1, f8.w_fp8, f8.w_scale, f8.bias, out1), n_warm=8, n_rep=30)
        cs_gv = _cos(y_ref, out1)
        assert cs_gv >= 0.995
        bw = f8.nbytes_weight() / (t_gv * 1e-3) / 1e9
        lm_head_res[nm] = {
            "shape": [N, K],
            "cos": round(cs_gv, 6),
            "bf16_ms": round(t_bf, 4),
            "scaled_mm_ms": round(t_smm, 4),
            "fast_gemv_ms": round(t_gv, 4),
            "speedup_vs_scaled_mm": round(t_smm / t_gv, 2),
            "bw_gbps": round(bw, 1),
        }
        print(f"  [FP8 lm_head {nm:16s}] cos={cs_gv:.5f} | fast={t_gv:.4f}ms vs _scaled_mm={t_smm:.4f}ms ({t_smm/t_gv:.2f}x) vs BF16={t_bf:.4f}ms ({bw:.0f} GB/s)", flush=True)
        del lin, f8, x1, out1, y_ref
        torch.cuda.empty_cache()

    # 4. ViT INT8-Row sanity check
    vit_res: Dict[str, Any] = {}
    for nm, N, K in [("vit_qkv", 3456, 1152), ("vit_fc1", 4304, 1152), ("vit_fc2", 1152, 4304)]:
        lin = nn.Linear(K, N, bias=True).to(dev, torch.bfloat16)
        nn.init.normal_(lin.weight, std=0.02)
        i8 = FusedINT8RowA16LinearSM120(lin).to(dev)
        x = torch.randn(512, K, device=dev, dtype=torch.bfloat16)
        y_ref = lin(x)
        y_i8 = i8(x)
        cs = _cos(y_ref, y_i8)
        assert cs >= 0.999
        vit_res[nm] = {"shape": [N, K], "cos": round(cs, 6), "bytes_mb": round(i8.nbytes_weight() / 1024**2, 2)}
        print(f"  [ViT INT8-row {nm:8s}] cos={cs:.6f}", flush=True)

    # 5. Linear Decode Ceilings
    q_lin_ms = 36 * sum(dual_results["qwen3_vl_8b"][k]["m1_fast_ms"] for k in ("qkv", "o", "gu", "down"))
    q_tot_ms = q_lin_ms + lm_head_res["qwen3_vl_lm_head"]["fast_gemv_ms"]
    l_lin_ms = 80 * sum(dual_results["llama33_70b"][k]["m1_fast_ms"] for k in ("qkv", "o", "gu", "down"))
    l_tot_ms = l_lin_ms + lm_head_res["llama70_lm_head"]["fast_gemv_ms"]
    l_b16_ms = 80 * sum(dual_results["llama33_70b"][k]["batched"]["m16"]["ms"] for k in ("qkv", "o", "gu", "down")) + 1.0
    ceilings = {
        "qwen3_vl_8b_36l_linear_ms": round(q_lin_ms, 2),
        "qwen3_vl_8b_with_lmhead_ms": round(q_tot_ms, 2),
        "qwen3_vl_8b_ceiling_tok_s": round(1000.0 / q_tot_ms, 2),
        "llama33_70b_80l_linear_ms": round(l_lin_ms, 2),
        "llama33_70b_with_lmhead_ms": round(l_tot_ms, 2),
        "llama33_70b_ceiling_bs1_tok_s": round(1000.0 / l_tot_ms, 2),
        "llama33_70b_ceiling_bs16_agg_tok_s": round(16000.0 / l_b16_ms, 2),
    }
    print(f"\n  [Roofline Ceilings] {json.dumps(ceilings, indent=2)}", flush=True)

    report = {
        "gpu_name": gpu_name,
        "blackwell_peak_gbps": BLACKWELL_PEAK_GBPS,
        "involution_exactness": inv_tests,
        "dual_sector_benchmarks": dual_results,
        "lm_head_fp8_gemv": lm_head_res,
        "vit_int8_row": vit_res,
        "best_shape_cfgs": best_shape_cfgs,
        "ceilings": ceilings,
        "pass_all": (
            inv_tests["dyadic_exact"]["bit_exact"]
            and ceilings["qwen3_vl_8b_ceiling_tok_s"] >= 115.0
            and ceilings["llama33_70b_ceiling_bs1_tok_s"] >= 8.0
        ),
    }
    out_p = OUT_DIR / "m0_kernel_roofline_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} | pass_all={report['pass_all']}", flush=True)


if __name__ == "__main__":
    main()
