#!/usr/bin/env python3
"""Gate S1.3: 128K AVX-512 VNNI GQA-8 Cold Scan Latency (< 4.5 ms/layer, < 130 ms for 32L) & 0 Top-K Flips."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c3_1d_avx512_bridge import C3ColdPool1D

OUT = HERE.parent / "results" / "s1_avx512_scan.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    N = 131072
    H_kv = 8
    G = 4
    D = 128
    TOP_K = 256
    # Use 32 layers pinned pool for realistic 128K DDR5 footprint (and test exact parity on layer 0)
    pool = C3ColdPool1D(
        num_layers=32, num_kv_heads=H_kv, num_q_heads=H_kv * G, head_dim=D,
        max_cold_tokens=N, top_k=TOP_K, n_threads=32, enable_ecc=True, device="cuda:0",
    )
    print(f"[S1.3] Allocated 32L 128K pinned DDR5 cold pool: {pool.host_ram_gb():.2f} GB", flush=True)

    # Populate layer 0 with UNIQUE random vectors across all 131,072 tokens (avoid artificial 32x exact ties!)
    torch.manual_seed(42)
    for ci in range(N // 4096):
        kc = torch.randn((H_kv, 4096, D), dtype=torch.float32)
        vc = torch.randn((H_kv, 4096, D), dtype=torch.float32)
        pool.append_layer_tokens(0, kc, vc)
    # Inject exact needle at token 77777 on every KV head
    q = torch.randn((H_kv, G, D), device="cuda:0", dtype=torch.float32)
    needle_k = (q[:, 0, :].cpu() * 3.0)  # strong aligned needle
    ks_n = (needle_k.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    ki_n = torch.clamp(torch.round(needle_k / ks_n.unsqueeze(-1)), -127, 127).to(torch.int8)
    pool.k_int8[0][:, 77777, :] = ki_n
    pool.k_scale[0][:, 77777] = ks_n
    pool.lib.c3_1d_compute_ksum_and_digest(
        pool.k_int8[0].data_ptr(), H_kv, N, 77777, 77778, pool.k_sum[0].data_ptr(), 0, 32
    )
    for li in range(1, 32):
        pool.k_int8[li].copy_(pool.k_int8[0])
        pool.v_int8[li].copy_(pool.v_int8[0])
        pool.k_scale[li].copy_(pool.k_scale[0])
        pool.v_scale[li].copy_(pool.v_scale[0])
        pool.k_sum[li].copy_(pool.k_sum[0])
        pool.n_valid[li] = N

    # Exact parity check on layer 0 vs PyTorch FP32 reference over the quantized INT8 tensors
    qf = q.cpu().view(H_kv, G, D)
    qsc = (qf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    q_int = torch.clamp(torch.round(qf / qsc.unsqueeze(-1)), -127, 127).float()
    k_ref = pool.k_int8[0].float() * pool.k_scale[0].unsqueeze(-1)
    q_ref = q_int * qsc.unsqueeze(-1)
    sc_ref = torch.einsum("hgd,hnd->hgn", q_ref, k_ref).amax(dim=1)
    top_ref = torch.topk(sc_ref, k=TOP_K, dim=-1).indices.sort(dim=-1).values

    # Warmup
    for _ in range(3):
        pool.scan_and_stage_async(0, q, slot=0, do_dma=True, verify_ecc=False)
    torch.cuda.synchronize()

    top_avx = pool.pin_idx_buf[0].long()
    flips = int((top_avx != top_ref).any(dim=-1).sum().item())
    # Exact needle hit check across all 8 KV heads
    needle_hits = int((top_avx == 77777).any(dim=-1).sum().item())

    # Time single-layer scan (scan+gather+async DMA) & full 32-layer scan across DDR5 (cold cache!)
    layer_ms = []
    for li in range(32):
        t0 = time.perf_counter()
        pool.scan_and_stage_async(li, q, slot=li & 1, do_dma=True, verify_ecc=False)
        layer_ms.append((time.perf_counter() - t0) * 1000.0)
    torch.cuda.synchronize()
    total_32l_ms = sum(layer_ms)
    mean_l_ms = float(np.mean(layer_ms))
    p95_l_ms = float(np.percentile(layer_ms, 95))

    # Also test WITH fused single-pass ECC digest enabled inside same scan loop!
    layer_ecc_ms = []
    for li in range(32):
        t0 = time.perf_counter()
        pool.scan_and_stage_async(li, q, slot=li & 1, do_dma=True, verify_ecc=True)
        layer_ecc_ms.append((time.perf_counter() - t0) * 1000.0)
    torch.cuda.synchronize()
    total_32l_ecc_ms = sum(layer_ecc_ms)
    ecc_overhead_pct = (total_32l_ecc_ms - total_32l_ms) / max(total_32l_ms, 1e-6) * 100.0

    # Also measure pure scan (do_dma=False) for transparency
    t_pd0 = time.perf_counter()
    for li in range(32):
        pool.scan_and_stage_async(li, q, slot=0, do_dma=False, verify_ecc=False)
    pure_32l_ms = (time.perf_counter() - t_pd0) * 1000.0

    passed = bool(mean_l_ms < 4.5 and total_32l_ms < 130.0 and flips == 0 and needle_hits == H_kv)
    res = {
        "gate": "Gate S1.3",
        "pass": passed,
        "context_tokens": N,
        "top_k": TOP_K,
        "host_ram_gb": round(pool.host_ram_gb(), 2),
        "single_layer_mean_ms": round(mean_l_ms, 3),
        "single_layer_p95_ms": round(p95_l_ms, 3),
        "all_32l_with_dma_ms": round(total_32l_ms, 2),
        "all_32l_with_ecc_ms": round(total_32l_ecc_ms, 2),
        "all_32l_pure_scan_ms": round(pure_32l_ms, 2),
        "single_pass_ecc_delta_pct": round(ecc_overhead_pct, 3),
        "topk_head_flips_vs_fp32": flips,
        "needle_hits": f"{needle_hits}/{H_kv}",
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate S1.3] {'PASS' if passed else 'FAIL'} -> {json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
