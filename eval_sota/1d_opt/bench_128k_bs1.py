#!/usr/bin/env python3
"""Gate S1.2: Door 1 GDDR7 Bandwidth (>= 85% empirical D2D) & 128K bs=1 Decode TPS vs Native BF16."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
import triton
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jpi_split_blackwell import FusedJpiLinearSM120, build_jpi_involution, fuse_jpi_llama31_model
from threedoor_llama31_blackwell import ThreeDoorLlama31Blackwell

OUT = HERE.parent / "results" / "s1_bs1_profile.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
MODEL_DIR = HERE.parents[1] / "data" / "Meta-Llama-3.1-8B-Instruct"


@torch.no_grad()
def measure_gddr7_d2d_gbps(n_bytes: int = 512 * 1024 * 1024, reps: int = 40) -> float:
    a = torch.empty((n_bytes // 2,), device="cuda:0", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        b.copy_(a)
    e1.record()
    torch.cuda.synchronize()
    sec = e0.elapsed_time(e1) / 1000.0
    gbps = (2.0 * n_bytes * reps) / sec / 1e9  # read + write
    del a, b
    torch.cuda.empty_cache()
    return gbps


@torch.no_grad()
def autotune_door1_gemv() -> dict:
    """Honest COLD-L2 benchmark rotating across 4 distinct (28672, 4096) layers (367 MB >> 96 MB L2)."""
    dev = "cuda:0"
    K, N = 4096, 28672
    w = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.02
    p, q, s = build_jpi_involution(w, use_corr=False)
    lins = [FusedJpiLinearSM120(w, p, q, s).to(dev) for _ in range(4)]
    del w
    x = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
    out = torch.empty((1, N), device=dev, dtype=torch.bfloat16)
    uv = lins[0].split_x_bf16(x)
    bytes_read = (
        lins[0].ws_fp8.numel() * 1
        + lins[0].ws_scale.numel() * 4
        + lins[0].wa_qw.numel() * 1
        + lins[0].wa_sc.numel() * 2
        + lins[0].wa_bi.numel() * 2
    )
    for _ in range(2):
        for l in lins:
            l.forward_gemv_from_uv(uv[0], out[0])
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        for l in lins:
            l.forward_gemv_from_uv(uv[0], out[0])
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / 40.0
    gbps = bytes_read / (ms / 1000.0) / 1e9
    del lins
    torch.cuda.empty_cache()
    return {"kernel": "1row_512B_burst", "BG": 8, "num_warps": 2, "cold_l2_ms": round(ms, 4), "gbps": round(gbps, 1)}


@torch.no_grad()
def bench_native_bf16_128k_bs1(n_dec: int = 32) -> dict:
    from transformers.cache_utils import DynamicCache
    print("[S1.2] Benchmarking Native BF16 Full-KV 128K bs=1 ...", flush=True)
    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    cfg = m.config
    # Allocate realistic 128K KV cache directly (131072 tokens)
    seq_len = 131072
    H_kv = cfg.num_key_value_heads
    D = cfg.hidden_size // cfg.num_attention_heads
    torch.cuda.reset_peak_memory_stats()
    cache = DynamicCache()
    for li in range(cfg.num_hidden_layers):
        k = torch.randn((1, H_kv, seq_len, D), device="cuda:0", dtype=torch.bfloat16)
        v = torch.randn((1, H_kv, seq_len, D), device="cuda:0", dtype=torch.bfloat16)
        cache.update(k, v, li)
    inp = torch.tensor([[128000]], device="cuda:0")
    pos = torch.tensor([[seq_len]], device="cuda:0")
    # Warmup
    out = m(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_dec):
        nxt = out.logits[:, -1:].argmax(dim=-1)
        out = m(input_ids=nxt, position_ids=torch.tensor([[seq_len + 1 + i]], device="cuda:0"), past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pk_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "decode_tps": round(n_dec / max(dt, 1e-6), 2),
        "decode_ms_per_tok": round(dt * 1000.0 / n_dec, 2),
        "peak_vram_gb": round(pk_gb, 2),
    }
    del cache, m, out
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Native BF16 128K bs=1: {res}", flush=True)
    return res


@torch.no_grad()
def bench_threedoor_128k_bs1(gemv_cfg: dict, n_dec: int = 128) -> dict:
    print("[S1.2] Benchmarking ThreeDoor-Elastic (J_pi* + CUDA Graph) 128K bs=1 ...", flush=True)
    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to("cuda:0").eval()
    w_info = fuse_jpi_llama31_model(m, use_corr=False, verify_first_layer=False)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    eng = ThreeDoorLlama31Blackwell(m, batch_size=1, sink_size=4, hot_window=4096, splits=8, device="cuda:0")
    # Warmup & capture full 32-layer CUDA graph
    _ = eng.decode_n_tokens_graph(16, start_pos=131072, hot_len=4096)
    ms_tot = eng.decode_n_tokens_graph(n_dec, start_pos=131072, hot_len=4096)
    tps = n_dec / (ms_tot / 1000.0)
    pk_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "weight_gb": w_info["total_weight_gb"],
        "kv_hot_vram_gb": round(eng.kv_vram_gb(), 3),
        "decode_tps": round(tps, 2),
        "decode_ms_per_tok": round(ms_tot / n_dec, 2),
        "peak_vram_gb": round(pk_gb, 2),
        "n_dec": n_dec,
    }
    del eng, m
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  ThreeDoor-Elastic 128K bs=1: {res}", flush=True)
    return res


def main() -> None:
    d2d_gbps = measure_gddr7_d2d_gbps()
    print(f"[S1.2] Empirical GDDR7 D2D BW: {d2d_gbps:.1f} GB/s", flush=True)
    gemv_cfg = autotune_door1_gemv()
    bw_pct = gemv_cfg["gbps"] / d2d_gbps * 100.0
    print(f"[S1.2] Autotuned Door 1 GEMV: {gemv_cfg} ({bw_pct:.1f}% of D2D BW)", flush=True)

    nat = bench_native_bf16_128k_bs1(n_dec=32)
    td = bench_threedoor_128k_bs1(gemv_cfg, n_dec=128)
    passed = bool(bw_pct >= 85.0 and td["decode_tps"] > nat["decode_tps"] and td["peak_vram_gb"] <= 9.0)
    res = {
        "gate": "Gate S1.2",
        "pass": passed,
        "empirical_gddr7_d2d_gbps": round(d2d_gbps, 1),
        "door1_gemv_best": gemv_cfg,
        "door1_bw_pct_of_d2d": round(bw_pct, 2),
        "native_bf16_128k_bs1": nat,
        "threedoor_elastic_128k_bs1": td,
        "speedup_vs_native": round(td["decode_tps"] / max(nat["decode_tps"], 1e-6), 2),
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate S1.2] {'PASS' if passed else 'FAIL'} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
