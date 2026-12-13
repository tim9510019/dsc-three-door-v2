#!/usr/bin/env python3
"""Direction 7 (Milestone 2): SM 6.1 CUDA Packed W4A16 Fused GEMV Benchmark on GTX 1080 Ti.

Measures:
  Part A: Standalone 5-shape SM 6.1 GEMV, dequant_f16, and door3_c2_readout_t1 roofline
          vs PyTorch _dequantize_split_w4 + F.linear (against 484 GB/s spec & 322.7 GB/s D2D).
  Part B: Real Llama-3.1-8B Zero-Awakening (S=2048, sink=4) numerical parity
          (Wiki PPL, Clean PPL, PG19 4K PPL, City-Guide 4K K=4 Multi-NIAH: PT vs CUDA GEMV).
  Part C: End-to-End 8B Sustained Decode (64 tokens after 4 warmup) & Prefill TPS + Peak VRAM
          across 512..8K (Standard) and 512..128K (Three-Door DSC Zero-Awakening).
  Part D: Per-component decode latency breakdown (GEMV vs Attn/Door2/Door3 vs Norm/RoPE/Dispatch).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import memory_guard
import numpy as np
import torch
import torch.nn.functional as F

from three_door_dsc_engine import (
    HARD_VRAM_LIMIT_MB,
    Llama31Model4Bit,
    QuantLinearW4Affine,
    ThreeDoorConfig,
    ThreeDoorDSC4BitLayer,
    _dequantize_split_w4,
    peak_vram_mb,
    reset_peak_vram,
    vram_mb,
)
from w4a16_cuda_ops import (
    ThreeDoorFastDecodeSession,
    door3_c2_readout_t1,
    w4a16_dequant_f16,
    w4a16_gemv_f16,
)
from run_dir5_three_door_llama31_8b import (
    CITY_GUIDE_BLOCKS,
    CLEAN_CORPUS_TEXTS,
    decode_ids,
    encode_ids,
    load_tokenizer,
)
from run_dir6_long_bench import (
    _standard_exceeds_vram,
    build_multi_needle_haystack,
    clone_states_shallow,
    evaluate_multi_needle_case,
    evaluate_streaming_doc_ppl,
    load_long_bench_documents,
)


SPEC_GBPS = 484.0
MEASURED_D2D_GBPS = 322.7


# ---------------------------------------------------------------------------
# Part A: Standalone SM 6.1 Roofline
# ---------------------------------------------------------------------------
def bench_part_a_roofline(device: torch.device) -> Dict[str, object]:
    shapes = [
        ("q/o_proj", 4096, 4096),
        ("k/v_proj", 1024, 4096),
        ("gate/up_proj", 14336, 4096),
        ("down_proj", 4096, 14336),
        ("lm_head", 128256, 4096),
    ]

    def _time_us(fn, iters: int, warmup: int = 25) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        en.record()
        torch.cuda.synchronize()
        return st.elapsed_time(en) * 1000.0 / iters

    gemv_rows = []
    for name, m, k in shapes:
        qw = torch.randint(0, 255, (m, k // 64, 32), device=device, dtype=torch.uint8)
        sc = torch.ones((m, k // 64), device=device, dtype=torch.float16)
        bi = torch.zeros((m, k // 64), device=device, dtype=torch.float16)
        x = torch.randn(1, 1, k, device=device, dtype=torch.float16)
        bytes_moved = qw.numel() + sc.numel() * 2 + bi.numel() * 2 + x.numel() * 2 + m * 2
        iters = 40 if m > 50000 else 150

        pt_us = _time_us(
            lambda: F.linear(x, _dequantize_split_w4(qw, sc, bi, m, k, torch.float16)),
            iters=max(15, iters // 3),
        )
        cu_us = _time_us(lambda: w4a16_gemv_f16(x, qw, sc, bi, variant=-1), iters=iters)
        dq_pt_us = _time_us(
            lambda: _dequantize_split_w4(qw, sc, bi, m, k, torch.float16),
            iters=max(15, iters // 3),
        )
        dq_cu_us = _time_us(lambda: w4a16_dequant_f16(qw, sc, bi), iters=iters)

        cu_gbps = (bytes_moved / 1e9) / (cu_us * 1e-6)
        pt_gbps = (bytes_moved / 1e9) / (pt_us * 1e-6)
        row = {
            "name": name,
            "m": m,
            "k": k,
            "bytes_mb": bytes_moved / (1024.0 * 1024.0),
            "pt_gemv_us": pt_us,
            "cuda_gemv_us": cu_us,
            "gemv_speedup": pt_us / cu_us,
            "pt_gbps": pt_gbps,
            "cuda_gbps": cu_gbps,
            "pct_spec_484": 100.0 * cu_gbps / SPEC_GBPS,
            "pct_d2d_322": 100.0 * cu_gbps / MEASURED_D2D_GBPS,
            "pt_dequant_us": dq_pt_us,
            "cuda_dequant_us": dq_cu_us,
            "dequant_speedup": dq_pt_us / dq_cu_us,
        }
        gemv_rows.append(row)
        print(
            f"  [Roofline:{name:12s} {m:6d}x{k:5d}] PT={pt_us:7.1f}us -> CUDA={cu_us:6.1f}us "
            f"({cu_gbps:5.1f} GB/s | {row['pct_spec_484']:4.1f}% spec | {row['pct_d2d_322']:5.1f}% D2D | {row['gemv_speedup']:5.1f}x) "
            f"| dequant {dq_pt_us:.1f}->{dq_cu_us:.1f}us ({row['dequant_speedup']:.1f}x)",
            flush=True,
        )
        del qw, sc, bi, x

    q = torch.randn(1, 32, 1, 128, device=device, dtype=torch.float16)
    c2_k = torch.randn(1, 8, 2048, 128, device=device, dtype=torch.float16)
    c2_v = torch.randn(1, 8, 2048, 128, device=device, dtype=torch.float16)
    pt_d3_us = _time_us(
        lambda: (
            lambda s: (
                torch.matmul(F.softmax(s, dim=-1).reshape(1, 8, 4, 2048), c2_v.float()).reshape(1, 32, 1, 128),
                torch.logsumexp(s, dim=-1, keepdim=True),
            )
        )(
            torch.matmul(q.float().reshape(1, 8, 4, 128), c2_k.float().transpose(-2, -1)).reshape(1, 32, 1, 2048)
            * (1.0 / math.sqrt(128.0))
        ),
        iters=120,
    )
    cu_d3_us = _time_us(lambda: door3_c2_readout_t1(q, c2_k, c2_v, None, None), iters=120)
    print(f"  [Roofline:door3_c2_t1 S=2048] PT={pt_d3_us:.1f}us -> CUDA={cu_d3_us:.1f}us ({pt_d3_us/cu_d3_us:.1f}x)", flush=True)
    del q, c2_k, c2_v
    torch.cuda.empty_cache()

    return {
        "spec_gbps": SPEC_GBPS,
        "measured_d2d_gbps": MEASURED_D2D_GBPS,
        "shapes": gemv_rows,
        "door3_c2_t1": {"pt_us": pt_d3_us, "cuda_us": cu_d3_us, "speedup": pt_d3_us / cu_d3_us},
    }


# ---------------------------------------------------------------------------
# Part B: Real 8B Parity Verification
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_real_8b_parity(
    model: Llama31Model4Bit,
    tok,
    pg_book0_ids: List[int],
    filler_city: List[int],
    device: torch.device,
) -> Dict[str, object]:
    wiki_probe = (
        "Paris is the capital and largest city of France. With an estimated population "
        "of 2.1 million residents, it sits along the Seine River in northern France."
    )
    w_ids = torch.tensor([encode_ids(tok, wiki_probe, add_bos=True)], dtype=torch.long, device=device)
    w_logits, _ = model.forward_logits(w_ids, chunk_size=256, enable_door1_guard=True)
    wiki_ppl = float(
        F.cross_entropy(w_logits[:, :-1, :].float().reshape(-1, w_logits.shape[-1]), w_ids[:, 1:].reshape(-1))
        .exp()
        .item()
    )

    losses_c = []
    for txt in CLEAN_CORPUS_TEXTS:
        ids = torch.tensor([encode_ids(tok, txt, add_bos=True)], dtype=torch.long, device=device)
        lg, _ = model.forward_logits(ids, chunk_size=256, enable_door1_guard=True)
        ce = float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1)).item())
        losses_c.append(ce)
    clean_ppl = math.exp(float(np.mean(losses_c)))

    pg_4k = evaluate_streaming_doc_ppl(model, pg_book0_ids, 4096, device, chunk_size=256, measure_door3_ratio=False)
    niah_k4 = evaluate_multi_needle_case(
        model, tok, filler_city, "city_guide", 4096, 4, device, chunk_size=256
    )
    return {
        "wiki_ppl": wiki_ppl,
        "clean_ppl": clean_ppl,
        "pg19_book0_4k_ppl": pg_4k["overall_ppl"],
        "city_4k_k4_recall": niah_k4["per_needle_recall"],
        "city_4k_k4_hits": niah_k4["hits"],
    }


# ---------------------------------------------------------------------------
# Part C: Sustained End-to-End Decode & Prefill KPI Sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_end2end_tps(
    model: Llama31Model4Bit,
    filler_pool_ids: List[int],
    ctx_lengths: List[int],
    device: torch.device,
    chunk_size: int = 256,
    warmup_dec: int = 4,
    timed_dec: int = 64,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for ctx in ctx_lengths:
        if model.mode == "standard" and _standard_exceeds_vram(model, ctx + warmup_dec + timed_dec, chunk_size):
            out.append({"ctx_len": ctx, "status": "OOM_11GB", "prefill_tps": 0.0, "decode_tps": 0.0, "peak_vram_mb": 0.0})
            print(f"  [KPI:{model.mode}|cuda={model.tcfg.use_cuda_gemv}] ctx={ctx:6d} -> OOM_11GB", flush=True)
            continue

        rep = (ctx // len(filler_pool_ids)) + 1
        ids = torch.tensor([(filler_pool_ids * rep)[:ctx]], dtype=torch.long, device=device)
        logits = None
        states = None
        try:
            reset_peak_vram()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
            torch.cuda.synchronize()
            prefill_s = max(time.perf_counter() - t0, 1e-6)
            prefill_tps = ctx / prefill_s

            next_id = int(logits[:, -1, :].argmax(dim=-1).item())
            pos = ctx
            for _ in range(warmup_dec):
                cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
                sl, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
                pos += 1
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(timed_dec):
                cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
                sl, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
                pos += 1
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            dec_s = max(time.perf_counter() - t1, 1e-6)
            dec_tps = timed_dec / dec_s
            pk = peak_vram_mb()

            out.append({
                "ctx_len": ctx,
                "status": "OK",
                "prefill_tps": prefill_tps,
                "decode_tps": dec_tps,
                "ms_per_tok": 1000.0 / dec_tps,
                "peak_vram_mb": pk,
            })
            print(
                f"  [KPI:{model.mode}|cuda={str(model.tcfg.use_cuda_gemv):5s}] ctx={ctx:6d} | "
                f"Pre={prefill_tps:6.1f} tok/s | Dec={dec_tps:5.2f} tok/s ({1000.0/dec_tps:6.2f} ms/tok) | PeakVRAM={pk:.1f} MB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            out.append({"ctx_len": ctx, "status": "OOM_11GB", "prefill_tps": 0.0, "decode_tps": 0.0, "peak_vram_mb": peak_vram_mb()})
            print(f"  [KPI:{model.mode}|cuda={model.tcfg.use_cuda_gemv}] ctx={ctx:6d} -> CUDA OOM caught", flush=True)
        finally:
            del ids, logits, states
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Part D: Per-Component Decode Latency Profile
# ---------------------------------------------------------------------------
@torch.no_grad()
def profile_decode_components(
    model: Llama31Model4Bit,
    filler_pool_ids: List[int],
    ctx: int,
    device: torch.device,
    chunk_size: int = 256,
    n_tokens: int = 32,
) -> Dict[str, float]:
    """Measure ms/token split between Linear GEMVs (225 layers), Door2+Door3+Attn, and Overhead."""
    rep = (ctx // len(filler_pool_ids)) + 1
    ids = torch.tensor([(filler_pool_ids * rep)[:ctx]], dtype=torch.long, device=device)
    logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
    next_id = int(logits[:, -1, :].argmax(dim=-1).item())
    pos = ctx

    # Warmup 4 tokens outside hooks
    for _ in range(4):
        cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
        sl, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
        pos += 1
        next_id = int(sl[:, -1, :].argmax(dim=-1).item())

    acc_ms = {"gemv": 0.0, "door2": 0.0, "door3": 0.0}
    orig_forwards = {}
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinearW4Affine):
            orig = mod.forward
            orig_forwards[mod] = ("linear", orig)

            def _make_lin(fn):
                def _w(x):
                    torch.cuda.synchronize()
                    t_a = time.perf_counter()
                    y = fn(x)
                    torch.cuda.synchronize()
                    acc_ms["gemv"] += (time.perf_counter() - t_a) * 1000.0
                    return y

                return _w

            mod.forward = _make_lin(orig)
        elif isinstance(mod, ThreeDoorDSC4BitLayer):
            orig_d2 = mod._door2_evict_into_c2
            orig_d3 = mod._door3_readout
            orig_forwards[(mod, "d2")] = ("d2", orig_d2)
            orig_forwards[(mod, "d3")] = ("d3", orig_d3)

            def _make_d2(fn):
                def _w(*a, **kw):
                    torch.cuda.synchronize()
                    t_a = time.perf_counter()
                    r = fn(*a, **kw)
                    torch.cuda.synchronize()
                    acc_ms["door2"] += (time.perf_counter() - t_a) * 1000.0
                    return r

                return _w

            def _make_d3(fn):
                def _w(*a, **kw):
                    torch.cuda.synchronize()
                    t_a = time.perf_counter()
                    r = fn(*a, **kw)
                    torch.cuda.synchronize()
                    acc_ms["door3"] += (time.perf_counter() - t_a) * 1000.0
                    return r

                return _w

            mod._door2_evict_into_c2 = _make_d2(orig_d2)
            mod._door3_readout = _make_d3(orig_d3)

    try:
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(n_tokens):
            cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
            sl, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
            pos += 1
            next_id = int(sl[:, -1, :].argmax(dim=-1).item())
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_start) * 1000.0 / n_tokens
    finally:
        for k, (kind, orig) in orig_forwards.items():
            if kind == "linear":
                k.forward = orig
            elif kind == "d2":
                k[0]._door2_evict_into_c2 = orig
            elif kind == "d3":
                k[0]._door3_readout = orig
        del ids, logits, states
        torch.cuda.empty_cache()

    gemv_ms = acc_ms["gemv"] / n_tokens
    d2_ms = acc_ms["door2"] / n_tokens
    d3_ms = acc_ms["door3"] / n_tokens
    other_ms = max(0.0, total_ms - gemv_ms - d2_ms - d3_ms)
    return {
        "ctx_len": ctx,
        "total_hooked_ms_per_tok": total_ms,
        "gemv_ms": gemv_ms,
        "door2_ms": d2_ms,
        "door3_ms": d3_ms,
        "attn_norm_rope_dispatch_ms": other_ms,
        "gemv_share_pct": 100.0 * gemv_ms / max(total_ms, 1e-6),
    }


@torch.no_grad()
def eval_cpp_fused_parity(
    model: Llama31Model4Bit,
    tok,
    pg_book0_ids: List[int],
    filler_city: List[int],
    device: torch.device,
    chunk_size: int = 256,
) -> Dict[str, object]:
    """Verify ThreeDoorFastDecodeSession numerical parity & City 4K K=4 Multi-NIAH recovery."""
    # 1. 4K prefill + 64-token greedy rollout parity vs Python+CUDA GEMV
    ctx = 4096
    ids = torch.tensor([pg_book0_ids[:ctx]], dtype=torch.long, device=device)
    logits_p, base_st = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)

    sess = ThreeDoorFastDecodeSession(model, base_states=base_st, pos_start=ctx, flush_stride=64)
    st_py = clone_states_shallow(base_st, "three_door")

    first_tok = int(logits_p[:, -1, :].argmax(dim=-1).item())
    tok_py = first_tok
    tok_cu = first_tok
    pos = ctx
    step0_diff = 0.0
    tf_diffs: List[float] = []
    match_flags: List[bool] = []

    for s_idx in range(64):
        cur_py = torch.tensor([[tok_py]], dtype=torch.long, device=device)
        lg_py, st_py = model.forward_logits(cur_py, states=st_py, pos_start=pos, last_only=True, chunk_size=1)
        lg_cu = sess.step(tok_cu)
        if s_idx == 0:
            step0_diff = float((lg_py.float() - lg_cu.float()).abs().max().item())
        next_py = int(lg_py[:, -1, :].argmax(dim=-1).item())
        next_cu = int(lg_cu[:, -1, :].argmax(dim=-1).item())
        match_flags.append(next_py == next_cu)
        tf_diffs.append(float((lg_py.float() - lg_cu.float()).abs().max().item()))
        tok_py, tok_cu = next_py, next_cu
        pos += 1

    del ids, base_st, st_py, sess
    torch.cuda.empty_cache()

    # 2. City-Guide 4K K=4 Multi-Needle NIAH with ThreeDoorFastDecodeSession
    rng = random.Random(100 + 4096 + 4 * 31)
    prefix_ids, pairs, prefix_len = build_multi_needle_haystack(
        tok, filler_city, 4096, 4, rng=rng, min_after_last=320
    )
    _, prefix_st = model.forward_logits(prefix_ids, last_only=True, chunk_size=chunk_size)
    hits = 0
    per_key = []
    for key, code, depth in pairs:
        q_txt = f"\n問題：請告訴我安全通道 {key} 的最終通關密語。\n回答：安全通道 {key} 的最終通關密語為："
        q_ids = encode_ids(tok, q_txt)
        q_sess = ThreeDoorFastDecodeSession(model, base_states=prefix_st, pos_start=prefix_len, flush_stride=64)
        lg_last = None
        for qtok in q_ids:
            lg_last = q_sess.step(qtok)
        next_id = int(lg_last[:, -1, :].argmax(dim=-1).item())
        gen_toks = [next_id]
        for _ in range(10):
            lg_d = q_sess.step(next_id)
            next_id = int(lg_d[:, -1, :].argmax(dim=-1).item())
            gen_toks.append(next_id)
            pred_s = decode_ids(tok, gen_toks)
            if len(pred_s.strip()) >= len(code) + 2:
                break
        pred_str = decode_ids(tok, gen_toks)
        hit = code in pred_str
        hits += int(hit)
        per_key.append({"key": key, "code": code, "pred": pred_str[:32], "hit": hit})
        del q_sess

    del prefix_ids, prefix_st
    torch.cuda.empty_cache()

    return {
        "step0_max_abs_diff": step0_diff,
        "greedy_match_first16_pct": 100.0 * sum(match_flags[:16]) / 16.0,
        "greedy_match_64_pct": 100.0 * sum(match_flags) / 64.0,
        "city_4k_k4_recall": hits / 4.0,
        "city_4k_k4_hits": hits,
        "city_4k_k4_details": per_key,
    }


@torch.no_grad()
def benchmark_cpp_fused_tps(
    model: Llama31Model4Bit,
    filler_pool_ids: List[int],
    ctx_lengths: List[int],
    device: torch.device,
    chunk_size: int = 256,
    warmup_dec: int = 4,
    timed_dec: int = 128,
) -> List[Dict[str, object]]:
    """Measure sustained 128-token (crossing 2x 64-tok Door2 flushes) C++/CUDA fused decode TPS."""
    out: List[Dict[str, object]] = []
    for ctx in ctx_lengths:
        rep = (ctx // len(filler_pool_ids)) + 1
        ids = torch.tensor([(filler_pool_ids * rep)[:ctx]], dtype=torch.long, device=device)
        logits = None
        states = None
        sess = None
        try:
            reset_peak_vram()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
            torch.cuda.synchronize()
            prefill_s = max(time.perf_counter() - t0, 1e-6)
            prefill_tps = ctx / prefill_s

            sess = ThreeDoorFastDecodeSession(model, base_states=states, pos_start=ctx, flush_stride=64)
            next_id = int(logits[:, -1, :].argmax(dim=-1).item())
            for _ in range(warmup_dec):
                sl = sess.step(next_id)
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(timed_dec):
                sl = sess.step(next_id)
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            dec_s = max(time.perf_counter() - t1, 1e-6)
            dec_tps = timed_dec / dec_s
            pk = peak_vram_mb()

            out.append({
                "ctx_len": ctx,
                "status": "OK",
                "prefill_tps": prefill_tps,
                "decode_tps": dec_tps,
                "ms_per_tok": 1000.0 / dec_tps,
                "peak_vram_mb": pk,
            })
            print(
                f"  [KPI:cpp_fused_t1] ctx={ctx:6d} | "
                f"Pre={prefill_tps:6.1f} tok/s | Dec={dec_tps:5.2f} tok/s ({1000.0/dec_tps:6.2f} ms/tok) | PeakVRAM={pk:.1f} MB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            out.append({"ctx_len": ctx, "status": "OOM_11GB", "prefill_tps": 0.0, "decode_tps": 0.0, "peak_vram_mb": peak_vram_mb()})
            print(f"  [KPI:cpp_fused_t1] ctx={ctx:6d} -> CUDA OOM caught", flush=True)
        finally:
            del ids, logits, states, sess
            torch.cuda.empty_cache()
    return out


@torch.no_grad()
def profile_cpp_fused_components(
    model: Llama31Model4Bit,
    filler_pool_ids: List[int],
    ctx: int,
    device: torch.device,
    chunk_size: int = 256,
    n_tokens: int = 64,
) -> Dict[str, float]:
    """Measure unprofiled wall latency + per-bucket CUDA event breakdown across 1 full 64-tok flush cycle."""
    rep = (ctx // len(filler_pool_ids)) + 1
    ids = torch.tensor([(filler_pool_ids * rep)[:ctx]], dtype=torch.long, device=device)
    logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
    sess = ThreeDoorFastDecodeSession(model, base_states=states, pos_start=ctx, flush_stride=64)
    next_id = int(logits[:, -1, :].argmax(dim=-1).item())
    for _ in range(4):
        sl = sess.step(next_id)
        next_id = int(sl[:, -1, :].argmax(dim=-1).item())

    # Unprofiled wall ms/tok across 64 tokens (includes 1 Door 2 flush)
    torch.cuda.synchronize()
    tw0 = time.perf_counter()
    for _ in range(n_tokens):
        sl = sess.step(next_id)
        next_id = int(sl[:, -1, :].argmax(dim=-1).item())
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - tw0) * 1000.0 / n_tokens

    # Profiled CUDA event breakdown across 64 tokens (includes 1 Door 2 flush)
    acc = {"gemv_ms": 0.0, "local_attn_ms": 0.0, "door3_c2_ms": 0.0, "fused_micro_ms": 0.0, "door2_flush_ms": 0.0}
    for _ in range(n_tokens):
        sl, prof = sess.step_profiled(next_id)
        next_id = int(sl[:, -1, :].argmax(dim=-1).item())
        for k, v in prof.items():
            acc[k] += v

    del ids, logits, states, sess
    torch.cuda.empty_cache()

    gemv_ms = acc["gemv_ms"] / n_tokens
    loc_ms = acc["local_attn_ms"] / n_tokens
    d3_ms = acc["door3_c2_ms"] / n_tokens
    fused_ms = acc["fused_micro_ms"] / n_tokens
    d2_ms = acc["door2_flush_ms"] / n_tokens
    gpu_sum = gemv_ms + loc_ms + d3_ms + fused_ms + d2_ms
    return {
        "ctx_len": ctx,
        "unprofiled_wall_ms_per_tok": wall_ms,
        "unprofiled_decode_tps": 1000.0 / max(wall_ms, 1e-6),
        "gemv_ms": gemv_ms,
        "door2_flush_amortized_ms": d2_ms,
        "door3_c2_ms": d3_ms,
        "local_attn_ms": loc_ms,
        "fused_micro_ms": fused_ms,
        "gpu_sum_ms": gpu_sum,
        "gemv_share_pct": 100.0 * gemv_ms / max(wall_ms, 1e-6),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_figures(out_dir: Path, res: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: SM 6.1 Kernel Bandwidth Roofline & Speedup over PyTorch
    shapes = res["part_a"]["shapes"]
    names = [f"{s['name']}\n({s['m']}x{s['k']})" for s in shapes]
    gbps = [s["cuda_gbps"] for s in shapes]
    spd = [s["gemv_speedup"] for s in shapes]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    bars0 = axes[0].bar(names, gbps, color="#1f77b4", width=0.55)
    axes[0].axhline(SPEC_GBPS, color="#d62728", ls="--", lw=1.6, label=f"Theoretical Spec ({SPEC_GBPS:.0f} GB/s)")
    axes[0].axhline(MEASURED_D2D_GBPS, color="#2ca02c", ls="-.", lw=1.8, label=f"Measured D2D Copy Ceiling ({MEASURED_D2D_GBPS:.1f} GB/s)")
    for b, v in zip(bars0, gbps):
        axes[0].text(b.get_x() + b.get_width() / 2.0, v + 8, f"{v:.1f}\nGB/s", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, 560)
    axes[0].set_title("SM 6.1 Packed W4A16 Fused GEMV Bandwidth Roofline")
    axes[0].set_ylabel("Effective Memory Bandwidth (GB/s)")
    axes[0].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.84))

    bars1 = axes[1].bar(names, spd, color="#ff7f0e", width=0.55)
    for b, v in zip(bars1, spd):
        axes[1].text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}x", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(spd) * 1.18)
    axes[1].set_title("Per-Kernel Decode GEMV Speedup vs PyTorch W4 Unpack")
    axes[1].set_ylabel("Speedup (x)")

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_gemv_roofline_sm61.png", dpi=160)
    plt.close(fig)

    # Fig 2: End-to-End 8B Decode TPS (512..128K) & Latency Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    ctxs = [512, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    x = np.arange(len(ctxs))
    labels = [f"{c//1024}K" if c >= 1024 else str(c) for c in ctxs]

    def _dec_series(rows):
        m = {r["ctx_len"]: r["decode_tps"] if r["status"] == "OK" else np.nan for r in rows}
        return [m.get(c, np.nan) for c in ctxs]

    axes[0].plot(x, _dec_series(res["part_c"]["standard_pytorch"]), "o--", color="#d62728", lw=1.8, label="Standard 4-bit PyTorch (OOM>=16K)")
    axes[0].plot(x, _dec_series(res["part_c"]["standard_cuda"]), "o-", color="#ff7f0e", lw=2.0, label="Standard 4-bit CUDA GEMV (OOM>=16K)")
    axes[0].plot(x, _dec_series(res["part_c"]["dsc_pytorch"]), "s--", color="#9467bd", lw=1.8, label="Three-Door PyTorch")
    axes[0].plot(x, _dec_series(res["part_c"]["dsc_cuda"]), "D--", color="#1f77b4", lw=2.0, label="Three-Door Python+CUDA GEMV (128K)")
    if "dsc_cpp_fused" in res["part_c"]:
        cpp_vals = _dec_series(res["part_c"]["dsc_cpp_fused"])
        axes[0].plot(x, cpp_vals, "^-", color="#2ca02c", lw=2.6, markersize=7, label="Three-Door Full C++/CUDA Fused (128K!)")
        if np.isfinite(cpp_vals[-1]):
            axes[0].annotate(
                f"{cpp_vals[-1]:.1f} tok/s @ 128K",
                xy=(x[-1], cpp_vals[-1]),
                xytext=(x[-2] - 0.5, cpp_vals[-1] + 4.8),
                arrowprops=dict(arrowstyle="->", color="#2ca02c"),
                fontsize=8.5,
                fontweight="bold",
                color="#1b6e1b",
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 48.0)
    axes[0].set_title("End-to-End Llama-3.1-8B Decode TPS on GTX 1080 Ti (512–128K)")
    axes[0].set_ylabel("Decode Throughput (Tokens / sec)")
    axes[0].legend(fontsize=8.0, loc="center right")

    # Stacked component latency breakdown comparing Python+CUDA GEMV vs Full C++/CUDA Fused
    has_cpp_prof = "part_d_cpp_fused" in res
    if has_cpp_prof:
        profs_py = [res["part_d"]["ctx_4096"], res["part_d"]["ctx_131072"]]
        profs_cpp = [res["part_d_cpp_fused"]["ctx_4096"], res["part_d_cpp_fused"]["ctx_131072"]]
        px = np.arange(4)
        gemv_v = [p["gemv_ms"] for p in profs_py] + [p["gemv_ms"] for p in profs_cpp]
        d23_v = [p["door2_ms"] + p["door3_ms"] for p in profs_py] + [
            p["door2_flush_amortized_ms"] + p["door3_c2_ms"] for p in profs_cpp
        ]
        oth_v = [p["attn_norm_rope_dispatch_ms"] for p in profs_py] + [
            max(p["local_attn_ms"] + p["fused_micro_ms"], p["unprofiled_wall_ms_per_tok"] - (p["gemv_ms"] + p["door2_flush_amortized_ms"] + p["door3_c2_ms"]))
            for p in profs_cpp
        ]
        tots = [p["total_hooked_ms_per_tok"] for p in profs_py] + [p["unprofiled_wall_ms_per_tok"] for p in profs_cpp]
        lbls = ["Py+CUDA\n(4K)", "Py+CUDA\n(128K)", "C++ Fused\n(4K)", "C++ Fused\n(128K)"]
        sh_lbls = [
            f"{profs_py[0]['gemv_share_pct']:.0f}% GEMV",
            f"{profs_py[1]['gemv_share_pct']:.0f}% GEMV",
            f"{profs_cpp[0]['gemv_share_pct']:.0f}% GEMV",
            f"{profs_cpp[1]['gemv_share_pct']:.0f}% GEMV",
        ]
    else:
        profs_py = [res["part_d"]["ctx_4096"], res["part_d"]["ctx_131072"]]
        px = np.arange(2)
        gemv_v = [p["gemv_ms"] for p in profs_py]
        d23_v = [p["door2_ms"] + p["door3_ms"] for p in profs_py]
        oth_v = [p["attn_norm_rope_dispatch_ms"] for p in profs_py]
        tots = [p["total_hooked_ms_per_tok"] for p in profs_py]
        lbls = ["ctx = 4,096", "ctx = 131,072"]
        sh_lbls = [f"{p['gemv_share_pct']:.0f}% GEMV" for p in profs_py]

    axes[1].bar(px, gemv_v, width=0.5, color="#1f77b4", label="225x Linear W4A16 GEMV")
    axes[1].bar(px, d23_v, width=0.5, bottom=gemv_v, color="#ff7f0e", label="Door 2 Flush + Door 3 C2 Readout")
    axes[1].bar(px, oth_v, width=0.5, bottom=[g + d for g, d in zip(gemv_v, d23_v)], color="#9467bd", label="Local Attn + Norm/RoPE/SwiGLU (+Dispatch)")
    for idx_b, (tot, sh) in enumerate(zip(tots, sh_lbls)):
        axes[1].text(idx_b, tot + 3.0, f"{tot:.1f} ms\n({sh})", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(lbls)
    axes[1].set_ylim(0, max(tots) * 1.25)
    axes[1].set_title("Decode Latency Profile: Python+CUDA vs Full C++/CUDA Fused")
    axes[1].set_ylabel("Milliseconds / Token (ms)")
    axes[1].legend(fontsize=7.8)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_end2end_decode_tps_128k.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Dir 7: SM 6.1 CUDA W4A16 Fused GEMV Benchmark")
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/long_bench_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir7_cuda_w4a16_gemv"))
    parser.add_argument("--reuse-baseline-json", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    guard = memory_guard.install_memory_guard()
    print(f"GPU: {torch.cuda.get_device_name(0)} | Dynamic VRAM Cap: {guard.vram_cap_info}", flush=True)

    prior = None
    if args.reuse_baseline_json is not None and args.reuse_baseline_json.exists():
        prior = json.loads(args.reuse_baseline_json.read_text())
        print(f"[Reuse] Loaded baseline Part A/B/C/D from {args.reuse_baseline_json}", flush=True)

    if prior is not None:
        part_a = prior["part_a"]
    else:
        print("\n=== Part A: Standalone SM 6.1 Kernel Roofline ===", flush=True)
        part_a = bench_part_a_roofline(device)

    tok = load_tokenizer(args.model_dir)
    pg_docs, _ = load_long_bench_documents(args.cache_dir, tok)
    filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))

    if prior is not None:
        std_pt = prior["part_c"]["standard_pytorch"]
        std_cu = prior["part_c"]["standard_cuda"]
    else:
        print("\n=== Part C (Standard 4-bit): PyTorch vs CUDA GEMV ===", flush=True)
        std_model = Llama31Model4Bit.from_mlx_dir(
            args.model_dir, mode="standard", tcfg=ThreeDoorConfig(compute_dtype=torch.float16, use_cuda_gemv=False), device=device
        )
        std_pt = benchmark_end2end_tps(std_model, filler_city, [512, 2048, 4096, 8192, 16384], device, chunk_size=args.chunk_size)
        std_model.set_cuda_gemv(True)
        std_cu = benchmark_end2end_tps(std_model, filler_city, [512, 2048, 4096, 8192, 16384], device, chunk_size=args.chunk_size)
        del std_model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== Part B & C (Three-Door DSC Zero-Awakening S=2048, sink=4) ===", flush=True)
    tcfg_dsc = ThreeDoorConfig(
        compute_dtype=torch.float16,
        window_size=256,
        sink_size=4,
        c2_slots=2048,
        c2_dedup=True,
        door2_imp_weight=1.0,
        door3_exact_passthrough=True,
        use_cuda_gemv=True,
    )
    dsc_model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="three_door", tcfg=tcfg_dsc, device=device)
    dsc_model.calibrate_door1_median(torch.tensor([pg_docs[0]["ids"][:512]], dtype=torch.long))
    dsc_model.calibrate_spike_guard_threshold(100.0)

    if prior is not None:
        parity_pt = prior["part_b_parity"]["pytorch"]
        parity_cu = prior["part_b_parity"]["cuda_gemv"]
        dsc_pt = prior["part_c"]["dsc_pytorch"]
        dsc_cu = prior["part_c"]["dsc_cuda"]
        prof_4k = prior["part_d"]["ctx_4096"]
        prof_128k = prior["part_d"]["ctx_131072"]
    else:
        print("\n[Part B] Numerical Parity (PyTorch vs CUDA GEMV):", flush=True)
        dsc_model.set_cuda_gemv(False)
        parity_pt = eval_real_8b_parity(dsc_model, tok, pg_docs[0]["ids"], filler_city, device)
        print(f"  PyTorch:   {parity_pt}", flush=True)

        dsc_model.set_cuda_gemv(True)
        parity_cu = eval_real_8b_parity(dsc_model, tok, pg_docs[0]["ids"], filler_city, device)
        print(f"  CUDA GEMV: {parity_cu}", flush=True)

        print("\n[Part C] Three-Door DSC PyTorch Baseline (512, 4096, 131072):", flush=True)
        dsc_model.set_cuda_gemv(False)
        dsc_pt = benchmark_end2end_tps(dsc_model, filler_city, [512, 4096, 131072], device, chunk_size=args.chunk_size, warmup_dec=2, timed_dec=16)

        print("\n[Part C] Three-Door DSC Python+CUDA GEMV Sweep (512..131072):", flush=True)
        dsc_model.set_cuda_gemv(True)
        dsc_cu = benchmark_end2end_tps(
            dsc_model, filler_city, [512, 2048, 4096, 8192, 16384, 32768, 65536, 131072], device, chunk_size=args.chunk_size
        )

        print("\n[Part D] Python+CUDA Decode Latency Profile (ctx=4096 & 131072):", flush=True)
        prof_4k = profile_decode_components(dsc_model, filler_city, 4096, device, chunk_size=args.chunk_size)
        prof_128k = profile_decode_components(dsc_model, filler_city, 131072, device, chunk_size=args.chunk_size)

    dsc_model.set_cuda_gemv(True)
    print("\n[Part B - Phase 2B] Full C++/CUDA Fused Decode Parity & City 4K K=4 NIAH:", flush=True)
    parity_cpp = eval_cpp_fused_parity(dsc_model, tok, pg_docs[0]["ids"], filler_city, device, chunk_size=args.chunk_size)
    print(f"  C++ Fused Parity: {parity_cpp}", flush=True)

    print("\n[Part C - Phase 2B] Three-Door Full C++/CUDA Fused Sweep (512..131072, 128 dec tokens):", flush=True)
    dsc_cpp_fused = benchmark_cpp_fused_tps(
        dsc_model, filler_city, [512, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        device, chunk_size=args.chunk_size, warmup_dec=4, timed_dec=128
    )

    print("\n[Part D - Phase 2B] Full C++/CUDA Fused Latency Profile (ctx=4096 & 131072):", flush=True)
    prof_cpp_4k = profile_cpp_fused_components(dsc_model, filler_city, 4096, device, chunk_size=args.chunk_size)
    print(f"  ctx=4096:   {prof_cpp_4k}", flush=True)
    prof_cpp_128k = profile_cpp_fused_components(dsc_model, filler_city, 131072, device, chunk_size=args.chunk_size)
    print(f"  ctx=131072: {prof_cpp_128k}", flush=True)

    summary = {
        "hardware": {"gpu": torch.cuda.get_device_name(0), "spec_gbps": SPEC_GBPS, "measured_d2d_gbps": MEASURED_D2D_GBPS},
        "part_a": part_a,
        "part_b_parity": {"pytorch": parity_pt, "cuda_gemv": parity_cu, "cpp_fused": parity_cpp},
        "part_c": {
            "standard_pytorch": std_pt,
            "standard_cuda": std_cu,
            "dsc_pytorch": dsc_pt,
            "dsc_cuda": dsc_cu,
            "dsc_cpp_fused": dsc_cpp_fused,
        },
        "part_d": {"ctx_4096": prof_4k, "ctx_131072": prof_128k},
        "part_d_cpp_fused": {"ctx_4096": prof_cpp_4k, "ctx_131072": prof_cpp_128k},
    }
    (args.out_dir / "dir7_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    plot_figures(args.out_dir, summary)
    print(f"\n[Done] Dir 7 CUDA GEMV + Phase 2B C++ Fused results & plots saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
