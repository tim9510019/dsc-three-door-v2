#!/usr/bin/env python3
"""Gate 3 Verification for Direction 8 Upgrade 3:
Module XII Native Rust C-ABI Holographic Guard + Snapshot-Free Multi-Turn Rollback
on Real Meta-Llama-3.1-8B-Instruct-4bit (GTX 1080 Ti).

Tests:
  3A: Standalone 1000-iter Rust C-ABI microbenchmark (us) & 48-bit FP16x3 self-healing.
  3B: City 4K K=4 live dual C2 tamper (65504 & NaN) -> degraded NIAH -> Rust bit-exact heal -> 4/4 (100%).
  3C: 16K multi-turn branching rollback (ALPHA -> rollback -> BRAVO -> rollback -> replay diff=0.0).
  3D: 4K & 128K 128-token sustained decode TPS overhead (Guard OFF vs ON) & step_profiled breakdown.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import memory_guard  # Configures PYTORCH_CUDA_ALLOC_CONF before torch import
import numpy as np
import pyarrow.parquet as pq
import torch

from three_door_dsc_engine import (
    Llama31Model4Bit,
    ThreeDoorConfig,
    peak_vram_mb,
    reset_peak_vram,
)
from rust_holographic_guard import run_standalone_microbenchmark
from w4a16_cuda_ops import ThreeDoorFastDecodeSession
from run_dir5_three_door_llama31_8b import (
    CITY_GUIDE_BLOCKS,
    decode_ids,
    encode_ids,
    load_tokenizer,
)
from run_dir6_long_bench import build_multi_needle_haystack


def load_pg19_calibration_ids(cache_dir: Path, tok, n_tokens: int = 512) -> List[int]:
    """Load only the first 512 calibration tokens from PG19 row 37 without tokenizing full corpus."""
    pg_tbl = pq.read_table(cache_dir / "pg19_test_0000.parquet", columns=["text"])
    txt = pg_tbl["text"][37].as_py()[:8192]
    return encode_ids(tok, txt, add_bos=True)[:n_tokens]


def _decode_key_in_session(
    sess: ThreeDoorFastDecodeSession,
    tok,
    key: str,
    code: str,
    max_gen: int = 12,
) -> Dict[str, object]:
    q_txt = f"\n問題：請告訴我安全通道 {key} 的最終通關密語。\n回答：安全通道 {key} 的最終通關密語為："
    q_ids = encode_ids(tok, q_txt)
    lg_last = None
    for qtok in q_ids:
        lg_last = sess.step(qtok)
    first_logits = lg_last[:, -1, :].detach().float().cpu().clone()
    next_id = int(lg_last[:, -1, :].argmax(dim=-1).item())
    gen_toks = [next_id]
    for _ in range(max_gen - 1):
        lg_d = sess.step(next_id)
        next_id = int(lg_d[:, -1, :].argmax(dim=-1).item())
        gen_toks.append(next_id)
        pred_s = decode_ids(tok, gen_toks)
        if len(pred_s.strip()) >= len(code) + 2:
            break
    pred_str = decode_ids(tok, gen_toks)
    return {
        "key": key,
        "code": code,
        "pred": pred_str[:32],
        "hit": bool(code in pred_str),
        "first_logits": first_logits,
    }


def _eval_city_k4_with_rollback(
    sess: ThreeDoorFastDecodeSession,
    tok,
    pairs: List[tuple],
) -> Dict[str, object]:
    hits = 0
    details = []
    for key, code, _ in pairs:
        sess.mark_turn()
        res = _decode_key_in_session(sess, tok, key, code)
        sess.rollback_to_mark()
        hits += int(res["hit"])
        details.append({"key": key, "code": code, "pred": res["pred"], "hit": res["hit"]})
    return {
        "hits": hits,
        "recall": hits / float(len(pairs)),
        "details": details,
    }


@torch.no_grad()
def run_test_3b_tamper_heal(
    model: Llama31Model4Bit,
    tok,
    filler_city: List[int],
    chunk_size: int = 256,
) -> Dict[str, object]:
    print("\n=== Test 3B: City 4K K=4 Live Dual C2 Tamper -> Bit-Exact Heal ===", flush=True)
    rng = random.Random(100 + 4096 + 4 * 31)
    prefix_ids, pairs, prefix_len = build_multi_needle_haystack(
        tok, filler_city, 4096, 4, rng=rng, min_after_last=320
    )
    _, prefix_st = model.forward_logits(prefix_ids, last_only=True, chunk_size=chunk_size)

    sess = ThreeDoorFastDecodeSession(
        model,
        base_states=prefix_st,
        pos_start=prefix_len,
        flush_stride=64,
        enable_door1_guard=True,
        enable_holographic_guard=True,
        take_ownership=True,
    )
    del prefix_st
    gc.collect()

    clean_res = _eval_city_k4_with_rollback(sess, tok, pairs)
    print(f"  [3B] Clean City 4K K=4: {clean_res['hits']}/4 ({clean_res['recall']*100:.1f}%)", flush=True)

    _, clean_pages = sess._extract_anchor_pages()
    clean_pages_ref = clean_pages.copy()

    # Attack 1: Finite extreme C2 corruption (65504.0 across head-0 k&v anchors in all 32 layers)
    sess.enable_holographic_guard = False
    n_cor_fin = sess.inject_c2_tamper_for_test(corrupt_val=65504.0)
    tamp_fin_res = _eval_city_k4_with_rollback(sess, tok, pairs)
    print(
        f"  [3B] Tampered (65504.0, unhealed): {tamp_fin_res['hits']}/4 ({tamp_fin_res['recall']*100:.1f}%)",
        flush=True,
    )

    sess.enable_holographic_guard = True
    healed_fin = sess.verify_and_heal_c2()
    _, healed_fin_pages = sess._extract_anchor_pages()
    diff_fin = float(np.max(np.abs(clean_pages_ref.astype(np.float32) - healed_fin_pages.astype(np.float32))))
    exact_fin = bool(np.array_equal(clean_pages_ref.view(np.uint16), healed_fin_pages.view(np.uint16)))
    post_fin_res = _eval_city_k4_with_rollback(sess, tok, pairs)
    print(
        f"  [3B] Post-Heal (65504.0): healed_words={healed_fin}, max_abs_diff={diff_fin:.6f}, "
        f"u16_exact={exact_fin}, NIAH={post_fin_res['hits']}/4",
        flush=True,
    )

    # Attack 2: Non-finite NaN bit-flip corruption across head-0 k&v anchors in all 32 layers
    sess.enable_holographic_guard = False
    n_cor_nan = sess.inject_c2_tamper_for_test(corrupt_val=float("nan"))
    tamp_nan_res = _eval_city_k4_with_rollback(sess, tok, pairs)
    print(
        f"  [3B] Tampered (NaN, unhealed): {tamp_nan_res['hits']}/4 ({tamp_nan_res['recall']*100:.1f}%)",
        flush=True,
    )

    sess.enable_holographic_guard = True
    t_h0 = time.perf_counter()
    healed_nan = sess.verify_and_heal_c2()
    heal_nan_us = (time.perf_counter() - t_h0) * 1e6
    _, healed_nan_pages = sess._extract_anchor_pages()
    diff_nan = float(np.max(np.abs(clean_pages_ref.astype(np.float32) - healed_nan_pages.astype(np.float32))))
    exact_nan = bool(np.array_equal(clean_pages_ref.view(np.uint16), healed_nan_pages.view(np.uint16)))
    post_nan_res = _eval_city_k4_with_rollback(sess, tok, pairs)
    print(
        f"  [3B] Post-Heal (NaN): healed_words={healed_nan}, heal_us={heal_nan_us:.1f}us, "
        f"max_abs_diff={diff_nan:.6f}, u16_exact={exact_nan}, NIAH={post_nan_res['hits']}/4",
        flush=True,
    )

    sess.close()
    del sess, prefix_ids
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "prefix_len": prefix_len,
        "clean": clean_res,
        "tamper_65504": {
            "corrupted_scalars": n_cor_fin,
            "unhealed": tamp_fin_res,
            "healed_u64_words": healed_fin,
            "max_abs_diff": diff_fin,
            "u16_bit_exact": exact_fin,
            "post_heal": post_fin_res,
        },
        "tamper_nan": {
            "corrupted_scalars": n_cor_nan,
            "unhealed": tamp_nan_res,
            "healed_u64_words": healed_nan,
            "heal_latency_us": round(heal_nan_us, 2),
            "max_abs_diff": diff_nan,
            "u16_bit_exact": exact_nan,
            "post_heal": post_nan_res,
        },
    }


@torch.no_grad()
def run_test_3c_branching_rollback(
    model: Llama31Model4Bit,
    tok,
    filler_city: List[int],
    chunk_size: int = 256,
) -> Dict[str, object]:
    print("\n=== Test 3C: 16K Multi-Turn Branching Rollback (ALPHA -> rollback -> BRAVO -> replay) ===", flush=True)
    rng = random.Random(100 + 16384 + 4 * 31)
    prefix_ids, pairs, prefix_len = build_multi_needle_haystack(
        tok, filler_city, 16384, 4, rng=rng, min_after_last=320
    )
    _, prefix_st = model.forward_logits(prefix_ids, last_only=True, chunk_size=chunk_size)
    sess = ThreeDoorFastDecodeSession(
        model,
        base_states=prefix_st,
        pos_start=prefix_len,
        flush_stride=64,
        enable_door1_guard=True,
        enable_holographic_guard=True,
        take_ownership=True,
    )
    del prefix_st
    gc.collect()

    key_a, code_a, _ = pairs[0]
    key_b, code_b, _ = pairs[1]

    # Branch A
    sess.mark_turn()
    res_a = _decode_key_in_session(sess, tok, key_a, code_a)
    t_rb0 = time.perf_counter()
    rewound_a = sess.rollback_to_mark()
    rollback_a_us = (time.perf_counter() - t_rb0) * 1e6
    pos_after_rb_a = sess.pos
    kern_step_a = sess.holo_guard.turn_kernel.step

    # Branch B
    sess.mark_turn()
    res_b = _decode_key_in_session(sess, tok, key_b, code_b)
    t_rb1 = time.perf_counter()
    rewound_b = sess.rollback_to_mark()
    rollback_b_us = (time.perf_counter() - t_rb1) * 1e6
    pos_after_rb_b = sess.pos
    kern_step_b = sess.holo_guard.turn_kernel.step

    # Replay Branch A identically to prove 0.0000 bit-exact state rollback across 16K context
    sess.mark_turn()
    res_a_replay = _decode_key_in_session(sess, tok, key_a, code_a)
    sess.rollback_to_mark()
    replay_logits_diff = float((res_a["first_logits"] - res_a_replay["first_logits"]).abs().max().item())
    replay_pred_exact = bool(res_a["pred"] == res_a_replay["pred"])

    print(
        f"  [3C] Branch A ({key_a}={code_a}) -> pred='{res_a['pred']}' hit={res_a['hit']} | "
        f"rb={rollback_a_us:.1f}us (rewound {rewound_a} steps, kern_step={kern_step_a})",
        flush=True,
    )
    print(
        f"  [3C] Branch B ({key_b}={code_b}) -> pred='{res_b['pred']}' hit={res_b['hit']} | "
        f"rb={rollback_b_us:.1f}us (rewound {rewound_b} steps, kern_step={kern_step_b})",
        flush=True,
    )
    print(
        f"  [3C] Replay A diff={replay_logits_diff:.6f}, pred_exact={replay_pred_exact}",
        flush=True,
    )

    sess.close()
    del sess, prefix_ids
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "prefix_len": prefix_len,
        "branch_a": {"key": key_a, "code": code_a, "pred": res_a["pred"], "hit": res_a["hit"], "rewound_steps": rewound_a, "rollback_us": round(rollback_a_us, 2), "pos_after_rb": pos_after_rb_a, "kernel_step": kern_step_a},
        "branch_b": {"key": key_b, "code": code_b, "pred": res_b["pred"], "hit": res_b["hit"], "rewound_steps": rewound_b, "rollback_us": round(rollback_b_us, 2), "pos_after_rb": pos_after_rb_b, "kernel_step": kern_step_b},
        "replay_max_logits_diff": replay_logits_diff,
        "replay_pred_exact": replay_pred_exact,
    }


@torch.no_grad()
def run_test_3d_tps_overhead(
    model: Llama31Model4Bit,
    filler_city: List[int],
    device: torch.device,
    chunk_size: int = 256,
    warmup_dec: int = 8,
    timed_dec: int = 128,
) -> Dict[str, object]:
    print("\n=== Test 3D: 4K & 128K Decode TPS Overhead (Rust Guard OFF vs ON) ===", flush=True)
    results = {}
    for ctx in [4096, 131072]:
        rep = (ctx // len(filler_city)) + 1
        ids = torch.tensor([(filler_city * rep)[:ctx]], dtype=torch.long, device=device)
        reset_peak_vram()
        logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
        first_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        del ids, logits
        torch.cuda.empty_cache()

        ctx_runs = {}
        for guard_flag, label in [(False, "guard_off"), (True, "guard_on")]:
            reset_peak_vram()
            sess = ThreeDoorFastDecodeSession(
                model,
                base_states=states,
                pos_start=ctx,
                flush_stride=64,
                enable_door1_guard=True,
                enable_holographic_guard=guard_flag,
                take_ownership=guard_flag,
            )
            if guard_flag:
                states = None
                gc.collect()
            nt = first_tok
            for _ in range(warmup_dec):
                sl = sess.step(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(timed_dec):
                sl = sess.step(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            dec_s = max(time.perf_counter() - t0, 1e-6)
            dec_tps = timed_dec / dec_s
            ms_per_tok = 1000.0 / dec_tps
            pk = peak_vram_mb()

            # 64-token profiled breakdown (covering 1 flush cycle)
            prof_rows = []
            for _ in range(64):
                sl, p = sess.step_profiled(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
                prof_rows.append(p)
            torch.cuda.synchronize()

            ctx_runs[label] = {
                "decode_tps": round(dec_tps, 3),
                "ms_per_tok": round(ms_per_tok, 3),
                "peak_vram_mb": round(pk, 1),
                "guard_stats": dict(sess.guard_stats),
                "profile_means_ms": {
                    k: round(float(np.mean([r[k] for r in prof_rows])), 4)
                    for k in prof_rows[0].keys()
                },
            }
            sess.close()
            del sess
            gc.collect()
            torch.cuda.empty_cache()

        off_tps = ctx_runs["guard_off"]["decode_tps"]
        on_tps = ctx_runs["guard_on"]["decode_tps"]
        off_ms = ctx_runs["guard_off"]["ms_per_tok"]
        on_ms = ctx_runs["guard_on"]["ms_per_tok"]
        overhead_pct = ((on_ms - off_ms) / off_ms) * 100.0
        ctx_runs["overhead_pct"] = round(overhead_pct, 3)
        ctx_runs["delta_ms_per_tok"] = round(on_ms - off_ms, 3)
        results[str(ctx)] = ctx_runs
        print(
            f"  [3D] ctx={ctx:6d} | OFF={off_tps:.2f} tok/s ({off_ms:.2f} ms) | "
            f"ON={on_tps:.2f} tok/s ({on_ms:.2f} ms) | Overhead={overhead_pct:+.2f}% | "
            f"Guard_ms={ctx_runs['guard_on']['profile_means_ms']['holo_guard_ms']:.4f} ms | "
            f"VRAM={ctx_runs['guard_on']['peak_vram_mb']:.1f} MB",
            flush=True,
        )
        del states
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 3: Rust C-ABI Holographic Guard Verification")
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/long_bench_cache"))
    parser.add_argument("--out-json", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/gate3_rust_guard.json"))
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out_json.with_name(f"{args.out_json.stem}_partial.json")
    device = torch.device("cuda")
    guard = memory_guard.install_memory_guard(
        max_rss_gb=32.0,
        hard_rss_gb=48.0,
        min_sys_avail_gb=16.0,
        hard_min_sys_avail_gb=10.0,
        hard_vram_limit_mb=8500.0,
        wddm_headroom_mb=1024.0,
        soft_vram_reclaim_mb=7200.0,
    )
    print(f"GPU: {torch.cuda.get_device_name(0)} | Dynamic VRAM Cap: {guard.vram_cap_info}", flush=True)

    summary: Dict[str, object] = {"gpu": torch.cuda.get_device_name(0)}
    try:
        print("=== Test 3A: Standalone Rust C-ABI Microbenchmark ===", flush=True)
        test_3a = run_standalone_microbenchmark(1000)
        print(json.dumps(test_3a, indent=2), flush=True)
        summary["test_3a_rust_microbench"] = test_3a
        partial_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        guard.checkpoint("after_3A", force_reclaim=True)

        tok = load_tokenizer(args.model_dir)
        cal_ids = load_pg19_calibration_ids(args.cache_dir, tok, n_tokens=512)
        filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))

        tcfg = ThreeDoorConfig(
            compute_dtype=torch.float16,
            window_size=256,
            sink_size=4,
            c2_slots=2048,
            c2_dedup=True,
            door2_imp_weight=1.0,
            door3_exact_passthrough=True,
            use_cuda_gemv=True,
            door1_mode="cayley_xi",
            door2_mode="ssb_holo",
        )
        model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="three_door", tcfg=tcfg, device=device)
        model.calibrate_door1_median(torch.tensor([cal_ids], dtype=torch.long))
        model.calibrate_spike_guard_threshold(100.0)
        guard.checkpoint("after_model_load", force_reclaim=True)

        test_3b = run_test_3b_tamper_heal(model, tok, filler_city, chunk_size=args.chunk_size)
        summary["test_3b_tamper_heal_city_4k_k4"] = test_3b
        partial_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        guard.checkpoint("after_3B", force_reclaim=True)

        test_3c = run_test_3c_branching_rollback(model, tok, filler_city, chunk_size=args.chunk_size)
        summary["test_3c_branching_rollback_16k"] = test_3c
        partial_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        guard.checkpoint("after_3C", force_reclaim=True)

        test_3d = run_test_3d_tps_overhead(model, filler_city, device, chunk_size=args.chunk_size)
        summary["test_3d_tps_overhead"] = test_3d
        guard.checkpoint("after_3D", force_reclaim=True)

        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"\n[Gate 3 Complete] Saved to {args.out_json}", flush=True)
    finally:
        guard.stop()


if __name__ == "__main__":
    main()
