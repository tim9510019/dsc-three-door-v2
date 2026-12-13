#!/usr/bin/env python3
"""Direction 9 (Ideal Three-Door V2) Master Benchmark & Plotter.

Phases:
  --phase gate9a_9c_9d : Gate 9C (Cayley spikes), Gate 9A (<=8K lossless + full 64K/16K PPL
                         + PG19 4K/8K K=4 + City 4K K=4), Gate 9D (8-stripe multi-head
                         Rolling-ECC Tamper->Heal + 16K Rollback + 4K/128K Async Guard TPS).
  --phase gate9b_long_niah : Gate 9B (PG19 16K/32K K=4, City 16K K=8, 32K K=4/8, 64K/128K K=4,
                             Single-10% 4K..128K with S=4096 Adaptive SSB + CPU C3 Recall).
  --phase plot : Merge phase JSONs into dir9_results.json and render 3 figures.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import memory_guard  # Must precede torch import
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from three_door_dsc_engine import (
    Llama31Model4Bit,
    ThreeDoorConfig,
    compute_rope_cos_sin,
    peak_vram_mb,
    reset_peak_vram,
)
from w4a16_cuda_ops import ThreeDoorFastDecodeSession, _transfer_layer_state
from run_dir5_three_door_llama31_8b import (
    CITY_GUIDE_BLOCKS,
    CLEAN_CORPUS_TEXTS,
    decode_ids,
    encode_ids,
    evaluate_niah_case,
    load_tokenizer,
)
from run_dir6_long_bench import (
    BUCKET_EDGES,
    aggregate_doc_metrics,
    build_multi_needle_haystack,
    evaluate_multi_needle_case,
    evaluate_streaming_doc_ppl,
    load_long_bench_documents,
)


def _v2_config(enable_c3: bool = True) -> ThreeDoorConfig:
    return ThreeDoorConfig(
        compute_dtype=torch.float16,
        window_size=256,
        sink_size=4,
        c2_slots=4096,
        c2_exact_cap=8192,
        c2_dedup=True,
        door2_imp_weight=1.0,
        door3_exact_passthrough=True,
        use_cuda_gemv=True,
        door1_mode="cayley_xi",
        door2_mode="v2_elastic",
        door2_adaptive_ssb=True,
        door2_per_head_weight=0.50,
        door2_val_protect=True,
        enable_c3_archive=enable_c3,
        c3_recall_slots=256,
        c3_recall_max_chunk=128,
    )


@torch.no_grad()
def eval_gate9c_spikes(model: Llama31Model4Bit, tok, device: torch.device) -> Dict[str, object]:
    print("\n=== Gate 9C: Clean/Wiki PPL & Module XI Cayley Extreme Spikes ===", flush=True)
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
        losses_c.append(float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1)).item()))
    clean_ppl = float(np.exp(np.mean(losses_c)))

    spikes: Dict[str, object] = {}
    ids0 = torch.tensor([encode_ids(tok, CLEAN_CORPUS_TEXTS[0], add_bos=True)], dtype=torch.long, device=device)
    dtype = model.tcfg.compute_dtype
    inv_freq = model.inv_freq.to(device)
    cos, sin = compute_rope_cos_sin(inv_freq, 0, ids0.shape[1], dtype)
    for mult in (200.0, 10000.0, 50000.0):
        x = model.embed_tokens(ids0, dtype=dtype)
        med_norm = float(x.float().norm(dim=-1).median().item())
        burst = torch.ones(x.shape[-1], device=device, dtype=dtype)
        burst = burst / burst.float().norm().to(dtype) * (med_norm * mult)
        x[:, 6:10, :] = x[:, 6:10, :] + burst.view(1, 1, -1)

        model.door1_activations.zero_()
        x, n_trig = model._door1_anomaly_quarantine(x)
        st_sp = [None] * model.num_layers
        for li, layer in enumerate(model.layers):
            x, st_sp[li] = layer(x, cos, sin, st_sp[li], pos_start=0)
        lg = model.lm_head(model._final_norm(x))
        finite = bool(torch.isfinite(lg).all().item())
        if not finite:
            sp_ppl = float("inf")
        else:
            sl_sp = lg[:, 11:-1, :].float()
            tg_sp = ids0[:, 12:]
            ce_sp = float(F.cross_entropy(sl_sp.reshape(-1, sl_sp.shape[-1]), tg_sp.reshape(-1)).item())
            sp_ppl = float(np.exp(min(ce_sp, 40.0))) if np.isfinite(ce_sp) else float("inf")
        spikes[str(int(mult))] = {
            "ppl": sp_ppl,
            "finite": finite,
            "door1_triggers": int(n_trig),
        }
        print(f"  [Gate 9C] {int(mult):5d}x Spike PPL={sp_ppl:.2f} | finite={finite} | triggers={int(n_trig)}", flush=True)

    return {"wiki_ppl": wiki_ppl, "clean_ppl": clean_ppl, "spikes": spikes}


def _decode_key_in_session(sess: ThreeDoorFastDecodeSession, tok, key: str, code: str, max_gen: int = 12) -> Dict[str, object]:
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
        if len(decode_ids(tok, gen_toks).strip()) >= len(code) + 2:
            break
    pred_str = decode_ids(tok, gen_toks)
    return {"key": key, "code": code, "pred": pred_str[:32], "hit": bool(code in pred_str), "first_logits": first_logits}


def _eval_city_k4_with_rollback(sess: ThreeDoorFastDecodeSession, tok, pairs: List[tuple]) -> Dict[str, object]:
    hits = 0
    details = []
    for key, code, _ in pairs:
        sess.mark_turn()
        res = _decode_key_in_session(sess, tok, key, code)
        sess.rollback_to_mark()
        hits += int(res["hit"])
        details.append({"key": key, "code": code, "pred": res["pred"], "hit": res["hit"]})
    return {"hits": hits, "recall": hits / float(len(pairs)), "details": details}


@torch.no_grad()
def eval_gate9d_async_rolling_guard(
    model: Llama31Model4Bit,
    tok,
    filler_city: List[int],
    device: torch.device,
    chunk_size: int = 256,
) -> Dict[str, object]:
    print("\n=== Gate 9D: 8-Stripe Multi-Head Rolling-ECC + 16K Rollback + Async 4K/128K TPS ===", flush=True)
    # 1. Multi-head 8-stripe tamper -> heal on City 4K K=4
    rng4 = random.Random(100 + 4096 + 4 * 31)
    p4_ids, pairs4, p4_len = build_multi_needle_haystack(tok, filler_city, 4096, 4, rng=rng4, min_after_last=320)
    _, st4 = model.forward_logits(p4_ids, last_only=True, chunk_size=chunk_size)
    sess = ThreeDoorFastDecodeSession(
        model,
        base_states=st4,
        pos_start=p4_len,
        flush_stride=64,
        enable_door1_guard=True,
        enable_holographic_guard=True,
        take_ownership=True,
        guard_verify_stride=16,
        guard_rolling_stripes=8,
        guard_async=False,
    )
    del p4_ids, st4
    gc.collect()

    clean_res = _eval_city_k4_with_rollback(sess, tok, pairs4)
    print(f"  [9D-Tamper] Clean City 4K K=4: {clean_res['hits']}/4", flush=True)

    # Save clean reference across all 8 stripes
    clean_stripes = []
    for si in range(8):
        _, pg = sess._extract_anchor_pages(stripe_idx=si, sync=True)
        clean_stripes.append(pg.copy())

    sess.enable_holographic_guard = False
    n_cor = sess.inject_c2_multihead_tamper_for_test(corrupt_val=65504.0)
    tamp_res = _eval_city_k4_with_rollback(sess, tok, pairs4)
    print(f"  [9D-Tamper] Multi-Head Tampered (65504.0, {n_cor} scalars across 8 KV heads): {tamp_res['hits']}/4", flush=True)

    sess.enable_holographic_guard = True
    t_h0 = time.perf_counter()
    healed_words = sess.verify_and_heal_all_stripes()
    heal_us = (time.perf_counter() - t_h0) * 1e6
    max_diff = 0.0
    u16_exact = True
    for si in range(8):
        _, pg_h = sess._extract_anchor_pages(stripe_idx=si, sync=True)
        max_diff = max(max_diff, float(np.max(np.abs(clean_stripes[si].astype(np.float32) - pg_h.astype(np.float32)))))
        if not np.array_equal(clean_stripes[si].view(np.uint16), pg_h.view(np.uint16)):
            u16_exact = False
    post_res = _eval_city_k4_with_rollback(sess, tok, pairs4)
    print(f"  [9D-Tamper] Post-Heal: healed_words={healed_words}, heal_us={heal_us:.1f}us, diff={max_diff:.6f}, u16_exact={u16_exact}, NIAH={post_res['hits']}/4", flush=True)
    sess.close()
    del sess
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 16K Multi-Turn Branching Rollback
    rng16 = random.Random(100 + 16384 + 4 * 31)
    p16_ids, pairs16, p16_len = build_multi_needle_haystack(tok, filler_city, 16384, 4, rng=rng16, min_after_last=320)
    _, st16 = model.forward_logits(p16_ids, last_only=True, chunk_size=chunk_size)
    sess16 = ThreeDoorFastDecodeSession(
        model,
        base_states=st16,
        pos_start=p16_len,
        flush_stride=64,
        enable_door1_guard=True,
        enable_holographic_guard=True,
        take_ownership=True,
        guard_verify_stride=16,
        guard_rolling_stripes=8,
        guard_async=False,
    )
    del p16_ids, st16
    gc.collect()

    ka, ca, _ = pairs16[0]
    kb, cb, _ = pairs16[1]
    sess16.mark_turn()
    ra = _decode_key_in_session(sess16, tok, ka, ca)
    t_r0 = time.perf_counter()
    rwa = sess16.rollback_to_mark()
    rba_us = (time.perf_counter() - t_r0) * 1e6

    sess16.mark_turn()
    rb = _decode_key_in_session(sess16, tok, kb, cb)
    t_r1 = time.perf_counter()
    rwb = sess16.rollback_to_mark()
    rbb_us = (time.perf_counter() - t_r1) * 1e6

    sess16.mark_turn()
    ra2 = _decode_key_in_session(sess16, tok, ka, ca)
    sess16.rollback_to_mark()
    replay_diff = float((ra["first_logits"] - ra2["first_logits"]).abs().max().item())
    replay_exact = bool(ra["pred"] == ra2["pred"])
    print(f"  [9D-Rollback 16K] A({ka}) hit={ra['hit']} rb={rba_us:.1f}us | B({kb}) hit={rb['hit']} rb={rbb_us:.1f}us | diff={replay_diff:.6f} exact={replay_exact}", flush=True)
    sess16.close()
    del sess16
    gc.collect()
    torch.cuda.empty_cache()

    # 3. 4K & 128K Decode TPS (Guard OFF vs Async Rolling Guard ON: stride=8, stripes=8)
    tps_res = {}
    for ctx in (4096, 131072):
        rep = (ctx // len(filler_city)) + 1
        ids = torch.tensor([(filler_city * rep)[:ctx]], dtype=torch.long, device=device)
        reset_peak_vram()
        logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
        first_tok = int(logits[:, -1, :].argmax(dim=-1).item())
        del ids, logits
        torch.cuda.empty_cache()

        cpu_backup = [_transfer_layer_state(s, torch.device("cpu"), clone=True) for s in states]
        ctx_runs = {}
        for g_flag, label in ((False, "guard_off"), (True, "async_rolling_guard_on")):
            if g_flag:
                run_states = [_transfer_layer_state(s, device, clone=False) for s in cpu_backup]
                del cpu_backup
                gc.collect()
            else:
                run_states = states
                states = None
            reset_peak_vram()
            s_tps = ThreeDoorFastDecodeSession(
                model,
                base_states=run_states,
                pos_start=ctx,
                flush_stride=64,
                enable_door1_guard=True,
                enable_holographic_guard=g_flag,
                take_ownership=True,
                guard_verify_stride=8,
                guard_rolling_stripes=8,
                guard_async=True,
            )
            run_states = None
            gc.collect()
            nt = first_tok
            for _ in range(16):
                sl = s_tps.step(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(128):
                sl = s_tps.step(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize()
            dec_s = max(time.perf_counter() - t0, 1e-6)
            dec_tps = 128.0 / dec_s
            ms_tok = 1000.0 / dec_tps

            profs = []
            for _ in range(64):
                sl, pr = s_tps.step_profiled(nt)
                nt = int(sl[:, -1, :].argmax(dim=-1).item())
                profs.append(pr)
            prof_means = {k: round(sum(p[k] for p in profs) / len(profs), 4) for k in profs[0]}

            pk = peak_vram_mb()
            ctx_runs[label] = {
                "decode_tps": round(dec_tps, 3),
                "ms_per_tok": round(ms_tok, 3),
                "peak_vram_mb": round(pk, 1),
                "guard_stats": dict(s_tps.guard_stats),
                "profile_means_ms": prof_means,
            }
            s_tps.close()
            del s_tps
            gc.collect()
            torch.cuda.empty_cache()

        off_ms = ctx_runs["guard_off"]["ms_per_tok"]
        on_ms = ctx_runs["async_rolling_guard_on"]["ms_per_tok"]
        ovh_pct = ((on_ms - off_ms) / off_ms) * 100.0
        ctx_runs["overhead_pct"] = round(ovh_pct, 3)
        ctx_runs["delta_ms_per_tok"] = round(on_ms - off_ms, 3)
        tps_res[str(ctx)] = ctx_runs
        print(
            f"  [9D-TPS] ctx={ctx:6d} | OFF={ctx_runs['guard_off']['decode_tps']:.2f} tok/s ({off_ms:.2f} ms) | "
            f"AsyncON={ctx_runs['async_rolling_guard_on']['decode_tps']:.2f} tok/s ({on_ms:.2f} ms) | "
            f"Overhead={ovh_pct:+.2f}% | VRAM={ctx_runs['async_rolling_guard_on']['peak_vram_mb']:.1f} MB",
            flush=True,
        )

    return {
        "multihead_tamper_heal": {
            "corrupted_scalars": n_cor,
            "clean_hits": clean_res["hits"],
            "unhealed_hits": tamp_res["hits"],
            "healed_u64_words": healed_words,
            "heal_latency_us": round(heal_us, 2),
            "max_abs_diff": max_diff,
            "u16_bit_exact": u16_exact,
            "post_heal_hits": post_res["hits"],
        },
        "rollback_16k": {
            "branch_a": {"key": ka, "hit": ra["hit"], "rollback_us": round(rba_us, 2), "rewound_steps": rwa},
            "branch_b": {"key": kb, "hit": rb["hit"], "rollback_us": round(rbb_us, 2), "rewound_steps": rwb},
            "replay_max_logits_diff": replay_diff,
            "replay_pred_exact": replay_exact,
        },
        "guard_mode": "batched_strided_8stripe_wddm_safe",
        "tps_overhead": tps_res,
    }


def run_phase_gate9a_9c_9d(
    model_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    chunk_size: int,
    reuse_partial: bool = False,
    refresh_9c_8k_9d: bool = False,
) -> None:
    guard = memory_guard.install_memory_guard(
        max_rss_gb=32.0, hard_rss_gb=48.0, min_sys_avail_gb=16.0, hard_min_sys_avail_gb=10.0,
        hard_vram_limit_mb=8500.0, wddm_headroom_mb=1024.0, soft_vram_reclaim_mb=7200.0,
    )
    out_file = out_dir / "dir9_phase1_9a_9c_9d.json"
    partial = out_dir / "dir9_phase1_9a_9c_9d_partial.json"
    prev_out = json.loads(out_file.read_text()) if (refresh_9c_8k_9d and out_file.exists()) else {}
    prev_p = json.loads(partial.read_text()) if (reuse_partial and partial.exists()) else {}
    device = torch.device("cuda")
    try:
        tok = load_tokenizer(model_dir)
        pg_docs, gov_docs = load_long_bench_documents(cache_dir, tok)
        filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))
        pg_book0_ids = pg_docs[0]["ids"]
        filler_pg19 = pg_book0_ids[70000:110000] if len(pg_book0_ids) > 110000 else pg_docs[1]["ids"][:40000]

        tcfg = _v2_config(enable_c3=True)
        model = Llama31Model4Bit.from_mlx_dir(model_dir, mode="three_door", tcfg=tcfg, device=device)
        model.calibrate_door1_median(torch.tensor([pg_docs[0]["ids"][:512]], dtype=torch.long))
        model.calibrate_spike_guard_threshold(100.0)
        guard.checkpoint("after_model_load", force_reclaim=True)

        res: Dict[str, object] = {"config": {"c2_slots": tcfg.c2_slots, "c2_exact_cap": tcfg.c2_exact_cap}}

        if refresh_9c_8k_9d and "gate9a_short_and_ppl" in prev_out:
            res["gate9c_spikes"] = eval_gate9c_spikes(model, tok, device)
            guard.checkpoint("after_9C_refresh", force_reclaim=True)

            g9a = dict(prev_out["gate9a_short_and_ppl"])
            r4k = g9a["pg19_niah_short"][0]
            print("\n=== Gate 9A Refresh: PG19 8K K=4 under unified c2_exact_cap=8192 ===", flush=True)
            r8k = evaluate_multi_needle_case(model, tok, filler_pg19, "pg19", 8192, 4, device, chunk_size=chunk_size)
            print(f"  [9A PG19 NIAH] ctx=8192 K=4 -> {r8k.get('hits', 0)}/4 ({r8k.get('per_needle_recall', 0)*100:.1f}%) | status={r8k.get('status')} | VRAM={r8k.get('peak_vram_mb', 0):.1f}", flush=True)
            g9a["pg19_niah_short"] = [r4k, r8k]
            res["gate9a_short_and_ppl"] = g9a
            guard.checkpoint("after_8k_refresh", force_reclaim=True)

            res["gate9d_async_rolling_guard"] = eval_gate9d_async_rolling_guard(model, tok, filler_city, device, chunk_size=chunk_size)
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            print(f"\n[Done Phase 1 Refresh] Saved to {out_file}", flush=True)
            return

        if "gate9c_spikes" in prev_p:
            res["gate9c_spikes"] = prev_p["gate9c_spikes"]
            print("[Reuse] Loaded gate9c_spikes from partial JSON", flush=True)
        else:
            res["gate9c_spikes"] = eval_gate9c_spikes(model, tok, device)
            partial.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            guard.checkpoint("after_9C", force_reclaim=True)

        if "gate9a_short_and_ppl" in prev_p and all(r.get("status") == "OK" for r in prev_p["gate9a_short_and_ppl"].get("pg19_niah_short", [])):
            res["gate9a_short_and_ppl"] = prev_p["gate9a_short_and_ppl"]
            print("[Reuse] Loaded gate9a_short_and_ppl from partial JSON", flush=True)
        elif "gate9a_short_and_ppl" in prev_p:
            print("[Reuse] Reusing PPL from partial JSON; re-running pg19_niah_short (8K K=4)...", flush=True)
            g9a = prev_p["gate9a_short_and_ppl"]
            pg_niah_short = []
            for ctx, k in ((4096, 4), (8192, 4)):
                r = evaluate_multi_needle_case(model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=chunk_size)
                pg_niah_short.append(r)
                print(f"  [9A PG19 NIAH] ctx={ctx} K={k} -> {r.get('hits', 0)}/{k} ({r.get('per_needle_recall', 0)*100:.1f}%) | status={r.get('status')} | VRAM={r.get('peak_vram_mb', 0):.1f}", flush=True)
                guard.checkpoint(f"after_pg_niah_{ctx}", force_reclaim=True)
            g9a["pg19_niah_short"] = pg_niah_short
            res["gate9a_short_and_ppl"] = g9a
            partial.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print("\n=== Gate 9A: Full PG19 (64K/32K/32K) & GovReport (16K x 3) Streaming PPL ===", flush=True)
            pg_runs, gov_runs = [], []
            for i, d in enumerate(pg_docs):
                lim = 65536 if i == 0 else 32768
                r = evaluate_streaming_doc_ppl(model, d["ids"], lim, device, chunk_size=chunk_size, measure_door3_ratio=False)
                r["title"] = d["title"]
                pg_runs.append(r)
                print(f"  [9A PG19] {d['title'][:34]} ({lim}) | overall={r['overall_ppl']:.4f} | 8K={r['cum_ppl'].get('8192', -1):.4f} | VRAM={r['peak_vram_mb']:.1f}", flush=True)
                guard.checkpoint(f"after_pg19_{i}", force_reclaim=True)

            for i, d in enumerate(gov_docs):
                r = evaluate_streaming_doc_ppl(model, d["ids"], 16384, device, chunk_size=chunk_size, measure_door3_ratio=False)
                r["title"] = d["title"]
                gov_runs.append(r)
                print(f"  [9A Gov]  {d['title']} (16384) | overall={r['overall_ppl']:.4f} | 8K={r['cum_ppl'].get('8192', -1):.4f} | VRAM={r['peak_vram_mb']:.1f}", flush=True)
                guard.checkpoint(f"after_gov_{i}", force_reclaim=True)

            pg_niah_short = []
            for ctx, k in ((4096, 4), (8192, 4)):
                r = evaluate_multi_needle_case(model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=chunk_size)
                pg_niah_short.append(r)
                print(f"  [9A PG19 NIAH] ctx={ctx} K={k} -> {r.get('hits', 0)}/{k} ({r.get('per_needle_recall', 0)*100:.1f}%) | status={r.get('status')} | VRAM={r.get('peak_vram_mb', 0):.1f}", flush=True)
                guard.checkpoint(f"after_pg_niah_{ctx}", force_reclaim=True)

            city_4k = evaluate_multi_needle_case(model, tok, filler_city, "city_guide", 4096, 4, device, chunk_size=chunk_size, test_joint_prompt=True)
            print(f"  [9A City NIAH] ctx=4096 K=4 -> {city_4k.get('hits', 0)}/4 | joint={(city_4k.get('joint_prompt_k4') or {}).get('recall', 0)*100:.0f}% | VRAM={city_4k.get('peak_vram_mb', 0):.1f}", flush=True)

            res["gate9a_short_and_ppl"] = {
                "pg19_ppl": {"docs": pg_runs, "agg": aggregate_doc_metrics(pg_runs)},
                "govreport_ppl": {"docs": gov_runs, "agg": aggregate_doc_metrics(gov_runs)},
                "pg19_niah_short": pg_niah_short,
                "city_4k_k4": city_4k,
            }
            partial.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            guard.checkpoint("after_9A", force_reclaim=True)

        res["gate9d_async_rolling_guard"] = eval_gate9d_async_rolling_guard(model, tok, filler_city, device, chunk_size=chunk_size)
        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n[Done Phase 1] Saved to {out_file}", flush=True)
    finally:
        guard.stop()


def run_phase_gate9b_long_niah(model_dir: Path, cache_dir: Path, out_dir: Path, chunk_size: int) -> None:
    guard = memory_guard.install_memory_guard(
        max_rss_gb=32.0, hard_rss_gb=48.0, min_sys_avail_gb=16.0, hard_min_sys_avail_gb=10.0,
        hard_vram_limit_mb=8500.0, wddm_headroom_mb=1024.0, soft_vram_reclaim_mb=7200.0,
    )
    out_file = out_dir / "dir9_phase2_9b.json"
    partial = out_dir / "dir9_phase2_9b_partial.json"
    device = torch.device("cuda")
    try:
        tok = load_tokenizer(model_dir)
        pg_docs, _ = load_long_bench_documents(cache_dir, tok)
        filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))
        pg_book0_ids = pg_docs[0]["ids"]
        filler_pg19 = pg_book0_ids[70000:110000] if len(pg_book0_ids) > 110000 else pg_docs[1]["ids"][:40000]

        tcfg = _v2_config(enable_c3=True)
        model = Llama31Model4Bit.from_mlx_dir(model_dir, mode="three_door", tcfg=tcfg, device=device)
        model.calibrate_door1_median(torch.tensor([pg_docs[0]["ids"][:512]], dtype=torch.long))
        model.calibrate_spike_guard_threshold(100.0)
        guard.checkpoint("after_model_load", force_reclaim=True)

        res: Dict[str, object] = {"pg19_long_niah": [], "city_long_niah": [], "single_10pct": []}

        print("\n=== Gate 9B: High-Entropy PG19 16K & 32K K=4 Multi-NIAH (S=4096 + C3 Recall) ===", flush=True)
        for ctx, k in ((16384, 4), (32768, 4)):
            r = evaluate_multi_needle_case(model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=chunk_size)
            res["pg19_long_niah"].append(r)
            print(f"  [9B PG19] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) | VRAM={r['peak_vram_mb']:.1f}", flush=True)
            partial.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            guard.checkpoint(f"after_pg19_{ctx}", force_reclaim=True)

        print("\n=== Gate 9B: City-Guide 16K..128K Multi-NIAH ===", flush=True)
        for ctx, k in ((16384, 8), (32768, 4), (32768, 8), (65536, 4), (131072, 4)):
            r = evaluate_multi_needle_case(model, tok, filler_city, "city_guide", ctx, k, device, chunk_size=chunk_size)
            res["city_long_niah"].append(r)
            print(f"  [9B City] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) | VRAM={r['peak_vram_mb']:.1f}", flush=True)
            partial.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            guard.checkpoint(f"after_city_{ctx}_k{k}", force_reclaim=True)

        print("\n=== Gate 9B: Single-Needle 10% Depth (4K..128K) ===", flush=True)
        for ctx, code in ((4096, "904182"), (16384, "935619"), (65536, "990215"), (131072, "912547")):
            r = evaluate_niah_case(model, tok, filler_city, ctx, 0.1, code, device, chunk_size=chunk_size)
            res["single_10pct"].append(r)
            print(f"  [9B Single10%] ctx={ctx:6d} code={code} -> hit={r['exact_match']}", flush=True)
            guard.checkpoint(f"after_single_{ctx}", force_reclaim=True)

        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n[Done Phase 2] Saved to {out_file}", flush=True)
    finally:
        guard.stop()


def _lookup_niah(rows: List[Dict], ctx: int, k: int) -> float:
    for r in rows:
        if r.get("ctx_len") == ctx and r.get("k_needles") == k and r.get("status") == "OK":
            return float(r.get("per_needle_recall", 0.0)) * 100.0
    return 0.0


def run_phase_plot(out_dir: Path) -> None:
    p1 = json.loads((out_dir / "dir9_phase1_9a_9c_9d.json").read_text())
    p2 = json.loads((out_dir / "dir9_phase2_9b.json").read_text())
    d6 = json.loads(Path("/mnt/e/antiPlay/special/results/dir6_long_bench/dir6_results.json").read_text())
    d8 = json.loads(Path("/mnt/e/antiPlay/special/results/dir8_modules_xi_vb_xii/dir8_results.json").read_text())

    summary = {
        "title": "Direction 9: Ideal Three-Door V2 (Elastic C2 + Adaptive SSB + CPU C3 + Async Rolling Rust Guard)",
        "config": p1.get("config"),
        "gate9a_short_and_ppl": p1["gate9a_short_and_ppl"],
        "gate9b_long_niah": p2,
        "gate9c_spikes": p1["gate9c_spikes"],
        "gate9d_async_rolling_guard": p1["gate9d_async_rolling_guard"],
    }
    (out_dir / "dir9_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    def _add_labels(ax, bars, fmt: str = "{:.1f}") -> None:
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 2 if h >= 0 else -3
            ax.annotate(
                fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center", va=va, fontsize=7.5,
            )

    plt.rcParams.update({
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.28,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    # Fig 1: <=8K Lossless Parity & Long PPL
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    bkts = ["0-256", "256-2K", "2K-4K", "4K-8K"]
    xb = np.arange(len(bkts))
    wb = 0.25
    for ax, ds_k, d8_k, title in (
        (axes[0], "pg19", "pg19_ppl", "PG19 Positional Bucket PPL (<=8K)"),
        (axes[1], "govreport", "govreport_ppl", "GovReport Positional Bucket PPL (<=8K)"),
    ):
        s_v = [d6["standard"]["part_a"][ds_k]["agg"]["bucket_ppl_mean"][b] for b in bkts]
        d8_v = [d8["gate2_module_vb_xii_door2"][d8_k]["agg"]["bucket_ppl_mean"][b] for b in bkts]
        d9_v = [p1["gate9a_short_and_ppl"][d8_k]["agg"]["bucket_ppl_mean"][b] for b in bkts]
        b1 = ax.bar(xb - wb, s_v, width=wb, color="#d95f02", label="Native 4-bit (OOM>=16K)")
        b2 = ax.bar(xb, d8_v, width=wb, color="#7570b3", label="Dir 8 (Fixed S=2048)")
        b3 = ax.bar(xb + wb, d9_v, width=wb, color="#1b9e77", label="Dir 9 V2 (Elastic Exact <=8K)")
        _add_labels(ax, b1, "{:.2f}"); _add_labels(ax, b2, "{:.2f}"); _add_labels(ax, b3, "{:.2f}")
        ax.set_xticks(xb)
        ax.set_xticklabels(bkts)
        ax.set_ylim(0, max(s_v + d8_v + d9_v) * 1.18)
        ax.set_ylabel("Perplexity (Lower = Better)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_dir9_8k_lossless_and_long_ppl.png", dpi=260)
    plt.close(fig)

    # Fig 2: Multi-NIAH Breakthrough (PG19 & City)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4))
    pg_labels = ["PG19 4K\nK=4", "PG19 8K\nK=4", "PG19 16K\nK=4", "PG19 32K\nK=4"]
    d9_pg_all = p1["gate9a_short_and_ppl"]["pg19_niah_short"] + p2["pg19_long_niah"]
    std_pg = [_lookup_niah(d6["standard"]["part_b"]["pg19"], c, 4) for c in (4096, 8192, 16384, 32768)]
    d8_pg = [_lookup_niah(d8["gate2_module_vb_xii_door2"]["pg19_niah"], c, 4) for c in (4096, 8192, 16384, 32768)]
    d9_pg = [_lookup_niah(d9_pg_all, c, 4) for c in (4096, 8192, 16384, 32768)]
    xp = np.arange(len(pg_labels))
    bp1 = axes[0].bar(xp - wb, std_pg, width=wb, color="#d95f02", label="Native 4-bit (OOM>=16K)")
    bp2 = axes[0].bar(xp, d8_pg, width=wb, color="#7570b3", label="Dir 8 (S=2048, no C3)")
    bp3 = axes[0].bar(xp + wb, d9_pg, width=wb, color="#1b9e77", label="Dir 9 V2 (Elastic + C3)")
    _add_labels(axes[0], bp1, "{:.0f}%"); _add_labels(axes[0], bp2, "{:.0f}%"); _add_labels(axes[0], bp3, "{:.0f}%")
    axes[0].set_xticks(xp); axes[0].set_xticklabels(pg_labels); axes[0].set_ylim(0, 120)
    axes[0].set_ylabel("Per-Needle Recall (%)"); axes[0].set_title("High-Entropy PG19 Book Multi-NIAH (K=4)")
    axes[0].legend(fontsize=8.5)

    cg_cases = [(4096, 4), (16384, 8), (32768, 4), (32768, 8), (65536, 4), (131072, 4)]
    cg_labels = ["4K K=4", "16K K=8", "32K K=4", "32K K=8", "64K K=4", "128K K=4"]
    d9_cg_all = [p1["gate9a_short_and_ppl"]["city_4k_k4"]] + p2["city_long_niah"]
    d8_cg = [_lookup_niah(d8["gate2_module_vb_xii_door2"]["city_niah"], c, k) for c, k in cg_cases]
    d9_cg = [_lookup_niah(d9_cg_all, c, k) for c, k in cg_cases]
    xc = np.arange(len(cg_cases)); wc = 0.34
    bc1 = axes[1].bar(xc - wc / 2, d8_cg, width=wc, color="#7570b3", label="Dir 8 (S=2048)")
    bc2 = axes[1].bar(xc + wc / 2, d9_cg, width=wc, color="#1b9e77", label="Dir 9 V2 (S=4096 + C3)")
    _add_labels(axes[1], bc1, "{:.0f}%"); _add_labels(axes[1], bc2, "{:.0f}%")
    axes[1].set_xticks(xc); axes[1].set_xticklabels(cg_labels); axes[1].set_ylim(0, 120)
    axes[1].set_ylabel("Per-Needle Recall (%)"); axes[1].set_title("City-Guide Long Multi-NIAH (4K–128K)")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_dir9_multiniah_c3_breakthrough.png", dpi=260)
    plt.close(fig)

    # Fig 3: Async Rolling Guard TPS & VRAM
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    t3d_8 = d8["gate3_rust_holographic_guard"]["test_3d_tps_overhead"]
    t9d = p1["gate9d_async_rolling_guard"]["tps_overhead"]
    ctxs = ["4K Context", "128K Context"]
    xt = np.arange(2)
    off9 = [t9d["4096"]["guard_off"]["decode_tps"], t9d["131072"]["guard_off"]["decode_tps"]]
    on9 = [t9d["4096"]["async_rolling_guard_on"]["decode_tps"], t9d["131072"]["async_rolling_guard_on"]["decode_tps"]]
    ovh8 = [t3d_8["4096"]["overhead_pct"], t3d_8["131072"]["overhead_pct"]]
    ovh9 = [t9d["4096"]["overhead_pct"], t9d["131072"]["overhead_pct"]]

    bt1 = axes[0].bar(xt - wc / 2, off9, width=wc, color="#4e79a7", label="Dir 9 C++ Fused (Guard OFF)")
    bt2 = axes[0].bar(xt + wc / 2, on9, width=wc, color="#59a14f", label="Dir 9 + Async 8-Stripe Rolling Guard")
    _add_labels(axes[0], bt1, "{:.2f}"); _add_labels(axes[0], bt2, "{:.2f}")
    axes[0].set_xticks(xt); axes[0].set_xticklabels(ctxs); axes[0].set_ylim(0, max(off9 + on9) * 1.25)
    axes[0].set_ylabel("Decode Throughput (tok/s)"); axes[0].set_title("Dir 9 Decode TPS (4K & 128K)")
    axes[0].legend(fontsize=8.5)

    bo1 = axes[1].bar(xt - wc / 2, ovh8, width=wc, color="#7570b3", label="Dir 8 Sync 1-Stripe Guard Overhead (%)")
    bo2 = axes[1].bar(xt + wc / 2, ovh9, width=wc, color="#1b9e77", label="Dir 9 Async 8-Stripe Guard Overhead (%)")
    _add_labels(axes[1], bo1, "{:+.2f}%"); _add_labels(axes[1], bo2, "{:+.2f}%")
    ymin = min(0.0, min(ovh8 + ovh9) - 0.35)
    ymax = max(ovh8 + ovh9) * 1.35 + 0.5
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(xt); axes[1].set_xticklabels(ctxs); axes[1].set_ylim(ymin, ymax)
    axes[1].set_ylabel("Guard Latency Overhead (%)"); axes[1].set_title("Rust Guard Overhead: Sync (Dir 8) vs Async Rolling (Dir 9)")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_dir9_async_rolling_guard_and_vram.png", dpi=260)
    plt.close(fig)
    print(f"[Done Plot] Saved dir9_results.json and 3 figures in {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Direction 9 Ideal Three-Door V2 Benchmark")
    parser.add_argument("--phase", choices=["gate9a_9c_9d", "gate9b_long_niah", "plot"], required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/long_bench_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir9_v2_final"))
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--reuse-partial", action="store_true")
    parser.add_argument("--refresh-9c-8k-9d", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "gate9a_9c_9d":
        run_phase_gate9a_9c_9d(
            args.model_dir, args.cache_dir, args.out_dir, args.chunk_size,
            reuse_partial=args.reuse_partial, refresh_9c_8k_9d=args.refresh_9c_8k_9d,
        )
    elif args.phase == "gate9b_long_niah":
        run_phase_gate9b_long_niah(args.model_dir, args.cache_dir, args.out_dir, args.chunk_size)
    else:
        run_phase_plot(args.out_dir)


if __name__ == "__main__":
    main()
