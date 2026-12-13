#!/usr/bin/env python3
"""Direction 6B (Phase 1B): Zero-Awakening Exact Online-Softmax Three-Door DSC 8B.

Evaluates 0-training-step Three-Door DSC (S=2048, sink_size=4 pinned in P,
door3_exact_passthrough=True, door2_imp_weight=1.0 Heavy-Hitter + Krein novelty + dedup)
against Standard Llama-3.1-8B (4-bit), DSC S=2048 Step 0 (sink=0), and DSC S=2048 Awakened (sink=0).
"""

from __future__ import annotations

import argparse
import json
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

from three_door_dsc_engine import (
    Llama31Model4Bit,
    ThreeDoorConfig,
    peak_vram_mb,
)
from run_dir5_three_door_llama31_8b import (
    CITY_GUIDE_BLOCKS,
    encode_ids,
    evaluate_clean_and_spike_ppl,
    evaluate_niah_case,
    load_tokenizer,
)
from run_dir6_long_bench import (
    BUCKET_EDGES,
    aggregate_doc_metrics,
    evaluate_multi_needle_case,
    evaluate_streaming_doc_ppl,
    load_long_bench_documents,
)


def plot_zero_awaken_comparison(out_dir: Path, prev_res: dict, zw_res: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: PG19 & GovReport Positional Bucket PPL (log scale so 5..15 vs 1000+ both read clearly)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    datasets = [("pg19", "PG19 Long Books (up to 64K)"), ("govreport", "GovReport Long Docs (up to 16K)")]
    for ax, (dk, title) in zip(axes, datasets):
        series = [
            (prev_res["standard"]["part_a"][dk]["agg"], "Standard Llama-3.1-8B (4-bit, OOM>8K)", "o--", "#d62728"),
            (prev_res["dsc_step0"]["part_a"][dk]["agg"], "DSC S=2048 Step 0 (sink=0, PPL~754)", "s:", "#ff7f0e"),
            (prev_res["dsc_awakened"]["part_a"][dk]["agg"], "DSC S=2048 Awakened (sink=0, PPL~1095)", "^-.", "#9467bd"),
            (zw_res["part_a"][dk]["agg"], "DSC S=2048 Zero-Awaken (0-step, sink=4)", "D-", "#2ca02c"),
        ]
        for agg, label, style, col in series:
            bmap = agg.get("bucket_ppl_mean", {})
            bkts = [name for _, _, name in BUCKET_EDGES if name in bmap]
            vals = [bmap[b] for b in bkts]
            if bkts:
                ax.plot(bkts, vals, style, color=col, lw=2.2, markersize=6, label=label)
        ax.set_yscale("log")
        ax.set_title(f"{title} — Bucket PPL (Log Scale)")
        ax.set_xlabel("Token Position Window")
        ax.set_ylabel("Perplexity (log scale, lower=better)")
        ax.legend(fontsize=8)
        for tick in ax.get_xticklabels():
            tick.set_rotation(25)

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_zero_awaken_pg19_govreport_ppl.png", dpi=160)
    plt.close(fig)

    # Fig 2: Multi-Needle Concurrent NIAH Comparison (Awakened sink=0 vs Zero-Awaken sink=4 vs Standard)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    def _lookup(rows, c, k):
        for r in rows:
            if r["ctx_len"] == c and r["k_needles"] == k and r["status"] == "OK":
                return 100.0 * r["per_needle_recall"]
        return 0.0

    ctxs = [4096, 16384, 32768, 65536, 131072]
    x = np.arange(len(ctxs))
    w = 0.22

    std_cg = prev_res["standard"]["part_b"]["city_guide"]
    old_cg = prev_res["dsc_awakened"]["part_b"]["city_guide"]
    zw_cg = zw_res["part_b"]["city_guide"]

    axes[0].bar(x - 1.5 * w, [_lookup(std_cg, c, 4) for c in ctxs], width=w, color="#d62728", label="Standard 4-bit (K=4, OOM>=16K)")
    axes[0].bar(x - 0.5 * w, [_lookup(old_cg, c, 4) for c in ctxs], width=w, color="#9467bd", label="DSC Awakened sink=0 (K=4)")
    axes[0].bar(x + 0.5 * w, [_lookup(zw_cg, c, 4) for c in ctxs], width=w, color="#2ca02c", label="DSC Zero-Awaken sink=4 (K=4)")
    axes[0].bar(x + 1.5 * w, [_lookup(zw_cg, c, 8) for c in ctxs], width=w, color="#1f77b4", label="DSC Zero-Awaken sink=4 (K=8)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c//1024}K" for c in ctxs])
    axes[0].set_ylim(0, 114)
    axes[0].set_title("Multi-Needle Concurrent Recall (City-Guide, 4K-128K)")
    axes[0].set_ylabel("Per-Needle Exact Recall (%)")
    axes[0].legend(fontsize=8)

    p_ctxs = [4096, 16384, 32768]
    px = np.arange(len(p_ctxs))
    std_pg = prev_res["standard"]["part_b"]["pg19"]
    old_pg = prev_res["dsc_awakened"]["part_b"]["pg19"]
    zw_pg = zw_res["part_b"]["pg19"]

    axes[1].bar(px - 1.5 * w, [_lookup(std_pg, c, 4) for c in p_ctxs], width=w, color="#d62728", label="Standard 4-bit (K=4, OOM>=16K)")
    axes[1].bar(px - 0.5 * w, [_lookup(old_pg, c, 4) for c in p_ctxs], width=w, color="#9467bd", label="DSC Awakened sink=0 (K=4)")
    axes[1].bar(px + 0.5 * w, [_lookup(zw_pg, c, 1) for c in p_ctxs], width=w, color="#17becf", label="DSC Zero-Awaken sink=4 (K=1)")
    axes[1].bar(px + 1.5 * w, [_lookup(zw_pg, c, 4) for c in p_ctxs], width=w, color="#2ca02c", label="DSC Zero-Awaken sink=4 (K=4)")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels([f"{c//1024}K" for c in p_ctxs])
    axes[1].set_ylim(0, 114)
    axes[1].set_title("Multi-Needle Recall in Real PG19 Books (High-Entropy)")
    axes[1].set_ylabel("Per-Needle Exact Recall (%)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_zero_awaken_multi_needle_niah.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dir 6B: Zero-Awakening Exact Online-Softmax 8B")
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/long_bench_cache"))
    parser.add_argument("--prev-results", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir6_long_bench/dir6_results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir6_zero_awaken"))
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        guard = memory_guard.install_memory_guard()
        print(f"GPU: {torch.cuda.get_device_name(0)} | Dynamic VRAM Cap: {guard.vram_cap_info}", flush=True)

    tok = load_tokenizer(args.model_dir)
    pg_docs, gov_docs = load_long_bench_documents(args.cache_dir, tok)
    filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))
    pg_book0_ids = pg_docs[0]["ids"]
    filler_pg19 = pg_book0_ids[70000:110000] if len(pg_book0_ids) > 110000 else pg_docs[1]["ids"][:40000]

    prev_res = json.loads(args.prev_results.read_text()) if args.prev_results.exists() else {}
    partial_path = args.out_dir / "dir6_zero_awaken_partial.json"

    tcfg = ThreeDoorConfig(
        compute_dtype=torch.float16,
        window_size=256,
        sink_size=4,
        c2_slots=2048,
        c2_dedup=True,
        door2_imp_weight=1.0,
        door3_exact_passthrough=True,
    )
    print("\n=== Loading Zero-Awakening Three-Door DSC S=2048 (0 training steps, sink=4, w_loc+Krein) ===", flush=True)
    model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="three_door", tcfg=tcfg, device=device)
    cal_ids = torch.tensor([pg_docs[0]["ids"][:512]], dtype=torch.long)
    med_norm = model.calibrate_door1_median(cal_ids)
    model.calibrate_spike_guard_threshold(100.0)
    print(f"[Door 1 Calibrated] median={med_norm:.4f} | chunk_size={args.chunk_size} (strict causal)", flush=True)

    # 1. Sanity & Extreme 200x Spike PPL
    ppl_sanity = evaluate_clean_and_spike_ppl(model, tok, device, spike_mult=200.0)
    print(
        f"[Sanity/Spike] Wiki PPL={ppl_sanity['wiki_ppl']:.4f} | Clean PPL={ppl_sanity['clean_ppl']:.4f} | "
        f"LongTail={ppl_sanity['long_clean_tail_ppl']:.4f} | 200x Spike={ppl_sanity['spike_200x_ppl']:.3f} | "
        f"D1_trig={ppl_sanity['door1_spike_triggers']}",
        flush=True,
    )

    # 2. Part A: Real PG19 (64K/32K/32K) & GovReport (16K/16K/16K) PPL
    print("\n=== Part A: Zero-Awakening PG19 & GovReport Streaming PPL ===", flush=True)
    pg_runs, gov_runs = [], []
    for i, d in enumerate(pg_docs):
        lim = 65536 if i == 0 else 32768
        r = evaluate_streaming_doc_ppl(model, d["ids"], lim, device, chunk_size=args.chunk_size)
        r["title"] = d["title"]
        pg_runs.append(r)
        print(
            f"  [Zero-Awaken PG19] {d['title'][:34]} ({lim} tok) | overall={r['overall_ppl']:.3f} | "
            f"8K={r['cum_ppl'].get('8192', -1):.3f} | D1_trig={r['door1_triggers']} | "
            f"D3_ratio={r['door3_ratio_mean']:.4f} | VRAM={r['peak_vram_mb']:.1f}",
            flush=True,
        )
    for d in gov_docs:
        r = evaluate_streaming_doc_ppl(model, d["ids"], 16384, device, chunk_size=args.chunk_size)
        r["title"] = d["title"]
        gov_runs.append(r)
        print(
            f"  [Zero-Awaken Gov]  {d['title']} (16384 tok) | overall={r['overall_ppl']:.3f} | "
            f"8K={r['cum_ppl'].get('8192', -1):.3f} | D1_trig={r['door1_triggers']} | "
            f"D3_ratio={r['door3_ratio_mean']:.4f}",
            flush=True,
        )

    part_a = {
        "pg19": {"docs": pg_runs, "agg": aggregate_doc_metrics(pg_runs)},
        "govreport": {"docs": gov_runs, "agg": aggregate_doc_metrics(gov_runs)},
    }

    zw_res: Dict[str, object] = {
        "config": {
            "training_steps": 0,
            "sink_size": tcfg.sink_size,
            "window_size": tcfg.window_size,
            "c2_slots": tcfg.c2_slots,
            "c2_dedup": tcfg.c2_dedup,
            "door2_imp_weight": tcfg.door2_imp_weight,
            "door3_exact_passthrough": tcfg.door3_exact_passthrough,
            "chunk_size": args.chunk_size,
        },
        "sanity_ppl": ppl_sanity,
        "part_a": part_a,
        "part_b": {"city_guide": [], "pg19": [], "single_10pct": []},
    }
    partial_path.write_text(json.dumps(zw_res, indent=2, ensure_ascii=False))

    # 3. Part B: Multi-Needle Concurrent NIAH + Hard 10%-Depth Single-Needle Spot Check
    print("\n=== Part B: Zero-Awakening Multi-Needle Concurrent NIAH ===", flush=True)
    cg_cases = [
        (4096, 2, False), (4096, 4, True), (4096, 8, False),
        (16384, 2, False), (16384, 4, True), (16384, 8, False),
        (32768, 4, True), (32768, 8, False),
        (65536, 4, False), (65536, 8, False),
        (131072, 4, False),
    ]
    for ctx, k, do_j in cg_cases:
        r = evaluate_multi_needle_case(
            model, tok, filler_city, "city_guide", ctx, k, device, chunk_size=args.chunk_size, test_joint_prompt=do_j
        )
        zw_res["part_b"]["city_guide"].append(r)
        j_str = f" | jointK4={r['joint_prompt_k4']['recall']*100:.0f}%" if r.get("joint_prompt_k4") else ""
        print(
            f"  [Zero-Awaken Multi-NIAH City] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) "
            f"| VRAM={r['peak_vram_mb']:.1f} MB | t={r['total_s']:.1f}s{j_str}",
            flush=True,
        )
        partial_path.write_text(json.dumps(zw_res, indent=2, ensure_ascii=False))

    for ctx, k in [(4096, 1), (4096, 4), (16384, 1), (16384, 4), (32768, 1), (32768, 4)]:
        r = evaluate_multi_needle_case(
            model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=args.chunk_size
        )
        zw_res["part_b"]["pg19"].append(r)
        print(
            f"  [Zero-Awaken Multi-NIAH PG19] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) "
            f"| VRAM={r['peak_vram_mb']:.1f} MB | t={r['total_s']:.1f}s",
            flush=True,
        )
        partial_path.write_text(json.dumps(zw_res, indent=2, ensure_ascii=False))

    print("\n=== Single-Needle Spot Check @ 10% Depth (4K..128K) ===", flush=True)
    for ctx, code in [(4096, "904182"), (16384, "935619"), (65536, "990215"), (131072, "912547")]:
        r = evaluate_niah_case(model, tok, filler_city, ctx, 0.1, code, device, chunk_size=args.chunk_size)
        zw_res["part_b"]["single_10pct"].append(r)
        print(
            f"  [Zero-Awaken Single 10%] ctx={ctx:6d} code={code} pred={r['pred']!r} -> hit={r['exact_match']} ({r.get('elapsed_s', 0):.1f}s)",
            flush=True,
        )

    out_json = args.out_dir / "dir6_zero_awaken_results.json"
    out_json.write_text(json.dumps(zw_res, indent=2, ensure_ascii=False))
    if prev_res:
        plot_zero_awaken_comparison(args.out_dir, prev_res, zw_res)
    print(f"\n[Done] Zero-Awakening benchmark saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
