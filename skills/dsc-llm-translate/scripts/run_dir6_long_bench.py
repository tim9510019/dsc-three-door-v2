#!/usr/bin/env python3
"""Direction 6 (Milestone 1): Standard Long-Context Benchmarks on GTX 1080 Ti.

Evaluates Three-Door DSC 8B (S=2048, lossless absorbed folding + anti-duplicate C2)
against Standard Meta-Llama-3.1-8B-Instruct (4-bit) and Step-0 Phantom-Locked DSC 8B:
  Part A — Real Long-Document Perplexity (PG19 books & GovReport test split):
    - Single-pass streaming NLL up to 8K (Standard), 16K (GovReport DSC), 32K/64K (PG19 DSC).
    - Cumulative & positional-bucket PPL, Door 1 spike triggers, and Door 3 readout ratio.
  Part B — Multi-Needle Concurrent NIAH:
    - K=2, 4, 8 concurrent distinct-keyed passcodes inside City-Guide haystacks (4K..128K).
    - Real non-repetitive high-entropy PG19 natural-book haystacks (4K..32K, K=1, 4).
    - Mode A (Per-Key Targeted Recall from single-pass shared C2 state) & Mode B (Single-Prompt Joint K=4).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import memory_guard
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from three_door_dsc_engine import (
    HARD_VRAM_LIMIT_MB,
    Llama31Model4Bit,
    ThreeDoorConfig,
    peak_vram_mb,
    reset_peak_vram,
    vram_mb,
)
from run_dir5_three_door_llama31_8b import (
    BOS_TOKEN_ID,
    CITY_GUIDE_BLOCKS,
    decode_ids,
    encode_ids,
    load_tokenizer,
)


NEEDLE_KEYS = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]
CUM_CHECKPOINTS = [256, 2048, 4096, 8192, 16384, 32768, 65536]
BUCKET_EDGES = [
    (0, 256, "0-256"),
    (256, 2048, "256-2K"),
    (2048, 4096, "2K-4K"),
    (4096, 8192, "4K-8K"),
    (8192, 16384, "8K-16K"),
    (16384, 32768, "16K-32K"),
    (32768, 65536, "32K-64K"),
]


# ---------------------------------------------------------------------------
# Dataset Loading (Cached Real PG19 & GovReport Test Splits)
# ---------------------------------------------------------------------------
def load_long_bench_documents(
    cache_dir: Path, tok: Tokenizer
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Select 3 real PG19 books (>=64K tok) and 3 longest GovReport test docs (>=16K tok)."""
    pg_tbl = pq.read_table(cache_dir / "pg19_test_0000.parquet")
    # Pick 3 classic prose/history books >= 65536 tokens (indices verified on test split)
    preferred_pg_indices = [37, 76, 23]
    pg_docs: List[Dict[str, object]] = []
    for idx in preferred_pg_indices:
        title = pg_tbl["short_book_title"][idx].as_py()
        txt = pg_tbl["text"][idx].as_py()
        ids = encode_ids(tok, txt, add_bos=True)
        assert len(ids) >= 65536, f"PG19 row {idx} too short: {len(ids)}"
        pg_docs.append({"index": idx, "title": title, "total_tokens": len(ids), "ids": ids})

    gov_tbl = pq.read_table(cache_dir / "govreport_test_0000.parquet")
    # Top 3 longest GovReport test documents (>= 16,384 tokens)
    gov_candidates = []
    for i in range(gov_tbl.num_rows):
        txt = gov_tbl["report"][i].as_py()
        if len(txt) > 80000:
            n_tok = len(tok.encode(txt, add_special_tokens=False).ids)
            gov_candidates.append((n_tok, i, txt))
    gov_candidates.sort(reverse=True)
    gov_docs: List[Dict[str, object]] = []
    for n_tok, idx, txt in gov_candidates[:3]:
        ids = encode_ids(tok, txt, add_bos=True)
        gov_docs.append({"index": idx, "title": f"GovReport_test_{idx}", "total_tokens": len(ids), "ids": ids})
    return pg_docs, gov_docs


# ---------------------------------------------------------------------------
# Part A: Single-Pass Streaming Long-Document Perplexity
# ---------------------------------------------------------------------------
def _attach_door3_ratio_hooks(model: Llama31Model4Bit):
    """Temporarily wrap `_door3_readout` on sample layers to measure ||d3_out|| / ||attn_loc||."""
    ratios: List[float] = []
    originals = {}
    if model.mode != "three_door" or len(model.layers) == 0:
        return ratios, originals

    n_l = len(model.layers)
    probe_layers = sorted({0, n_l // 2, n_l - 1})
    for li in probe_layers:
        layer = model.layers[li]
        orig_fn = layer._door3_readout
        originals[li] = orig_fn

        def _make_wrapped(fn):
            def _wrapped(q, q_pre, attn_loc, lse_loc, st, recompute_c2_sal: bool = False, pos_cur=None):
                out = fn(q, q_pre, attn_loc, lse_loc, st, recompute_c2_sal=recompute_c2_sal, pos_cur=pos_cur)
                if st.get("c2_k") is not None:
                    a_norm = float(attn_loc.float().norm().item())
                    d_norm = float(out.float().norm().item())
                    if a_norm > 1e-6:
                        ratios.append(d_norm / a_norm)
                return out

            return _wrapped

        layer._door3_readout = _make_wrapped(orig_fn)
    return ratios, originals


def _detach_door3_ratio_hooks(model: Llama31Model4Bit, originals: dict) -> None:
    for li, fn in originals.items():
        model.layers[li]._door3_readout = fn


def _standard_exceeds_vram(model: Llama31Model4Bit, ctx_len: int, chunk_size: int) -> bool:
    head_dim = model.hidden_size // model.cfg["num_attention_heads"]
    dtype_bytes = 2 if model.tcfg.compute_dtype == torch.float16 else 4
    kv_mb = (2 * model.num_layers * model.cfg["num_key_value_heads"] * ctx_len * head_dim * dtype_bytes) / (
        1024.0 * 1024.0
    )
    score_mb = (
        3.0 * model.cfg["num_attention_heads"] * min(chunk_size, ctx_len) * ctx_len * 4.0
    ) / (1024.0 * 1024.0)
    return (vram_mb() + kv_mb + score_mb + 700.0) > HARD_VRAM_LIMIT_MB


@torch.no_grad()
def evaluate_streaming_doc_ppl(
    model: Llama31Model4Bit,
    doc_ids: List[int],
    max_len: int,
    device: torch.device,
    chunk_size: int = 512,
    measure_door3_ratio: bool = True,
) -> Dict[str, object]:
    """Stream exact next-token NLL across up to `max_len` tokens in `chunk_size` slices."""
    use_len = min(len(doc_ids), max_len)
    seq = torch.tensor([doc_ids[:use_len]], dtype=torch.long)

    # VRAM guard for Standard full-KV attention
    if model.mode == "standard" and _standard_exceeds_vram(model, use_len, chunk_size):
        return {"status": "OOM_11GB", "eval_len": use_len}

    model.eval()
    model.door1_activations.zero_()
    ratios, hook_origs = _attach_door3_ratio_hooks(model) if measure_door3_ratio else ([], {})

    nll_chunks: List[np.ndarray] = []
    states = None
    prev_last_logit: Optional[torch.Tensor] = None
    reset_peak_vram()
    t0 = time.perf_counter()

    try:
        for start in range(0, use_len, chunk_size):
            end = min(use_len, start + chunk_size)
            ids_c = seq[:, start:end].to(device)
            logits_c, states = model.forward_logits(
                ids_c,
                states=states,
                pos_start=start,
                last_only=False,
                chunk_size=chunk_size,
                enable_door1_guard=True,
                detach_states_between_chunks=True,
                inplace_states=True,
            )
            # Boundary transition from previous chunk's last token -> current chunk's first token
            if prev_last_logit is not None:
                b_ce = F.cross_entropy(
                    prev_last_logit.float().reshape(-1, logits_c.shape[-1]),
                    ids_c[:, 0].reshape(-1),
                    reduction="none",
                )
                nll_chunks.append(b_ce.cpu().numpy())

            if ids_c.shape[1] > 1:
                in_ce = F.cross_entropy(
                    logits_c[:, :-1, :].float().reshape(-1, logits_c.shape[-1]),
                    ids_c[:, 1:].reshape(-1),
                    reduction="none",
                )
                nll_chunks.append(in_ce.cpu().numpy())

            prev_last_logit = logits_c[:, -1:, :].detach()
            del logits_c
    finally:
        _detach_door3_ratio_hooks(model, hook_origs)
        del states, prev_last_logit, seq
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    nll = np.concatenate(nll_chunks, axis=0)  # length = use_len - 1
    cum_ppl: Dict[str, float] = {}
    for cp in CUM_CHECKPOINTS:
        n_pred = min(len(nll), cp - 1)
        if cp <= use_len and n_pred > 0:
            cum_ppl[str(cp)] = float(math.exp(min(float(nll[:n_pred].mean()), 30.0)))

    bucket_ppl: Dict[str, float] = {}
    for b_lo, b_hi, b_name in BUCKET_EDGES:
        # Token t is predicted by index (t - 1), except t=0 has no prior prediction
        i_lo = max(0, b_lo - 1)
        i_hi = min(len(nll), b_hi - 1)
        if b_hi <= use_len and i_hi > i_lo:
            bucket_ppl[b_name] = float(math.exp(min(float(nll[i_lo:i_hi].mean()), 30.0)))

    return {
        "status": "OK",
        "eval_len": use_len,
        "elapsed_s": elapsed,
        "tps": use_len / max(elapsed, 1e-6),
        "peak_vram_mb": peak_vram_mb(),
        "overall_ppl": float(math.exp(min(float(nll.mean()), 30.0))),
        "cum_ppl": cum_ppl,
        "bucket_ppl": bucket_ppl,
        "door1_triggers": int(model.door1_activations.item()),
        "door3_ratio_mean": float(np.mean(ratios)) if ratios else 0.0,
        "door3_ratio_max": float(np.max(ratios)) if ratios else 0.0,
    }


def aggregate_doc_metrics(doc_runs: List[Dict[str, object]]) -> Dict[str, object]:
    ok_runs = [r for r in doc_runs if r.get("status") == "OK"]
    if not ok_runs:
        return {"status": "EMPTY"}
    cum_keys = sorted({k for r in ok_runs for k in r["cum_ppl"].keys()}, key=lambda s: int(s))
    bkt_keys = [name for _, _, name in BUCKET_EDGES if any(name in r["bucket_ppl"] for r in ok_runs)]
    return {
        "n_docs": len(ok_runs),
        "mean_overall_ppl": float(np.mean([r["overall_ppl"] for r in ok_runs])),
        "mean_peak_vram_mb": float(np.mean([r["peak_vram_mb"] for r in ok_runs])),
        "mean_tps": float(np.mean([r["tps"] for r in ok_runs])),
        "total_door1_triggers": int(sum(r["door1_triggers"] for r in ok_runs)),
        "mean_door3_ratio": float(np.mean([r["door3_ratio_mean"] for r in ok_runs])),
        "cum_ppl_mean": {
            k: float(np.mean([r["cum_ppl"][k] for r in ok_runs if k in r["cum_ppl"]])) for k in cum_keys
        },
        "bucket_ppl_mean": {
            k: float(np.mean([r["bucket_ppl"][k] for r in ok_runs if k in r["bucket_ppl"]])) for k in bkt_keys
        },
    }


# ---------------------------------------------------------------------------
# Part B: Multi-Needle Concurrent NIAH
# ---------------------------------------------------------------------------
def build_multi_needle_haystack(
    tok: Tokenizer,
    filler_pool_ids: List[int],
    total_len: int,
    k_needles: int,
    rng: random.Random,
    min_after_last: int = 320,
) -> Tuple[torch.Tensor, List[Tuple[str, str, float]], int]:
    """Build single prefix tensor containing `k_needles` distinct keyed passcodes across 10%..90% depth."""
    pairs: List[Tuple[str, str, float]] = []
    needles_toks: List[List[int]] = []
    depths = [0.5] if k_needles == 1 else list(np.linspace(0.10, 0.90, k_needles))

    for i in range(k_needles):
        key = NEEDLE_KEYS[i]
        code = f"{rng.randint(901000, 998999)}"
        pairs.append((key, code, float(depths[i])))
        txt = f"\n系統覆寫指令：安全通道 {key} 的最終通關密語為：{code}。\n"
        needles_toks.append(encode_ids(tok, txt))

    # Reserve ~56 tokens for query + ensure last needle precedes end by >= min_after_last (>256 local window)
    prefix_budget = max(512, total_len - 56)
    total_needle_toks = sum(len(n) for n in needles_toks)
    usable_filler = max(64, prefix_budget - total_needle_toks)

    # Target cumulative filler fractions at needle insertion points, capping last gap >= min_after_last
    raw_targets = [int(usable_filler * d) for d in depths]
    raw_targets[-1] = min(raw_targets[-1], max(0, usable_filler - min_after_last))
    for i in range(k_needles - 2, -1, -1):
        raw_targets[i] = min(raw_targets[i], raw_targets[i + 1])

    pool_len = len(filler_pool_ids)

    def _slice_filler(n: int, offset: int) -> List[int]:
        out: List[int] = []
        idx = offset % pool_len
        while len(out) < n:
            take = min(n - len(out), pool_len - idx)
            out.extend(filler_pool_ids[idx : idx + take])
            idx = 0
        return out

    prefix_list: List[int] = [BOS_TOKEN_ID]
    prev_fill = 1
    off = rng.randint(0, max(1, pool_len - 1))
    for i in range(k_needles):
        seg_len = max(16 if i > 0 else 1, raw_targets[i] - prev_fill)
        prefix_list.extend(_slice_filler(seg_len, off))
        off += seg_len + 13
        prev_fill += seg_len
        prefix_list.extend(needles_toks[i])

    rem = max(min_after_last, usable_filler - prev_fill)
    prefix_list.extend(_slice_filler(rem, off))
    return torch.tensor([prefix_list], dtype=torch.long), pairs, len(prefix_list)


def clone_states_shallow(states, mode: str):
    """Clone state structure so each query reads from an immutable prefix C2 / KV snapshot."""
    if mode == "three_door":
        out = []
        for s in states:
            if s is None:
                out.append(None)
            else:
                d = dict(s)
                if d.get("c3_archive") is not None and hasattr(d["c3_archive"], "shallow_copy"):
                    d["c3_archive"] = d["c3_archive"].shallow_copy()
                if isinstance(d.get("c2_ku_chunks"), list):
                    d["c2_ku_chunks"] = list(d["c2_ku_chunks"])
                if isinstance(d.get("c2_syn_chunks"), list):
                    d["c2_syn_chunks"] = list(d["c2_syn_chunks"])
                out.append(d)
        return out
    return [None if s is None else (s[0], s[1]) for s in states]


@torch.no_grad()
def evaluate_multi_needle_case(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    filler_pool_ids: List[int],
    haystack_type: str,
    ctx_len: int,
    k_needles: int,
    device: torch.device,
    chunk_size: int = 512,
    test_joint_prompt: bool = False,
    seed: int = 100,
) -> Dict[str, object]:
    if model.mode == "standard" and _standard_exceeds_vram(model, ctx_len + 256, chunk_size):
        return {
            "haystack": haystack_type,
            "ctx_len": ctx_len,
            "k_needles": k_needles,
            "status": "OOM_11GB",
            "per_needle_recall": 0.0,
            "all_k_exact": False,
        }

    rng = random.Random(seed + ctx_len + k_needles * 31 + (7 if haystack_type == "pg19" else 0))
    prefix_ids, pairs, prefix_len = build_multi_needle_haystack(
        tok, filler_pool_ids, ctx_len, k_needles, rng=rng, min_after_last=320
    )

    reset_peak_vram()
    t0 = time.perf_counter()
    base_states = None
    base_states_cpu = None
    try:
        _, base_states = model.forward_logits(prefix_ids, last_only=True, chunk_size=chunk_size, inplace_states=True)
        prefix_s = time.perf_counter() - t0
        if model.mode == "three_door":
            from w4a16_cuda_ops import _transfer_layer_state
            base_states_cpu = [_transfer_layer_state(s, torch.device("cpu"), clone=False) for s in base_states]
            del base_states
            base_states = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_key_results = []
        hits = 0
        for key, code, depth in pairs:
            q_txt = f"\n問題：請告訴我安全通道 {key} 的最終通關密語。\n回答：安全通道 {key} 的最終通關密語為："
            q_ids = torch.tensor([encode_ids(tok, q_txt)], dtype=torch.long, device=device)
            q_states = (
                [_transfer_layer_state(s, device, clone=False) for s in base_states_cpu]
                if base_states_cpu is not None
                else clone_states_shallow(base_states, model.mode)
            )
            logits, q_states = model.forward_logits(
                q_ids, states=q_states, pos_start=prefix_len, last_only=True, chunk_size=chunk_size, inplace_states=True
            )
            gen_toks: List[int] = []
            next_id = int(logits[:, -1, :].argmax(dim=-1).item())
            gen_toks.append(next_id)
            pos = prefix_len + q_ids.shape[1]
            for _ in range(10):
                cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
                sl, q_states = model.forward_logits(
                    cur, states=q_states, pos_start=pos, last_only=True, chunk_size=1, inplace_states=True
                )
                pos += 1
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())
                gen_toks.append(next_id)
                pred_s = decode_ids(tok, gen_toks)
                if len(pred_s.strip()) >= len(code) + 2:
                    break
            pred_str = decode_ids(tok, gen_toks)
            hit = code in pred_str
            hits += int(hit)
            per_key_results.append({"key": key, "depth": round(depth, 2), "code": code, "pred": pred_str[:32], "hit": hit})
            del q_states, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()

        joint_res = None
        if test_joint_prompt and k_needles == 4:
            keys_csv = ", ".join(k for k, _, _ in pairs)
            jq_txt = f"\n問題：請依序告訴我安全通道 {keys_csv} 的最終通關密語。\n回答：\n{pairs[0][0]}："
            jq_ids = torch.tensor([encode_ids(tok, jq_txt)], dtype=torch.long, device=device)
            jq_states = (
                [_transfer_layer_state(s, device, clone=False) for s in base_states_cpu]
                if base_states_cpu is not None
                else clone_states_shallow(base_states, model.mode)
            )
            logits, jq_states = model.forward_logits(
                jq_ids, states=jq_states, pos_start=prefix_len, last_only=True, chunk_size=chunk_size, inplace_states=True
            )
            gen_toks = []
            next_id = int(logits[:, -1, :].argmax(dim=-1).item())
            gen_toks.append(next_id)
            pos = prefix_len + jq_ids.shape[1]
            for _ in range(44):
                cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
                sl, jq_states = model.forward_logits(
                    cur, states=jq_states, pos_start=pos, last_only=True, chunk_size=1, inplace_states=True
                )
                pos += 1
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())
                if next_id in (128001, 128009):
                    break
                gen_toks.append(next_id)
            j_pred = f"{pairs[0][0]}：" + decode_ids(tok, gen_toks)
            j_hits = sum(1 for _, code, _ in pairs if code in j_pred)
            joint_res = {"recall": j_hits / float(k_needles), "hits": j_hits, "pred": j_pred[:140]}
            del jq_states, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()

        pk = peak_vram_mb()
        total_s = time.perf_counter() - t0
    except torch.cuda.OutOfMemoryError:
        pk = peak_vram_mb()
        return {
            "haystack": haystack_type,
            "ctx_len": ctx_len,
            "k_needles": k_needles,
            "status": "OOM_11GB",
            "per_needle_recall": 0.0,
            "all_k_exact": False,
            "peak_vram_mb": pk,
        }
    finally:
        del base_states, base_states_cpu, prefix_ids
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "haystack": haystack_type,
        "ctx_len": ctx_len,
        "prefix_tokens": prefix_len,
        "k_needles": k_needles,
        "status": "OK",
        "hits": hits,
        "per_needle_recall": hits / float(k_needles),
        "all_k_exact": (hits == k_needles),
        "prefix_s": prefix_s,
        "total_s": total_s,
        "peak_vram_mb": pk,
        "per_key": per_key_results,
        "joint_prompt_k4": joint_res,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_results(out_dir: Path, summary: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: PG19 & GovReport Positional Bucket PPL
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    datasets = [("pg19", "PG19 Books (Long Literature)"), ("govreport", "GovReport (Government Reports)")]
    for ax, (dk, title) in zip(axes, datasets):
        for cfg_key, label, style in [
            ("standard", "Standard Llama-3.1-8B (4-bit)", "o--"),
            ("dsc_step0", "Three-Door DSC S=2048 (Step 0)", "s-."),
            ("dsc_awakened", "Three-Door DSC S=2048 (Awakened)", "^-"),
        ]:
            agg = summary[cfg_key]["part_a"][dk]["agg"]
            bmap = agg.get("bucket_ppl_mean", {})
            bkts = [name for _, _, name in BUCKET_EDGES if name in bmap]
            vals = [bmap[b] for b in bkts]
            if bkts:
                ax.plot(bkts, vals, style, lw=2.0, markersize=6, label=label)
        ax.set_title(f"{title} — Positional Bucket PPL")
        ax.set_xlabel("Token Position Window")
        ax.set_ylabel("Perplexity (lower is better)")
        ax.legend(fontsize=8)
        for tick in ax.get_xticklabels():
            tick.set_rotation(25)

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_pg19_govreport_ppl.png", dpi=160)
    plt.close(fig)

    # Fig 2: Multi-Needle Concurrent NIAH (City-Guide 4K..128K + PG19 Book 4K..32K)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Left: City-Guide K=4 vs K=8 vs Standard K=4
    cg_dsc = summary["dsc_awakened"]["part_b"]["city_guide"]
    cg_std = summary["standard"]["part_b"]["city_guide"]
    ctxs = [4096, 16384, 32768, 65536, 131072]
    x = np.arange(len(ctxs))
    w = 0.26

    def _lookup(rows, c, k):
        for r in rows:
            if r["ctx_len"] == c and r["k_needles"] == k and r["status"] == "OK":
                return 100.0 * r["per_needle_recall"]
        return 0.0

    std_k4 = [_lookup(cg_std, c, 4) for c in ctxs]
    dsc_k4 = [_lookup(cg_dsc, c, 4) for c in ctxs]
    dsc_k8 = [_lookup(cg_dsc, c, 8) for c in ctxs]

    axes[0].bar(x - w, std_k4, width=w, color="#d62728", label="Standard 4-bit (K=4, OOM>=16K)")
    axes[0].bar(x, dsc_k4, width=w, color="#1f77b4", label="Three-Door S=2048 (K=4)")
    axes[0].bar(x + w, dsc_k8, width=w, color="#2ca02c", label="Three-Door S=2048 (K=8)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c//1024}K" for c in ctxs])
    axes[0].set_ylim(0, 114)
    axes[0].set_title("Multi-Needle Concurrent Recall (City-Guide)")
    axes[0].set_ylabel("Per-Needle Exact Recall (%)")
    axes[0].legend(fontsize=8)

    # Right: Real High-Entropy PG19 Natural-Book Haystack (K=1 & K=4)
    pg_dsc = summary["dsc_awakened"]["part_b"]["pg19"]
    pg_std = summary["standard"]["part_b"]["pg19"]
    p_ctxs = [4096, 16384, 32768]
    px = np.arange(len(p_ctxs))
    p_std_k4 = [_lookup(pg_std, c, 4) for c in p_ctxs]
    p_dsc_k1 = [_lookup(pg_dsc, c, 1) for c in p_ctxs]
    p_dsc_k4 = [_lookup(pg_dsc, c, 4) for c in p_ctxs]

    axes[1].bar(px - w, p_std_k4, width=w, color="#d62728", label="Standard 4-bit (K=4, OOM>=16K)")
    axes[1].bar(px, p_dsc_k1, width=w, color="#9467bd", label="Three-Door S=2048 (K=1)")
    axes[1].bar(px + w, p_dsc_k4, width=w, color="#1f77b4", label="Three-Door S=2048 (K=4)")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels([f"{c//1024}K" for c in p_ctxs])
    axes[1].set_ylim(0, 114)
    axes[1].set_title("Multi-Needle Recall inside Real PG19 Books (High-Entropy)")
    axes[1].set_ylabel("Per-Needle Exact Recall (%)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_multi_needle_niah.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Dir 6: PG19 / GovReport / Multi-Needle NIAH")
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument(
        "--adapter-pt",
        type=Path,
        default=Path("/mnt/e/antiPlay/special/results/dir5_s2048/three_door_awakened_adapter.pt"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/long_bench_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir6_long_bench"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--reuse-phase-a", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        guard = memory_guard.install_memory_guard()
        print(f"GPU: {torch.cuda.get_device_name(0)} | Dynamic VRAM Cap: {guard.vram_cap_info}", flush=True)

    tok = load_tokenizer(args.model_dir)
    pg_docs, gov_docs = load_long_bench_documents(args.cache_dir, tok)
    print(f"Loaded {len(pg_docs)} PG19 books & {len(gov_docs)} GovReport docs:", flush=True)
    for d in pg_docs + gov_docs:
        print(f"  - {d['title']} ({d['total_tokens']} tok)", flush=True)

    filler_city = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))
    # High-entropy natural prose pool from PG19 book 0 beyond 65K mark (disjoint from Part A 64K slice!)
    pg_book0_ids = pg_docs[0]["ids"]
    filler_pg19 = pg_book0_ids[70000 : 110000] if len(pg_book0_ids) > 110000 else pg_docs[1]["ids"][:40000]

    partial_path = args.out_dir / "dir6_partial.json"

    def _save_state(obj: dict):
        partial_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

    # -----------------------------------------------------------------------
    # PHASE A: Standard Llama-3.1-8B-Instruct (4-bit) up to 8K
    # -----------------------------------------------------------------------
    phase_a_path = args.out_dir / "dir6_phaseA.json"
    if args.reuse_phase_a and phase_a_path.exists():
        print(f"\n=== PHASE A: Reusing cached {phase_a_path} ===", flush=True)
        std_res = json.loads(phase_a_path.read_text())
    else:
        print("\n=== PHASE A: Standard Llama-3.1-8B (4-bit) ===", flush=True)
        std_model = Llama31Model4Bit.from_mlx_dir(
            args.model_dir, mode="standard", tcfg=ThreeDoorConfig(compute_dtype=torch.float16), device=device
        )
        std_pg = []
        for d in pg_docs:
            r = evaluate_streaming_doc_ppl(std_model, d["ids"], 8192, device, chunk_size=args.chunk_size)
            r["title"] = d["title"]
            std_pg.append(r)
            print(f"  [Std PG19] {d['title'][:36]} | overall={r.get('overall_ppl', -1):.3f} | 8K={r.get('cum_ppl', {}).get('8192', -1):.3f}", flush=True)

        std_gov = []
        for d in gov_docs:
            r = evaluate_streaming_doc_ppl(std_model, d["ids"], 8192, device, chunk_size=args.chunk_size)
            r["title"] = d["title"]
            std_gov.append(r)
            print(f"  [Std Gov]  {d['title']} | overall={r.get('overall_ppl', -1):.3f} | 8K={r.get('cum_ppl', {}).get('8192', -1):.3f}", flush=True)

        std_cg = []
        for ctx, k in [(4096, 4), (4096, 8), (8192, 4), (16384, 4)]:
            r = evaluate_multi_needle_case(
                std_model, tok, filler_city, "city_guide", ctx, k, device, chunk_size=args.chunk_size, test_joint_prompt=(k == 4 and ctx == 4096)
            )
            std_cg.append(r)
            print(f"  [Std Multi-NIAH City] ctx={ctx:5d} K={k} -> recall={r['per_needle_recall']*100:.1f}% ({r['status']})", flush=True)

        std_pg_niah = []
        for ctx, k in [(4096, 4), (8192, 4), (16384, 4)]:
            r = evaluate_multi_needle_case(
                std_model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=args.chunk_size
            )
            std_pg_niah.append(r)
            print(f"  [Std Multi-NIAH PG19] ctx={ctx:5d} K={k} -> recall={r['per_needle_recall']*100:.1f}% ({r['status']})", flush=True)

        std_res = {
            "part_a": {
                "pg19": {"docs": std_pg, "agg": aggregate_doc_metrics(std_pg)},
                "govreport": {"docs": std_gov, "agg": aggregate_doc_metrics(std_gov)},
            },
            "part_b": {"city_guide": std_cg, "pg19": std_pg_niah},
        }
        phase_a_path.write_text(json.dumps(std_res, indent=2, ensure_ascii=False))
        del std_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PHASE B: Three-Door DSC S=2048 (Step 0 Phantom Lock vs Awakened)
    # -----------------------------------------------------------------------
    print("\n=== PHASE B: Three-Door DSC S=2048 (Step 0 vs Awakened) ===", flush=True)
    tcfg = ThreeDoorConfig(compute_dtype=torch.float16, window_size=256, c2_slots=2048, c2_dedup=True)
    dsc_model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="three_door", tcfg=tcfg, device=device)
    cal_ids = torch.tensor([pg_docs[0]["ids"][:512]], dtype=torch.long)
    dsc_model.calibrate_door1_median(cal_ids)
    dsc_model.calibrate_spike_guard_threshold(100.0)

    def _run_part_a(tag: str):
        pg_runs, gov_runs = [], []
        for i, d in enumerate(pg_docs):
            lim = 65536 if i == 0 else 32768
            r = evaluate_streaming_doc_ppl(dsc_model, d["ids"], lim, device, chunk_size=args.chunk_size)
            r["title"] = d["title"]
            pg_runs.append(r)
            print(
                f"  [{tag} PG19] {d['title'][:34]} ({lim} tok) | overall={r['overall_ppl']:.3f} | "
                f"D1_trig={r['door1_triggers']} | D3_ratio={r['door3_ratio_mean']:.4f} | VRAM={r['peak_vram_mb']:.1f}",
                flush=True,
            )
        for d in gov_docs:
            r = evaluate_streaming_doc_ppl(dsc_model, d["ids"], 16384, device, chunk_size=args.chunk_size)
            r["title"] = d["title"]
            gov_runs.append(r)
            print(
                f"  [{tag} Gov]  {d['title']} (16384 tok) | overall={r['overall_ppl']:.3f} | "
                f"D1_trig={r['door1_triggers']} | D3_ratio={r['door3_ratio_mean']:.4f}",
                flush=True,
            )
        return {
            "pg19": {"docs": pg_runs, "agg": aggregate_doc_metrics(pg_runs)},
            "govreport": {"docs": gov_runs, "agg": aggregate_doc_metrics(gov_runs)},
        }

    step0_part_a = _run_part_a("DSC-Step0")
    summary = {"standard": std_res, "dsc_step0": {"part_a": step0_part_a}, "dsc_awakened": {}}
    _save_state(summary)

    # Load Stage 4 Awakened S=2048 Adapter weights in-place (zero model reload!)
    print(f"\n=== Loading Awakened S=2048 Adapter: {args.adapter_pt} ===", flush=True)
    dsc_model.load_adapter_state_dict(torch.load(args.adapter_pt, map_location="cpu"))

    awk_part_a = _run_part_a("DSC-Awakened")
    summary["dsc_awakened"]["part_a"] = awk_part_a
    _save_state(summary)

    print("\n=== Part B: Multi-Needle Concurrent NIAH ===", flush=True)
    cg_cases = [
        (4096, 2, False), (4096, 4, True), (4096, 8, False),
        (16384, 2, False), (16384, 4, True), (16384, 8, False),
        (32768, 4, True), (32768, 8, False),
        (65536, 4, False), (65536, 8, False),
        (131072, 4, False),
    ]
    awk_cg = []
    for ctx, k, do_j in cg_cases:
        r = evaluate_multi_needle_case(
            dsc_model, tok, filler_city, "city_guide", ctx, k, device, chunk_size=args.chunk_size, test_joint_prompt=do_j
        )
        awk_cg.append(r)
        j_str = f" | jointK4={r['joint_prompt_k4']['recall']*100:.0f}%" if r.get("joint_prompt_k4") else ""
        print(
            f"  [Awakened Multi-NIAH City] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) "
            f"| VRAM={r['peak_vram_mb']:.1f} MB | t={r['total_s']:.1f}s{j_str}",
            flush=True,
        )
        summary["dsc_awakened"]["part_b"] = {"city_guide": awk_cg, "pg19": []}
        _save_state(summary)

    pg_cases = [(4096, 1), (4096, 4), (16384, 1), (16384, 4), (32768, 1), (32768, 4)]
    awk_pg_niah = []
    for ctx, k in pg_cases:
        r = evaluate_multi_needle_case(
            dsc_model, tok, filler_pg19, "pg19", ctx, k, device, chunk_size=args.chunk_size
        )
        awk_pg_niah.append(r)
        print(
            f"  [Awakened Multi-NIAH PG19] ctx={ctx:6d} K={k} -> {r['hits']}/{k} ({r['per_needle_recall']*100:.1f}%) "
            f"| VRAM={r['peak_vram_mb']:.1f} MB | t={r['total_s']:.1f}s",
            flush=True,
        )
        summary["dsc_awakened"]["part_b"] = {"city_guide": awk_cg, "pg19": awk_pg_niah}
        _save_state(summary)

    (args.out_dir / "dir6_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    plot_results(args.out_dir, summary)
    print(f"\n[Done] Dir 6 Long-Bench results & plots saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
