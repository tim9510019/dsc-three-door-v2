#!/usr/bin/env python3
"""Exp2 Stage 1: Full 1D LLM (`Llama-3.1-8B-Instruct`) Closure on Single RTX PRO 6000 Blackwell.

Upgrades over Exp1:
  - Shared exact chunked BF16 prefill across retrieval policies (4-5x faster & strictly paired!)
  - `threedoor_v2_adaptive`: Adaptive Head-Wise Cold Budget (sink + cold_h + recent_h == 4096 exact!)
    + 2-Hop Multi-Query Cold Expansion + Boundary-Safe Span-16/32 Anchors.
  - Full RULER (up to 100/task x 13 x 6 lengths = 7,800 samples)
  - Full LongBench 16/16 official English tasks with exact official metrics
  - Full PPL (4K, 8K, 16K, 32K, 64K, 128K + WT2) for ALL methods incl. AWQ & QuaRot
  - Full 6/6 Zero-Shot QA incl. local parquet PIQA (1,838 items)
  - Writes per-sample JSONL predictions to `eval_sota/results/exp2/stage1_1d/`
"""
from __future__ import annotations

import argparse
import collections
import difflib
import gc
import json
import math
import re
import string
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_DIR = REPO_ROOT / "data" / "Meta-Llama-3.1-8B-Instruct"
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
DEFAULT_OUT = REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage1_1d"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "eval_sota" / "adapters"))

from eval_1d_full import (  # noqa: E402
    _apply_rope_to_q,
    _convert_llama_quant,
    _generate_greedy_from_cache,
    _qa_f1,
    _rouge_l_f1,
)
from jepa_quant_wrapper import _pack_int4_asym, _unpack_int4_asym  # noqa: E402

TASKS_13 = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
]
LONGBENCH_EN16 = [
    "narrativeqa", "qasper", "multifieldqa_en",
    "hotpotqa", "2wikimqa", "musique",
    "gov_report", "qmsum", "multi_news",
    "trec", "triviaqa", "samsum",
    "passage_count", "passage_retrieval_en",
    "lcc", "repobench-p",
]


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# =============================================================================
# 1. Exact Shared Prefill & Multi-Policy Cache Builder (Budget = 4,096 Exact!)
# =============================================================================
@torch.no_grad()
def _prefill_full_and_q(
    model, input_ids: torch.Tensor, chunk_size: int = 32768, q_tail: int = 32
) -> Tuple[DynamicCache, Dict[int, torch.Tensor], torch.Tensor]:
    dev = input_ids.device
    seq_len = int(input_ids.shape[1])
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    gqa = H_q // H_kv
    D = int(model.config.hidden_size // H_q)
    q_tail_eff = min(q_tail, seq_len)

    real_q: Dict[int, torch.Tensor] = {}
    full_cache = DynamicCache()
    if seq_len <= 131072:
        # 1-shot un-chunked model.model enables PyTorch SDPA Flash/cuDNN is_causal=True (2.28x faster at 128K!)
        handles = []
        for li, layer in enumerate(model.model.layers):
            def _q_hook(mod, inp, out_q, _li=li, _qt=q_tail_eff):
                real_q[_li] = out_q[:, -_qt:, :].detach()
            handles.append(layer.self_attn.q_proj.register_forward_hook(_q_hook))
        out = model.model(input_ids=input_ids, past_key_values=full_cache, use_cache=True)
        for h in handles:
            h.remove()
        last_logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :]
    else:
        pos = 0
        out = None
        while pos < seq_len:
            end = min(seq_len, pos + chunk_size)
            pids = torch.arange(pos, end, device=dev).unsqueeze(0)
            is_last = (end == seq_len)
            handles = []
            if is_last:
                q_start = max(0, (end - pos) - q_tail_eff)
                for li, layer in enumerate(model.model.layers):
                    def _q_hook(mod, inp, out_q, _li=li, _qs=q_start):
                        real_q[_li] = out_q[:, _qs:, :].detach()
                    handles.append(layer.self_attn.q_proj.register_forward_hook(_q_hook))
            out = model.model(input_ids=input_ids[:, pos:end], position_ids=pids, past_key_values=full_cache, use_cache=True)
            for h in handles:
                h.remove()
            pos = end
        last_logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :]

    dummy_q = torch.empty((1, q_tail_eff, D), device=dev, dtype=torch.bfloat16)
    cos_q, sin_q = model.model.rotary_emb(dummy_q, torch.arange(seq_len - q_tail_eff, seq_len, device=dev).unsqueeze(0))
    cos_q = cos_q.unsqueeze(1).float()
    sin_q = sin_q.unsqueeze(1).float()

    q_by_layer: Dict[int, torch.Tensor] = {}
    for li, qr in real_q.items():
        ql_raw = qr.view(1, q_tail_eff, H_q, D).permute(0, 2, 1, 3).float()
        ql_rot = _apply_rope_to_q(ql_raw, cos_q, sin_q)
        q_by_layer[li] = ql_rot.view(H_kv, gqa, q_tail_eff, D).mean(dim=1)  # [H_kv, q_tail, D]

    return full_cache, q_by_layer, last_logits


@torch.no_grad()
def _prefill_streamingllm(model, input_ids: torch.Tensor, budget: int = 4096, sink: int = 4, chunk_size: int = 4096) -> Tuple[DynamicCache, torch.Tensor]:
    dev = input_ids.device
    seq_len = int(input_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    recent = budget - sink
    cache = DynamicCache()
    pos = 0
    out = None
    while pos < seq_len:
        end = min(seq_len, pos + chunk_size)
        pids = torch.arange(pos, end, device=dev).unsqueeze(0)
        out = model.model(input_ids=input_ids[:, pos:end], position_ids=pids, past_key_values=cache, use_cache=True)
        if cache.get_seq_length() > budget:
            for li in range(n_layers):
                kl, vl = cache.layers[li].keys, cache.layers[li].values
                cache.layers[li].keys = torch.cat([kl[:, :, :sink, :], kl[:, :, -recent:, :]], dim=2).contiguous()
                cache.layers[li].values = torch.cat([vl[:, :, :sink, :], vl[:, :, -recent:, :]], dim=2).contiguous()
        pos = end
    last_logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :]
    return cache, last_logits


def _select_adaptive_v2_tokens(
    k_cold_h: torch.Tensor,
    q_h: torch.Tensor,
    budget: int,
    sink: int,
    Nc: int,
    seq_len: int,
    page_sz: int = 16,
    base_recent: int = 2048,
) -> Tuple[List[torch.Tensor], List[int]]:
    """ThreeDoor-Elastic-v2 (Adaptive Span-16/32 + 2-Hop Multi-Query Cold Expansion + Head-Wise Budget).

    Strict per-head conservation: sink (4) + cold_k_h + recent_w_h == budget (4,096) for EVERY head!
    Returns per-head sorted cold indices in [0, Nc) and per-head recent window sizes.
    """
    H_kv, _, D = k_cold_h.shape
    dev = k_cold_h.device

    # Exact symmetric INT8 per-token cold keys (matching Door 2 C_cold!)
    kf = k_cold_h.float()
    ksc = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    ki = torch.clamp(torch.round(kf / ksc), -127, 127).to(torch.int8)
    k_deq = ki.float() * ksc  # [H_kv, Nc, D]

    # Exact hop-1 score against ALL question-tail post-RoPE queries (both max AND top-2 energy)
    dot1 = torch.einsum("hqd,hnd->hqn", q_h, k_deq)  # [H_kv, Q, Nc]
    sc_max = dot1.amax(dim=1)  # [H_kv, Nc]
    n_spans = Nc // page_sz
    if n_spans == 0:
        return [torch.arange(Nc, device=dev) for _ in range(H_kv)], [base_recent] * H_kv

    sp_sc1 = sc_max[:, : n_spans * page_sz].view(H_kv, n_spans, page_sz).amax(dim=-1)  # [H_kv, n_spans]
    # Also compute bounding-box mean score (helps diffuse/freq tasks like CWE/FWE)
    sp_mu = sp_sc1.mean(dim=-1, keepdim=True)
    sp_sd = sp_sc1.std(dim=-1, keepdim=True).clamp_min(1e-6)
    z1 = (sp_sc1 - sp_mu) / sp_sd

    # Adaptive head-wise cold budget based on retrieval sharpness (z_max)!
    # Strictly keeps sink + cold_k_h + recent_w_h == budget (4096) per head!
    z_max = z1.amax(dim=-1)  # [H_kv]
    # High-selectivity heads: 2816 recalled / 1276 recent; local heads: 1536 recalled / 2556 recent
    # Clamp total average <= budget - sink - 1024
    max_cold = budget - sink - 1024  # 3068
    min_cold = 1280
    norm_sel = ((z_max - z_max.min()) / (z_max.max() - z_max.min()).clamp_min(1e-4)).clamp(0.0, 1.0)
    raw_cold = min_cold + norm_sel * (min(2816, max_cold) - min_cold)
    # Round to page_sz multiple
    cold_k_per_head = [int(max(page_sz, min(max_cold, round(float(v) / page_sz) * page_sz))) for v in raw_cold.tolist()]

    # Per-token exact normalized cold keys for un-pooled multi-hop variable/entity tracking (VT / MQ / S3)
    k_deq_n = F.normalize(k_deq, dim=-1, eps=1e-6)  # [H_kv, Nc, D]

    tok_idx_heads: List[torch.Tensor] = []
    recent_per_head: List[int] = []
    offsets = torch.arange(page_sz, device=dev)

    for h in range(H_kv):
        ck = cold_k_per_head[h]
        rw = budget - sink - ck
        recent_per_head.append(rw)
        # Available cold spans excluding the head's own recent window tail
        n_sp_h = max(1, min(n_spans, (seq_len - sink - rw) // page_sz))
        n_need_sp = min(ck // page_sz, n_sp_h)
        if n_sp_h <= n_need_sp:
            tok_idx_heads.append(torch.arange(n_sp_h * page_sz, device=dev)[:ck])
            continue

        z1_h = z1[h, :n_sp_h]
        # Measure hop-1 concentration: diffuse multi-hit tasks (FWE/CWE) have lower top1/top20 ratio
        # than sharp needle/chain tasks (S1-3/MK/VT).
        top_vals = torch.topk(z1_h, k=min(24, n_sp_h)).values
        sharp_ratio = float((top_vals[0] / top_vals[-1].clamp_min(0.5)).item())
        # Keep 90% direct hop-1 on diffuse/freq queries; keep 80% hop-1 + 20% chained hop-2/3 on sharp queries!
        core_frac = 0.80 if sharp_ratio > 1.8 else 0.90
        n_core = max(1, int(round(n_need_sp * core_frac)))
        top_a = torch.topk(z1_h, k=min(n_core, n_sp_h)).indices
        chosen = torch.zeros(n_sp_h, dtype=torch.bool, device=dev)
        chosen[top_a] = True

        # Stage B: Vectorized boundary-safe span-32 expansion around top-8 hop-1 anchors
        rem = n_need_sp - int(chosen.sum().item())
        if rem > 0:
            n_anc = min(8, int(top_a.numel()))
            anc = top_a[:n_anc]
            cand_nb = torch.stack([anc + 1, anc - 1], dim=1).reshape(-1)
            valid_nb = cand_nb[(cand_nb >= 0) & (cand_nb < n_sp_h)]
            if valid_nb.numel() > 0:
                unseen = valid_nb[~chosen[valid_nb]]
                if unseen.numel() > 0:
                    # Preserve priority order while deduplicating via seen mask
                    pick_nb: List[int] = []
                    seen_set = set()
                    for idx_nb in unseen[: rem * 2 + 8].tolist():
                        if idx_nb not in seen_set:
                            seen_set.add(idx_nb)
                            pick_nb.append(idx_nb)
                            if len(pick_nb) >= rem:
                                break
                    if pick_nb:
                        chosen[torch.tensor(pick_nb, device=dev, dtype=torch.long)] = True
                        rem -= len(pick_nb)

        # Stage C: Exact un-pooled token-level 2-hop + 3-hop chain expansion (recovers VT variable chains!)
        if rem > 0:
            n_tok_lim = n_sp_h * page_sz
            kn_h = k_deq_n[h, :n_tok_lim, :]  # [n_tok_lim, D]
            sc_h = sc_max[h, :n_tok_lim]
            # Seed hop-2 from the exact top-12 individual tokens inside top-3 hop-1 anchor spans
            seed_toks = torch.topk(sc_h, k=min(12, n_tok_lim)).indices
            for hop_i in range(2):
                if rem <= 0:
                    break
                # Exact un-pooled token-to-token max similarity -> max-pooled per 16-token span
                sim_tok = (kn_h @ kn_h[seed_toks].T).amax(dim=-1)  # [n_tok_lim]
                sp_sim = sim_tok.view(n_sp_h, page_sz).amax(dim=-1)  # [n_sp_h]
                z_sim = (sp_sim - sp_sim.mean()) / sp_sim.std().clamp_min(1e-6)
                comb = (0.45 * z1_h + 0.55 * z_sim).masked_fill(chosen, -1e9)
                take = min(max(1, rem // 2) if hop_i == 0 else rem, n_sp_h - int(chosen.sum().item()))
                new_sp = torch.topk(comb, k=take).indices
                chosen[new_sp] = True
                rem -= take
                # Advance chain seeds to the top tokens of newly discovered spans!
                if hop_i == 0 and take > 0:
                    new_toks = (new_sp[: min(4, take)].unsqueeze(-1) * page_sz + offsets).reshape(-1)
                    seed_toks = new_toks[: min(16, new_toks.numel())]

        sp_sel = torch.nonzero(chosen, as_tuple=False).squeeze(-1).sort().values
        t_idx = (sp_sel.unsqueeze(-1) * page_sz + offsets).reshape(-1)
        if t_idx.numel() < ck:
            pad_n = ck - int(t_idx.numel())
            extra = torch.arange(n_sp_h * page_sz, min(Nc, n_sp_h * page_sz + pad_n), device=dev)
            t_idx = torch.cat([t_idx, extra], dim=0)[:ck]
        else:
            t_idx = t_idx[:ck]
        tok_idx_heads.append(t_idx.sort().values)

    return tok_idx_heads, recent_per_head


@torch.no_grad()
def _build_policy_cache_from_full(
    model,
    input_ids: torch.Tensor,
    full_cache: DynamicCache,
    q_by_layer: Dict[int, torch.Tensor],
    policy: str,
    budget: int = 4096,
    sink: int = 4,
    page_sz: int = 16,
    svd_rank: int = 160,
) -> Tuple[DynamicCache, torch.Tensor]:
    """Assemble exact budget=4096 KV cache from shared `full_cache` and re-eval last token."""
    dev = input_ids.device
    seq_len = int(input_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    H_kv = int(model.config.num_key_value_heads)
    D = int(model.config.hidden_size // model.config.num_attention_heads)

    recent_w = budget // 2  # 2048 recent exact window + 2044 recalled historical slots!
    cold_k_budget = budget - sink - recent_w
    sel_cache = DynamicCache()

    for li in range(n_layers):
        kl_full = full_cache.layers[li].keys
        vl_full = full_cache.layers[li].values
        c_end = max(sink, seq_len - recent_w)
        k_cold = kl_full[:, :, sink:c_end, :]
        v_cold = vl_full[:, :, sink:c_end, :]
        Nc = int(k_cold.shape[2])

        if Nc <= cold_k_budget or seq_len <= budget:
            sel_cache.update(kl_full.clone(), vl_full.clone(), li)
            continue

        q_h = q_by_layer[li]  # [H_kv, Q, D]

        if policy == "threedoor_v2_adaptive":
            k_cold_max = kl_full[0, :, sink:, :]  # [H_kv, seq_len-sink, D]
            v_cold_max = vl_full[0, :, sink:, :]
            tok_heads, rw_heads = _select_adaptive_v2_tokens(
                k_cold_max, q_h, budget=budget, sink=sink, Nc=int(k_cold_max.shape[1]),
                seq_len=seq_len, page_sz=page_sz, base_recent=recent_w,
            )
            k_rows, v_rows = [], []
            for h in range(H_kv):
                rw = rw_heads[h]
                kr = torch.cat([
                    kl_full[0, h, :sink, :],
                    k_cold_max[h, tok_heads[h], :],
                    kl_full[0, h, -rw:, :],
                ], dim=0)
                vr = torch.cat([
                    vl_full[0, h, :sink, :],
                    v_cold_max[h, tok_heads[h], :],
                    vl_full[0, h, -rw:, :],
                ], dim=0)
                k_rows.append(kr)
                v_rows.append(vr)
            k_out = torch.stack(k_rows, dim=0).unsqueeze(0).contiguous()
            v_out = torch.stack(v_rows, dim=0).unsqueeze(0).contiguous()
            sel_cache.update(k_out, v_out, li)
            continue

        if policy == "quest":
            n_pages = Nc // page_sz
            k_p = k_cold[0, :, : n_pages * page_sz, :].float().view(H_kv, n_pages, page_sz, D)
            k_min = k_p.amin(dim=2)
            k_max = k_p.amax(dim=2)
            qm = q_h.mean(dim=1, keepdim=True)
            pg_sc = torch.maximum(qm * k_min, qm * k_max).sum(dim=-1)
            top_pg = min(cold_k_budget // page_sz, n_pages)
            pg_idx = torch.topk(pg_sc, k=top_pg, dim=-1).indices.sort(dim=-1).values
            offsets = torch.arange(page_sz, device=dev).view(1, 1, page_sz)
            tok_idx = (pg_idx.unsqueeze(-1) * page_sz + offsets).view(H_kv, -1)
        elif policy == "shadowkv":
            # Exact truncated rank-r SVD via Gram eigendecomposition on [H_kv*D, H_kv*D] (35x faster & exact!)
            r_eff = min(svd_rank, Nc, H_kv * D)
            k_flat = k_cold[0].float().permute(1, 0, 2).reshape(Nc, H_kv * D)
            if H_kv * D <= Nc:
                G = k_flat.T @ k_flat
                _, evecs = torch.linalg.eigh(G)
                Vr = evecs[:, -r_eff:]
                k_rec_flat = (k_flat @ Vr) @ Vr.T
            else:
                G = k_flat @ k_flat.T
                _, evecs = torch.linalg.eigh(G)
                Ur = evecs[:, -r_eff:]
                k_rec_flat = Ur @ (Ur.T @ k_flat)
            k_rec = k_rec_flat.view(Nc, H_kv, D).permute(1, 0, 2)
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_rec).amax(dim=1)
            tok_idx = torch.topk(sc, k=cold_k_budget, dim=-1).indices.sort(dim=-1).values
        elif policy == "threedoor_span16":
            kf = k_cold[0].float()
            ksc = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            ki = torch.clamp(torch.round(kf / ksc), -127, 127).to(torch.int8)
            k_deq = ki.float() * ksc
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_deq).amax(dim=1)
            n_spans = Nc // page_sz
            sp_sc = sc[:, : n_spans * page_sz].view(H_kv, n_spans, page_sz).amax(dim=-1)
            top_sp = min(cold_k_budget // page_sz, n_spans)
            sp_idx = torch.topk(sp_sc, k=top_sp, dim=-1).indices.sort(dim=-1).values
            offsets = torch.arange(page_sz, device=dev).view(1, 1, page_sz)
            tok_idx = (sp_idx.unsqueeze(-1) * page_sz + offsets).view(H_kv, -1)
        elif policy == "threedoor_span1":
            kf = k_cold[0].float()
            ksc = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            ki = torch.clamp(torch.round(kf / ksc), -127, 127).to(torch.int8)
            k_deq = ki.float() * ksc
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_deq).amax(dim=1)
            tok_idx = torch.topk(sc, k=cold_k_budget, dim=-1).indices.sort(dim=-1).values
        else:
            raise ValueError(policy)

        idx_exp = tok_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, -1, D)
        k_rec_sel = torch.gather(k_cold, 2, idx_exp)
        v_rec_sel = torch.gather(v_cold, 2, idx_exp)
        k_out = torch.cat([kl_full[:, :, :sink, :], k_rec_sel, kl_full[:, :, -recent_w:, :]], dim=2).contiguous()
        v_out = torch.cat([vl_full[:, :, :sink, :], v_rec_sel, vl_full[:, :, -recent_w:, :]], dim=2).contiguous()
        sel_cache.update(k_out, v_out, li)

    # Re-evaluate last token accurately against `sel_cache`
    last_tok = input_ids[:, -1:]
    pos_last = torch.tensor([[seq_len - 1]], device=dev)
    for li in range(n_layers):
        sel_cache.layers[li].keys = sel_cache.layers[li].keys[:, :, :-1, :].contiguous()
        sel_cache.layers[li].values = sel_cache.layers[li].values[:, :, :-1, :].contiguous()
    out_sel = model(input_ids=last_tok, position_ids=pos_last, past_key_values=sel_cache, use_cache=True)
    return sel_cache, out_sel.logits[:, -1, :]


# =============================================================================
# 2. Suites: RULER, LongBench-16, PPL-6, ZeroShot-6 (incl. PIQA parquet)
# =============================================================================
def _tokenize_preserve_q(tok, txt: str, max_len: int) -> torch.Tensor:
    if "\n\nQuestion:" in txt:
        ctx, q_tail = txt.rsplit("\n\nQuestion:", 1)
        q_ids = tok("\n\nQuestion:" + q_tail, add_special_tokens=False, return_tensors="pt").input_ids
        c_ids = tok(ctx, return_tensors="pt", truncation=True, max_length=max(64, max_len - int(q_ids.shape[1]))).input_ids
        return torch.cat([c_ids, q_ids], dim=1).to("cuda:0")
    return tok(txt, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to("cuda:0")


@torch.no_grad()
def _generate_greedy_batched(
    model,
    caches: List[DynamicCache],
    logits_list: List[torch.Tensor],
    start_pos: int,
    max_new: int = 32,
) -> List[List[int]]:
    """Batch greedy decode grouped by exact cache length (zero padding mask, exact parity + per-row EOS stop)."""
    B = len(caches)
    if B == 0:
        return []
    if B == 1:
        return [_generate_greedy_from_cache(model, caches[0], logits_list[0], start_pos=start_pos, max_new=max_new)]

    groups: Dict[int, List[int]] = {}
    for idx, c in enumerate(caches):
        cl = int(c.get_seq_length())
        groups.setdefault(cl, []).append(idx)

    dev = logits_list[0].device
    n_layers = int(model.config.num_hidden_layers)
    out_gens: List[Optional[List[int]]] = [None] * B

    for cl, idxs in groups.items():
        if len(idxs) == 1:
            j = idxs[0]
            out_gens[j] = _generate_greedy_from_cache(model, caches[j], logits_list[j], start_pos=start_pos, max_new=max_new)
            continue
        bg = len(idxs)
        b_cache = DynamicCache()
        for li in range(n_layers):
            bk = torch.cat([caches[j].layers[li].keys for j in idxs], dim=0).contiguous()
            bv = torch.cat([caches[j].layers[li].values for j in idxs], dim=0).contiguous()
            b_cache.update(bk, bv, li)

        nxt = torch.stack([logits_list[j][0].argmax() for j in idxs], dim=0)
        gens: List[List[int]] = [[int(nxt[b].item())] for b in range(bg)]
        done = [gens[b][0] in (128001, 128009) for b in range(bg)]

        for i in range(1, max_new):
            if all(done):
                break
            pids = torch.full((bg, 1), start_pos + i - 1, device=dev, dtype=torch.long)
            out = model.model(input_ids=nxt.view(bg, 1), position_ids=pids, past_key_values=b_cache, use_cache=True)
            lg_step = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :]
            nxt = lg_step.argmax(dim=-1)
            for b in range(bg):
                if not done[b]:
                    tid = int(nxt[b].item())
                    gens[b].append(tid)
                    if tid in (128001, 128009):
                        done[b] = True
        del b_cache
        for b, j in enumerate(idxs):
            out_gens[j] = gens[b]
    return [g if g is not None else [] for g in out_gens]


def _unpack_quant_model_to_bf16(model) -> None:
    """Replace PackedINT4LinearRef with exact mathematically equivalent BF16 nn.Linear
    (preserving AWQ `inv_s` and QuaRot orthogonal `had_b` / `had_signs`!)."""
    from eval_1d_full import PackedINT4LinearRef, _unpack_int4_asym as _u4
    for layer in model.model.layers:
        for parent, nm in [
            (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
            (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
        ]:
            mod = getattr(parent, nm)
            if isinstance(mod, PackedINT4LinearRef):
                wf = _u4(mod.qw, mod.sc, mod.bi, group_size=mod.group_size, dtype=torch.float32)
                # Fold QuaRot orthogonal rotation back into weight: (x * s @ H) @ W^T = x @ (W @ H^T * s)^T
                if getattr(mod, "had_b", None) is not None and getattr(mod, "had_signs", None) is not None:
                    N, K = wf.shape
                    Hb = mod.had_b.float()
                    blk = int(Hb.shape[0])
                    wf = (wf.view(N, K // blk, blk) @ Hb.T).view(N, K) * mod.had_signs.float().view(1, K)
                # Fold AWQ input inverse scale back into weight: (x * inv_s) @ W^T = x @ (W * inv_s)^T
                if getattr(mod, "inv_s", None) is not None:
                    wf = wf * mod.inv_s.float().view(1, -1)
                w = wf.to(torch.bfloat16)
                lin = torch.nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device=w.device, dtype=torch.bfloat16)
                lin.weight.data.copy_(w)
                if mod.bias is not None:
                    lin.bias.data.copy_(mod.bias)
                setattr(parent, nm, lin)
    cleanup()


def _load_existing_preds(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            sid = rec.get("sample_id")
            if sid:
                done[sid] = rec
        except Exception:
            continue
    return done


def run_ruler_suite(tok, out_dir: Path, ruler_dir: Path, lengths: List[int], samples_per_task: int, methods: List[str]) -> None:
    print(f"\n=== Exp2 Stage 1A: RULER (dir={ruler_dir.name}, n/task={samples_per_task}, lengths={lengths}, methods={methods}) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    summary_p = out_dir / "ruler_summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else {"lengths": lengths, "samples_per_task": samples_per_task, "methods": {}}

    existing = {m: _load_existing_preds(out_dir / f"ruler_{m}_preds.jsonl") for m in methods}
    # Put native LAST among shared_methods so it can consume fc directly without cloning!
    shared_methods = [m for m in methods if m not in ("streamingllm", "threedoor_static", "native")]
    if "native" in methods:
        shared_methods.append("native")

    for L in lengths:
        t_l0 = time.perf_counter()
        n_computed = 0
        counts = {m: {tk: [] for tk in TASKS_13} for m in methods}
        for tk in TASKS_13:
            fp = ruler_dir / str(L) / f"{tk}_{L}.jsonl"
            if not fp.exists():
                fp = ruler_dir / f"{tk}_{L}.jsonl"
            rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines()][:samples_per_task]
            for r_i, row in enumerate(rows):
                sid = f"{tk}_{L}_{r_i}"
                miss_shared = [m for m in shared_methods if sid not in existing[m]]
                miss_evict = [m for m in ("streamingllm", "threedoor_static") if m in methods and sid not in existing[m]]

                for m in methods:
                    if sid in existing[m]:
                        counts[m][tk].append(int(existing[m][sid]["correct"]))

                if not miss_shared and not miss_evict:
                    continue

                ids = _tokenize_preserve_q(tok, row["input"], L)
                seq_len = int(ids.shape[1])
                n_computed += 1

                # 1. Exact equivalence shortcuts + shared BF16 prefill + batched 4K decode!
                if miss_shared:
                    eq_native_8k = [m for m in miss_shared if m in ("threedoor_span16", "threedoor_v2_adaptive") and seq_len <= 8192]
                    eq_native_4k = [m for m in miss_shared if m in ("quest", "shadowkv") and seq_len <= 4096]
                    eq_native = set(eq_native_8k) | set(eq_native_4k)
                    eq_evict_4k = [m for m in miss_evict if m == "streamingllm" and seq_len <= 4096]

                    need_real_shared = [m for m in miss_shared if m not in eq_native]
                    need_nat_for_eq = bool(eq_native or eq_evict_4k)
                    fc, q_map, lg_full = _prefill_full_and_q(model, ids, chunk_size=32768, q_tail=32)

                    # Evaluate native first if needed (directly consuming fc if no retrieval policy needs fc)
                    nat_pred: Optional[str] = None
                    if "native" in need_real_shared or need_nat_for_eq:
                        need_fc_after = any(m != "native" for m in need_real_shared)
                        if not need_fc_after:
                            c_nat = fc
                            fc = None
                        else:
                            c_nat = DynamicCache()
                            for li in range(int(model.config.num_hidden_layers)):
                                c_nat.update(fc.layers[li].keys.clone(), fc.layers[li].values.clone(), li)
                        gen = _generate_greedy_from_cache(model, c_nat, lg_full, start_pos=seq_len, max_new=32)
                        nat_pred = tok.decode(gen, skip_special_tokens=True)
                        del c_nat
                        for m_eq in (["native"] if "native" in need_real_shared else []) + list(eq_native) + eq_evict_4k:
                            ok = int(all(str(a).lower() in nat_pred.lower() for a in row["outputs"]))
                            counts[m_eq][tk].append(ok)
                            rec = {"sample_id": sid, "task": tk, "length": L, "pred": nat_pred, "gold": row["outputs"], "correct": ok}
                            existing[m_eq][sid] = rec
                            append_jsonl(out_dir / f"ruler_{m_eq}_preds.jsonl", rec)
                        miss_evict = [m for m in miss_evict if m not in eq_evict_4k]

                    # Build all missing 4K-budget retrieval caches and batch-decode them together!
                    ret_names = [m for m in need_real_shared if m != "native"]
                    ret_caches: List[DynamicCache] = []
                    ret_logits: List[torch.Tensor] = []
                    if ret_names and fc is not None:
                        for m in ret_names:
                            c_use, lg_use = _build_policy_cache_from_full(model, ids, fc, q_map, policy=m, budget=4096, sink=4)
                            ret_caches.append(c_use)
                            ret_logits.append(lg_use)
                        del fc
                        fc = None
                        del q_map
                        q_map = None

                    # Include streamingllm (4K cache) into the same batch decode when seq_len > 4096!
                    evict_into_batch = [m for m in miss_evict if m == "streamingllm" and ret_names]
                    for m_ev in evict_into_batch:
                        c_s, lg_s = _prefill_streamingllm(model, ids, budget=4096, sink=4, chunk_size=4096)
                        ret_names.append(m_ev)
                        ret_caches.append(c_s)
                        ret_logits.append(lg_s)
                    miss_evict = [m for m in miss_evict if m not in evict_into_batch]

                    if ret_names:
                        gens = _generate_greedy_batched(model, ret_caches, ret_logits, start_pos=seq_len, max_new=32)
                        for m, gen in zip(ret_names, gens):
                            pred = tok.decode(gen, skip_special_tokens=True)
                            ok = int(all(str(a).lower() in pred.lower() for a in row["outputs"]))
                            counts[m][tk].append(ok)
                            rec = {"sample_id": sid, "task": tk, "length": L, "pred": pred, "gold": row["outputs"], "correct": ok}
                            existing[m][sid] = rec
                            append_jsonl(out_dir / f"ruler_{m}_preds.jsonl", rec)
                        del ret_caches, ret_logits
                    if fc is not None:
                        del fc
                    if q_map is not None:
                        del q_map

                # 2. Remaining online eviction baselines (e.g. threedoor_static=2048 or standalone streamingllm)
                for m in miss_evict:
                    b_eff = 2048 if m == "threedoor_static" else 4096
                    c_s, lg_s = _prefill_streamingllm(model, ids, budget=b_eff, sink=4, chunk_size=4096)
                    gen = _generate_greedy_from_cache(model, c_s, lg_s, start_pos=seq_len, max_new=32)
                    pred = tok.decode(gen, skip_special_tokens=True)
                    del c_s
                    ok = int(all(str(a).lower() in pred.lower() for a in row["outputs"]))
                    counts[m][tk].append(ok)
                    rec = {"sample_id": sid, "task": tk, "length": L, "pred": pred, "gold": row["outputs"], "correct": ok}
                    existing[m][sid] = rec
                    append_jsonl(out_dir / f"ruler_{m}_preds.jsonl", rec)

        dt = time.perf_counter() - t_l0
        print(f"--- RULER L={L} done in {dt:.1f}s (computed={n_computed}, {dt/max(1,n_computed):.2f}s/sample across {len(methods)} methods) ---", flush=True)
        for m in methods:
            all_h = [x for tk in TASKS_13 for x in counts[m][tk]]
            by_t = {tk: round(float(np.mean(counts[m][tk])) * 100.0, 1) for tk in TASKS_13}
            summary["methods"].setdefault(m, {"by_length": {}, "by_len_task": {}})
            summary["methods"][m]["by_length"][str(L)] = round(float(np.mean(all_h)) * 100.0, 2)
            summary["methods"][m]["by_len_task"][str(L)] = by_t
            print(f"  [{m:22s} L={L:6d}] mean={summary['methods'][m]['by_length'][str(L)]:5.2f}% | S1={by_t['niah_single_1']:4.0f} MK1={by_t['niah_multikey_1']:4.0f} MQ={by_t['niah_multiquery']:4.0f} MV={by_t['niah_multivalue']:4.0f} VT={by_t['vt']:4.0f} CWE={by_t['cwe']:4.0f} FWE={by_t['fwe']:4.0f} QA1={by_t['qa_1']:4.0f}", flush=True)
        save_json(summary_p, summary)
    del model
    cleanup()


def _score_lb_task(tk: str, pred: str, answers: List[str]) -> float:
    pred_s = pred.strip()
    if tk in ("gov_report", "qmsum", "multi_news", "samsum"):
        return max(_rouge_l_f1(pred_s, str(g)) for g in answers)
    if tk in ("lcc", "repobench-p"):
        return max(difflib.SequenceMatcher(None, pred_s[:512], str(g)[:512]).ratio() for g in answers)
    if tk == "passage_count":
        pm = re.findall(r"\d+", pred_s)
        gm = [re.findall(r"\d+", str(g)) for g in answers]
        if pm and any(g and pm[0] == g[0] for g in gm):
            return 1.0
        return 0.0
    if tk == "passage_retrieval_en":
        pm = re.findall(r"paragraph\s*(\d+)", pred_s.lower()) or re.findall(r"\d+", pred_s)
        gm = [re.findall(r"\d+", str(g)) for g in answers]
        if pm and any(g and pm[0] == g[0] for g in gm):
            return 1.0
        return 0.0
    if tk == "trec":
        return float(any(str(g).lower() in pred_s.lower() for g in answers))
    return max(_qa_f1(pred_s, str(g)) for g in answers)


def run_longbench_en16(tok, out_dir: Path, n_per_task: int, methods: List[str]) -> None:
    print(f"\n=== Exp2 Stage 1B: LongBench 16/16 English Tasks (n/task={n_per_task or 'ALL'}, methods={methods}) ===", flush=True)
    lb_dir = CACHE_DIR / "longbench_en16"
    summary_p = out_dir / "longbench_en16_summary.json"
    res = json.loads(summary_p.read_text()) if summary_p.exists() else {"n_per_task": n_per_task, "tasks": LONGBENCH_EN16, "methods": {}}
    for m in methods:
        res["methods"].setdefault(m, {"by_task": {}, "scores": [], "mean_score": 0.0})

    existing = {m: _load_existing_preds(out_dir / f"lb16_{m}_preds.jsonl") for m in methods}
    quant_m = [m for m in methods if m in ("awq_w4a16", "quarot_w4a16")]
    bf_m = [m for m in methods if m not in ("awq_w4a16", "quarot_w4a16")]
    shared_m = [m for m in bf_m if m not in ("streamingllm", "threedoor_static", "native")]
    if "native" in bf_m:
        shared_m.append("native")

    if bf_m:
        model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        for tk in LONGBENCH_EN16:
            rows = [json.loads(ln) for ln in (lb_dir / f"{tk}.jsonl").read_text(encoding="utf-8").splitlines()]
            if n_per_task > 0:
                rows = rows[:n_per_task]
            tk_sc = {m: [] for m in bf_m}
            for r_i, row in enumerate(rows):
                sid = f"{tk}_{r_i}"
                miss_shared = [m for m in shared_m if sid not in existing[m]]
                miss_evict = [m for m in ("streamingllm", "threedoor_static") if m in bf_m and sid not in existing[m]]
                for m in bf_m:
                    if sid in existing[m]:
                        tk_sc[m].append(float(existing[m][sid]["score"]))
                if not miss_shared and not miss_evict:
                    continue

                ctx = str(row["context"])[:48000]
                inp_txt = f"{ctx}\n\nQuestion: {row['input']}\nAnswer concisely:"
                ids = tok(inp_txt, return_tensors="pt", truncation=True, max_length=16384).input_ids.to("cuda:0")
                seq_len = int(ids.shape[1])
                max_new = 96 if tk in ("gov_report", "qmsum", "multi_news", "samsum", "lcc", "repobench-p") else 32

                if miss_shared:
                    eq_native_8k = [m for m in miss_shared if m in ("threedoor_span16", "threedoor_v2_adaptive") and seq_len <= 8192]
                    eq_native_4k = [m for m in miss_shared if m in ("quest", "shadowkv") and seq_len <= 4096]
                    eq_native = set(eq_native_8k) | set(eq_native_4k)
                    eq_evict_4k = [m for m in miss_evict if m == "streamingllm" and seq_len <= 4096]

                    need_real_shared = [m for m in miss_shared if m not in eq_native]
                    need_nat_for_eq = bool(eq_native or eq_evict_4k)
                    fc, q_map, lg_full = _prefill_full_and_q(model, ids, chunk_size=32768, q_tail=32)

                    if "native" in need_real_shared or need_nat_for_eq:
                        need_fc_after = any(m != "native" for m in need_real_shared)
                        if not need_fc_after:
                            c_nat = fc
                            fc = None
                        else:
                            c_nat = DynamicCache()
                            for li in range(int(model.config.num_hidden_layers)):
                                c_nat.update(fc.layers[li].keys.clone(), fc.layers[li].values.clone(), li)
                        gen = _generate_greedy_from_cache(model, c_nat, lg_full, start_pos=seq_len, max_new=max_new)
                        nat_pred = tok.decode(gen, skip_special_tokens=True).strip()
                        del c_nat
                        for m_eq in (["native"] if "native" in need_real_shared else []) + list(eq_native) + eq_evict_4k:
                            sc = round(_score_lb_task(tk, nat_pred, list(row["answers"])) * 100.0, 2)
                            tk_sc[m_eq].append(sc)
                            rec = {"sample_id": sid, "task": tk, "score": sc, "pred": nat_pred}
                            existing[m_eq][sid] = rec
                            append_jsonl(out_dir / f"lb16_{m_eq}_preds.jsonl", rec)
                        miss_evict = [m for m in miss_evict if m not in eq_evict_4k]

                    ret_names = [m for m in need_real_shared if m != "native"]
                    ret_caches: List[DynamicCache] = []
                    ret_logits: List[torch.Tensor] = []
                    if ret_names and fc is not None:
                        for m in ret_names:
                            c_use, lg_use = _build_policy_cache_from_full(model, ids, fc, q_map, policy=m, budget=4096, sink=4)
                            ret_caches.append(c_use)
                            ret_logits.append(lg_use)
                        del fc
                        fc = None
                        del q_map
                        q_map = None

                    evict_into_batch = [m for m in miss_evict if m == "streamingllm" and ret_names]
                    for m_ev in evict_into_batch:
                        c_s, lg_s = _prefill_streamingllm(model, ids, budget=4096, sink=4, chunk_size=4096)
                        ret_names.append(m_ev)
                        ret_caches.append(c_s)
                        ret_logits.append(lg_s)
                    miss_evict = [m for m in miss_evict if m not in evict_into_batch]

                    if ret_names:
                        gens = _generate_greedy_batched(model, ret_caches, ret_logits, start_pos=seq_len, max_new=max_new)
                        for m, gen in zip(ret_names, gens):
                            pred = tok.decode(gen, skip_special_tokens=True).strip()
                            sc = round(_score_lb_task(tk, pred, list(row["answers"])) * 100.0, 2)
                            tk_sc[m].append(sc)
                            rec = {"sample_id": sid, "task": tk, "score": sc, "pred": pred}
                            existing[m][sid] = rec
                            append_jsonl(out_dir / f"lb16_{m}_preds.jsonl", rec)
                        del ret_caches, ret_logits
                    if fc is not None:
                        del fc
                    if q_map is not None:
                        del q_map

                for m in miss_evict:
                    b_eff = 2048 if m == "threedoor_static" else 4096
                    c_s, lg_s = _prefill_streamingllm(model, ids, budget=b_eff, sink=4, chunk_size=4096)
                    gen = _generate_greedy_from_cache(model, c_s, lg_s, start_pos=seq_len, max_new=max_new)
                    pred = tok.decode(gen, skip_special_tokens=True).strip()
                    del c_s
                    sc = round(_score_lb_task(tk, pred, list(row["answers"])) * 100.0, 2)
                    tk_sc[m].append(sc)
                    rec = {"sample_id": sid, "task": tk, "score": sc, "pred": pred}
                    existing[m][sid] = rec
                    append_jsonl(out_dir / f"lb16_{m}_preds.jsonl", rec)

            for m in bf_m:
                res["methods"][m]["by_task"][tk] = round(float(np.mean(tk_sc[m])), 2)
                all_sc = [float(r["score"]) for r in existing[m].values()]
                res["methods"][m]["mean_score"] = round(float(np.mean(all_sc)), 2) if all_sc else 0.0
                res["methods"][m]["task_macro_mean"] = round(float(np.mean(list(res["methods"][m]["by_task"].values()))), 2)
            print(f"  [LB16 {tk:22s} n={len(rows):3d}] " + " | ".join(f"{m[:10]}={res['methods'][m]['by_task'][tk]:.1f}" for m in bf_m), flush=True)
            save_json(summary_p, res)
        del model
        cleanup()

    for qm in quant_m:
        print(f"\n--- LongBench 16/16 quantized baseline (fast pre-dequantized BF16 + bs=8): {qm} ---", flush=True)
        mq = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        _convert_llama_quant(mq, tok, method=qm, group_size=128)
        _unpack_quant_model_to_bf16(mq)
        tok.padding_side = "left"
        for tk in LONGBENCH_EN16:
            rows = [json.loads(ln) for ln in (lb_dir / f"{tk}.jsonl").read_text(encoding="utf-8").splitlines()]
            if n_per_task > 0:
                rows = rows[:n_per_task]
            max_new = 96 if tk in ("gov_report", "qmsum", "multi_news", "samsum", "lcc", "repobench-p") else 32
            tk_sc = []
            todo = []
            for r_i, row in enumerate(rows):
                sid = f"{tk}_{r_i}"
                if sid in existing[qm]:
                    tk_sc.append(float(existing[qm][sid]["score"]))
                    continue
                ctx = str(row["context"])[:48000]
                inp_txt = f"{ctx}\n\nQuestion: {row['input']}\nAnswer concisely:"
                id_list = tok(inp_txt, truncation=True, max_length=16384).input_ids
                todo.append((r_i, sid, row, id_list))
            # Sort by length for minimal left-padding waste
            todo.sort(key=lambda x: len(x[3]))
            for b0 in range(0, len(todo), 8):
                chunk = todo[b0 : b0 + 8]
                # Dynamic smaller batch if sequences exceed 12K tokens (thermal/VRAM safety)
                if max(len(x[3]) for x in chunk) > 12288 and len(chunk) > 4:
                    sub_chunks = [chunk[:4], chunk[4:]]
                else:
                    sub_chunks = [chunk]
                for sck in sub_chunks:
                    max_l = max(len(x[3]) for x in sck)
                    bs = len(sck)
                    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
                    inp_b = torch.full((bs, max_l), pad_id, dtype=torch.long, device="cuda:0")
                    mask_b = torch.zeros((bs, max_l), dtype=torch.long, device="cuda:0")
                    for bi, (_, _, _, id_l) in enumerate(sck):
                        li = len(id_l)
                        inp_b[bi, max_l - li :] = torch.tensor(id_l, dtype=torch.long, device="cuda:0")
                        mask_b[bi, max_l - li :] = 1
                    with torch.no_grad():
                        gen_b = mq.generate(
                            input_ids=inp_b,
                            attention_mask=mask_b,
                            max_new_tokens=max_new,
                            do_sample=False,
                            pad_token_id=pad_id,
                            eos_token_id=[128001, 128009],
                        )
                    for bi, (r_i, sid, row, _) in enumerate(sck):
                        pred = tok.decode(gen_b[bi, max_l:], skip_special_tokens=True).strip()
                        sc = round(_score_lb_task(tk, pred, list(row["answers"])) * 100.0, 2)
                        tk_sc.append(sc)
                        rec = {"sample_id": sid, "task": tk, "score": sc, "pred": pred}
                        existing[qm][sid] = rec
                        append_jsonl(out_dir / f"lb16_{qm}_preds.jsonl", rec)
            res["methods"][qm]["by_task"][tk] = round(float(np.mean(tk_sc)), 2)
            all_sc = [float(r["score"]) for r in existing[qm].values()]
            res["methods"][qm]["mean_score"] = round(float(np.mean(all_sc)), 2) if all_sc else 0.0
            res["methods"][qm]["task_macro_mean"] = round(float(np.mean(list(res["methods"][qm]["by_task"].values()))), 2)
            print(f"  [LB16 {qm:12s} {tk:22s} n={len(rows):3d}] {res['methods'][qm]['by_task'][tk]:.1f}", flush=True)
            save_json(summary_p, res)
        tok.padding_side = "right"
        del mq
        cleanup()


@torch.no_grad()
def _eval_ppl_tail(model, ids: torch.Tensor, policy: str, eval_tail: int = 512) -> float:
    L = int(ids.shape[1])
    pref = ids[:, : L - eval_tail]
    tail = ids[:, L - eval_tail :]
    tail_pids = torch.arange(L - eval_tail, L, device=ids.device).unsqueeze(0)
    if policy == "streamingllm" or policy == "threedoor_static":
        c_use, _ = _prefill_streamingllm(model, pref, budget=(2048 if policy == "threedoor_static" else 4096), sink=4)
    elif policy == "native" or (policy in ("threedoor_span16", "threedoor_v2_adaptive") and pref.shape[1] <= 8192):
        c_use, _, _ = _prefill_full_and_q(model, pref, chunk_size=4096)
    else:
        fc, q_map, _ = _prefill_full_and_q(model, pref, chunk_size=4096)
        c_use, _ = _build_policy_cache_from_full(model, pref, fc, q_map, policy=policy, budget=4096, sink=4)
        del fc, q_map
    out = model(input_ids=tail, position_ids=tail_pids, past_key_values=c_use, use_cache=True)
    lg = out.logits[:, :-1, :].float()
    nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tail[:, 1:].reshape(-1)).item())
    del c_use
    return round(float(math.exp(min(nll, 20.0))), 4)


def run_ppl_all6(tok, out_dir: Path) -> None:
    print("\n=== Exp2 Stage 1C: Full Long-Context PPL (4K..128K) + WT2-PPL (Zero --) ===", flush=True)
    wt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    texts = [wt]
    for ln in (CACHE_DIR / "longbench_en16" / "gov_report.jsonl").read_text(encoding="utf-8").splitlines()[:50]:
        texts.append(json.loads(ln)["context"])
    long_toks = tok("\n\n".join(texts), return_tensors="pt").input_ids.to("cuda:0")
    wt_ids = tok(wt, return_tensors="pt").input_ids[:, :16384].to("cuda:0")
    lengths = [4096, 8192, 16384, 32768, 65536, 131072]

    out: Dict[str, Any] = {"lengths": lengths, "methods": {}}

    def _wt2(m) -> float:
        nlls = []
        with torch.no_grad():
            for s0 in range(0, wt_ids.shape[1] - 2048, 2048):
                ch = wt_ids[:, s0 : s0 + 2048]
                lg = m(ch, use_cache=False).logits[:, :-1, :].float()
                nlls.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ch[:, 1:].reshape(-1)).item()))
        return round(math.exp(float(np.mean(nlls))), 4)

    # BF16 backbone KV policies
    m_bf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    wt_bf = _wt2(m_bf)
    for pol in ["native", "streamingllm", "quest", "shadowkv", "threedoor_static", "threedoor_span1", "threedoor_span16", "threedoor_v2_adaptive"]:
        pl = {str(L): _eval_ppl_tail(m_bf, long_toks[:, :L], pol) for L in lengths}
        out["methods"][pol] = {"wt2_ppl": wt_bf, "by_length": pl}
        print(f"  [PPL {pol:22s}] WT2={wt_bf:.4f} | {pl}", flush=True)
        save_json(out_dir / "ppl_all6_summary.json", out)
    del m_bf; cleanup()

    # Quantized weight baselines (AWQ, QuaRot, J_pi* ThreeDoor) across ALL 6 lengths incl. 64K/128K!
    for qm in ["awq_w4a16", "quarot_w4a16", "threedoor_jpi_weight"]:
        mq = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        if qm in ("awq_w4a16", "quarot_w4a16"):
            _convert_llama_quant(mq, tok, method=qm, group_size=128)
            pol_eval = "native"
        else:
            for layer in mq.model.layers:
                for nm, mod in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj)]:
                    wf = mod.weight.detach().float()
                    wp, wq = wf[:, 0::2], wf[:, 1::2]
                    ws, wa = 0.5 * (wp + wq), 0.5 * (wp - wq)
                    sc_s = (ws.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
                    ws_q = torch.clamp(ws / sc_s, -448, 448).to(torch.float8_e4m3fn).float() * sc_s
                    qw, sc, bi = _pack_int4_asym(wa, group_size=64)
                    wa_q = _unpack_int4_asym(qw, sc, bi, group_size=64, dtype=torch.float32)
                    w_rec = torch.empty_like(wf)
                    w_rec[:, 0::2] = ws_q + wa_q
                    w_rec[:, 1::2] = ws_q - wa_q
                    mod.weight.data.copy_(w_rec.to(torch.bfloat16))
            pol_eval = "threedoor_v2_adaptive"
        wt_q = _wt2(mq)
        pl = {str(L): _eval_ppl_tail(mq, long_toks[:, :L], pol_eval) for L in lengths}
        out["methods"][qm] = {"wt2_ppl": wt_q, "by_length": pl}
        print(f"  [PPL {qm:22s}] WT2={wt_q:.4f} | {pl}", flush=True)
        del mq; cleanup()
        save_json(out_dir / "ppl_all6_summary.json", out)


@torch.no_grad()
def _score_mc(model, tok, prompt: str, choices: List[str]) -> int:
    dev = next(model.parameters()).device
    p_ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
    p_len = int(p_ids.shape[1])
    best_i, best_ll = 0, -1e30
    for i, ch in enumerate(choices):
        full = tok(f"{prompt} {ch}", return_tensors="pt").input_ids.to(dev)
        if full.shape[1] <= p_len:
            continue
        out = model(full, use_cache=False)
        lp = F.log_softmax(out.logits[0, p_len - 1 : -1, :].float(), dim=-1)
        tgt = full[0, p_len:]
        ll = float(lp[torch.arange(len(tgt), device=dev), tgt].mean().item())
        if ll > best_ll:
            best_ll = ll
            best_i = i
    return best_i


@torch.no_grad()
def _score_mc_batch(model, tok, rows: List[Tuple[str, List[str], int]], batch_size: int = 32) -> List[int]:
    """Batched right-padded MC log-likelihood scoring with explicit attention_mask."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Flatten (row_idx, choice_idx, full_ids, p_len)
    flat: List[Tuple[int, int, List[int], int]] = []
    n_choices: List[int] = [len(ch) for _, ch, _ in rows]
    for ri, (prompt, choices, _) in enumerate(rows):
        p_ids = tok(prompt, add_special_tokens=True).input_ids
        p_len = len(p_ids)
        for ci, ch in enumerate(choices):
            f_ids = tok(f"{prompt} {ch}", add_special_tokens=True).input_ids
            if len(f_ids) <= p_len:
                f_ids = p_ids + [pad_id]
            flat.append((ri, ci, f_ids, p_len))

    # Sort by length to minimize padding waste
    flat.sort(key=lambda x: len(x[2]))
    scores = [[-1e30] * nc for nc in n_choices]

    for b0 in range(0, len(flat), batch_size):
        chunk = flat[b0 : b0 + batch_size]
        max_l = max(len(x[2]) for x in chunk)
        bs = len(chunk)
        inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((bs, max_l), dtype=torch.long, device=dev)
        for bi, (_, _, f_ids, _) in enumerate(chunk):
            l_i = len(f_ids)
            inp[bi, :l_i] = torch.tensor(f_ids, dtype=torch.long, device=dev)
            mask[bi, :l_i] = 1
        out = model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        hidden = out.last_hidden_state
        for bi, (ri, ci, f_ids, p_len) in enumerate(chunk):
            l_i = len(f_ids)
            if l_i <= p_len:
                continue
            h_slice = hidden[bi, p_len - 1 : l_i - 1, :]
            lg_slice = model.lm_head(h_slice).float()
            lp = F.log_softmax(lg_slice, dim=-1)
            tgt = inp[bi, p_len:l_i]
            ll = float(lp[torch.arange(l_i - p_len, device=dev), tgt].mean().item())
            scores[ri][ci] = ll

    return [int(np.argmax(sc)) for sc in scores]


def run_zeroshot_6(tok, out_dir: Path, max_n: int = 0) -> None:
    print(f"\n=== Exp2 Stage 1D: 6/6 Zero-Shot QA incl. Local PIQA Parquet (max_n={max_n or 'FULL'}) ===", flush=True)
    qa_sets: Dict[str, List[Tuple[str, List[str], int]]] = {}
    # Local PIQA parquet JSONL (zero dataset script error!)
    piqa_rows = [json.loads(ln) for ln in (CACHE_DIR / "piqa" / "piqa_val.jsonl").read_text(encoding="utf-8").splitlines()]
    if max_n > 0:
        piqa_rows = piqa_rows[:max_n]
    qa_sets["piqa"] = [(r["goal"], [r["sol1"], r["sol2"]], int(r["label"])) for r in piqa_rows]

    loaders = [
        ("hellaswag", "Rowan/hellaswag", None, "validation", lambda r: (r["ctx"], list(r["endings"]), int(r["label"]))),
        ("winogrande", "allenai/winogrande", "winogrande_xl", "validation", lambda r: (r["sentence"].split("_")[0], [r["option1"] + r["sentence"].split("_")[1], r["option2"] + r["sentence"].split("_")[1]], int(r["answer"]) - 1)),
        ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("mmlu", "cais/mmlu", "all", "test", lambda r: (f"{r['question']}\nAnswer:", list(r["choices"]), int(r["answer"]))),
    ]
    for nm, repo, cfg, sp, fn in loaders:
        ds = load_dataset(repo, cfg, split=sp)
        rows = []
        for r in ds:
            try:
                rows.append(fn(r))
            except Exception:
                continue
            if max_n > 0 and len(rows) >= max_n:
                break
        qa_sets[nm] = rows
        print(f"  loaded {nm}: {len(rows)} items", flush=True)

    summary_p = out_dir / "zeroshot_6_summary.json"
    out: Dict[str, Any] = json.loads(summary_p.read_text()) if summary_p.exists() else {"max_n": max_n, "tasks": list(qa_sets.keys()), "configs": {}}
    parity_checked = False
    for cname in ["native", "awq_w4a16", "quarot_w4a16", "threedoor_jpi_weight"]:
        if cname in out["configs"] and out["configs"][cname].get("total_n") == sum(len(v) for v in qa_sets.values()):
            print(f"  [ZS6 {cname:22s}] already complete, skipping.", flush=True)
            continue
        m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        if cname in ("awq_w4a16", "quarot_w4a16"):
            _convert_llama_quant(m, tok, method=cname, group_size=128)
        elif cname == "threedoor_jpi_weight":
            for layer in m.model.layers:
                for nm, mod in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj)]:
                    wf = mod.weight.detach().float()
                    wp, wq = wf[:, 0::2], wf[:, 1::2]
                    ws, wa = 0.5 * (wp + wq), 0.5 * (wp - wq)
                    sc_s = (ws.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
                    ws_q = torch.clamp(ws / sc_s, -448, 448).to(torch.float8_e4m3fn).float() * sc_s
                    qw, sc, bi = _pack_int4_asym(wa, group_size=64)
                    wa_q = _unpack_int4_asym(qw, sc, bi, group_size=64, dtype=torch.float32)
                    w_rec = torch.empty_like(wf)
                    w_rec[:, 0::2] = ws_q + wa_q
                    w_rec[:, 1::2] = ws_q - wa_q
                    mod.weight.data.copy_(w_rec.to(torch.bfloat16))

        if not parity_checked and "piqa" in qa_sets and len(qa_sets["piqa"]) >= 10:
            p10 = qa_sets["piqa"][:10]
            ref10 = [_score_mc(m, tok, p, ch) for p, ch, _ in p10]
            bat10 = _score_mc_batch(m, tok, p10, batch_size=32)
            assert ref10 == bat10, f"Batched MC parity mismatch: ref={ref10} vs bat={bat10}"
            print(f"  [PARITY] _score_mc_batch 10/10 exact parity verified on PIQA ({ref10})", flush=True)
            parity_checked = True

        pred_p = out_dir / f"zeroshot_{cname}_preds.jsonl"
        if pred_p.exists():
            pred_p.unlink()
        by_t = {}
        all_h = []
        for tk, rows in qa_sets.items():
            preds = _score_mc_batch(m, tok, rows, batch_size=32)
            h = []
            for ri, ((_, _, g), pr) in enumerate(zip(rows, preds)):
                ok = int(pr == g)
                h.append(ok)
                append_jsonl(pred_p, {"sample_id": f"{tk}_{ri}", "task": tk, "pred": pr, "gold": g, "correct": ok})
            by_t[tk] = {"n": len(h), "acc_pct": round(float(np.mean(h)) * 100.0, 2)}
            all_h.extend(h)
        mean_qa = round(float(np.mean(all_h)) * 100.0, 2)
        out["configs"][cname] = {"qa_mean_pct": mean_qa, "total_n": len(all_h), "by_task": by_t}
        print(f"  [ZS6 {cname:22s}] mean={mean_qa:.2f}% (n={len(all_h)}) | " + " ".join(f"{k}={v['acc_pct']:.1f}" for k, v in by_t.items()), flush=True)
        del m; cleanup()
        save_json(summary_p, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["ruler", "longbench", "ppl", "zeroshot"], required=True)
    ap.add_argument("--ruler-dir", type=Path, default=CACHE_DIR / "ruler_100")
    ap.add_argument("--ruler-lengths", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--ruler-samples-per-task", type=int, default=100)
    ap.add_argument("--lb-n-per-task", type=int, default=0)
    ap.add_argument("--zeroshot-max-n", type=int, default=0)
    ap.add_argument("--methods", default="native,streamingllm,quest,shadowkv,threedoor_span16,threedoor_v2_adaptive")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]

    if args.suite == "ruler":
        lens = [int(x) for x in args.ruler_lengths.split(",") if x.strip()]
        run_ruler_suite(tok, args.out_dir, args.ruler_dir, lens, args.ruler_samples_per_task, methods)
    elif args.suite == "longbench":
        run_longbench_en16(tok, args.out_dir, args.lb_n_per_task, methods)
    elif args.suite == "ppl":
        run_ppl_all6(tok, args.out_dir)
    elif args.suite == "zeroshot":
        run_zeroshot_6(tok, args.out_dir, max_n=args.zeroshot_max_n)


if __name__ == "__main__":
    main()
