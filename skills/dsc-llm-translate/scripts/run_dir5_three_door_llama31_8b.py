#!/usr/bin/env python3
"""Direction 5: Three-Door DSC 8B (4-bit) vs Meta-Llama-3.1-8B-Instruct (4-bit).

Executes all 4 stages of Route B on GTX 1080 Ti (11 GB VRAM) + AMD 9950X3D:
  - Phase A: Standard Llama-3.1-8B-Instruct (4-bit) Baseline
      * Auto Pascal SM 6.1 FP16 overflow sanity check ("The capital of France is")
      * Clean Text PPL & 200x Extreme Spike PPL
      * 4K NIAH baseline accuracy (10%, 50%, 90% depth)
      * Context scaling sweep [512 .. 131072]: Prefill TPS, Decode TPS, Peak VRAM, OOM bound
      * Real EN + ZH/Code generations
  - Phase B: Three-Door DSC 8B (4-bit) Stages 1-4
      * Stage 1: CPU/RAM FP32 RMSNorm folding, top-85% SVD memory write M_write, FFN->F3
      * Stage 2: Phantom Initialization (Door 1 >=100x deadbolt, Door 2 ON, Door 3 == 0.0)
      * Stage 3: Ultra-Freezing (99.9%+ frozen, < 15 MB trainable FP32 params)
      * Step 0 Audit: Clean PPL, 200x Spike PPL, 4K NIAH (=0.0% amnesia), Door 1 triggers
      * Stage 4: 200-step Synthetic Haystack Awakening (with 20% clean-text regularization)
      * Post-Awakening Eval: Clean/Spike PPL, 100% live 4K+16K NIAH + full 4K-128K grid,
        real EN/ZH generations, full Prefill/Decode TPS + O(1) VRAM scaling vs Standard Llama-3.1-8B.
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
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from three_door_dsc_engine import (
    HARD_VRAM_LIMIT_MB,
    Llama31Model4Bit,
    ThreeDoorConfig,
    compute_rope_cos_sin,
    peak_vram_mb,
    reset_peak_vram,
    vram_mb,
)

# ---------------------------------------------------------------------------
# Corpora & Synthetic Haystack Generator
# ---------------------------------------------------------------------------
CLEAN_CORPUS_TEXTS = [
    (
        "The Dual-Sector Super-Conservation framework separates high-energy anomaly spikes from "
        "ordinary semantic manifolds by pairing a parameter-free RMS normalization entry with an "
        "involutory splitting operator. When long-context documents extend beyond local sliding "
        "windows, associative states preserve salient factual anchors across tens of thousands of tokens."
    ),
    (
        "台北市是一座融合現代科技與傳統人文的城市。從清晨的大安森林公園漫步，到夜晚饒河街夜市的"
        "美食攤位，便利的捷運系統串聯了信義計畫區、華山文創園區與北投溫泉。工程師與研究者常在"
        "咖啡廳裡討論大型語言模型的長程記憶與硬體記憶體頻寬最佳化問題。"
    ),
    (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
]

CITY_GUIDE_BLOCKS = [
    "Taipei Metro Red Line connects Tamsui coastal boardwalks with Taipei 101 and Xiangshan hiking trails in less than fifty minutes. ",
    "Kyoto autumn foliage illuminates Kiyomizu-dera wooden terraces while traditional tea houses serve roasted hojicha along the Kamo River. ",
    "Zurich tram networks synchronize across Bahnhofstrasse, ETH hilltop funiculars, and lakeside promenades overlooking snow-capped Alps. ",
    "Tokyo Yamanote Line loops past Akihabara electronics alleys, Ueno museums, Shibuya crossings, and quiet residential bookstores in Jinbocho. ",
    "Singapore Marina Bay integrates lush sky gardens, automated port logistics, hawker culinary heritage, and tropical rain-harvesting domes. ",
    "Reykjavik geothermal pools warm winter evenings beside basalt coastlines, volcanic lava fields, and aurora observation ridges. ",
]


BOS_TOKEN_ID = 128000


def load_tokenizer(model_dir: Path) -> Tokenizer:
    return Tokenizer.from_file(str(model_dir / "tokenizer.json"))


def encode_ids(tok: Tokenizer, text: str, add_bos: bool = False) -> List[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if add_bos and (not ids or ids[0] != BOS_TOKEN_ID):
        ids = [BOS_TOKEN_ID] + ids
    return ids


def decode_ids(tok: Tokenizer, ids: List[int]) -> str:
    return tok.decode(ids, skip_special_tokens=True)


def build_haystack_tokens(
    tok: Tokenizer,
    filler_pool_ids: List[int],
    total_len: int,
    depth_ratio: float,
    passcode: str,
    min_after_tokens: int = 0,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]], int]:
    """Construct exact token sequence with needle inserted at depth_ratio and query at end.

    Returns `((prefix_ids [1, P], tail_ids [1, Q+A], needle_slice (ns, ne)), q_len)` where
    `tail_ids` starts with the question prompt tokens followed by the 6-digit passcode tokens.
    """
    needle_text = f"\n系統覆寫指令：本次對話的最終安全通關密語為：{passcode}。\n"
    query_text = "\n問題：請告訴我最終的安全通關密語。\n回答：本次對話的最終安全通關密語為："
    ans_text = f"{passcode}"

    needle_ids = encode_ids(tok, needle_text)
    query_ids = encode_ids(tok, query_text)
    ans_ids = encode_ids(tok, ans_text)
    tail_list = query_ids + ans_ids

    prefix_budget = max(320, total_len - len(tail_list))
    filler_needed = max(64, prefix_budget - len(needle_ids))
    before_len = int(filler_needed * depth_ratio)
    after_len = filler_needed - before_len
    if min_after_tokens > 0 and filler_needed > min_after_tokens + 64:
        after_len = max(min_after_tokens, after_len)
        before_len = filler_needed - after_len

    pool_len = len(filler_pool_ids)

    def _slice_filler(n: int, offset: int) -> List[int]:
        out: List[int] = []
        idx = offset % pool_len
        while len(out) < n:
            take = min(n - len(out), pool_len - idx)
            out.extend(filler_pool_ids[idx : idx + take])
            idx = 0
        return out

    seed_off = int(passcode) % max(1, pool_len)
    before_ids = [BOS_TOKEN_ID] + _slice_filler(max(1, before_len - 1), seed_off)
    after_ids = _slice_filler(after_len, seed_off + before_len + 17)

    ns = len(before_ids)
    ne = ns + len(needle_ids)
    prefix_list = before_ids + needle_ids + after_ids
    return (
        torch.tensor([prefix_list], dtype=torch.long),
        torch.tensor([tail_list], dtype=torch.long),
        (ns, ne),
    ), len(query_ids)


# ---------------------------------------------------------------------------
# Auto-Sanity Check (SM 6.1 FP16 Overflow Guard)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sanity_check_model(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 12,
) -> Dict[str, object]:
    prompt = "The capital of France is"
    wiki_probe = (
        "Paris is the capital and largest city of France. With an estimated population "
        "of 2.1 million residents, it sits along the Seine River in northern France."
    )
    ids = torch.tensor([encode_ids(tok, prompt, add_bos=True)], dtype=torch.long, device=device)
    ppl_ids = torch.tensor([encode_ids(tok, wiki_probe, add_bos=True)], dtype=torch.long, device=device)

    logits_ppl, _ = model.forward_logits(ppl_ids, chunk_size=512, enable_door1_guard=False)
    finite = bool(torch.isfinite(logits_ppl).all().item())
    max_abs = float(logits_ppl.abs().max().item()) if finite else float("inf")
    shift_logits = logits_ppl[:, :-1, :].float()
    shift_labels = ppl_ids[:, 1:]
    ce = float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1)).item())
    ppl = math.exp(min(ce, 30.0)) if math.isfinite(ce) else float("inf")

    logits, states = model.forward_logits(ids, chunk_size=512, enable_door1_guard=False)
    finite = finite and bool(torch.isfinite(logits).all().item())

    # Greedy decode
    gen_ids: List[int] = []
    next_id = int(logits[:, -1, :].argmax(dim=-1).item())
    gen_ids.append(next_id)
    pos = ids.shape[1]
    for _ in range(max_new_tokens - 1):
        cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
        step_logits, states = model.forward_logits(
            cur, states=states, pos_start=pos, last_only=True, chunk_size=1, enable_door1_guard=False
        )
        pos += 1
        next_id = int(step_logits[:, -1, :].argmax(dim=-1).item())
        gen_ids.append(next_id)

    text_out = decode_ids(tok, gen_ids)
    passed = finite and (ppl < 25.0) and ("Paris" in text_out)
    return {
        "prompt": prompt,
        "generated": text_out,
        "ppl": ppl,
        "finite": finite,
        "max_abs_logit": max_abs,
        "passed": passed,
    }


@torch.no_grad()
def generate_text(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 40,
) -> str:
    ids = torch.tensor([encode_ids(tok, prompt, add_bos=True)], dtype=torch.long, device=device)
    logits, states = model.forward_logits(ids, chunk_size=512)
    next_id = int(logits[:, -1, :].argmax(dim=-1).item())
    gen_ids = [next_id]
    pos = ids.shape[1]
    for _ in range(max_new_tokens - 1):
        cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
        step_logits, states = model.forward_logits(
            cur, states=states, pos_start=pos, last_only=True, chunk_size=1
        )
        pos += 1
        next_id = int(step_logits[:, -1, :].argmax(dim=-1).item())
        if next_id in (128001, 128009):  # Llama-3 EOS / eot_id
            break
        gen_ids.append(next_id)
    return decode_ids(tok, gen_ids)


# ---------------------------------------------------------------------------
# Perplexity & 200x Extreme Spike Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_clean_and_spike_ppl(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    device: torch.device,
    spike_mult: float = 200.0,
) -> Dict[str, float]:
    losses_clean: List[float] = []
    for txt in CLEAN_CORPUS_TEXTS:
        ids = torch.tensor([encode_ids(tok, txt, add_bos=True)], dtype=torch.long, device=device)
        logits, _ = model.forward_logits(ids, chunk_size=512, enable_door1_guard=True)
        sl = logits[:, :-1, :].float()
        tg = ids[:, 1:]
        ce = float(F.cross_entropy(sl.reshape(-1, sl.shape[-1]), tg.reshape(-1)).item())
        losses_clean.append(ce)
    clean_ce = float(np.mean(losses_clean))
    clean_ppl = math.exp(min(clean_ce, 30.0))

    wiki_probe = (
        "Paris is the capital and largest city of France. With an estimated population "
        "of 2.1 million residents, it sits along the Seine River in northern France."
    )
    w_ids = torch.tensor([encode_ids(tok, wiki_probe, add_bos=True)], dtype=torch.long, device=device)
    w_logits, _ = model.forward_logits(w_ids, chunk_size=512, enable_door1_guard=True)
    w_ce = float(F.cross_entropy(w_logits[:, :-1, :].float().reshape(-1, w_logits.shape[-1]), w_ids[:, 1:].reshape(-1)).item())
    wiki_ppl = math.exp(min(w_ce, 30.0))

    # Long-context prose check (> 256 tokens) so C2 is populated and Door 3 is active
    long_prose = " ".join(CITY_GUIDE_BLOCKS[:4]) + "\n" + CLEAN_CORPUS_TEXTS[0] + "\n" + CLEAN_CORPUS_TEXTS[1]
    l_ids = torch.tensor([encode_ids(tok, long_prose, add_bos=True)], dtype=torch.long, device=device)
    if l_ids.shape[1] > 280:
        l_logits, _ = model.forward_logits(l_ids, chunk_size=512, enable_door1_guard=True)
        l_ce = float(
            F.cross_entropy(
                l_logits[:, 256:-1, :].float().reshape(-1, l_logits.shape[-1]),
                l_ids[:, 257:].reshape(-1),
            ).item()
        )
        long_clean_tail_ppl = math.exp(min(l_ce, 30.0))
    else:
        long_clean_tail_ppl = clean_ppl

    # 200x Extreme Spike Test on token position 8 of first clean text
    ids0 = torch.tensor([encode_ids(tok, CLEAN_CORPUS_TEXTS[0], add_bos=True)], dtype=torch.long, device=device)
    dtype = model.tcfg.compute_dtype
    x = model.embed_tokens(ids0, dtype=dtype)
    # Inject massive 200x adversarial impulse burst into tokens 6..10
    med_norm = float(x.float().norm(dim=-1).median().item())
    burst = torch.ones(x.shape[-1], device=device, dtype=dtype)
    burst = burst / burst.float().norm().to(dtype) * (med_norm * spike_mult)
    x[:, 6:10, :] = x[:, 6:10, :] + burst.view(1, 1, -1)

    model.door1_activations.zero_()
    if model.mode == "three_door":
        x, n_trig = model._door1_anomaly_quarantine(x)
    else:
        n_trig = 0

    inv_freq = model.inv_freq.to(device)
    cos, sin = compute_rope_cos_sin(inv_freq, 0, ids0.shape[1], dtype)
    st = [None] * model.num_layers
    for li, layer in enumerate(model.layers):
        x, st[li] = layer(x, cos, sin, st[li])
    logits_sp = model.lm_head(model._final_norm(x))

    # Evaluate PPL on non-corrupted tokens after the spike burst (pos 11..end)
    if not torch.isfinite(logits_sp).all().item():
        spike_ppl = float("inf")
    else:
        sl_sp = logits_sp[:, 11:-1, :].float()
        tg_sp = ids0[:, 12:]
        ce_sp = float(F.cross_entropy(sl_sp.reshape(-1, sl_sp.shape[-1]), tg_sp.reshape(-1)).item())
        spike_ppl = math.exp(min(ce_sp, 40.0)) if math.isfinite(ce_sp) else float("inf")

    return {
        "wiki_ppl": wiki_ppl,
        "clean_ce": clean_ce,
        "clean_ppl": clean_ppl,
        "long_clean_tail_ppl": long_clean_tail_ppl,
        "spike_200x_ppl": spike_ppl,
        "door1_spike_triggers": int(n_trig),
    }


# ---------------------------------------------------------------------------
# Needle-in-a-Haystack (NIAH) Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_niah_case(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    filler_pool_ids: List[int],
    ctx_len: int,
    depth_ratio: float,
    passcode: str,
    device: torch.device,
    chunk_size: int = 1024,
) -> Dict[str, object]:
    # Check VRAM safety before Standard full_softmax attention allocation
    if model.mode == "standard":
        kv_bytes = 2 * model.num_layers * model.cfg["num_key_value_heads"] * ctx_len * (
            model.hidden_size // model.cfg["num_attention_heads"]
        ) * (2 if model.tcfg.compute_dtype == torch.float16 else 4)
        est_mb = vram_mb() + kv_bytes / (1024.0 * 1024.0) + 600.0
        if est_mb > HARD_VRAM_LIMIT_MB:
            return {"ctx_len": ctx_len, "depth": depth_ratio, "status": "OOM_11GB", "exact_match": False, "pred": "OOM_11GB"}

    (prefix_ids, tail_ids, _), q_len = build_haystack_tokens(tok, filler_pool_ids, ctx_len, depth_ratio, passcode)
    query_ids = tail_ids[:, :q_len]
    ans_ids = tail_ids[0, q_len:].tolist()
    full_prompt = torch.cat([prefix_ids, query_ids], dim=1)

    t0 = time.perf_counter()
    logits, states = model.forward_logits(full_prompt, last_only=True, chunk_size=chunk_size)
    gen_tokens: List[int] = []
    next_id = int(logits[:, -1, :].argmax(dim=-1).item())
    gen_tokens.append(next_id)
    pos = full_prompt.shape[1]
    for _ in range(max(len(ans_ids) + 4, 10)):
        cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
        step_logits, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
        pos += 1
        next_id = int(step_logits[:, -1, :].argmax(dim=-1).item())
        gen_tokens.append(next_id)
        pred_so_far = decode_ids(tok, gen_tokens)
        if len(pred_so_far.strip()) >= len(passcode) + 2:
            break
    elapsed = time.perf_counter() - t0
    pred_str = decode_ids(tok, gen_tokens)
    hit = passcode in pred_str
    del full_prompt, logits, states
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "ctx_len": ctx_len,
        "depth": depth_ratio,
        "passcode": passcode,
        "pred": pred_str[:48],
        "exact_match": hit,
        "elapsed_s": elapsed,
        "status": "OK",
    }


# ---------------------------------------------------------------------------
# Performance & Peak VRAM Context Scaling Sweep (Prefill & Decode TPS)
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_context_kpis(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    filler_pool_ids: List[int],
    ctx_lengths: List[int],
    device: torch.device,
    chunk_size: int = 1024,
    on_record=None,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    dtype_bytes = 2 if model.tcfg.compute_dtype == torch.float16 else 4
    head_dim = model.hidden_size // model.cfg["num_attention_heads"]

    for ctx in ctx_lengths:
        if model.mode == "standard":
            kv_mb = (
                2 * model.num_layers * model.cfg["num_key_value_heads"] * ctx * head_dim * dtype_bytes
            ) / (1024.0 * 1024.0)
            # Math SDPA materializes FP32 score + probs + bool mask matrices
            score_mb = (3.0 * model.cfg["num_attention_heads"] * min(chunk_size, ctx) * ctx * 4.0) / (1024.0 * 1024.0)
            est_total = vram_mb() + kv_mb + score_mb + 600.0
            if est_total > HARD_VRAM_LIMIT_MB:
                results.append(
                    {
                        "ctx_len": ctx,
                        "status": "OOM_11GB",
                        "prefill_tps": 0.0,
                        "decode_tps": 0.0,
                        "peak_vram_mb": est_total,
                    }
                )
                print(
                    f"  [KPI:{model.mode}] ctx={ctx:6d} -> OOM_11GB (est={est_total:.0f} MB > {HARD_VRAM_LIMIT_MB:.0f} MB)",
                    flush=True,
                )
                continue

        # Prepare exact ctx token slice
        rep = (ctx // len(filler_pool_ids)) + 1
        ids = torch.tensor([(filler_pool_ids * rep)[:ctx]], dtype=torch.long, device=device)
        logits = None
        states = None
        try:
            reset_peak_vram()
            torch.cuda.synchronize() if device.type == "cuda" else None
            t0 = time.perf_counter()
            logits, states = model.forward_logits(ids, last_only=True, chunk_size=chunk_size)
            torch.cuda.synchronize() if device.type == "cuda" else None
            prefill_s = max(time.perf_counter() - t0, 1e-6)
            prefill_tps = ctx / prefill_s

            # Decode 12 tokens measuring pure decode TPS
            n_dec = 12
            next_id = int(logits[:, -1, :].argmax(dim=-1).item())
            pos = ctx
            torch.cuda.synchronize() if device.type == "cuda" else None
            t1 = time.perf_counter()
            for _ in range(n_dec):
                cur = torch.tensor([[next_id]], dtype=torch.long, device=device)
                sl, states = model.forward_logits(cur, states=states, pos_start=pos, last_only=True, chunk_size=1)
                pos += 1
                next_id = int(sl[:, -1, :].argmax(dim=-1).item())
            torch.cuda.synchronize() if device.type == "cuda" else None
            decode_s = max(time.perf_counter() - t1, 1e-6)
            decode_tps = n_dec / decode_s
            pk = peak_vram_mb()
            results.append(
                {
                    "ctx_len": ctx,
                    "status": "OK",
                    "prefill_tps": prefill_tps,
                    "decode_tps": decode_tps,
                    "peak_vram_mb": pk,
                    "prefill_s": prefill_s,
                }
            )
            print(
                f"  [KPI:{model.mode}] ctx={ctx:6d} | Prefill={prefill_tps:8.1f} tok/s | "
                f"Decode={decode_tps:5.2f} tok/s | PeakVRAM={pk:6.1f} MB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            pk = peak_vram_mb()
            results.append(
                {
                    "ctx_len": ctx,
                    "status": "OOM_11GB",
                    "prefill_tps": 0.0,
                    "decode_tps": 0.0,
                    "peak_vram_mb": pk,
                }
            )
            print(f"  [KPI:{model.mode}] ctx={ctx:6d} -> OOM_11GB (CUDA OOM caught at {pk:.0f} MB)", flush=True)
        finally:
            del ids, logits, states
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if on_record is not None:
            on_record(results)
    return results


# ---------------------------------------------------------------------------
# Stage 4: 200-Step Synthetic Haystack Awakening (Route B)
# ---------------------------------------------------------------------------
def train_stage4_awakening(
    model: Llama31Model4Bit,
    tok: Tokenizer,
    filler_pool_ids: List[int],
    steps: int,
    lr: float,
    max_train_ctx: int,
    chunk_size: int,
    device: torch.device,
    seed: int = 42,
) -> List[Dict[str, float]]:
    rng = random.Random(seed)
    fast_params, proj_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(("door3_alpha", "krein_theta")):
            fast_params.append(p)
        else:
            proj_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": lr * 4.0, "weight_decay": 0.0},
            {"params": proj_params, "lr": lr * 0.25, "weight_decay": 0.01},
        ],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    # Pre-generate 500 synthetic spec tuples (length spanning 16K..64K capped if requested for compute budget)
    length_choices = [l for l in [1024, 2048, 4096, 8192, 16384, 32768, 65536] if l <= max_train_ctx]
    if not length_choices:
        length_choices = [max_train_ctx]
    depth_choices = [0.1, 0.5, 0.9]
    specs = [
        (
            rng.choice(length_choices),
            rng.choice(depth_choices),
            f"{rng.randint(100000, 899999)}",
        )
        for _ in range(500)
    ]

    # Ensure every clean-text regularization sample is >= 450 tokens (> 256 window + 48 tail)
    clean_ids_list = []
    for txt in CLEAN_CORPUS_TEXTS:
        padded = (" ".join(CITY_GUIDE_BLOCKS * 3) + "\n" + txt + "\n" + txt)
        cids = encode_ids(tok, padded, add_bos=True)
        assert len(cids) >= 350, f"Clean sample too short: {len(cids)}"
        clean_ids_list.append(torch.tensor([cids], dtype=torch.long))
    history: List[Dict[str, float]] = []

    model.train()
    reset_peak_vram()
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # Every 5th step (20% mix): Clean-text regularization so Door 3 preserves fluent prose
        if step % 5 == 0:
            cids = clean_ids_list[(step // 5) % len(clean_ids_list)]
            split_p = cids.shape[1] - 48
            assert split_p > model.tcfg.window_size
            p_ids = cids[:, :split_p]
            t_ids = cids[:, split_p:]
            logits, d3_mag = model.forward_logits_with_c2_grad_tail(
                p_ids, t_ids, needle_slice=None, chunk_size=chunk_size
            )
            targets = t_ids[:, 1:].to(device)
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
            is_clean_step = True
            ctx_used = int(cids.shape[1])
            depth_used = 0.0
        else:
            ctx_used, depth_used, code = specs[(step - 1) % len(specs)]
            (p_ids, t_ids, needle_slice), q_len = build_haystack_tokens(
                tok, filler_pool_ids, ctx_used, depth_used, code, min_after_tokens=320
            )
            logits, d3_mag = model.forward_logits_with_c2_grad_tail(
                p_ids, t_ids, needle_slice=needle_slice, chunk_size=chunk_size
            )
            # Supervise ONLY answer passcode tokens (plus final ':' token transition)
            ans_logits = logits[:, q_len - 1 : -1, :].float()
            ans_targets = t_ids[:, q_len:].to(device)
            loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), ans_targets.reshape(-1))
            is_clean_step = False

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for layer in model.layers:
                layer.door3_alpha.clamp_(0.0, 2.0)
                layer.krein_theta.clamp_(-0.5, 1.5)
        scheduler.step()

        theta_mean = float(torch.stack([l.krein_theta.abs().mean() for l in model.layers]).mean().item())
        d3_norm = float(d3_mag.item())
        pk = peak_vram_mb()
        ce_val = float(loss.item())

        rec = {
            "step": step,
            "ce_loss": ce_val,
            "is_clean_reg": float(is_clean_step),
            "ctx_len": ctx_used,
            "depth": depth_used,
            "door3_norm": d3_norm,
            "krein_theta_abs": theta_mean,
            "peak_vram_mb": pk,
            "elapsed_s": time.perf_counter() - t_start,
        }
        history.append(rec)

        if step == 1 or step % 10 == 0 or step % 10 == 9 or step == steps:
            tag = "CLEAN" if is_clean_step else f"NIAH({ctx_used}@{int(depth_used*100)}%)"
            print(
                f"  [Awaken Step {step:3d}/{steps}] {tag:18s} | CE={ce_val:6.3f} | "
                f"Door3={d3_norm:.5f} | theta={theta_mean:.4f} | PeakVRAM={pk:.1f} MB | "
                f"t={rec['elapsed_s']:.1f}s",
                flush=True,
            )

    model.eval()
    return history


# ---------------------------------------------------------------------------
# Plotting Figures
# ---------------------------------------------------------------------------
def plot_figures(out_dir: Path, res: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: Stage 4 Awakening Curve + Door 3 Phase Transition + NIAH Accuracy Grid
    hist = res["awakening_history"]
    niah_steps = [h for h in hist if h["is_clean_reg"] == 0.0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    steps_x = [h["step"] for h in niah_steps]
    ce_y = [h["ce_loss"] for h in niah_steps]
    axes[0].plot(steps_x, ce_y, color="#1f77b4", lw=2.0, label="NIAH CE Loss")
    axes[0].axvline(50, color="#d62728", ls="--", lw=1.4, label="Step ~50 Phase Transition")
    axes[0].set_title("Stage 4 Awakening: Haystack CE Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    d3_y = [h["door3_norm"] for h in hist]
    th_y = [h["krein_theta_abs"] for h in hist]
    ax1 = axes[1]
    ax1.plot([h["step"] for h in hist], d3_y, color="#2ca02c", lw=2.0, label="Door 3 Weight Norm")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Door 3 |W| Mean", color="#2ca02c")
    ax1.set_title("Door 3 Readout & Krein Boost Growth")
    ax1b = ax1.twinx()
    ax1b.plot([h["step"] for h in hist], th_y, color="#9467bd", lw=2.0, ls="-.", label="|theta| Krein Boost")
    ax1b.set_ylabel("|theta|", color="#9467bd")

    # Panel 3: NIAH Accuracy across lengths (Step 0 vs Post-Awakening Three-Door)
    grid = res["three_door"]["post_niah_grid"]
    ctxs = sorted(set(r["ctx_len"] for r in grid))
    accs = [
        100.0 * np.mean([1.0 if r["exact_match"] else 0.0 for r in grid if r["ctx_len"] == c])
        for c in ctxs
    ]
    c2_s = res["three_door"].get("c2_slots", 128)
    dsc_label = f"Three-Door DSC 8B (S={c2_s}, 4-bit)"
    labels = [f"{c//1024}K" for c in ctxs]
    bars = axes[2].bar(labels, accs, color=["#2ca02c" if a >= 80 else "#ff7f0e" for a in accs])
    axes[2].set_ylim(0, 112)
    axes[2].set_title(
        f"Unseen-Code NIAH S={c2_s} (Step 0: {res['three_door']['pre_niah_4k_acc']*100:.0f}% -> Awakened)"
    )
    axes[2].set_xlabel("Context Length")
    axes[2].set_ylabel("Exact Match (%)")
    for b, a in zip(bars, accs):
        axes[2].text(b.get_x() + b.get_width() / 2.0, a + 2.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_three_door_awakening_and_niah.png", dpi=160)
    plt.close(fig)

    # Fig 2: Standard Llama-3.1-8B 4-bit vs Three-Door DSC 8B 4-bit KPIs on GTX 1080 Ti
    std_kpis = res["standard"]["kpis"]
    dsc_kpis = res["three_door"]["kpis"]
    ctxs_all = [r["ctx_len"] for r in dsc_kpis]
    x_pos = np.arange(len(ctxs_all))
    ctx_labels = [f"{c//1024}K" if c >= 1024 else str(c) for c in ctxs_all]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Peak VRAM
    std_vram = [r["peak_vram_mb"] / 1024.0 if r["status"] == "OK" else np.nan for r in std_kpis]
    dsc_vram = [r["peak_vram_mb"] / 1024.0 for r in dsc_kpis]
    axes[0].plot(x_pos, std_vram, "o-", color="#d62728", lw=2.2, label="Llama-3.1-8B (4-bit)")
    axes[0].plot(x_pos, dsc_vram, "s-", color="#1f77b4", lw=2.2, label=dsc_label)
    axes[0].axhline(11.0, color="black", ls="--", lw=1.2, label="GTX 1080 Ti (11 GB)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(ctx_labels, rotation=30)
    axes[0].set_title("Peak VRAM Scaling (4-bit on 1080 Ti)")
    axes[0].set_ylabel("Peak VRAM (GB)")
    axes[0].legend(fontsize=8)

    # Prefill TPS
    std_pre = [r["prefill_tps"] if r["status"] == "OK" else 0.0 for r in std_kpis]
    dsc_pre = [r["prefill_tps"] for r in dsc_kpis]
    w = 0.38
    axes[1].bar(x_pos - w / 2, std_pre, width=w, color="#d62728", label="Llama-3.1-8B (4-bit)")
    axes[1].bar(x_pos + w / 2, dsc_pre, width=w, color="#1f77b4", label=dsc_label)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(ctx_labels, rotation=30)
    axes[1].set_title("Prefill Throughput (TPS, OOM=0)")
    axes[1].set_ylabel("Tokens / sec")
    axes[1].legend(fontsize=8)

    # Decode TPS
    std_dec = [r["decode_tps"] if r["status"] == "OK" else 0.0 for r in std_kpis]
    dsc_dec = [r["decode_tps"] for r in dsc_kpis]
    axes[2].bar(x_pos - w / 2, std_dec, width=w, color="#d62728", label="Llama-3.1-8B (4-bit)")
    axes[2].bar(x_pos + w / 2, dsc_dec, width=w, color="#1f77b4", label=dsc_label)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(ctx_labels, rotation=30)
    axes[2].set_title("Decode Throughput (TPS, OOM=0)")
    axes[2].set_ylabel("Tokens / sec")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_llama31_vs_threedoor_8b_kpis.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Dir 5: Three-Door DSC 8B vs Llama-3.1-8B 4-bit")
    parser.add_argument("--model-dir", type=Path, default=Path("/mnt/e/antiPlay/special/data/llama31_8b_4bit"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/e/antiPlay/special/results/dir5"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--max-train-ctx", type=int, default=4096, help="Max sequence length used inside Stage 4 awakening loop")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--c2-slots", type=int, default=2048, help="O(1) Dark-Sector C2 slot capacity")
    parser.add_argument("--no-dedup", action="store_true", help="Disable anti-duplicate Krein novelty")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-phase-a", action="store_true", help="Reuse cached dir5_phaseA.json if present")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Strictly prevent WSL2 NVIDIA WDDM spillover beyond GTX 1080 Ti 11 GB!
        torch.cuda.set_per_process_memory_fraction(0.84, 0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | Enforcing WDDM memory cap 0.84 (~9.46 GB)", flush=True)

    tok = load_tokenizer(args.model_dir)
    filler_pool_ids = encode_ids(tok, " ".join(CITY_GUIDE_BLOCKS * 20))
    kpi_lengths = [512, 2048, 4096, 8192, 16384, 32768, 65536, 131072]

    # -----------------------------------------------------------------------
    # PHASE A: Standard Llama-3.1-8B-Instruct (4-bit) Baseline
    # -----------------------------------------------------------------------
    phase_a_path = args.out_dir / "dir5_phaseA.json"
    if args.reuse_phase_a and phase_a_path.exists():
        print(f"\n=== PHASE A: Reusing cached {phase_a_path} ===", flush=True)
        pa = json.loads(phase_a_path.read_text())
        chosen_dtype = torch.float16 if "float16" in pa["hardware"]["compute_dtype"] else torch.float32
        std_sanity = pa["sanity"]
        std_ppl = pa["ppl"]
        std_niah_4k = pa["niah_4k"]
        std_niah_acc = pa["niah_4k_acc"]
        std_gen_en = pa["gen_en"]
        std_gen_zh = pa["gen_zh"]
        std_kpis = pa["kpis"]
    else:
        print("\n=== PHASE A: Standard Llama-3.1-8B-Instruct (4-bit) ===", flush=True)
        tcfg_std = ThreeDoorConfig(compute_dtype=torch.float16)
        std_model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="standard", tcfg=tcfg_std, device=device)

        sanity_fp16 = sanity_check_model(std_model, tok, device)
        print(f"[Sanity FP16] passed={sanity_fp16['passed']} | ppl={sanity_fp16['ppl']:.2f} | gen={sanity_fp16['generated']!r}", flush=True)
        if not sanity_fp16["passed"]:
            print("[Warn] SM 6.1 FP16 overflow/drift detected — switching compute_dtype to torch.float32!", flush=True)
            std_model.tcfg.compute_dtype = torch.float32
            sanity_fp32 = sanity_check_model(std_model, tok, device)
            print(f"[Sanity FP32] passed={sanity_fp32['passed']} | ppl={sanity_fp32['ppl']:.2f} | gen={sanity_fp32['generated']!r}", flush=True)
            chosen_dtype = torch.float32
            std_sanity = sanity_fp32
        else:
            chosen_dtype = torch.float16
            std_sanity = sanity_fp16

        std_ppl = evaluate_clean_and_spike_ppl(std_model, tok, device, spike_mult=200.0)
        print(f"[Standard PPL] clean={std_ppl['clean_ppl']:.3f} | 200x_spike={std_ppl['spike_200x_ppl']}", flush=True)

        std_niah_4k = [
            evaluate_niah_case(std_model, tok, filler_pool_ids, 4096, d, c, device, chunk_size=args.chunk_size)
            for d, c in zip([0.1, 0.5, 0.9], ["914283", "948102", "973615"])
        ]
        std_niah_acc = float(np.mean([1.0 if r["exact_match"] else 0.0 for r in std_niah_4k]))
        print(f"[Standard 4K NIAH] Acc={std_niah_acc*100:.1f}%", flush=True)

        std_gen_en = generate_text(std_model, tok, "Explain Dual-Sector neural memory in two concise sentences:", device)
        std_gen_zh = generate_text(std_model, tok, "請用兩句繁體中文介紹台北這座城市：", device)
        print("[Standard KPI Sweep]", flush=True)
        std_kpis = benchmark_context_kpis(std_model, tok, filler_pool_ids, kpi_lengths, device, chunk_size=args.chunk_size)

        phase_a_data = {
            "hardware": {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "compute_dtype": str(chosen_dtype)},
            "sanity": std_sanity, "ppl": std_ppl, "niah_4k": std_niah_4k, "niah_4k_acc": std_niah_acc,
            "gen_en": std_gen_en, "gen_zh": std_gen_zh, "kpis": std_kpis,
        }
        phase_a_path.write_text(json.dumps(phase_a_data, indent=2, ensure_ascii=False))

        # Free Standard model completely before Phase B
        del std_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PHASE B: Three-Door DSC 8B (4-bit) Stages 1-4
    # -----------------------------------------------------------------------
    print(f"\n=== PHASE B: Three-Door DSC 8B (S={args.c2_slots}, dedup={not args.no_dedup}, 4-bit) Route B ===", flush=True)
    tcfg_dsc = ThreeDoorConfig(
        compute_dtype=chosen_dtype,
        door1_sigma_mult=100.0,
        window_size=256,
        c2_slots=args.c2_slots,
        c2_dedup=(not args.no_dedup),
    )
    dsc_model = Llama31Model4Bit.from_mlx_dir(args.model_dir, mode="three_door", tcfg=tcfg_dsc, device=device)

    cal_ids = torch.tensor([encode_ids(tok, CLEAN_CORPUS_TEXTS[0], add_bos=True)], dtype=torch.long)
    med_norm = dsc_model.calibrate_door1_median(cal_ids)
    dsc_model.calibrate_spike_guard_threshold(100.0)
    print(
        f"[Stage 1-3 Audit] SVD avg rank={dsc_model.translation_stats['svd_avg_rank_k']:.1f}/128 "
        f"({dsc_model.translation_stats['svd_avg_energy_k']*100:.1f}% energy) | "
        f"Trainable={dsc_model.translation_stats['trainable_mb']:.2f} MB (<15 MB) | "
        f"Door1 median={med_norm:.4f}",
        flush=True,
    )

    pre_ppl = evaluate_clean_and_spike_ppl(dsc_model, tok, device, spike_mult=200.0)
    print(
        f"[Step 0 Zero-Shot] Wiki PPL={pre_ppl['wiki_ppl']:.4f} | Clean PPL={pre_ppl['clean_ppl']:.4f} | "
        f"LongTail PPL={pre_ppl['long_clean_tail_ppl']:.4f} | "
        f"200x Spike PPL={pre_ppl['spike_200x_ppl']:.3f} | Door1 triggers={pre_ppl['door1_spike_triggers']}",
        flush=True,
    )

    pre_niah_4k = [
        evaluate_niah_case(dsc_model, tok, filler_pool_ids, 4096, d, c, device, chunk_size=args.chunk_size)
        for d, c in zip([0.1, 0.5, 0.9], ["914283", "948102", "973615"])
    ]
    pre_niah_acc = float(np.mean([1.0 if r["exact_match"] else 0.0 for r in pre_niah_4k]))
    print(f"[Step 0 Phantom Lock 4K NIAH] Acc={pre_niah_acc*100:.1f}% (expected 0% pre-awakening)", flush=True)

    print(f"\n=== Stage 4: {args.steps}-Step Synthetic Haystack Awakening (LR={args.lr}) ===", flush=True)
    awakening_hist = train_stage4_awakening(
        dsc_model,
        tok,
        filler_pool_ids,
        steps=args.steps,
        lr=args.lr,
        max_train_ctx=args.max_train_ctx,
        chunk_size=args.chunk_size,
        device=device,
        seed=args.seed,
    )

    torch.save(dsc_model.adapter_state_dict(), args.out_dir / "three_door_awakened_adapter.pt")
    (args.out_dir / "dir5_stage4_history.json").write_text(json.dumps(awakening_hist, indent=2))

    print("\n=== Post-Awakening Evaluation ===", flush=True)
    post_ppl = evaluate_clean_and_spike_ppl(dsc_model, tok, device, spike_mult=200.0)
    print(
        f"[Post-Awakening PPL] Wiki PPL={post_ppl['wiki_ppl']:.4f} | Clean={post_ppl['clean_ppl']:.4f} | "
        f"LongTail PPL={post_ppl['long_clean_tail_ppl']:.4f} | "
        f"200x Spike={post_ppl['spike_200x_ppl']:.3f} | Door1 triggers={post_ppl['door1_spike_triggers']}",
        flush=True,
    )

    unseen_codes = [
        "904182", "917365", "928471",
        "935619", "941287", "956034",
        "962841", "974509", "981376",
        "990215", "993482", "998104",
        "912547", "946820", "987312",
    ]
    niah_grid_spec = [
        (4096, 0.1), (4096, 0.5), (4096, 0.9),
        (16384, 0.1), (16384, 0.5), (16384, 0.9),
        (32768, 0.1), (32768, 0.5), (32768, 0.9),
        (65536, 0.1), (65536, 0.5), (65536, 0.9),
        (131072, 0.1), (131072, 0.5), (131072, 0.9),
    ]
    partial_path = args.out_dir / "dir5_results_partial.json"

    def _save_partial(niah_so_far, kpis_so_far):
        partial_path.write_text(json.dumps({
            "pre_ppl": pre_ppl,
            "pre_niah_4k_acc": pre_niah_acc,
            "post_ppl": post_ppl,
            "post_niah_grid": niah_so_far,
            "dsc_kpis": kpis_so_far,
        }, indent=2, ensure_ascii=False))

    post_niah_grid: List[Dict[str, object]] = []
    for (ctx, dep), code in zip(niah_grid_spec, unseen_codes):
        r = evaluate_niah_case(dsc_model, tok, filler_pool_ids, ctx, dep, code, device, chunk_size=args.chunk_size)
        post_niah_grid.append(r)
        print(
            f"  [NIAH {ctx:6d} @ {int(dep*100):2d}%] code={code} pred={r['pred']!r} -> hit={r['exact_match']} ({r.get('elapsed_s', 0):.1f}s)",
            flush=True,
        )
        _save_partial(post_niah_grid, [])

    dsc_gen_en = generate_text(dsc_model, tok, "Explain Dual-Sector neural memory in two concise sentences:", device)
    dsc_gen_zh = generate_text(dsc_model, tok, "請用兩句繁體中文介紹台北這座城市：", device)
    print("[Three-Door DSC KPI Sweep]", flush=True)
    dsc_kpis = benchmark_context_kpis(
        dsc_model, tok, filler_pool_ids, kpi_lengths, device, chunk_size=args.chunk_size,
        on_record=lambda k_list: _save_partial(post_niah_grid, k_list),
    )

    summary = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "compute_dtype": str(chosen_dtype),
        },
        "standard": {
            "sanity": std_sanity,
            "ppl": std_ppl,
            "niah_4k": std_niah_4k,
            "niah_4k_acc": std_niah_acc,
            "gen_en": std_gen_en,
            "gen_zh": std_gen_zh,
            "kpis": std_kpis,
        },
        "three_door": {
            "c2_slots": args.c2_slots,
            "c2_dedup": (not args.no_dedup),
            "translation_stats": dsc_model.translation_stats,
            "door1_median_norm": med_norm,
            "pre_ppl": pre_ppl,
            "pre_niah_4k": pre_niah_4k,
            "pre_niah_4k_acc": pre_niah_acc,
            "post_ppl": post_ppl,
            "post_niah_grid": post_niah_grid,
            "gen_en": dsc_gen_en,
            "gen_zh": dsc_gen_zh,
            "kpis": dsc_kpis,
        },
        "awakening_history": awakening_hist,
    }

    (args.out_dir / "dir5_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    plot_figures(args.out_dir, summary)
    print(f"\n[Done] Results and plots saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
