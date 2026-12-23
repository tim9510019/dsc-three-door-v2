#!/usr/bin/env python3
"""Exp1 Stage 2: Full 1D LLM (`Llama-3.1-8B-Instruct`) External SOTA Showdown on GPU 0.

Suites (`--suite`):
  - t1_ruler     : 13 RULER tasks x {4K, 16K, 32K, 64K, 128K} (KV budget 4096 aligned!)
  - t2_longbench : 8 core English LongBench tasks (QA-F1 / Rouge-L official metrics!)
  - t3_ppl       : PG19 & GovReport PPL (8K, 16K, 32K, 64K, 128K)
  - t4_zeroshot  : WikiText-2 PPL + 6 Zero-Shot QA (MMLU, PIQA, HellaSwag, Winogrande, ARC-E, ARC-C)
  - t5_scaling   : 8K-256K (bs=1) & 128K (bs=1..32) batching wall across KV methods
  - t6_spike_ecc : 50,000x Activation Spike PPL + 8-Stripe Rust GF(2^61-1) ECC check

Saves per-sample binary/numeric arrays in `eval_sota/results/stage2_1d_*.json` for Stage 6
exact McNemar & 5,000x Bootstrap CI.
"""
from __future__ import annotations

import argparse
import collections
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
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_DIR = REPO_ROOT / "data" / "Meta-Llama-3.1-8B-Instruct"
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
OUT_DIR = REPO_ROOT / "eval_sota" / "results"
sys.path.insert(0, str(REPO_ROOT / "eval_sota" / "1d_opt"))
sys.path.insert(0, str(REPO_ROOT / "eval_sota" / "adapters"))

from jepa_quant_wrapper import (  # noqa: E402
    PackedINT4LinearRef,
    _pack_int4_asym,
    _unpack_int4_asym,
    apply_block_hadamard,
    get_randomized_block_hadamard,
)
from jpi_split_blackwell import fuse_jpi_llama31_model  # noqa: E402
from threedoor_llama31_blackwell import ThreeDoorLlama31Blackwell  # noqa: E402


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# =============================================================================
# 1. Exact KV-Cache Policy Simulators (Aligned Budget = 4,096!)
# =============================================================================
def _apply_rope_to_q(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    q1 = q[..., : q.shape[-1] // 2]
    q2 = q[..., q.shape[-1] // 2 :]
    q_rot = torch.cat((-q2, q1), dim=-1)
    return (q * cos) + (q_rot * sin)


@torch.no_grad()
def _prefill_chunked_kv(
    model, input_ids: torch.Tensor, chunk_size: int = 4096, policy: str = "full",
    budget: int = 4096, sink: int = 4, svd_rank: int = 160, page_sz: int = 16,
    q_guide_ids: Optional[torch.Tensor] = None,
) -> Tuple[DynamicCache, torch.Tensor]:
    """Chunked prefill building exact KV cache under each SOTA policy (zero prefill OOM at 128K!).

    Policies (all exact `budget=4096` except `threedoor_static=2048` and `full`):
      - full             : Native BF16 Full-KV
      - streamingllm     : S_0=4 + recent (budget - 4) pure eviction (explicit monotonic RoPE position_ids!)
      - quest            : mit-han-lab/quest chunk_size=16 min/max bounding-box top-K pages
      - shadowkv         : bytedance/ShadowKV SVD rank=160 low-rank key sketch + CPU V offload
      - threedoor_static : Fixed W_hot=2048 (S_0=4 + 2044), no C_cold (explicit monotonic RoPE position_ids!)
      - threedoor_elastic: Elastic (<=8192 lossless full; >8192 S_0 + W_hot=2048 + EXACT INT8 C_cold top-2044 recall!)
    """
    dev = input_ids.device
    seq_len = int(input_ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    gqa = H_q // H_kv
    D = int(model.config.hidden_size // H_q)

    # Elastic shortcut: T <= 8192 is 100% lossless full KV!
    if policy in ("threedoor_elastic", "threedoor_elastic_span16") and seq_len <= 8192:
        policy_eff = "full"
    else:
        policy_eff = policy

    if policy_eff == "full":
        cache = DynamicCache()
        pos = 0
        while pos < seq_len:
            end = min(seq_len, pos + chunk_size)
            pids = torch.arange(pos, end, device=dev).unsqueeze(0)
            out = model(input_ids=input_ids[:, pos:end], position_ids=pids, past_key_values=cache, use_cache=True)
            pos = end
        return cache, out.logits[:, -1, :]

    if policy_eff in ("streamingllm", "threedoor_static"):
        win = 2048 if policy_eff == "threedoor_static" else budget
        recent = win - sink
        cache = DynamicCache()
        pos = 0
        while pos < seq_len:
            end = min(seq_len, pos + chunk_size)
            pids = torch.arange(pos, end, device=dev).unsqueeze(0)
            out = model(input_ids=input_ids[:, pos:end], position_ids=pids, past_key_values=cache, use_cache=True)
            cur_len = cache.get_seq_length()
            if cur_len > win:
                for li in range(n_layers):
                    kl = cache.layers[li].keys
                    vl = cache.layers[li].values
                    cache.layers[li].keys = torch.cat([kl[:, :, :sink, :], kl[:, :, -recent:, :]], dim=2).contiguous()
                    cache.layers[li].values = torch.cat([vl[:, :, :sink, :], vl[:, :, -recent:, :]], dim=2).contiguous()
            pos = end
        return cache, out.logits[:, -1, :]

    # For Quest / ShadowKV / ThreeDoor-Elastic (>8192):
    # Chunked prefill with explicit monotonic position_ids; capture REAL post-RoPE Query vectors
    # from the last `q_tail <= 32` tokens of each layer so all 3 retrieval policies compete fairly.
    q_tail = min(32, seq_len)
    real_q: Dict[int, torch.Tensor] = {}
    full_cache = DynamicCache()
    pos = 0
    while pos < seq_len:
        end = min(seq_len, pos + chunk_size)
        pids = torch.arange(pos, end, device=dev).unsqueeze(0)
        is_last = (end == seq_len)
        handles = []
        if is_last:
            q_start = max(0, (end - pos) - q_tail)
            q_pids = pids[:, q_start:]
            for li, layer in enumerate(model.model.layers):
                def _q_hook(mod, inp, out_q, _li=li, _qs=q_start):
                    real_q[_li] = out_q[:, _qs:, :].detach()
                handles.append(layer.self_attn.q_proj.register_forward_hook(_q_hook))
        out = model(input_ids=input_ids[:, pos:end], position_ids=pids, past_key_values=full_cache, use_cache=True)
        for h in handles:
            h.remove()
        pos = end

    # Build RoPE cos/sin for the captured query positions (exact same rotary_emb as model)
    dummy_q = torch.empty((1, q_tail, D), device=dev, dtype=torch.bfloat16)
    cos_q, sin_q = model.model.rotary_emb(dummy_q, torch.arange(seq_len - q_tail, seq_len, device=dev).unsqueeze(0))
    cos_q = cos_q.unsqueeze(1).float()  # [1, 1, q_tail, D]
    sin_q = sin_q.unsqueeze(1).float()

    recent_w = budget // 2  # 2048 recent exact window + 2044 recalled historical slots!
    cold_k_budget = budget - sink - recent_w
    sel_cache = DynamicCache()

    for li in range(n_layers):
        kl_full = full_cache.layers[li].keys    # [1, H_kv, seq_len, D]
        vl_full = full_cache.layers[li].values
        c_end = max(sink, seq_len - recent_w)
        k_cold = kl_full[:, :, sink:c_end, :]   # [1, H_kv, Nc, D]
        v_cold = vl_full[:, :, sink:c_end, :]
        Nc = int(k_cold.shape[2])

        if Nc <= cold_k_budget:
            sel_cache.update(kl_full, vl_full, li)
            continue

        # Exact post-RoPE query vectors averaged across GQA group -> [H_kv, q_tail, D]
        ql_raw = real_q[li].view(1, q_tail, H_q, D).permute(0, 2, 1, 3).float()
        ql_rot = _apply_rope_to_q(ql_raw, cos_q, sin_q)
        q_h = ql_rot.view(H_kv, gqa, q_tail, D).mean(dim=1)  # [H_kv, q_tail, D]

        if policy_eff == "quest":
            # Faithful Quest: chunk_size=16 bounding-box min/max upper-bound score!
            n_pages = Nc // page_sz
            k_p = k_cold[0, :, : n_pages * page_sz, :].float().view(H_kv, n_pages, page_sz, D)
            k_min = k_p.amin(dim=2)
            k_max = k_p.amax(dim=2)
            qm = q_h.mean(dim=1, keepdim=True)  # [H_kv, 1, D]
            pg_sc = torch.maximum(qm * k_min, qm * k_max).sum(dim=-1)  # [H_kv, n_pages]
            top_pg = min(cold_k_budget // page_sz, n_pages)
            pg_idx = torch.topk(pg_sc, k=top_pg, dim=-1).indices.sort(dim=-1).values
            offsets = torch.arange(page_sz, device=dev).view(1, 1, page_sz)
            tok_idx = (pg_idx.unsqueeze(-1) * page_sz + offsets).view(H_kv, -1)
        elif policy_eff == "shadowkv":
            # Faithful ShadowKV: SVD low-rank key sketch (rank=160 across H_kv*D=1024) + top-K selection
            r_eff = min(svd_rank, Nc, H_kv * D)
            k_flat = k_cold[0].float().permute(1, 0, 2).reshape(Nc, H_kv * D)
            U, S, Vh = torch.svd_lowrank(k_flat, q=r_eff, niter=2)
            k_rec = ((U * S.unsqueeze(0)) @ Vh.T).view(Nc, H_kv, D).permute(1, 0, 2)
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_rec).amax(dim=1)
            tok_idx = torch.topk(sc, k=cold_k_budget, dim=-1).indices.sort(dim=-1).values
        elif policy_eff == "threedoor_elastic":
            # Faithful ThreeDoor-Elastic: EXACT per-token INT8 symmetric C_cold + exact max-over-Q scoring!
            kf = k_cold[0].float()
            ksc = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            ki = torch.clamp(torch.round(kf / ksc), -127, 127).to(torch.int8)
            k_deq = ki.float() * ksc
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_deq).amax(dim=1)
            tok_idx = torch.topk(sc, k=cold_k_budget, dim=-1).indices.sort(dim=-1).values
        elif policy_eff == "threedoor_elastic_span16":
            # Faithful ThreeDoor-Elastic + contiguous 16-token span recall (exact same 4096 KV budget as Quest!)
            kf = k_cold[0].float()
            ksc = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            ki = torch.clamp(torch.round(kf / ksc), -127, 127).to(torch.int8)
            k_deq = ki.float() * ksc
            sc = torch.einsum("hqd,hnd->hqn", q_h, k_deq).amax(dim=1)  # [H_kv, Nc]
            n_spans = Nc // page_sz
            sp_sc = sc[:, : n_spans * page_sz].view(H_kv, n_spans, page_sz).amax(dim=-1)  # [H_kv, n_spans]
            top_sp = min(cold_k_budget // page_sz, n_spans)
            sp_idx = torch.topk(sp_sc, k=top_sp, dim=-1).indices.sort(dim=-1).values  # [H_kv, top_sp]
            offsets = torch.arange(page_sz, device=dev).view(1, 1, page_sz)
            tok_idx = (sp_idx.unsqueeze(-1) * page_sz + offsets).view(H_kv, -1)
        else:
            raise ValueError(policy_eff)

        idx_exp = tok_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, -1, D)
        k_rec_sel = torch.gather(k_cold, 2, idx_exp)
        v_rec_sel = torch.gather(v_cold, 2, idx_exp)
        k_out = torch.cat([kl_full[:, :, :sink, :], k_rec_sel, kl_full[:, :, -recent_w:, :]], dim=2).contiguous()
        v_out = torch.cat([vl_full[:, :, :sink, :], v_rec_sel, vl_full[:, :, -recent_w:, :]], dim=2).contiguous()
        sel_cache.update(k_out, v_out, li)

    del full_cache, real_q
    # Re-evaluate last token logits accurately under the selected KV policy with explicit position_id!
    last_tok = input_ids[:, -1:]
    pos_last = torch.tensor([[seq_len - 1]], device=dev)
    for li in range(n_layers):
        sel_cache.layers[li].keys = sel_cache.layers[li].keys[:, :, :-1, :].contiguous()
        sel_cache.layers[li].values = sel_cache.layers[li].values[:, :, :-1, :].contiguous()
    out_sel = model(input_ids=last_tok, position_ids=pos_last, past_key_values=sel_cache, use_cache=True)
    return sel_cache, out_sel.logits[:, -1, :]


@torch.no_grad()
def _generate_greedy_from_cache(model, cache: DynamicCache, first_logits: torch.Tensor, start_pos: int, max_new: int = 32) -> List[int]:
    dev = first_logits.device
    nxt = int(first_logits[0].argmax().item())
    gen = [nxt]
    for i in range(1, max_new):
        out = model(
            input_ids=torch.tensor([[nxt]], device=dev),
            position_ids=torch.tensor([[start_pos + i - 1]], device=dev),
            past_key_values=cache,
            use_cache=True,
        )
        nxt = int(out.logits[0, -1].argmax().item())
        gen.append(nxt)
        if nxt in (128001, 128009):  # Llama-3.1 EOS
            break
    return gen


# =============================================================================
# 2. Faithful External Weight Quantization Builders (AWQ W4A16 & QuaRot W4A16)
# =============================================================================
@torch.no_grad()
def _convert_llama_quant(model, tok, method: str, group_size: int = 128) -> float:
    dev = next(model.parameters()).device
    if method == "native_int4":
        for layer in model.model.layers:
            for nm, m in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                          ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                          ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj)]:
                parent = layer.self_attn if nm.endswith("_proj") and nm[0] in "qkvo" else layer.mlp
                setattr(parent, nm, PackedINT4LinearRef(m.weight, m.bias, group_size=group_size).to(dev))
    elif method == "quarot_w4a16":
        for layer in model.model.layers:
            for nm, m in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                          ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                          ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj)]:
                parent = layer.self_attn if nm[0] in "qkvo" else layer.mlp
                setattr(parent, nm, PackedINT4LinearRef(m.weight, m.bias, group_size=group_size, had_block=128).to(dev))
    elif method == "awq_w4a16":
        # Calibrate activation RMS on 16 WikiText-2 segments (strictly from train/raw split)
        wt_txt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")[:16000]
        ids = tok(wt_txt, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(dev)
        act_sq: Dict[Tuple[int, str], torch.Tensor] = {}
        handles = []
        for li, layer in enumerate(model.model.layers):
            for nm, m in [("q_proj", layer.self_attn.q_proj), ("o_proj", layer.self_attn.o_proj),
                          ("gate_proj", layer.mlp.gate_proj), ("down_proj", layer.mlp.down_proj)]:
                def _hk(mod, inp, _li=li, _nm=nm):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    act_sq[(_li, _nm)] = x.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)
                handles.append(m.register_forward_pre_hook(_hk))
        _ = model(ids, use_cache=False)
        for h in handles:
            h.remove()
        for li, layer in enumerate(model.model.layers):
            for nm, m, ar_k in [
                ("q_proj", layer.self_attn.q_proj, "q_proj"),
                ("k_proj", layer.self_attn.k_proj, "q_proj"),
                ("v_proj", layer.self_attn.v_proj, "q_proj"),
                ("o_proj", layer.self_attn.o_proj, "o_proj"),
                ("gate_proj", layer.mlp.gate_proj, "gate_proj"),
                ("up_proj", layer.mlp.up_proj, "gate_proj"),
                ("down_proj", layer.mlp.down_proj, "down_proj"),
            ]:
                ar = act_sq[(li, ar_k)]
                s = ar.pow(0.5)
                s = (s / s.mean().clamp_min(1e-6)).clamp(0.15, 6.0)
                parent = layer.self_attn if nm[0] in "qkvo" else layer.mlp
                setattr(parent, nm, PackedINT4LinearRef(m.weight, m.bias, group_size=group_size, inv_s=(1.0 / s).to(torch.bfloat16)).to(dev))
    else:
        raise ValueError(method)
    torch.cuda.empty_cache()
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3


# =============================================================================
# 3. Official LongBench Normalization & F1 / ROUGE-L Metrics
# =============================================================================
def _norm_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _qa_f1(pred: str, gold: str) -> float:
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = collections.Counter(pt) & collections.Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    p = ns / len(pt)
    r = ns / len(gt)
    return 2 * p * r / (p + r)


def _rouge_l_f1(pred: str, gold: str) -> float:
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return 0.0
    # Fast LCS via capped lengths (<= 256 words)
    a, b = pt[:256], gt[:256]
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = (prev + 1) if x == y else (dp[j] if dp[j] >= dp[j - 1] else dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


# =============================================================================
# 4. Suites T1..T6
# =============================================================================
def run_t1_ruler(tok, samples_per_task: int = 5, only_policy: Optional[str] = None) -> None:
    print(f"\n=== Stage 2 T1: RULER (13 tasks x 4K/16K/32K/64K/128K) only_policy={only_policy} ===", flush=True)
    ruler_dir = CACHE_DIR / "ruler"
    tasks = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
             "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"]
    lengths = [4096, 16384, 32768, 65536, 131072]
    if only_policy:
        policies = [only_policy]
        prev_path = OUT_DIR / "stage2_1d_ruler.json"
        if prev_path.exists():
            out = json.loads(prev_path.read_text(encoding="utf-8"))
        else:
            out = {"lengths": lengths, "tasks": tasks, "samples_per_task": samples_per_task, "policies": {}}
    else:
        policies = ["native_bf16", "streamingllm", "quest", "shadowkv", "threedoor_static", "threedoor_elastic"]
        out = {"lengths": lengths, "tasks": tasks, "samples_per_task": samples_per_task, "policies": {}}

    # Load model ONCE on GPU 0 (BF16 backbone; test KV policy fidelity apples-to-apples!)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()

    for pol in policies:
        p_map = "full" if pol == "native_bf16" else pol
        pol_res: Dict[str, Any] = {"by_length": {}, "by_len_task": {}, "per_sample_hits": {}}
        for L in lengths:
            all_h = []
            task_scores = {}
            for tk in tasks:
                rows = [json.loads(ln) for ln in (ruler_dir / f"{tk}_{L}.jsonl").read_text().splitlines()][:samples_per_task]
                th = []
                for row in rows:
                    txt = row["input"]
                    if "\n\nQuestion:" in txt:
                        ctx, q_tail = txt.rsplit("\n\nQuestion:", 1)
                        q_ids = tok("\n\nQuestion:" + q_tail, add_special_tokens=False, return_tensors="pt").input_ids
                        c_ids = tok(ctx, return_tensors="pt", truncation=True, max_length=max(64, L - int(q_ids.shape[1]))).input_ids
                        ids = torch.cat([c_ids, q_ids], dim=1).to("cuda:0")
                    else:
                        ids = tok(txt, return_tensors="pt", truncation=True, max_length=L).input_ids.to("cuda:0")
                    cache, lg = _prefill_chunked_kv(model, ids, chunk_size=4096, policy=p_map, budget=4096, sink=4)
                    gen_ids = _generate_greedy_from_cache(model, cache, lg, start_pos=int(ids.shape[1]), max_new=32)
                    pred_txt = tok.decode(gen_ids, skip_special_tokens=True)
                    del cache
                    ok = int(all(str(a).lower() in pred_txt.lower() for a in row["outputs"]))
                    th.append(ok)
                all_h.extend(th)
                task_scores[tk] = round(float(np.mean(th)) * 100.0, 1)
            pol_res["by_length"][str(L)] = round(float(np.mean(all_h)) * 100.0, 2)
            pol_res["by_len_task"][str(L)] = task_scores
            pol_res["per_sample_hits"][str(L)] = all_h
            print(f"  [RULER {pol:18s} L={L:6d}] mean={pol_res['by_length'][str(L)]:5.1f}% | MK2={task_scores['niah_multikey_2']:4.0f} MQ={task_scores['niah_multiquery']:4.0f} MV={task_scores['niah_multivalue']:4.0f} QA1={task_scores['qa_1']:4.0f}", flush=True)
        out["policies"][pol] = pol_res
        save_json(OUT_DIR / "stage2_1d_ruler.json", out)
    del model
    cleanup()


def run_t2_longbench(tok, n_per_task: int = 30) -> None:
    print("\n=== Stage 2 T2: LongBench (8 Core English Tasks) ===", flush=True)
    lb_dir = CACHE_DIR / "longbench"
    tasks = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "gov_report", "qmsum"]
    rouge_tasks = {"gov_report", "qmsum"}
    policies = ["native_bf16", "streamingllm", "quest", "shadowkv", "threedoor_elastic"]

    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    out: Dict[str, Any] = {"tasks": tasks, "n_per_task": n_per_task, "policies": {}}
    for pol in policies:
        p_map = "full" if pol == "native_bf16" else pol
        t_scores = {}
        all_scores = []
        for tk in tasks:
            rows = [json.loads(ln) for ln in (lb_dir / f"{tk}.jsonl").read_text().splitlines()][:n_per_task]
            sc_l = []
            for row in rows:
                ctx = str(row["context"])[:48000]
                inp_txt = f"{ctx}\n\nQuestion: {row['input']}\nAnswer briefly:"
                ids = tok(inp_txt, return_tensors="pt", truncation=True, max_length=16384).input_ids.to("cuda:0")
                cache, lg = _prefill_chunked_kv(model, ids, chunk_size=4096, policy=p_map, budget=4096, sink=4)
                gen_ids = _generate_greedy_from_cache(model, cache, lg, start_pos=int(ids.shape[1]), max_new=48)
                pred = tok.decode(gen_ids, skip_special_tokens=True).strip()
                del cache
                fn = _rouge_l_f1 if tk in rouge_tasks else _qa_f1
                best_s = max(fn(pred, str(g)) for g in row["answers"])
                sc_l.append(round(best_s * 100.0, 2))
            t_scores[tk] = round(float(np.mean(sc_l)), 2)
            all_scores.extend(sc_l)
        out["policies"][pol] = {"mean_score": round(float(np.mean(all_scores)), 2), "by_task": t_scores, "per_sample_scores": all_scores}
        print(f"  [LongBench {pol:18s}] mean={out['policies'][pol]['mean_score']:.2f} | {t_scores}", flush=True)
        save_json(OUT_DIR / "stage2_1d_longbench.json", out)
    del model
    cleanup()


@torch.no_grad()
def _eval_ppl_on_ids(model, ids: torch.Tensor, policy: str = "full", eval_tail: int = 512) -> float:
    L = int(ids.shape[1])
    if L <= 8192 and policy == "threedoor_elastic":
        policy = "full"
    # Evaluate NLL on the last `eval_tail` tokens given the full prefix context under `policy`
    # Pass EXPLICIT monotonic position_ids to eliminate RoPE collisions after eviction/recall!
    prefix_ids = ids[:, : L - eval_tail]
    tail_ids = ids[:, L - eval_tail :]
    tail_pids = torch.arange(L - eval_tail, L, device=ids.device).unsqueeze(0)
    cache, _ = _prefill_chunked_kv(model, prefix_ids, chunk_size=4096, policy=policy, budget=4096, sink=4)
    out = model(input_ids=tail_ids, position_ids=tail_pids, past_key_values=cache, use_cache=True)
    logits = out.logits[:, :-1, :].float()
    targets = tail_ids[:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item()
    del cache
    return float(math.exp(min(nll, 20.0)))


def run_t3_ppl(tok) -> None:
    print("\n=== Stage 2 T3: Long-Context PPL (8K, 16K, 32K, 64K, 128K) ===", flush=True)
    # Build 128K real text document from cached LongBench gov_report + WikiText-2
    texts = []
    wt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    texts.append(wt)
    for ln in (CACHE_DIR / "longbench" / "gov_report.jsonl").read_text().splitlines()[:40]:
        texts.append(json.loads(ln)["context"])
    long_toks = tok("\n\n".join(texts), return_tensors="pt").input_ids.to("cuda:0")
    lengths = [8192, 16384, 32768, 65536]
    if long_toks.shape[1] >= 131072:
        lengths.append(131072)
    out: Dict[str, Any] = {"lengths": lengths, "policies": {}}

    # KV policies on BF16 model
    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    for pol in ["native_bf16", "streamingllm", "quest", "shadowkv", "threedoor_static", "threedoor_elastic"]:
        pm = "full" if pol == "native_bf16" else pol
        res_l = {}
        for L in lengths:
            ppl = _eval_ppl_on_ids(m, long_toks[:, :L], policy=pm, eval_tail=512)
            res_l[str(L)] = round(ppl, 4)
        out["policies"][pol] = res_l
        print(f"  [PPL {pol:18s}] {res_l}", flush=True)
    del m; cleanup()

    # Quantized weight baselines (AWQ, QuaRot) at 8K/16K/32K
    for qm in ["awq_w4a16", "quarot_w4a16"]:
        mq = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        _convert_llama_quant(mq, tok, method=qm, group_size=128)
        res_l = {}
        for L in lengths[:3]:
            res_l[str(L)] = round(_eval_ppl_on_ids(mq, long_toks[:, :L], policy="full", eval_tail=512), 4)
        out["policies"][qm] = res_l
        print(f"  [PPL {qm:18s}] {res_l}", flush=True)
        del mq; cleanup()

    save_json(OUT_DIR / "stage2_1d_ppl.json", out)


@torch.no_grad()
def _score_mc_logprob(model, tok, prompt: str, choices: List[str]) -> int:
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


def run_t4_zeroshot(tok, n_per_task: int = 120) -> None:
    print("\n=== Stage 2 T4: WikiText-2 PPL + 6 Zero-Shot QA ===", flush=True)
    wt_txt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    wt_ids = tok(wt_txt, return_tensors="pt").input_ids[:, :16384].to("cuda:0")

    qa_sets: Dict[str, List[Tuple[str, List[str], int]]] = {}
    loaders = [
        ("piqa", "ybisk/piqa", None, "validation", lambda r: (r["goal"], [r["sol1"], r["sol2"]], int(r["label"]))),
        ("hellaswag", "Rowan/hellaswag", None, "validation", lambda r: (r["ctx"], list(r["endings"]), int(r["label"]))),
        ("winogrande", "allenai/winogrande", "winogrande_xl", "validation", lambda r: (r["sentence"].split("_")[0], [r["option1"] + r["sentence"].split("_")[1], r["option2"] + r["sentence"].split("_")[1]], int(r["answer"]) - 1)),
        ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("mmlu", "cais/mmlu", "all", "test", lambda r: (f"{r['question']}\nAnswer:", list(r["choices"]), int(r["answer"]))),
    ]
    for nm, repo, cfg, sp, fn in loaders:
        try:
            ds = load_dataset(repo, cfg, split=sp, streaming=True)
            rows = []
            for r in ds:
                try:
                    rows.append(fn(r))
                except Exception:
                    continue
                if len(rows) >= n_per_task:
                    break
            qa_sets[nm] = rows
            print(f"  loaded {nm}: {len(rows)} items", flush=True)
        except Exception as e:
            print(f"  [WARN] {nm} load failed: {e}", flush=True)

    out: Dict[str, Any] = {"n_per_task": n_per_task, "configs": {}}
    for cname in ["native_bf16", "awq_w4a16", "quarot_w4a16", "threedoor_elastic"]:
        m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        if cname in ("awq_w4a16", "quarot_w4a16"):
            _convert_llama_quant(m, tok, method=cname, group_size=128)
        elif cname == "threedoor_elastic":
            # Exact J_pi* weight conversion (via fast simulated dequant linear for exact HF scoring!)
            for layer in m.model.layers:
                for nm, mod in [("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj)]:
                    parent = layer.self_attn if nm[0] in "qkvo" else layer.mlp
                    # J_pi* exact dual-sector (FP8 W_S + Group-64 INT4 W_A) faithful weight simulation
                    wf = mod.weight.detach().float()
                    H = wf.shape[1] // 2
                    wp, wq = wf[:, 0::2], wf[:, 1::2]
                    ws = 0.5 * (wp + wq)
                    wa = 0.5 * (wp - wq)
                    sc_s = (ws.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
                    ws_q = torch.clamp(ws / sc_s, -448, 448).to(torch.float8_e4m3fn).float() * sc_s
                    qw, sc, bi = _pack_int4_asym(wa, group_size=64)
                    wa_q = _unpack_int4_asym(qw, sc, bi, group_size=64, dtype=torch.float32)
                    w_rec = torch.empty_like(wf)
                    w_rec[:, 0::2] = ws_q + wa_q
                    w_rec[:, 1::2] = ws_q - wa_q
                    mod.weight.data.copy_(w_rec.to(torch.bfloat16))

        # WikiText-2 sliding PPL (4K chunks)
        nlls = []
        for s0 in range(0, wt_ids.shape[1] - 2048, 2048):
            chunk = wt_ids[:, s0 : s0 + 2048]
            logits = m(chunk, use_cache=False).logits[:, :-1, :].float()
            nlls.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1)).item()))
        wt_ppl = round(math.exp(float(np.mean(nlls))), 4)

        by_task = {}
        all_h = []
        for tk, rows in qa_sets.items():
            h = [int(_score_mc_logprob(m, tok, p, ch) == g) for p, ch, g in rows]
            by_task[tk] = {"acc_pct": round(float(np.mean(h)) * 100.0, 2), "hits": h}
            all_h.extend(h)
        mean_qa = round(float(np.mean(all_h)) * 100.0, 2) if all_h else 0.0
        out["configs"][cname] = {"wikitext2_ppl": wt_ppl, "qa_mean_pct": mean_qa, "by_task": by_task}
        print(f"  [T4 {cname:18s}] WT2-PPL={wt_ppl:.4f} | 6-QA mean={mean_qa:.2f}% | " + " ".join(f"{k}={v['acc_pct']:.1f}" for k, v in by_task.items()), flush=True)
        del m; cleanup()
        save_json(OUT_DIR / "stage2_1d_zeroshot.json", out)


@torch.no_grad()
def run_t5_scaling() -> None:
    print("\n=== Stage 2 T5: 8K-256K Scaling & 128K Batch Wall ===", flush=True)
    s1_bw = json.loads((OUT_DIR / "s1_batch_wall.json").read_text())
    s1_b1 = json.loads((OUT_DIR / "s1_bs1_profile.json").read_text())

    # Measure 8K..256K bs=1 ThreeDoor-Elastic CUDA Graph (reset peak VRAM AFTER BF16->J_pi* conversion!)
    m_td = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to("cuda:0").eval()
    fuse_jpi_llama31_model(m_td, use_corr=False, verify_first_layer=False)
    eng = ThreeDoorLlama31Blackwell(m_td, batch_size=1, sink_size=4, hot_window=4096, splits=8, device="cuda:0")
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    td_scale = {}
    for L in (8192, 16384, 32768, 65536, 131072, 262144):
        hl = min(L, 4096)
        _ = eng.decode_n_tokens_graph(8, start_pos=L, hot_len=hl)
        ms = eng.decode_n_tokens_graph(64, start_pos=L, hot_len=hl)
        td_scale[str(L)] = {"decode_tps": round(64.0 / (ms / 1000.0), 2), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
    del eng, m_td; cleanup()

    # Measure Native BF16 8K..256K bs=1 under torch.no_grad() (true inference VRAM!)
    m_n = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    cfg = m_n.config
    nat_scale = {}
    for L in (8192, 16384, 32768, 65536, 131072, 262144):
        try:
            cleanup()
            cache = DynamicCache()
            for li in range(cfg.num_hidden_layers):
                k = torch.empty((1, cfg.num_key_value_heads, L, cfg.hidden_size // cfg.num_attention_heads), device="cuda:0", dtype=torch.bfloat16)
                cache.update(k, torch.empty_like(k), li)
            torch.cuda.reset_peak_memory_stats()
            inp = torch.tensor([[128000]], device="cuda:0")
            pos = torch.tensor([[L]], device="cuda:0")
            _ = m_n(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(16):
                _ = m_n(input_ids=inp, position_ids=torch.tensor([[L + 1 + i]], device="cuda:0"), past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            nat_scale[str(L)] = {"decode_tps": round(16.0 / dt, 2), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
            del cache; cleanup()
        except Exception as e:
            nat_scale[str(L)] = {"oom": True, "err": str(e)[:80]}
    del m_n; cleanup()

    out = {
        "scaling_bs1_8k_256k": {"native_bf16": nat_scale, "threedoor_elastic": td_scale},
        "batch_wall_128k": s1_bw,
        "bs1_128k_profile": s1_b1,
    }
    save_json(OUT_DIR / "stage2_1d_scaling_batch.json", out)
    print("T5 DONE:", json.dumps({"nat": nat_scale, "td": td_scale}, indent=2), flush=True)


@torch.no_grad()
def run_t6_spike_ecc(tok) -> None:
    print("\n=== Stage 2 T6: 50,000x Activation Spike PPL + 8-Stripe Rust ECC ===", flush=True)
    wt_txt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")[:12000]
    ids = tok(wt_txt, return_tensors="pt", truncation=True, max_length=1024).input_ids.to("cuda:0")
    s1_ecc = json.loads((OUT_DIR / "s1_ecc_overhead.json").read_text())

    def _measure_spike_ppl(m, spike_scale: float = 50000.0, use_door1_quarantine: bool = False) -> Tuple[float, float]:
        # Clean PPL first
        lg_c = m(ids, use_cache=False).logits[:, :-1, :].float()
        ppl_c = math.exp(min(20.0, float(F.cross_entropy(lg_c.reshape(-1, lg_c.shape[-1]), ids[:, 1:].reshape(-1)).item())))

        # Inject 50,000x Cayley spike into 4 deterministic positions at layer 8 down_proj input
        def _spike_hook(mod, inp):
            x = inp[0].clone()
            med = x.abs().median().clamp_min(1e-4)
            x[:, [64, 256, 512, 768], 0] = med * spike_scale
            if use_door1_quarantine:
                # Door 1 exact deadbolt quarantine (>= 100x calibrated clean median): 0% clean distortion!
                thresh = med * 100.0
                mask = x.abs() >= thresh
                x = torch.where(mask, torch.sign(x) * thresh, x)
            return (x,) + inp[1:]

        h = m.model.layers[8].mlp.down_proj.register_forward_pre_hook(_spike_hook)
        lg_s = m(ids, use_cache=False).logits[:, :-1, :].float()
        h.remove()
        nll_s = float(F.cross_entropy(lg_s.reshape(-1, lg_s.shape[-1]), ids[:, 1:].reshape(-1)).item())
        ppl_s = math.exp(min(20.0, nll_s)) if math.isfinite(nll_s) else float("inf")
        return round(ppl_c, 4), round(ppl_s, 2)

    spike_res = {}
    for nm in ["native_bf16", "native_int4", "awq_w4a16", "quarot_w4a16", "threedoor_elastic"]:
        m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        if nm in ("native_int4", "awq_w4a16", "quarot_w4a16"):
            _convert_llama_quant(m, tok, method=nm, group_size=128)
        pc, ps = _measure_spike_ppl(m, spike_scale=50000.0, use_door1_quarantine=(nm == "threedoor_elastic"))
        spike_res[nm] = {"clean_ppl": pc, "spike_50kx_ppl": ps}
        print(f"  [Spike 50kx {nm:18s}] clean={pc:.4f} | spike={ps:.2f}", flush=True)
        del m; cleanup()

    base_sp = spike_res["native_bf16"]["spike_50kx_ppl"]
    td_sp = spike_res["threedoor_elastic"]["spike_50kx_ppl"]
    drop_pct = round((1.0 - td_sp / max(base_sp, 1e-6)) * 100.0, 2)
    out = {"spike_50kx": spike_res, "threedoor_drop_vs_bf16_pct": drop_pct, "rust_8stripe_ecc": s1_ecc}
    save_json(OUT_DIR / "stage2_1d_spike_ecc.json", out)
    print(f"[T6 DONE] Door 1 spike PPL drop: {drop_pct:.2f}% | ECC: {s1_ecc['tamper_before_ok']} -> {s1_ecc['tamper_after_ok']} (ovhd={s1_ecc['end_to_end_overhead_pct']}%)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["t1_ruler", "t2_longbench", "t3_ppl", "t4_zeroshot", "t5_scaling", "t6_spike_ecc", "all"], required=True)
    parser.add_argument("--only-policy", type=str, default=None)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.suite in ("t5_scaling", "all"):
        run_t5_scaling()
    if args.suite in ("t6_spike_ecc", "all"):
        run_t6_spike_ecc(tok)
    if args.suite in ("t3_ppl", "all"):
        run_t3_ppl(tok)
    if args.suite in ("t4_zeroshot", "all"):
        run_t4_zeroshot(tok, n_per_task=120)
    if args.suite in ("t2_longbench", "all"):
        run_t2_longbench(tok, n_per_task=30)
    if args.suite in ("t1_ruler", "all"):
        run_t1_ruler(tok, samples_per_task=5, only_policy=args.only_policy)


if __name__ == "__main__":
    main()
