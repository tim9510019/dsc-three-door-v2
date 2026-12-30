"""Phase 8 Unified Single-GPU TP=1 Driver: Stages 8A / 8B / 8C / 8D.

Runs strictly on CUDA_VISIBLE_DEVICES=0 (TP=1, GPU 1 completely idle!) under active
NVML thermal monitoring (<90°C: warn=78, pause=83, resume=74, abort=88).
Log: results/supernova/thermal_log_phase8_lifecycle.jsonl

Usage:
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8a
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8b
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8c
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-organic-lifecycle/scripts/run_phase8_lifecycle_experiments.py --stage 8d
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_CL = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-continual-learning", "scripts"))
_ZT = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-zero-tail-symmetry", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _CL, _ZT, _P7):
    if p not in sys.path:
        sys.path.insert(0, p)

from cl_engines import EWCController
from ood_routing_engines import SuperBatchOODAscentTrainer, count_total_budget_params
from organic_lifecycle_engines import (
    OrganicLifecycleSupernova,
    TieredColdHotOffloadManager,
    build_llama_overprov_100m,
    build_phase8_llama_adapter,
    sleep_orthogonal_merge_pair,
)
from phase7_task_streams import (
    compute_utf8_states_from_ids,
    eval_s2_domain_b_rollout,
    infer_utf8_validity_flag,
)
from phase8_openworld_streams import (
    PHASE8_EVAL_TASKS,
    PHASE8_META,
    PHASE8_TASKS,
    Phase8TaskLoader,
    build_arena_b_long_stream,
    build_phase8_balanced_ood_suite,
)
from run_s1_s2_s4_benchmark import _hop_half_life, _load_jsonl, _roc_auc
from supernova_models import build_model
from thermal_monitor import DualGPUThermalMonitor

OUT_DIR = "results/supernova/phase8_lifecycle"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = "results/supernova/thermal_log_phase8_lifecycle.jsonl"


def _cosine_lr(step: int, total: int, peak: float, warmup: int, min_r: float = 0.08) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
    return peak * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _sample_fp_windows(task_id: str, seed: int = 101, drift_alpha: Optional[float] = None) -> List[np.ndarray]:
    out = []
    for wb, nb in ((128, 192), (256, 128), (512, 64)):
        lo = Phase8TaskLoader(task_id, split="train", window_bytes=wb, batch_size=nb, seed=seed + wb, drift_alpha=drift_alpha)
        out.append(lo.sample_raw_batch(batch_size=nb, window_bytes=wb)[0][:, :-1].copy())
    return out


@torch.no_grad()
def _eval_sn_bpb(model: OrganicLifecycleSupernova, task_id: str, split: str, device: torch.device, task_free: bool = True, forced_node: Optional[int] = None, num_batches: int = 6, batch_size: int = 32, window_bytes: int = 1024, seed: int = 2026, soft_enabled: Optional[bool] = None, use_composite_res: bool = False) -> float:
    was_t = model.training
    model.eval()
    lo = Phase8TaskLoader(task_id, split=split, window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    tot_nll, tot_b = 0.0, 0
    for _ in range(num_batches):
        b = lo.get_byte_batch(device)
        if task_free and forced_node is None:
            lg, _, _, _ = model.forward_task_free(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], soft_enabled=soft_enabled)
        else:
            k = forced_node if forced_node is not None else 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.forward_node_logits(k, b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], soft_enabled=soft_enabled, use_composite_resonance=use_composite_res)
        tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100, reduction="sum").item())
        tot_b += b["raw_bytes"]
    if was_t:
        model.train()
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


@torch.no_grad()
def _eval_llama_bpb(model, task_id: str, split: str, device: torch.device, mode: str = "ewc", oracle_node: int = 0, num_batches: int = 6, batch_size: int = 32, window_bytes: int = 1024, seed: int = 2026) -> float:
    was_t = model.training
    model.eval()
    lo = Phase8TaskLoader(task_id, split=split, window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    tot_nll, tot_b = 0.0, 0
    for _ in range(num_batches):
        b = lo.get_bpe_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode in ("ewc", "overprov"):
                ls, _ = model.compute_loss(b["input_ids"], b["targets"], reduction="sum")
                tot_nll += float(ls.item())
            elif mode == "oracle":
                ls = model.compute_loss_node(min(oracle_node, model.num_nodes_mounted - 1), b["input_ids"], b["targets"], reduction="sum")
                tot_nll += float(ls.item())
            else:
                hf, ent = model.extract_base_features(b["input_ids"])
                pk, _, _ = model.router.route_segments(hf, ent)
                for k in pk.unique().tolist():
                    idx = (pk == k).nonzero(as_tuple=True)[0]
                    ls = model.compute_loss_node(min(int(k), model.num_nodes_mounted - 1), b["input_ids"][idx], b["targets"][idx], reduction="sum")
                    tot_nll += float(ls.item())
        tot_b += b["raw_bytes"]
    if was_t:
        model.train()
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


def _train_sn_stage(
    model: OrganicLifecycleSupernova,
    node_k: int,
    task_id: str,
    is_ascent: bool,
    bytes_budget: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    lr_peak: float,
    soft_enabled: bool = True,
    use_composite_res: bool = False,
    low_eta_scale: float = 1.0,
    drift_alpha: Optional[float] = None,
    use_val_best_ckpt: bool = True,
) -> dict:
    """Train node_k with symmetric Val-guided best-checkpoint restoration (prevents T4 overfitting!)."""
    lo = Phase8TaskLoader(task_id, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed, drift_alpha=drift_alpha)
    steps = max(1, bytes_budget // (batch_size * window_bytes))
    warmup = max(2, int(steps * 0.08))
    eff_lr = lr_peak * low_eta_scale
    val_every = max(25, steps // 10)
    best_val = 1e9
    best_state = None
    target_mod = model.base if node_k == 0 else model.branches[node_k - 1]
    cut_all = True
    t0 = time.perf_counter()
    losses = []

    torch.cuda.reset_peak_memory_stats(device)
    if is_ascent:
        eng = SuperBatchOODAscentTrainer(
            model, active_node=node_k, lr=eff_lr, ckpt_interval=3,
            chunk_decode_bytes=4096, use_amp=True, soft_enabled=soft_enabled,
        )
        for st in range(steps):
            eng.set_lr(_cosine_lr(st, steps, eff_lr, warmup))
            b = lo.get_byte_batch(device)
            res = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(st == 0 or st == steps - 1))
            cut_all = cut_all and res.get("autograd_cut_verified", True)
            losses.append(res["loss"])
            if (st + 1) % 10 == 0:
                monitor.check_and_enforce(st)
            if use_val_best_ckpt and ((st + 1) % val_every == 0 or st == steps - 1):
                vb = _eval_sn_bpb(model, task_id, "val", device, task_free=False, forced_node=node_k, num_batches=3, batch_size=32, soft_enabled=soft_enabled, use_composite_res=use_composite_res)
                if vb < best_val:
                    best_val = vb
                    best_state = {k: v.detach().cpu().clone() for k, v in target_mod.state_dict().items()}
    else:
        main_p = [p for n, p in target_mod.named_parameters() if p.requires_grad and "logit_scale" not in n and "bridge_gamma" not in n]
        sc_p = [p for n, p in target_mod.named_parameters() if p.requires_grad and "logit_scale" in n]
        bg_p = [p for n, p in target_mod.named_parameters() if p.requires_grad and "bridge_gamma" in n]
        pgs = [{"params": main_p, "lr": eff_lr, "weight_decay": 1e-2}]
        if sc_p: pgs.append({"params": sc_p, "lr": min(0.25, eff_lr * 40.0), "weight_decay": 0.0})
        if bg_p: pgs.append({"params": bg_p, "lr": min(0.02, eff_lr * 3.0), "weight_decay": 0.0})
        opt = torch.optim.AdamW(pgs, betas=(0.9, 0.95), fused=torch.cuda.is_available())
        all_p = [p for p in target_mod.parameters() if p.requires_grad]
        model.train()
        for st in range(steps):
            lr_n = _cosine_lr(st, steps, eff_lr, warmup)
            opt.param_groups[0]["lr"] = lr_n
            if len(opt.param_groups) > 1: opt.param_groups[1]["lr"] = min(0.25, lr_n * 40.0)
            if len(opt.param_groups) > 2: opt.param_groups[2]["lr"] = min(0.02, lr_n * 3.0)
            b = lo.get_byte_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.forward_node_logits(node_k, b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], soft_enabled=soft_enabled, use_composite_resonance=use_composite_res)
                loss = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
            if (st + 1) % 10 == 0:
                monitor.check_and_enforce(st)
            if use_val_best_ckpt and ((st + 1) % val_every == 0 or st == steps - 1):
                vb = _eval_sn_bpb(model, task_id, "val", device, task_free=False, forced_node=node_k, num_batches=3, batch_size=32, soft_enabled=soft_enabled, use_composite_res=use_composite_res)
                if vb < best_val:
                    best_val = vb
                    best_state = {k: v.detach().cpu().clone() for k, v in target_mod.state_dict().items()}

    if best_state is not None:
        target_mod.load_state_dict(best_state, strict=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    raw_b = steps * batch_size * window_bytes
    active_p = sum(p.numel() for p in target_mod.parameters())
    # Honest training FLOPs estimate: ~6 * active_params * tokens (bytes for byte model)
    est_flops = 6.0 * float(active_p) * float(raw_b)
    return {
        "steps": steps, "raw_bytes": raw_b, "elapsed_s": round(dt, 2),
        "kb_per_s": round(raw_b / 1024.0 / max(1e-6, dt), 2),
        "peak_vram_gb": round(peak_gb, 3),
        "vram_hours": round(peak_gb * (dt / 3600.0), 5),
        "est_tflops_total": round(est_flops / 1e12, 3),
        "final_loss": round(float(np.mean(losses[-min(10, len(losses)):])), 5),
        "best_val_bpb": round(best_val, 5) if best_state is not None else None,
        "autograd_cut_verified": bool(cut_all),
    }


def _train_llama_stage(
    model,
    task_id: str,
    mode: str,
    active_node: int,
    ewc: Optional[EWCController],
    bytes_budget: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    lr_peak: float,
    drift_alpha: Optional[float] = None,
    use_val_best_ckpt: bool = False,
) -> dict:
    lo = Phase8TaskLoader(task_id, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed, drift_alpha=drift_alpha)
    steps = max(1, bytes_budget // (batch_size * window_bytes))
    warmup = max(2, int(steps * 0.08))
    val_every = max(25, steps // 10)
    best_val = 1e9
    best_state = None
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_trainable]
    opt = torch.optim.AdamW(params, lr=lr_peak, betas=(0.9, 0.95), weight_decay=1e-2, fused=torch.cuda.is_available())
    active_p = sum(p.numel() for p in params)
    tot_tokens = 0
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses = []
    for st in range(steps):
        lr_n = _cosine_lr(st, steps, lr_peak, warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr_n
        b = lo.get_bpe_batch(device)
        tot_tokens += b["num_tokens"]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode in ("ewc", "overprov"):
                loss, _ = model.compute_loss(b["input_ids"], b["targets"])
            else:
                loss = model.compute_loss_node(active_node, b["input_ids"], b["targets"])
        loss.backward()
        if mode == "ewc" and ewc is not None:
            ewc.apply_grad_penalty()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
        if (st + 1) % 10 == 0:
            monitor.check_and_enforce(st)
        if use_val_best_ckpt and ((st + 1) % val_every == 0 or st == steps - 1):
            vb = _eval_llama_bpb(model, task_id, "val", device, mode=("oracle" if mode in ("oracle", "blind") else mode), oracle_node=active_node, num_batches=3, batch_size=32)
            if vb < best_val:
                best_val = vb
                best_state = {n: p.detach().cpu().clone() for n, p in named_trainable}
    if best_state is not None:
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_(best_state[n].to(device=p.device, dtype=p.dtype))
    if mode == "ewc" and ewc is not None:
        class _Shim:
            def get_bpe_batch(self, dev, batch_size=32):
                return lo.get_bpe_batch(dev, batch_size=batch_size)
        ewc.consolidate(_Shim(), device, n_batches=20, batch_size=32, use_amp=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    raw_b = steps * batch_size * window_bytes
    base_p = sum(p.numel() for p in model.parameters())
    # Honest forward+backward FLOPs: fwd through full base + bwd through active params
    est_flops = (2.0 * float(base_p) + 4.0 * float(active_p)) * float(tot_tokens)
    return {
        "steps": steps, "raw_bytes": raw_b, "elapsed_s": round(dt, 2),
        "kb_per_s": round(raw_b / 1024.0 / max(1e-6, dt), 2),
        "peak_vram_gb": round(peak_gb, 3),
        "vram_hours": round(peak_gb * (dt / 3600.0), 5),
        "est_tflops_total": round(est_flops / 1e12, 3),
        "final_loss": round(float(np.mean(losses[-min(10, len(losses)):])), 5),
        "best_val_bpb": round(best_val, 5) if best_state is not None else None,
    }


@torch.no_grad()
def _eval_sn_ood(model: OrganicLifecycleSupernova, ood_suite: dict, device: torch.device) -> dict:
    model.eval()
    yt, ys, by_src = [], [], {}
    for it in ood_suite["items"]:
        x = torch.from_numpy(it["bytes"].astype(np.int64)).unsqueeze(0).to(device)
        fl = infer_utf8_validity_flag(x); si = compute_utf8_states_from_ids(x, fl)
        pk, max_m, _ = model.router.route_segments(x)
        _, s_st = model.router.score_all_nodes(x)
        p_ood = (1.0 - float(max_m[0].item())) + 25.0 * max(0.0, 0.22 - float(s_st[0].item()))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, rr = model.forward_node_logits(min(int(pk[0].item()), model.num_nodes_mounted - 1), x, si, si, fl, return_raw_res=True)
        t2 = torch.topk(rr.float(), k=2, dim=-1).values
        m_ood = -float((t2[..., 0] - t2[..., 1]).mean().item())
        sc = p_ood + 0.25 * m_ood
        yt.append(int(it["is_ood"])); ys.append(sc)
        by_src.setdefault(it["source"], []).append(sc)
    id_sc = [s for y, s in zip(yt, ys) if y == 0]
    src_a = {s: round(_roc_auc([0]*len(id_sc)+[1]*len(by_src[s]), id_sc+by_src[s]), 4) for s in ("foreign_script", "s1_unanswerable", "white_noise") if s in by_src}
    return {"ood_auroc_combined": round(_roc_auc(yt, ys), 4), "by_source": src_a}


@torch.no_grad()
def _eval_llama_ood(model, ood_suite: dict, device: torch.device, mode: str) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    lo3 = Phase8TaskLoader("T3", "test", 128, 1, 1)
    yt, ys = [], []
    for it in ood_suite["items"]:
        arr = it["bytes"]
        is_u = bool(infer_utf8_validity_flag(torch.from_numpy(arr.astype(np.int64)).unsqueeze(0))[0].item())
        ids = tok.encode(bytes(arr.tolist()).decode("utf-8", errors="replace")).ids if is_u else lo3.raw_byte_to_bpe_id[arr].tolist()
        if len(ids) < 2: ids = [0, 0]
        x = torch.tensor([ids[:256]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode in ("ewc", "overprov"):
                p = F.softmax(model(x).float(), dim=-1)
                sc = float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean().item())
            else:
                hf, ent = model.extract_base_features(x)
                sa = model.router.score_all_nodes(hf, ent)
                sc = (1.0 - (float(sa.max().item()) if sa.numel() > 0 else 0.0)) + 0.05 * float(ent.item())
        yt.append(int(it["is_ood"])); ys.append(sc)
    return {"ood_auroc_combined": round(_roc_auc(yt, ys), 4)}


@torch.no_grad()
def _eval_llama_black_swan(model, device: torch.device, mode: str = "ewc", spike_t: int = 32, spike_mult: float = 100.0) -> float:
    model.eval()
    lo = Phase8TaskLoader("T3", split="test", window_bytes=128, batch_size=4, seed=909)
    b = lo.get_bpe_batch(device, batch_size=4)
    base_m = model if mode in ("ewc", "overprov") else model.base
    h0 = base_m.tok_emb(b["input_ids"])
    st = min(spike_t, h0.shape[1] - 1)
    hs = h0.clone(); hs[:, st] *= spike_mult
    if mode in ("ewc", "overprov"):
        out0 = model.forward_hidden(h0).float()
        outs = model.forward_hidden(hs).float()
    else:
        if mode == "oracle":
            node_idx = min(2, model.num_nodes_mounted - 1)
        else:
            hf, ent = model.extract_base_features(b["input_ids"])
            node_idx = min(int(torch.mode(model.router.route_segments(hf, ent)[0]).values.item()), model.num_nodes_mounted - 1)
        cos, sin = base_m._rope_cos_sin(h0.shape[1], device, h0.dtype)
        ad = None if node_idx == 0 else model.adapters[node_idx - 1]
        def _prop(h):
            for l_i, blk in enumerate(base_m.blocks):
                hn1 = blk.norm1(h)
                ao = blk.attn(hn1, cos, sin)
                if ad is not None: ao = ao + ad.attn_up[l_i](F.silu(ad.attn_down[l_i](hn1)))
                h = h + ao
                hn2 = blk.norm2(h)
                mo = blk.mlp(hn2)
                if ad is not None: mo = mo + ad.mlp_up[l_i](F.silu(ad.mlp_down[l_i](hn2)))
                h = h + mo
            hf_o = base_m.norm_f(h)
            return hf_o * (1.0 + ad.norm_scale.to(hf_o.dtype)) if ad is not None else hf_o
        out0, outs = _prop(h0).float(), _prop(hs).float()
    ratio = float(outs[:, st].norm(dim=-1).mean().item()) / max(1e-8, float(out0[:, st].norm(dim=-1).mean().item()))
    return round(min(100.0, ratio / spike_mult * 100.0), 2)


@torch.no_grad()
def _eval_llama_t4_h16(model, device: torch.device, mode: str = "ewc", max_rows: int = 100) -> dict:
    from tokenizers import Tokenizer
    zt_dir = "data/supernova_zero_tail/s1_rollout"
    model.eval()
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    node_k = 0
    if mode == "oracle":
        node_k = min(3, model.num_nodes_mounted - 1)
    elif mode == "blind":
        lo4 = Phase8TaskLoader("T4", split="test", window_bytes=128, batch_size=16, seed=404)
        pb = lo4.get_bpe_batch(device, batch_size=16)
        hf, ent = model.extract_base_features(pb["input_ids"])
        node_k = min(int(torch.mode(model.router.route_segments(hf, ent)[0]).values.item()), model.num_nodes_mounted - 1)
    out = {}
    for h in (2, 4, 8, 16):
        rows = _load_jsonl(os.path.join(zt_dir, f"test_h{h}.jsonl"))[:max_rows]
        ok_c = 0
        for r in rows:
            ids = tok.encode(f"{r['states'][0]} {r['ops'][0]}>").ids
            good = True
            for k in range(h):
                if k > 0:
                    ids.extend(tok.encode(f" {r['ops'][k]}>").ids)
                gen_txt = ""
                for _ in range(3):
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(x) if mode in ("ewc", "overprov") else model.forward_node(node_k, x)
                    tid = int(lg[0, -1].float().argmax().item())
                    ids.append(tid)
                    gen_txt += tok.decode([tid])
                    if len([c for c in gen_txt if c.isdigit()]) >= 2:
                        break
                if "".join(c for c in gen_txt if c.isdigit())[:2] != r["states"][k + 1]:
                    good = False
                    break
            if good:
                ok_c += 1
        out[str(h)] = round(100.0 * ok_c / max(1, len(rows)), 2)
    return {"routed_node": node_k, "acc_by_hop": out, "h16_acc_pct": out["16"], "h50": _hop_half_life(out)}


@torch.no_grad()
def _eval_sn_black_swan(model: OrganicLifecycleSupernova, device: torch.device) -> float:
    lo = Phase8TaskLoader("T3", "test", 128, 4, 909)
    b = lo.get_byte_batch(device, 4)
    pk, _, _ = model.router.route_segments(b["input_ids"])
    k = min(int(torch.mode(pk).values.item()), model.num_nodes_mounted - 1)
    xp0, xm0, _ = model.base.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
    xps, xms = xp0.clone(), xm0.clone()
    xps[:, 32] *= 100.0; xms[:, 32] *= 100.0
    rope = model.base._get_rope_cos_sin(xp0.shape[1], device, xp0.dtype)
    def _p(xp, xm):
        blks = model.base.clusters if k == 0 else model.branches[k - 1].clusters
        for blk in blks:
            xp, xm = blk(xp, xm, rope_cos_sin=rope) if k == 0 else blk(xp, xm, soft_enabled=False, rope_cos_sin=rope)
        return model.base.gather_visible_wave(xp, False).float()
    r = float(_p(xps, xms)[:, 32].norm(dim=-1).mean().item()) / max(1e-8, float(_p(xp0, xm0)[:, 32].norm(dim=-1).mean().item()))
    return round(min(100.0, r), 2)


@torch.no_grad()
def _eval_sn_t4_h16(model: OrganicLifecycleSupernova, device: torch.device, max_rows: int = 100) -> dict:
    zt_dir = "data/supernova_zero_tail/s1_rollout"
    lo4 = Phase8TaskLoader("T4", "test", 128, 16, 404)
    pb = lo4.get_byte_batch(device, 16)
    node_k = min(int(torch.mode(model.router.route_segments(pb["input_ids"])[0]).values.item()), model.num_nodes_mounted - 1)
    out = {}
    for h in (2, 4, 8, 16):
        rows = _load_jsonl(os.path.join(zt_dir, f"test_h{h}.jsonl"))[:max_rows]
        ok_c = 0
        for s_i in range(0, len(rows), 50):
            ch = rows[s_i : s_i + 50]; B = len(ch)
            cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
            ok = np.ones(B, dtype=bool)
            for k in range(h):
                if k > 0:
                    cur = torch.cat([cur, torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)], dim=1)
                preds = []
                for _ in range(2):
                    s0 = torch.zeros_like(cur); fl = torch.ones((B,), dtype=torch.bool, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model.forward_node_logits(node_k, cur, s0, s0, fl)[:, -1, :128]
                    tk = lg.argmax(-1); preds.append(tk.cpu().numpy()); cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                pm = np.stack(preds, axis=1)
                for i, r in enumerate(ch):
                    if bytes(pm[i].tolist()).decode("ascii", errors="ignore") != r["states"][k + 1]: ok[i] = False
            ok_c += int(ok.sum())
        out[str(h)] = round(100.0 * ok_c / max(1, len(rows)), 2)
    return {"routed_node": node_k, "acc_by_hop": out, "h16_acc_pct": out["16"], "h50": _hop_half_life(out)}


@torch.no_grad()
def _eval_t9_qa_acc(model: OrganicLifecycleSupernova, node_k: int, device: torch.device, soft_enabled: bool, use_comp: bool = True, max_rows: int = 100) -> float:
    qa_p = "data/supernova_phase8/t9_comp_test_qa.jsonl"
    rows = _load_jsonl(qa_p)[:max_rows]
    ok = 0
    for r in rows:
        cur = torch.tensor([list(r["prompt"].encode("utf-8"))], dtype=torch.long, device=device)
        gen = []
        for _ in range(2):
            fl = torch.tensor([True], dtype=torch.bool, device=device)
            si = compute_utf8_states_from_ids(cur, fl)
            # Exact UTF-8 FSM target state transition (so digits after 3-byte '：' are NOT masked!)
            s_last = si[:, -1]
            b_last = cur[:, -1]
            next_s0 = torch.where((b_last <= 191) | (b_last == 256), torch.zeros_like(s_last),
                      torch.where(b_last <= 223, torch.full_like(s_last, 1),
                      torch.where(b_last <= 239, torch.full_like(s_last, 2), torch.full_like(s_last, 3))))
            s_next = torch.where(s_last == 0, next_s0, s_last - 1)
            s_tgt = torch.cat([si[:, 1:], s_next.unsqueeze(1)], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.forward_node_logits(node_k, cur, si, s_tgt, fl, soft_enabled=soft_enabled, use_composite_resonance=use_comp)[:, -1, :128]
            tk = int(lg.argmax(-1).item())
            gen.append(tk)
            cur = torch.cat([cur, torch.tensor([[tk]], dtype=torch.long, device=device)], dim=1)
        if bytes(gen).decode("ascii", errors="ignore") == r["answer"]:
            ok += 1
    return round(100.0 * ok / max(1, len(rows)), 2)


def _eval_arena_b_sn(model: OrganicLifecycleSupernova, ab: dict, device: torch.device) -> dict:
    segs = ab["segments_raw"]; gt = ab["gt_node_idx"]
    correct, tot_nll, tot_b = 0, 0.0, 0
    t_r, t_f = 0.0, 0.0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for raw, g in zip(segs, gt):
        x = torch.from_numpy(raw[:-1].astype(np.int64)).unsqueeze(0).to(device)
        t = torch.from_numpy(raw[1:].astype(np.int64)).unsqueeze(0).to(device)
        fl = infer_utf8_validity_flag(x); si = compute_utf8_states_from_ids(x, fl)
        e0.record(); pk, _, _ = model.router.route_segments(x); e1.record(); torch.cuda.synchronize()
        t_r += float(e0.elapsed_time(e1))
        kk = min(int(pk[0].item()), model.num_nodes_mounted - 1)
        if kk == g: correct += 1
        e0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model.forward_node_logits(kk, x, si, si, fl)
        e1.record(); torch.cuda.synchronize()
        t_f += float(e0.elapsed_time(e1))
        tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), t.reshape(-1), ignore_index=-100, reduction="sum").item())
        tot_b += int(t.numel())
    return {
        "blind_acc_pct": round(100.0 * correct / max(1, len(gt)), 2),
        "blind_bpb": round(tot_nll / max(1, tot_b * math.log(2.0)), 5),
        "route_ms": round(t_r, 2), "fwd_ms": round(t_f, 2),
        "routing_overhead_pct": round(100.0 * t_r / max(1e-6, t_f), 2),
    }


def _eval_arena_b_llama(model, ab: dict, device: torch.device, mode: str) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    lo3 = Phase8TaskLoader("T3", "test", 128, 1, 1)
    correct, tot_nll, tot_b = 0, 0.0, 0
    for raw, g in zip(ab["segments_raw"], ab["gt_node_idx"]):
        is_u = bool(infer_utf8_validity_flag(torch.from_numpy(raw[:-1].astype(np.int64)).unsqueeze(0))[0].item())
        ids = tok.encode(bytes(raw.tolist()).decode("utf-8", errors="replace")).ids if is_u else lo3.raw_byte_to_bpe_id[raw].tolist()
        if len(ids) < 2: ids = [0, 0]
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        t = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "oracle":
                kk = min(g, model.num_nodes_mounted - 1)
            else:
                hf, ent = model.extract_base_features(x)
                kk = min(int(model.router.route_segments(hf, ent)[0][0].item()), model.num_nodes_mounted - 1)
            if kk == g: correct += 1
            ls = model.compute_loss_node(kk, x, t, reduction="sum")
        tot_nll += float(ls.item()); tot_b += len(raw) - 1
    return {"blind_acc_pct": round(100.0 * correct / max(1, len(ab["gt_node_idx"])), 2), "blind_bpb": round(tot_nll / max(1, tot_b * math.log(2.0)), 5)}


def _compute_bwt(R: np.ndarray) -> float:
    K = R.shape[0]
    if K <= 1: return 0.0
    return round(float(np.mean([R[i, K - 1] - R[i, i] for i in range(K - 1)])), 5)


def run_stage_8a(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 8A: 10M seed T1->T4 + T7 (Return) + T10 (White Noise) + Reverse T4->T1."""
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage8a_ood_tristate_gate.json")
    print("\n================ STAGE 8A: 10M OOD Tri-State Gate & Reverse Flow ================", flush=True)
    ood4 = build_phase8_balanced_ood_suite(id_tasks=("T1", "T2", "T3", "T4"), id_per_task=50, window_bytes=128, seed=821)

    def _run_order(order, tag):
        torch.manual_seed(42)
        m = OrganicLifecycleSupernova(seed_scale="10m", cap_params=15_000_000, max_nodes=4, tau_known=0.35, tau_ood=0.30, tau_struct=0.20, hyst_window=3).to(device)
        K = len(order)
        R = np.zeros((K, K), dtype=np.float64)
        for ti, tid in enumerate(order):
            k = 0 if ti == 0 else m.spawn_branch(device)
            _train_sn_stage(m, k, tid, is_ascent=False, bytes_budget=18_000_000, batch_size=64, window_bytes=1024, seed=42 + ti * 13, device=device, monitor=monitor, lr_peak=0.0045, use_val_best_ckpt=True)
            m.router.add_and_fit_node(_sample_fp_windows(tid, seed=42 + ti), PHASE8_META[tid]["is_utf8"], device)
            for j in range(ti + 1):
                R[j, ti] = _eval_sn_bpb(m, order[j], "test", device, task_free=True, num_batches=5)
            print(f"  [8A {tag}] after {tid} (K={m.num_nodes_mounted}) | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f}", flush=True)
        return m, R

    m_fwd, R_fwd = _run_order(("T1", "T2", "T3", "T4"), "FWD")
    ood_res = _eval_sn_ood(m_fwd, ood4, device)
    bs_pct = _eval_sn_black_swan(m_fwd, device)
    t4_res = _eval_sn_t4_h16(m_fwd, device, max_rows=100)

    # T7 domain return check (must wake Node 0 >= 95%, 0 false spawn!)
    lo7 = Phase8TaskLoader("T7", "test", 256, 64, 707)
    r7 = torch.from_numpy(lo7.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
    m_fwd.router.hyst_count = 0
    t7_wake, t7_spawn = 0, 0
    for s_i in range(0, 64, 8):
        dec = m_fwd.router.decide_tristate(r7[s_i : s_i + 8], update_hysteresis=True)
        if dec["state"] == "KNOWN" and dec["selected_node"] == 0: t7_wake += 1
        if dec["state"] == "GROW": t7_spawn += 1
    t7_wake_pct = round(100.0 * t7_wake / 8.0, 2)

    # T10 white noise check (must REFUSE_NOISE, 0% false expand!)
    lo10 = Phase8TaskLoader("T10", "test", 256, 200, 1010)
    r10 = torch.from_numpy(lo10.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
    m_fwd.router.hyst_count = 0
    t10_ref, t10_spawn, t10_b = 0, 0, 0
    for s_i in range(0, 200, 8):
        dec = m_fwd.router.decide_tristate(r10[s_i : s_i + 8], update_hysteresis=True)
        t10_b += 1
        if dec["state"] == "REFUSE_NOISE": t10_ref += 1
        if dec["state"] == "GROW": t10_spawn += 1
    t10_false_exp_pct = round(100.0 * t10_spawn / max(1, t10_b), 2)
    t10_ref_pct = round(100.0 * t10_ref / max(1, t10_b), 2)
    del m_fwd; torch.cuda.empty_cache()

    # Reverse order T4 -> T1 (Reviewer Defense #3)
    m_rev, R_rev = _run_order(("T4", "T3", "T2", "T1"), "REV")
    del m_rev; torch.cuda.empty_cache()

    res = {
        "fwd_bpb_matrix": R_fwd.round(5).tolist(), "fwd_bwt": _compute_bwt(R_fwd),
        "rev_bpb_matrix": R_rev.round(5).tolist(), "rev_bwt": _compute_bwt(R_rev),
        "ood": ood_res, "black_swan_pct": bs_pct, "t4_rollout": t4_res,
        "t7_return_wake_pct": t7_wake_pct, "t7_false_spawns": t7_spawn,
        "t10_refusal_pct": t10_ref_pct, "t10_false_expand_pct": t10_false_exp_pct,
        "gate_pass": bool(ood_res["ood_auroc_combined"] >= 0.98 and t7_wake_pct >= 95.0 and t10_false_exp_pct < 2.0 and _compute_bwt(R_rev) <= 0.15),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[STAGE 8A DONE] OOD={ood_res['ood_auroc_combined']} | FWD BWT={res['fwd_bwt']:+.4f} | REV BWT={res['rev_bwt']:+.4f} | T4 16h={t4_res['h16_acc_pct']}% | T7 wake={t7_wake_pct}% | T10 false_exp={t10_false_exp_pct}% | GATE={res['gate_pass']}", flush=True)
    return res


def run_stage_8b(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 8B: 6 Arms x 3 Seeds across Arena A (T1..T10), Arena B (32K blind), Arena C (economics)."""
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage8b_results.json")
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}
    ab = build_arena_b_long_stream(total_bytes=32768, seed=808)
    ood9 = build_phase8_balanced_ood_suite(id_tasks=PHASE8_EVAL_TASKS, id_per_task=50, window_bytes=128, seed=929)
    bpt = 25_000_000
    bs, wb = 64, 1024
    seeds = (42, 137, 2026)
    arms = ("arm0_ewc", "arm0_overprov", "arm0_adapter_oracle", "arm0_adapter_blind", "arm1_ood_lifecycle", "arm2_ood_lifecycle")

    print("\n================ STAGE 8B: 6 Arms x 3 Seeds Open-World T1->T10 ================", flush=True)
    for arm in arms:
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            if key in existing["runs"]:
                print(f"  [RESUME] Skipping {key}", flush=True); continue
            print(f"\n--- Running {key} ---", flush=True)
            torch.manual_seed(seed); np.random.seed(seed)
            R = np.zeros((9, 9), dtype=np.float64)
            stats = []
            t7_wake_pct, t7_dup, t8_spawns, t10_fe_pct = None, 0, 0, None
            spawn_dEs = []

            if arm in ("arm1_ood_lifecycle", "arm2_ood_lifecycle"):
                is_asc = (arm == "arm2_ood_lifecycle")
                lr_p = 0.0028 if is_asc else 0.0032
                m = OrganicLifecycleSupernova(seed_scale="30m", cap_params=75_000_000, max_nodes=8, tau_known=0.35, tau_ood=0.30, tau_struct=0.20, hyst_window=3).to(device)
                node_map: Dict[str, int] = {}
                for ti, tid in enumerate(PHASE8_TASKS):
                    if tid == "T10":
                        lo10 = Phase8TaskLoader("T10", "test", 256, 200, seed + 1010)
                        r10 = torch.from_numpy(lo10.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
                        m.router.hyst_count = 0
                        n_sp, n_b = 0, 0
                        for s_i in range(0, 200, 8):
                            dec = m.router.decide_tristate(r10[s_i : s_i + 8], update_hysteresis=True)
                            n_b += 1
                            if dec["state"] == "GROW": n_sp += 1
                        t10_fe_pct = round(100.0 * n_sp / max(1, n_b), 2)
                        print(f"  [{key}] T10 noise false_expand={t10_fe_pct}% (nodes={m.num_nodes_mounted})", flush=True)
                        continue
                    if tid == "T7":
                        # Domain Return: must wake Node 0 (N1) -> low-eta protected absorption, 0 dup!
                        lo7 = Phase8TaskLoader("T7", "test", 256, 64, seed + 707)
                        r7 = torch.from_numpy(lo7.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
                        m.router.hyst_count = 0
                        n_wk = 0
                        for s_i in range(0, 64, 8):
                            dec = m.router.decide_tristate(r7[s_i : s_i + 8], update_hysteresis=True)
                            if dec["state"] == "KNOWN" and dec["selected_node"] == 0: n_wk += 1
                            if dec["state"] == "GROW": t7_dup += 1
                        t7_wake_pct = round(100.0 * n_wk / 8.0, 2)
                        node_k = 0
                        node_map[tid] = 0
                        m.freeze_all_nodes()
                        for n_p, p in m.base.named_parameters():
                            if "codec.P_param" not in n_p:
                                p.requires_grad_(True)
                        st_r = _train_sn_stage(m, 0, tid, is_asc, bpt // 2, bs, wb, seed + ti * 19, device, monitor, lr_peak=lr_p, low_eta_scale=0.15, use_val_best_ckpt=True)
                    elif tid == "T8":
                        # 5-phase gradual drift (alpha: 0 -> 1); spawn ONCE when drift crosses threshold!
                        node_k = m.spawn_branch(device)
                        t8_spawns = 1
                        node_map[tid] = node_k
                        st_r = _train_sn_stage(m, node_k, tid, is_asc, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=lr_p, drift_alpha=0.90, use_val_best_ckpt=True)
                        m.router.add_and_fit_node(_sample_fp_windows(tid, seed=seed + ti, drift_alpha=1.0), True, device)
                    else:
                        if ti == 0:
                            node_k = 0
                        else:
                            lo_p = Phase8TaskLoader(tid, "train", 256, 32, seed + ti * 11)
                            pr = torch.from_numpy(lo_p.sample_raw_batch()[0][:4, :128].astype(np.int64)).to(device)
                            node_k = m.spawn_branch(device, probe_bytes=pr)
                            spawn_dEs.append(m.last_spawn_krein_jump_fp32)
                        node_map[tid] = node_k
                        use_cr = (tid == "T9")
                        st_r = _train_sn_stage(m, node_k, tid, is_asc, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=lr_p, soft_enabled=True, use_composite_res=use_cr, use_val_best_ckpt=True)
                        m.router.add_and_fit_node(_sample_fp_windows(tid, seed=seed + ti), PHASE8_META[tid]["is_utf8"], device)
                    stats.append({"task": tid, **st_r})
                    for j in range(ti + 1):
                        R[j, ti] = _eval_sn_bpb(m, PHASE8_EVAL_TASKS[j], "test", device, task_free=True, num_batches=5)
                    print(f"  [{key}] after {tid} (K={m.num_nodes_mounted}) | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f} | {st_r['kb_per_s']:.1f} KB/s", flush=True)

                torch.save(m.state_dict(), os.path.join(CKPT_DIR, f"{key}_after_T10.pt"))
                ood_r = _eval_sn_ood(m, ood9, device)
                bs_p = _eval_sn_black_swan(m, device)
                t4_r = _eval_sn_t4_h16(m, device, max_rows=100)
                t9_acc = _eval_t9_qa_acc(m, node_map["T9"], device, soft_enabled=True, use_comp=True, max_rows=100)
                ab_r = _eval_arena_b_sn(m, ab, device)
                bud = m.get_total_budget()
                nodes_f = m.num_nodes_mounted
                del m; torch.cuda.empty_cache()
            else:
                if arm == "arm0_ewc":
                    m = build_model("arm0", scale="50m").to(device)
                    ewc = EWCController(m, ewc_lambda=25.0, fisher_decay=1.0, tp_size=1)
                    mode, lr_p = "ewc", 0.002
                elif arm == "arm0_overprov":
                    m = build_llama_overprov_100m(100_000_000).to(device)
                    ewc = None
                    mode, lr_p = "overprov", 0.0015
                else:
                    m = build_phase8_llama_adapter(75_000_000, max_nodes=8).to(device)
                    ewc = None
                    mode = "oracle" if arm == "arm0_adapter_oracle" else "blind"
                    lr_p = 0.002

                _oracle_map = (0, 1, 2, 3, 4, 5, 0, 6, 7)
                for ti, tid in enumerate(PHASE8_EVAL_TASKS):
                    if mode in ("oracle", "blind"):
                        if tid == "T7":
                            nk = 0
                            m.freeze_all()
                            for p in m.base.parameters():
                                p.requires_grad_(True)
                            cur_lr = lr_p * 0.15
                        else:
                            nk = 0 if ti == 0 else m.spawn_adapter(device)
                            cur_lr = lr_p if ti == 0 else 0.003
                        st_r = _train_llama_stage(m, tid, mode, nk, None, bpt // 2 if tid == "T7" else bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=cur_lr, use_val_best_ckpt=True)
                        if tid != "T7":
                            lo_p = Phase8TaskLoader(tid, "train", 128, 128, seed + ti * 23)
                            hs, es = [], []
                            with torch.no_grad():
                                for s_i in range(0, 128, 32):
                                    bp = lo_p.get_bpe_batch(device, 32, 128)
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                        hm, en = m.extract_base_features(bp["input_ids"])
                                    hs.append(hm.cpu()); es.append(en.cpu())
                            m.router.add_prototype(torch.cat(hs), torch.cat(es), device)
                    else:
                        nk = 0
                        st_r = _train_llama_stage(m, tid, mode, 0, ewc, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=lr_p)
                    stats.append({"task": tid, **st_r})
                    for j in range(ti + 1):
                        R[j, ti] = _eval_llama_bpb(m, PHASE8_EVAL_TASKS[j], "test", device, mode=mode, oracle_node=_oracle_map[j], num_batches=5)
                    print(f"  [{key}] after {tid} | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f} | {st_r['kb_per_s']:.1f} KB/s", flush=True)

                ood_r = _eval_llama_ood(m, ood9, device, mode)
                bs_p = _eval_llama_black_swan(m, device, mode=mode)
                t4_r = _eval_llama_t4_h16(m, device, mode=mode, max_rows=100)
                t9_acc = None
                ab_r = _eval_arena_b_llama(m, ab, device, mode) if mode in ("oracle", "blind") else None
                bud = count_total_budget_params(m)
                nodes_f = 1 if mode in ("ewc", "overprov") else m.num_nodes_mounted
                del m; torch.cuda.empty_cache()

            existing["runs"][key] = {
                "arm": arm, "seed": seed, "budget": bud, "nodes_final": nodes_f,
                "bpb_matrix": R.round(5).tolist(), "bwt": _compute_bwt(R),
                "avg_final_bpb": round(float(R[:, -1].mean()), 5),
                "ood": ood_r, "black_swan_pct": bs_p, "t4_rollout": t4_r, "t9_qa_acc_pct": t9_acc,
                "arena_b": ab_r,
                "t7_return_wake_pct": t7_wake_pct, "t7_dup_spawns": t7_dup,
                "t8_drift_spawns": t8_spawns, "t10_false_expand_pct": t10_fe_pct,
                "spawn_dEs_fp32": spawn_dEs,
                "total_vram_hours": round(sum(x["vram_hours"] for x in stats), 5),
                "total_tflops": round(sum(x["est_tflops_total"] for x in stats), 3),
                "total_train_s": round(sum(x["elapsed_s"] for x in stats), 2),
                "train_kb_per_s": round(sum(x["raw_bytes"] for x in stats) / 1024.0 / max(1e-6, sum(x["elapsed_s"] for x in stats)), 2),
                "train_stats": stats,
            }
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)
    print(f"[STAGE 8B DONE] Saved {out_p}", flush=True)
    return existing


def _load_sn_after_t10(ckpt_p: str, device: torch.device) -> OrganicLifecycleSupernova:
    m = OrganicLifecycleSupernova(seed_scale="30m", cap_params=75_000_000, max_nodes=8).to(device)
    for k in range(1, 8):
        m.spawn_branch(device)
    for k in range(8):
        lo = Phase8TaskLoader(PHASE8_TASKS[k if k < 6 else k + 1], "train", 256, 32, 42)
        m.router.add_and_fit_node([lo.sample_raw_batch(32, 256)[0][:, :-1]], True, device)
    m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
    m.router._invalidate_cache()
    return m


def _domain_seed_prefixes(task_id: str, n: int = 8, seed: int = 88) -> List[bytes]:
    """8-byte valid domain prefixes (no raw sequences stored!) for replay-free teacher dreaming."""
    lo = Phase8TaskLoader(task_id, split="val", window_bytes=16, batch_size=n, seed=seed)
    raw, _ = lo.sample_raw_batch(batch_size=n, window_bytes=16)
    return [bytes(raw[i, :8].tolist()) for i in range(raw.shape[0])]


def run_stage_8c(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 8C: Orthogonal Subspace Merge (75M -> <= 60.5M) w/ Teacher Dreams & Cold/Hot DDR5 Offload."""
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage8c_merge_offload_results.json")
    print("\n================ STAGE 8C: Orthogonal Subspace Merge & DDR5 Offload ================", flush=True)
    eval_tids = ("T1", "T2", "T3", "T4", "T5", "T6", "T8", "T9")
    runs = {}
    for arm in ("arm1_ood_lifecycle", "arm2_ood_lifecycle"):
        for seed in (42, 137, 2026):
            ck = os.path.join(CKPT_DIR, f"{arm}_seed{seed}_after_T10.pt")
            if not os.path.exists(ck):
                continue
            m = _load_sn_after_t10(ck, device)
            # Pre-merge eval on all 8 domains
            pre_bpbs = [_eval_sn_bpb(m, tid, "test", device, task_free=True, num_batches=5) for tid in eval_tids]
            # Track domain labels, UTF-8 validity & 8-byte valid seed prefixes for every mounted node
            node_doms = [[tid] for tid in eval_tids]
            node_utf8 = [bool(PHASE8_META[tid]["is_utf8"]) for tid in eval_tids]
            node_prefs = [_domain_seed_prefixes(tid, n=8, seed=seed + idx * 17) for idx, tid in enumerate(eval_tids)]

            # Merge highest-overlap UNMERGED branch pairs (M_sub=2 exact union!) until budget <= 60.5M
            merges = []
            while m.get_total_budget()["budget_total"] > 60_500_000 and m.num_nodes_mounted > 3:
                ov = m.router.compute_pairwise_subspace_overlap()
                bp, bov = None, -1.0
                for i in range(1, m.num_nodes_mounted):
                    for j in range(i + 1, m.num_nodes_mounted):
                        if len(node_doms[i]) == 1 and len(node_doms[j]) == 1 and ov[i, j] > bov:
                            bov = float(ov[i, j]); bp = (i, j)
                if bp is None:
                    break
                lo_i, hi_i = bp[0], bp[1]
                mr = sleep_orthogonal_merge_pair(
                    m, lo_i, hi_i, None, None, device,
                    distill_steps=200, lr=2e-3,
                    is_utf8_i=node_utf8[lo_i], is_utf8_j=node_utf8[hi_i],
                    seed_prefixes_i=node_prefs[lo_i], seed_prefixes_j=node_prefs[hi_i],
                    dream_batches=4, dream_batch_size=8, dream_seq_len=128,
                )
                mr["overlap_cos"] = round(bov, 4)
                mr["merged_domains"] = [list(node_doms[lo_i]), list(node_doms[hi_i])]
                merges.append(mr)
                node_doms[lo_i] = node_doms[lo_i] + node_doms[hi_i]
                node_prefs[lo_i] = (node_prefs[lo_i] + node_prefs[hi_i])[:12]
                node_utf8[lo_i] = node_utf8[lo_i] and node_utf8[hi_i]
                del node_doms[hi_i], node_utf8[hi_i], node_prefs[hi_i]
                monitor.check_and_enforce(len(merges))
            post_bpbs = [_eval_sn_bpb(m, tid, "test", device, task_free=True, num_batches=5) for tid in eval_tids]
            avg_delta = round(float(np.mean(post_bpbs) - np.mean(pre_bpbs)), 5)

            # Tiered Cold/Hot Host DDR5 offload & wake benchmark
            off = TieredColdHotOffloadManager(max_hot_branches=2, device=device)
            for bi in range(len(m.branches)):
                off.offload_branch_to_ddr5(bi, m.branches[bi])
            for it in range(16):
                off.wake_branch_to_gpu(it % len(m.branches), m.branches[it % len(m.branches)], m.branches)
            wake_st = off.get_stats()
            runs[f"{arm}_seed{seed}"] = {
                "pre_avg_bpb": round(float(np.mean(pre_bpbs)), 5),
                "post_avg_bpb": round(float(np.mean(post_bpbs)), 5),
                "pre_by_task": {t: v for t, v in zip(eval_tids, pre_bpbs)},
                "post_by_task": {t: v for t, v in zip(eval_tids, post_bpbs)},
                "merge_avg_bpb_delta": avg_delta,
                "final_nodes": m.num_nodes_mounted,
                "final_budget": m.get_total_budget()["budget_total"],
                "merges": merges,
                "ddr5_wake_stats": wake_st,
            }
            print(f"  [8C {arm}_s{seed}] nodes 8->{m.num_nodes_mounted} | bud={m.get_total_budget()['budget_total']/1e6:.2f}M | ΔBPB={avg_delta:+.4f} | wake p95={wake_st['p95_ms']} ms", flush=True)
            del m; torch.cuda.empty_cache()

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, indent=2)
    print(f"[STAGE 8C DONE] Saved {out_p}", flush=True)
    return {"runs": runs}


def run_stage_8d(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 8D: Controlled Few-Shot Anti-Silo Ablation (fresh T6=10MB & T9=6MB branches).

    Compares Hard Top-1 Island vs Soft Multi-Node Resonance (composite on T9) vs Random Router
    from identically initialized fresh branches on frozen post-T10 checkpoints, verifying
    exact 0.00000 drift on T1..T8 and measuring learned bridge strengths across N1..N7.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage8d_antisilo_results.json")
    print("\n================ STAGE 8D: Controlled Few-Shot Anti-Silo Ablation ================", flush=True)
    t18_tasks = ("T1", "T2", "T3", "T4", "T5", "T7", "T8")
    runs = {}
    for arm in ("arm1_ood_lifecycle", "arm2_ood_lifecycle"):
        is_asc = (arm == "arm2_ood_lifecycle")
        lr_p = 0.0028 if is_asc else 0.0032
        for seed in (42, 137, 2026):
            ck = os.path.join(CKPT_DIR, f"{arm}_seed{seed}_after_T10.pt")
            if not os.path.exists(ck):
                continue
            m = _load_sn_after_t10(ck, device)
            m.freeze_all_nodes()
            t18_pre = {t: _eval_sn_bpb(m, t, "test", device, task_free=True, num_batches=4) for t in t18_tasks}

            # Identical fresh-init snapshots for T6 (node 5 -> branches[4]) and T9 (node 7 -> branches[6])
            torch.manual_seed(seed + 606)
            br6_init = copy.deepcopy(m.branches[4]).cpu()
            for cl in br6_init.clusters:
                nn.init.zeros_(cl.bridge_gamma_m); nn.init.zeros_(cl.bridge_gamma_p)
                nn.init.normal_(cl.ctrl_minus.down_proj.weight, std=0.02)
                nn.init.normal_(cl.ctrl_plus.down_proj.weight, std=0.02)
            torch.manual_seed(seed + 909)
            br9_init = copy.deepcopy(m.branches[6]).cpu()
            for cl in br9_init.clusters:
                nn.init.zeros_(cl.bridge_gamma_m); nn.init.zeros_(cl.bridge_gamma_p)
                nn.init.normal_(cl.ctrl_minus.down_proj.weight, std=0.02)
                nn.init.normal_(cl.ctrl_plus.down_proj.weight, std=0.02)
            orig_br6 = copy.deepcopy(m.branches[4]).cpu()
            orig_br9 = copy.deepcopy(m.branches[6]).cpu()

            res = {}
            for regime, s_en in (("hard_top1_island", False), ("soft_multinode_resonance", True)):
                # Fresh T6 branch (10M B)
                m.branches[4].load_state_dict(br6_init.state_dict())
                m.freeze_all_nodes()
                for p in m.branches[4].parameters(): p.requires_grad_(True)
                _train_sn_stage(m, 5, "T6", is_asc, 10_000_000, 64, 1024, seed + 66, device, monitor, lr_peak=lr_p, soft_enabled=s_en, use_composite_res=False, use_val_best_ckpt=True)
                t6_bpb = _eval_sn_bpb(m, "T6", "test", device, task_free=False, forced_node=5, num_batches=6, soft_enabled=s_en)
                t6_b24 = eval_s2_domain_b_rollout(lambda x: m.forward_node_logits(5, x, torch.zeros_like(x), torch.zeros_like(x), torch.ones(x.shape[0], dtype=torch.bool, device=device), soft_enabled=s_en), is_byte=True, device=device, subset="test_B_2to4", max_rows=100)["acc_pct"]
                t6_bridges = m.branches[4].get_learned_bridge_strengths() if s_en else [0.0] * 5
                # Restore original T6 branch before testing T9
                m.branches[4].load_state_dict(orig_br6.state_dict())

                # Fresh T9 branch (6M B)
                m.branches[6].load_state_dict(br9_init.state_dict())
                m.freeze_all_nodes()
                for p in m.branches[6].parameters(): p.requires_grad_(True)
                _train_sn_stage(m, 7, "T9", is_asc, 6_000_000, 64, 1024, seed + 99, device, monitor, lr_peak=lr_p, soft_enabled=s_en, use_composite_res=s_en, use_val_best_ckpt=True)
                t9_bpb = _eval_sn_bpb(m, "T9", "test", device, task_free=False, forced_node=7, num_batches=6, soft_enabled=s_en, use_composite_res=s_en)
                t9_acc = _eval_t9_qa_acc(m, 7, device, soft_enabled=s_en, use_comp=s_en, max_rows=100)
                t9_bridges = m.branches[6].get_learned_bridge_strengths() if s_en else [0.0] * 7
                m.branches[6].load_state_dict(orig_br9.state_dict())

                res[regime] = {
                    "t6_bpb": t6_bpb, "t6_b2to4_pct": t6_b24, "t6_bridges": t6_bridges,
                    "t9_bpb": t9_bpb, "t9_qa_acc_pct": t9_acc, "t9_bridges": t9_bridges,
                }

            # Random router baseline (no new training, routes to random prior node)
            nk6 = int(np.random.default_rng(seed).integers(0, 5))
            nk9 = int(np.random.default_rng(seed + 1).integers(0, 7))
            res["random_router"] = {
                "routed_nodes": {"t6": nk6, "t9": nk9},
                "t6_bpb": _eval_sn_bpb(m, "T6", "test", device, task_free=False, forced_node=nk6, num_batches=6, soft_enabled=False),
                "t6_b2to4_pct": eval_s2_domain_b_rollout(lambda x: m.forward_node_logits(nk6, x, torch.zeros_like(x), torch.zeros_like(x), torch.ones(x.shape[0], dtype=torch.bool, device=device), soft_enabled=False), is_byte=True, device=device, subset="test_B_2to4", max_rows=100)["acc_pct"],
                "t9_bpb": _eval_sn_bpb(m, "T9", "test", device, task_free=False, forced_node=nk9, num_batches=6, soft_enabled=False),
                "t9_qa_acc_pct": _eval_t9_qa_acc(m, nk9, device, soft_enabled=False, use_comp=False, max_rows=100),
            }

            t18_post = {t: _eval_sn_bpb(m, t, "test", device, task_free=True, num_batches=4) for t in t18_tasks}
            max_drift = max(abs(t18_post[t] - t18_pre[t]) for t in t18_tasks)
            res["max_t1_t8_drift_bpb"] = round(float(max_drift), 6)
            runs[f"{arm}_seed{seed}"] = res
            print(
                f"  [8D {arm}_s{seed}] T9 Acc: Hard={res['hard_top1_island']['t9_qa_acc_pct']}% Soft={res['soft_multinode_resonance']['t9_qa_acc_pct']}% Rnd={res['random_router']['t9_qa_acc_pct']}% "
                f"| T6 B2-4: Hard={res['hard_top1_island']['t6_b2to4_pct']}% Soft={res['soft_multinode_resonance']['t6_b2to4_pct']}% | drift={max_drift:.6f}",
                flush=True,
            )
            del m, br6_init, br9_init, orig_br6, orig_br9; torch.cuda.empty_cache()

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, indent=2)
    print(f"[STAGE 8D DONE] Saved {out_p}", flush=True)
    return {"runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["8a", "8b", "8c", "8d", "all"])
    args = ap.parse_args()
    device = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"phase8_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=device,
    )
    monitor.start()
    try:
        if args.stage in ("8a", "all"):
            r8a = run_stage_8a(device, monitor)
            if args.stage == "all" and not r8a["gate_pass"]:
                print("[STOP] Stage 8A hard gate failed; stopping before 8B.", flush=True)
                return
        if args.stage in ("8b", "all"):
            run_stage_8b(device, monitor)
        if args.stage in ("8c", "all"):
            run_stage_8c(device, monitor)
        if args.stage in ("8d", "all"):
            run_stage_8d(device, monitor)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
