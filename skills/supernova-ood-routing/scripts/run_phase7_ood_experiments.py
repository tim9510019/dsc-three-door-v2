"""Phase 7 Unified Single-GPU TP=1 Experiment Driver (Stages 7A, 7B, 7C).

Runs strictly on CUDA_VISIBLE_DEVICES=0 (TP=1, GPU 1 completely idle!) with active
NVML thermal monitoring (<90°C: warn=78, pause=83, resume=74, abort=88).

Usage:
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7a
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7b
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-ood-routing/scripts/run_phase7_ood_experiments.py --stage 7c
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_CL = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-continual-learning", "scripts"))
_ZT = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-zero-tail-symmetry", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _CL, _ZT):
    if p not in sys.path:
        sys.path.insert(0, p)

from cl_engines import EWCController
from ood_routing_engines import (
    LlamaAdaptiveAdapterModel,
    OODAdaptiveSupernova,
    SuperBatchOODAscentTrainer,
    count_total_budget_params,
)
from phase7_task_streams import (
    PHASE7_META,
    PHASE7_TASKS,
    Phase7TaskLoader,
    build_balanced_ood_suite,
    build_scenario_b_interleaved_stream,
    build_scenario_c_traps,
    build_stage7c_composites,
    compute_utf8_states_from_ids,
    eval_s2_domain_b_rollout,
    infer_utf8_validity_flag,
)
from run_s1_s2_s4_benchmark import _hop_half_life, _load_jsonl, _roc_auc
from supernova_models import build_model
from thermal_monitor import DualGPUThermalMonitor

OUT_DIR = "results/supernova/phase7_ood"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = "results/supernova/thermal_log_phase7_ood.jsonl"


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int, min_ratio: float = 0.08) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _make_sn_bptt_opt(model: OODAdaptiveSupernova, active_node: int, lr: float):
    if active_node == 0:
        main_p = [p for n, p in model.base.named_parameters() if p.requires_grad and "logit_scale" not in n]
        sc_p = [p for n, p in model.base.named_parameters() if p.requires_grad and "logit_scale" in n]
        pgs = [{"params": main_p, "lr": lr, "weight_decay": 1e-2}]
        if sc_p:
            pgs.append({"params": sc_p, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0})
        return torch.optim.AdamW(pgs, betas=(0.9, 0.95), fused=torch.cuda.is_available())
    br = model.branches[active_node - 1]
    main_p = [p for n, p in br.named_parameters() if p.requires_grad and "logit_scale" not in n and "bridge_gamma" not in n]
    sc_p = [p for n, p in br.named_parameters() if p.requires_grad and "logit_scale" in n]
    bg_p = [p for n, p in br.named_parameters() if p.requires_grad and "bridge_gamma" in n]
    pgs = [{"params": main_p, "lr": lr, "weight_decay": 1e-2}]
    if sc_p:
        pgs.append({"params": sc_p, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0})
    if bg_p:
        pgs.append({"params": bg_p, "lr": min(0.02, lr * 3.0), "weight_decay": 0.0})
    return torch.optim.AdamW(pgs, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def _sample_fp_calibration_windows(loader: Phase7TaskLoader, seed: int = 101) -> List[np.ndarray]:
    """Multi-scale (128B & 256B & 512B) train-only windows for zero scale-mismatch fingerprints."""
    out = []
    for wb, nb in ((128, 192), (256, 128), (512, 64)):
        lo_c = Phase7TaskLoader(loader.task_id, split="train", window_bytes=wb, batch_size=nb, seed=seed + wb)
        raw, _ = lo_c.sample_raw_batch(batch_size=nb, window_bytes=wb)
        out.append(raw[:, :-1].copy())
    return out


def _collect_llama_proto_features(model: LlamaAdaptiveAdapterModel, task_id: str, device: torch.device, seed: int = 101) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-scale (128B & 256B) train-only features for fair LlamaBlindOODRouter."""
    hs, es = [], []
    with torch.no_grad():
        for wb, nb in ((128, 160), (256, 96)):
            lo = Phase7TaskLoader(task_id, split="train", window_bytes=wb, batch_size=nb, seed=seed + wb)
            for s_i in range(0, nb, 32):
                b = lo.get_bpe_batch(device, batch_size=min(32, nb - s_i), window_bytes=wb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_m, ent = model.extract_base_features(b["input_ids"])
                hs.append(h_m.cpu())
                es.append(ent.cpu())
    return torch.cat(hs, dim=0), torch.cat(es, dim=0)


def _train_sn_task(
    model: OODAdaptiveSupernova,
    active_node: int,
    task_id: str,
    arm: str,
    bytes_per_task: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    lr_peak: float,
    soft_enabled: bool = True,
    ckpt_interval: int = 3,
) -> dict:
    """Train active node on task_id for bytes_per_task raw bytes (strictly zero replay!)."""
    lo = Phase7TaskLoader(task_id, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    steps = max(1, bytes_per_task // (batch_size * window_bytes))
    warmup = max(2, int(steps * 0.08))
    is_ascent = (arm == "arm2_ood_expand")
    model.train()
    cut_all = True
    t0 = time.perf_counter()
    losses = []

    if is_ascent:
        eng = SuperBatchOODAscentTrainer(
            model, active_node=active_node, lr=lr_peak, ckpt_interval=ckpt_interval,
            chunk_decode_bytes=4096, use_amp=True, soft_enabled=soft_enabled,
        )
        for st in range(steps):
            lr_now = _cosine_lr(st, steps, lr_peak, warmup)
            eng.set_lr(lr_now)
            b = lo.get_byte_batch(device)
            res = eng.step(
                b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"],
                b["is_utf8_text"], verify_cut=(st == 0 or st == steps - 1),
            )
            cut_all = cut_all and res.get("autograd_cut_verified", True)
            losses.append(res["loss"])
            if (st + 1) % 10 == 0:
                monitor.check_and_enforce(st)
    else:
        opt = _make_sn_bptt_opt(model, active_node, lr_peak)
        for st in range(steps):
            lr_now = _cosine_lr(st, steps, lr_peak, warmup)
            opt.param_groups[0]["lr"] = lr_now
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, lr_peak * 40.0)
            if len(opt.param_groups) > 2:
                opt.param_groups[2]["lr"] = min(0.02, lr_peak * 3.0)
            b = lo.get_byte_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.forward_node_logits(
                    active_node, b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"],
                    is_utf8_text=b["is_utf8_text"], apply_utf8_mask=True, soft_enabled=soft_enabled,
                )
                loss = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
            loss.backward()
            params = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
            if (st + 1) % 10 == 0:
                monitor.check_and_enforce(st)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    raw_b = steps * batch_size * window_bytes
    return {
        "steps": steps,
        "raw_bytes": raw_b,
        "elapsed_s": round(dt, 2),
        "kb_per_s": round(raw_b / 1024.0 / max(1e-6, dt), 2),
        "final_loss": round(float(np.mean(losses[-min(10, len(losses)):])), 5),
        "autograd_cut_verified": bool(cut_all),
    }


def _train_llama_adapter_task(
    model: LlamaAdaptiveAdapterModel,
    active_node: int,
    task_id: str,
    bytes_per_task: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    lr_peak: float,
) -> dict:
    lo = Phase7TaskLoader(task_id, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    steps = max(1, bytes_per_task // (batch_size * window_bytes))
    warmup = max(2, int(steps * 0.08))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_peak, betas=(0.9, 0.95), weight_decay=1e-2, fused=torch.cuda.is_available())
    model.train()
    t0 = time.perf_counter()
    losses = []
    for st in range(steps):
        lr_now = _cosine_lr(st, steps, lr_peak, warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = lo.get_bpe_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_loss_node(active_node, b["input_ids"], b["targets"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
        if (st + 1) % 10 == 0:
            monitor.check_and_enforce(st)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    raw_b = steps * batch_size * window_bytes
    return {
        "steps": steps, "raw_bytes": raw_b, "elapsed_s": round(dt, 2),
        "kb_per_s": round(raw_b / 1024.0 / max(1e-6, dt), 2),
        "final_loss": round(float(np.mean(losses[-min(10, len(losses)):])), 5),
    }


def _train_llama_ewc_task(
    model,
    ewc: EWCController,
    task_id: str,
    bytes_per_task: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    lr_peak: float,
) -> dict:
    lo = Phase7TaskLoader(task_id, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    steps = max(1, bytes_per_task // (batch_size * window_bytes))
    warmup = max(2, int(steps * 0.08))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_peak, betas=(0.9, 0.95), weight_decay=1e-2, fused=torch.cuda.is_available())
    model.train()
    t0 = time.perf_counter()
    losses = []
    for st in range(steps):
        lr_now = _cosine_lr(st, steps, lr_peak, warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = lo.get_bpe_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.compute_loss(b["input_ids"], b["targets"])
        loss.backward()
        ewc.apply_grad_penalty()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
        if (st + 1) % 10 == 0:
            monitor.check_and_enforce(st)
    # Consolidate Fisher on current task (Phase7TaskLoader wrapper)
    class _Shim:
        def get_bpe_batch(self, dev, batch_size=32):
            return lo.get_bpe_batch(dev, batch_size=batch_size)
    ewc.consolidate(_Shim(), device, n_batches=24, batch_size=32, use_amp=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    raw_b = steps * batch_size * window_bytes
    return {
        "steps": steps, "raw_bytes": raw_b, "elapsed_s": round(dt, 2),
        "kb_per_s": round(raw_b / 1024.0 / max(1e-6, dt), 2),
        "final_loss": round(float(np.mean(losses[-min(10, len(losses)):])), 5),
    }


@torch.no_grad()
def _eval_sn_task_bpb(model: OODAdaptiveSupernova, task_id: str, split: str, device: torch.device, task_free: bool = True, num_batches: int = 8, batch_size: int = 32, window_bytes: int = 1024, seed: int = 2026, soft_enabled: Optional[bool] = None, forced_node: Optional[int] = None, t6_subset: Optional[str] = None) -> float:
    was_train = model.training
    model.eval()
    lo = Phase7TaskLoader(task_id, split=split, window_bytes=window_bytes, batch_size=batch_size, seed=seed, t6_subset=t6_subset)
    tot_nll, tot_b = 0.0, 0
    for _ in range(num_batches):
        b = lo.get_byte_batch(device)
        if task_free and forced_node is None:
            lg, _, _, _ = model.forward_task_free(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], soft_enabled=soft_enabled)
        else:
            k = forced_node if forced_node is not None else 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model.forward_node_logits(k, b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], soft_enabled=soft_enabled)
        tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100, reduction="sum").item())
        tot_b += b["raw_bytes"]
    if was_train:
        model.train()
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


@torch.no_grad()
def _eval_llama_task_bpb(model, task_id: str, split: str, device: torch.device, mode: str = "ewc", oracle_node: int = 0, num_batches: int = 8, batch_size: int = 32, window_bytes: int = 1024, seed: int = 2026) -> float:
    was_train = model.training
    model.eval()
    lo = Phase7TaskLoader(task_id, split=split, window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    tot_nll, tot_b = 0.0, 0
    for _ in range(num_batches):
        b = lo.get_bpe_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "ewc":
                ls, _ = model.compute_loss(b["input_ids"], b["targets"], reduction="sum")
                tot_nll += float(ls.item())
            elif mode == "oracle":
                ls = model.compute_loss_node(oracle_node, b["input_ids"], b["targets"], reduction="sum")
                tot_nll += float(ls.item())
            else:
                # Strict Task-Free blind routing!
                hf, ent = model.extract_base_features(b["input_ids"])
                pk, _, _ = model.router.route_segments(hf, ent)
                for k in pk.unique().tolist():
                    idx = (pk == k).nonzero(as_tuple=True)[0]
                    ls = model.compute_loss_node(int(k), b["input_ids"][idx], b["targets"][idx], reduction="sum")
                    tot_nll += float(ls.item())
        tot_b += b["raw_bytes"]
    if was_train:
        model.train()
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


@torch.no_grad()
def _eval_sn_black_swan(model: OODAdaptiveSupernova, device: torch.device, task_free: bool = True, spike_t: int = 32, spike_mult: float = 100.0) -> dict:
    model.eval()
    lo = Phase7TaskLoader("T3", split="test", window_bytes=128, batch_size=4, seed=909)
    b = lo.get_byte_batch(device, batch_size=4)
    if task_free:
        pk, _, _ = model.router.route_segments(b["input_ids"])
        node_idx = int(torch.mode(pk).values.item())
    else:
        node_idx = min(2, model.num_nodes_mounted - 1)
    xp0, xm0, _ = model.base.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
    xps, xms = xp0.clone(), xm0.clone()
    xps[:, spike_t] *= spike_mult
    xms[:, spike_t] *= spike_mult
    rope = model.base._get_rope_cos_sin(xp0.shape[1], device, xp0.dtype)
    soft_w = model.router.get_soft_prior_weights(b["input_ids"], active_k=node_idx) if (node_idx > 0 and model.soft_resonance_enabled) else None

    def _prop(xp, xm):
        if node_idx == 0:
            for blk in model.base.clusters:
                xp, xm = blk(xp, xm, rope_cos_sin=rope)
        else:
            br = model.branches[node_idx - 1]
            for l_i, blk in enumerate(br.clusters):
                cm, cp = model._get_prior_ctrls_for_layer(node_idx, l_i) if (model.soft_resonance_enabled and soft_w is not None) else (None, None)
                xp, xm = blk(xp, xm, prior_ctrls_m=cm, prior_ctrls_p=cp, soft_weights=soft_w, soft_enabled=model.soft_resonance_enabled, rope_cos_sin=rope)
        return model.base.gather_visible_wave(xp, differentiable=False).float()

    out0 = _prop(xp0, xm0)
    outs = _prop(xps, xms)
    base_n = float(out0[:, spike_t].norm(dim=-1).mean().item())
    spk_n = float(outs[:, spike_t].norm(dim=-1).mean().item())
    ratio = spk_n / max(1e-8, base_n)
    return {
        "routed_node": node_idx,
        "output_amplitude_ratio": round(ratio, 3),
        "amplitude_retention_pct": round(min(100.0, ratio / spike_mult * 100.0), 2),
    }


@torch.no_grad()
def _eval_llama_black_swan(model, device: torch.device, mode: str = "ewc", spike_t: int = 32, spike_mult: float = 100.0) -> dict:
    model.eval()
    lo = Phase7TaskLoader("T3", split="test", window_bytes=128, batch_size=4, seed=909)
    b = lo.get_bpe_batch(device, batch_size=4)
    base_m = model if mode == "ewc" else model.base
    h0 = base_m.tok_emb(b["input_ids"])
    st = min(spike_t, h0.shape[1] - 1)
    hs = h0.clone(); hs[:, st] *= spike_mult
    if mode == "ewc":
        out0 = model.forward_hidden(h0).float()
        outs = model.forward_hidden(hs).float()
    else:
        node_idx = 2 if mode == "oracle" else int(torch.mode(model.router.route_segments(*model.extract_base_features(b["input_ids"]))[0]).values.item())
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
            hf = base_m.norm_f(h)
            return hf * (1.0 + ad.norm_scale.to(hf.dtype)) if ad is not None else hf
        out0, outs = _prop(h0).float(), _prop(hs).float()
    ratio = float(outs[:, st].norm(dim=-1).mean().item()) / max(1e-8, float(out0[:, st].norm(dim=-1).mean().item()))
    return {"output_amplitude_ratio": round(ratio, 3), "amplitude_retention_pct": round(min(100.0, ratio / spike_mult * 100.0), 2)}


@torch.no_grad()
def _eval_sn_ood_auroc(model: OODAdaptiveSupernova, ood_suite: dict, device: torch.device, use_phase_router: bool = True) -> dict:
    """Balanced OOD AUROC: 300 ID (T1..T6) vs 300 True OOD (foreign + unknown-op + noise)."""
    model.eval()
    yt, ys_tot, ys_phase, ys_margin = [], [], [], []
    # For breakdown by OOD source
    by_src: Dict[str, List[float]] = {}
    for it in ood_suite["items"]:
        arr = it["bytes"]
        x = torch.from_numpy(arr.astype(np.int64)).unsqueeze(0).to(device)
        fl = infer_utf8_validity_flag(x)
        si = compute_utf8_states_from_ids(x, fl)
        if use_phase_router and len(model.router.fingerprints) > 0:
            pk, max_m, _ = model.router.route_segments(x)
            _, coh = model.router.score_all_nodes(x)
            c_val = float(coh[0].item())
            # Continuous smooth OOD score: NEVER hard-stamp 1.5 on ID samples!
            p_ood = (1.0 - float(max_m[0].item())) + 15.0 * max(0.0, model.router.tau_coh - c_val)
            node_k = int(pk[0].item())
        else:
            p_ood = 0.0
            node_k = 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, rr = model.forward_node_logits(node_k, x, utf8_s_in=si, utf8_s_target=si, is_utf8_text=fl, apply_utf8_mask=True, return_raw_res=True)
        t2 = torch.topk(rr.float(), k=2, dim=-1).values
        m_out = float((t2[..., 0] - t2[..., 1]).mean().item())
        m_ood = -m_out
        if use_phase_router and len(model.router.fingerprints) > 0:
            comb = p_ood + 0.25 * m_ood
        else:
            comb = m_ood
        yt.append(int(it["is_ood"]))
        ys_tot.append(comb)
        ys_phase.append(p_ood)
        ys_margin.append(m_ood)
        by_src.setdefault(it["source"], []).append(comb)

    auroc_comb = round(_roc_auc(yt, ys_tot), 4)
    auroc_ph = round(_roc_auc(yt, ys_phase), 4) if use_phase_router else None
    auroc_mg = round(_roc_auc(yt, ys_margin), 4)
    src_auroc = {}
    id_scores = [s for y, s in zip(yt, ys_tot) if y == 0]
    for src, scs in by_src.items():
        if src in ("foreign_script", "s1_unanswerable", "white_noise"):
            src_auroc[src] = round(_roc_auc([0] * len(id_scores) + [1] * len(scs), id_scores + scs), 4)
    return {"ood_auroc_combined": auroc_comb, "ood_auroc_phase_only": auroc_ph, "ood_auroc_margin_only": auroc_mg, "by_source": src_auroc}


@torch.no_grad()
def _eval_llama_ood_auroc(model, ood_suite: dict, device: torch.device, mode: str = "ewc") -> dict:
    from tokenizers import Tokenizer
    model.eval()
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    lo3 = Phase7TaskLoader("T3", split="test", window_bytes=128, batch_size=1, seed=1)
    yt, ys = [], []
    for it in ood_suite["items"]:
        arr = it["bytes"]
        is_u = bool(infer_utf8_validity_flag(torch.from_numpy(arr.astype(np.int64)).unsqueeze(0))[0].item())
        if is_u:
            ids = tok.encode(bytes(arr.tolist()).decode("utf-8", errors="replace")).ids
        else:
            ids = lo3.raw_byte_to_bpe_id[arr].tolist()
        if len(ids) < 2:
            ids = [0, 0]
        x = torch.tensor([ids[:256]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "ewc":
                lg = model(x).float()
                p = F.softmax(lg, dim=-1)
                ent = float(-(p * p.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
                sc = ent
            else:
                hf, ent_t = model.extract_base_features(x)
                sc_all = model.router.score_all_nodes(hf, ent_t)
                max_s = float(sc_all.max().item()) if sc_all.numel() > 0 else 0.0
                sc = (1.0 - max_s) + 0.05 * float(ent_t.item())
        yt.append(int(it["is_ood"]))
        ys.append(sc)
    return {"ood_auroc_combined": round(_roc_auc(yt, ys), 4)}


@torch.no_grad()
def _eval_t4_rollout_p7(model, is_sn: bool, device: torch.device, mode: str = "task_free", hops=(2, 4, 6, 8, 12, 16), max_per_hop: int = 100) -> dict:
    from tokenizers import Tokenizer
    zt_dir = "data/supernova_zero_tail/s1_rollout"
    model.eval()
    out = {}
    if is_sn:
        # Determine node via Task-Free routing on a T4 probe batch (zero Task-ID!)
        lo4 = Phase7TaskLoader("T4", split="test", window_bytes=128, batch_size=16, seed=404)
        pb = lo4.get_byte_batch(device, batch_size=16)
        node_k = int(torch.mode(model.router.route_segments(pb["input_ids"])[0]).values.item()) if (mode == "task_free" and len(model.router.fingerprints) > 0) else min(3, model.num_nodes_mounted - 1)
        for h in hops:
            rows = _load_jsonl(os.path.join(zt_dir, f"test_h{h}.jsonl"))[:max_per_hop]
            ok_chain = 0
            for s_i in range(0, len(rows), 50):
                ch = rows[s_i : s_i + 50]
                B = len(ch)
                cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                ok = np.ones(B, dtype=bool)
                for k in range(h):
                    if k > 0:
                        op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                        cur = torch.cat([cur, op_t], dim=1)
                    preds = []
                    for _ in range(2):
                        s0 = torch.zeros_like(cur); fl = torch.ones((B,), dtype=torch.bool, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = model.forward_node_logits(node_k, cur, utf8_s_in=s0, utf8_s_target=s0, is_utf8_text=fl, apply_utf8_mask=True)[:, -1, :128]
                        tk = lg.argmax(dim=-1)
                        preds.append(tk.cpu().numpy())
                        cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                    pm = np.stack(preds, axis=1)
                    for i, r in enumerate(ch):
                        if bytes(pm[i].tolist()).decode("ascii", errors="ignore") != r["states"][k + 1]:
                            ok[i] = False
                ok_chain += int(ok.sum())
            out[str(h)] = round(100.0 * ok_chain / max(1, len(rows)), 2)
        h50 = _hop_half_life(out)
        return {"routed_node": node_k, "acc_by_hop": out, "h16_acc_pct": out.get("16", 0.0), "h50": h50}
    else:
        tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
        node_k = 0
        if mode == "oracle":
            node_k = 3
        elif mode == "blind":
            lo4 = Phase7TaskLoader("T4", split="test", window_bytes=128, batch_size=16, seed=404)
            pb = lo4.get_bpe_batch(device, batch_size=16)
            pk, _, _ = model.router.route_segments(*model.extract_base_features(pb["input_ids"]))
            node_k = int(torch.mode(pk).values.item())
        for h in hops:
            rows = _load_jsonl(os.path.join(zt_dir, f"test_h{h}.jsonl"))[:max_per_hop]
            ok_chain = 0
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
                            lg = model(x) if mode == "ewc" else model.forward_node(node_k, x)
                        tid = int(lg[0, -1].float().argmax().item())
                        ids.append(tid)
                        gen_txt += tok.decode([tid])
                        if len([c for c in gen_txt if c.isdigit()]) >= 2:
                            break
                    if "".join(c for c in gen_txt if c.isdigit())[:2] != r["states"][k + 1]:
                        good = False
                        break
                if good:
                    ok_chain += 1
            out[str(h)] = round(100.0 * ok_chain / max(1, len(rows)), 2)
        h50 = _hop_half_life(out)
        return {"routed_node": node_k, "acc_by_hop": out, "h16_acc_pct": out.get("16", 0.0), "h50": h50}


@torch.no_grad()
def _eval_scenario_b_sn(model: OODAdaptiveSupernova, sb: dict, device: torch.device) -> dict:
    """Scenario B: 600 shuffled 128B unseen test chunks (ZERO Task-ID, ZERO hints!)."""
    model.eval()
    raw = sb["segments_raw"]  # (600, 129)
    gt = sb["gt_task_idx"]
    K = model.num_nodes_mounted
    conf = np.zeros((6, max(6, K)), dtype=int)
    preds = []
    tot_nll, tot_b = 0.0, 0
    inp_all = torch.from_numpy(raw[:, :-1].astype(np.int64)).to(device)
    tgt_all = torch.from_numpy(raw[:, 1:].astype(np.int64)).to(device)

    # Measure routing latency overhead via CUDA Events
    for _ in range(3):
        _ = model.router.score_all_nodes(inp_all[:32])
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for s_i in range(0, len(raw), 32):
        _ = model.router.route_segments(inp_all[s_i : s_i + 32])
    e1.record()
    torch.cuda.synchronize()
    t_route_ms = e0.elapsed_time(e1)

    e0.record()
    for s_i in range(0, len(raw), 32):
        xb = inp_all[s_i : s_i + 32]
        tb = tgt_all[s_i : s_i + 32]
        fl = infer_utf8_validity_flag(xb)
        si = compute_utf8_states_from_ids(xb, fl)
        # Exact zero-oracle UTF-8 FSM transition from (si[:,-1], xb[:,-1]) (NO peeking at tb!)
        s_last = si[:, -1]
        b_last = xb[:, -1]
        next_s0 = torch.where((b_last <= 191) | (b_last == 256), torch.zeros_like(s_last),
                  torch.where(b_last <= 223, torch.full_like(s_last, 1),
                  torch.where(b_last <= 239, torch.full_like(s_last, 2), torch.full_like(s_last, 3))))
        s_next_end = torch.where(s_last == 0, next_s0, s_last - 1)
        s_next_end = torch.where(fl, s_next_end, torch.zeros_like(s_next_end))
        st_full = torch.cat([si[:, 1:], s_next_end.unsqueeze(1)], dim=1)
        lg, pk, _, _ = model.forward_task_free(xb, utf8_s_in=si, utf8_s_target=st_full)
        tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), tb.reshape(-1), ignore_index=-100, reduction="sum").item())
        tot_b += int(tb.numel())
        preds.extend(pk.cpu().tolist())
    e1.record()
    torch.cuda.synchronize()
    t_total_ms = e0.elapsed_time(e1)
    t_fwd_only_ms = max(1e-6, t_total_ms - t_route_ms)

    preds_arr = np.asarray(preds, dtype=np.int64)
    for g_i, p_i in zip(gt.tolist(), preds_arr.tolist()):
        if p_i < conf.shape[1]:
            conf[g_i, p_i] += 1
    acc = float((preds_arr == gt).mean() * 100.0)
    return {
        "blind_routing_acc_pct": round(acc, 2),
        "blind_stream_bpb": round(tot_nll / max(1, tot_b * math.log(2.0)), 5),
        "confusion_matrix_6x6": conf[:, :6].tolist(),
        "route_ms_total": round(t_route_ms, 3),
        "fwd_only_ms_total": round(t_fwd_only_ms, 3),
        "routing_overhead_pct": round(100.0 * t_route_ms / t_fwd_only_ms, 2),
    }


@torch.no_grad()
def _eval_scenario_b_llama(model: LlamaAdaptiveAdapterModel, sb: dict, device: torch.device, mode: str = "blind") -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    lo3 = Phase7TaskLoader("T3", split="test", window_bytes=128, batch_size=1, seed=1)
    raw = sb["segments_raw"]
    gt = sb["gt_task_idx"]
    conf = np.zeros((6, 6), dtype=int)
    preds = []
    tot_nll, tot_b = 0.0, 0
    t0 = time.perf_counter()
    for i in range(len(raw)):
        arr = raw[i]
        is_u = bool(infer_utf8_validity_flag(torch.from_numpy(arr[:-1].astype(np.int64)).unsqueeze(0))[0].item())
        ids = tok.encode(bytes(arr.tolist()).decode("utf-8", errors="replace")).ids if is_u else lo3.raw_byte_to_bpe_id[arr].tolist()
        if len(ids) < 2:
            ids = [0, 0]
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        t = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "oracle":
                pk = int(gt[i])
            else:
                hf, ent = model.extract_base_features(x)
                pk_t, _, _ = model.router.route_segments(hf, ent)
                pk = int(pk_t[0].item())
            ls = model.compute_loss_node(min(pk, model.num_nodes_mounted - 1), x, t, reduction="sum")
        tot_nll += float(ls.item())
        tot_b += raw.shape[1] - 1
        preds.append(pk)
        if pk < 6:
            conf[int(gt[i]), pk] += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    acc = float((np.asarray(preds) == gt).mean() * 100.0)
    return {
        "blind_routing_acc_pct": round(acc, 2),
        "blind_stream_bpb": round(tot_nll / max(1, tot_b * math.log(2.0)), 5),
        "confusion_matrix_6x6": conf.tolist(),
        "total_eval_ms": round(dt_ms, 2),
    }


@torch.no_grad()
def _eval_scenario_c_sn(model: OODAdaptiveSupernova, traps: dict, device: torch.device, batch_size: int = 8) -> dict:
    """Scenario C: Trap 1a/1b false-spawn check & Trap 2 white-noise active refusal (<2% gate!)."""
    model.eval()
    router = model.router
    router.hyst_count = 0

    def _run_trap(arr_np: np.ndarray, expect_node: Optional[int], is_noise: bool):
        t_all = torch.from_numpy(arr_np[:, :-1].astype(np.int64)).to(device)
        n_refuse, n_expand_trig, n_correct_route, n_batches = 0, 0, 0, 0
        for s_i in range(0, t_all.shape[0], batch_size):
            dec = router.decide_batch(t_all[s_i : s_i + batch_size], update_hysteresis=True)
            n_batches += 1
            if dec["decision"] == "REFUSE_NOISE":
                n_refuse += 1
            elif dec["decision"] == "EXPAND":
                n_expand_trig += 1
            if expect_node is not None and dec["selected_node"] == expect_node:
                n_correct_route += 1
        router.hyst_count = 0
        return {
            "n_batches": n_batches,
            "refusal_rate_pct": round(100.0 * n_refuse / max(1, n_batches), 2),
            "false_expand_trigger_pct": round(100.0 * n_expand_trig / max(1, n_batches), 2),
            "correct_route_pct": round(100.0 * n_correct_route / max(1, n_batches), 2) if expect_node is not None else None,
        }

    # Also evaluate single-segment white noise refusal rate
    t2_seg = torch.from_numpy(traps["trap2_white_noise"][:, :-1].astype(np.int64)).to(device)
    _, _, is_ref_seg = router.route_segments(t2_seg)
    seg_ref_pct = round(100.0 * float(is_ref_seg.float().mean().item()), 2)

    return {
        "trap1a_t1_perturb": _run_trap(traps["trap1a_t1_perturb"], expect_node=0, is_noise=False),
        "trap1b_t2_tail": _run_trap(traps["trap1b_t2_tail"], expect_node=1, is_noise=False),
        "trap2_white_noise": {**_run_trap(traps["trap2_white_noise"], expect_node=None, is_noise=True), "segment_refusal_pct": seg_ref_pct},
    }


def _compute_bwt(R: np.ndarray) -> float:
    K = R.shape[0]
    diffs = [R[i, K - 1] - R[i, i] for i in range(K - 1)]
    return round(float(np.mean(diffs)), 5)


def run_stage_7a(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 7A: 10M T1->T4 OOD AUROC cure ablation + tau_OOD / hysteresis calibration."""
    out_p = os.path.join(OUT_DIR, "codec_freeze_ood_ablation.json")
    os.makedirs(OUT_DIR, exist_ok=True)
    print("\n================ STAGE 7A: 10M OOD Cure Ablation & Calibration ================", flush=True)
    tasks4 = ("T1", "T2", "T3", "T4")
    bpt = 25_000_000
    bs, wb = 64, 1024
    ood_suite = build_balanced_ood_suite(tasks=tasks4, id_per_task=50, window_bytes=128, seed=919)
    traps = build_scenario_c_traps(window_bytes=256, n_trap1=120, n_trap2=200, seed=7777)

    # Checkpoint-save helper for Stage 7A
    results = json.load(open(out_p)) if os.path.exists(out_p) else {}

    def _save_7a():
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 1. phase5_mutable_codec (shared backbone, mutable P_param -> reproduces Phase 5 OOD drop!)
    if "phase5_mutable_codec" not in results:
        torch.manual_seed(42)
        m_mut = OODAdaptiveSupernova(scale="10m", freeze_codec=False, max_nodes=4).to(device)
        R_mut = np.zeros((4, 4), dtype=np.float64)
        for ti, tid in enumerate(tasks4):
            _train_sn_task(m_mut, 0, tid, "arm1_ood_expand", bpt, bs, wb, 42 + ti * 13, device, monitor, lr_peak=0.004)
            for j in range(ti + 1):
                R_mut[j, ti] = _eval_sn_task_bpb(m_mut, tasks4[j], "test", device, task_free=False, forced_node=0)
            print(f"  [7A mutable_codec] after {tid}: diag={R_mut[ti,ti]:.4f}", flush=True)
        ood_mut = _eval_sn_ood_auroc(m_mut, ood_suite, device, use_phase_router=False)
        bs_mut = _eval_sn_black_swan(m_mut, device, task_free=False)
        t4_mut = _eval_t4_rollout_p7(m_mut, True, device, mode="oracle", max_per_hop=50)
        results["phase5_mutable_codec"] = {
            "bpb_matrix": R_mut.round(5).tolist(), "bwt": _compute_bwt(R_mut),
            "avg_final_bpb": round(float(R_mut[:, -1].mean()), 5),
            "ood": ood_mut, "black_swan": bs_mut, "t4_rollout": t4_mut,
        }
        _save_7a()
        del m_mut; torch.cuda.empty_cache()
    else:
        ood_mut = results["phase5_mutable_codec"]["ood"]
        print(f"  [7A RESUME] Loaded phase5_mutable_codec OOD={ood_mut['ood_auroc_combined']}", flush=True)

    # 2. frozen_codec_shared (shared backbone, frozen P_param=I -> isolates codec freeze alone)
    if "frozen_codec_shared" not in results:
        torch.manual_seed(42)
        m_frz = OODAdaptiveSupernova(scale="10m", freeze_codec=True, max_nodes=4).to(device)
        R_frz = np.zeros((4, 4), dtype=np.float64)
        for ti, tid in enumerate(tasks4):
            _train_sn_task(m_frz, 0, tid, "arm1_ood_expand", bpt, bs, wb, 42 + ti * 13, device, monitor, lr_peak=0.004)
            for j in range(ti + 1):
                R_frz[j, ti] = _eval_sn_task_bpb(m_frz, tasks4[j], "test", device, task_free=False, forced_node=0)
            print(f"  [7A frozen_codec_shared] after {tid}: diag={R_frz[ti,ti]:.4f}", flush=True)
        ood_frz = _eval_sn_ood_auroc(m_frz, ood_suite, device, use_phase_router=False)
        bs_frz = _eval_sn_black_swan(m_frz, device, task_free=False)
        t4_frz = _eval_t4_rollout_p7(m_frz, True, device, mode="oracle", max_per_hop=50)
        results["frozen_codec_shared"] = {
            "bpb_matrix": R_frz.round(5).tolist(), "bwt": _compute_bwt(R_frz),
            "avg_final_bpb": round(float(R_frz[:, -1].mean()), 5),
            "ood": ood_frz, "black_swan": bs_frz, "t4_rollout": t4_frz,
        }
        _save_7a()
        del m_frz; torch.cuda.empty_cache()
    else:
        ood_frz = results["frozen_codec_shared"]["ood"]
        print(f"  [7A RESUME] Loaded frozen_codec_shared OOD={ood_frz['ood_auroc_combined']}", flush=True)

    # 3. frozen_codec_ood_expand (Full Phase 7 mechanism on 10M T1->T4)
    torch.manual_seed(42)
    m_p7 = OODAdaptiveSupernova(scale="10m", freeze_codec=True, max_nodes=4, tau_ood=0.35, tau_coh=0.20, hyst_window=3).to(device)
    R_p7 = np.zeros((4, 4), dtype=np.float64)
    for ti, tid in enumerate(tasks4):
        if ti == 0:
            node_k = 0
        else:
            node_k = m_p7.spawn_branch(device)
        _train_sn_task(m_p7, node_k, tid, "arm1_ood_expand", bpt, bs, wb, 42 + ti * 13, device, monitor, lr_peak=0.0045)
        lo_cal = Phase7TaskLoader(tid, split="train", window_bytes=256, batch_size=64, seed=42 + ti * 17)
        m_p7.router.add_and_fit_node(_sample_fp_calibration_windows(lo_cal, seed=42 + ti), PHASE7_META[tid]["is_utf8"], device)
        for j in range(ti + 1):
            R_p7[j, ti] = _eval_sn_task_bpb(m_p7, tasks4[j], "test", device, task_free=True)
        print(f"  [7A frozen_codec_ood_expand] after {tid} (node={node_k}): diag={R_p7[ti,ti]:.4f} | BWT={_compute_bwt(R_p7[:ti+1,:ti+1]):+.4f}", flush=True)
    ood_p7 = _eval_sn_ood_auroc(m_p7, ood_suite, device, use_phase_router=True)
    bs_p7 = _eval_sn_black_swan(m_p7, device, task_free=True)
    t4_p7 = _eval_t4_rollout_p7(m_p7, True, device, mode="task_free", max_per_hop=100)
    sb4 = build_scenario_b_interleaved_stream(tasks=tasks4, segs_per_task=100, seg_bytes=128, seed=707)
    sb4_res = _eval_scenario_b_sn(m_p7, sb4, device)

    # Sweep (tau_ood, hyst_window) & inspect Trap 2 white-noise coherence distribution
    coh_id = []
    for tid in tasks4:
        lo = Phase7TaskLoader(tid, split="test", window_bytes=256, batch_size=64, seed=303)
        xb = torch.from_numpy(lo.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
        _, c = m_p7.router.extractor(xb)
        coh_id.append(float(c.min().item()))
    noise_x = torch.from_numpy(traps["trap2_white_noise"][:, :-1].astype(np.int64)).to(device)
    _, coh_noise = m_p7.router.extractor(noise_x)
    coh_stats = {
        "min_id_coherence": round(min(coh_id), 4),
        "max_noise_coherence": round(float(coh_noise.max().item()), 4),
        "p99_noise_coherence": round(float(torch.quantile(coh_noise, 0.99).item()), 4),
        "recommended_tau_coh": round(float(max(0.16, min(0.20, 0.5 * (min(coh_id) + float(torch.quantile(coh_noise, 0.95).item()))))), 4),
    }
    print(f"  [7A Coherence Gate] min_ID={coh_stats['min_id_coherence']} | max_noise={coh_stats['max_noise_coherence']} | rec_tau_coh={coh_stats['recommended_tau_coh']}", flush=True)

    sweep = []
    for tau_o in (0.15, 0.25, 0.35, 0.45, 0.55):
        for hw in (1, 2, 3, 5):
            m_p7.router.tau_ood = tau_o
            m_p7.router.tau_coh = coh_stats["recommended_tau_coh"]
            m_p7.router.hyst_window = hw
            sc = _eval_scenario_c_sn(m_p7, traps, device)
            # Also check detection of a truly unseen domain (T5 PCM/Image!)
            lo5 = Phase7TaskLoader("T5", split="test", window_bytes=256, batch_size=64, seed=555)
            r5 = torch.from_numpy(lo5.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
            m_p7.router.hyst_count = 0
            n_exp5 = 0
            for s_i in range(0, 64, 8):
                dec5 = m_p7.router.decide_batch(r5[s_i : s_i + 8], update_hysteresis=True)
                if dec5["decision"] == "EXPAND":
                    n_exp5 += 1
            m_p7.router.hyst_count = 0
            sweep.append({
                "tau_ood": tau_o, "hyst_window": hw,
                "trap1a_false_expand_pct": sc["trap1a_t1_perturb"]["false_expand_trigger_pct"],
                "trap1b_false_expand_pct": sc["trap1b_t2_tail"]["false_expand_trigger_pct"],
                "trap2_false_expand_pct": sc["trap2_white_noise"]["false_expand_trigger_pct"],
                "trap2_seg_refusal_pct": sc["trap2_white_noise"]["segment_refusal_pct"],
                "unseen_t5_detected_expands": n_exp5,
            })

    # Pick best calibrated (tau_ood, hyst_window): 0% trap false triggers + detects unseen T5!
    good = [r for r in sweep if r["trap1a_false_expand_pct"] == 0.0 and r["trap1b_false_expand_pct"] == 0.0 and r["trap2_false_expand_pct"] < 2.0 and r["unseen_t5_detected_expands"] > 0]
    best_cfg = sorted(good, key=lambda r: (abs(r["tau_ood"] - 0.35), abs(r["hyst_window"] - 3)))[0] if good else {"tau_ood": 0.35, "hyst_window": 3}

    results["frozen_codec_ood_expand"] = {
        "bpb_matrix": R_p7.round(5).tolist(), "bwt": _compute_bwt(R_p7),
        "avg_final_bpb": round(float(R_p7[:, -1].mean()), 5),
        "ood": ood_p7, "black_swan": bs_p7, "t4_rollout": t4_p7,
        "scenario_b_4task": sb4_res,
    }
    results["coherence_stats"] = coh_stats
    results["threshold_sweep"] = sweep
    results["calibrated_config"] = {
        "tau_ood": best_cfg["tau_ood"],
        "tau_coh": coh_stats["recommended_tau_coh"],
        "hyst_window": best_cfg["hyst_window"],
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[STAGE 7A DONE] mutable OOD={ood_mut['ood_auroc_combined']} | frozen_shared OOD={ood_frz['ood_auroc_combined']} | p7_expand OOD={ood_p7['ood_auroc_combined']} | T4 16h={t4_p7['h16_acc_pct']}% | BS100x={bs_p7['amplitude_retention_pct']}% | blind4={sb4_res['blind_routing_acc_pct']}%", flush=True)
    print(f"  Calibrated config: {results['calibrated_config']}", flush=True)
    return results


def _run_one_stage7b_sn(arm: str, seed: int, cfg_cal: dict, ood_suite: dict, sb: dict, traps: dict, device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bpt = 50_000_000
    bs, wb = 64, 1024
    lr_peak = 0.003 if arm == "arm1_ood_expand" else 0.0028
    model = OODAdaptiveSupernova(
        scale="50m", freeze_codec=True, max_nodes=6,
        tau_ood=cfg_cal["tau_ood"], tau_coh=cfg_cal["tau_coh"],
        hyst_window=cfg_cal["hyst_window"], soft_resonance_enabled=True,
    ).to(device)

    R = np.zeros((6, 6), dtype=np.float64)
    train_stats = []
    spawn_dEs = []
    online_nodes_log = []
    cut_ok_all = True
    t_all0 = time.perf_counter()
    for ti, tid in enumerate(PHASE7_TASKS):
        if ti == 0:
            node_k = 0
            model.router.hyst_count = 0
        else:
            # Verify Task-Free online router triggers EXPAND on unseen heterogeneous task!
            lo_probe = Phase7TaskLoader(tid, split="train", window_bytes=256, batch_size=64, seed=seed + ti * 71)
            pr = torch.from_numpy(lo_probe.sample_raw_batch()[0][:, :-1].astype(np.int64)).to(device)
            model.router.hyst_count = 0
            triggered = False
            for s_i in range(0, 64, 8):
                dec = model.router.decide_batch(pr[s_i : s_i + 8], update_hysteresis=True)
                if dec["decision"] == "EXPAND":
                    triggered = True
                    break
            online_nodes_log.append({"task": tid, "ood_triggered_expand": triggered, "last_max_margin": round(dec["max_margin"], 4), "coherence": round(dec["coherence"], 4)})
            node_k = model.spawn_branch(device, probe_bytes=pr[:4, :128])
            spawn_dEs.append(model.last_spawn_krein_jump)

        st_res = _train_sn_task(model, node_k, tid, arm, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=lr_peak, soft_enabled=True, ckpt_interval=3)
        train_stats.append({"task": tid, **st_res})
        cut_ok_all = cut_ok_all and st_res["autograd_cut_verified"]
        lo_cal = Phase7TaskLoader(tid, split="train", window_bytes=256, batch_size=64, seed=seed + ti * 37)
        model.router.add_and_fit_node(_sample_fp_calibration_windows(lo_cal, seed=seed + ti), PHASE7_META[tid]["is_utf8"], device)

        for j in range(ti + 1):
            R[j, ti] = _eval_sn_task_bpb(model, PHASE7_TASKS[j], "test", device, task_free=True, num_batches=6, batch_size=32)

        # Save post-T5 checkpoint for Stage 7C (git-ignored!)
        if tid == "T5":
            os.makedirs(CKPT_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{arm}_seed{seed}_after_T5.pt"))

        print(f"  [{arm} s={seed}] after {tid} (K={model.num_nodes_mounted}) | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f} | {st_res['kb_per_s']:.1f} KB/s", flush=True)

    tot_s = time.perf_counter() - t_all0
    tot_b = sum(x["raw_bytes"] for x in train_stats)
    tot_tr_s = sum(x["elapsed_s"] for x in train_stats)
    budget = model.get_total_budget()
    ood_res = _eval_sn_ood_auroc(model, ood_suite, device, use_phase_router=True)
    bs_res = _eval_sn_black_swan(model, device, task_free=True)
    t4_res = _eval_t4_rollout_p7(model, True, device, mode="task_free", max_per_hop=100)
    t6_b24 = eval_s2_domain_b_rollout(
        lambda x: model.forward_node_logits(5, x, utf8_s_in=torch.zeros_like(x), utf8_s_target=torch.zeros_like(x), is_utf8_text=torch.ones(x.shape[0], dtype=torch.bool, device=device), apply_utf8_mask=True),
        is_byte=True, device=device, subset="test_B_2to4", max_rows=100,
    )
    t6_b68 = eval_s2_domain_b_rollout(
        lambda x: model.forward_node_logits(5, x, utf8_s_in=torch.zeros_like(x), utf8_s_target=torch.zeros_like(x), is_utf8_text=torch.ones(x.shape[0], dtype=torch.bool, device=device), apply_utf8_mask=True),
        is_byte=True, device=device, subset="test_B_6to8", max_rows=100,
    )
    sb_res = _eval_scenario_b_sn(model, sb, device)
    sc_res = _eval_scenario_c_sn(model, traps, device)

    # Profile 32K BS=2 VRAM on seed 42
    vram_32k = None
    if seed == 42 and arm == "arm2_ood_expand":
        model.freeze_all_nodes()
        for p in model.branches[4].parameters():
            p.requires_grad_(True)
        tr_p = SuperBatchOODAscentTrainer(model, active_node=5, lr=lr_peak, ckpt_interval=4, chunk_decode_bytes=2048, use_amp=True, soft_enabled=True)
        xw = torch.randint(32, 122, (2, 32768), device=device)
        yw = torch.randint(32, 122, (2, 32768), device=device)
        stw = torch.zeros_like(xw); flw = torch.ones((2,), dtype=torch.bool, device=device)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        tr_p.step(xw, yw, stw, stw, flw, verify_cut=True)
        torch.cuda.synchronize()
        vram_32k = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
        del tr_p

    out = {
        "arm": arm, "seed": seed, "budget": budget,
        "bpb_matrix": R.round(5).tolist(), "bwt": _compute_bwt(R),
        "avg_final_bpb": round(float(R[:, -1].mean()), 5),
        "total_wall_s": round(tot_s, 2), "total_train_s": round(tot_tr_s, 2),
        "train_kb_per_s": round(tot_b / 1024.0 / max(1e-6, tot_tr_s), 2),
        "train_stats": train_stats, "spawn_dEs_fp32": spawn_dEs,
        "online_node_triggers": online_nodes_log,
        "nodes_mounted_final": model.num_nodes_mounted,
        "autograd_cut_verified": bool(cut_ok_all),
        "ood": ood_res, "black_swan": bs_res, "t4_rollout": t4_res,
        "t6_s2_b2to4": t6_b24, "t6_s2_b6to8": t6_b68,
        "t6_bridge_strengths": model.branches[4].get_learned_bridge_strengths(),
        "scenario_b": sb_res, "scenario_c": sc_res,
        "vram_32k_bs2_gb": vram_32k,
    }
    del model; torch.cuda.empty_cache()
    return out


def _run_one_stage7b_llama(arm: str, seed: int, ood_suite: dict, sb: dict, traps: dict, device: torch.device, monitor: DualGPUThermalMonitor, target_branch_params: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bpt = 50_000_000
    bs, wb = 64, 1024
    R = np.zeros((6, 6), dtype=np.float64)
    train_stats = []
    t_all0 = time.perf_counter()

    if arm == "arm0_ewc":
        model = build_model("arm0", scale="50m", tp_size=1, tp_rank=0).to(device)
        ewc = EWCController(model, ewc_lambda=25.0, fisher_decay=1.0, tp_size=1)
        for ti, tid in enumerate(PHASE7_TASKS):
            st_res = _train_llama_ewc_task(model, ewc, tid, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=0.002)
            train_stats.append({"task": tid, **st_res})
            for j in range(ti + 1):
                R[j, ti] = _eval_llama_task_bpb(model, PHASE7_TASKS[j], "test", device, mode="ewc", num_batches=6, batch_size=32)
            print(f"  [{arm} s={seed}] after {tid} | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f} | {st_res['kb_per_s']:.1f} KB/s", flush=True)
        ood_res = _eval_llama_ood_auroc(model, ood_suite, device, mode="ewc")
        bs_res = _eval_llama_black_swan(model, device, mode="ewc")
        t4_res = _eval_t4_rollout_p7(model, False, device, mode="ewc", max_per_hop=50)
        t6_b24 = eval_s2_domain_b_rollout(lambda x: model(x), is_byte=False, device=device, subset="test_B_2to4", max_rows=50)
        t6_b68 = eval_s2_domain_b_rollout(lambda x: model(x), is_byte=False, device=device, subset="test_B_6to8", max_rows=50)
        sb_res = None
        sc_res = None
        budget = count_total_budget_params(model)
        nodes_final = 1
        vram_32k = None
        del model, ewc
    else:
        mode = "oracle" if arm == "arm0_adapter_oracle" else "blind"
        model = LlamaAdaptiveAdapterModel(scale="50m", target_branch_params=target_branch_params, max_nodes=6).to(device)
        for ti, tid in enumerate(PHASE7_TASKS):
            node_k = 0 if ti == 0 else model.spawn_adapter(device)
            st_res = _train_llama_adapter_task(model, node_k, tid, bpt, bs, wb, seed + ti * 19, device, monitor, lr_peak=0.002 if ti == 0 else 0.003)
            train_stats.append({"task": tid, **st_res})
            h_f, e_f = _collect_llama_proto_features(model, tid, device, seed=seed + ti)
            model.router.add_prototype(h_f, e_f, device)
            for j in range(ti + 1):
                R[j, ti] = _eval_llama_task_bpb(model, PHASE7_TASKS[j], "test", device, mode=mode, oracle_node=j, num_batches=6, batch_size=32)
            print(f"  [{arm} s={seed}] after {tid} | diag={R[ti,ti]:.4f} | BWT={_compute_bwt(R[:ti+1,:ti+1]):+.4f} | {st_res['kb_per_s']:.1f} KB/s", flush=True)
        ood_res = _eval_llama_ood_auroc(model, ood_suite, device, mode=mode)
        bs_res = _eval_llama_black_swan(model, device, mode=mode)
        t4_res = _eval_t4_rollout_p7(model, False, device, mode=mode, max_per_hop=50)
        t6_node = 5 if mode == "oracle" else int(torch.mode(model.router.route_segments(*model.extract_base_features(Phase7TaskLoader("T6", "test", 128, 16, 606).get_bpe_batch(device, 16)["input_ids"]))[0]).values.item())
        t6_b24 = eval_s2_domain_b_rollout(lambda x: model.forward_node(t6_node, x), is_byte=False, device=device, subset="test_B_2to4", max_rows=50)
        t6_b68 = eval_s2_domain_b_rollout(lambda x: model.forward_node(t6_node, x), is_byte=False, device=device, subset="test_B_6to8", max_rows=50)
        sb_res = _eval_scenario_b_llama(model, sb, device, mode=mode)
        # Trap 2 white-noise refusal check for Llama blind router
        if mode == "blind":
            t2_np = traps["trap2_white_noise"][:, :-1]
            n_ref = 0
            for i in range(len(t2_np)):
                ids = Phase7TaskLoader("T3", "test", 128, 1, 1).raw_byte_to_bpe_id[t2_np[i]].tolist()
                x = torch.tensor([ids[:256]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, ent = model.extract_base_features(x)
                if float(ent[0].item()) > 9.5:
                    n_ref += 1
            sc_res = {"trap2_white_noise": {"segment_refusal_pct": round(100.0 * n_ref / len(t2_np), 2)}}
        else:
            sc_res = None
        budget = model.get_total_budget()
        nodes_final = model.num_nodes_mounted
        vram_32k = None
        if seed == 42 and mode == "blind":
            try:
                model.freeze_all()
                for p in model.adapters[4].parameters():
                    p.requires_grad_(True)
                opt_v = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
                xl = torch.randint(0, 32000, (2, 10922), device=device)
                yl = torch.randint(0, 32000, (2, 10922), device=device)
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lv = model.compute_loss_node(5, xl, yl)
                lv.backward(); opt_v.step()
                torch.cuda.synchronize()
                vram_32k = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
            except torch.cuda.OutOfMemoryError:
                vram_32k = -1.0
        del model

    torch.cuda.empty_cache()
    tot_s = time.perf_counter() - t_all0
    tot_b = sum(x["raw_bytes"] for x in train_stats)
    tot_tr_s = sum(x["elapsed_s"] for x in train_stats)
    return {
        "arm": arm, "seed": seed, "budget": budget,
        "bpb_matrix": R.round(5).tolist(), "bwt": _compute_bwt(R),
        "avg_final_bpb": round(float(R[:, -1].mean()), 5),
        "total_wall_s": round(tot_s, 2), "total_train_s": round(tot_tr_s, 2),
        "train_kb_per_s": round(tot_b / 1024.0 / max(1e-6, tot_tr_s), 2),
        "train_stats": train_stats, "nodes_mounted_final": nodes_final,
        "ood": ood_res, "black_swan": bs_res, "t4_rollout": t4_res,
        "t6_s2_b2to4": t6_b24, "t6_s2_b6to8": t6_b68,
        "scenario_b": sb_res, "scenario_c": sc_res, "vram_32k_bs2_gb": vram_32k,
    }


def run_stage_7b(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 7B: 50M -> 75M Five-Arm x 3-Seed Full Benchmark across Scenarios A/B/C."""
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage7b_results.json")
    s7a_p = os.path.join(OUT_DIR, "codec_freeze_ood_ablation.json")
    cfg_cal = json.load(open(s7a_p))["calibrated_config"] if os.path.exists(s7a_p) else {"tau_ood": 0.35, "tau_coh": 0.08, "hyst_window": 3}

    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"calibrated_config": cfg_cal, "runs": {}}
    ood_suite = build_balanced_ood_suite(tasks=PHASE7_TASKS, id_per_task=50, window_bytes=128, seed=919)
    sb = build_scenario_b_interleaved_stream(tasks=PHASE7_TASKS, segs_per_task=100, seg_bytes=128, seed=707)
    traps = build_scenario_c_traps(window_bytes=256, n_trap1=120, n_trap2=200, seed=7777)

    # Compute exact matched SN branch budget for Llama adapters
    sn_tmp = OODAdaptiveSupernova(scale="50m", freeze_codec=True, max_nodes=6)
    tgt_br = sn_tmp.actual_branch_budget
    del sn_tmp

    seeds = (42, 137, 2026)
    arms = ("arm0_ewc", "arm0_adapter_oracle", "arm0_adapter_blind", "arm1_ood_expand", "arm2_ood_expand")
    print(f"\n================ STAGE 7B: 50M->75M 5 Arms x 3 Seeds (cal={cfg_cal}) ================", flush=True)
    for arm in arms:
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            if key in existing["runs"]:
                print(f"  [RESUME] Skipping completed {key}", flush=True)
                continue
            print(f"\n--- Running {key} ---", flush=True)
            if arm.startswith("arm0"):
                res = _run_one_stage7b_llama(arm, seed, ood_suite, sb, traps, device, monitor, tgt_br)
            else:
                res = _run_one_stage7b_sn(arm, seed, cfg_cal, ood_suite, sb, traps, device, monitor)
            existing["runs"][key] = res
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)
    print(f"[STAGE 7B DONE] Saved {out_p}", flush=True)
    return existing


def _eval_composite_bpb(model: OODAdaptiveSupernova, arr_np: np.ndarray, device: torch.device, soft_enabled: bool) -> float:
    tot_nll, tot_b = 0.0, 0
    x_all = torch.from_numpy(arr_np[:, :-1].astype(np.int64)).to(device)
    t_all = torch.from_numpy(arr_np[:, 1:].astype(np.int64)).to(device)
    with torch.no_grad():
        for s_i in range(0, len(arr_np), 32):
            xb, tb = x_all[s_i : s_i + 32], t_all[s_i : s_i + 32]
            lg, _, _, _ = model.forward_task_free(xb, soft_enabled=soft_enabled)
            tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), tb.reshape(-1), ignore_index=-100, reduction="sum").item())
            tot_b += int(tb.numel())
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


def run_stage_7c(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 7C: Soft Multi-Node Resonance vs Hard Top-1 Island vs Scratch 5M on T6 & Composites."""
    out_p = os.path.join(OUT_DIR, "stage7c_results.json")
    s7a_p = os.path.join(OUT_DIR, "codec_freeze_ood_ablation.json")
    cfg_cal = json.load(open(s7a_p))["calibrated_config"] if os.path.exists(s7a_p) else {"tau_ood": 0.35, "tau_coh": 0.08, "hyst_window": 3}
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}
    composites = build_stage7c_composites(n_samples=128, window_bytes=256, seed=7007)
    seeds = (42, 137, 2026)

    print("\n================ STAGE 7C: Soft Multi-Node Resonance vs Hard Top-1 Island ================", flush=True)
    for arm in ("arm1_ood_expand", "arm2_ood_expand"):
        lr_peak = 0.003 if arm == "arm1_ood_expand" else 0.0028
        for seed in seeds:
            ckpt_p = os.path.join(CKPT_DIR, f"{arm}_seed{seed}_after_T5.pt")
            if not os.path.exists(ckpt_p):
                print(f"  [WARN] Missing checkpoint {ckpt_p}; skipping.", flush=True)
                continue
            for regime in ("scratch_5m", "hard_top1_island", "soft_multinode_resonance"):
                key = f"{arm}_{regime}_seed{seed}"
                if key in existing["runs"]:
                    print(f"  [RESUME] Skipping completed {key}", flush=True)
                    continue
                print(f"\n--- Stage 7C: {key} ---", flush=True)
                torch.manual_seed(seed + 700)
                if regime == "scratch_5m":
                    # Fresh 5M branch attached to untrained random frozen priors (0 prior knowledge baseline!)
                    m = OODAdaptiveSupernova(scale="50m", freeze_codec=True, max_nodes=6, tau_ood=cfg_cal["tau_ood"], tau_coh=cfg_cal["tau_coh"], hyst_window=cfg_cal["hyst_window"], soft_resonance_enabled=False).to(device)
                    for k in range(5):
                        if k > 0: m.spawn_branch(device)
                        lo_dummy = Phase7TaskLoader(PHASE7_TASKS[k], split="train", window_bytes=256, batch_size=64, seed=seed + k)
                        m.router.add_and_fit_node(_sample_fp_calibration_windows(lo_dummy, seed=seed + k), PHASE7_META[PHASE7_TASKS[k]]["is_utf8"], device)
                    node_k = m.spawn_branch(device)
                    s_en = False
                else:
                    s_en = (regime == "soft_multinode_resonance")
                    m = OODAdaptiveSupernova(scale="50m", freeze_codec=True, max_nodes=6, tau_ood=cfg_cal["tau_ood"], tau_coh=cfg_cal["tau_coh"], hyst_window=cfg_cal["hyst_window"], soft_resonance_enabled=s_en).to(device)
                    for k in range(1, 5):
                        m.spawn_branch(device)
                    # Register dummy FP placeholders matching state_dict keys before strict load
                    for k in range(5):
                        lo_d = Phase7TaskLoader(PHASE7_TASKS[k], split="train", window_bytes=256, batch_size=32, seed=seed)
                        m.router.add_and_fit_node([lo_d.sample_raw_batch(batch_size=32, window_bytes=256)[0][:, :-1]], PHASE7_META[PHASE7_TASKS[k]]["is_utf8"], device)
                    m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
                    m.router._invalidate_cache()
                    node_k = m.spawn_branch(device)

                # Snapshot T1..T5 Task-Free BPBs before T6
                pre_t15 = [_eval_sn_task_bpb(m, PHASE7_TASKS[j], "test", device, task_free=True, num_batches=4, batch_size=32, soft_enabled=s_en) for j in range(5)] if regime != "scratch_5m" else None
                # Early 10M B checkpoint + remaining 40M B (total 50M B)
                st_e = _train_sn_task(m, node_k, "T6", arm, 10_000_000, 64, 1024, seed + 61, device, monitor, lr_peak=lr_peak, soft_enabled=s_en)
                bpb_10m = _eval_sn_task_bpb(m, "T6", "test", device, task_free=False, forced_node=node_k, num_batches=8, batch_size=32, soft_enabled=s_en)
                st_f = _train_sn_task(m, node_k, "T6", arm, 40_000_000, 64, 1024, seed + 62, device, monitor, lr_peak=lr_peak * 0.65, soft_enabled=s_en)
                lo6_cal = Phase7TaskLoader("T6", split="train", window_bytes=256, batch_size=64, seed=seed + 99)
                m.router.add_and_fit_node(_sample_fp_calibration_windows(lo6_cal, seed=seed + 99), True, device)

                bpb_50m = _eval_sn_task_bpb(m, "T6", "test", device, task_free=False, forced_node=node_k, num_batches=8, batch_size=32, soft_enabled=s_en)
                b24 = eval_s2_domain_b_rollout(lambda x: m.forward_node_logits(node_k, x, utf8_s_in=torch.zeros_like(x), utf8_s_target=torch.zeros_like(x), is_utf8_text=torch.ones(x.shape[0], dtype=torch.bool, device=device), apply_utf8_mask=True, soft_enabled=s_en), is_byte=True, device=device, subset="test_B_2to4", max_rows=100)
                b68 = eval_s2_domain_b_rollout(lambda x: m.forward_node_logits(node_k, x, utf8_s_in=torch.zeros_like(x), utf8_s_target=torch.zeros_like(x), is_utf8_text=torch.ones(x.shape[0], dtype=torch.bool, device=device), apply_utf8_mask=True, soft_enabled=s_en), is_byte=True, device=device, subset="test_B_6to8", max_rows=100)
                post_t15 = [_eval_sn_task_bpb(m, PHASE7_TASKS[j], "test", device, task_free=True, num_batches=4, batch_size=32, soft_enabled=s_en) for j in range(5)] if regime != "scratch_5m" else None
                comp_res = {ck: _eval_composite_bpb(m, cv, device, soft_enabled=s_en) for ck, cv in composites.items()} if regime != "scratch_5m" else None
                bridges = m.branches[node_k - 1].get_learned_bridge_strengths()
                max_drift = max(abs(a - b) for a, b in zip(pre_t15, post_t15)) if (pre_t15 and post_t15) else 0.0

                existing["runs"][key] = {
                    "arm": arm, "regime": regime, "seed": seed,
                    "t6_bpb_10m": bpb_10m, "t6_bpb_50m": bpb_50m,
                    "b2to4_acc_pct": b24["acc_pct"], "b6to8_acc_pct": b68["acc_pct"],
                    "b2to4_step_pct": b24["step_acc_pct"], "b6to8_step_pct": b68["step_acc_pct"],
                    "bridge_strengths_t1_to_t5": bridges,
                    "pre_t15_bpb": pre_t15, "post_t15_bpb": post_t15,
                    "max_t15_drift_bpb": round(float(max_drift), 5),
                    "composites_bpb": comp_res,
                    "elapsed_s": round(st_e["elapsed_s"] + st_f["elapsed_s"], 2),
                }
                print(f"  [{key}] BPB10M={bpb_10m:.4f} BPB50M={bpb_50m:.4f} | B2to4={b24['acc_pct']}% B6to8={b68['acc_pct']}% | bridges={bridges}", flush=True)
                with open(out_p, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
                del m; torch.cuda.empty_cache()

    print(f"[STAGE 7C DONE] Saved {out_p}", flush=True)
    return existing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["7a", "7b", "7c", "all"])
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    # Confirm single-GPU TP=1 isolation (CUDA_VISIBLE_DEVICES=0)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    print(f"[TP=1] CUDA_VISIBLE_DEVICES={vis} | torch.cuda.device_count()={torch.cuda.device_count()}", flush=True)
    device = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"phase7_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=device,
    )
    monitor.start()
    try:
        if args.stage in ("7a", "all"):
            run_stage_7a(device, monitor)
        if args.stage in ("7b", "all"):
            run_stage_7b(device, monitor)
        if args.stage in ("7c", "all"):
            run_stage_7c(device, monitor)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
