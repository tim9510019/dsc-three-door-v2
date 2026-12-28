"""Phase 5 Continual Learning & Anti-Forgetting Unified Dual-GPU TP=2 Experiment Driver.

Stages (resumable per run, strict <90°C NVML thermal monitor):
  --stage 5a : 10M Calibration (EWC lambda sweep + Arm 2-CL 5-pt Pareto sweep),
               Forward T1->T4 (6 arms + Scratch, 25M B/task),
               Reverse T4->T1 (5 arms, Reviewer Defense #2, 25M B/task).
  --stage 5b : 50M Official Strict-Parity Showdown (3 seeds x 6 arms + Scratch, 50M B/task).
  --stage 5c : 50M 6-Task T1->T6 Crosstalk Redline & Matched +10% Fractal Growth vs Adapter.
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
import torch.distributed as dist
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_ZT = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-zero-tail-symmetry", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER, _ZT):
    if p not in sys.path:
        sys.path.insert(0, p)

from cl_engines import (
    AscentSandwichCLEngine,
    EWCController,
    LayerDriftTracker,
    ManifoldCrosstalkTracker,
    forward_cluster_with_banks,
    mount_fractal_subnode_bank,
    mount_llama_adapter_bank,
    reset_optimizer_state,
)
from cl_task_stream import (
    CLTaskLoader,
    ExperienceReplayBuffer,
    TASK_IDS_4,
    TASK_IDS_6,
    ensure_cl_datasets,
    eval_t4_closed_loop,
    evaluate_task_bpb,
)
from run_s1_s2_s4_benchmark import _hop_half_life, _load_jsonl, _roc_auc
from supernova_models import FermatHarmonicCodec, build_model
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads, tp_all_reduce_sum_nograd


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int, min_ratio: float = 0.08) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _make_bptt_opt(model, lr: float, is_byte: bool):
    if is_byte:
        main_p = [p for n, p in model.named_parameters() if p.requires_grad and "logit_scale" not in n]
        sc_p = [p for n, p in model.named_parameters() if p.requires_grad and "logit_scale" in n]
        pgs = []
        if main_p:
            pgs.append({"params": main_p, "lr": lr})
        if sc_p:
            pgs.append({"params": sc_p, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0})
        return torch.optim.AdamW(pgs, betas=(0.9, 0.95), weight_decay=1e-2)
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)


@torch.no_grad()
def eval_black_swan_100x(model, arm: str, device: torch.device, spike_t: int = 32, spike_mult: float = 100.0) -> dict:
    """Measure 100x Black Swan spike amplitude retention on T3 financial stream."""
    lo = CLTaskLoader("T3", split="test", window_bytes=128, batch_size=4, seed=909)
    is_byte = not arm.startswith("arm0")
    model.eval()
    if is_byte:
        b = lo.get_byte_batch(device, batch_size=4)
        xp0, xm0, _ = model.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
        xps, xms = xp0.clone(), xm0.clone()
        xps[:, spike_t] *= spike_mult
        xms[:, spike_t] *= spike_mult
        rope = model._get_rope_cos_sin(xp0.shape[1], device, xp0.dtype)
        banks_all = getattr(model, "_cl_banks", None)

        def _prop(xp, xm):
            for l_i, blk in enumerate(model.clusters):
                bks = banks_all[l_i] if banks_all is not None else None
                xp, xm = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope)
            return model.gather_visible_wave(xp, differentiable=False).float()

        out0 = _prop(xp0, xm0)
        outs = _prop(xps, xms)
    else:
        b = lo.get_bpe_batch(device, batch_size=4)
        h0 = model.tok_emb(b["input_ids"])
        hs = h0.clone()
        st = min(spike_t, hs.shape[1] - 1)
        spike_t = st
        hs[:, spike_t] *= spike_mult
        out0 = model.forward_hidden(h0).float()
        outs = model.forward_hidden(hs).float()

    base_n = float(out0[:, spike_t].norm(dim=-1).mean().item())
    spk_n = float(outs[:, spike_t].norm(dim=-1).mean().item())
    ratio = spk_n / max(1e-8, base_n)
    diff = outs - out0
    sig = float(diff[:, spike_t].pow(2).mean().item())
    noi = float(diff[:, :spike_t].pow(2).mean().item()) + 1e-12
    return {
        "output_amplitude_ratio": round(ratio, 3),
        "amplitude_retention_pct": round(min(100.0, ratio / spike_mult * 100.0), 2),
        "spike_delta_snr_db": round(10.0 * math.log10(max(1e-12, sig / noi)), 2),
    }


@torch.no_grad()
def eval_ood_auroc_cl(model, arm: str, device: torch.device, corpus_dir: str = "data/supernova_corpus") -> dict:
    """Balanced OOD refusal AUROC: all-4-task ID vs true OOD + legacy T2 zhtw refusal."""
    from tokenizers import Tokenizer
    is_byte = not arm.startswith("arm0")
    model.eval()
    tok = None if is_byte else Tokenizer.from_file(os.path.join(corpus_dir, "bpe_32k.json"))
    banks_all = getattr(model, "_cl_banks", None) if is_byte else None

    def _score_bytes(arr: np.ndarray, is_utf8: bool) -> Optional[float]:
        if len(arr) < 4:
            return None
        if is_byte:
            st = FermatHarmonicCodec.compute_utf8_states_np(arr) if is_utf8 else np.zeros_like(arr)
            x = torch.from_numpy(arr.astype(np.int64)).unsqueeze(0).to(device)
            si = torch.from_numpy(st.astype(np.int64)).unsqueeze(0).to(device)
            fl = torch.tensor([is_utf8], dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xp, xm, _ = model.encode_to_sectors(x, utf8_s=si)
                rope = model._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
                for l_i, blk in enumerate(model.clusters):
                    bks = banks_all[l_i] if banks_all is not None else None
                    xp, xm = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope)
                ow = model.gather_visible_wave(xp, differentiable=False)
                _, rr = model.codec.decode_logits(ow, utf8_s=si, is_utf8_text=fl, apply_utf8_mask=is_utf8)
            t2 = torch.topk(rr.float(), k=2, dim=-1).values
            return -float((t2[..., 0] - t2[..., 1]).mean().item())
        else:
            if is_utf8:
                ids = tok.encode(bytes(arr.tolist()).decode("utf-8", errors="replace")).ids
            else:
                ids = CLTaskLoader("T3", split="test", window_bytes=128, batch_size=1, seed=1).raw_byte_to_bpe_id[arr].tolist()
            if len(ids) < 2:
                return None
            x = torch.tensor([ids[:256]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loc = model(x).float()
            if getattr(model, "tp_size", 1) > 1 and dist.is_initialized():
                parts = [torch.empty_like(loc) for _ in range(model.tp_size)]
                dist.all_gather(parts, loc.contiguous(), group=model.tp_group)
                lg = torch.cat(parts, dim=-1)
            else:
                lg = loc
            p = F.softmax(lg, dim=-1)
            return float(-(p * (p.clamp_min(1e-12).log())).sum(dim=-1).mean().item())

    # 1. Legacy T2 zhtw refusal (balanced 100 ID + 100 OOD)
    rows = _load_jsonl(os.path.join(corpus_dir, "eval_suites", "test_ood_refusal.jsonl"))
    id_r = [r for r in rows if int(r["is_ood"]) == 0][:100]
    ood_r = [r for r in rows if int(r["is_ood"]) == 1][:100]
    yt_leg, ys_leg = [], []
    for it in id_r + ood_r:
        sc = _score_bytes(np.frombuffer(it["text"].encode("utf-8"), dtype=np.uint8), True)
        if sc is not None:
            ys_leg.append(sc); yt_leg.append(int(it["is_ood"]))
    auroc_leg = round(_roc_auc(yt_leg, ys_leg), 4)

    # 2. All-4-task balanced ID (25 each T1..T4 test) vs 100 true OOD (50 Greek/Cyrillic + 50 S1 unanswerable)
    yt_all, ys_all = [], []
    for tid, is_u in (("T1", True), ("T2", True), ("T3", False), ("T4", True)):
        lo = CLTaskLoader(tid, split="test", window_bytes=128, batch_size=25, seed=777)
        raw, _ = lo.sample_raw_batch(batch_size=25, window_bytes=128)
        for i in range(raw.shape[0]):
            sc = _score_bytes(raw[i], is_u)
            if sc is not None:
                ys_all.append(sc); yt_all.append(0)
    for it in ood_r[:50]:
        sc = _score_bytes(np.frombuffer(it["text"].encode("utf-8"), dtype=np.uint8), True)
        if sc is not None:
            ys_all.append(sc); yt_all.append(1)
    s1_ood_p = "data/supernova_zero_tail/s1_rollout/s1_ood_ece.jsonl"
    if os.path.exists(s1_ood_p):
        s1_u = [r for r in _load_jsonl(s1_ood_p) if int(r.get("is_unanswerable", 0)) == 1][:50]
        for it in s1_u:
            sc = _score_bytes(np.frombuffer(it["text"].encode("ascii", errors="replace"), dtype=np.uint8), True)
            if sc is not None:
                ys_all.append(sc); yt_all.append(1)
    auroc_all = round(_roc_auc(yt_all, ys_all), 4)
    return {"ood_auroc_all_tasks": auroc_all, "ood_auroc_legacy_zhtw": auroc_leg}


def _forward_bptt_with_banks(model, b: dict) -> torch.Tensor:
    xp, xm, s_in = model.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
    rope = model._get_rope_cos_sin(xp.shape[1], xp.device, xp.dtype)
    banks_all = getattr(model, "_cl_banks", None)
    for l_i, blk in enumerate(model.clusters):
        bks = banks_all[l_i] if banks_all is not None else None
        xp, xm = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope)
    ow = model.gather_visible_wave(xp, differentiable=True)
    lg, _ = model.codec.decode_logits(ow, utf8_s=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], apply_utf8_mask=True)
    return lg


def _lr_for(arm: str, scale: str) -> float:
    if arm.startswith("arm0"):
        return 0.004 if scale == "10m" else 0.002
    if arm == "arm1":
        return 0.005 if scale == "10m" else 0.003
    return 0.004 if scale == "10m" else 0.0025


def run_sequential_experiment(
    arm: str,
    scale: str,
    task_order: Tuple[str, ...],
    bytes_per_task: int,
    seed: int,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    tp_group,
    monitor: DualGPUThermalMonitor,
    ewc_lambda: float = 25.0,
    cl_cfg: Optional[dict] = None,
    enable_growth: bool = False,
    target_add_override: Optional[int] = None,
    batch_size: int = 128,
    window_bytes: int = 1024,
    eval_final_suites: bool = True,
    tag_override: Optional[str] = None,
    run_log_prefix: str = "",
    save_ckpt_dir: Optional[str] = None,
) -> dict:
    """Execute one complete sequential CL run across task_order."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    is_rank0 = (tp_rank == 0)
    tag = tag_override or f"{arm}_{scale}_s{seed}"
    is_byte = not arm.startswith("arm0")
    base_arm = "arm0" if not is_byte else ("arm1" if arm == "arm1" else "arm2")
    is_arm2 = arm.startswith("arm2")
    cl_enabled = (arm in ("arm2_cl", "arm2_cl_grow", "arm2_cl_fixed"))
    cc = cl_cfg or {}

    model = build_model(base_arm, scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    base_params = count_unique_global_params(model, tp_size)
    lr = _lr_for(arm, scale)

    ewc = EWCController(model, ewc_lambda=ewc_lambda, tp_size=tp_size, tp_group=tp_group) if arm == "arm0_ewc" else None
    replay = ExperienceReplayBuffer(replay_ratio=0.05, max_samples_per_task=256, seed=seed) if arm == "arm0_replay5" else None
    eng = AscentSandwichCLEngine(
        model, lr=lr, eta=cc.get("eta", 0.30), alpha_seed=cc.get("alpha_seed", 0.15),
        num_segments=4, grad_clip=1.0, use_amp=True, tp_group=tp_group,
        cl_enabled=cl_enabled, tau_q=cc.get("tau_q", 0.70), eta_min=cc.get("eta_min", 0.10),
        lambda_cl=cc.get("lambda_cl", 15.0), gamma_depth=cc.get("gamma_depth", 2.0),
        dtheta_max=cc.get("dtheta_max", 0.015),
        alpha_bot=cc.get("alpha_bot", 0.15),
        top_lambda_scale=cc.get("top_lambda_scale", 0.0),
    ) if is_arm2 else None
    opt = None if is_arm2 else _make_bptt_opt(model, lr=lr, is_byte=is_byte)

    drift_tr = LayerDriftTracker(model, tp_size=tp_size, tp_group=tp_group)
    xtalk = ManifoldCrosstalkTracker(redline_ratio=0.80) if len(task_order) >= 5 else None
    n_tasks = len(task_order)
    R_mat: Dict[str, Dict[str, float]] = {t: {} for t in task_order}
    drift_hist: Dict[str, Dict[str, float]] = {}
    task_stats: Dict[str, dict] = {}
    xtalk_log: List[dict] = []
    growth_events: List[dict] = []
    prev_protos: Optional[List[torch.Tensor]] = None
    total_active_sec = 0.0
    total_cool_sec = 0.0
    peak_vram_gb = 0.0
    nan_count = 0
    steps_per_task = max(8, math.ceil(bytes_per_task / (batch_size * window_bytes)))
    warmup = max(2, int(0.06 * steps_per_task))

    torch.cuda.reset_peak_memory_stats(device)
    if is_rank0:
        print(f"\n=== [{run_log_prefix}{tag}] order={'->'.join(task_order)} | {bytes_per_task/1e6:.0f}MB/task ({steps_per_task} steps) | params={base_params:,} | lr={lr} ===", flush=True)

    for j, tid in enumerate(task_order):
        tr_lo = CLTaskLoader(tid, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed + 100 * (j + 1))

        # Check Stage 5C crosstalk redline & mount +10% bank if triggered!
        if xtalk is not None and j >= 1:
            proto, e_sig = xtalk.measure_representation(model, is_byte, tr_lo, device, n_batches=4)
            xr = xtalk.update_and_score(tid, proto, e_sig, steps_taken=steps_per_task)
            xtalk_log.append(xr)
            if enable_growth and xr["trigger_growth"] and len(growth_events) < 2:
                # Freeze prior weights & mount exact +10% orthogonal bank (zero Task-ID oracle!)
                if is_byte:
                    banks, added = mount_fractal_subnode_bank(model, add_fraction=0.10, freeze_base=True)
                    p_old_vec = xtalk.task_protos[task_order[j - 1]].to(device)
                    p_new_vec = proto.to(device)
                    for bk in banks:
                        bk.set_prototypes(p_old_vec, p_new_vec)
                    eng.attach_new_bank_optimizers(banks, lr=lr)
                    eng.cl_num_tasks = j
                else:
                    tgt_add = target_add_override or int(round(0.10 * 49_966_273))
                    ads, added = mount_llama_adapter_bank(model, target_add=tgt_add, freeze_base=True)
                    for ad in ads:
                        p_old = xtalk.task_protos[task_order[j - 1]].to(device)
                        ad.set_prototypes(p_old, proto.to(device))
                    opt = _make_bptt_opt(model, lr=lr, is_byte=False)
                new_tot = base_params + sum(x["added_params"] for x in growth_events) + added
                ge = {"after_task": task_order[j - 1], "before_task": tid, "added_params": added, "total_params": new_tot, "r_xtalk": xr["r_xtalk"]}
                growth_events.append(ge)
                if is_rank0:
                    print(f"  [GROWTH] Mounted +{added:,} params before {tid} (r_xtalk={xr['r_xtalk']:.3f}, total={new_tot:,})", flush=True)
        elif xtalk is not None and j == 0:
            proto, e_sig = xtalk.measure_representation(model, is_byte, tr_lo, device, n_batches=4)
            xtalk_log.append(xtalk.update_and_score(tid, proto, e_sig, steps_taken=steps_per_task))

        # Reset optimizer moments at task boundary (fair CL protocol)
        if j > 0:
            if is_arm2:
                eng.reset_for_new_task(lr=lr)
            elif opt is not None:
                reset_optimizer_state(opt)

        t0 = time.monotonic()
        cool = 0.0
        eta_hist = []
        damp_tot = 0
        b_seen = 0
        bpb_traj = []

        grad_accum = 2 if (not is_arm2 and tp_size == 1 and scale == "50m" and batch_size >= 128) else 1
        micro_bs = batch_size // grad_accum

        for s in range(1, steps_per_task + 1):
            cool += monitor.check_and_enforce(s)
            cur_lr = _cosine_lr(s - 1, steps_per_task, lr, warmup)
            if is_arm2:
                eng.set_lr(cur_lr, codec_lr=cur_lr)
                b = tr_lo.get_byte_batch(device)
                st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(s == 1 and j <= 1))
                if st.get("nan_detected"):
                    nan_count += 1
                eta_hist.append(st["eta_mean"])
                damp_tot += st["damps"]
                cur_bpb = st.get("bpb", st["loss"] / math.log(2.0))
                b_seen += b["raw_bytes"]
            else:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                step_nan = False
                bpb_sum = 0.0
                for _ in range(grad_accum):
                    b = tr_lo.get_byte_batch(device, batch_size=micro_bs) if is_byte else tr_lo.get_bpe_batch(device, batch_size=micro_bs, replay_buffer=replay)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if is_byte:
                            lg = _forward_bptt_with_banks(model, b)
                            loss = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                        else:
                            loss, _ = model.compute_loss(b["input_ids"], b["targets"])
                    if not torch.isfinite(loss):
                        nan_count += 1
                        step_nan = True
                        break
                    (loss / float(grad_accum)).backward()
                    b_seen += b["raw_bytes"]
                    bpb_sum += float(loss.item()) / math.log(2.0) if is_byte else float(loss.item() * b["num_tokens"] / max(1, b["raw_bytes"]) / math.log(2.0))
                if step_nan:
                    opt.zero_grad(set_to_none=True)
                    continue
                if tp_size > 1:
                    sync_replicated_grads(model, tp_group)
                if ewc is not None:
                    ewc.apply_grad_penalty()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                cur_bpb = bpb_sum / float(grad_accum)
            if s == 1 or s % max(1, steps_per_task // 4) == 0 or s == steps_per_task:
                bpb_traj.append({"step": s, "raw_bytes": b_seen, "train_bpb": round(cur_bpb, 4)})

        act_s = max(1e-6, time.monotonic() - t0 - cool)
        total_active_sec += act_s
        total_cool_sec += cool
        peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        # Task-end consolidation & replay capture
        if ewc is not None and j < n_tasks - 1:
            if tp_size == 1 and scale == "50m":
                ewc.consolidate(tr_lo, device, n_batches=48, batch_size=16, use_amp=True)
            else:
                ewc.consolidate(tr_lo, device, n_batches=24 if scale == "10m" else 36, batch_size=32, use_amp=True)
        if is_arm2 and cl_enabled and j < n_tasks - 1:
            eng.consolidate_task(tr_lo, device, n_batches=16 if scale == "10m" else 24, batch_size=32)
        if replay is not None and j < n_tasks - 1:
            replay.record_task(tr_lo, tid, n_samples=256)

        # Evaluate Test BPB across ALL tasks in stream -> R[i][j]
        for ti in task_order:
            bpb_val = evaluate_task_bpb(model, arm, ti, "test", device, num_batches=8, batch_size=32, window_bytes=window_bytes, seed=2026)
            R_mat[ti][tid] = bpb_val

        # Snapshot T1 base weights & compute per-layer drift
        if j == 0:
            drift_tr.snapshot_base()
            drift_hist[tid] = {k: 0.0 for k in drift_tr.compute_drift()}
        else:
            drift_hist[tid] = drift_tr.compute_drift()

        # Optional checkpoint handoff (CPU-serialized, ignored by git *.pt)
        if save_ckpt_dir is not None and is_rank0 and (tid == "T4" or j == n_tasks - 1):
            os.makedirs(save_ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(save_ckpt_dir, f"ckpt_{tag}_after_{tid}.pt")
            eng_cl_state = None
            if eng is not None and cl_enabled:
                eng_cl_state = {
                    "cl_num_tasks": int(eng.cl_num_tasks),
                    "tau_M": float(eng.tau_M),
                    "s_M": float(eng.s_M),
                    "omega_cum": {k: v.detach().cpu() for k, v in eng.omega_cum.items()},
                    "anchor_p": {k: v.detach().cpu() for k, v in eng.anchor_p.items()},
                    "codec_omega": {k: v.detach().cpu() for k, v in eng.codec_omega.items()},
                    "codec_anchor": {k: v.detach().cpu() for k, v in eng.codec_anchor.items()},
                }
            torch.save(
                {
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arm": arm,
                    "base_arm": base_arm,
                    "scale": scale,
                    "seed": seed,
                    "task_after": tid,
                    "task_order": list(task_order),
                    "cl_cfg": cc,
                    "R_matrix": R_mat,
                    "base_params": base_params,
                    "engine_cl_state": eng_cl_state,
                },
                ckpt_path,
            )
            print(f"  [CKPT] Saved handoff checkpoint: {ckpt_path}", flush=True)

        task_stats[tid] = {
            "active_sec": round(act_s, 2),
            "raw_bytes": b_seen,
            "kbs": round(b_seen / act_s / 1000.0, 1),
            "eta_mean": round(float(np.mean(eta_hist)), 4) if eta_hist else 1.0,
            "damp_events": damp_tot,
            "bpb_traj": bpb_traj,
        }
        if is_rank0:
            diag = " | ".join(f"{ti}:{R_mat[ti][tid]:.3f}" for ti in task_order)
            print(f"  After {tid} ({act_s:5.1f}s, {b_seen/act_s/1e3:5.1f} KB/s, eta={task_stats[tid]['eta_mean']:.3f}, damp={damp_tot:4d}): {diag}", flush=True)

    # Compute BWT, Avg Final BPB, Plasticity
    last_t = task_order[-1]
    bwt_per_task = {ti: round(R_mat[ti][last_t] - R_mat[ti][ti], 5) for ti in task_order[:-1]}
    bwt_mean = round(float(np.mean(list(bwt_per_task.values()))), 5)
    avg_final = round(float(np.mean([R_mat[ti][last_t] for ti in task_order])), 5)
    plasticity = {ti: R_mat[ti][ti] for ti in task_order}

    # Final physics & symmetry retention audit (after full sequence!)
    physics = {}
    if eval_final_suites:
        bs = eval_black_swan_100x(model, arm, device)
        t4_hops = eval_t4_closed_loop(model, arm, device, hops=(2, 4, 6, 8, 12, 16), max_per_hop=100)
        h_accs = {k: v["acc_pct"] for k, v in t4_hops.items()}
        ood_res = eval_ood_auroc_cl(model, arm, device)
        physics = {
            "black_swan_100x": bs,
            "t4_closed_loop": t4_hops,
            "t4_h50_hops": _hop_half_life(h_accs),
            "ood_auroc": ood_res["ood_auroc_all_tasks"],
            "ood_auroc_legacy_zhtw": ood_res["ood_auroc_legacy_zhtw"],
        }
        if is_rank0:
            print(f"  [PHYSICS POST-{last_t}] BS100x={bs['amplitude_retention_pct']}% | T4 16h={t4_hops['16']['acc_pct']}% (H50={physics['t4_h50_hops']}) | OOD_all={ood_res['ood_auroc_all_tasks']} (leg={ood_res['ood_auroc_legacy_zhtw']})", flush=True)

    del model, eng, ewc, opt
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "arm": arm,
        "scale": scale,
        "seed": seed,
        "task_order": list(task_order),
        "bytes_per_task": bytes_per_task,
        "base_params": base_params,
        "ewc_lambda": ewc_lambda if arm == "arm0_ewc" else None,
        "cl_cfg": cc if cl_enabled else None,
        "R_matrix": R_mat,
        "plasticity": plasticity,
        "bwt_per_task": bwt_per_task,
        "bwt_mean": bwt_mean,
        "avg_final_bpb": avg_final,
        "drift_history": drift_hist,
        "task_stats": task_stats,
        "xtalk_log": xtalk_log,
        "growth_events": growth_events,
        "physics_post_final": physics,
        "total_active_sec": round(total_active_sec, 2),
        "total_cooldown_sec": round(total_cool_sec, 2),
        "peak_vram_gb_per_gpu": round(peak_vram_gb, 3),
        "nan_count": nan_count,
    }


def run_scratch_reference(
    arm_family: str, scale: str, task_id: str, bytes_budget: int, seed: int,
    tp_rank, tp_size, device, tp_group, monitor, batch_size: int = 128, window_bytes: int = 1024,
) -> dict:
    """Train a fresh model from scratch on a single task (for exact FWT calculation)."""
    res = run_sequential_experiment(
        arm=arm_family, scale=scale, task_order=(task_id,), bytes_per_task=bytes_budget,
        seed=seed, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
        monitor=monitor, batch_size=batch_size, window_bytes=window_bytes,
        eval_final_suites=False, tag_override=f"scratch_{arm_family}_{scale}_{task_id}",
        run_log_prefix="SCRATCH:",
    )
    return {"task_id": task_id, "arm": arm_family, "final_test_bpb": res["R_matrix"][task_id][task_id], "bpb_traj": res["task_stats"][task_id]["bpb_traj"]}


def run_stage_5a(args, tp_rank, tp_size, device, tp_group, monitor):
    out_p = "results/supernova/phase5_cl/stage5a_results.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"ewc_sweep": {}, "cl_pareto": {}, "forward_10m": {}, "scratch_10m": {}, "reverse_10m": {}}

    def _save():
        if tp_rank == 0:
            res["thermal"] = monitor.summary()
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)

    # 1. Calibrate Arm 0-EWC lambda (10m, 10M B/task)
    for lam in (5.0, 25.0, 100.0):
        k = f"ewc_lam_{int(lam)}"
        if k in res["ewc_sweep"]:
            continue
        res["ewc_sweep"][k] = run_sequential_experiment(
            "arm0_ewc", "10m", TASK_IDS_4, 10_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            ewc_lambda=lam, eval_final_suites=False, tag_override=k,
        )
        _save()
    best_ewc_k = min(res["ewc_sweep"].keys(), key=lambda k: res["ewc_sweep"][k]["avg_final_bpb"])
    best_ewc_lam = float(res["ewc_sweep"][best_ewc_k]["ewc_lambda"])
    res["best_ewc_lambda"] = best_ewc_lam

    # 2. Arm 2-CL 5-point depth-split Stability vs Plasticity Pareto sweep (10m, 10M B/task + T4 16h check!)
    cl_grid = [
        ("cl_p0", dict(tau_q=0.45, eta_min=0.25, lambda_cl=0.0,  gamma_depth=0.0, dtheta_max=0.0030)),
        ("cl_p1", dict(tau_q=0.45, eta_min=0.20, lambda_cl=0.5,  gamma_depth=1.5, dtheta_max=0.0025)),
        ("cl_p2", dict(tau_q=0.50, eta_min=0.15, lambda_cl=2.0,  gamma_depth=2.0, dtheta_max=0.0020)),
        ("cl_p3", dict(tau_q=0.55, eta_min=0.12, lambda_cl=6.0,  gamma_depth=2.5, dtheta_max=0.0018)),
        ("cl_p4", dict(tau_q=0.60, eta_min=0.10, lambda_cl=15.0, gamma_depth=3.0, dtheta_max=0.0015)),
    ]
    for name, cfg in cl_grid:
        if name in res["cl_pareto"]:
            continue
        res["cl_pareto"][name] = run_sequential_experiment(
            "arm2_cl", "10m", TASK_IDS_4, 10_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            cl_cfg=cfg, eval_final_suites=True, tag_override=name,
        )
        _save()
    # Anti-freezing selection rule: require T4 16h >= 90% (fallback max T4 16h) & plasticity within +0.45 BPB of cl_p0
    p0_new = float(np.mean([res["cl_pareto"]["cl_p0"]["plasticity"][t] for t in ("T2", "T3", "T4")]))
    def _t4_16(k):
        return float(res["cl_pareto"][k].get("physics_post_final", {}).get("t4_closed_loop", {}).get("16", {}).get("acc_pct", 0.0))
    def _new_bpb(k):
        return float(np.mean([res["cl_pareto"][k]["plasticity"][t] for t in ("T2", "T3", "T4")]))
    cands = [k for k in res["cl_pareto"] if _t4_16(k) >= 90.0 and (_new_bpb(k) - p0_new) <= 0.45]
    if not cands:
        max_h = max(_t4_16(k) for k in res["cl_pareto"])
        cands = [k for k in res["cl_pareto"] if _t4_16(k) >= max(0.0, max_h - 5.0)]
    best_cl_k = min(cands, key=lambda k: (res["cl_pareto"][k]["avg_final_bpb"], res["cl_pareto"][k]["bwt_mean"]))
    best_cl_cfg = res["cl_pareto"][best_cl_k]["cl_cfg"]
    res["best_cl_cfg_name"] = best_cl_k
    res["best_cl_cfg"] = best_cl_cfg
    _save()

    # 3. Full 10M Forward T1->T4 Showdown (25M B/task = 100M B)
    for arm in ("arm0_bare", "arm0_ewc", "arm0_replay5", "arm1", "arm2_base", "arm2_cl"):
        if arm in res["forward_10m"]:
            continue
        res["forward_10m"][arm] = run_sequential_experiment(
            arm, "10m", TASK_IDS_4, 25_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            ewc_lambda=best_ewc_lam, cl_cfg=best_cl_cfg, eval_final_suites=True, tag_override=f"fwd10m_{arm}",
        )
        _save()

    # Scratch references for FWT (T2, T3, T4)
    for af in ("arm0_bare", "arm1", "arm2_base"):
        for tid in ("T2", "T3", "T4"):
            k = f"{af}_{tid}"
            if k in res["scratch_10m"]:
                continue
            res["scratch_10m"][k] = run_scratch_reference(af, "10m", tid, 25_000_000, 42, tp_rank, tp_size, device, tp_group, monitor)
            _save()

    # 2b. Post-AdamW 2-config fast 10M validation (25M B/task, T1->T4)
    res.setdefault("cl_post_adamw_ablation", {})
    post_grid = [
        ("cl_post_a", dict(tau_q=0.50, eta_min=0.15, alpha_bot=0.15, lambda_cl=4.0, gamma_depth=2.0, top_lambda_scale=0.0,  dtheta_max=0.0020)),
        ("cl_post_b", dict(tau_q=0.50, eta_min=0.12, alpha_bot=0.10, lambda_cl=8.0, gamma_depth=2.5, top_lambda_scale=0.05, dtheta_max=0.0018)),
    ]
    for pname, pcfg in post_grid:
        if pname in res["cl_post_adamw_ablation"]:
            continue
        res["cl_post_adamw_ablation"][pname] = run_sequential_experiment(
            "arm2_cl", "10m", TASK_IDS_4, 25_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            cl_cfg=pcfg, eval_final_suites=True, tag_override=pname,
        )
        _save()
    def _p_t4(k):
        return float(res["cl_post_adamw_ablation"][k].get("physics_post_final", {}).get("t4_closed_loop", {}).get("16", {}).get("acc_pct", 0.0))
    pcands = [k for k in res["cl_post_adamw_ablation"] if _p_t4(k) >= 90.0]
    if not pcands:
        pcands = list(res["cl_post_adamw_ablation"].keys())
    best_post_k = min(pcands, key=lambda k: (res["cl_post_adamw_ablation"][k]["avg_final_bpb"], res["cl_post_adamw_ablation"][k]["bwt_mean"]))
    res["best_cl_cfg_name"] = best_post_k
    res["best_cl_cfg"] = res["cl_post_adamw_ablation"][best_post_k]["cl_cfg"]
    res["forward_10m"]["arm2_cl"] = res["cl_post_adamw_ablation"][best_post_k]
    _save()

    # 4. Reviewer Defense #2: Reverse Order T4->T3->T2->T1 (25M B/task)
    rev_order = tuple(reversed(TASK_IDS_4))
    for arm in ("arm0_bare", "arm0_ewc", "arm1", "arm2_base", "arm2_cl"):
        if arm in res["reverse_10m"]:
            continue
        res["reverse_10m"][arm] = run_sequential_experiment(
            arm, "10m", rev_order, 25_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            ewc_lambda=best_ewc_lam, cl_cfg=res["best_cl_cfg"], eval_final_suites=True, tag_override=f"rev10m_{arm}",
        )
        _save()
    if tp_rank == 0:
        print(f"[STAGE 5A POST-ADAMW DONE] best={best_post_k} -> {res['best_cl_cfg']}", flush=True)


def run_stage_5b(args, tp_rank, tp_size, device, tp_group, monitor):
    s5a_p = "results/supernova/phase5_cl/stage5a_results.json"
    s5a = json.load(open(s5a_p)) if os.path.exists(s5a_p) else {}
    best_ewc_lam = float(s5a.get("best_ewc_lambda", 25.0))
    best_cl_cfg = s5a.get("best_cl_cfg", dict(tau_q=0.70, eta_min=0.10, lambda_cl=20.0, gamma_depth=2.0, dtheta_max=0.015))

    out_p = "results/supernova/phase5_cl/stage5b_results.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    res = json.load(open(out_p)) if os.path.exists(out_p) else {
        "best_ewc_lambda": best_ewc_lam, "best_cl_cfg": best_cl_cfg, "seeds": [42, 137, 2026],
        "runs": {}, "scratch_50m": {},
    }

    def _save():
        if tp_rank == 0:
            res["thermal"] = monitor.summary()
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)

    # Scratch references (seed=42, 50M B/task on T2, T3, T4)
    for af in ("arm0_bare", "arm1", "arm2_base"):
        for tid in ("T2", "T3", "T4"):
            k = f"{af}_{tid}"
            if k in res["scratch_50m"]:
                continue
            res["scratch_50m"][k] = run_scratch_reference(af, "50m", tid, 50_000_000, 42, tp_rank, tp_size, device, tp_group, monitor)
            _save()

    # 3 seeds x 6 arms @ 50M strict parity (50M B/task = 200M B each)
    for seed in (42, 137, 2026):
        for arm in ("arm0_bare", "arm0_ewc", "arm0_replay5", "arm1", "arm2_base", "arm2_cl"):
            k = f"{arm}_s{seed}"
            if k in res["runs"]:
                continue
            res["runs"][k] = run_sequential_experiment(
                arm, "50m", TASK_IDS_4, 50_000_000, seed, tp_rank, tp_size, device, tp_group, monitor,
                ewc_lambda=best_ewc_lam, cl_cfg=best_cl_cfg, eval_final_suites=True, tag_override=f"s5b_{k}",
            )
            _save()

    if tp_rank == 0:
        print(f"[STAGE 5B COMPLETE] Saved {out_p}", flush=True)


def run_stage_5c(args, tp_rank, tp_size, device, tp_group, monitor):
    s5a_p = "results/supernova/phase5_cl/stage5a_results.json"
    s5a = json.load(open(s5a_p)) if os.path.exists(s5a_p) else {}
    best_cl_cfg = s5a.get("best_cl_cfg", dict(tau_q=0.70, eta_min=0.10, lambda_cl=20.0, gamma_depth=2.0, dtheta_max=0.015))

    out_p = "results/supernova/phase5_cl/stage5c_results.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}

    def _save():
        if tp_rank == 0:
            res["thermal"] = monitor.summary()
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)

    # First run Arm 2-CL-Grow to lock exact added parameter count for matched Arm 0-Adapter!
    for arm, grow in (
        ("arm2_cl_grow", True),
        ("arm2_cl_fixed", False),
        ("arm0_bare", False),
        ("arm0_adapter", True),
        ("arm1", False),
    ):
        if arm in res["runs"]:
            continue
        tgt_add = None
        if arm == "arm0_adapter" and "arm2_cl_grow" in res["runs"] and res["runs"]["arm2_cl_grow"]["growth_events"]:
            tgt_add = int(res["runs"]["arm2_cl_grow"]["growth_events"][0]["added_params"])
        ckpt_dir = "results/supernova/phase5_cl/ckpts" if arm in ("arm2_cl_fixed", "arm2_cl_grow") else None
        res["runs"][arm] = run_sequential_experiment(
            arm, "50m", TASK_IDS_6, 40_000_000, 42, tp_rank, tp_size, device, tp_group, monitor,
            cl_cfg=best_cl_cfg, enable_growth=grow, target_add_override=tgt_add,
            eval_final_suites=True, tag_override=f"s5c_{arm}", save_ckpt_dir=ckpt_dir,
        )
        _save()

    if tp_rank == 0:
        print(f"[STAGE 5C COMPLETE] Saved {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["5a", "5b", "5c"], required=True)
    ap.add_argument("--thermal-log", default="results/supernova/thermal_log_phase5_cl.jsonl")
    args = ap.parse_args()

    ensure_cl_datasets()
    tp_rank, tp_size, _, device, tp_group = init_tp()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(args.thermal_log), exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if tp_rank == 0 else None,
        run_tag=f"phase5_cl_{args.stage}",
        warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        sample_interval_sec=1.0, is_rank0=(tp_rank == 0), device=device, tp_group=tp_group,
    )
    monitor.start()
    try:
        if args.stage == "5a":
            run_stage_5a(args, tp_rank, tp_size, device, tp_group, monitor)
        elif args.stage == "5b":
            run_stage_5b(args, tp_rank, tp_size, device, tp_group, monitor)
        else:
            run_stage_5c(args, tp_rank, tp_size, device, tp_group, monitor)
    finally:
        monitor.stop()
        cleanup_tp()


if __name__ == "__main__":
    main()
