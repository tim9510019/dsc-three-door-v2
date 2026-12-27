"""Phase 4 SUPERNOVA-DP Unified Dual-GPU TP=2 Experiment Driver (<90°C Thermal Guard).

Stages:
  --stage 4a : 10M Surprise Threshold tau Pareto Sweep (5 dynamic taus + dp_static)
               Auto-calibrates surprise quantiles after brief warmup so C spans ~2x..5x.
  --stage 4c : Full Phase 4 Showdown (resumable per run!):
               - 50M 1-Epoch (200M Bytes): dp_static, supernova_dp, supernova_dp_arm2
               - 50M 4-Epoch (1B Bytes):   supernova_dp_50m_1b
               - 165M 1-Epoch (250M Bytes): dp_static_165m, supernova_dp_165m
               - S1 (10M & 50M closed-loop 2..16-hop) & S2 (10M Domain B analogy)
               - S3 (50M prune_50 = 100 MB) cost-curve reversal check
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
_KPI = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-kpi-evaluator", "scripts"))
_ZT = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-zero-tail-symmetry", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER, _KPI, _ZT):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader, evaluate_bpb
from run_s1_s2_s4_benchmark import (
    _compute_ece,
    _eval_closed_loop_rollout,
    _hop_half_life,
    _load_jsonl,
    _make_rollout_batch,
    _roc_auc,
)
from run_s3_longtail_pruning import eval_tail_only_bpb
from supernova_dp_models import AscentSandwichDP, SupernovaDPModel, build_dp_model
from supernova_models import FermatHarmonicCodec
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, save_tp_checkpoint, sync_replicated_grads


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _make_dp_optimizer(model: SupernovaDPModel, lr: float, weight_decay: float = 1e-2):
    main_p = [p for n, p in model.named_parameters() if "logit_scale" not in n]
    scale_p = [p for n, p in model.named_parameters() if "logit_scale" in n]
    return torch.optim.AdamW(
        [
            {"params": main_p, "lr": lr},
            {"params": scale_p, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )


@torch.no_grad()
def eval_dp_compression_by_domain(model: SupernovaDPModel, loader: AlignedCorpusLoader, device: torch.device, n_batches: int = 2) -> Dict[str, float]:
    model.eval()
    out = {}
    for dn in loader.domain_names:
        tot_b, tot_p = 0, 0
        for _ in range(n_batches):
            b = loader.get_byte_batch(device, batch_size=16, domain=dn, window_bytes=1024)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tele = model(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], return_telemetry=True)
            tot_b += b["raw_bytes"]
            tot_p += tele["n_patches"]
        out[dn] = round(tot_b / max(1, tot_p), 3)
    out["overall"] = round(float(np.mean(list(out.values()))), 3)
    model.train()
    return out


@torch.no_grad()
def _score_span_nll_dp(model: SupernovaDPModel, raw_bytes: bytes, device: torch.device, is_utf8: bool = True, apply_utf8_mask: bool = True, temp_override: Optional[float] = None, target_start_byte: Optional[int] = None):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int64)
    if len(arr) < 2:
        return 0.0, 1, 0.0, 1
    st = FermatHarmonicCodec.compute_utf8_states_np(arr) if is_utf8 else np.zeros_like(arr)
    x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
    y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
    si = torch.from_numpy(st[:-1]).unsqueeze(0).to(device)
    st_t = torch.from_numpy(st[1:]).unsqueeze(0).to(device)
    fl = torch.tensor([is_utf8], dtype=torch.bool, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x, utf8_s_in=si, utf8_s_target=st_t, is_utf8_text=fl, apply_utf8_mask=apply_utf8_mask, temp_override=temp_override)
    start = 0 if target_start_byte is None else max(0, target_start_byte - 1)
    ls = logits[:, start:, :].float()
    ys = y[:, start:]
    nll = F.cross_entropy(ls.reshape(-1, 257), ys.reshape(-1), reduction="sum").item()
    corr = (ls.argmax(dim=-1) == ys).float().sum().item()
    return float(nll), int(ys.numel()), float(corr), int(ys.numel())


def eval_dp_full_kpis(
    model: SupernovaDPModel,
    corpus_dir: str,
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    monitor: DualGPUThermalMonitor,
    run_name: str,
    train_summary: dict,
) -> dict:
    """Complete 6-dim KPI audit for a trained SupernovaDPModel checkpoint."""
    ln2 = math.log(2.0)
    model.eval()
    test_lo = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=1024, batch_size=32, seed=2026)

    # Dim 1: Test BPB (masked & unmasked), 4B OOV, UTF-8 10K closure, Same-Prefix
    bpb_res = evaluate_bpb(model, "arm1", test_lo, device, num_batches=20, batch_size=32, window_bytes=1024, by_domain=True, apply_utf8_mask=True)
    bpb_unm = evaluate_bpb(model, "arm1", test_lo, device, num_batches=10, batch_size=32, window_bytes=1024, by_domain=True, apply_utf8_mask=False)
    comp_dom = eval_dp_compression_by_domain(model, test_lo, device, n_batches=2)

    oov_items = _load_jsonl(os.path.join(corpus_dir, "eval_suites", "test_4byte_oov.jsonl"))[:150]
    onll, ob, oc, ot = 0.0, 0, 0.0, 0
    for it in oov_items:
        pb = len(it["prompt"].encode("utf-8"))
        n, nb, c, tot = _score_span_nll_dp(model, it["full"].encode("utf-8"), device, True, True, target_start_byte=pb)
        onll += n; ob += nb; oc += c; ot += tot

    # UTF-8 legal closure (batched, equal byte-length prompts!)
    prompts = ["台灣杉三號超級", "自然語言與幾何", "數學證明與程式", "高頻金融資料流"]
    n_ok, n_steps = 0, 0
    B_u = 25
    cur_list = [list(prompts[i % len(prompts)].encode("utf-8")) for i in range(B_u)]
    min_pl = min(len(x) for x in cur_list)
    cur_list = [x[:min_pl] for x in cur_list]
    cur = torch.tensor(cur_list, dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(40):
            s_np = FermatHarmonicCodec.compute_utf8_states_np(cur.cpu().numpy())
            st = torch.from_numpy(s_np).to(device)
            # Target FSM state at last position t is the state AFTER consuming cur[:, t]!
            b_last = cur[:, -1]
            s_last = st[:, -1]
            nxt_s0 = torch.where((b_last <= 191) | (b_last == 256), 0,
                     torch.where(b_last <= 223, 1,
                     torch.where(b_last <= 239, 2, 3)))
            s_after_last = torch.where(s_last == 0, nxt_s0, torch.clamp(s_last - 1, min=0))
            st_tgt = st.clone()
            st_tgt[:, -1] = s_after_last
            fl = torch.ones((B_u,), dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(cur, utf8_s_in=st, utf8_s_target=st_tgt, is_utf8_text=fl, apply_utf8_mask=True)[:, -1, :]
            nxt = lg.argmax(dim=-1)
            nxt = torch.where(nxt == 256, torch.full_like(nxt, 32), nxt)
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
            n_steps += B_u
        for bi in range(B_u):
            raw_b = bytes([int(x) for x in cur[bi].cpu().tolist() if x < 256])
            valid = False
            for drop in range(min(4, len(raw_b))):
                try:
                    (raw_b if drop == 0 else raw_b[:-drop]).decode("utf-8")
                    valid = True
                    break
                except UnicodeDecodeError:
                    continue
            if valid:
                n_ok += 1
    utf8_closure_pct = round(100.0 * n_ok / B_u, 2)

    # Same-prefix accuracy (pos vs neg NLL given shared prefix)
    sp_items = _load_jsonl(os.path.join(corpus_dir, "eval_suites", "test_same_prefix.jsonl"))[:100]
    sp_c, sp_t = 0.0, 0
    for it in sp_items:
        pb = len(it["prefix"].encode("utf-8"))
        n_pos, _, _, _ = _score_span_nll_dp(model, (it["prefix"] + it["pos"]).encode("utf-8"), device, True, True, target_start_byte=pb)
        n_neg, _, _, _ = _score_span_nll_dp(model, (it["prefix"] + it["neg"]).encode("utf-8"), device, True, True, target_start_byte=pb)
        sp_c += 1.0 if n_pos < n_neg else 0.0
        sp_t += 1

    # Dim 2: End-to-end 100x Black Swan Hourglass retention & Krein drift
    b_bs = test_lo.get_byte_batch(device, batch_size=4, window_bytes=128)
    black_swan = model.forward_black_swan_probe(b_bs["input_ids"], b_bs["utf8_s_in"], b_bs["is_utf8_text"], spike_t=32, spike_mult=100.0)

    # Quick No-Clip + 3x LR stability check (20 steps on a temporary LR snapshot)
    # Restore weights cleanly after checking so checkpoint stays untouched
    saved_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt_tmp = _make_dp_optimizer(model, lr=train_summary["lr"] * 3.0)
    model.train()
    surv = 0
    for _ in range(20):
        b_s = test_lo.get_byte_batch(device, batch_size=4, window_bytes=256)
        opt_tmp.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_s, _ = model.compute_loss(b_s["input_ids"], b_s["targets"], b_s["utf8_s_in"], b_s["utf8_s_target"], b_s["is_utf8_text"])
        if not torch.isfinite(loss_s):
            break
        loss_s.backward()
        if tp_size > 1:
            sync_replicated_grads(model, tp_group)
        opt_tmp.step()
        surv += 1
    model.load_state_dict(saved_w)
    del saved_w, opt_tmp
    model.eval()
    nan_survival_pct = round(100.0 * surv / 20.0, 1)

    # Dim 4: NIAH 1K / 4K / 16K & Length Extrapolation 1K -> 4K / 8K
    niah_items = _load_jsonl(os.path.join(corpus_dir, "eval_suites", "test_niah_grid.jsonl"))
    niah_sum = {}
    for L in (1024, 4096, 16384):
        sub = [x for x in niah_items if x["length_bucket"] == L]
        an, ab, ac, at = 0.0, 0, 0.0, 0
        for it in sub:
            pb = len(it["context"].encode("utf-8"))
            n, nb, c, tot = _score_span_nll_dp(model, (it["context"] + it["target"]).encode("utf-8"), device, True, True, target_start_byte=pb)
            an += n; ab += nb; ac += c; at += tot
        niah_sum[str(L)] = {"acc_pct": round(ac / max(1, at) * 100.0, 2), "target_bpb": round(an / max(1, ab * ln2), 4)}
    extrap = {}
    for W in (1024, 4096, 8192):
        lo_e = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=W, batch_size=4 if W == 8192 else 8, seed=314)
        extrap[str(W)] = evaluate_bpb(model, "arm1", lo_e, device, num_batches=4, batch_size=4 if W == 8192 else 8, window_bytes=W, by_domain=False)["overall_bpb"]

    # Dim 5: OOD refusal AUROC + Krein drift
    ood_items = _load_jsonl(os.path.join(corpus_dir, "eval_suites", "test_ood_refusal.jsonl"))
    yt, ys = [], []
    krein_drifts = []
    for it in ood_items:
        arr = np.frombuffer(it["text"].encode("utf-8"), dtype=np.uint8).astype(np.int64)
        if len(arr) < 4:
            continue
        st = FermatHarmonicCodec.compute_utf8_states_np(arr)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
        si = torch.from_numpy(st).unsqueeze(0).to(device)
        fl = torch.tensor([True], device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, tele = model(x, utf8_s_in=si, utf8_s_target=si, is_utf8_text=fl, return_telemetry=True)
        rr = tele["raw_res"].float()
        t2 = torch.topk(rr, k=2, dim=-1).values
        ys.append(-float((t2[..., 0] - t2[..., 1]).mean().item()))
        yt.append(int(it["is_ood"]))
        krein_drifts.append(abs(tele["energies"][-1][2] - tele["energies"][0][2]))
    ood_auroc = round(_roc_auc(yt, ys), 4)

    # Dim 6: Cross-Modal Joint BPB (matches eval_all_kpis.py exact schema)
    cm_meta_p = os.path.join(corpus_dir, "eval_suites", "test_cross_modal_meta.json")
    cm_bin_p = os.path.join(corpus_dir, "eval_suites", "test_cross_modal.bin")
    cm_bpbs = {}
    cm_tot_nll, cm_tot_bytes = 0.0, 0
    if os.path.exists(cm_meta_p) and os.path.exists(cm_bin_p):
        cm_meta = json.load(open(cm_meta_p, "r", encoding="utf-8"))
        cm_raw = open(cm_bin_p, "rb").read()
        for seg in cm_meta["segments"]:
            s_bytes = cm_raw[seg["start"]:seg["end"]]
            n_ch = min(8, len(s_bytes) // 1024)
            s_nll, s_nb = 0.0, 0
            for ci in range(n_ch):
                ch = s_bytes[ci * 1024:(ci + 1) * 1024]
                n, nb, _, _ = _score_span_nll_dp(model, ch, device, bool(seg["is_utf8"]), False)
                s_nll += n; s_nb += nb
            cm_bpbs[seg["name"]] = round(s_nll / max(1, s_nb * ln2), 4)
            cm_tot_nll += s_nll; cm_tot_bytes += s_nb
    cm_joint = round(cm_tot_nll / max(1, cm_tot_bytes * ln2), 4) if cm_tot_bytes > 0 else None

    return {
        "run_name": run_name,
        "training_summary": train_summary,
        "compression_by_domain": comp_dom,
        "dim1": {
            "test_bpb_overall": bpb_res["overall_bpb"],
            "test_bpb_by_domain": bpb_res["by_domain"],
            "test_bpb_unmasked_overall": bpb_unm["overall_bpb"],
            "oov_4byte_bpb": round(onll / max(1, ob * ln2), 4),
            "oov_4byte_acc_pct": round(oc / max(1, ot) * 100.0, 2),
            "utf8_closure_pct": utf8_closure_pct,
            "same_prefix_acc_pct": round(sp_c / max(1, sp_t) * 100.0, 2),
        },
        "dim2": {
            "no_clip_3x_lr_survival_pct": nan_survival_pct,
            "black_swan_100x": black_swan,
        },
        "dim4": {
            "niah_summary": niah_sum,
            "length_extrapolation_bpb": extrap,
            "extrap_delta_1k_to_4k": round(extrap["4096"] - extrap["1024"], 5),
            "extrap_delta_1k_to_8k": round(extrap["8192"] - extrap["1024"], 5),
        },
        "dim5": {
            "ood_auroc": ood_auroc,
            "krein_drift_mean": round(float(np.mean(krein_drifts)), 5) if krein_drifts else 0.0,
        },
        "dim6": {
            "cross_modal_joint_bpb": cm_joint,
            "cross_modal_by_modality": cm_bpbs,
        },
    }


def train_dp_run(
    run_tag: str,
    scale: str,
    mode: str,
    tau: float,
    is_arm2: bool,
    corpus_dir: str,
    out_dir: str,
    target_bytes: int,
    batch_size: int,
    window_bytes: int,
    lr: float,
    use_reversible: bool,
    eval_every_steps: int,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    tp_group,
    monitor: DualGPUThermalMonitor,
    seed: int = 42,
    save_ckpt: bool = True,
    static_utf8_len: int = 3,
    static_bin_len: int = 4,
) -> Tuple[SupernovaDPModel, dict]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    is_rank0 = (tp_rank == 0)
    if is_rank0:
        os.makedirs(out_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    model = build_dp_model(
        scale=scale, mode=mode, tau=tau, use_triton=True, use_reversible=use_reversible,
        tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        static_utf8_len=static_utf8_len, static_bin_len=static_bin_len,
    ).to(device)
    n_params = count_unique_global_params(model, tp_size)
    steps = max(4, math.ceil(target_bytes / (batch_size * window_bytes)))
    warmup = max(2, int(0.05 * steps))

    if is_arm2:
        eng = AscentSandwichDP(model, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=True, tp_group=tp_group)
        opt = None
    else:
        eng = None
        opt = _make_dp_optimizer(model, lr=lr, weight_decay=1e-2)

    tr_lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    val_lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=window_bytes, batch_size=32, seed=seed + 1000)

    metrics_fp = open(os.path.join(out_dir, "metrics.jsonl"), "w", encoding="utf-8") if is_rank0 else None
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.monotonic()
    cool_sec = 0.0
    bytes_seen = 0
    best_val = 999.0
    best_state = None
    nan_cnt = 0
    comp_hist = []

    if is_rank0:
        print(f"\n=== START {run_tag} | {scale} {mode} arm2={is_arm2} rev={use_reversible} tau={tau:.3f} | "
              f"params={n_params:,} | steps={steps} | target={target_bytes/1e6:.1f}MB | lr={lr} ===", flush=True)

    for s in range(1, steps + 1):
        cool_sec += monitor.check_and_enforce(s)
        cur_lr = _cosine_lr(s - 1, steps, lr, warmup)
        b = tr_lo.get_byte_batch(device)
        if is_arm2:
            eng.set_lr(cur_lr, min(0.25, cur_lr * 40.0))
            st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(s == 1))
            loss_v = st["loss"]
            comp_hist.append(st["compression_ratio"])
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, aux_l, meta = model.forward(
                    b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"],
                    is_utf8_text=b["is_utf8_text"], return_aux=True,
                )
                main_l = F.cross_entropy(logits.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                loss = main_l + (model.cfg.aux_loss_weight * F.cross_entropy(aux_l.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100) if aux_l is not None else 0.0)
            if not torch.isfinite(loss):
                nan_cnt += 1
                continue
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(model, tp_group)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_v = float(main_l.item())
            comp_hist.append(float(b["raw_bytes"]) / float(max(1, meta["n_patches"])))
        bytes_seen += b["raw_bytes"]

        if s == 1 or s % eval_every_steps == 0 or s == steps:
            val_res = evaluate_bpb(model, "arm1", val_lo, device, num_batches=10, batch_size=32, window_bytes=window_bytes, by_domain=True)
            vb = val_res["overall_bpb"]
            if vb < best_val:
                best_val = vb
            active_s = max(1e-6, time.monotonic() - t_wall0 - cool_sec)
            c_avg = float(np.mean(comp_hist[-min(20, len(comp_hist)):]))
            row = {
                "step": s, "raw_bytes": bytes_seen, "active_sec": round(active_s, 2),
                "train_bpb": round(loss_v / math.log(2.0), 5), "val_bpb": vb,
                "val_by_domain": val_res["by_domain"], "compression_C": round(c_avg, 3),
                "kbs": round(bytes_seen / active_s / 1000.0, 1), "lr": round(cur_lr, 6),
            }
            if is_rank0:
                metrics_fp.write(json.dumps(row) + "\n"); metrics_fp.flush()
                print(f"[{run_tag:22s}] {s:4d}/{steps} | {bytes_seen/1e6:6.1f}MB | act={active_s:6.1f}s | "
                      f"tr={row['train_bpb']:.4f} val={vb:.4f} | C={c_avg:.2f}x | {row['kbs']:.1f} KB/s", flush=True)

    active_sec = max(1e-6, time.monotonic() - t_wall0 - cool_sec)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    if metrics_fp is not None:
        metrics_fp.close()

    # Final Val BPB + per-domain C
    final_val = evaluate_bpb(model, "arm1", val_lo, device, num_batches=15, batch_size=32, window_bytes=window_bytes, by_domain=True)
    comp_dom = eval_dp_compression_by_domain(model, val_lo, device, n_batches=2)
    summary = {
        "run_tag": run_tag, "scale": scale, "mode": mode, "tau": round(float(tau), 4),
        "is_arm2": is_arm2, "use_reversible": use_reversible, "n_params": n_params,
        "lr": lr, "batch_size": batch_size, "window_bytes": window_bytes,
        "total_steps": steps, "raw_bytes_seen": bytes_seen,
        "active_compute_sec": round(active_sec, 2), "cooldown_sec": round(cool_sec, 2),
        "avg_bytes_per_sec": round(bytes_seen / active_sec, 1),
        "avg_kbs": round(bytes_seen / active_sec / 1000.0, 1),
        "peak_vram_gb_per_gpu": round(peak_vram, 3),
        "final_val_bpb": final_val["overall_bpb"], "best_val_bpb": round(best_val, 5),
        "final_val_bpb_by_domain": final_val["by_domain"],
        "avg_compression_C": round(float(np.mean(comp_hist)), 3),
        "compression_by_domain": comp_dom,
        "nan_count": nan_cnt,
    }
    if is_rank0:
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    if save_ckpt:
        save_tp_checkpoint(os.path.join(out_dir, "ckpt_final.pt"), model, summary, tp_rank=tp_rank, tp_size=tp_size)
    return model, summary


def _calibrate_surprise_quantiles(corpus_dir: str, device: torch.device, tp_rank: int, tp_size: int, tp_group) -> List[float]:
    """Briefly warm up a 10M model (25 steps) and read empirical surprise quantiles for C in ~[2x..5x]."""
    torch.manual_seed(42)
    m = build_dp_model(scale="10m", mode="dynamic", tau=0.0, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    opt = _make_dp_optimizer(m, lr=0.005)
    lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=1024, batch_size=64, seed=42)
    for _ in range(25):
        b = lo.get_byte_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
        loss.backward()
        if tp_size > 1:
            sync_replicated_grads(m, tp_group)
        opt.step()
    m.eval()
    surp_vals = []
    lo_v = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=1024, batch_size=32, seed=99)
    with torch.no_grad():
        for dn in lo_v.domain_names:
            b = lo_v.get_byte_batch(device, domain=dn)
            B, T = b["input_ids"].shape
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_p, _ = m._run_frontend(b["input_ids"], b["utf8_s_in"])
                rr = m._aux_raw_resonance_detached_p(u_p, b["utf8_s_target"]).float()
                aux_l = rr * m.aux_logit_scale.detach().clamp(min=0.5, max=100.0)
                mask = m.codec.get_utf8_valid_mask(b["utf8_s_target"])
                bin_m = torch.ones_like(mask); bin_m[:, :, 256] = False
                eff = torch.where(b["is_utf8_text"].view(B, 1, 1).bool(), mask, bin_m)
                aux_l = aux_l.masked_fill(~eff, -1e4)
            log_p = F.log_softmax(aux_l.float(), dim=-1)
            H_pred = -(log_p.exp() * log_p).sum(dim=-1)
            I_real = torch.zeros_like(H_pred)
            I_real[:, 1:] = -torch.gather(log_p[:, :-1, :], -1, b["input_ids"][:, 1:].clamp(0, 256).unsqueeze(-1)).squeeze(-1)
            s_raw = 0.6 * H_pred + 0.4 * I_real
            t_cnt = torch.arange(1, T + 1, device=device, dtype=torch.float32).unsqueeze(0)
            mu_s = torch.cumsum(s_raw, dim=1) / t_cnt
            var_s = (torch.cumsum(s_raw.pow(2), dim=1) / t_cnt - mu_s.pow(2)).clamp_min(0.0)
            sig_s = torch.sqrt(var_s) + 0.30
            z_s = (s_raw - mu_s) / sig_s
            surp_vals.append(z_s.reshape(-1).cpu().numpy())
    all_s = np.concatenate(surp_vals)
    # Quantiles q in [0.55, 0.68, 0.78, 0.86, 0.93] -> domain-invariant Z-score thresholds!
    taus = [round(float(np.quantile(all_s, q)), 4) for q in (0.55, 0.68, 0.78, 0.86, 0.93)]
    del m, opt
    torch.cuda.empty_cache()
    if tp_rank == 0:
        print(f"[CALIB] Causal Z-scored Shannon surprise quantiles q=(.55,.68,.78,.86,.93) -> taus={taus}", flush=True)
    return taus


def run_stage_4a(args, tp_rank, tp_size, device, tp_group, monitor):
    out_root = "results/supernova/phase4_dp"
    os.makedirs(out_root, exist_ok=True)
    taus = _calibrate_surprise_quantiles(args.corpus_dir, device, tp_rank, tp_size, tp_group)
    runs = {}

    # 1. DP-Static ablation (static_utf8_len=3, static_bin_len=4 -> C ~ 3.3-3.6x, zero over-packing!)
    m_s, sum_s = train_dp_run(
        "dp_static_10m", "10m", "static", 0.0, False, args.corpus_dir,
        os.path.join(out_root, "stage4a", "dp_static_10m"),
        target_bytes=50_000_000, batch_size=128, window_bytes=1024, lr=0.006,
        use_reversible=False, eval_every_steps=95,
        tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
        monitor=monitor, save_ckpt=False, static_utf8_len=3, static_bin_len=4,
    )
    runs["dp_static_10m"] = sum_s
    del m_s; torch.cuda.empty_cache()

    # 2. 5-point dynamic tau sweep
    for idx, tau in enumerate(taus):
        tag = f"dp_dyn_tau{idx}"
        m_d, sum_d = train_dp_run(
            tag, "10m", "dynamic", tau, False, args.corpus_dir,
            os.path.join(out_root, "stage4a", tag),
            target_bytes=50_000_000, batch_size=128, window_bytes=1024, lr=0.006,
            use_reversible=False, eval_every_steps=95,
            tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
            monitor=monitor, save_ckpt=False,
        )
        runs[tag] = sum_d
        del m_d; torch.cuda.empty_cache()

    # Pick Pareto-optimal tau*: best Val BPB among runs with C >= 3.2 (fallback highest C)
    dyn_list = [v for k, v in runs.items() if k.startswith("dp_dyn_")]
    cands = [v for v in dyn_list if v["avg_compression_C"] >= 3.2]
    best = min(cands, key=lambda x: x["final_val_bpb"]) if cands else min(dyn_list, key=lambda x: x["final_val_bpb"])
    res = {
        "calibrated_taus": taus,
        "runs": runs,
        "selected_tau_star": best["tau"],
        "selected_run": best["run_tag"],
        "selected_val_bpb": best["final_val_bpb"],
        "selected_compression_C": best["avg_compression_C"],
        "thermal": monitor.summary(),
    }
    if tp_rank == 0:
        with open(os.path.join(out_root, "stage4a_pareto_10m.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"\n[STAGE 4A DONE] Selected tau*={best['tau']} ({best['run_tag']}): val={best['final_val_bpb']:.4f}, C={best['avg_compression_C']:.2f}x, {best['avg_kbs']:.1f} KB/s", flush=True)


def _train_and_eval_s1(mode: str, is_arm2: bool, scale: str, tau: float, steps: int, lr: float, tp_rank, tp_size, device, tp_group, monitor, tag: str) -> dict:
    tr = _load_jsonl("data/supernova_zero_tail/s1_rollout/train.jsonl")
    te = []
    for _h in (2, 4, 6, 8, 12, 16):
        te.extend(_load_jsonl(f"data/supernova_zero_tail/s1_rollout/test_h{_h}.jsonl"))
    ood = _load_jsonl("data/supernova_zero_tail/s1_rollout/s1_ood_ece.jsonl")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    m = build_dp_model(scale=scale, mode=mode, tau=tau, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    m.cfg.aux_loss_weight = 0.0
    bs = 64 if scale == "10m" else 32
    eng = AscentSandwichDP(m, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=True, tp_group=tp_group) if is_arm2 else None
    opt = None if is_arm2 else _make_dp_optimizer(m, lr=lr)
    rng = np.random.default_rng(42)
    t0 = time.monotonic(); cool = 0.0
    for s in range(1, steps + 1):
        cool += monitor.check_and_enforce(s)
        cur_lr = _cosine_lr(s - 1, steps, lr, max(10, steps // 20))
        idx = rng.integers(0, len(tr), size=bs)
        x, y = _make_rollout_batch([tr[int(i)] for i in idx], device)
        st = torch.zeros_like(x); fl = torch.ones((bs,), dtype=torch.bool, device=device)
        if is_arm2:
            eng.set_lr(cur_lr, min(0.25, cur_lr * 40.0))
            eng.step(x, y, st, st, fl, apply_utf8_mask=False, verify_cut=(s == 1))
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(x, utf8_s_in=st, utf8_s_target=st, is_utf8_text=fl, apply_utf8_mask=False)
                loss = F.cross_entropy(lg.float().reshape(-1, 257), y.reshape(-1), ignore_index=-100)
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(m, tp_group)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    active_s = round(time.monotonic() - t0 - cool, 1)

    # Strict closed-loop autoregressive rollout (2, 4, 6, 8, 12, 16-hop)
    m.eval()
    hops_out = {}
    h_accs = {}
    for h in (2, 4, 6, 8, 12, 16):
        grp = [r for r in te if int(r["hops"]) == h][:200]
        ok_chain, ok_node, tot_node = 0, 0, 0
        for st_i in range(0, len(grp), 50):
            ch = grp[st_i:st_i + 50]
            B = len(ch)
            cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
            ok = np.ones(B, dtype=bool)
            for k in range(h):
                if k > 0:
                    op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                    cur = torch.cat([cur, op_t], dim=1)
                preds = []
                for _ in range(2):
                    st0 = torch.zeros_like(cur); fl0 = torch.ones((B,), dtype=torch.bool, device=device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = m(cur, utf8_s_in=st0, utf8_s_target=st0, is_utf8_text=fl0, apply_utf8_mask=False)[:, -1, :128]
                    tk = lg.argmax(dim=-1)
                    preds.append(tk.cpu().numpy())
                    cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                pm = np.stack(preds, axis=1)
                for i, r in enumerate(ch):
                    tot_node += 1
                    if bytes(pm[i].tolist()).decode("ascii", errors="ignore") == r["states"][k + 1]:
                        ok_node += 1
                    else:
                        ok[i] = False
            ok_chain += int(ok.sum())
        acc = round(ok_chain / max(1, len(grp)) * 100.0, 2)
        hops_out[str(h)] = {"acc_pct": acc, "step_acc_pct": round(ok_node / max(1, tot_node) * 100.0, 2), "n_correct": ok_chain, "n_total": len(grp)}
        h_accs[str(h)] = acc

    # OOD AUROC & ECE
    yt, ys, cf, cr = [], [], [], []
    for r in ood:
        raw = np.frombuffer(r["text"].encode("ascii", errors="replace"), dtype=np.uint8).clip(0, 127).astype(np.int64)
        x = torch.from_numpy(raw).unsqueeze(0).to(device)
        st0 = torch.zeros_like(x); fl0 = torch.tensor([True], device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, tele = m(x, utf8_s_in=st0, utf8_s_target=st0, is_utf8_text=fl0, apply_utf8_mask=False, return_telemetry=True)
        rr = tele["raw_res"].float()
        t2 = torch.topk(rr, k=2, dim=-1).values
        ys.append(-float((t2[..., 0] - t2[..., 1]).mean().item()))
        cf.append(float(F.softmax(lg[:, -1, :128].float(), dim=-1).max().item()))
        yt.append(int(r["is_unanswerable"]))
        cr.append(1 - int(r["is_unanswerable"]))
    del m, opt, eng; torch.cuda.empty_cache()
    res = {
        "tag": tag, "scale": scale, "mode": mode, "is_arm2": is_arm2, "active_sec": active_s,
        "s1a_hops": hops_out, "h50_hops": _hop_half_life(h_accs),
        "s1a_ood_ece": {"ood_auroc": round(_roc_auc(yt, ys), 4), "ood_ece": round(_compute_ece(cf, cr), 4)},
    }
    if tp_rank == 0:
        print(f"[S1 {tag:22s}] 2/4/8/12/16h = {hops_out['2']['acc_pct']}/{hops_out['4']['acc_pct']}/{hops_out['8']['acc_pct']}/{hops_out['12']['acc_pct']}/{hops_out['16']['acc_pct']}% | H50={res['h50_hops']} | OOD={res['s1a_ood_ece']['ood_auroc']}", flush=True)
    return res


def _train_and_eval_s2(mode: str, is_arm2: bool, tau: float, steps: int, lr: float, tp_rank, tp_size, device, tp_group, monitor, tag: str) -> dict:
    tr = _load_jsonl("data/supernova_zero_tail/s2_analogy_v2/train.jsonl")
    te_a = _load_jsonl("data/supernova_zero_tail/s2_analogy_v2/test_A_2to4.jsonl")
    te_b24 = _load_jsonl("data/supernova_zero_tail/s2_analogy_v2/test_B_2to4.jsonl")
    te_b68 = _load_jsonl("data/supernova_zero_tail/s2_analogy_v2/test_B_6to8.jsonl")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    m = build_dp_model(scale="10m", mode=mode, tau=tau, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    m.cfg.aux_loss_weight = 0.0
    eng = AscentSandwichDP(m, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=True, tp_group=tp_group) if is_arm2 else None
    opt = None if is_arm2 else _make_dp_optimizer(m, lr=lr)
    rng = np.random.default_rng(42)
    t0 = time.monotonic(); cool = 0.0
    for s in range(1, steps + 1):
        cool += monitor.check_and_enforce(s)
        cur_lr = _cosine_lr(s - 1, steps, lr, max(10, steps // 20))
        idx = rng.integers(0, len(tr), size=64)
        x, y = _make_rollout_batch([tr[int(i)] for i in idx], device)
        st = torch.zeros_like(x); fl = torch.ones((64,), dtype=torch.bool, device=device)
        if is_arm2:
            eng.set_lr(cur_lr, min(0.25, cur_lr * 40.0))
            eng.step(x, y, st, st, fl, apply_utf8_mask=False, verify_cut=(s == 1))
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(x, utf8_s_in=st, utf8_s_target=st, is_utf8_text=fl, apply_utf8_mask=False)
                loss = F.cross_entropy(lg.float().reshape(-1, 257), y.reshape(-1), ignore_index=-100)
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(m, tp_group)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

    m.eval()
    def _eval_grp(rows):
        by_h = {}
        for r in rows:
            by_h.setdefault(int(r["hops"]), []).append(r)
        ok_tot, n_tot = 0, 0
        for h, grp in by_h.items():
            for st_i in range(0, len(grp), 50):
                ch = grp[st_i:st_i + 50]
                B = len(ch)
                cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                ok = np.ones(B, dtype=bool)
                for k in range(h):
                    if k > 0:
                        op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                        cur = torch.cat([cur, op_t], dim=1)
                    preds = []
                    for _ in range(2):
                        st0 = torch.zeros_like(cur); fl0 = torch.ones((B,), dtype=torch.bool, device=device)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = m(cur, utf8_s_in=st0, utf8_s_target=st0, is_utf8_text=fl0, apply_utf8_mask=False)[:, -1, :128]
                        tk = lg.argmax(dim=-1)
                        preds.append(tk.cpu().numpy())
                        cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                    pm = np.stack(preds, axis=1)
                    for i, r in enumerate(ch):
                        if bytes(pm[i].tolist()).decode("ascii", errors="ignore") != r["states"][k + 1]:
                            ok[i] = False
                ok_tot += int(ok.sum()); n_tot += B
        return round(ok_tot / max(1, n_tot) * 100.0, 2)

    a24, b24, b68 = _eval_grp(te_a), _eval_grp(te_b24), _eval_grp(te_b68)
    del m, opt, eng; torch.cuda.empty_cache()
    res = {
        "tag": tag, "mode": mode, "is_arm2": is_arm2, "active_sec": round(time.monotonic() - t0 - cool, 1),
        "acc_A_2to4_pct": a24, "acc_B_2to4_pct": b24, "acc_B_6to8_pct": b68,
        "analogy_transfer_ratio": round(b24 / max(1e-6, a24), 4),
        "analogy_extrap_ratio_6to8": round(b68 / max(1e-6, a24), 4),
    }
    if tp_rank == 0:
        print(f"[S2 {tag:22s}] A(2-4h)={a24}% | B(2-4h)={b24}% | B(6-8h)={b68}% (R={res['analogy_extrap_ratio_6to8']})", flush=True)
    return res


def run_stage_4c(args, tp_rank, tp_size, device, tp_group, monitor):
    out_root = "results/supernova/phase4_dp"
    os.makedirs(out_root, exist_ok=True)
    s4a_p = os.path.join(out_root, "stage4a_pareto_10m.json")
    if args.tau is not None:
        tau_star = args.tau
    elif os.path.exists(s4a_p):
        tau_star = float(json.load(open(s4a_p))["selected_tau_star"])
    else:
        tau_star = 0.5
    if tp_rank == 0:
        print(f"=== STAGE 4C STARTING with tau*={tau_star:.4f} ===", flush=True)

    master_p = os.path.join(out_root, "stage4c_results.json")
    res = json.load(open(master_p)) if os.path.exists(master_p) else {"tau_star": tau_star, "kpis_50m_200mb": {}, "kpis_50m_1b": {}, "kpis_165m_250mb": {}, "s1": {}, "s2": {}, "s3_50m_p50": {}}

    def _save():
        if tp_rank == 0:
            res["thermal"] = monitor.summary()
            with open(master_p, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)

    # 1. 50M 1-Epoch (200M Bytes) Showdown
    for tag, mode, is_a2, lr in (
        ("dp_static_50m", "static", False, 0.004),
        ("supernova_dp_50m", "dynamic", False, 0.004),
        ("supernova_dp_arm2_50m", "dynamic", True, 0.0035),
    ):
        if tag in res["kpis_50m_200mb"]:
            continue
        m, sm = train_dp_run(
            tag, "50m", mode, tau_star, is_a2, args.corpus_dir,
            os.path.join(out_root, "runs_50m", tag),
            target_bytes=200_000_000, batch_size=128, window_bytes=1024, lr=lr,
            use_reversible=False, eval_every_steps=190,
            tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
            monitor=monitor, save_ckpt=True,
        )
        res["kpis_50m_200mb"][tag] = eval_dp_full_kpis(m, args.corpus_dir, device, tp_rank, tp_size, tp_group, monitor, tag, sm)
        _save()
        del m; torch.cuda.empty_cache()

    # 2. 50M Full 1B Bytes (4 Epochs)
    if "supernova_dp_50m_1b" not in res["kpis_50m_1b"]:
        m, sm = train_dp_run(
            "supernova_dp_50m_1b", "50m", "dynamic", tau_star, False, args.corpus_dir,
            os.path.join(out_root, "runs_1b", "supernova_dp_50m_1b"),
            target_bytes=1_000_000_000, batch_size=128, window_bytes=1024, lr=0.004,
            use_reversible=False, eval_every_steps=760,
            tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
            monitor=monitor, save_ckpt=True,
        )
        res["kpis_50m_1b"]["supernova_dp_50m_1b"] = eval_dp_full_kpis(m, args.corpus_dir, device, tp_rank, tp_size, tp_group, monitor, "supernova_dp_50m_1b", sm)
        _save()
        del m; torch.cuda.empty_cache()

    # 3. 165M Scale-Up (250M Bytes / 1.0 Epoch)
    for tag, mode in (("dp_static_165m", "static"), ("supernova_dp_165m", "dynamic")):
        if tag in res["kpis_165m_250mb"]:
            continue
        m, sm = train_dp_run(
            tag, "150m", mode, tau_star, False, args.corpus_dir,
            os.path.join(out_root, "runs_165m", tag),
            target_bytes=250_000_000, batch_size=64, window_bytes=1024, lr=0.0025,
            use_reversible=False, eval_every_steps=380,
            tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
            monitor=monitor, save_ckpt=True,
        )
        res["kpis_165m_250mb"][tag] = eval_dp_full_kpis(m, args.corpus_dir, device, tp_rank, tp_size, tp_group, monitor, tag, sm)
        _save()
        del m; torch.cuda.empty_cache()

    # 4. S1 Zero-Tail Closed-Loop Rollout (10M & 50M)
    for tag, mode, is_a2, sc, steps, lr in (
        ("dp_static_10m", "static", False, "10m", 800, 0.005),
        ("supernova_dp_10m", "dynamic", False, "10m", 800, 0.005),
        ("supernova_dp_arm2_10m", "dynamic", True, "10m", 800, 0.004),
        ("supernova_dp_50m", "dynamic", False, "50m", 600, 0.003),
        ("supernova_dp_arm2_50m", "dynamic", True, "50m", 600, 0.003),
    ):
        if tag in res["s1"]:
            continue
        res["s1"][tag] = _train_and_eval_s1(mode, is_a2, sc, tau_star, steps, lr, tp_rank, tp_size, device, tp_group, monitor, tag)
        _save()

    # 5. S2 Structural Isomorphism Analogy (10M)
    for tag, mode, is_a2, lr in (
        ("dp_static_10m", "static", False, 0.005),
        ("supernova_dp_10m", "dynamic", False, 0.005),
        ("supernova_dp_arm2_10m", "dynamic", True, 0.004),
    ):
        if tag in res["s2"]:
            continue
        res["s2"][tag] = _train_and_eval_s2(mode, is_a2, tau_star, 800, lr, tp_rank, tp_size, device, tp_group, monitor, tag)
        _save()

    # 6. S3 Real 5-Domain Long-Tail Pruning (50M prune_50 = 100 MB)
    s3_dir = "data/supernova_corpus_s3/prune_50"
    tail_meta_p = "data/supernova_corpus_s3/test_tail_only_meta.json"
    for tag, is_a2, lr in (
        ("supernova_dp_50m_p50", False, 0.004),
        ("supernova_dp_arm2_50m_p50", True, 0.0035),
    ):
        if tag in res["s3_50m_p50"]:
            continue
        m, sm = train_dp_run(
            tag, "50m", "dynamic", tau_star, is_a2, s3_dir,
            os.path.join(out_root, "s3", tag),
            target_bytes=100_000_000, batch_size=128, window_bytes=1024, lr=lr,
            use_reversible=False, eval_every_steps=190,
            tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group,
            monitor=monitor, save_ckpt=False,
        )
        te_lo = AlignedCorpusLoader(s3_dir, split="test", window_bytes=1024, batch_size=32, seed=777)
        full_te = evaluate_bpb(m, "arm1", te_lo, device, num_batches=20, batch_size=32, window_bytes=1024, by_domain=True)
        tail_bpb = eval_tail_only_bpb(m, "arm1", s3_dir, tail_meta_p, device, window_bytes=1024)
        gpu_hr = round(sm["active_compute_sec"] * tp_size / 3600.0, 4)
        res["s3_50m_p50"][tag] = {
            **sm, "full_test_bpb": full_te["overall_bpb"], "full_test_by_domain": full_te["by_domain"],
            "tail_only_20pct_bpb": tail_bpb, "gpu_hours_total": gpu_hr,
            "vram_gb_hours": round(gpu_hr * sm["peak_vram_gb_per_gpu"], 3),
        }
        _save()
        del m; torch.cuda.empty_cache()

    if tp_rank == 0:
        print(f"[STAGE 4C COMPLETE] Saved {master_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["4a", "4c"], required=True)
    ap.add_argument("--corpus-dir", default="data/supernova_corpus")
    ap.add_argument("--thermal-log", default="results/supernova/thermal_log_phase4_dp.jsonl")
    ap.add_argument("--tau", type=float, default=None)
    args = ap.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(args.thermal_log), exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if tp_rank == 0 else None,
        run_tag=f"phase4_dp_{args.stage}",
        warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        sample_interval_sec=1.0, is_rank0=(tp_rank == 0), device=device, tp_group=tp_group,
    )
    monitor.start()
    try:
        if args.stage == "4a":
            run_stage_4a(args, tp_rank, tp_size, device, tp_group, monitor)
        else:
            run_stage_4c(args, tp_rank, tp_size, device, tp_group, monitor)
    finally:
        monitor.stop()
        cleanup_tp()


if __name__ == "__main__":
    main()
