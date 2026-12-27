"""SUPERNOVA Phase 3: Full Six-Dimension KPI Evaluation & Extreme Stress Suite.

Evaluates ALL 5 Phase 2 checkpoints (arm0_50m, arm1_50m, arm2_50m, arm1_33m, arm2_33m)
and summarizes ALL 6 KPI Dimensions from SUPERNOVA_等參數量預訓練對照實驗計畫.docx:
  Dim 1: Test BPB (overall & 5 domains, masked & unmasked for byte arms),
         4-Byte rare CJK/OOV accuracy & BPB + BPE fertility,
         10,000-step autoregressive UTF-8 legal closure rate (%),
         Same-prefix anti-confusion accuracy (台灣杉二號/三號 + 100 unseen pairs)
  Dim 2: Bytes-to-target & Active-wall-clock-to-target convergence,
         Arm 2 ascent rho vs (1 - eta),
         Zero-NaN stability survival (no_clip, 3x_lr, no_clip+3x_lr),
         100x Black Swan spike deep-layer output SNR preservation
  Dim 3: Peak Training VRAM (GB) at 1K / 4K / 16K Bytes (per-GPU TP=2),
         Inference state memory growth slope (MB / 1K Bytes),
         Throughput (Raw Bytes/sec, unfused vs Triton-fused, Train & Infer),
         Compute efficiency (FLOPs & GPU-hours per unit BPB drop),
         Dual-GPU Thermal & Power Safety Audit (<90C check)
  Dim 4: NIAH @ 1K / 4K / 16K Bytes x 7 depths [0%..100%],
         Length extrapolation degradation (1K -> 4K / 8K Bytes),
         Dual-Temp Switching Gain (temp=2.0 vs sharp lock sweep)
  Dim 5: OOD Refusal AUROC (Conjugate Resonance Margin vs Softmax Entropy),
         Krein Net Energy Drift |Delta E| on trained weights,
         Single-point error rewind repair latency (ms),
         320-layer Deep Rewind Error (Theorem 10B ON vs OFF, unanchored vs O(M) segmented)
  Dim 6: Zero-modification Cross-Modal Joint BPB (Text + Code + PCM Audio + 2D Pixels),
         Manifold subspace automatic isolation (mean pairwise |cos(mu_i, mu_j)|)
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
from tokenizers import Tokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader, build_raw_byte_to_bpe_lut, evaluate_bpb
from ascent_sandwich_engine import AscentSandwichEngine
from supernova_models import (
    FermatHarmonicCodec,
    FractalCognitiveCluster,
    LlamaBaselineTransformer,
    SupernovaModel,
    build_model,
)
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, load_tp_checkpoint, sync_replicated_grads


def _roc_auc(y_true: List[int], y_score: List[float]) -> float:
    """Exact rank-based ROC AUROC (no sklearn dependency needed)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _utf8_valid_bytes_check(seq_bytes: List[int]) -> bool:
    """Check if a byte sequence is valid UTF-8 (ignoring trailing incomplete char <= 3 bytes)."""
    raw = bytes(seq_bytes)
    for drop in range(min(4, len(raw))):
        try:
            (raw if drop == 0 else raw[:-drop]).decode("utf-8")
            return True
        except UnicodeDecodeError:
            continue
    return False


def _score_span_nll_arm0(model, tok: Tokenizer, text: str, device: torch.device) -> Tuple[float, int]:
    ids = tok.encode(text).ids
    if len(ids) < 2:
        return 0.0, 1
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_sum, _ = model.compute_loss(x, y, reduction="sum")
    return float(loss_sum.item()), max(1, len(text.encode("utf-8")))


def _score_span_nll_byte(
    model,
    raw_bytes: bytes,
    device: torch.device,
    is_utf8: bool = True,
    apply_utf8_mask: bool = True,
    temp_override: Optional[float] = None,
    target_start_byte: Optional[int] = None,
) -> Tuple[float, int, float, int]:
    """Returns (nll_sum, counted_bytes, acc_correct, acc_total)."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int64)
    if len(arr) < 2:
        return 0.0, 1, 0.0, 1
    states = FermatHarmonicCodec.compute_utf8_states_np(arr) if is_utf8 else np.zeros_like(arr)
    x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
    y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
    s_in = torch.from_numpy(states[:-1]).unsqueeze(0).to(device)
    s_tgt = torch.from_numpy(states[1:]).unsqueeze(0).to(device)
    fl = torch.tensor([is_utf8], dtype=torch.bool, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x, utf8_s_in=s_in, utf8_s_target=s_tgt, is_utf8_text=fl, apply_utf8_mask=apply_utf8_mask, temp_override=temp_override)
    start = 0 if target_start_byte is None else max(0, target_start_byte - 1)
    l_slice = logits[:, start:, :].float()
    y_slice = y[:, start:]
    nll = F.cross_entropy(l_slice.reshape(-1, 257), y_slice.reshape(-1), reduction="sum").item()
    preds = l_slice.argmax(dim=-1)
    corr = (preds == y_slice).float().sum().item()
    return float(nll), int(y_slice.numel()), float(corr), int(y_slice.numel())


def eval_dim1(model, arm: str, corpus_dir: str, device: torch.device, tok: Tokenizer) -> dict:
    is_byte = (arm != "arm0")
    ln2 = math.log(2.0)
    test_loader = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=1024, batch_size=32, seed=2026)
    bpb_res = evaluate_bpb(model, arm, test_loader, device, num_batches=20, batch_size=32, window_bytes=1024, by_domain=True, apply_utf8_mask=True)
    bpb_unmasked = None
    if is_byte:
        bpb_unmasked = evaluate_bpb(model, arm, test_loader, device, num_batches=10, batch_size=32, window_bytes=1024, by_domain=True, apply_utf8_mask=False)

    # 4-Byte Rare CJK / OOV test
    oov_path = os.path.join(corpus_dir, "eval_suites", "test_4byte_oov.jsonl")
    oov_nll, oov_bytes, oov_corr, oov_tot, oov_toks = 0.0, 0, 0.0, 0, 0
    with open(oov_path, "r", encoding="utf-8") as f:
        oov_items = [json.loads(line) for line in f][:150]
    for it in oov_items:
        if is_byte:
            pb = len(it["prompt"].encode("utf-8"))
            fb = it["full"].encode("utf-8")
            nll, nb, corr, tot = _score_span_nll_byte(model, fb, device, is_utf8=True, target_start_byte=pb)
            oov_nll += nll; oov_bytes += nb; oov_corr += corr; oov_tot += tot
        else:
            p_ids = tok.encode(it["prompt"]).ids
            f_ids = tok.encode(it["full"]).ids
            if len(f_ids) <= len(p_ids):
                continue
            x = torch.tensor([f_ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([f_ids[1:]], dtype=torch.long, device=device)
            start = max(0, len(p_ids) - 1)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loc = model(x)
                from tp2_parallel import vocab_parallel_cross_entropy
                lp = vocab_parallel_cross_entropy(loc[:, start:, :], y[:, start:], model.tok_emb.vocab_start, model.tok_emb.vocab_end, reduction="sum", tp_group=model.tp_group, tp_size=model.tp_size)
                # Token exact match on shard
                local_max = loc[:, start:, :].max(dim=-1)
                g_val = local_max.values.clone()
                g_idx = (local_max.indices + model.tok_emb.vocab_start).clone()
                if model.tp_size > 1:
                    chunks_v = [torch.empty_like(g_val) for _ in range(model.tp_size)]
                    chunks_i = [torch.empty_like(g_idx) for _ in range(model.tp_size)]
                    dist.all_gather(chunks_v, g_val, group=model.tp_group)
                    dist.all_gather(chunks_i, g_idx, group=model.tp_group)
                    best_r = torch.stack(chunks_v, dim=0).argmax(dim=0)
                    pred_ids = torch.gather(torch.stack(chunks_i, dim=0), 0, best_r.unsqueeze(0)).squeeze(0)
                else:
                    pred_ids = g_idx
                oov_corr += (pred_ids == y[:, start:]).float().sum().item()
                oov_tot += int(y[:, start:].numel())
            oov_nll += float(lp.item())
            oov_bytes += max(1, len(it["target"].encode("utf-8")))
            oov_toks += len(f_ids) - len(p_ids)

    # Same-prefix anti-confusion accuracy (100 minimal pairs incl. 台灣杉二號/三號)
    sp_path = os.path.join(corpus_dir, "eval_suites", "test_same_prefix.jsonl")
    with open(sp_path, "r", encoding="utf-8") as f:
        sp_items = [json.loads(line) for line in f]
    sp_ok = 0
    tw_shan_ok = 0
    for it in sp_items:
        p_str, pos_s, neg_s = it["prefix"], it["pos"], it["neg"]
        if is_byte:
            pb = len(p_str.encode("utf-8"))
            n_pos, _, _, _ = _score_span_nll_byte(model, (p_str + pos_s).encode("utf-8"), device, True, True, target_start_byte=pb)
            n_neg, _, _, _ = _score_span_nll_byte(model, (p_str + neg_s).encode("utf-8"), device, True, True, target_start_byte=pb)
        else:
            p_ids = tok.encode(p_str).ids
            def _s(suf):
                f_ids = tok.encode(p_str + suf).ids
                if len(f_ids) <= len(p_ids):
                    return 0.0
                x = torch.tensor([f_ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([f_ids[1:]], dtype=torch.long, device=device)
                start = max(0, len(p_ids) - 1)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loc = model(x)
                    from tp2_parallel import vocab_parallel_cross_entropy
                    return float(vocab_parallel_cross_entropy(loc[:, start:, :], y[:, start:], model.tok_emb.vocab_start, model.tok_emb.vocab_end, reduction="sum", tp_group=model.tp_group, tp_size=model.tp_size).item())
            n_pos, n_neg = _s(pos_s), _s(neg_s)
        win = (n_pos < n_neg)
        sp_ok += int(win)
        if it["id"] < 4:
            tw_shan_ok += int(win)

    # 10,000-step (100 rollouts x 100 steps) autoregressive UTF-8 legal closure rate
    prompts = ["台灣杉二號", "第一原理幾何", "維基百科顯示", "def solve(", "古籍考證云"]
    valid_steps = 0
    total_gen_steps = 0
    if is_byte:
        n_roll, gen_len = 100, 100
        for ri in range(n_roll):
            seq = list(prompts[ri % len(prompts)].encode("utf-8"))
            s_cur = 0
            for b in seq:
                if s_cur == 0:
                    s_cur = 0 if b <= 127 else (1 if b <= 223 else (2 if b <= 239 else 3))
                else:
                    s_cur -= 1
            for _ in range(gen_len):
                # Keep sliding window <= 128 bytes for fast 10,000-step generation audit
                win = seq[-128:]
                inp = torch.tensor([win], dtype=torch.long, device=device)
                st_in = torch.from_numpy(FermatHarmonicCodec.compute_utf8_states_np(win)).unsqueeze(0).to(device)
                st_tgt = torch.cat([st_in[:, 1:], torch.tensor([[s_cur]], device=device)], dim=1)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inp, utf8_s_in=st_in, utf8_s_target=st_tgt, is_utf8_text=torch.tensor([True], device=device), apply_utf8_mask=True)
                next_b = int(logits[0, -1, :256].argmax().item())
                seq.append(next_b)
                if s_cur == 0:
                    s_cur = 0 if next_b <= 127 else (1 if next_b <= 223 else (2 if next_b <= 239 else 3))
                else:
                    s_cur -= 1
                total_gen_steps += 1
                if _utf8_valid_bytes_check(seq):
                    valid_steps += 1
    else:
        n_roll, gen_len = 100, 40
        for ri in range(n_roll):
            ids = tok.encode(prompts[ri % len(prompts)]).ids
            for _ in range(gen_len):
                inp = torch.tensor([ids[-128:]], dtype=torch.long, device=device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loc = model(inp)
                    lv = loc[0, -1]
                    mv, mi = lv.max(dim=-1)
                    gi = mi + model.tok_emb.vocab_start
                    if model.tp_size > 1:
                        cv = [torch.empty_like(mv) for _ in range(model.tp_size)]
                        ci = [torch.empty_like(gi) for _ in range(model.tp_size)]
                        dist.all_gather(cv, mv, group=model.tp_group)
                        dist.all_gather(ci, gi, group=model.tp_group)
                        best_r = torch.stack(cv).argmax().item()
                        next_id = int(ci[best_r].item())
                    else:
                        next_id = int(gi.item())
                ids.append(next_id)
                total_gen_steps += 1
                dec = tok.decode(ids)
                if "\ufffd" not in dec:
                    valid_steps += 1

    return {
        "test_bpb_overall": bpb_res["overall_bpb"],
        "test_bpb_by_domain": bpb_res["by_domain"],
        "test_bpb_unmasked_overall": bpb_unmasked["overall_bpb"] if bpb_unmasked else None,
        "test_bpb_unmasked_by_domain": bpb_unmasked["by_domain"] if bpb_unmasked else None,
        "oov_4byte_bpb": round(oov_nll / max(1, oov_bytes * ln2), 4),
        "oov_4byte_acc_pct": round(oov_corr / max(1, oov_tot) * 100.0, 2),
        "oov_4byte_bpe_bytes_per_tok": round(oov_bytes / max(1, oov_toks), 2) if not is_byte else 1.0,
        "utf8_legal_closure_pct": round(valid_steps / max(1, total_gen_steps) * 100.0, 3),
        "utf8_steps_tested": total_gen_steps,
        "same_prefix_acc_pct": round(sp_ok / max(1, len(sp_items)) * 100.0, 2),
        "same_prefix_core4_acc_pct": round(tw_shan_ok / 4.0 * 100.0, 2),
    }


def eval_dim2_stress(arm: str, scale: str, corpus_dir: str, device: torch.device, tp_rank: int, tp_size: int, tp_group, base_lr: float, ckpt_path: str, monitor: DualGPUThermalMonitor) -> dict:
    """Zero-NaN stability under no_clip / 3x LR + 100x Black Swan spike deep-layer SNR."""
    is_byte = (arm != "arm0")
    is_ascent = arm.startswith("arm2")
    loader = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=512, batch_size=16, seed=777)

    # 1. Zero-NaN survival (40 stress steps per condition on fresh model clone — fast & rigorous)
    stability = {}
    for cond_name, lr_mult, use_clip in [("no_clip", 1.0, False), ("lr_3x", 3.0, True), ("no_clip_3x_lr", 3.0, False)]:
        monitor.check_and_enforce(0)
        m = build_model(arm=arm, scale=scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        load_tp_checkpoint(ckpt_path, m, tp_rank=tp_rank, tp_size=tp_size, map_location=device)
        test_lr = base_lr * lr_mult
        steps = 40
        survived = 0
        nan_steps = 0
        if is_ascent:
            eng = AscentSandwichEngine(m, lr=test_lr, eta=0.30, alpha_seed=0.10, grad_clip=(1.0 if use_clip else None), use_amp=True, tp_group=tp_group)
            for _ in range(steps):
                b = loader.get_byte_batch(device)
                st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                if st["nan_detected"]:
                    nan_steps += 1
                    break
                survived += 1
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=test_lr, betas=(0.9, 0.95))
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_byte:
                        b = loader.get_byte_batch(device)
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                    else:
                        b = loader.get_bpe_batch(device)
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"])
                if not torch.isfinite(loss).item():
                    nan_steps += 1
                    break
                loss.backward()
                if tp_size > 1:
                    sync_replicated_grads(m, tp_group)
                if use_clip:
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                survived += 1
        stability[cond_name] = {
            "survived_steps": survived,
            "total_steps": steps,
            "survival_pct": round(survived / steps * 100.0, 2),
            "nan_events": nan_steps,
        }
        del m
        torch.cuda.empty_cache()

    # 2. 100x Black Swan Spike Deep-Layer Output SNR Preservation
    m_eval = build_model(arm=arm, scale=scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    load_tp_checkpoint(ckpt_path, m_eval, tp_rank=tp_rank, tp_size=tp_size, map_location=device)
    m_eval.eval()
    spike_t = 32
    with torch.no_grad():
        if is_byte:
            b = loader.get_byte_batch(device, batch_size=4, window_bytes=128)
            xp0, xm0, _ = m_eval.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
            xp_s, xm_s = xp0.clone(), xm0.clone()
            xp_s[:, spike_t] *= 100.0
            xm_s[:, spike_t] *= 100.0
            yp0, ym0, _ = m_eval.forward_wave_only(xp0, xm0)
            yps, yms, _ = m_eval.forward_wave_only(xp_s, xm_s)
            out0 = m_eval.gather_visible_wave(yp0, differentiable=False).float()
            outs = m_eval.gather_visible_wave(yps, differentiable=False).float()
        else:
            b = loader.get_bpe_batch(device, batch_size=4, window_bytes=128)
            h0 = m_eval.tok_emb(b["input_ids"])
            hs = h0.clone()
            hs[:, spike_t] *= 100.0
            out0 = m_eval.forward_hidden(h0).float()
            outs = m_eval.forward_hidden(hs).float()

        base_norm = out0[:, spike_t].norm(dim=-1).mean().item()
        spike_norm = outs[:, spike_t].norm(dim=-1).mean().item()
        ratio = spike_norm / max(1e-8, base_norm)
        # Delta signal SNR vs non-spike positions
        diff = (outs - out0)
        sig_power = diff[:, spike_t].pow(2).mean().item()
        noise_power = diff[:, :spike_t].pow(2).mean().item() + 1e-12
        snr_db = 10.0 * math.log10(max(1e-12, sig_power / noise_power))
        # Amplitude preservation score: 100x input -> ideal output amplitude ratio is 100x
        amp_retention_pct = min(100.0, ratio / 100.0 * 100.0)

    del m_eval
    torch.cuda.empty_cache()
    return {
        "nan_stability": stability,
        "black_swan_100x": {
            "base_output_norm": round(base_norm, 4),
            "spike_output_norm": round(spike_norm, 4),
            "output_amplitude_ratio": round(ratio, 3),
            "amplitude_retention_pct": round(amp_retention_pct, 2),
            "spike_delta_snr_db": round(snr_db, 2),
        },
    }


def eval_dim3_system(arm: str, scale: str, corpus_dir: str, device: torch.device, tp_rank: int, tp_size: int, tp_group, monitor: DualGPUThermalMonitor, ascent_mode: str = "ascent_v1", use_reversible: bool = False, rev_segments: int = 4) -> dict:
    """Real CUDA Peak VRAM (1K/4K/16K), Inference state slope, and Unfused vs Triton throughput."""
    is_byte = (arm != "arm0")
    is_ascent = arm.startswith("arm2")
    vram_profile = {}
    B_prof = 2

    for use_tri_label, use_tri in ([("triton", True)] if arm == "arm0" else [("triton", True)]):
        m = build_model(arm=arm, scale=scale, use_triton=use_tri, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        if is_byte and hasattr(m, "cfg"):
            m.cfg.use_reversible = use_reversible
            m.cfg.rev_num_segments = rev_segments
        loader = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=1024, batch_size=B_prof, seed=99)
        for W in (1024, 4096, 16384):
            monitor.check_and_enforce(0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                if is_ascent:
                    eng = AscentSandwichEngine(m, lr=1e-3, eta=0.30, alpha_seed=0.05, num_segments=4, use_amp=True, tp_group=tp_group, mode=ascent_mode)
                    b = loader.get_byte_batch(device, batch_size=B_prof, window_bytes=W)
                    _ = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], verify_cut=True)
                else:
                    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if is_byte:
                            b = loader.get_byte_batch(device, batch_size=B_prof, window_bytes=W)
                            loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                        else:
                            b = loader.get_bpe_batch(device, batch_size=B_prof, window_bytes=W)
                            loss, _ = m.compute_loss(b["input_ids"], b["targets"])
                    loss.backward()
                    if tp_size > 1:
                        sync_replicated_grads(m, tp_group)
                    opt.step()
                torch.cuda.synchronize()
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                vram_profile[f"W{W}"] = round(peak_gb, 3)
            except torch.cuda.OutOfMemoryError:
                vram_profile[f"W{W}"] = "OOM"
                torch.cuda.empty_cache()
            opt = None
            b = None
            loss = None
            torch.cuda.empty_cache()

        # Analytical exact inference state memory slope (MB per 1K raw bytes, batch=1, BF16=2B)
        # Arm 0: ALL n_layers store K and V per token (~0.45 tokens/byte avg for zh-tw/code mix)
        # Arm 1/2: ONLY mirror layers (L // mirror_every) store SINGLE shared stream (K=V=x)!
        #          Metabolic layers store O(1) state (zero growth with L!)
        avg_tok_per_byte = 0.42
        if is_byte:
            n_mirror = sum(1 for l in range(m.cfg.num_layers) if l % m.cfg.mirror_every == 0)
            bytes_per_raw_byte_total = n_mirror * m.cfg.d_model * 2  # single stream BF16!
            n_metabolic = m.cfg.num_layers - n_mirror
            o1_state_mb = (n_metabolic * m.cfg.d_model * 2) / (1024.0 ** 2)
        else:
            bytes_per_raw_byte_total = m.cfg.n_layers * 2 * m.cfg.d_model * 2 * avg_tok_per_byte  # K + V BF16
            o1_state_mb = 0.0
        kv_slope_mb_per_1k = (bytes_per_raw_byte_total * 1024.0) / (1024.0 ** 2)
        del m
        torch.cuda.empty_cache()

    # Throughput benchmark (Raw Bytes/sec, Train & Infer, unfused vs Triton-fused)
    throughput = {}
    configs_to_bench = [("triton", True)] if arm == "arm0" else [("unfused", False), ("triton", True)]
    for lbl, use_tri in configs_to_bench:
        m = build_model(arm=arm, scale=scale, use_triton=use_tri, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        if is_byte and hasattr(m, "cfg"):
            m.cfg.use_reversible = use_reversible
            m.cfg.rev_num_segments = rev_segments
        B_t = 8 if scale == "150m" else 16
        W_t = 1024
        loader = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=W_t, batch_size=B_t, seed=101)
        b = loader.get_byte_batch(device) if is_byte else loader.get_bpe_batch(device)
        eng = AscentSandwichEngine(m, lr=1e-3, eta=0.30, alpha_seed=0.05, use_amp=True, tp_group=tp_group, mode=ascent_mode) if is_ascent else None

        # Train warmup + timing
        for i in range(12):
            if i == 3:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            if is_ascent:
                eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
            else:
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_byte:
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                    else:
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"])
                loss.backward()
        torch.cuda.synchronize()
        train_bps = (9 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0)

        # Infer warmup + timing
        m.eval()
        with torch.no_grad():
            for i in range(16):
                if i == 4:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_byte:
                        _ = m(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                    else:
                        _ = m(b["input_ids"])
            torch.cuda.synchronize()
        infer_bps = (12 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0)
        throughput[lbl] = {"train_bytes_per_sec": round(train_bps, 1), "infer_bytes_per_sec": round(infer_bps, 1)}
        del m
        torch.cuda.empty_cache()

    return {
        "peak_vram_gb_per_gpu_bs2": vram_profile,
        "kv_slope_mb_per_1k_raw_bytes": round(kv_slope_mb_per_1k, 4),
        "o1_state_mb": round(o1_state_mb, 5),
        "throughput_tp": throughput,
    }


def eval_dim4_memory(model, arm: str, corpus_dir: str, device: torch.device, tok: Tokenizer) -> dict:
    """NIAH @ 1K/4K/16K x 7 depths, Length Extrapolation (1K->4K/8K), Dual-Temp Gain."""
    is_byte = (arm != "arm0")
    ln2 = math.log(2.0)

    # 1. NIAH grid
    niah_path = os.path.join(corpus_dir, "eval_suites", "test_niah_grid.jsonl")
    with open(niah_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]

    grid: Dict[str, Dict[str, float]] = {}
    summary_by_len: Dict[str, dict] = {}
    for L in (1024, 4096, 16384):
        sub = [x for x in items if x["length_bucket"] == L]
        by_d: Dict[str, list] = {}
        all_nll, all_bytes, all_corr, all_tot = 0.0, 0, 0.0, 0
        for it in sub:
            ctx, tgt = it["context"], it["target"]
            dkey = f"{int(it['depth']*100)}%"
            if is_byte:
                pb = len(ctx.encode("utf-8"))
                nll, nb, corr, tot = _score_span_nll_byte(model, (ctx + tgt).encode("utf-8"), device, True, True, target_start_byte=pb)
            else:
                p_ids = tok.encode(ctx).ids
                f_ids = tok.encode(ctx + tgt).ids
                if len(f_ids) <= len(p_ids):
                    continue
                x = torch.tensor([f_ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([f_ids[1:]], dtype=torch.long, device=device)
                start = max(0, len(p_ids) - 1)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loc = model(x)
                    from tp2_parallel import vocab_parallel_cross_entropy
                    nll = float(vocab_parallel_cross_entropy(loc[:, start:, :], y[:, start:], model.tok_emb.vocab_start, model.tok_emb.vocab_end, reduction="sum", tp_group=model.tp_group, tp_size=model.tp_size).item())
                    mv, mi = loc[:, start:, :].max(dim=-1)
                    gi = mi + model.tok_emb.vocab_start
                    if model.tp_size > 1:
                        cv = [torch.empty_like(mv) for _ in range(model.tp_size)]
                        ci = [torch.empty_like(gi) for _ in range(model.tp_size)]
                        dist.all_gather(cv, mv, group=model.tp_group)
                        dist.all_gather(ci, gi, group=model.tp_group)
                        br = torch.stack(cv, 0).argmax(0)
                        pred = torch.gather(torch.stack(ci, 0), 0, br.unsqueeze(0)).squeeze(0)
                    else:
                        pred = gi
                    corr = (pred == y[:, start:]).float().sum().item()
                    tot = int(y[:, start:].numel())
                    nb = len(tgt.encode("utf-8"))
            all_nll += nll; all_bytes += nb; all_corr += corr; all_tot += tot
            by_d.setdefault(dkey, []).append(corr / max(1, tot) * 100.0)
        grid[str(L)] = {dk: round(sum(v) / len(v), 2) for dk, v in by_d.items()}
        summary_by_len[str(L)] = {
            "acc_pct": round(all_corr / max(1, all_tot) * 100.0, 2),
            "target_bpb": round(all_nll / max(1, all_bytes * ln2), 4),
        }

    # 2. Length extrapolation (trained at 1K -> tested at 1K / 4K / 8K on Val)
    extrap = {}
    for W in (1024, 4096, 8192):
        lo = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=W, batch_size=4 if W == 8192 else 8, seed=314)
        res = evaluate_bpb(model, arm, lo, device, num_batches=5, batch_size=4 if W == 8192 else 8, window_bytes=W, by_domain=False)
        extrap[str(W)] = res["overall_bpb"]
    extrap_deg_4k = round(extrap["4096"] - extrap["1024"], 5)
    extrap_deg_8k = round(extrap["8192"] - extrap["1024"], 5)

    # 3. Dual-Temp Switching Gain (Arm 1/2 only)
    dual_temp = None
    if is_byte:
        dual_temp = {}
        sub_4k = [x for x in items if x["length_bucket"] == 4096][:14]
        for temp in (2.0, 10.0, 50.0, 200.0, 1000.0):
            tnll, tb, tc, tt = 0.0, 0, 0.0, 0
            for it in sub_4k:
                pb = len(it["context"].encode("utf-8"))
                nll, nb, corr, tot = _score_span_nll_byte(model, (it["context"] + it["target"]).encode("utf-8"), device, True, True, temp_override=temp, target_start_byte=pb)
                tnll += nll; tb += nb; tc += corr; tt += tot
            dual_temp[str(temp)] = {
                "acc_pct": round(tc / max(1, tt) * 100.0, 2),
                "target_bpb": round(tnll / max(1, tb * ln2), 4),
            }

    return {
        "niah_grid_acc_pct": grid,
        "niah_summary": summary_by_len,
        "length_extrapolation_bpb": extrap,
        "extrap_delta_1k_to_4k": extrap_deg_4k,
        "extrap_delta_1k_to_8k": extrap_deg_8k,
        "dual_temp_gain_4k": dual_temp,
    }


def eval_dim5_physics(model, arm: str, corpus_dir: str, device: torch.device, tok: Tokenizer) -> dict:
    """OOD refusal AUROC, Krein drift |Delta E|, single-point rewind latency, 320-layer rewind."""
    is_byte = (arm != "arm0")
    ood_path = os.path.join(corpus_dir, "eval_suites", "test_ood_refusal.jsonl")
    with open(ood_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]

    y_true, y_score = [], []
    for it in items:
        txt = it["text"]
        if is_byte:
            raw = np.frombuffer(txt.encode("utf-8"), dtype=np.uint8).astype(np.int64)
            if len(raw) < 4:
                continue
            st = FermatHarmonicCodec.compute_utf8_states_np(raw)
            x = torch.from_numpy(raw[:-1]).unsqueeze(0).to(device)
            s_in = torch.from_numpy(st[:-1]).unsqueeze(0).to(device)
            s_tgt = torch.from_numpy(st[1:]).unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tele = model(x, utf8_s_in=s_in, utf8_s_target=s_tgt, is_utf8_text=torch.tensor([True], device=device), return_telemetry=True)
            rr = tele["raw_res"].float()
            top2 = torch.topk(rr, k=2, dim=-1).values
            margin = (top2[..., 0] - top2[..., 1]).mean().item()
            # Lower margin -> more likely OOD (score = -margin)
            y_score.append(-margin)
            y_true.append(it["is_ood"])
        else:
            ids = tok.encode(txt).ids
            if len(ids) < 4:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loc = model(x).float()
                if model.tp_size > 1:
                    chunks = [torch.empty_like(loc) for _ in range(model.tp_size)]
                    dist.all_gather(chunks, loc, group=model.tp_group)
                    full_l = torch.cat(chunks, dim=-1)
                else:
                    full_l = loc
                probs = F.softmax(full_l, dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item()
            y_score.append(ent)
            y_true.append(it["is_ood"])
    auroc = _roc_auc(y_true, y_score)

    krein_drift = None
    rewind_repair_ms = None
    rewind_320 = None
    if is_byte:
        lo = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=1024, batch_size=8, seed=55)
        b = lo.get_byte_batch(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, tele = model(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], return_telemetry=True)
        e0 = tele["energies"][0][2]
        eL = tele["energies"][-1][2]
        krein_drift = round(abs(eL - e0), 5)

        # Single-point local segment rewind latency (ms) vs full recompute
        with torch.no_grad():
            xp0, xm0, _ = model.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
            xp, xm = xp0.float(), xm0.float()
            for blk in model.clusters:
                xp, xm = blk(xp, xm)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                rxp, rxm = model.clusters[-1].inverse(xp, xm)
                rxp, rxm = model.clusters[-2].inverse(rxp, rxm)
            torch.cuda.synchronize()
            local_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            t0 = time.perf_counter()
            for _ in range(20):
                txp, txm = xp0.float(), xm0.float()
                for blk in model.clusters:
                    txp, txm = blk(txp, txm)
            torch.cuda.synchronize()
            full_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            rewind_repair_ms = {"local_2layer_rewind_ms": round(local_ms, 3), "full_forward_recompute_ms": round(full_ms, 3)}

        # 320-layer Deep Rewind: unanchored vs Module-XI O(M) segmented (M=32, dt=10)
        if model.tp_rank == 0:
            r320 = {}
            for guard in (True, False):
                blk = FractalCognitiveCluster(
                    num_nodes=4, node_dim=32, ffn_hidden=32, use_mirror=False,
                    theta_max=0.3 if guard else 1.5, use_norm_guard=guard, use_triton=False,
                ).to(device=device, dtype=torch.float64)
                with torch.no_grad():
                    blk.ctrl_minus.down_proj.weight.normal_(0, 0.08 if guard else 0.35)
                    blk.ctrl_plus.down_proj.weight.normal_(0, 0.08 if guard else 0.35)
                xp_i = torch.randn(1, 8, 4, 32, device=device, dtype=torch.float64) * 2.0
                xm_i = torch.randn(1, 8, 4, 32, device=device, dtype=torch.float64) * 1.5
                snaps = []
                cxp, cxm = xp_i.clone(), xm_i.clone()
                with torch.no_grad():
                    for step in range(320):
                        if step % 10 == 0:
                            snaps.append((cxp.clone(), cxm.clone()))
                        cxp, cxm = blk(cxp, cxm)
                    # Unanchored full 320-step rewind
                    uxp, uxm = cxp.clone(), cxm.clone()
                    for _ in range(320):
                        uxp, uxm = blk.inverse(uxp, uxm)
                    unanch_err = max((uxp - xp_i).abs().max().item(), (uxm - xm_i).abs().max().item())
                    # Module-XI segmented O(M) rewind (re-anchor every 10 steps)
                    max_seg_err = 0.0
                    for seg_idx in reversed(range(32)):
                        s_xp, s_xm = snaps[seg_idx]
                        end_xp, end_xm = (snaps[seg_idx + 1] if seg_idx + 1 < 32 else (cxp, cxm))
                        rxp, rxm = end_xp.clone(), end_xm.clone()
                        for _ in range(10):
                            rxp, rxm = blk.inverse(rxp, rxm)
                        max_seg_err = max(max_seg_err, (rxp - s_xp).abs().max().item(), (rxm - s_xm).abs().max().item())
                r320[f"guard_{guard}"] = {"unanchored_320_err": unanch_err, "segmented_OM_err": max_seg_err}
            rewind_320 = r320

    return {
        "ood_refusal_auroc": round(auroc, 4),
        "ood_metric": "conjugate_resonance_margin" if is_byte else "softmax_entropy",
        "krein_net_energy_drift": krein_drift,
        "rewind_repair_latency": rewind_repair_ms,
        "deep_rewind_320_fp64": rewind_320,
    }


def eval_dim6_crossmodal(model, arm: str, corpus_dir: str, device: torch.device, tok: Tokenizer) -> dict:
    """Zero-modification cross-modal joint BPB & subspace isolation |cos(mu_i, mu_j)|."""
    is_byte = (arm != "arm0")
    ln2 = math.log(2.0)
    meta_p = os.path.join(corpus_dir, "eval_suites", "test_cross_modal_meta.json")
    bin_p = os.path.join(corpus_dir, "eval_suites", "test_cross_modal.bin")
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    raw = open(bin_p, "rb").read()

    # Evaluate joint BPB on 1024-byte chunks across all 4 modalities + collect mean representations
    mod_bpbs = {}
    mod_vecs = {}
    tot_nll, tot_bytes = 0.0, 0
    for seg in meta["segments"]:
        s_bytes = raw[seg["start"]:seg["end"]]
        n_chunks = min(8, len(s_bytes) // 1024)
        s_nll, s_nb = 0.0, 0
        reps = []
        for ci in range(n_chunks):
            chunk = s_bytes[ci * 1024:(ci + 1) * 1024]
            if is_byte:
                arr = np.frombuffer(chunk, dtype=np.uint8).astype(np.int64)
                st = FermatHarmonicCodec.compute_utf8_states_np(arr) if seg["is_utf8"] else np.zeros_like(arr)
                x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
                s_in = torch.from_numpy(st[:-1]).unsqueeze(0).to(device)
                s_tgt = torch.from_numpy(st[1:]).unsqueeze(0).to(device)
                fl = torch.tensor([seg["is_utf8"]], device=device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, tele = model(x, utf8_s_in=s_in, utf8_s_target=s_tgt, is_utf8_text=fl, apply_utf8_mask=False, return_telemetry=True)
                s_nll += F.cross_entropy(logits.float().reshape(-1, 257), y.reshape(-1), reduction="sum").item()
                s_nb += int(y.numel())
                reps.append(tele["out_wave"].float().mean(dim=(0, 1)).cpu())
            else:
                if seg["is_utf8"]:
                    txt = chunk.decode("utf-8", errors="replace")
                    ids = tok.encode(txt).ids
                else:
                    lut = build_raw_byte_to_bpe_lut(tok)
                    ids = lut[np.frombuffer(chunk, dtype=np.uint8)].tolist()
                if len(ids) < 4:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loc, h = model(x, return_hidden=True)
                    from tp2_parallel import vocab_parallel_cross_entropy
                    s_nll += float(vocab_parallel_cross_entropy(loc, y, model.tok_emb.vocab_start, model.tok_emb.vocab_end, reduction="sum", tp_group=model.tp_group, tp_size=model.tp_size).item())
                s_nb += len(chunk)
                reps.append(h.float().mean(dim=(0, 1)).cpu())
        mod_bpbs[seg["name"]] = round(s_nll / max(1, s_nb * ln2), 4)
        tot_nll += s_nll; tot_bytes += s_nb
        if reps:
            mod_vecs[seg["name"]] = F.normalize(torch.stack(reps).mean(dim=0), dim=0)

    names = list(mod_vecs.keys())
    cos_mat = {}
    pair_abs = []
    for i, ni in enumerate(names):
        cos_mat[ni] = {}
        for j, nj in enumerate(names):
            c = float(torch.dot(mod_vecs[ni], mod_vecs[nj]).item())
            cos_mat[ni][nj] = round(c, 4)
            if i < j:
                pair_abs.append(abs(c))

    return {
        "joint_cross_modal_bpb": round(tot_nll / max(1, tot_bytes * ln2), 4),
        "by_modality_bpb": mod_bpbs,
        "mean_pairwise_abs_cosine": round(sum(pair_abs) / max(1, len(pair_abs)), 4),
        "cosine_matrix": cos_mat,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="data/supernova_corpus")
    parser.add_argument("--phase2-dir", default="results/supernova/phase2")
    parser.add_argument("--out-dir", default="results/supernova/kpis")
    parser.add_argument("--thermal-log", default="results/supernova/thermal_log.jsonl")
    parser.add_argument("--arms", nargs="+", default=["arm0_50m", "arm1_50m", "arm2_50m", "arm1_33m", "arm2_33m"])
    parser.add_argument("--ascent-mode", default=None)
    parser.add_argument("--use-reversible", action="store_true")
    parser.add_argument("--rev-segments", type=int, default=4)
    args = parser.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    is_rank0 = (tp_rank == 0)
    if is_rank0:
        os.makedirs(args.out_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if is_rank0 else None,
        run_tag="phase3_kpis",
        is_rank0=is_rank0,
        device=device,
        tp_group=tp_group,
    )
    monitor.start()

    tok = Tokenizer.from_file(os.path.join(args.corpus_dir, "bpe_32k.json"))
    arm_map = {
        "arm0_50m": ("arm0", "50m"),
        "arm1_50m": ("arm1", "50m"),
        "arm2_50m": ("arm2", "50m"),
        "arm1_33m": ("arm1_backbone", "50m"),
        "arm2_33m": ("arm2_backbone", "50m"),
        "arm2_v2_50m": ("arm2", "50m"),
        "arm0_50m_1b": ("arm0", "50m"),
        "arm1_50m_1b": ("arm1", "50m"),
        "arm2_v2_50m_1b": ("arm2", "50m"),
        "arm0_165m": ("arm0", "150m"),
        "arm1_165m": ("arm1", "150m"),
    }

    try:
        for run_name in args.arms:
            run_dir = os.path.join(args.phase2_dir, run_name)
            ckpt_p = os.path.join(run_dir, "ckpt_final.pt")
            summ_p = os.path.join(run_dir, "summary.json")
            if not os.path.exists(summ_p):
                if is_rank0:
                    print(f"[SKIP] Missing {run_dir}", flush=True)
                continue
            with open(summ_p, "r", encoding="utf-8") as f:
                tr_summ = json.load(f)
            arm, scale = arm_map[run_name]
            if is_rank0:
                print(f"\n=== EVALUATING ALL 6 KPI DIMENSIONS: {run_name} ({arm}) ===", flush=True)

            model = build_model(arm=arm, scale=scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
            load_tp_checkpoint(ckpt_p, model, tp_rank=tp_rank, tp_size=tp_size, map_location=device)
            model.eval()
            n_params = count_unique_global_params(model, tp_size=tp_size)

            monitor.check_and_enforce(1)
            d1 = eval_dim1(model, arm, args.corpus_dir, device, tok)
            if is_rank0:
                print(f"  [Dim 1] Test BPB={d1['test_bpb_overall']} | 4B OOV BPB={d1['oov_4byte_bpb']} | UTF-8={d1['utf8_legal_closure_pct']}% | SamePref={d1['same_prefix_acc_pct']}%", flush=True)

            monitor.check_and_enforce(2)
            d4 = eval_dim4_memory(model, arm, args.corpus_dir, device, tok)
            if is_rank0:
                print(f"  [Dim 4] NIAH 1K/4K/16K={d4['niah_summary']['1024']['acc_pct']}/{d4['niah_summary']['4096']['acc_pct']}/{d4['niah_summary']['16384']['acc_pct']}% | Extrap 1K->8K={d4['extrap_delta_1k_to_8k']:+.4f}", flush=True)

            monitor.check_and_enforce(3)
            d5 = eval_dim5_physics(model, arm, args.corpus_dir, device, tok)
            if is_rank0:
                print(f"  [Dim 5] OOD AUROC={d5['ood_refusal_auroc']} | KreinDrift={d5['krein_net_energy_drift']}", flush=True)

            monitor.check_and_enforce(4)
            d6 = eval_dim6_crossmodal(model, arm, args.corpus_dir, device, tok)
            if is_rank0:
                print(f"  [Dim 6] CrossModal BPB={d6['joint_cross_modal_bpb']} | Mean|cos|={d6['mean_pairwise_abs_cosine']}", flush=True)

            del model
            torch.cuda.empty_cache()

            d2 = eval_dim2_stress(arm, scale, args.corpus_dir, device, tp_rank, tp_size, tp_group, tr_summ["lr"], ckpt_p, monitor)
            if is_rank0:
                print(f"  [Dim 2] BlackSwan 100x amp_ret={d2['black_swan_100x']['amplitude_retention_pct']}% | no_clip_3x={d2['nan_stability']['no_clip_3x_lr']['survival_pct']}%", flush=True)

            eff_mode = args.ascent_mode or tr_summ.get("ascent_mode") or "ascent_v1"
            eff_rev = bool(args.use_reversible or tr_summ.get("use_reversible", False))
            eff_rev_seg = int(tr_summ.get("rev_segments") or args.rev_segments)
            d3 = eval_dim3_system(arm, scale, args.corpus_dir, device, tp_rank, tp_size, tp_group, monitor,
                                  ascent_mode=eff_mode, use_reversible=eff_rev, rev_segments=eff_rev_seg)
            if is_rank0:
                print(f"  [Dim 3] VRAM(1K/4K/16K)={d3['peak_vram_gb_per_gpu_bs2']} | KVslope={d3['kv_slope_mb_per_1k_raw_bytes']} MB/1K | train_bps={d3['throughput_tp']['triton']['train_bytes_per_sec']/1e3:.1f}KB/s", flush=True)

            out_obj = {
                "run_name": run_name,
                "arm": arm,
                "scale": scale,
                "n_params": n_params,
                "training_summary": tr_summ,
                "dim1_language_generalization": d1,
                "dim2_dynamics_stability": d2,
                "dim3_hardware_efficiency": d3,
                "dim4_long_memory": d4,
                "dim5_physics_antihallucination": d5,
                "dim6_cross_modal": d6,
            }
            if is_rank0:
                out_p = os.path.join(args.out_dir, f"kpis_{run_name}.json")
                with open(out_p, "w", encoding="utf-8") as f:
                    json.dump(out_obj, f, indent=2, ensure_ascii=False)
                print(f"  [SAVED] {out_p}", flush=True)
    finally:
        monitor.stop()
        if dist.is_initialized():
            dist.barrier()
        cleanup_tp()


if __name__ == "__main__":
    main()
