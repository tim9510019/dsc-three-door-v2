"""Phase 6 Systems Engineering Unified Driver (Single-GPU TP=1, <90°C NVML Monitor).

Stages (resumable per run, strictly CUDA_VISIBLE_DEVICES=0):
  --stage 6a : M6.4 DeterministicCallLayer CI Gate (Linux CPU vs Blackwell GPU) +
               M6.3 CalibratedUnifiedRuntime Blackwell 2^8..2^22 sweep.
  --stage 6b : M6.1 SuperBatch ops & engine parity + 10M speedup curve + 10M 50MB parity
               (|ΔBPB| <= 0.005) + M6.2 HardwareQuantizationGuard 640-layer sweep +
               10M precision/window Pareto + 50M W=1K..32K VRAM (<= 4.50 GB) +
               50M throughput gate pre-check (>= 300 KB/s).
  --stage 6c : 50M (200M B) & 165M (250M B) dual-axis BPB/wall-clock showdown +
               165M W=32K VRAM + PyTorch GPU Profiler evidence +
               genuine Phase 5 50M Arm 2-CL heterogeneous handoff benchmark.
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
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_DP = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-dynamic-patching", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER, _DP):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader, evaluate_bpb
from calibrated_unified_runtime import CalibratedUnifiedRuntime, benchmark_phase5_cl_handoff
from deterministic_call_layer import run_ci_gate
from hardware_quantization_guard import HardwareQuantizationGuard, select_dp_checkpoint_plan
from superbatch_ascent_engine import NodeLoopAscentReference, SuperBatchAscentDP
from supernova_dp_models import AscentSandwichDP, SupernovaDPModel, build_dp_model
from supernova_models import build_model
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import count_unique_global_params

TAU_STAR = 0.3315
OUT_ROOT = "results/supernova/phase6_sys"


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup: int, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _make_opt(model, lr: float, is_dp: bool):
    use_fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    if is_dp:
        main_p = [p for n, p in model.named_parameters() if "logit_scale" not in n]
        sc_p = [p for n, p in model.named_parameters() if "logit_scale" in n]
        return torch.optim.AdamW(
            [{"params": main_p, "lr": lr}, {"params": sc_p, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0}],
            betas=(0.9, 0.95), weight_decay=1e-2, fused=use_fused,
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2, fused=use_fused)


def _train_generic_run(
    run_tag: str,
    kind: str,  # "arm0_llama" | "arm1_dp_bptt" | "arm2_dp_seq" | "arm2_dp_superbatch" | "arm2_dp_superbatch_bf16w2"
    scale: str,
    corpus_dir: str,
    out_dir: str,
    target_bytes: int,
    batch_size: int,
    window_bytes: int,
    lr: float,
    eval_every: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    seed: int = 42,
    ckpt_interval_override: Optional[int] = None,
    use_bf16_amp: bool = True,
    dp_mode: str = "dynamic",
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.makedirs(out_dir, exist_ok=True)
    is_llama = (kind == "arm0_llama")
    is_dp = not is_llama
    if is_llama:
        model = build_model("arm0", scale, use_triton=True, tp_size=1).to(device)
    else:
        model = build_dp_model(scale=scale, mode=dp_mode, tau=TAU_STAR, use_triton=True, tp_size=1).to(device)
    n_params = count_unique_global_params(model, 1)

    eng = None
    opt = None
    if kind == "arm2_dp_seq":
        eng = AscentSandwichDP(model, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=use_bf16_amp)
    elif kind == "arm2_dp_superbatch":
        eng = SuperBatchAscentDP(model, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=use_bf16_amp, ckpt_interval=(ckpt_interval_override or 1))
    elif kind == "arm2_dp_superbatch_bf16w2":
        eng = SuperBatchAscentDP(model, lr=lr, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=True, ckpt_interval=(ckpt_interval_override or 2))
    else:
        opt = _make_opt(model, lr=lr, is_dp=is_dp)

    tr_lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
    val_lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=window_bytes, batch_size=32, seed=seed + 1000)
    test_lo = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=window_bytes, batch_size=32, seed=2026)

    steps = max(4, math.ceil(target_bytes / (batch_size * window_bytes)))
    warmup = max(2, int(0.05 * steps))
    metrics_p = os.path.join(out_dir, "metrics.jsonl")
    mfp = open(metrics_p, "w", encoding="utf-8")

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.monotonic()
    cool_sec = 0.0
    bytes_seen = 0
    nan_cnt = 0
    best_val = 999.0
    cut_ok_all = True
    traj = []

    print(f"\n=== [{run_tag}] kind={kind} scale={scale} params={n_params:,} steps={steps} bs={batch_size} lr={lr} ===", flush=True)
    for s in range(1, steps + 1):
        cool_sec += monitor.check_and_enforce(s)
        cur_lr = _cosine_lr(s - 1, steps, lr, warmup)
        if is_llama:
            # Exact gradient accumulation (TP=1 32K-vocab logits exceed 95GB at full BS=128)
            g_acc = 2 if batch_size >= 64 else 1
            m_bs = batch_size // g_acc
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_nan = False
            bpb_sum = 0.0
            raw_sum = 0
            for _ in range(g_acc):
                b = tr_lo.get_bpe_batch(device, batch_size=m_bs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                    loss, _ = model.compute_loss(b["input_ids"], b["targets"])
                if not torch.isfinite(loss):
                    nan_cnt += 1
                    step_nan = True
                    break
                (loss / float(g_acc)).backward()
                raw_sum += b["raw_bytes"]
                bpb_sum += float(loss.item() * b["num_tokens"] / max(1, b["raw_bytes"]) / math.log(2.0))
            if step_nan:
                opt.zero_grad(set_to_none=True)
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            cur_bpb = bpb_sum / float(g_acc)
            b = {"raw_bytes": raw_sum}
        elif eng is not None:
            eng.set_lr(cur_lr, min(0.25, cur_lr * 40.0))
            b = tr_lo.get_byte_batch(device, batch_size=batch_size)
            st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(s <= 2))
            if st.get("nan_detected"):
                nan_cnt += 1
                continue
            cut_ok_all = cut_ok_all and bool(st.get("autograd_cut_verified", True))
            cur_bpb = float(st["bpb"])
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            b = tr_lo.get_byte_batch(device, batch_size=batch_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                lg, aux_l, _ = model.forward(
                    b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"],
                    is_utf8_text=b["is_utf8_text"], return_aux=True,
                )
                main_l = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                loss = main_l + (model.cfg.aux_loss_weight * F.cross_entropy(aux_l.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100) if aux_l is not None else 0.0)
            if not torch.isfinite(loss):
                nan_cnt += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            cur_bpb = float(main_l.item() / math.log(2.0))
        bytes_seen += b["raw_bytes"]

        if s == 1 or s % eval_every == 0 or s == steps:
            vr = evaluate_bpb(model, "arm0" if is_llama else "arm1", val_lo, device, num_batches=8, batch_size=32, window_bytes=window_bytes, by_domain=False)
            vb = float(vr["overall_bpb"])
            best_val = min(best_val, vb)
            act_s = max(1e-6, time.monotonic() - t_wall0 - cool_sec)
            row = {
                "step": s, "raw_bytes": bytes_seen, "active_sec": round(act_s, 2),
                "train_bpb": round(cur_bpb, 4), "val_bpb": vb, "kbs": round(bytes_seen / act_s / 1000.0, 1),
            }
            traj.append(row)
            mfp.write(json.dumps(row) + "\n"); mfp.flush()
            print(f"  [{run_tag:26s}] {s:4d}/{steps} | {bytes_seen/1e6:5.1f}MB | act={act_s:6.1f}s | val={vb:.4f} | {row['kbs']:.1f} KB/s", flush=True)

    mfp.close()
    act_tot = max(1e-6, time.monotonic() - t_wall0 - cool_sec)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    te_res = evaluate_bpb(model, "arm0" if is_llama else "arm1", test_lo, device, num_batches=16, batch_size=32, window_bytes=window_bytes, by_domain=True)

    summary = {
        "run_tag": run_tag,
        "kind": kind,
        "scale": scale,
        "n_params": n_params,
        "batch_size": batch_size,
        "window_bytes": window_bytes,
        "lr": lr,
        "ckpt_interval": ckpt_interval_override or (2 if kind == "arm2_dp_superbatch_bf16w2" else 1),
        "raw_bytes_seen": bytes_seen,
        "active_compute_sec": round(act_tot, 2),
        "cooldown_sec": round(cool_sec, 2),
        "avg_kbs": round(bytes_seen / act_tot / 1000.0, 1),
        "peak_vram_gb": round(peak_vram, 3),
        "final_val_bpb": traj[-1]["val_bpb"],
        "best_val_bpb": round(best_val, 5),
        "test_bpb_overall": te_res["overall_bpb"],
        "test_bpb_by_domain": te_res["by_domain"],
        "nan_count": nan_cnt,
        "autograd_cut_verified": cut_ok_all,
        "traj": traj,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    del model, eng, opt
    torch.cuda.empty_cache()
    return summary


def run_stage_6a(args, device: torch.device, monitor: DualGPUThermalMonitor) -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("\n=== STAGE 6A: M6.4 DeterministicCallLayer CI Gate ===", flush=True)
    ci_res = run_ci_gate(out_path=os.path.join(OUT_ROOT, "ci_deterministic_equivalence.json"), cpu_only=False, seed=2026)
    print(f"[STAGE 6A M6.4] max_abs_err={ci_res['max_abs_err']:.3e} | go_gate_pass={ci_res['go_gate_pass']}", flush=True)

    print("\n=== STAGE 6A: M6.3 Blackwell CalibratedUnifiedRuntime Sweep ===", flush=True)
    rt = CalibratedUnifiedRuntime.calibrate(out_path=os.path.join(OUT_ROOT, "blackwell_runtime_calibration.json"))
    print(f"[STAGE 6A M6.3] thresholds={rt.calib['thresholds']} | summary={rt.calib['summary']}", flush=True)


def _measure_step_kbs(kind: str, scale: str, bs: int, W: int, corpus_dir: str, device: torch.device, iters: int = 8) -> Tuple[float, float]:
    torch.manual_seed(42)
    is_llama = (kind == "arm0_llama")
    if is_llama:
        m = build_model("arm0", scale, use_triton=True, tp_size=1).to(device)
    else:
        m = build_dp_model(scale=scale, mode="dynamic", tau=TAU_STAR, use_triton=True, tp_size=1).to(device)
    lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=W, batch_size=bs, seed=42)
    b = lo.get_bpe_batch(device, batch_size=bs) if is_llama else lo.get_byte_batch(device, batch_size=bs)

    eng = None; opt = None
    if kind == "arm2_node_loop":
        eng = NodeLoopAscentReference(m, lr=3e-3)
    elif kind == "arm2_seq":
        eng = AscentSandwichDP(m, lr=3.5e-3, use_amp=True)
    elif kind == "arm2_superbatch":
        plan = select_dp_checkpoint_plan(len(m.clusters), W, vram_budget_gb=4.5, dtype_mode="bf16_mixed_relay")
        eng = SuperBatchAscentDP(
            m, lr=3.5e-3, use_amp=True,
            ckpt_interval=plan["ckpt_interval"],
            chunk_decode_bytes=plan["chunk_decode_bytes"],
            checkpoint_edges=plan["checkpoint_edges"],
        )
    else:
        opt = _make_opt(m, lr=3e-3, is_dp=not is_llama)

    def _one_step():
        if is_llama:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l, _ = m.compute_loss(b["input_ids"], b["targets"])
            l.backward(); opt.step()
        elif kind == "arm2_node_loop":
            eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
        elif eng is not None:
            eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=False)
        else:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, aux_l, _ = m.forward(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], return_aux=True)
                l = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                if aux_l is not None:
                    l = l + m.cfg.aux_loss_weight * F.cross_entropy(aux_l.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
            l.backward(); opt.step()

    for _ in range(2):
        _one_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        _one_step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / float(iters)
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    kbs = float(b["raw_bytes"]) / max(1e-9, dt) / 1000.0
    del m, eng, opt
    torch.cuda.empty_cache()
    return round(kbs, 1), round(vram_gb, 3)


def run_stage_6b(args, device: torch.device, monitor: DualGPUThermalMonitor) -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    out_p = os.path.join(OUT_ROOT, "stage6b_results.json")
    res: dict = {"speedup_curve_10m": {}, "parity_10m_50mb": {}, "quant_guard_640l": {}, "precision_window_pareto_10m": {}, "vram_50m_sweep": {}, "throughput_gate_50m": {}}

    # 1. 10M Throughput Curve (BS=16, 32, 64, 128)
    print("\n=== STAGE 6B.1: 10M Acceleration Curve ===", flush=True)
    for kind in ("arm2_node_loop", "arm2_seq", "arm2_superbatch", "arm1_dp_bptt", "arm0_llama"):
        res["speedup_curve_10m"][kind] = {}
        for bs in (16, 32, 64, 128):
            if kind == "arm2_node_loop" and bs > 64:
                continue
            monitor.check_and_enforce(bs)
            kbs, vr = _measure_step_kbs(kind, "10m", bs, 1024, args.corpus_dir, device, iters=6 if kind != "arm2_node_loop" else 3)
            res["speedup_curve_10m"][kind][f"BS{bs}"] = {"kbs": kbs, "vram_gb": vr}
            print(f"  [10M {kind:16s} BS={bs:3d}] {kbs:6.1f} KB/s | VRAM={vr:.3f} GB", flush=True)

    # 2. 10M 50M-Byte Dynamic Parity + 10M 25M-Byte Fixed-Boundary DP-Static Parity
    print("\n=== STAGE 6B.2: 10M Lossless Parity Check (Dynamic 50MB + Static 25MB) ===", flush=True)
    for tag, kind in (("seq_10m_50mb", "arm2_dp_seq"), ("superbatch_10m_50mb", "arm2_dp_superbatch")):
        res["parity_10m_50mb"][tag] = _train_generic_run(
            tag, kind, "10m", args.corpus_dir, os.path.join(OUT_ROOT, "stage6b", tag),
            target_bytes=50_000_000, batch_size=128, window_bytes=1024, lr=0.005,
            eval_every=95, device=device, monitor=monitor, seed=42, dp_mode="dynamic",
        )
    bpb_diff = abs(res["parity_10m_50mb"]["superbatch_10m_50mb"]["test_bpb_overall"] - res["parity_10m_50mb"]["seq_10m_50mb"]["test_bpb_overall"])
    res["parity_10m_50mb"]["abs_test_bpb_diff"] = round(bpb_diff, 5)
    res["parity_10m_50mb"]["go_gate_le_0005"] = bool(bpb_diff <= 0.005)

    for tag, kind in (("seq_static_10m", "arm2_dp_seq"), ("superbatch_static_10m", "arm2_dp_superbatch")):
        res["parity_10m_50mb"][tag] = _train_generic_run(
            tag, kind, "10m", args.corpus_dir, os.path.join(OUT_ROOT, "stage6b", tag),
            target_bytes=25_000_000, batch_size=128, window_bytes=1024, lr=0.005,
            eval_every=65, device=device, monitor=monitor, seed=42, dp_mode="static",
        )
    st_diff = abs(res["parity_10m_50mb"]["superbatch_static_10m"]["test_bpb_overall"] - res["parity_10m_50mb"]["seq_static_10m"]["test_bpb_overall"])
    res["parity_10m_50mb"]["static_abs_test_bpb_diff"] = round(st_diff, 5)
    res["parity_10m_50mb"]["static_go_gate_le_0005"] = bool(st_diff <= 0.005)
    print(f"  [PARITY] Dynamic |ΔBPB|={bpb_diff:.5f} | Static |ΔBPB|={st_diff:.5f}", flush=True)

    # 3. M6.2 HardwareQuantizationGuard 640-layer empirical sweep
    print("\n=== STAGE 6B.3: M6.2 HardwareQuantizationGuard 640-Layer Sweep ===", flush=True)
    guard = HardwareQuantizationGuard()
    res["quant_guard_640l"] = guard.calibrate_on_device(device)
    print(f"  [M6.2] {res['quant_guard_640l']['summary']}", flush=True)

    # 4. 10M 25MB Precision & Checkpoint Window Pareto Table
    print("\n=== STAGE 6B.4: 10M Precision / Window Pareto ===", flush=True)
    for tag, dt_i, use_amp in (
        ("fp32_w1", 1, False),
        ("bf16_w1", 1, True),
        ("bf16_w2", 2, True),
        ("bf16_w3", 3, True),
        ("bf16_w6", 6, True),
    ):
        res["precision_window_pareto_10m"][tag] = _train_generic_run(
            tag, "arm2_dp_superbatch", "10m", args.corpus_dir, os.path.join(OUT_ROOT, "stage6b", tag),
            target_bytes=25_000_000, batch_size=128, window_bytes=1024, lr=0.005,
            eval_every=65, device=device, monitor=monitor, seed=42,
            ckpt_interval_override=dt_i, use_bf16_amp=use_amp,
        )

    # 5. 50M W=1K, 4K, 16K, 32K (BS=2) Peak VRAM Audit (Gate: <= 4.50 GB @ 32K!)
    print("\n=== STAGE 6B.5: 50M VRAM Sweep (W=1K..32K, BS=2) ===", flush=True)
    for kind in ("arm0_llama", "arm1_dp_bptt", "arm2_seq", "arm2_superbatch"):
        res["vram_50m_sweep"][kind] = {}
        for W in (1024, 4096, 16384, 32768):
            kbs, vr = _measure_step_kbs(kind, "50m", 2, W, args.corpus_dir, device, iters=3)
            res["vram_50m_sweep"][kind][f"W{W}"] = {"kbs": kbs, "vram_gb": vr}
            print(f"  [50M VRAM {kind:16s} W={W:5d}] {vr:.3f} GB | {kbs:.1f} KB/s", flush=True)

    # 6. 50M Throughput Gate Pre-Check (BS=128, W=1024)
    print("\n=== STAGE 6B.6: 50M Steady-State Throughput Pre-Check (BS=128, W=1024) ===", flush=True)
    for kind in ("arm0_llama", "arm1_dp_bptt", "arm2_seq", "arm2_superbatch"):
        kbs, vr = _measure_step_kbs(kind, "50m", 128, 1024, args.corpus_dir, device, iters=10)
        res["throughput_gate_50m"][kind] = {"kbs": kbs, "vram_gb": vr}
        print(f"  [50M GATE {kind:16s} BS=128] {kbs:.1f} KB/s | VRAM={vr:.3f} GB", flush=True)

    res["thermal"] = monitor.summary()
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\n[STAGE 6B COMPLETE] Saved {out_p}", flush=True)


def _profile_50m_models(corpus_dir: str, device: torch.device) -> dict:
    """Guardrail #3: Real PyTorch CPU+CUDA profiler telemetry (3 steps)."""
    out = {}
    lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=1024, batch_size=32, seed=42)
    for kind in ("arm0_llama", "arm1_dp_bptt", "arm2_seq", "arm2_superbatch"):
        is_llama = (kind == "arm0_llama")
        m = build_model("arm0", "50m", use_triton=True, tp_size=1).to(device) if is_llama else build_dp_model("50m", "dynamic", TAU_STAR, True, tp_size=1).to(device)
        b = lo.get_bpe_batch(device, batch_size=32) if is_llama else lo.get_byte_batch(device, batch_size=32)
        eng = AscentSandwichDP(m, lr=3.5e-3, use_amp=True) if kind == "arm2_seq" else (SuperBatchAscentDP(m, lr=3.5e-3, use_amp=True) if kind == "arm2_superbatch" else None)
        opt = None if eng is not None else _make_opt(m, lr=3e-3, is_dp=not is_llama)

        def _step():
            if is_llama:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l, _ = m.compute_loss(b["input_ids"], b["targets"])
                l.backward(); opt.step()
            elif eng is not None:
                eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=True)
            else:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, aux_l, _ = m.forward(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], return_aux=True)
                    l = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                l.backward(); opt.step()

        _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            profile_memory=True,
        ) as prof:
            for _ in range(3):
                _step()
            torch.cuda.synchronize()

        ka = prof.key_averages()
        total_cuda_us = sum(e.device_time_total for e in ka)
        total_calls = sum(e.count for e in ka if e.device_time_total > 0)
        top_ops = sorted([e for e in ka if e.device_time_total > 0], key=lambda e: e.device_time_total, reverse=True)[:5]
        out[kind] = {
            "total_cuda_time_ms_3steps": round(total_cuda_us / 1000.0, 2),
            "ms_per_step": round(total_cuda_us / 3000.0, 2),
            "cuda_kernel_launches_3steps": int(total_calls),
            "peak_vram_gb_bs32": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3),
            "top_cuda_ops": [{"op": e.key[:48], "device_ms": round(e.device_time_total / 1000.0, 2), "count": int(e.count)} for e in top_ops],
        }
        del m, eng, opt
        torch.cuda.empty_cache()
    return out


def run_stage_6c(args, device: torch.device, monitor: DualGPUThermalMonitor) -> None:
    os.makedirs(OUT_ROOT, exist_ok=True)
    out_p = os.path.join(OUT_ROOT, "stage6c_results.json")
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"runs_50m_200mb": {}, "runs_165m_250mb": {}, "vram_165m_32k": {}, "profiler_50m": {}, "phase5_heterogeneous_handoff": {}}

    def _save():
        res["thermal"] = monitor.summary()
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)

    # 1. 50M Official Showdown (200M Raw Bytes, BS=128, W=1024, TP=1)
    for tag, kind, lr in (
        ("arm0_llama_50m", "arm0_llama", 0.003),
        ("arm1_dp_bptt_50m", "arm1_dp_bptt", 0.004),
        ("arm2_dp_seq_50m", "arm2_dp_seq", 0.0035),
        ("arm2_dp_superbatch_50m", "arm2_dp_superbatch", 0.0035),
        ("arm2_dp_superbatch_bf16w2_50m", "arm2_dp_superbatch_bf16w2", 0.0035),
    ):
        if tag in res["runs_50m_200mb"]:
            continue
        res["runs_50m_200mb"][tag] = _train_generic_run(
            tag, kind, "50m", args.corpus_dir, os.path.join(OUT_ROOT, "runs_50m", tag),
            target_bytes=200_000_000, batch_size=128, window_bytes=1024, lr=lr,
            eval_every=190, device=device, monitor=monitor, seed=42,
        )
        _save()

    # 2. 165M Scale-Up Showdown (250M Raw Bytes, BS=64, W=1024, TP=1)
    for tag, kind, lr in (
        ("arm0_llama_165m", "arm0_llama", 0.002),
        ("arm1_dp_bptt_165m", "arm1_dp_bptt", 0.0025),
        ("arm2_dp_superbatch_165m", "arm2_dp_superbatch", 0.0025),
    ):
        if tag in res["runs_165m_250mb"]:
            continue
        res["runs_165m_250mb"][tag] = _train_generic_run(
            tag, kind, "150m", args.corpus_dir, os.path.join(OUT_ROOT, "runs_165m", tag),
            target_bytes=250_000_000, batch_size=64, window_bytes=1024, lr=lr,
            eval_every=380, device=device, monitor=monitor, seed=42,
        )
        _save()

    # 3. 165M W=32K (BS=2) VRAM Comparison
    if not res["vram_165m_32k"]:
        for kind in ("arm0_llama", "arm1_dp_bptt", "arm2_seq", "arm2_superbatch"):
            kbs, vr = _measure_step_kbs(kind, "150m", 2, 32768, args.corpus_dir, device, iters=3)
            res["vram_165m_32k"][kind] = {"kbs": kbs, "vram_gb": vr}
            print(f"  [165M 32K {kind:16s}] VRAM={vr:.3f} GB | {kbs:.1f} KB/s", flush=True)
        _save()

    # 4. PyTorch GPU Profiler Evidence
    if not res["profiler_50m"]:
        print("\n=== STAGE 6C.4: PyTorch GPU Profiler (Guardrail #3) ===", flush=True)
        res["profiler_50m"] = _profile_50m_models(args.corpus_dir, device)
        _save()

    # 5. Phase 5 CL Checkpoint Handoff Heterogeneous Benchmark
    if not res["phase5_heterogeneous_handoff"]:
        print("\n=== STAGE 6C.5: Phase 5 50M Arm 2-CL Heterogeneous Handoff ===", flush=True)
        rt = CalibratedUnifiedRuntime.load_or_calibrate(os.path.join(OUT_ROOT, "blackwell_runtime_calibration.json"))
        res["phase5_heterogeneous_handoff"] = benchmark_phase5_cl_handoff(device=device, runtime=rt)
        _save()

    print(f"\n[STAGE 6C COMPLETE] Saved {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["6a", "6b", "6c"], required=True)
    ap.add_argument("--corpus-dir", default="data/supernova_corpus")
    ap.add_argument("--thermal-log", default="results/supernova/thermal_log_phase6_sys.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(args.thermal_log), exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log,
        run_tag=f"phase6_sys_{args.stage}",
        warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        sample_interval_sec=1.0, is_rank0=True, device=device, tp_group=None,
    )
    monitor.start()
    try:
        if args.stage == "6a":
            run_stage_6a(args, device, monitor)
        elif args.stage == "6b":
            run_stage_6b(args, device, monitor)
        else:
            run_stage_6c(args, device, monitor)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
