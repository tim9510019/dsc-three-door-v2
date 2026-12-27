"""SUPERNOVA Unified Dual-GPU TP=2 Training Driver (with <90°C Active Thermal Monitor).

Supports:
  - Arms: arm0 (Llama BPTT), arm1 (Supernova BPTT), arm2 (Supernova Ascent Sandwich),
          arm1_backbone (33.6M), arm2_backbone (33.6M)
  - Phases: sweep10m, phase1, throughput50m, phase2
  - Native Dual-GPU TP=2 via torchrun --nproc_per_node=2 (also supports single GPU)
  - Continuous NVML Dual-GPU Thermal Monitor (78C throttle / 83C pause->74C / 88C emergency abort)
  - Dual tracking: Equal Raw Bytes Seen AND Equal Active Wall-Clock Time (excluding cooldown sleeps)
  - Equal-Raw-Bytes milestone checkpointing & JSONL telemetry logging
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
for p in (_HERE, _ARCH, _CORPUS):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader, evaluate_bpb
from ascent_sandwich_engine import AscentSandwichEngine
from supernova_models import build_model, get_parity_configs
from thermal_monitor import DualGPUThermalMonitor, ThermalAbortError
from tp2_parallel import (
    cleanup_tp,
    compute_tp_grad_norm,
    count_unique_global_params,
    init_tp,
    save_tp_checkpoint,
    sync_replicated_grads,
)


def cosine_lr_with_warmup(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def run_training(
    arm: str,
    scale: str,
    corpus_dir: str,
    out_dir: str,
    target_bytes: int,
    batch_size: int,
    window_bytes: int,
    lr: float,
    codec_lr: Optional[float],
    eta: float,
    alpha_seed: float,
    num_segments: int,
    weight_decay: float,
    grad_clip: Optional[float],
    use_triton: bool,
    eval_every_steps: int,
    eval_batches: int,
    eval_batch_size: int,
    byte_milestones: List[int],
    thermal_log: str,
    warn_temp: float,
    pause_temp: float,
    resume_temp: float,
    abort_temp: float,
    seed: int = 42,
    save_final_ckpt: bool = True,
    max_steps_override: Optional[int] = None,
    run_tag: Optional[str] = None,
    grad_accum: int = 1,
    ascent_mode: str = "ascent_v1",
    seg_layers: int = 3,
    inner_steps: int = 1,
    alpha_seed_min: Optional[float] = None,
    use_reversible: bool = False,
    rev_segments: int = 4,
) -> dict:
    tp_rank, tp_size, world_size, device, tp_group = init_tp()
    is_rank0 = (tp_rank == 0)
    tag = run_tag or f"{scale}_{arm}"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_rank0:
        os.makedirs(out_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    monitor = DualGPUThermalMonitor(
        log_path=thermal_log if is_rank0 else None,
        run_tag=tag,
        warn_temp=warn_temp,
        pause_temp=pause_temp,
        resume_temp=resume_temp,
        abort_temp=abort_temp,
        sample_interval_sec=1.0,
        is_rank0=is_rank0,
        device=device,
        tp_group=tp_group,
    )
    monitor.start()

    try:
        model = build_model(arm=arm, scale=scale, use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        if arm != "arm0" and hasattr(model, "cfg"):
            model.cfg.use_reversible = use_reversible
            model.cfg.rev_num_segments = rev_segments
        n_params = count_unique_global_params(model, tp_size=tp_size)
        is_ascent = arm.startswith("arm2")
        is_bpe = (arm == "arm0")

        bytes_per_step = batch_size * grad_accum * window_bytes
        total_steps = max(1, math.ceil(target_bytes / bytes_per_step))
        if max_steps_override is not None:
            total_steps = max_steps_override
        warmup_steps = max(2, int(0.05 * total_steps))

        if is_ascent:
            engine = AscentSandwichEngine(
                model,
                lr=lr,
                codec_lr=(codec_lr if codec_lr is not None else lr),
                weight_decay=weight_decay,
                eta=eta,
                alpha_seed=alpha_seed,
                num_segments=num_segments,
                grad_clip=grad_clip,
                use_amp=True,
                tp_group=tp_group,
                diag_interval=max(10, eval_every_steps // 2),
                mode=ascent_mode,
                seg_layers=seg_layers,
                inner_steps=inner_steps,
            )
            optimizer = None
        else:
            engine = None
            if arm != "arm0":
                # Give FermatHarmonicCodec.logit_scale dedicated fast LR for Parseval temperature adaptation
                main_params = [p for n, p in model.named_parameters() if "logit_scale" not in n]
                scale_params = [p for n, p in model.named_parameters() if "logit_scale" in n]
                optimizer = torch.optim.AdamW(
                    [
                        {"params": main_params, "lr": lr},
                        {"params": scale_params, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0},
                    ],
                    betas=(0.9, 0.95),
                    weight_decay=weight_decay,
                )
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

        train_loader = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=seed)
        val_loader = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=window_bytes, batch_size=eval_batch_size, seed=seed + 1000)

        if is_rank0:
            print(f"\n=== START {tag} | TP={tp_size} | params={n_params:,} | steps={total_steps} | "
                  f"target={target_bytes/1e6:.1f}MB | BS={batch_size} W={window_bytes} | "
                  f"lr={lr} eta={eta if is_ascent else 'N/A'} triton={use_triton} ===", flush=True)

        metrics_path = os.path.join(out_dir, "metrics.jsonl")
        metrics_fp = open(metrics_path, "w", encoding="utf-8") if is_rank0 else None

        torch.cuda.reset_peak_memory_stats(device)
        t_wall_start = time.monotonic()
        total_cooldown_sec = 0.0
        raw_bytes_seen = 0
        tokens_seen = 0
        nan_count = 0
        rho_hist: List[float] = []
        krein_hist: List[float] = []
        saved_milestones = set()
        last_val_bpb = float("nan")
        last_val_doms: Dict[str, float] = {}
        best_val_bpb = float("inf")
        ln2 = math.log(2.0)

        def _emergency_save():
            ckpt_p = os.path.join(out_dir, "ckpt_emergency.pt")
            save_tp_checkpoint(ckpt_p, model, {"arm": arm, "scale": scale, "step": step_idx, "raw_bytes_seen": raw_bytes_seen}, tp_rank, tp_size)

        # Initial step-0 baseline eval
        step_idx = 0
        val0 = evaluate_bpb(model, arm, val_loader, device, num_batches=eval_batches, batch_size=eval_batch_size, window_bytes=window_bytes)
        last_val_bpb = val0["overall_bpb"]
        last_val_doms = val0["by_domain"]
        if is_rank0:
            rec0 = {
                "step": 0, "raw_bytes_seen": 0, "tokens_seen": 0,
                "active_compute_sec": 0.0, "wall_clock_sec": 0.0, "cooldown_sec": 0.0,
                "train_bpb": None, "val_bpb": last_val_bpb, "val_bpb_by_domain": last_val_doms,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3),
                "bytes_per_sec": 0.0, "grad_norm": 0.0, "nan_count": 0,
            }
            metrics_fp.write(json.dumps(rec0) + "\n")
            metrics_fp.flush()
            print(f"  [step     0/{total_steps}] val_bpb={last_val_bpb:.4f}", flush=True)

        train_bpb_ema = None
        for step_idx in range(1, total_steps + 1):
            # Active Dual-GPU <90C thermal enforcement in strict TP=2 lockstep!
            slept = monitor.check_and_enforce(step_idx, on_emergency_save=_emergency_save)
            total_cooldown_sec += slept

            cur_lr = cosine_lr_with_warmup(step_idx - 1, total_steps, lr, warmup_steps)
            if is_ascent:
                cur_c_lr = cosine_lr_with_warmup(step_idx - 1, total_steps, codec_lr if codec_lr is not None else lr * 1.5, warmup_steps)
                engine.set_lr(cur_lr, cur_c_lr)
                if alpha_seed_min is not None:
                    prog = float(step_idx - 1) / float(max(1, total_steps - 1))
                    cur_alpha = alpha_seed_min + 0.5 * (alpha_seed - alpha_seed_min) * (1.0 + math.cos(math.pi * prog))
                    engine.set_alpha_seed(cur_alpha)
                batch = train_loader.get_byte_batch(device)
                stats = engine.step(
                    batch["input_ids"], batch["targets"],
                    batch["utf8_s_in"], batch["utf8_s_target"],
                    is_utf8_text=batch["is_utf8_text"],
                    apply_utf8_mask=True,
                    verify_cut=(step_idx <= 3 or step_idx % 200 == 0),
                )
                loss_val = stats["loss"]
                grad_norm = 0.0
                if stats["nan_detected"]:
                    nan_count += 1
                if math.isfinite(stats["rho_mean"]):
                    rho_hist.append(stats["rho_mean"])
                if math.isfinite(stats["krein_drift"]):
                    krein_hist.append(stats["krein_drift"])
                step_bytes = batch["raw_bytes"]
                step_tokens = step_bytes
                step_bpb = loss_val / ln2 if math.isfinite(loss_val) else float("nan")
            else:
                optimizer.param_groups[0]["lr"] = cur_lr
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
                optimizer.zero_grad(set_to_none=True)
                step_bytes = 0
                step_tokens = 0
                loss_val_acc = 0.0
                bpb_num_acc = 0.0
                bad_step = False
                for _ga in range(grad_accum):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        if is_bpe:
                            batch = train_loader.get_bpe_batch(device)
                            loss, _ = model.compute_loss(batch["input_ids"], batch["targets"])
                            sb = batch["raw_bytes"]
                            st = batch["num_tokens"]
                            bpb_num_acc += float(loss.detach().item()) * st
                        else:
                            batch = train_loader.get_byte_batch(device)
                            loss, _ = model.compute_loss(
                                batch["input_ids"], batch["targets"],
                                batch["utf8_s_in"], batch["utf8_s_target"],
                                is_utf8_text=batch["is_utf8_text"],
                                apply_utf8_mask=True,
                            )
                            sb = batch["raw_bytes"]
                            st = sb
                            bpb_num_acc += float(loss.detach().item()) * sb
                    lv = float(loss.detach().item())
                    if not math.isfinite(lv):
                        bad_step = True
                        break
                    (loss / float(grad_accum)).backward()
                    loss_val_acc += lv / float(grad_accum)
                    step_bytes += sb
                    step_tokens += st
                loss_val = loss_val_acc
                step_bpb = bpb_num_acc / max(1.0, step_bytes * ln2)
                if bad_step:
                    nan_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    grad_norm = float("nan")
                else:
                    if tp_size > 1:
                        sync_replicated_grads(model, tp_group)
                    grad_norm = compute_tp_grad_norm(model, tp_group)
                    if grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            raw_bytes_seen += step_bytes
            tokens_seen += step_tokens
            if math.isfinite(step_bpb):
                train_bpb_ema = step_bpb if train_bpb_ema is None else (0.9 * train_bpb_ema + 0.1 * step_bpb)

            # Check milestone saves (Equal Raw Bytes Seen!)
            for ms in byte_milestones:
                if ms not in saved_milestones and raw_bytes_seen >= ms:
                    saved_milestones.add(ms)
                    if save_final_ckpt:
                        ckpt_p = os.path.join(out_dir, f"ckpt_{ms // 1_000_000}MB.pt")
                        save_tp_checkpoint(ckpt_p, model, {"arm": arm, "scale": scale, "step": step_idx, "raw_bytes_seen": raw_bytes_seen, "lr": lr, "eta": eta}, tp_rank, tp_size)

            do_eval = (step_idx % eval_every_steps == 0) or (step_idx == total_steps)
            if do_eval:
                val = evaluate_bpb(model, arm, val_loader, device, num_batches=eval_batches, batch_size=eval_batch_size, window_bytes=window_bytes)
                last_val_bpb = val["overall_bpb"]
                last_val_doms = val["by_domain"]
                if math.isfinite(last_val_bpb) and last_val_bpb < best_val_bpb:
                    best_val_bpb = last_val_bpb

                wall_sec = time.monotonic() - t_wall_start
                active_sec = max(1e-6, wall_sec - total_cooldown_sec)
                bps = raw_bytes_seen / active_sec
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                temps = monitor.get_current_temps() if is_rank0 else {}
                powers = monitor.get_current_powers() if is_rank0 else {}
                if is_rank0:
                    rec = {
                        "step": step_idx,
                        "raw_bytes_seen": raw_bytes_seen,
                        "tokens_seen": tokens_seen,
                        "active_compute_sec": round(active_sec, 2),
                        "wall_clock_sec": round(wall_sec, 2),
                        "cooldown_sec": round(total_cooldown_sec, 2),
                        "lr": cur_lr,
                        "train_bpb": round(train_bpb_ema, 5) if train_bpb_ema is not None else None,
                        "val_bpb": last_val_bpb,
                        "val_bpb_by_domain": last_val_doms,
                        "peak_vram_gb": round(peak_gb, 3),
                        "bytes_per_sec": round(bps, 1),
                        "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                        "nan_count": nan_count,
                        "gpu0_temp_c": temps.get(0, -1),
                        "gpu1_temp_c": temps.get(1, -1),
                        "gpu0_power_w": powers.get(0, -1),
                        "gpu1_power_w": powers.get(1, -1),
                    }
                    if is_ascent:
                        rec["ascent_rho_mean"] = round(sum(rho_hist[-20:]) / max(1, len(rho_hist[-20:])), 5) if rho_hist else None
                        rec["theoretical_1_minus_eta"] = round(1.0 - eta, 5)
                        rec["krein_drift_mean"] = round(sum(krein_hist[-20:]) / max(1, len(krein_hist[-20:])), 6) if krein_hist else None
                    metrics_fp.write(json.dumps(rec) + "\n")
                    metrics_fp.flush()
                    print(f"  [step {step_idx:5d}/{total_steps}] {raw_bytes_seen/1e6:6.1f}MB | "
                          f"tr={train_bpb_ema:.4f} val={last_val_bpb:.4f} | {bps/1e3:6.1f} KB/s | "
                          f"VRAM={peak_gb:.2f}GB | T0={temps.get(0,-1):.0f}C T1={temps.get(1,-1):.0f}C"
                          + (f" | rho={rec['ascent_rho_mean']}" if is_ascent else ""),
                          flush=True)

        if save_final_ckpt:
            save_tp_checkpoint(
                os.path.join(out_dir, "ckpt_final.pt"),
                model,
                {
                    "arm": arm, "scale": scale, "step": total_steps,
                    "raw_bytes_seen": raw_bytes_seen, "tokens_seen": tokens_seen,
                    "n_params": n_params, "lr": lr, "eta": eta, "alpha_seed": alpha_seed,
                    "val_bpb": last_val_bpb, "best_val_bpb": best_val_bpb,
                    "use_triton": use_triton,
                },
                tp_rank, tp_size,
            )

        wall_total = time.monotonic() - t_wall_start
        active_total = max(1e-6, wall_total - total_cooldown_sec)
        t_summ = monitor.summary() if is_rank0 else {}
        summary = {
            "run_tag": tag,
            "arm": arm,
            "scale": scale,
            "tp_size": tp_size,
            "n_params": n_params,
            "lr": lr,
            "codec_lr": codec_lr,
            "eta": eta if is_ascent else None,
            "alpha_seed": alpha_seed if is_ascent else None,
            "ascent_mode": ascent_mode if is_ascent else None,
            "seg_layers": seg_layers if (is_ascent and ascent_mode == "dtp_seg") else None,
            "use_reversible": use_reversible if arm != "arm0" else False,
            "rev_segments": rev_segments if (arm != "arm0" and use_reversible) else None,
            "batch_size": batch_size,
            "window_bytes": window_bytes,
            "total_steps": total_steps,
            "raw_bytes_seen": raw_bytes_seen,
            "tokens_seen": tokens_seen,
            "active_compute_sec": round(active_total, 2),
            "wall_clock_sec": round(wall_total, 2),
            "cooldown_sec": round(total_cooldown_sec, 2),
            "avg_bytes_per_sec": round(raw_bytes_seen / active_total, 1),
            "peak_vram_gb_per_gpu": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3),
            "final_val_bpb": last_val_bpb,
            "best_val_bpb": best_val_bpb,
            "final_val_bpb_by_domain": last_val_doms,
            "nan_count": nan_count,
            "ascent_rho_overall": round(sum(rho_hist) / len(rho_hist), 5) if rho_hist else None,
            "theoretical_1_minus_eta": round(1.0 - eta, 5) if is_ascent else None,
            "krein_drift_overall": round(sum(krein_hist) / len(krein_hist), 6) if krein_hist else None,
            "thermal": t_summ,
            "use_triton": use_triton,
        }
        if is_rank0:
            metrics_fp.close()
            with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"=== DONE {tag} | val_bpb={last_val_bpb:.4f} | best={best_val_bpb:.4f} | "
                  f"active={active_total:.1f}s cooldown={total_cooldown_sec:.1f}s | "
                  f"VRAM={summary['peak_vram_gb_per_gpu']:.2f}GB | "
                  f"maxT=({t_summ.get('max_temp_gpu0_c')},{t_summ.get('max_temp_gpu1_c')})C ===", flush=True)
        return summary
    finally:
        monitor.stop()
        if dist.is_initialized():
            dist.barrier()
        cleanup_tp()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["arm0", "arm1", "arm2", "arm1_backbone", "arm2_backbone"])
    parser.add_argument("--scale", default="10m", choices=["10m", "50m", "150m"])
    parser.add_argument("--corpus-dir", default="data/supernova_corpus")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-bytes", type=int, default=100_000_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-bytes", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--codec-lr", type=float, default=None)
    parser.add_argument("--eta", type=float, default=0.30)
    parser.add_argument("--alpha-seed", type=float, default=0.10)
    parser.add_argument("--num-segments", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--no-triton", action="store_true")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--milestones-mb", type=int, nargs="*", default=[])
    parser.add_argument("--thermal-log", default="results/supernova/thermal_log.jsonl")
    parser.add_argument("--warn-temp", type=float, default=78.0)
    parser.add_argument("--pause-temp", type=float, default=83.0)
    parser.add_argument("--resume-temp", type=float, default=74.0)
    parser.add_argument("--abort-temp", type=float, default=88.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save-ckpt", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--ascent-mode", default="ascent_v1", choices=["ascent_v1", "dtp_pure", "dtp_seg", "adjoint_sandwich"])
    parser.add_argument("--seg-layers", type=int, default=3)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--alpha-seed-min", type=float, default=None)
    parser.add_argument("--use-reversible", action="store_true")
    parser.add_argument("--rev-segments", type=int, default=4)
    args = parser.parse_args()

    run_training(
        arm=args.arm,
        scale=args.scale,
        corpus_dir=args.corpus_dir,
        out_dir=args.out_dir,
        target_bytes=args.target_bytes,
        batch_size=args.batch_size,
        window_bytes=args.window_bytes,
        lr=args.lr,
        codec_lr=args.codec_lr,
        eta=args.eta,
        alpha_seed=args.alpha_seed,
        num_segments=args.num_segments,
        weight_decay=args.weight_decay,
        grad_clip=None if args.no_clip else args.grad_clip,
        use_triton=not args.no_triton,
        eval_every_steps=args.eval_every,
        eval_batches=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        byte_milestones=[m * 1_000_000 for m in args.milestones_mb],
        thermal_log=args.thermal_log,
        warn_temp=args.warn_temp,
        pause_temp=args.pause_temp,
        resume_temp=args.resume_temp,
        abort_temp=args.abort_temp,
        seed=args.seed,
        save_final_ckpt=not args.no_save_ckpt,
        max_steps_override=args.max_steps,
        run_tag=args.run_tag,
        grad_accum=args.grad_accum,
        ascent_mode=args.ascent_mode,
        seg_layers=args.seg_layers,
        inner_steps=args.inner_steps,
        alpha_seed_min=args.alpha_seed_min,
        use_reversible=args.use_reversible,
        rev_segments=args.rev_segments,
    )


if __name__ == "__main__":
    main()
