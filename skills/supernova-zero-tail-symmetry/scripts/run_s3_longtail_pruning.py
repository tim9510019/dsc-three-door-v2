"""Section 7 S3 Benchmark: Real 5-Domain Long-Tail Pruning Data-Independence Curve.

Trains on pruned Train splits (prune_0, 20, 50, 80, 95) with fresh strictly-on-pruned-Train
32K BPE tokenizers, and ALWAYS evaluates on the FULL UNTOUCHED Test split (containing 100%
of long-tail + 4-byte OOV + Black Swan spikes) PLUS the Tail-Only 20% Test subset!

Includes:
  - 10M Full Pruning Ladder (arm0, arm1, arm2 adjoint_sandwich) with proportional budget (1-p)*50M
    and fixed-25M control at prune_50 / prune_80
  - 50M Go/No-Go Check (prune_50 = 100M bytes vs full 200M Arm 0 baseline)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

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
from supernova_models import FermatHarmonicCodec, build_model
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads, vocab_parallel_cross_entropy


@torch.no_grad()
def eval_tail_only_bpb(model, arm: str, corpus_dir: str, tail_meta_path: str, device: torch.device, window_bytes: int = 1024) -> float:
    """Evaluate exact BPB strictly on the untouched bottom-20% rarest TEST chunks."""
    model.eval()
    ln2 = math.log(2.0)
    is_byte = (arm != "arm0")
    tail_meta = json.load(open(tail_meta_path, "r", encoding="utf-8"))
    tok = None if is_byte else Tokenizer.from_file(os.path.join(corpus_dir, "bpe_32k.json"))
    lut = None if is_byte else build_raw_byte_to_bpe_lut(tok)

    tot_nll = 0.0
    tot_bytes = 0
    for dn, meta in tail_meta.items():
        raw = open(os.path.join(corpus_dir, "test", f"{dn}.bin"), "rb").read()
        for s, e in meta["spans"][:20]:
            ch = raw[s:min(e, s + window_bytes)]
            if len(ch) < 32:
                continue
            if is_byte:
                arr = np.frombuffer(ch, dtype=np.uint8).astype(np.int64)
                st = FermatHarmonicCodec.compute_utf8_states_np(arr) if meta["is_utf8"] else np.zeros_like(arr)
                x = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
                si = torch.from_numpy(st[:-1]).unsqueeze(0).to(device)
                st_t = torch.from_numpy(st[1:]).unsqueeze(0).to(device)
                fl = torch.tensor([meta["is_utf8"]], device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, utf8_s_in=si, utf8_s_target=st_t, is_utf8_text=fl, apply_utf8_mask=True)
                tot_nll += F.cross_entropy(logits.float().reshape(-1, 257), y.reshape(-1), reduction="sum").item()
                tot_bytes += int(y.numel())
            else:
                if meta["is_utf8"]:
                    ids = tok.encode(ch.decode("utf-8", errors="ignore")).ids
                else:
                    ids = lut[np.frombuffer(ch, dtype=np.uint8)].tolist()
                if len(ids) < 4:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loc = model(x)
                    nll = vocab_parallel_cross_entropy(loc, y, model.tok_emb.vocab_start, model.tok_emb.vocab_end,
                                                       reduction="sum", tp_group=model.tp_group, tp_size=model.tp_size)
                tot_nll += float(nll.item())
                tot_bytes += len(ch)
    return round(tot_nll / max(1, tot_bytes * ln2), 5)


def run_one_s3(
    arm: str,
    scale: str,
    corpus_dir: str,
    tail_meta_path: str,
    target_bytes: int,
    lr: float,
    batch_size: int,
    window_bytes: int,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    tp_group,
    monitor: DualGPUThermalMonitor,
    tag: str,
) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    m = build_model(arm=arm, scale=scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
    n_params = count_unique_global_params(m, tp_size)
    is_ascent = arm.startswith("arm2")
    is_bpe = (arm == "arm0")
    steps = max(4, math.ceil(target_bytes / (batch_size * window_bytes)))
    warmup = max(2, int(0.05 * steps))

    if is_ascent:
        eng = AscentSandwichEngine(m, lr=lr, eta=0.30, alpha_seed=0.25, num_segments=4,
                                   grad_clip=1.0, use_amp=True, tp_group=tp_group, mode="adjoint_sandwich")
        opt = None
    else:
        eng = None
        if not is_bpe:
            mp = [p for n, p in m.named_parameters() if "logit_scale" not in n]
            sp = [p for n, p in m.named_parameters() if "logit_scale" in n]
            opt = torch.optim.AdamW([{"params": mp, "lr": lr}, {"params": sp, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0}], betas=(0.9, 0.95), weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)

    tr_lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=window_bytes, batch_size=batch_size, seed=42)
    te_lo = AlignedCorpusLoader(corpus_dir, split="test", window_bytes=window_bytes, batch_size=32, seed=777)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    cool = 0.0
    bytes_seen = 0
    for s in range(1, steps + 1):
        cool += monitor.check_and_enforce(s)
        if s - 1 < warmup:
            cur_lr = lr * s / warmup
        else:
            prog = min(1.0, (s - 1 - warmup) / max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if is_ascent:
            eng.set_lr(cur_lr, cur_lr * 1.5)
            b = tr_lo.get_byte_batch(device)
            eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_bpe:
                    b = tr_lo.get_bpe_batch(device)
                    loss, _ = m.compute_loss(b["input_ids"], b["targets"])
                else:
                    b = tr_lo.get_byte_batch(device)
                    loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(m, tp_group)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        bytes_seen += b["raw_bytes"]

    active_sec = max(1e-6, time.monotonic() - t0 - cool)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    full_test = evaluate_bpb(m, arm, te_lo, device, num_batches=20, batch_size=32, window_bytes=window_bytes)
    tail_bpb = eval_tail_only_bpb(m, arm, corpus_dir, tail_meta_path, device, window_bytes=window_bytes)

    gpu_hours = (active_sec * tp_size) / 3600.0
    vram_hours = (peak_gb * tp_size * active_sec) / 3600.0
    res = {
        "tag": tag, "arm": arm, "scale": scale, "n_params": n_params,
        "raw_bytes_seen": bytes_seen, "active_sec": round(active_sec, 1),
        "gpu_hours_total": round(gpu_hours, 4), "vram_gb_hours": round(vram_hours, 3),
        "peak_vram_gb_per_gpu": round(peak_gb, 3),
        "full_test_bpb": full_test["overall_bpb"],
        "full_test_by_domain": full_test["by_domain"],
        "tail_only_20pct_bpb": tail_bpb,
    }
    if tp_rank == 0:
        print(f"[S3 {tag:24s}] bytes={bytes_seen/1e6:5.1f}MB | full={res['full_test_bpb']:.4f} | "
              f"tail20={tail_bpb:.4f} | {active_sec:6.1f}s | VRAM={peak_gb:.2f}GB", flush=True)
    del m, opt, eng
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="results/supernova/zero_tail/s3_longtail_results.json")
    parser.add_argument("--thermal-log", default="results/supernova/thermal_log_abc.jsonl")
    parser.add_argument("--skip-50m", action="store_true")
    args = parser.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    is_rank0 = (tp_rank == 0)
    if is_rank0:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if is_rank0 else None,
        run_tag="sec7_s3_pruning",
        is_rank0=is_rank0,
        device=device,
        tp_group=tp_group,
    )
    monitor.start()

    tail_meta = "data/supernova_corpus_s3/test_tail_only_meta.json"
    out = {"ladder_10m_proportional": [], "ladder_10m_fixed25mb": [], "gonogo_50m_prune50": []}
    try:
        # 1. 10M Full Pruning Ladder (proportional data budget (1-p)*50M bytes)
        lr_10m = {"arm0": 0.006, "arm1": 0.006, "arm2": 0.005}
        for pct in (0, 20, 50, 80, 95):
            cdir = "data/supernova_corpus" if pct == 0 else f"data/supernova_corpus_s3/prune_{pct}"
            target_b = max(4_000_000, int(round(50_000_000 * (100 - pct) / 100.0)))
            for arm in ("arm0", "arm1", "arm2"):
                r = run_one_s3(arm, "10m", cdir, tail_meta, target_b, lr_10m[arm], 128, 1024,
                               tp_rank, tp_size, device, tp_group, monitor, f"10m_p{pct}_{arm}")
                r["prune_pct"] = pct
                out["ladder_10m_proportional"].append(r)

        # 2. Fixed 25MB control at prune_50 and prune_80 (separates data diversity vs compute steps!)
        for pct in (50, 80):
            cdir = f"data/supernova_corpus_s3/prune_{pct}"
            for arm in ("arm0", "arm1"):
                r = run_one_s3(arm, "10m", cdir, tail_meta, 25_000_000, lr_10m[arm], 128, 1024,
                               tp_rank, tp_size, device, tp_group, monitor, f"10m_fix25_p{pct}_{arm}")
                r["prune_pct"] = pct
                out["ladder_10m_fixed25mb"].append(r)

        # 3. 50M Go/No-Go Check: prune_50 (100M bytes = 50% of Phase 2 200M budget!)
        if not args.skip_50m:
            lr_50m = {"arm0": 0.0042, "arm1": 0.0042, "arm2": 0.0042}
            cdir50 = "data/supernova_corpus_s3/prune_50"
            for arm in ("arm0", "arm1", "arm2"):
                r = run_one_s3(arm, "50m", cdir50, tail_meta, 100_000_000, lr_50m[arm], 128, 1024,
                               tp_rank, tp_size, device, tp_group, monitor, f"50m_p50_{arm}")
                r["prune_pct"] = 50
                out["gonogo_50m_prune50"].append(r)

        out["thermal"] = monitor.summary() if is_rank0 else {}
        if is_rank0:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            print(f"[SAVED] {args.out_json}", flush=True)
    finally:
        monitor.stop()
        if dist.is_initialized():
            dist.barrier()
        cleanup_tp()


if __name__ == "__main__":
    main()
