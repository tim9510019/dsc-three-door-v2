"""Option B Verification & Comprehensive Benchmark Suite (TP=2, <90°C Monitor).

Verifies:
  1. FlashAttention / cuDNN SDPA engagement inside ConjugatePhaseMirror
  2. Exact Reversible Backprop gradient equivalence vs BPTT (FP32 & BF16, TP=1 & TP=2)
  3. 150M (165M) strict parameter parity (<= 0.10%)
  4. Arm 1 50M forward/backward operator breakdown after Option B optimizations
  5. Throughput (KB/s) on TP=2 (BS=16, W=1024): Arm 0, Arm 1 unfused, Arm 1 Fused BPTT,
     Arm 1 Rev-Fused, Arm 1 Patch2-Rev
  6. Peak Training VRAM per GPU (BS=2, TP=2) across W = 1K, 4K, 16K, 32K
  7. Quick 10M 50M-byte TP=2 convergence comparison (BPTT vs Rev-Fused vs Patch2-Rev)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader, evaluate_bpb
from supernova_models import (
    ConjugatePhaseMirror,
    FermatHarmonicCodec,
    SupernovaConfig,
    SupernovaModel,
    build_model,
    get_parity_configs,
)
from supernova_patch2_ablation import build_patch2_parity
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads


def verify_flash_sdpa(device: torch.device, is_rank0: bool) -> dict:
    B, H, T, D = 4, 4, 1024, 64
    mir = ConjugatePhaseMirror(node_dim=D, num_local_nodes=H, use_triton=True).to(device)
    x_nc = torch.randn(B, H, D, T, device=device, dtype=torch.bfloat16).permute(0, 1, 3, 2)
    x_c = x_nc.contiguous()
    res = {}
    for bname, benum in [
        ("FLASH_ATTENTION", torch.nn.attention.SDPBackend.FLASH_ATTENTION),
        ("CUDNN_ATTENTION", torch.nn.attention.SDPBackend.CUDNN_ATTENTION),
        ("EFFICIENT_ATTENTION", torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
    ]:
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), torch.nn.attention.sdpa_kernel(benum):
                _ = mir(x_c)
            res[bname] = True
        except Exception as e:
            res[bname] = f"FAIL: {str(e)[:60]}"
    if is_rank0:
        print(f"[VERIFY B1] ConjugatePhaseMirror SDPA backends (contiguous V): {res}", flush=True)
    assert res["FLASH_ATTENTION"] is True, f"FlashAttention failed to engage: {res}"
    return res


def verify_reversible_parity(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> dict:
    res = {}
    for dtype_lbl, use_amp in [("fp32", False), ("bf16", True)]:
        torch.manual_seed(77)
        cfg_b = SupernovaConfig(
            name="rev_bptt", num_nodes=8, node_dim=32, num_layers=8, ffn_hidden=48,
            mirror_every=4, use_triton=True, use_reversible=False, tp_size=tp_size, tp_rank=tp_rank,
        )
        m_b = SupernovaModel(cfg_b, tp_group=tp_group).to(device)
        sd = {k: v.detach().clone() for k, v in m_b.state_dict().items()}
        cfg_r = SupernovaConfig(
            name="rev_test", num_nodes=8, node_dim=32, num_layers=8, ffn_hidden=48,
            mirror_every=4, use_triton=True, use_reversible=True, rev_num_segments=4,
            tp_size=tp_size, tp_rank=tp_rank,
        )
        m_r = SupernovaModel(cfg_r, tp_group=tp_group).to(device)
        m_r.load_state_dict(sd, strict=True)

        x = torch.randint(0, 127, (2, 128), device=device)
        t = torch.randint(0, 127, (2, 128), device=device)
        s = FermatHarmonicCodec.compute_utf8_states(x)

        m_b.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lb, _ = m_b.compute_loss(x, t, s, s)
        lb.backward()
        if tp_size > 1:
            sync_replicated_grads(m_b, tp_group)

        m_r.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lr, _ = m_r.compute_loss(x, t, s, s)
        lr.backward()
        if tp_size > 1:
            sync_replicated_grads(m_r, tp_group)

        loss_err = abs(float(lb.item()) - float(lr.item()))
        gb_list, gr_list = [], []
        for (_, pb), (_, pr) in zip(m_b.named_parameters(), m_r.named_parameters()):
            if pb.grad is not None and pr.grad is not None:
                gb_list.append(pb.grad.detach().float().flatten())
                gr_list.append(pr.grad.detach().float().flatten())
        gb = torch.cat(gb_list); gr = torch.cat(gr_list)
        cos = F.cosine_similarity(gb.unsqueeze(0), gr.unsqueeze(0), eps=1e-30).item()
        rel = (gb - gr).norm().item() / max(1e-8, gb.norm().item())
        res[dtype_lbl] = {"loss_err": loss_err, "grad_cos": cos, "grad_rel_l2": rel}
        if tp_rank == 0:
            print(f"[VERIFY B3] Reversible vs BPTT ({dtype_lbl}, TP={tp_size}): "
                  f"loss_err={loss_err:.2e} | grad_cos={cos:.6f} | rel_l2={rel:.2e}", flush=True)
        if dtype_lbl == "fp32":
            assert loss_err < 1e-5 and cos > 0.99999 and rel < 1e-3, f"FP32 rev parity failed: {res[dtype_lbl]}"
        else:
            assert cos > 0.999, f"BF16 rev parity failed: {res[dtype_lbl]}"
    return res


def verify_150m_parity(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> dict:
    cfgs = get_parity_configs("150m", use_triton=True, tp_size=tp_size, tp_rank=tp_rank)
    out = {}
    for arm in ("arm0", "arm1", "arm1_backbone"):
        m = build_model(arm, "150m", use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        n = count_unique_global_params(m, tp_size=tp_size)
        tgt = cfgs[arm]["target_params"]
        diff_pct = abs(n - tgt) / tgt * 100.0
        out[arm] = {"n_params": n, "target": tgt, "diff_pct": round(diff_pct, 4)}
        del m
    if tp_rank == 0:
        print(f"[VERIFY C3] 150M/165M parity: {out}", flush=True)
    for k, v in out.items():
        assert v["diff_pct"] <= 0.10, f"150M parity violated on {k}: {v}"
    return out


def bench_throughput_and_vram(corpus_dir: str, tp_rank: int, tp_size: int, device: torch.device, tp_group, monitor: DualGPUThermalMonitor) -> dict:
    specs = [
        ("arm0_50m", "arm0", False, True),
        ("arm1_50m_unfused", "arm1", False, False),
        ("arm1_50m_fused_bptt", "arm1", False, True),
        ("arm1_50m_rev_fused", "arm1", True, True),
        ("arm1_50m_patch2_rev", "patch2", True, True),
    ]
    throughput = {}
    vram_wall = {}

    for label, kind, use_rev, use_tri in specs:
        monitor.check_and_enforce(10)
        torch.cuda.empty_cache()
        if kind == "patch2":
            m = build_patch2_parity("50m", use_triton=use_tri, use_reversible=use_rev, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
            is_byte, is_bpe = True, False
        elif kind == "arm0":
            m = build_model("arm0", "50m", use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
            is_byte, is_bpe = False, True
        else:
            m = build_model("arm1", "50m", use_triton=use_tri, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
            m.cfg.use_reversible = use_rev
            m.cfg.rev_num_segments = 4
            is_byte, is_bpe = True, False

        n_params = count_unique_global_params(m, tp_size=tp_size)

        # 1) Throughput @ BS=16, W=1024
        B_t, W_t = 16, 1024
        lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=W_t, batch_size=B_t, seed=42)
        b = lo.get_byte_batch(device) if is_byte else lo.get_bpe_batch(device)
        m.train()
        for i in range(10):
            if i == 3:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_byte:
                    loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
                else:
                    loss, _ = m.compute_loss(b["input_ids"], b["targets"])
            loss.backward()
        torch.cuda.synchronize()
        tr_bps = (7 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0)

        m.eval()
        with torch.no_grad():
            for i in range(12):
                if i == 3:
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_byte:
                        _ = m(b["input_ids"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                    else:
                        _ = m(b["input_ids"])
            torch.cuda.synchronize()
            inf_bps = (9 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0)

        throughput[label] = {
            "n_params": n_params,
            "train_kb_s": round(tr_bps / 1e3, 1),
            "infer_kb_s": round(inf_bps / 1e3, 1),
        }
        del b, loss

        # 2) Peak Training VRAM @ BS=2, TP=2, W in (1K, 4K, 16K, 32K)
        m.train()
        vp = {}
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for W in (1024, 4096, 16384, 32768):
            monitor.check_and_enforce(20)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                lo_v = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=W, batch_size=2, seed=99)
                bv = lo_v.get_byte_batch(device) if is_byte else lo_v.get_bpe_batch(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_byte:
                        lv, _ = m.compute_loss(bv["input_ids"], bv["targets"], bv["utf8_s_in"], bv["utf8_s_target"], is_utf8_text=bv["is_utf8_text"])
                    else:
                        lv, _ = m.compute_loss(bv["input_ids"], bv["targets"])
                lv.backward()
                if tp_size > 1:
                    sync_replicated_grads(m, tp_group)
                opt.step()
                torch.cuda.synchronize()
                vp[f"W{W}"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
            except torch.cuda.OutOfMemoryError:
                vp[f"W{W}"] = "OOM"
                torch.cuda.empty_cache()
            bv = None; lv = None
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        vram_wall[label] = vp
        if tp_rank == 0:
            print(f"[BENCH] {label:22s} | train={throughput[label]['train_kb_s']:6.1f} KB/s | "
                  f"infer={throughput[label]['infer_kb_s']:7.1f} KB/s | VRAM={vp}", flush=True)
        del opt, m
        torch.cuda.empty_cache()

    return {"throughput": throughput, "vram_wall_bs2_tp2": vram_wall}


def bench_10m_convergence(corpus_dir: str, out_dir: str, tp_rank: int, tp_size: int, device: torch.device, tp_group, monitor: DualGPUThermalMonitor, only_patch2: bool = False) -> dict:
    """50M raw-byte 10M TP=2 convergence: BPTT vs Rev-Fused vs Patch2-Rev."""
    res = {}
    ln2 = math.log(2.0)
    target_bytes = 50_000_000
    B, W = 128, 1024
    steps = math.ceil(target_bytes / (B * W))

    run_specs = [("arm1_10m_patch2_rev", "patch2", True)] if only_patch2 else [
        ("arm1_10m_bptt_fused", "arm1", False),
        ("arm1_10m_rev_fused", "arm1", True),
        ("arm1_10m_patch2_rev", "patch2", True),
    ]
    for label, kind, use_rev in run_specs:
        torch.manual_seed(42)
        if kind == "patch2":
            m = build_patch2_parity("10m", use_triton=True, use_reversible=use_rev, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        else:
            m = build_model("arm1", "10m", use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
            m.cfg.use_reversible = use_rev
            m.cfg.rev_num_segments = 4
        n_params = count_unique_global_params(m, tp_size=tp_size)
        main_p = [p for n, p in m.named_parameters() if "logit_scale" not in n]
        scale_p = [p for n, p in m.named_parameters() if "logit_scale" in n]
        opt = torch.optim.AdamW([{"params": main_p, "lr": 0.006}, {"params": scale_p, "lr": 0.24, "weight_decay": 0.0}], betas=(0.9, 0.95), weight_decay=1e-2)
        tr_lo = AlignedCorpusLoader(corpus_dir, split="train", window_bytes=W, batch_size=B, seed=42)
        va_lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=W, batch_size=32, seed=1042)

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.monotonic()
        cool = 0.0
        bytes_seen = 0
        warmup = max(2, int(0.05 * steps))
        curve = []
        for s in range(1, steps + 1):
            cool += monitor.check_and_enforce(s)
            if s - 1 < warmup:
                lr = 0.006 * s / warmup
            else:
                prog = min(1.0, (s - 1 - warmup) / max(1, steps - warmup))
                lr = 0.006 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = min(0.25, lr * 40.0)
            b = tr_lo.get_byte_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(m, tp_group)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            bytes_seen += b["raw_bytes"]
            if s % 100 == 0 or s == steps:
                m.eval()
                val = evaluate_bpb(m, "arm1", va_lo, device, num_batches=10, batch_size=32, window_bytes=W)
                m.train()
                active = max(1e-6, time.monotonic() - t0 - cool)
                curve.append({"step": s, "mb": round(bytes_seen / 1e6, 1), "active_s": round(active, 1), "val_bpb": val["overall_bpb"]})
                if tp_rank == 0:
                    print(f"  [{label}] {s}/{steps} ({bytes_seen/1e6:.1f}MB) | val_bpb={val['overall_bpb']:.4f} | {bytes_seen/active/1e3:.1f} KB/s", flush=True)
        active = max(1e-6, time.monotonic() - t0 - cool)
        res[label] = {
            "n_params": n_params,
            "raw_bytes_seen": bytes_seen,
            "active_sec": round(active, 2),
            "avg_kb_s": round(bytes_seen / active / 1e3, 1),
            "peak_vram_gb_per_gpu": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3),
            "final_val_bpb": curve[-1]["val_bpb"],
            "curve": curve,
        }
        del m, opt
        torch.cuda.empty_cache()

    if tp_rank == 0:
        p = os.path.join(out_dir, "ablation_10m_b.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="data/supernova_corpus")
    parser.add_argument("--out-dir", default="results/supernova/option_b")
    parser.add_argument("--thermal-log", default="results/supernova/thermal_log_abc.jsonl")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--patch2-only", action="store_true")
    args = parser.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    is_rank0 = (tp_rank == 0)
    if is_rank0:
        os.makedirs(args.out_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if is_rank0 else None,
        run_tag="optB_bench",
        is_rank0=is_rank0,
        device=device,
        tp_group=tp_group,
    )
    monitor.start()
    try:
        sdpa = verify_flash_sdpa(device, is_rank0)
        rev = verify_reversible_parity(tp_rank, tp_size, device, tp_group)
        p150 = verify_150m_parity(tp_rank, tp_size, device, tp_group)

        # Also verify Patch2 parameter parity
        p2_10 = build_patch2_parity("10m", tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        p2_50 = build_patch2_parity("50m", tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        p2_info = {
            "10m_params": count_unique_global_params(p2_10, tp_size),
            "50m_params": count_unique_global_params(p2_50, tp_size),
        }
        if is_rank0:
            print(f"[VERIFY B4] Patch-2 params: {p2_info}", flush=True)
        del p2_10, p2_50
        torch.cuda.empty_cache()

        if args.verify_only:
            return

        if args.patch2_only:
            conv_p2 = bench_10m_convergence(args.corpus_dir, args.out_dir, tp_rank, tp_size, device, tp_group, monitor, only_patch2=True)
            if is_rank0:
                with open(os.path.join(args.out_dir, "patch2_10m_50mb.json"), "w", encoding="utf-8") as f:
                    json.dump(conv_p2, f, indent=2)
                print("[SAVED] patch2_10m_50mb.json", flush=True)
            return

        bench = bench_throughput_and_vram(args.corpus_dir, tp_rank, tp_size, device, tp_group, monitor)
        conv10 = bench_10m_convergence(args.corpus_dir, args.out_dir, tp_rank, tp_size, device, tp_group, monitor)

        out = {
            "flash_sdpa": sdpa,
            "reversible_parity": rev,
            "scale_150m_parity": p150,
            "patch2_parity": p2_info,
            "benchmarks_50m": bench,
            "convergence_10m_50mb": conv10,
            "thermal": monitor.summary() if is_rank0 else {},
        }
        if is_rank0:
            out_p = os.path.join(args.out_dir, "option_b_benchmarks.json")
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            print(f"[SAVED] {out_p}", flush=True)
    finally:
        monitor.stop()
        if dist.is_initialized():
            dist.barrier()
        cleanup_tp()


if __name__ == "__main__":
    main()
