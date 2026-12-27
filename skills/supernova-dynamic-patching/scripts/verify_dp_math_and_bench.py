"""Comprehensive 5-Test Mathematical Verification & Stage 4B TP=2 Benchmark Suite.

Verifies:
  1. Strict Zero-Leakage Causality (mutate future bytes x[:, k+1:] at 5 positions)
  2. Exact Krein Energy Additivity across ALL patch lengths k in [1..8] (R=4 & R=8)
  3. Strict Parameter Parity (<= +/-0.10% of Arm 0) & Hourglass split (Front<=5%, BB>=90%, Back<=5%)
  4. Exact TP=1 <-> TP=2 Parity + Reversible Backprop Parity + Arm 2 grad_fn is None
  5. Stage 4B Throughput (BS=16 & BS=128) & 32K VRAM Wall (BS=2, W=1K/4K/16K/32K) at 50M & 165M
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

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

from aligned_dataloader import AlignedCorpusLoader
from supernova_dp_models import (
    AscentSandwichDP,
    IsometricOrthogonalBridge,
    build_dp_model,
)
from supernova_models import FermatHarmonicCodec, get_parity_configs
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads


def _shard_dp_state_for_tp(sd_full: dict, m_tp) -> dict:
    """Shard a TP=1 SupernovaDPModel state_dict onto rank r of TP=2."""
    tp_rank = m_tp.tp_rank
    tp_size = m_tp.tp_size
    out = {}
    for k, v in sd_full.items():
        if k not in m_tp.state_dict():
            continue
        tgt = m_tp.state_dict()[k]
        if v.shape == tgt.shape:
            out[k] = v.clone()
        else:
            # Find the sharded dimension
            sharded = False
            for d in range(v.dim()):
                if v.size(d) == tgt.size(d) * tp_size:
                    out[k] = v.narrow(d, tp_rank * tgt.size(d), tgt.size(d)).contiguous().clone()
                    sharded = True
                    break
            assert sharded, f"Cannot shard {k}: {v.shape} -> {tgt.shape}"
    return out


def test1_zero_leakage_causality(device: torch.device) -> dict:
    results = {}
    loader = AlignedCorpusLoader("data/supernova_corpus", split="val", window_bytes=128, batch_size=4, seed=11)
    b = loader.get_byte_batch(device)
    x0 = b["input_ids"].clone()
    si0 = b["utf8_s_in"].clone()
    st0 = b["utf8_s_target"].clone()
    fl = b["is_utf8_text"].clone()
    for mode in ("static", "dynamic"):
        torch.manual_seed(7)
        m = build_dp_model(scale="10m", mode=mode, tau=0.3, use_triton=True, tp_size=1, tp_rank=0).to(device).eval()
        with torch.no_grad():
            ref_logits = m(x0, utf8_s_in=si0, utf8_s_target=st0, is_utf8_text=fl).float()
        max_err = 0.0
        for k in (10, 27, 43, 64, 99):
            xm = x0.clone()
            # Mutate strictly future positions k+1..T-1
            xm[:, k + 1:] = torch.randint(0, 128, xm[:, k + 1:].shape, device=device)
            # Recompute UTF-8 states strictly causally
            sim = torch.zeros_like(xm)
            stm = torch.zeros_like(xm)
            for bi in range(xm.shape[0]):
                if fl[bi]:
                    arr = xm[bi].cpu().numpy()
                    s_arr = FermatHarmonicCodec.compute_utf8_states_np(arr)
                    sim[bi] = torch.from_numpy(s_arr).to(device)
                    # Note target state at t<=k depends ONLY on bytes <=k; keep stm[:, :k+1] == st0[:, :k+1]
                    stm[bi, :k + 1] = st0[bi, :k + 1]
                    stm[bi, k + 1:] = 0
            with torch.no_grad():
                mut_logits = m(xm, utf8_s_in=sim, utf8_s_target=stm, is_utf8_text=fl).float()
            err = (ref_logits[:, :k + 1] - mut_logits[:, :k + 1]).abs().max().item()
            max_err = max(max_err, err)
        assert max_err < 1e-4, f"CAUSALITY LEAK in {mode}: max_err={max_err}"
        results[mode] = max_err
    print(f"[PASS] Test 1 (Zero-Leakage Causality): {results}")
    return results


def test2_krein_energy_additivity(device: torch.device) -> dict:
    res = {}
    for d_byte, d_patch in ((256, 512), (256, 1024)):
        bridge = IsometricOrthogonalBridge(d_byte=d_byte, d_patch=d_patch, p_max=8).to(device)
        for dt_name, dt, tol in (("float64", torch.float64, 1e-12), ("float32_tf32", torch.float32, 5e-4)):
            max_ep_rel, max_em_rel, max_q_rel = 0.0, 0.0, 0.0
            for k in range(1, 9):
                torch.manual_seed(100 + k)
                B, T = 4, k
                up = torch.randn(B, T, d_byte, device=device, dtype=dt)
                um = torch.randn(B, T, d_byte, device=device, dtype=dt) * 0.7
                # Inject 100x Black Swan spike on slot 0 to verify energy penetration!
                up[:, 0] *= 100.0
                pid = torch.arange(B, device=device).unsqueeze(1).expand(B, k)
                slot = torch.arange(k, device=device).unsqueeze(0).expand(B, k)
                zp, zm = bridge.fold(up, um, pid, slot, B)
                ep_tgt = up.pow(2).sum(dim=(1, 2))
                em_tgt = um.pow(2).sum(dim=(1, 2))
                ep_got = zp.pow(2).sum(dim=-1)
                em_got = zm.pow(2).sum(dim=-1)
                q_tgt = ep_tgt - em_tgt
                q_got = ep_got - em_got
                ep_r = ((ep_got - ep_tgt).abs() / ep_tgt.clamp_min(1e-6)).max().item()
                em_r = ((em_got - em_tgt).abs() / em_tgt.clamp_min(1e-6)).max().item()
                q_r = ((q_got - q_tgt).abs() / (ep_tgt + em_tgt).clamp_min(1e-6)).max().item()
                max_ep_rel = max(max_ep_rel, ep_r)
                max_em_rel = max(max_em_rel, em_r)
                max_q_rel = max(max_q_rel, q_r)
            assert max_ep_rel < tol and max_em_rel < tol and max_q_rel < tol, (
                f"Krein violation R={d_patch//d_byte} ({dt_name}): {max_ep_rel}, {max_em_rel}, {max_q_rel}"
            )
            res[f"R{d_patch // d_byte}_{dt_name}"] = {"max_ep_rel": max_ep_rel, "max_em_rel": max_em_rel, "max_q_rel": max_q_rel}
    print(f"[PASS] Test 2 (Exact Krein Additivity k=1..8): {res}")
    return res


def test3_parameter_parity() -> dict:
    out = {}
    for scale in ("10m", "50m", "150m"):
        base = get_parity_configs(scale=scale, use_triton=True, tp_size=1, tp_rank=0)
        target = base["arm0"]["target_params"]
        m = build_dp_model(scale=scale, mode="dynamic", use_triton=True, tp_size=1, tp_rank=0)
        bd = m.param_breakdown()
        diff_pct = abs(bd["total"] - target) / target * 100.0
        assert diff_pct <= 0.10, f"Parity error at {scale}: {diff_pct:.4f}% ({bd['total']} vs {target})"
        assert bd["frontend_pct"] <= 5.0 and bd["backend_pct"] <= 5.0 and bd["backbone_pct"] >= 90.0, f"Hourglass split violated at {scale}: {bd}"
        out[scale] = {"arm0_target": target, "dp_diff_pct": round(diff_pct, 4), **bd}
        del m
    print(f"[PASS] Test 3 (Parameter Parity & Hourglass Split):")
    for sc, v in out.items():
        print(f"  {sc:4s}: dp={v['total']:,} vs arm0={v['arm0_target']:,} (diff={v['dp_diff_pct']:.4f}%) | "
              f"front={v['frontend_pct']}% | bb={v['backbone_pct']}% | back={v['backend_pct']}%")
    return out


def test4_tp_and_reversible_parity(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> dict:
    loader = AlignedCorpusLoader("data/supernova_corpus", split="val", window_bytes=256, batch_size=4, seed=21)
    b = loader.get_byte_batch(device)
    torch.manual_seed(123)
    m_ref = build_dp_model(scale="10m", mode="dynamic", tau=0.2, use_triton=True, use_reversible=False, tp_size=1, tp_rank=0).to(device)
    sd_full = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}

    # 4a. FP32 BPTT vs Reversible BPTT (TP=1, exact IEEE FP32 without TF32 noise)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    m_rev = build_dp_model(scale="10m", mode="dynamic", tau=0.2, use_triton=True, use_reversible=True, tp_size=1, tp_rank=0).to(device)
    m_rev.load_state_dict(sd_full)
    l_ref, _ = m_ref.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
    l_ref.backward()
    l_rev, _ = m_rev.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
    l_rev.backward()
    gv_ref = torch.cat([p.grad.float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])
    gv_rev = torch.cat([p.grad.float().reshape(-1) for p in m_rev.parameters() if p.grad is not None])
    rev_cos_fp32 = F.cosine_similarity(gv_ref.unsqueeze(0), gv_rev.unsqueeze(0), eps=1e-30).item()
    rev_loss_err = abs(l_ref.item() - l_rev.item())
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    assert rev_cos_fp32 > 0.99999 and rev_loss_err < 1e-5, f"Rev FP32 mismatch: loss_err={rev_loss_err}, cos={rev_cos_fp32}"

    # 4b. BF16 BPTT vs Reversible BPTT (TP=1)
    m_ref.zero_grad(set_to_none=True); m_rev.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lb_ref, _ = m_ref.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
    lb_ref.backward()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lb_rev, _ = m_rev.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
    lb_rev.backward()
    gvb_ref = torch.cat([p.grad.float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])
    gvb_rev = torch.cat([p.grad.float().reshape(-1) for p in m_rev.parameters() if p.grad is not None])
    rev_cos_bf16 = F.cosine_similarity(gvb_ref.unsqueeze(0), gvb_rev.unsqueeze(0), eps=1e-30).item()
    assert rev_cos_bf16 > 0.9999, f"Rev BF16 mismatch: cos={rev_cos_bf16}"

    # 4c. TP=1 vs TP=2 Exact Parity + Arm 2 verify_cut (assert grad_fn is None!)
    tp_res = {}
    if tp_size > 1:
        m_tp = build_dp_model(scale="10m", mode="dynamic", tau=0.2, use_triton=True, use_reversible=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        m_tp.load_state_dict(_shard_dp_state_for_tp(sd_full, m_tp))
        m_ref.zero_grad(set_to_none=True)
        l1, _ = m_ref.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
        l1.backward()
        l2, _ = m_tp.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
        l2.backward()
        sync_replicated_grads(m_tp, tp_group)
        tp_loss_err = abs(l1.item() - l2.item())

        # Check replicated grads match rank0 reference
        rep_cos_min = 1.0
        bad_params = []
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_tp.named_parameters()):
            if p1.shape == p2.shape and p1.grad is not None and p2.grad is not None and p1.grad.norm() > 1e-8:
                c = F.cosine_similarity(p1.grad.float().reshape(1, -1), p2.grad.float().reshape(1, -1), eps=1e-30).item()
                if c < 0.9999:
                    bad_params.append((n1, round(c, 6), round(p1.grad.norm().item(), 6), round(p2.grad.norm().item(), 6)))
                rep_cos_min = min(rep_cos_min, c)
        if tp_rank == 0 and bad_params:
            print("  [DEBUG] TP2 mismatched replicated params:", bad_params[:15], flush=True)
        assert tp_loss_err < 1e-4 and rep_cos_min > 0.9999, f"TP parity error: loss={tp_loss_err}, rep_cos_min={rep_cos_min}"

        # Verify 3 consecutive BF16 TP=2 dynamic steps have IDENTICAL n_patches (zero NCCL deadlock!)
        opt_sync = torch.optim.AdamW(m_tp.parameters(), lr=1e-3)
        sync_ok = True
        for st_i in range(3):
            b_sy = loader.get_byte_batch(device)
            opt_sync.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_sy, _, meta_sy = m_tp.forward(b_sy["input_ids"], b_sy["utf8_s_in"], b_sy["utf8_s_target"], b_sy["is_utf8_text"], return_aux=True)
                l_sy = F.cross_entropy(lg_sy.float().reshape(-1, 257), b_sy["targets"].reshape(-1))
            np_t = torch.tensor([meta_sy["n_patches"]], device=device, dtype=torch.int64)
            np_list = [torch.empty_like(np_t) for _ in range(tp_size)]
            dist.all_gather(np_list, np_t, group=tp_group)
            assert np_list[0].item() == np_list[1].item(), f"TP2 n_patches mismatch step {st_i}: {np_list}"
            l_sy.backward()
            sync_replicated_grads(m_tp, tp_group)
            opt_sync.step()
        del opt_sync

        # Verify Arm 2 strictly layer-decoupled (assert grad_fn is None on every backbone cluster!)
        m_a2 = build_dp_model(scale="10m", mode="dynamic", tau=0.2, use_triton=True, use_reversible=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        m_a2.load_state_dict(_shard_dp_state_for_tp(sd_full, m_a2))
        eng = AscentSandwichDP(m_a2, lr=1e-3, alpha_seed=0.25, use_amp=True, tp_group=tp_group)
        st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=True)
        tp_res = {"tp_loss_err": tp_loss_err, "tp_rep_grad_cos_min": rep_cos_min, "tp_bf16_boundary_sync": sync_ok, "arm2_cut_verified": True, "arm2_loss": st["loss"]}
        del m_tp, m_a2

    del m_ref, m_rev
    torch.cuda.empty_cache()
    out = {"rev_loss_err_fp32": rev_loss_err, "rev_grad_cos_fp32": rev_cos_fp32, "rev_grad_cos_bf16": rev_cos_bf16, **tp_res}
    if tp_rank == 0:
        print(f"[PASS] Test 4 (Rev + TP=2 + Arm 2 Cut): {out}")
    return out


def test5_stage4b_benchmarks(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> dict:
    """Measure Train/Infer Raw KB/s (BS=16 & BS=128) and 32K VRAM wall (BS=2) at 50M & 165M."""
    corpus_dir = "data/supernova_corpus"
    results = {}
    # Config list: (scale, name, mode, use_rev, is_arm2, tau)
    cfgs = [
        ("50m", "dp_static_50m_bptt", "static", False, False, 0.0),
        ("50m", "dp_static_50m_rev", "static", True, False, 0.0),
        ("50m", "supernova_dp_50m_bptt", "dynamic", False, False, 0.5),
        ("50m", "supernova_dp_50m_rev", "dynamic", True, False, 0.5),
        ("50m", "supernova_dp_arm2_50m", "dynamic", False, True, 0.5),
        ("150m", "dp_static_165m_bptt", "static", False, False, 0.0),
        ("150m", "supernova_dp_165m_bptt", "dynamic", False, False, 0.5),
        ("150m", "supernova_dp_165m_rev", "dynamic", True, False, 0.5),
    ]
    for scale, name, mode, use_rev, is_arm2, tau in cfgs:
        m = build_dp_model(scale=scale, mode=mode, tau=tau, use_triton=True, use_reversible=use_rev, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        m.cfg.aux_loss_weight = 0.05 if mode == "dynamic" else 0.0
        eng = AscentSandwichDP(m, lr=1e-3, use_amp=True, tp_group=tp_group) if is_arm2 else None

        # Throughput (W=1024)
        tp_bench = {}
        bs_list = (16, 64) if scale == "150m" else (16, 128)
        for bs in bs_list:
            lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=1024, batch_size=bs, seed=55)
            b = lo.get_byte_batch(device)
            # Train
            m.train()
            if dist.is_initialized():
                dist.barrier()
            comp_sum = 0.0
            for i in range(10):
                if i == 3:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                if is_arm2:
                    st = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                    comp_sum += st["compression_ratio"]
                else:
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                    loss.backward()
                    if tp_size > 1:
                        sync_replicated_grads(m, tp_group)
            torch.cuda.synchronize()
            tr_kbs = (7 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0) / 1000.0
            # Infer
            m.eval()
            with torch.no_grad():
                for i in range(14):
                    if i == 4:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, tele = m(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], return_telemetry=True)
                torch.cuda.synchronize()
            in_kbs = (10 * b["raw_bytes"]) / max(1e-6, time.perf_counter() - t0) / 1000.0
            tp_bench[f"BS{bs}"] = {
                "train_kbs": round(tr_kbs, 1),
                "infer_kbs": round(in_kbs, 1),
                "compression_C": round(tele["compression_ratio"], 2),
            }

        # VRAM Wall (BS=2, W=1K, 4K, 16K, 32K)
        vram = {}
        m.train()
        for W in (1024, 4096, 16384, 32768):
            lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=W, batch_size=2, seed=77)
            b = lo.get_byte_batch(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                if is_arm2:
                    _ = eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(W == 1024))
                else:
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                    loss.backward()
                torch.cuda.synchronize()
                vram[f"W{W}"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
            except torch.cuda.OutOfMemoryError:
                vram[f"W{W}"] = "OOM"
                torch.cuda.empty_cache()
        results[name] = {"n_params": count_unique_global_params(m, tp_size), "throughput": tp_bench, "vram_bs2_gb": vram}
        if tp_rank == 0:
            bs_hi = f"BS{bs_list[-1]}"
            print(f"[BENCH] {name:24s} | {bs_hi} tr={tp_bench[bs_hi]['train_kbs']:6.1f} in={tp_bench[bs_hi]['infer_kbs']:6.1f} KB/s (C={tp_bench[bs_hi]['compression_C']:.2f}x) | "
                  f"VRAM 1K/4K/16K/32K = {vram['W1024']}/{vram['W4096']}/{vram['W16384']}/{vram['W32768']} GB", flush=True)
        del m, eng
        torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bench", action="store_true", help="Run Tests 1-4 only without overwriting stage4b_benchmarks.json")
    args = ap.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = {}
    if tp_rank == 0:
        out["test1_causality"] = test1_zero_leakage_causality(device)
        out["test2_krein"] = test2_krein_energy_additivity(device)
        out["test3_parity"] = test3_parameter_parity()
    if dist.is_initialized():
        dist.barrier()
    t4 = test4_tp_and_reversible_parity(tp_rank, tp_size, device, tp_group)
    if tp_rank == 0:
        out["test4_tp_rev"] = t4
    if args.skip_bench:
        if tp_rank == 0:
            print("[PASS] Tests 1-4 completed (--skip-bench; stage4b_benchmarks.json untouched).")
        cleanup_tp()
        return
    if dist.is_initialized():
        dist.barrier()
    t5 = test5_stage4b_benchmarks(tp_rank, tp_size, device, tp_group)
    if tp_rank == 0:
        out["test5_stage4b_benchmarks"] = t5
        os.makedirs("results/supernova/phase4_dp", exist_ok=True)
        with open("results/supernova/phase4_dp/stage4b_benchmarks.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("[SAVED] results/supernova/phase4_dp/stage4b_benchmarks.json")
    cleanup_tp()


if __name__ == "__main__":
    main()
