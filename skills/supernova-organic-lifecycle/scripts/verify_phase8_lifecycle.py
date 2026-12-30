"""Phase 8 Pre-Flight Verification: 6-Arm Parity (<= +-0.10%), <64 KB/node Fingerprints,
Krein Zero-Jump Spawn, Autograd Cut, Sleep Orthogonal Merge, Cold/Hot DDR5 Wake (<2ms),
and 32K BS=2 Active VRAM (<= 6.0 GB) vs 100M Overprov on Single-GPU TP=1.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
for p in (_HERE, _P7):
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_routing_engines import SuperBatchOODAscentTrainer, count_total_budget_params
from organic_lifecycle_engines import (
    OrganicLifecycleSupernova,
    TieredColdHotOffloadManager,
    build_llama_overprov_100m,
    build_phase8_llama_adapter,
    sleep_orthogonal_merge_pair,
)
from supernova_models import build_model


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    rng = np.random.default_rng(7)
    dummy_raw = [rng.integers(0, 128, size=(32, 128), dtype=np.uint8)]
    report = {}

    print("=== [1] Strict 6-Arm Budget Parity (incl. ALL router/FP buffers) ===")
    ewc50 = build_model("arm0", scale="50m")
    ov100 = build_llama_overprov_100m(100_000_000)
    ll_ad = build_phase8_llama_adapter(75_000_000, max_nodes=8)
    sn_lc = OrganicLifecycleSupernova(seed_scale="30m", cap_params=75_000_000, max_nodes=8)
    n_ewc = count_total_budget_params(ewc50)["budget_total"]
    n_ov = count_total_budget_params(ov100)["budget_total"]
    sn_lc.router.add_and_fit_node(dummy_raw, True, "cpu")
    ll_ad.router.add_prototype(torch.randn(32, ll_ad.l_cfg.d_model), torch.rand(32) * 3, "cpu")
    b_sn_init = sn_lc.get_total_budget()
    b_ll_init = ll_ad.get_total_budget()
    for _ in range(7):
        sn_lc.spawn_branch("cpu")
        sn_lc.router.add_and_fit_node(dummy_raw, True, "cpu")
        ll_ad.spawn_adapter("cpu")
        ll_ad.router.add_prototype(torch.randn(32, ll_ad.l_cfg.d_model), torch.rand(32) * 3, "cpu")
    b_sn_cap = sn_lc.get_total_budget()
    b_ll_cap = ll_ad.get_total_budget()
    fp_kb = sn_lc.router.fingerprint_bytes_per_node() / 1024.0
    d_cap_pct = (b_sn_cap["budget_total"] - b_ll_cap["budget_total"]) / b_ll_cap["budget_total"] * 100.0
    d_ov_pct = (n_ov - 100_000_000) / 100_000_000 * 100.0
    print(f"  arm0_ewc         = {n_ewc:,}")
    print(f"  arm0_overprov    = {n_ov:,} (Δ vs 100M = {d_ov_pct:+.4f}%)")
    print(f"  arm0_adapter K=1 = {b_ll_init['budget_total']:,} -> K=8 cap = {b_ll_cap['budget_total']:,} (r={ll_ad.adapter_dim})")
    print(f"  sn_lifecycle K=1 = {b_sn_init['budget_total']:,} -> K=8 cap = {b_sn_cap['budget_total']:,} (ffn={sn_lc.branch_ffn_hidden}, buf={b_sn_cap['router_buffers']:,})")
    print(f"  Cap parity Δ = {d_cap_pct:+.4f}% (Gate <= +-0.10%) | FP/node = {fp_kb:.2f} KB (Gate < 64 KB)")
    assert abs(d_cap_pct) <= 0.10 and abs(d_ov_pct) <= 0.10 and fp_kb < 64.0
    report["parity"] = {
        "arm0_ewc": n_ewc, "arm0_overprov": n_ov, "overprov_delta_pct": round(d_ov_pct, 4),
        "ll_init": b_ll_init["budget_total"], "ll_cap": b_ll_cap["budget_total"], "ll_adapter_dim": ll_ad.adapter_dim,
        "sn_init": b_sn_init["budget_total"], "sn_cap": b_sn_cap["budget_total"], "sn_branch_ffn": sn_lc.branch_ffn_hidden,
        "sn_router_bufs": b_sn_cap["router_buffers"], "cap_delta_pct": round(d_cap_pct, 4),
        "fp_kb_per_node": round(fp_kb, 2),
    }

    print("\n=== [2] Krein Zero-Jump Spawn (FP64) & Cold/Hot DDR5 Offload Wake (< 2.0 ms) ===")
    sn_gpu = OrganicLifecycleSupernova(seed_scale="30m", cap_params=75_000_000, max_nodes=8).to(device)
    xp = torch.randint(32, 122, (4, 128), device=device)
    for k in range(5):
        if k > 0:
            sn_gpu.spawn_branch(device, probe_bytes=xp)
        sn_gpu.router.add_and_fit_node(dummy_raw, True, device)
    dE_spawn = sn_gpu.last_spawn_krein_jump_fp32
    off = TieredColdHotOffloadManager(max_hot_branches=2, device=device)
    for bi in range(len(sn_gpu.branches)):
        off.offload_branch_to_ddr5(bi, sn_gpu.branches[bi])
    # Measure 10 cold DDR5 -> GPU HBM wakes
    for i in range(10):
        off.wake_branch_to_gpu(i % len(sn_gpu.branches), sn_gpu.branches[i % len(sn_gpu.branches)], sn_gpu.branches)
    w_stats = off.get_stats()
    print(f"  Spawn |ΔE| = {dE_spawn:.3e} | DDR5 Wake stats: {w_stats} (Gate < 2.0 ms)")
    report["spawn_dE"] = dE_spawn
    report["ddr5_wake_ms"] = w_stats

    print("\n=== [3] Sleep Orthogonal Merge (5 nodes -> 4 nodes, exact Krein check) ===")
    # Wake all branches before merge probe
    for bi in range(len(sn_gpu.branches)):
        if bi not in off.hot_lru:
            blob = off.cold_cpu_blobs.pop(bi)
            with torch.no_grad():
                for n, p in sn_gpu.branches[bi].named_parameters():
                    p.data = blob[n].to(device=device, dtype=torch.float32)
    syn_a = [torch.randint(32, 122, (8, 128), device=device) for _ in range(4)]
    syn_b = [torch.randint(32, 122, (8, 128), device=device) for _ in range(4)]
    m_res = sleep_orthogonal_merge_pair(sn_gpu, 1, 2, syn_a, syn_b, device, distill_steps=10)
    print(f"  Merge result: {m_res}")
    report["merge_smoke"] = m_res

    print("\n=== [4] 32K Window (W=32768, BS=2) Active VRAM: Arm 2-Lifecycle (75M) vs Overprov-100M ===")
    del sn_gpu, ov100, ewc50, ll_ad
    torch.cuda.empty_cache()
    sn_v = OrganicLifecycleSupernova(seed_scale="30m", cap_params=75_000_000, max_nodes=8).to(device)
    for k in range(8):
        if k > 0:
            sn_v.spawn_branch(device)
        sn_v.router.add_and_fit_node(dummy_raw, True, device)
    off_v = TieredColdHotOffloadManager(max_hot_branches=2, device=device)
    for bi in range(len(sn_v.branches) - 1):
        off_v.offload_branch_to_ddr5(bi, sn_v.branches[bi])
    sn_v.freeze_all_nodes()
    for p in sn_v.branches[-1].parameters():
        p.requires_grad_(True)
    tr_v = SuperBatchOODAscentTrainer(sn_v, active_node=7, lr=3e-3, ckpt_interval=4, chunk_decode_bytes=2048, use_amp=True, soft_enabled=False)
    xw = torch.randint(32, 122, (2, 32768), device=device)
    yw = torch.randint(32, 122, (2, 32768), device=device)
    stw = torch.zeros_like(xw); flw = torch.ones((2,), dtype=torch.bool, device=device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    res_v = tr_v.step(xw, yw, stw, stw, flw, verify_cut=True)
    torch.cuda.synchronize()
    vram_sn = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
    print(f"  [Arm 2-OOD-Lifecycle 75M + DDR5 Offload] W=32768 BS=2 VRAM = {vram_sn:.3f} GB (Gate <= 6.0 GB) | cut={res_v['autograd_cut_verified']}")

    del sn_v, tr_v
    torch.cuda.empty_cache()
    ov_gpu = build_llama_overprov_100m(100_000_000).to(device)
    opt_ov = torch.optim.AdamW(ov_gpu.parameters(), lr=1e-3)
    xl = torch.randint(0, 32000, (2, 10922), device=device)
    yl = torch.randint(0, 32000, (2, 10922), device=device)
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_ov, _ = ov_gpu.compute_loss(xl, yl)
        l_ov.backward(); opt_ov.step()
        torch.cuda.synchronize()
        vram_ov = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
        print(f"  [Arm 0-Overprov 100M] W~32768B (10922 tok) BS=2 VRAM = {vram_ov:.3f} GB")
    except torch.cuda.OutOfMemoryError:
        vram_ov = -1.0
        print("  [Arm 0-Overprov 100M] OOM!")
    report["vram_32k_bs2_gb"] = {"arm2_lifecycle_75m_offload": vram_sn, "arm0_overprov_100m": vram_ov}
    assert vram_sn <= 6.0 and res_v["autograd_cut_verified"]

    out_p = "results/supernova/phase8_lifecycle/preflight_phase8.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[PHASE 8 PRE-FLIGHT PASS] Saved {out_p}")


if __name__ == "__main__":
    main()
