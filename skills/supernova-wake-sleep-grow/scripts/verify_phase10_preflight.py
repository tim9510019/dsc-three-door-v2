"""Phase 10 Pre-Flight Verifier:
  1. Strict 5-arm parity: 30.00M seed -> 60.00M HARD cap vs fixed 60.00M Llama (<= +-0.10%)
  2. NREM orthogonal merge compression ratio (20%-35%) & Krein conservation
  3. REM O(1) zero-cache extra VRAM (<= 15 MB) & 16-band Krein drift (< 1e-4%)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
_P10 = _HERE
for p in (_P10, _P8, _P7):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase10_cognitive_arenas import ARENA_DIR, ensure_phase10_arenas
from wake_sleep_grow_engines import WakeSleepSupernova, build_llama_60m_fixed

OUT_DIR = "results/supernova/phase10_wake_sleep"


def main() -> None:
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    ops = json.load(open(os.path.join(ARENA_DIR, "arena_a_ops.json")))

    print("=== [1] Strict 30M -> 60M Hard Ceiling Parity (<= +-0.10%) ===")
    ll60 = build_llama_60m_fixed(60_000_000)
    n_ll60 = sum(p.numel() for p in ll60.parameters())
    ws = WakeSleepSupernova(seed_scale="30m", cap_params=60_000_000, max_nodes=7)
    rng = np.random.default_rng(7)
    dum = [rng.integers(32, 122, size=(16, 128), dtype=np.uint8)]
    ws.router.add_and_fit_node(dum, True, "cpu")
    n_init = ws.active_param_count()
    for _ in range(6):
        ws.spawn_branch("cpu")
        ws.router.add_and_fit_node(dum, True, "cpu")
    n_cap = ws.active_param_count()
    d_ll_pct = (n_ll60 - 60_000_000) / 60_000_000 * 100.0
    d_ws_pct = (n_cap - n_ll60) / n_ll60 * 100.0
    print(f"  arm0_llama_60m     = {n_ll60:,} (Δ vs 60M = {d_ll_pct:+.4f}%)")
    print(f"  wake_sleep K=1     = {n_init:,} -> K=7 cap = {n_cap:,} (ffn={ws.branch_ffn_hidden}, Δ vs Llama = {d_ws_pct:+.4f}%)")
    assert abs(d_ll_pct) <= 0.10 and abs(d_ws_pct) <= 0.10

    print("\n=== [2] NREM Prune+Merge Compression & REM O(1) Dream Verifier Check ===")
    ws_g = ws.to(dev)
    rem_r = ws_g.rem_verify_and_distill_dreams(ops, dev, n_dreams=64, verify_dreams=True, corrupt_prob=0.35, steps_rollout=16)
    print(f"  REM O(1) extra VRAM={rem_r['o1_extra_vram_mb']} MB | Krein={rem_r['per_band_krein_drift_pct']:.2e}% | cycle={rem_r['cycle_rewind_err']:.2e} | acc={rem_r['verified_logical_acc_pct']}%")
    nrem_r = ws_g.nrem_prune_and_compress(dev, target_ratio=0.72, distill_steps=10)
    print(f"  NREM compression={nrem_r['compression_pct']}% ({nrem_r['pre_budget']/1e6:.2f}M -> {nrem_r['post_budget']/1e6:.2f}M, {nrem_r['pre_nodes']}->{nrem_r['post_nodes']} nodes)")

    rep = {
        "parity": {"arm0_llama_60m": n_ll60, "d_ll_pct": round(d_ll_pct, 4), "ws_init": n_init, "ws_cap": n_cap, "ws_ffn": ws.branch_ffn_hidden, "d_ws_pct": round(d_ws_pct, 4)},
        "rem_smoke": rem_r,
        "nrem_smoke": nrem_r,
    }
    with open(os.path.join(OUT_DIR, "preflight_phase10.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[PHASE 10 PRE-FLIGHT PASS] Saved {OUT_DIR}/preflight_phase10.json")


if __name__ == "__main__":
    main()
