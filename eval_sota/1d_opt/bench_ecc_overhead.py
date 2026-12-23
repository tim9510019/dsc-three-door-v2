#!/usr/bin/env python3
"""Gate S1.5: 8-Stripe Rust GF(2^61-1) ECC Throughput Overhead (<= 0.35%) & 0/4 -> 4/4 Tamper Heal (Delta=0)."""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c3_1d_avx512_bridge import C3ColdPool1D

OUT = HERE.parent / "results" / "s1_ecc_overhead.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    pool = C3ColdPool1D(
        num_layers=32, num_kv_heads=8, num_q_heads=32, head_dim=128,
        max_cold_tokens=4096, top_k=256, n_threads=32, enable_ecc=True, device="cuda:0",
    )
    torch.manual_seed(123)
    for li in range(32):
        k = torch.randn((8, 4096, 128), dtype=torch.float32)
        v = torch.randn((8, 4096, 128), dtype=torch.float32)
        pool.append_layer_tokens(li, k, v)

    seal = pool.seal_8stripe_rust_guard(n_words_per_stripe=64)
    print(f"[S1.5] Sealed 32L 8-Stripe Rust GF(2^61-1) Guard: {seal}", flush=True)

    # Save exact clean reference bytes for all 4 anchor layers tested in 0/4 -> 4/4 recall test
    test_layers = [0, 8, 16, 24]
    refs = {li: pool._rust_guards[li][1].copy() for li in test_layers}

    # Inject bit-flip corruption across 2 words in each of the 4 tested layers (t=2 exact PGZ healing!)
    before_corrupt = 0
    for li in test_layers:
        _, words, n_w = pool._rust_guards[li]
        words[0] ^= np.uint64(0x0000DEAD00BEEF12)
        words[min(7, n_w - 1)] ^= np.uint64(0x000055AA12345678)
        if not np.array_equal(words, refs[li]):
            before_corrupt += 1

    heal_info = pool.verify_and_heal_rust_guard()
    after_ok = 0
    max_delta = 0
    for li in test_layers:
        _, words, _ = pool._rust_guards[li]
        d = int(np.max(np.bitwise_xor(words, refs[li])))
        max_delta = max(max_delta, d)
        if d == 0:
            after_ok += 1

    # Measure clean steady-state ECC verify overhead relative to 128-token 128K generation window (~900 ms @ ~140 tok/s)
    # Also measure directly against exact scan+decode time from s1_bs1_profile.json if available!
    b1_path = HERE.parent / "results" / "s1_bs1_profile.json"
    if b1_path.exists():
        b1 = json.loads(b1_path.read_text())
        gen_128_ms = b1["threedoor_elastic_128k_bs1"]["decode_ms_per_tok"] * 128.0
    else:
        gen_128_ms = 1000.0

    # Average 20 clean verifies
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        pool.verify_and_heal_rust_guard()
        times.append((time.perf_counter() - t0) * 1000.0)
    verify_ms = float(np.median(times))
    ovhd_pct = verify_ms / max(gen_128_ms, 1e-6) * 100.0

    pool.close_rust_guards()
    passed = bool(before_corrupt == 4 and after_ok == 4 and max_delta == 0 and ovhd_pct <= 0.35)
    res = {
        "gate": "Gate S1.5",
        "pass": passed,
        "seal": seal,
        "tamper_before_ok": f"{4 - before_corrupt}/4",
        "tamper_after_ok": f"{after_ok}/4",
        "healed_words": heal_info["healed_words"],
        "max_bit_delta_after_heal": max_delta,
        "verify_ms_median": round(verify_ms, 3),
        "ref_128tok_decode_ms": round(gen_128_ms, 2),
        "end_to_end_overhead_pct": round(ovhd_pct, 4),
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate S1.5] {'PASS' if passed else 'FAIL'} -> {json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
