#!/usr/bin/env python3
"""Gate S1.1: Exact Theorem 1 mathematical verification & Blackwell kernel parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jpi_split_blackwell import FusedJpiLinearSM120, build_jpi_involution, verify_jpi_theorem1

OUT = HERE.parent / "results" / "s1_exactness.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def main() -> None:
    torch.manual_seed(42)
    dev = "cuda:0"
    shapes = [
        ("qkv", 4096, 6144),
        ("o", 4096, 4096),
        ("gu", 4096, 28672),
        ("down", 14336, 4096),
    ]
    rows = []
    max_recon = 0.0
    min_cos_bs1 = 1.0
    min_cos_bs16 = 1.0

    for name, K, N in shapes:
        # Realistic weight scale (~0.02 std)
        w = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.02
        p, q, s = build_jpi_involution(w, use_corr=True)
        t1 = verify_jpi_theorem1(w, p, q, s)
        # Also verify J_pair
        p0, q0, s0 = build_jpi_involution(w, use_corr=False)
        t0 = verify_jpi_theorem1(w, p0, q0, s0)

        lin = FusedJpiLinearSM120(w, p, q, s, verify_exact=False).to(dev)
        # Parity bs=1 (fused GEMV)
        x1 = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
        ref1 = (x1.float() @ w.t()).float()
        y1 = lin(x1).float()
        cos1 = float(F.cosine_similarity(y1.flatten(), ref1.flatten(), dim=0).item())
        rel1 = float((y1 - ref1).norm() / ref1.norm().clamp_min(1e-8))

        # Parity bs=16 (native FP8 _scaled_mm)
        x16 = torch.randn((16, K), device=dev, dtype=torch.bfloat16)
        ref16 = (x16.float() @ w.t()).float()
        y16 = lin(x16).float()
        cos16 = float(F.cosine_similarity(y16.flatten(), ref16.flatten(), dim=0).item())
        rel16 = float((y16 - ref16).norm() / ref16.norm().clamp_min(1e-8))

        max_recon = max(max_recon, t1["max_recon_err"], t0["max_recon_err"])
        min_cos_bs1 = min(min_cos_bs1, cos1)
        min_cos_bs16 = min(min_cos_bs16, cos16)
        rec = {
            "site": name, "K": K, "N": N,
            "jpi_max_recon_err": t1["max_recon_err"],
            "jpi_ortho_rel": t1["ortho_rel"],
            "jpi_e_plus_pct": round(t1["e_plus_pct"], 2),
            "jpair_max_recon_err": t0["max_recon_err"],
            "jpair_e_plus_pct": round(t0["e_plus_pct"], 2),
            "bs1_gemv_cos": round(cos1, 6),
            "bs1_gemv_rel_err": round(rel1, 5),
            "bs16_fp8_cos": round(cos16, 6),
            "bs16_fp8_rel_err": round(rel16, 5),
            "weight_mb": round(lin.nbytes_weight() / 1024**2, 2),
        }
        rows.append(rec)
        print(f"  [{name:4s}] recon={t1['max_recon_err']:.2e} | ortho={t1['ortho_rel']:.2e} | E+={t1['e_plus_pct']:.2f}% (pair {t0['e_plus_pct']:.2f}%) | cos1={cos1:.6f} | cos16={cos16:.6f}")

    # Test real Llama-3.1-8B weight layer 0 if downloaded
    mpath = HERE.parents[1] / "data" / "Meta-Llama-3.1-8B-Instruct"
    real_audit = None
    if (mpath / "config.json").exists():
        from safetensors import safe_open
        shards = sorted(mpath.glob("*.safetensors"))
        with safe_open(str(shards[0]), framework="pt", device=dev) as f:
            keys = [k for k in f.keys() if "layers.0.self_attn.q_proj.weight" in k or "layers.0.mlp.down_proj.weight" in k]
            real_audit = {}
            for k in keys:
                wr = f.get_tensor(k).float()
                p, q, s = build_jpi_involution(wr, use_corr=True)
                tr = verify_jpi_theorem1(wr, p, q, s)
                real_audit[k] = tr
                max_recon = max(max_recon, tr["max_recon_err"])
                print(f"  [REAL {k}] recon={tr['max_recon_err']:.2e} | ortho={tr['ortho_rel']:.2e} | E+={tr['e_plus_pct']:.2f}%")

    # Gate S1.1: exact split max error <= 1.49e-8 (or float32 eps for real weights) and kernel cos >= 0.99
    passed = bool(max_recon <= 1.49e-8 and min_cos_bs1 >= 0.99 and min_cos_bs16 >= 0.99)
    res = {
        "gate": "Gate S1.1",
        "pass": passed,
        "max_recon_err": max_recon,
        "min_cos_bs1_gemv": round(min_cos_bs1, 6),
        "min_cos_bs16_fp8": round(min_cos_bs16, 6),
        "synthetic_shapes": rows,
        "real_llama31_layer0": real_audit,
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate S1.1] {'PASS' if passed else 'FAIL'} -> {OUT}")


if __name__ == "__main__":
    main()
