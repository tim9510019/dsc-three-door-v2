"""Step C1: Prove & Verify phi_max = O(1/L) + Anchor E_inv Caching across L=12..640.

Sweeps L in (12, 64, 160, 320, 640) in BOTH FP64 and FP32, comparing:
  1. Fixed phi_max = 0.08 (reproduces FP64 cancellation wall when L * 0.08 > 18.4)
  2. Scaled phi_max = 0.96 / L (guard=True vs guard=False, unanchored vs O(M) segmented)
  3. Anchor E_inv caching at high phi_total = 4.0 (L=320)
Saves results/supernova/option_c/deep_rewind_scaling.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
if _ARCH not in sys.path:
    sys.path.insert(0, _ARCH)

from supernova_models import FractalCognitiveCluster, phi_max_for_depth


def run_rewind_trial(
    L: int,
    phi_max: float,
    dtype: torch.dtype,
    guard: bool,
    seg_len: int = 10,
    use_cached_e_inv: bool = False,
    device: torch.device = torch.device("cuda:0"),
) -> dict:
    torch.manual_seed(7)
    blk = FractalCognitiveCluster(
        num_nodes=4, node_dim=32, ffn_hidden=32, use_mirror=False,
        phi_max=phi_max, theta_max=0.3 if guard else 1.5,
        use_norm_guard=guard, use_triton=False,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        blk.ctrl_minus.down_proj.weight.normal_(0, 0.08 if guard else 0.35)
        blk.ctrl_plus.down_proj.weight.normal_(0, 0.08 if guard else 0.35)

    xp_i = torch.randn(1, 8, 4, 32, device=device, dtype=dtype) * 2.0
    xm_i = torch.randn(1, 8, 4, 32, device=device, dtype=dtype) * 1.5
    e_init = (xp_i.pow(2).sum(dim=(2, 3)) - xm_i.pow(2).sum(dim=(2, 3))).detach()

    snaps = []
    e_snaps = []
    cxp, cxm = xp_i.clone(), xm_i.clone()
    with torch.no_grad():
        for step in range(L):
            if step % seg_len == 0:
                snaps.append((cxp.clone(), cxm.clone()))
                if use_cached_e_inv:
                    e_snaps.append(e_init.clone())
            cxp, cxm = blk(cxp, cxm, cached_e_inv=(e_init if use_cached_e_inv else None))
        max_abs_final = float(max(cxp.abs().max().item(), cxm.abs().max().item()))
        e_final = (cxp.pow(2).sum(dim=(2, 3)) - xm_i.pow(2).sum(dim=(2, 3)))  # unused
        e_fin_true = (cxp.pow(2).sum(dim=(2, 3)) - cxm.pow(2).sum(dim=(2, 3)))
        krein_drift = float((e_fin_true - e_init).abs().max().item())

        # Unanchored full L-step rewind
        uxp, uxm = cxp.clone(), cxm.clone()
        for _ in range(L):
            uxp, uxm = blk.inverse(uxp, uxm, cached_e_inv=(e_init if use_cached_e_inv else None))
        unanch_err = float(max((uxp - xp_i).abs().max().item(), (uxm - xm_i).abs().max().item()))

        # Module-XI O(M) segmented rewind
        n_segs = len(snaps)
        max_seg_err = 0.0
        for seg_idx in reversed(range(n_segs)):
            s_xp, s_xm = snaps[seg_idx]
            end_xp, end_xm = snaps[seg_idx + 1] if seg_idx + 1 < n_segs else (cxp, cxm)
            t_start = seg_idx * seg_len
            t_end = (seg_idx + 1) * seg_len if seg_idx + 1 < n_segs else L
            rxp, rxm = end_xp.clone(), end_xm.clone()
            for _ in range(t_end - t_start):
                rxp, rxm = blk.inverse(rxp, rxm, cached_e_inv=(e_init if use_cached_e_inv else None))
            err = max((rxp - s_xp).abs().max().item(), (rxm - s_xm).abs().max().item())
            max_seg_err = max(max_seg_err, float(err))

    return {
        "L": L,
        "phi_max": phi_max,
        "phi_total_bound": round(L * phi_max, 4),
        "dtype": str(dtype).replace("torch.", ""),
        "guard": guard,
        "use_cached_e_inv": use_cached_e_inv,
        "max_abs_state_L": max_abs_final if math.isfinite(max_abs_final) else "inf",
        "krein_drift": krein_drift if math.isfinite(krein_drift) else "inf",
        "unanchored_err": unanch_err if math.isfinite(unanch_err) else "inf",
        "segmented_OM_err": max_seg_err if math.isfinite(max_seg_err) else "inf",
    }


def main() -> None:
    os.makedirs("results/supernova/option_c", exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {"fixed_phi_008": [], "scaled_phi_096_over_L": [], "cached_e_inv_phi_total_4": []}

    for dtype in (torch.float64, torch.float32):
        for L in (12, 64, 160, 320, 640):
            # 1) Fixed phi_max = 0.08
            r_fix = run_rewind_trial(L, 0.08, dtype, guard=True, device=device)
            results["fixed_phi_008"].append(r_fix)
            # 2) Scaled phi_max = 0.96 / L (both guard=True and guard=False)
            for g in (True, False):
                r_sc = run_rewind_trial(L, phi_max_for_depth(L, 0.96), dtype, guard=g, device=device)
                results["scaled_phi_096_over_L"].append(r_sc)
            print(f"[{str(dtype).replace('torch.',''):7s}] L={L:3d} | fix(0.08) seg={r_fix['segmented_OM_err']} | "
                  f"scaled(0.96/L) seg={results['scaled_phi_096_over_L'][-2]['segmented_OM_err']} "
                  f"unanch={results['scaled_phi_096_over_L'][-2]['unanchored_err']}", flush=True)

    # 3) Anchor E_inv caching ablation at high phi_total = 4.0 (L=320)
    for use_cache in (False, True):
        for dtype in (torch.float64, torch.float32):
            r_c = run_rewind_trial(320, 4.0 / 320.0, dtype, guard=True, use_cached_e_inv=use_cache, device=device)
            results["cached_e_inv_phi_total_4"].append(r_c)
            print(f"[CACHE E_inv={str(use_cache):5s} {str(dtype).replace('torch.',''):7s}] L=320 phi_tot=4.0 | "
                  f"unanch={r_c['unanchored_err']} | seg_OM={r_c['segmented_OM_err']}", flush=True)

    out_p = "results/supernova/option_c/deep_rewind_scaling.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
