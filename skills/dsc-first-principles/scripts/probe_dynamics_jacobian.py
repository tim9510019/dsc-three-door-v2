#!/usr/bin/env python3
"""Probe exact Jacobian singular value spectrum, volume preservation (log|det J|),
condition number kappa(J), and Finite-Time Lyapunov Exponents (FTLE) for
Dual-Sector O(n,n) + Dual-Door Involutory stacks vs Standard unnormalized MLP.

Runs in FP64 on AMD 9950X3D CPU by default for numerical accuracy.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ACTIVATIONS = {
    "x_abs_x": lambda x: x * x.abs(),
    "asinh": lambda x: torch.asinh(x),
    "log_odd": lambda x: torch.sign(x) * torch.log1p(x.abs()),
    "tanh": lambda x: torch.tanh(x),
    "silu": lambda x: F.silu(x),
    "scale_eq_odd": lambda x: x * torch.tanh(x.abs()),
}


def make_dual_door_fn(dim: int, depth: int, act_name: str, theta: float, weight_scale: float, dtype, device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    act = ACTIVATIONS[act_name]
    Fs = [(torch.randn(dim, dim, generator=gen, dtype=dtype) * (weight_scale / math.sqrt(dim))).to(device) for _ in range(depth)]
    Gs = [(torch.randn(dim, dim, generator=gen, dtype=dtype) * (weight_scale / math.sqrt(dim))).to(device) for _ in range(depth)]
    c, s = math.cosh(theta), math.sinh(theta)

    def forward_vec(z):
        P, C = z[:dim], z[dim:]
        for l in range(depth):
            C = -C + act(P) @ Fs[l]
            P = -P + act(C) @ Gs[l]
            if theta != 0.0:
                P_new = c * P + s * C
                C_new = s * P + c * C
                P, C = P_new, C_new
        return torch.cat([P, C], dim=0)

    return forward_vec


def make_std_mlp_fn(total_dim: int, depth: int, act_name: str, dtype, device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    act = F.gelu if act_name not in ACTIVATIONS else ACTIVATIONS[act_name]
    Ws = [(torch.randn(total_dim, total_dim, generator=gen, dtype=dtype) * (math.sqrt(2.0) / math.sqrt(total_dim))).to(device) for _ in range(depth)]

    def forward_vec(z):
        h = z
        for W in Ws:
            h = act(h @ W)
        return h

    return forward_vec


def analyze_jacobian(fn, z0: torch.Tensor, depth: int):
    try:
        J = torch.autograd.functional.jacobian(fn, z0)
        if not torch.isfinite(J).all():
            return {"status": "NON_FINITE_JACOBIAN"}
        sv = torch.linalg.svdvals(J)
        sv_np = sv.detach().cpu().numpy()
        sv_max = float(sv_np[0])
        sv_min = float(sv_np[-1])
        cond = sv_max / max(sv_min, 1e-30)
        sign, logabsdet = torch.linalg.slogdet(J)
        ftle = np.log(np.clip(sv_np, 1e-30, None)) / max(depth, 1)
        # Effective rank of Jacobian via normalized singular values
        p = sv_np / (sv_np.sum() + 1e-30)
        eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-30))))
        return {
            "status": "OK",
            "sv_max": sv_max,
            "sv_min": sv_min,
            "sv_median": float(np.median(sv_np)),
            "condition_number": cond,
            "log_abs_det": float(logabsdet.item()),
            "det_sign": float(sign.item()),
            "ftle_max": float(ftle[0]),
            "ftle_min": float(ftle[-1]),
            "ftle_mean": float(np.mean(ftle)),
            "jacobian_eff_rank": eff_rank,
            "full_dim": int(len(sv_np)),
        }
    except Exception as e:
        return {"status": f"ERROR: {type(e).__name__}: {e}"}


def main():
    parser = argparse.ArgumentParser(description="Probe Jacobian spectrum and Lyapunov exponents.")
    parser.add_argument("--dim", type=int, default=16, help="Per-sector dimension (total state = 2*dim)")
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 16, 64])
    parser.add_argument("--theta", type=float, default=0.01)
    parser.add_argument("--weight-scale", type=float, default=0.1)
    parser.add_argument("--input-scales", type=float, nargs="+", default=[1.0, 1e4])
    parser.add_argument("--activations", type=str, nargs="+", default=["asinh", "scale_eq_odd", "silu", "x_abs_x"])
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="float64", choices=["float64", "float32"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    records = []

    print(f"Jacobian & FTLE Probe | sector_dim={args.dim} (total={2*args.dim}) | dtype={args.dtype} | device={args.device}")
    for depth in args.depths:
        for inp_scale in args.input_scales:
            torch.manual_seed(123)
            z0 = (torch.randn(2 * args.dim, dtype=dtype) * inp_scale).to(args.device)
            # Baseline unnormalized MLP
            mlp_fn = make_std_mlp_fn(2 * args.dim, depth, "silu", dtype, args.device, seed=7)
            mlp_res = analyze_jacobian(mlp_fn, z0, depth)
            records.append({"arch": "StandardMLP_NoNorm", "act": "silu", "depth": depth, "theta": 0.0, "input_scale": inp_scale, **mlp_res})
            if mlp_res["status"] == "OK":
                print(
                    f"  [MLP-NoNorm] L={depth:3d} scale={inp_scale:.0e} | "
                    f"sv=[{mlp_res['sv_min']:.2e}, {mlp_res['sv_max']:.2e}] | "
                    f"cond={mlp_res['condition_number']:.2e} | log|det|={mlp_res['log_abs_det']:+.2e} | effR={mlp_res['jacobian_eff_rank']:.1f}/{2*args.dim}"
                )
            else:
                print(f"  [MLP-NoNorm] L={depth:3d} scale={inp_scale:.0e} | {mlp_res['status']}")

            for act in args.activations:
                for th in (0.0, args.theta):
                    fn = make_dual_door_fn(args.dim, depth, act, th, args.weight_scale, dtype, args.device, seed=7)
                    res = analyze_jacobian(fn, z0, depth)
                    records.append({"arch": "DualDoor_DSC", "act": act, "depth": depth, "theta": th, "input_scale": inp_scale, **res})
                    if res["status"] == "OK":
                        print(
                            f"  [DSC {act:12s} th={th:.2f}] L={depth:3d} scale={inp_scale:.0e} | "
                            f"sv=[{res['sv_min']:.2e}, {res['sv_max']:.2e}] | "
                            f"cond={res['condition_number']:.2e} | log|det|={res['log_abs_det']:+.2e} | "
                            f"FTLE_max={res['ftle_max']:+.3f} | effR={res['jacobian_eff_rank']:.1f}/{2*args.dim}"
                        )
                    else:
                        print(f"  [DSC {act:12s} th={th:.2f}] L={depth:3d} scale={inp_scale:.0e} | {res['status']}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"config": vars(args), "records": records}, indent=2), encoding="utf-8")
        print(f"\nSaved Jacobian probe -> {out_path}")


if __name__ == "__main__":
    main()
