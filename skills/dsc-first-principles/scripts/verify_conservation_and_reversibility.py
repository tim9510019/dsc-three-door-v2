#!/usr/bin/env python3
"""First-principles verifier for Dual-Sector O(n,n) Super-Conservation,
J-Involution Decomposition, and Dual-Door Involutory Nonlinear Coupling.

Tests both FP64 (recommended on AMD 9950X3D CPU) and FP32 (GTX 1080 Ti GPU),
quantifying Krein invariant drift, catastrophic cancellation, reversibility
error, integer bit-growth, and FP32 mantissa masking across extreme scales.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def verify_j_involution(dim: int = 16, seed: int = 42):
    torch.manual_seed(seed)
    # Construct random orthogonal symmetric involution J = Q D Q^T with D_ii in {+1, -1}
    q, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    signs = torch.tensor([1.0 if i < dim // 2 else -1.0 for i in range(dim)], dtype=torch.float64)
    J = q @ torch.diag(signs) @ q.T
    M = torch.randn(dim, dim, dtype=torch.float64)
    M_vis = 0.5 * (M + J @ M @ J)
    M_dark = 0.5 * (M - J @ M @ J)
    return {
        "dim": dim,
        "involution_err": (J @ J - torch.eye(dim, dtype=torch.float64)).norm().item(),
        "recon_err": (M_vis + M_dark - M).norm().item(),
        "comm_err": (J @ M_vis - M_vis @ J).norm().item(),
        "anticomm_err": (J @ M_dark + M_dark @ J).norm().item(),
        "visible_fro_norm": M_vis.norm().item(),
        "dark_fro_norm": M_dark.norm().item(),
    }


def simulate_dual_sector_linear(
    depth: int,
    dim: int,
    theta: float,
    regime: str,
    dtype: torch.dtype,
    device: str,
    seed: int = 42,
):
    """Simulate L layers of Dual-Sector O(n,n) linear evolution.
    regime:
      - 'random_broken': independent random orthogonal W_+, W_- per layer
      - 'coherent_wave': weakly rotating W_+, W_- with coherent boost (reproduces surge waves)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    W_plus, W_minus = [], []
    if regime == "random_broken":
        for _ in range(depth):
            q1, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
            q2, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
            W_plus.append(q1.to(device=device, dtype=dtype))
            W_minus.append(q2.to(device=device, dtype=dtype))
    elif regime == "coherent_wave":
        # Small skew-symmetric generators produce smooth wave-like oscillations + exponential surge
        A1 = torch.randn(dim, dim, generator=gen, dtype=torch.float64) * 0.03
        A1 = A1 - A1.T
        A2 = torch.randn(dim, dim, generator=gen, dtype=torch.float64) * 0.03
        A2 = A2 - A2.T
        Q1 = torch.linalg.matrix_exp(A1).to(device=device, dtype=dtype)
        Q2 = torch.linalg.matrix_exp(A2).to(device=device, dtype=dtype)
        for _ in range(depth):
            W_plus.append(Q1)
            W_minus.append(Q2)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    c = math.cosh(theta)
    s = math.sinh(theta)
    x_p = torch.randn(dim, generator=gen, dtype=torch.float64)
    x_p = (x_p / x_p.norm() * math.sqrt(2.0)).to(device=device, dtype=dtype)
    x_m = torch.randn(dim, generator=gen, dtype=torch.float64)
    x_m = (x_m / x_m.norm() * math.sqrt(1.0)).to(device=device, dtype=dtype)
    x_p0, x_m0 = x_p.clone(), x_m.clone()
    Q0 = (x_p @ x_p - x_m @ x_m).item()

    max_E = 0.0
    max_Q_drift = 0.0
    overflow_layer = None
    trajectory = []
    sample_stride = max(1, depth // 50)

    for l in range(depth):
        zp = W_plus[l] @ x_p
        zm = W_minus[l] @ x_m
        x_p = c * zp + s * zm
        x_m = s * zp + c * zm
        if not (torch.isfinite(x_p).all() and torch.isfinite(x_m).all()):
            overflow_layer = l + 1
            break
        Ep = (x_p @ x_p).item()
        Em = (x_m @ x_m).item()
        Q = Ep - Em
        drift = abs(Q - Q0)
        max_E = max(max_E, Ep, Em)
        max_Q_drift = max(max_Q_drift, drift)
        if (l + 1) % sample_stride == 0 or l == depth - 1:
            u = (x_p + x_m) / math.sqrt(2.0)
            v = (x_p - x_m) / math.sqrt(2.0)
            trajectory.append({
                "layer": l + 1,
                "E_plus": Ep,
                "E_minus": Em,
                "Q": Q,
                "Q_drift": drift,
                "lightcone_u_norm": u.norm().item(),
                "lightcone_v_norm": v.norm().item(),
            })

    inv_l2_err = None
    if overflow_layer is None:
        yp, ym = x_p.clone(), x_m.clone()
        for l in range(depth - 1, -1, -1):
            zp = c * yp - s * ym
            zm = -s * yp + c * ym
            yp = W_plus[l].T @ zp
            ym = W_minus[l].T @ zm
        inv_l2_err = math.sqrt(((yp - x_p0) ** 2).sum().item() + ((ym - x_m0) ** 2).sum().item())

    eps_mach = torch.finfo(dtype).eps
    expected_cancel_floor = eps_mach * max_E
    return {
        "regime": regime,
        "dtype": str(dtype).replace("torch.", ""),
        "device": device,
        "depth": depth,
        "dim": dim,
        "theta": theta,
        "Q0": Q0,
        "max_sector_energy": max_E,
        "max_Q_drift": max_Q_drift,
        "expected_cancellation_floor": expected_cancel_floor,
        "catastrophic_cancellation_warning": bool(max_Q_drift > 1e-2 or overflow_layer is not None),
        "inv_l2_err": inv_l2_err,
        "overflow_layer": overflow_layer,
        "trajectory_sample": trajectory[-5:],
    }


def verify_integer_dual_door(dim: int = 16, num_layers: int = 4, seed: int = 20261128):
    rng = np.random.default_rng(seed)
    P0 = rng.integers(-128, 128, size=(dim, dim), dtype=np.int64).astype(object)
    C0 = rng.integers(-128, 128, size=(dim, dim), dtype=np.int64).astype(object)
    layers = [
        (
            rng.integers(-5, 6, size=(dim, dim), dtype=np.int64).astype(object),
            rng.integers(-5, 6, size=(dim, dim), dtype=np.int64).astype(object),
        )
        for _ in range(num_layers)
    ]
    P, C = P0.copy(), C0.copy()
    growth = []
    for idx, (F, G) in enumerate(layers, 1):
        C = -C + ((P * np.abs(P)) @ F)
        P = -P + ((C * np.abs(C)) @ G)
        max_abs = max(int(np.max(np.abs(P))), int(np.max(np.abs(C))))
        bits = max_abs.bit_length()
        growth.append({
            "layer": idx,
            "max_bits": bits,
            "approx_log10": round(bits * math.log10(2.0), 2),
        })
    Pr, Cr = P.copy(), C.copy()
    for F, G in reversed(layers):
        Pr = -Pr + ((Cr * np.abs(Cr)) @ G)
        Cr = -Cr + ((Pr * np.abs(Pr)) @ F)
    bit_exact = bool(np.array_equal(P0, Pr) and np.array_equal(C0, Cr))
    return {"dim": dim, "num_layers": num_layers, "bit_exact_reversible": bit_exact, "growth": growth}


def verify_float_dual_door_extreme(
    dim: int = 64,
    depth: int = 100,
    scales=(1.0, 1e2, 1e4, 1e6, 1e8),
    device: str = "cpu",
    seed: int = 0,
):
    activations = {
        "x_abs_x": lambda x: x * x.abs(),
        "asinh": lambda x: torch.asinh(x),
        "log_odd": lambda x: torch.sign(x) * torch.log1p(x.abs()),
        "tanh": lambda x: torch.tanh(x),
        "silu": lambda x: torch.nn.functional.silu(x),
        "scale_eq_odd": lambda x: x * torch.tanh(x.abs()),
    }
    results = []
    torch.manual_seed(seed)
    w_scale = 0.05 / math.sqrt(dim)
    Fs = [(torch.randn(dim, dim) * w_scale).to(device) for _ in range(depth)]
    Gs = [(torch.randn(dim, dim) * w_scale).to(device) for _ in range(depth)]

    for act_name, fn in activations.items():
        for inp_scale in scales:
            torch.manual_seed(seed + 1)
            P = (torch.randn(32, dim) * inp_scale).to(device)
            C = (torch.randn(32, dim) * inp_scale).to(device)
            P0, C0 = P.clone(), C.clone()
            overflow_layer = None
            nl_ratios = []
            for l in range(depth):
                upd_c = fn(P) @ Fs[l]
                nl_ratios.append((upd_c.norm() / (C.norm() + 1e-12)).item())
                C = -C + upd_c
                upd_p = fn(C) @ Gs[l]
                nl_ratios.append((upd_p.norm() / (P.norm() + 1e-12)).item())
                P = -P + upd_p
                if not (torch.isfinite(P).all() and torch.isfinite(C).all()):
                    overflow_layer = l + 1
                    break

            if overflow_layer is not None:
                results.append({
                    "activation": act_name,
                    "input_scale": inp_scale,
                    "status": "OVERFLOW",
                    "overflow_layer": overflow_layer,
                })
            else:
                Pr, Cr = P.clone(), C.clone()
                for l in range(depth - 1, -1, -1):
                    Pr = -Pr + fn(Cr) @ Gs[l]
                    Cr = -Cr + fn(Pr) @ Fs[l]
                rel_err = ((Pr - P0).norm() + (Cr - C0).norm()).item() / (
                    (P0.norm() + C0.norm()).item() + 1e-12
                )
                med_nl_ratio = float(np.median(nl_ratios))
                mantissa_masked = bool(med_nl_ratio < 1e-6)
                results.append({
                    "activation": act_name,
                    "input_scale": inp_scale,
                    "status": "MANTISSA_MASKED" if mantissa_masked else "HEALTHY",
                    "out_max": max(P.abs().max().item(), C.abs().max().item()),
                    "inv_rel_err": rel_err,
                    "median_nl_to_carrier_ratio": med_nl_ratio,
                    "mantissa_masked": mantissa_masked,
                })
    return results


def main():
    parser = argparse.ArgumentParser(description="Verify DSC first-principles conservation and reversibility.")
    parser.add_argument("--depth", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--theta", type=float, default=0.02)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    fp32_dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    report = {
        "j_involution": verify_j_involution(dim=args.dim),
        "linear_o_n_n": [
            simulate_dual_sector_linear(args.depth, args.dim, args.theta, "random_broken", torch.float64, "cpu"),
            simulate_dual_sector_linear(args.depth, args.dim, args.theta, "random_broken", torch.float32, fp32_dev),
            simulate_dual_sector_linear(args.depth, args.dim, 0.015, "coherent_wave", torch.float64, "cpu"),
            simulate_dual_sector_linear(args.depth, args.dim, 0.015, "coherent_wave", torch.float32, fp32_dev),
        ],
        "integer_dual_door": verify_integer_dual_door(dim=16, num_layers=4),
        "float32_dual_door_extreme": verify_float_dual_door_extreme(dim=64, depth=100, device=fp32_dev),
    }

    print("=== 1. J-Involution Decomposition ===")
    j = report["j_involution"]
    print(f"  recon_err={j['recon_err']:.2e}, comm_err={j['comm_err']:.2e}, anticomm_err={j['anticomm_err']:.2e}")

    print("\n=== 2. Linear O(n,n) Super-Conservation ===")
    for r in report["linear_o_n_n"]:
        warn = " [CANCEL_WARN]" if r["catastrophic_cancellation_warning"] else ""
        print(
            f"  {r['regime']:14s} | {r['dtype']:7s} ({r['device']:4s}) | "
            f"max_E={r['max_sector_energy']:.3e} | max_Q_drift={r['max_Q_drift']:.3e} | "
            f"inv_err={r['inv_l2_err'] if r['inv_l2_err'] is not None else 'OVF'}{warn}"
        )

    print("\n=== 3. Integer Dual-Door (x*|x|) ===")
    idd = report["integer_dual_door"]
    print(f"  bit_exact={idd['bit_exact_reversible']} | layer_log10={[g['approx_log10'] for g in idd['growth']]}")

    print("\n=== 4. FP32 Dual-Door Extreme-Scale & Mantissa Masking Audit (L=100, No Norm) ===")
    for r in report["float32_dual_door_extreme"]:
        if r["status"] == "OVERFLOW":
            print(f"  {r['activation']:14s} | scale={r['input_scale']:.0e} | OVERFLOW @ layer {r['overflow_layer']}")
        else:
            print(
                f"  {r['activation']:14s} | scale={r['input_scale']:.0e} | {r['status']:15s} | "
                f"out_max={r['out_max']:.2e} | nl/carrier={r['median_nl_to_carrier_ratio']:.2e} | "
                f"inv_rel={r['inv_rel_err']:.2e}"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()
