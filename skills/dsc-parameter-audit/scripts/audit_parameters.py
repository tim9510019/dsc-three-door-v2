#!/usr/bin/env python3
"""Deep parameter distribution, SVD spectrum, HTSR power-law alpha, orthogonality
defect, J-involution parity ratio, hyperbolic boost theta, and probe gradient audit.

SVD computations run in FP64 on AMD 9950X3D CPU for accuracy.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

ARCH_SCRIPTS = Path(__file__).resolve().parents[2] / "dsc-arch-design" / "scripts"
ACT_SCRIPTS = Path(__file__).resolve().parents[2] / "dsc-activation-telemetry" / "scripts"
sys.path.insert(0, str(ARCH_SCRIPTS))
sys.path.insert(0, str(ACT_SCRIPTS))

from dsc_modules import (  # noqa: E402
    CayleyOrthogonal,
    DualDoorConvBlock,
    DualDoorMLPBlock,
    DualDoorSeqBlock,
    HouseholderOrthogonal,
    HyperbolicBoost,
    InvolutionDecompLinear,
    count_parameters,
)
from collect_activation_stats import build_probe_model, make_probe_input  # noqa: E402


def estimate_powerlaw_alpha(singular_values: np.ndarray) -> Optional[float]:
    """Hill-type maximum likelihood power-law exponent alpha on upper 50% of eigenvalues (sv^2)."""
    eigs = np.sort(singular_values.astype(np.float64) ** 2)
    eigs = eigs[eigs > 1e-18]
    if len(eigs) < 8:
        return None
    tail = eigs[len(eigs) // 2:]
    xmin = tail[0]
    if xmin <= 0 or tail[-1] <= xmin * 1.01:
        return None
    denom = np.sum(np.log(tail / xmin))
    if denom <= 1e-12:
        return None
    alpha = 1.0 + len(tail) / denom
    return float(min(alpha, 50.0))


def analyze_matrix_spectral(W: torch.Tensor, name: str, grad: Optional[torch.Tensor] = None) -> Dict:
    w = W.detach().to(device="cpu", dtype=torch.float64)
    if w.ndim > 2:
        w2d = w.reshape(w.shape[0], -1)
    else:
        w2d = w

    flat = w2d.reshape(-1)
    mean = flat.mean().item()
    std = flat.std(unbiased=False).item()
    abs_max = flat.abs().max().item()
    fro_norm = flat.norm().item()
    if std > 1e-18:
        z = (flat - mean) / std
        kurt = (z.pow(4)).mean().item() - 3.0
        sparsity = (flat.abs() < 1e-3 * std).float().mean().item()
    else:
        kurt, sparsity = 0.0, 1.0

    sv = torch.linalg.svdvals(w2d).numpy()
    sv_max = float(sv[0])
    sv_min = float(sv[-1])
    cond = sv_max / max(sv_min, 1e-30)
    stable_rank = float(np.sum(sv ** 2) / max(sv_max ** 2, 1e-30))
    p = sv / max(np.sum(sv), 1e-30)
    spec_eff_rank = float(math.exp(-np.sum(p * np.log(np.clip(p, 1e-30, None)))))
    alpha = estimate_powerlaw_alpha(sv)

    # Orthogonality defect & canonical J-involution parity split (for square matrices)
    ortho_defect = None
    j_vis_dark_ratio = None
    m, n = w2d.shape
    if m == n and m >= 2:
        gram = w2d.T @ w2d
        ortho_defect = (gram - torch.eye(n, dtype=torch.float64)).norm().item() / math.sqrt(n)
        j = torch.ones(n, dtype=torch.float64)
        j[n // 2:] = -1.0
        jmj = (j[:, None] * w2d) * j[None, :]
        m_vis = 0.5 * (w2d + jmj)
        m_dark = 0.5 * (w2d - jmj)
        j_vis_dark_ratio = m_vis.norm().item() / max(m_dark.norm().item(), 1e-18)

    # Compact histogram
    hist_counts, hist_edges = np.histogram(flat.numpy(), bins=32)

    rec = {
        "name": name,
        "shape": list(W.shape),
        "matrix_shape": [m, n],
        "mean": mean,
        "std": std,
        "abs_max": abs_max,
        "fro_norm": fro_norm,
        "excess_kurtosis": kurt,
        "near_zero_frac": sparsity,
        "sv_max": sv_max,
        "sv_min": sv_min,
        "condition_number": cond,
        "stable_rank": stable_rank,
        "spectral_eff_rank": spec_eff_rank,
        "powerlaw_alpha": alpha,
        "orthogonality_defect": ortho_defect,
        "j_visible_to_dark_ratio": j_vis_dark_ratio,
        "top_sv_sample": [round(float(v), 5) for v in sv[: min(32, len(sv))]],
        "hist": {"counts": hist_counts.tolist(), "edges": [round(float(e), 5) for e in hist_edges]},
    }

    if grad is not None:
        g = grad.detach().to(device="cpu", dtype=torch.float64)
        g_nan = int((~torch.isfinite(g)).sum().item())
        g_norm = g.norm().item() if g_nan == 0 else float("nan")
        rec["grad_norm"] = g_norm
        rec["grad_to_weight_ratio"] = g_norm / max(fro_norm, 1e-18) if g_nan == 0 else float("nan")
        rec["grad_nan_inf_count"] = g_nan

    return rec


def audit_model_parameters(model: nn.Module, label: str = "model") -> Dict:
    matrix_audits: List[Dict] = []
    ortho_modules: List[Dict] = []
    boost_modules: List[Dict] = []
    door_gates: List[Dict] = []
    involution_modules: List[Dict] = []

    for name, p in model.named_parameters():
        if p.ndim >= 2 and min(p.shape) >= 2 and "embed" not in name:
            matrix_audits.append(analyze_matrix_spectral(p, name, grad=p.grad))

    for name, mod in model.named_modules():
        if isinstance(mod, HouseholderOrthogonal):
            W = mod.materialise_matrix().detach().to("cpu", dtype=torch.float64)
            defect = (W.T @ W - torch.eye(W.shape[0], dtype=torch.float64)).norm().item() / math.sqrt(W.shape[0])
            ortho_modules.append({"name": name, "type": "Householder", "dim": mod.dim, "orthogonality_defect": defect})
        elif isinstance(mod, CayleyOrthogonal):
            W = mod.weight_matrix().detach().to("cpu", dtype=torch.float64)
            defect = (W.T @ W - torch.eye(W.shape[0], dtype=torch.float64)).norm().item() / math.sqrt(W.shape[0])
            ortho_modules.append({"name": name, "type": "Cayley", "dim": mod.dim, "orthogonality_defect": defect})
        elif isinstance(mod, HyperbolicBoost):
            th = mod.effective_theta().detach().to("cpu", dtype=torch.float64)
            sat = (th.abs() > 0.9 * max(mod.theta_max, 1e-12)).float().mean().item() if mod.theta_max > 0 else 0.0
            boost_modules.append({
                "name": name,
                "theta_max_bound": mod.theta_max,
                "theta_mean": th.mean().item(),
                "theta_abs_max": th.abs().max().item(),
                "theta_std": th.std(unbiased=False).item() if th.numel() > 1 else 0.0,
                "saturation_frac": sat,
            })
        elif isinstance(mod, (DualDoorMLPBlock, DualDoorConvBlock, DualDoorSeqBlock)):
            door_gates.append({
                "name": name,
                "alpha_f": float(mod.alpha_f.detach().item()),
                "alpha_g": float(mod.alpha_g.detach().item()),
                "alpha_f_grad": float(mod.alpha_f.grad.detach().item()) if mod.alpha_f.grad is not None else None,
                "alpha_g_grad": float(mod.alpha_g.grad.detach().item()) if mod.alpha_g.grad is not None else None,
            })
        elif isinstance(mod, InvolutionDecompLinear):
            mv, md = mod.decomposed_weights()
            involution_modules.append({
                "name": name,
                "g_vis": float(mod.g_vis.detach().item()),
                "g_dark": float(mod.g_dark.detach().item()),
                "vis_fro": float(mv.detach().norm().item()),
                "dark_fro": float(md.detach().norm().item()),
            })

    total_abs_theta = sum(b["theta_abs_max"] for b in boost_modules)
    sv_max_all = [m["sv_max"] for m in matrix_audits] if matrix_audits else [0.0]
    srank_all = [m["stable_rank"] for m in matrix_audits] if matrix_audits else [0.0]
    alphas = [m["powerlaw_alpha"] for m in matrix_audits if m["powerlaw_alpha"] is not None]

    return {
        "label": label,
        "num_params": count_parameters(model),
        "summary": {
            "num_audited_matrices": len(matrix_audits),
            "max_sv_across_model": float(max(sv_max_all)),
            "median_stable_rank": float(np.median(srank_all)),
            "median_powerlaw_alpha": float(np.median(alphas)) if alphas else None,
            "cumulative_max_boost_theta": total_abs_theta,
            "fp32_boost_cancel_risk": bool(total_abs_theta > 8.0),
            "max_ortho_defect": max([o["orthogonality_defect"] for o in ortho_modules], default=None),
        },
        "matrices": matrix_audits,
        "orthogonal_modules": ortho_modules,
        "boost_modules": boost_modules,
        "door_gates": door_gates,
        "involution_modules": involution_modules,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit parameter spectra, geometry, and gradients.")
    parser.add_argument("--arch", type=str, default="dual_mlp")
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--activation", type=str, default="scale_eq_odd")
    parser.add_argument("--in-dim", type=int, default=32)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--probe-grad", action="store_true", help="Run a forward/backward probe pass to audit gradients.")
    parser.add_argument("--input-scale", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    model = build_probe_model(args.arch, args.depth, args.width, args.activation, args.in_dim).to(args.device)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=args.device))

    if args.probe_grad:
        model.train()
        model.zero_grad()
        x = make_probe_input(args.arch, 32, args.input_scale, 0.0, args.in_dim, args.device)
        out = model(x)
        # Scale-normalized probe loss so gradients reflect architecture conditioning
        loss = (out / (out.detach().std() + 1e-6)).pow(2).mean()
        loss.backward()

    report = audit_model_parameters(model, label=args.arch)
    report["config"] = vars(args)

    s = report["summary"]
    print(f"=== Parameter Audit: {args.arch} (params={report['num_params']:,}) ===")
    print(
        f"  matrices={s['num_audited_matrices']} | max_sv={s['max_sv_across_model']:.3f} | "
        f"med_srank={s['median_stable_rank']:.2f} | med_alpha={s['median_powerlaw_alpha']} | "
        f"sum|theta|={s['cumulative_max_boost_theta']:.3f}"
    )
    for m in report["matrices"][:10]:
        g_str = f" | g/w={m['grad_to_weight_ratio']:.2e}" if "grad_to_weight_ratio" in m else ""
        j_str = f" | J_v/d={m['j_visible_to_dark_ratio']:.2f}" if m["j_visible_to_dark_ratio"] is not None else ""
        print(
            f"  {m['name']:34s} | sv=[{m['sv_min']:.2f},{m['sv_max']:.2f}] | "
            f"srank={m['stable_rank']:5.1f} | cond={m['condition_number']:6.1f}{j_str}{g_str}"
        )
    if len(report["matrices"]) > 10:
        print(f"  ... ({len(report['matrices']) - 10} more matrices in JSON)")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved parameter audit -> {out_path}")


if __name__ == "__main__":
    main()
