#!/usr/bin/env python3
"""Collect comprehensive layer-by-layer activation statistics, Krein dual-sector
energies, representation effective rank, and Linear CKA similarity matrices.

Forward passes execute on GTX 1080 Ti (FP32) while SVD / CKA heavy linear
algebra runs on AMD 9950X3D CPU to preserve GPU VRAM.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ARCH_SCRIPTS = Path(__file__).resolve().parents[2] / "dsc-arch-design" / "scripts"
sys.path.insert(0, str(ARCH_SCRIPTS))
from dsc_modules import (  # noqa: E402
    DualDoorConvBlock,
    DualDoorConvNet,
    DualDoorMLPBlock,
    DualDoorSeqBlock,
    DualDoorSeqNet,
    DualSectorMLP,
    StandardMLP,
    StandardResNetCNN,
    StandardTransformer,
    count_parameters,
)


def compute_effective_rank(mat_2d: torch.Tensor) -> Tuple[float, float, float]:
    """Compute effective rank, normalized effective rank, and stable rank on CPU FP64."""
    x = mat_2d.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0, 1.0, 1.0
    if not torch.isfinite(x).all():
        return float("nan"), float("nan"), float("nan")
    # Subsample rows if huge to stay fast while accurate
    if x.shape[0] > 512:
        idx = torch.linspace(0, x.shape[0] - 1, 512).long()
        x = x[idx]
    x = x - x.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(x)
    except Exception:
        return float("nan"), float("nan"), float("nan")
    s_sum = s.sum().item()
    if s_sum <= 1e-30:
        return 0.0, 0.0, 0.0
    p = s / s_sum
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum().item()
    eff_rank = math.exp(ent)
    max_rank = min(x.shape[0], x.shape[1])
    norm_eff_rank = eff_rank / max_rank
    stable_rank = (s.pow(2).sum() / (s[0].pow(2) + 1e-30)).item()
    return eff_rank, norm_eff_rank, stable_rank


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute unbiased-style Linear CKA between two 2D feature matrices (N, D1) and (N, D2)."""
    x = X.detach().to(device="cpu", dtype=torch.float64)
    y = Y.detach().to(device="cpu", dtype=torch.float64)
    if x.shape[0] != y.shape[0] or x.shape[0] < 3:
        return float("nan")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        return float("nan")
    if x.shape[0] > 512:
        idx = torch.linspace(0, x.shape[0] - 1, 512).long()
        x, y = x[idx], y[idx]
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    # Use Frobenius inner product trick: ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)
    # O(N * D1 * D2) instead of O(N^2) when D < N, or Gram when N <= D
    if x.shape[0] <= max(x.shape[1], y.shape[1]):
        Kx = x @ x.T
        Ky = y @ y.T
        hsic_xy = (Kx * Ky).sum().item()
        hsic_xx = (Kx * Kx).sum().item()
        hsic_yy = (Ky * Ky).sum().item()
    else:
        xty = x.T @ y
        xtx = x.T @ x
        yty = y.T @ y
        hsic_xy = (xty * xty).sum().item()
        hsic_xx = (xtx * xtx).sum().item()
        hsic_yy = (yty * yty).sum().item()
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom <= 1e-30:
        return 0.0
    return float(max(0.0, min(1.0, hsic_xy / denom)))


def flatten_to_samples_by_features(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 2:
        return t
    if t.ndim == 3:  # (B, T, D) -> (B*T, D)
        return t.reshape(-1, t.shape[-1])
    if t.ndim == 4:  # (B, C, H, W) -> global avg or spatial samples (B*H*W, C)
        return t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])
    return t.reshape(t.shape[0], -1)


def summarize_tensor_stats(t: torch.Tensor, num_bins: int = 40) -> Dict:
    x = t.detach().to(device="cpu", dtype=torch.float64)
    total = x.numel()
    finite_mask = torch.isfinite(x)
    nan_inf = int((~finite_mask).sum().item())
    if nan_inf == total:
        return {"nan_inf_count": nan_inf, "all_non_finite": True}
    xf = x[finite_mask]
    mean = xf.mean().item()
    std = xf.std(unbiased=False).item()
    abs_x = xf.abs()
    abs_max = abs_x.max().item()
    min_v = xf.min().item()
    max_v = xf.max().item()
    # Quantiles (subsample if > 200k elements for speed)
    q_src = xf if xf.numel() <= 200000 else xf[:: max(1, xf.numel() // 200000)]
    q_vals = torch.quantile(q_src, torch.tensor([0.25, 0.5, 0.75, 0.99, 0.999], dtype=torch.float64)).tolist()
    q25, median, q75, p99, p999 = q_vals
    iqr = q75 - q25

    if std > 1e-18:
        z = (xf - mean) / std
        skew = (z.pow(3)).mean().item()
        excess_kurt = (z.pow(4)).mean().item() - 3.0
        outlier_5s = (z.abs() > 5.0).float().mean().item()
        near_zero = (abs_x < 1e-5 * std).float().mean().item()
    else:
        skew, excess_kurt, outlier_5s, near_zero = 0.0, 0.0, 0.0, 1.0

    # Signed log1p histogram for extreme-scale visibility
    log_vals = np.sign(q_src.numpy()) * np.log1p(np.abs(q_src.numpy()))
    hist_counts, hist_edges = np.histogram(log_vals, bins=num_bins)

    return {
        "shape": list(t.shape),
        "nan_inf_count": nan_inf,
        "mean": mean,
        "std": std,
        "median": median,
        "iqr": iqr,
        "min": min_v,
        "max": max_v,
        "abs_max": abs_max,
        "p99": p99,
        "p999": p999,
        "skewness": skew,
        "excess_kurtosis": excess_kurt,
        "outlier_ratio_5sigma": outlier_5s,
        "near_zero_ratio": near_zero,
        "signed_log1p_hist": {
            "counts": hist_counts.tolist(),
            "edges": [round(float(e), 4) for e in hist_edges],
        },
    }


class ActivationTelemetryCollector:
    """Attach forward hooks to collect rich layer-by-layer activation telemetry."""

    def __init__(self, model: nn.Module, capture_features_for_cka: bool = True):
        self.model = model
        self.capture_features_for_cka = capture_features_for_cka
        self.layer_records: List[Dict] = []
        self.feature_mats: List[Tuple[str, torch.Tensor]] = []
        self._handles = []

    def _is_target_module(self, name: str, module: nn.Module) -> bool:
        # Target major blocks for clean depth-ordered trajectories
        if isinstance(module, (DualDoorMLPBlock, DualDoorConvBlock, DualDoorSeqBlock)):
            return True
        if name in ("stem", "head"):
            return True
        # Traditional baseline block patterns
        cls_name = module.__class__.__name__
        if cls_name in ("_ResBlock2d", "_CausalTransformerBlock"):
            return True
        # StandardMLP sequential layers (layers.0, layers.1, ...)
        if name.startswith("layers.") and name.count(".") == 1:
            return True
        return False

    def _hook(self, name: str):
        def fn(_module, _inp, out):
            is_dual = isinstance(out, tuple) and len(out) == 2 and all(isinstance(z, torch.Tensor) for z in out)
            if is_dual:
                p, c = out
                cat_dim = 1 if p.ndim == 4 else -1
                combined = torch.cat([p, c], dim=cat_dim)
                rec = {"layer": name, "is_dual_sector": True, **summarize_tensor_stats(combined)}
                # Dual-sector Krein & light-cone telemetry
                pf = flatten_to_samples_by_features(p).detach().to("cpu", dtype=torch.float64)
                cf = flatten_to_samples_by_features(c).detach().to("cpu", dtype=torch.float64)
                ep = pf.pow(2).sum(dim=-1).mean().item()
                em = cf.pow(2).sum(dim=-1).mean().item()
                u = (pf + cf) / math.sqrt(2.0)
                v = (pf - cf) / math.sqrt(2.0)
                cos_sim = (
                    (pf * cf).sum(dim=-1) / (pf.norm(dim=-1) * cf.norm(dim=-1) + 1e-12)
                ).mean().item()
                rec["dual_sector"] = {
                    "E_plus": ep,
                    "E_minus": em,
                    "krein_Q": ep - em,
                    "sector_ratio_Ep_over_Em": ep / max(em, 1e-18),
                    "sector_cosine_sim": cos_sim,
                    "lightcone_u_energy": u.pow(2).sum(dim=-1).mean().item(),
                    "lightcone_v_energy": v.pow(2).sum(dim=-1).mean().item(),
                }
                mat = flatten_to_samples_by_features(combined)
            else:
                t = out[0] if isinstance(out, tuple) else out
                rec = {"layer": name, "is_dual_sector": False, **summarize_tensor_stats(t)}
                mat = flatten_to_samples_by_features(t)

            eff_r, norm_eff_r, stab_r = compute_effective_rank(mat)
            rec["effective_rank"] = eff_r
            rec["normalized_effective_rank"] = norm_eff_r
            rec["stable_rank"] = stab_r
            self.layer_records.append(rec)

            if self.capture_features_for_cka:
                # Keep compact sample-level matrix (B, D) for CKA
                if mat.shape[0] > 256:
                    idx = torch.linspace(0, mat.shape[0] - 1, 256).long()
                    mat_save = mat[idx].detach().cpu()
                else:
                    mat_save = mat.detach().cpu()
                self.feature_mats.append((name, mat_save))

        return fn

    def attach(self):
        for name, mod in self.model.named_modules():
            if self._is_target_module(name, mod):
                self._handles.append(mod.register_forward_hook(self._hook(name)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def self_cka_matrix(self) -> Dict:
        names = [n for n, _ in self.feature_mats]
        k = len(names)
        mat = [[0.0] * k for _ in range(k)]
        for i in range(k):
            mat[i][i] = 1.0
            for j in range(i + 1, k):
                val = linear_cka(self.feature_mats[i][1], self.feature_mats[j][1])
                mat[i][j] = val
                mat[j][i] = val
        return {"layers": names, "matrix": mat}


def build_probe_model(arch: str, depth: int, width: int, activation: str, in_dim: int = 32):
    if arch == "dual_mlp":
        return DualSectorMLP(in_dim, 10, hidden_dim=width, depth=depth, activation=activation, use_boost=True)
    if arch == "std_mlp_ln":
        return StandardMLP(in_dim, 10, hidden_dim=width, depth=depth, norm="layernorm", residual=True)
    if arch == "std_mlp_nonorm":
        return StandardMLP(in_dim, 10, hidden_dim=width, depth=depth, norm="none", residual=True)
    if arch == "std_mlp_plain_nonorm":
        return StandardMLP(in_dim, 10, hidden_dim=width, depth=depth, norm="none", residual=False)
    if arch == "dual_cnn":
        return DualDoorConvNet(3, 10, base_channels=max(8, width // 4), stage_depths=(2, 2, 2), activation=activation)
    if arch == "std_cnn_bn":
        return StandardResNetCNN(3, 10, base_channels=max(16, width // 2), stage_depths=(2, 2, 2), norm="batchnorm")
    if arch == "std_cnn_nonorm":
        return StandardResNetCNN(3, 10, base_channels=max(16, width // 2), stage_depths=(2, 2, 2), norm="none")
    if arch == "dual_seq":
        return DualDoorSeqNet(vocab_size=64, d_model=width, depth=depth, activation=activation)
    if arch == "std_tf_ln":
        return StandardTransformer(vocab_size=64, d_model=width, depth=depth, n_heads=4, norm="layernorm")
    if arch == "std_tf_nonorm":
        return StandardTransformer(vocab_size=64, d_model=width, depth=depth, n_heads=4, norm="none")
    raise ValueError(f"Unknown arch: {arch}")


def make_probe_input(arch: str, batch_size: int, input_scale: float, outlier_frac: float, in_dim: int, device: str):
    torch.manual_seed(2026)
    if "seq" in arch or "tf" in arch:
        return torch.randint(0, 64, (batch_size, 64), device=device)
    if "cnn" in arch:
        x = torch.randn(batch_size, 3, 32, 32, device=device) * input_scale
    else:
        x = torch.randn(batch_size, in_dim, device=device) * input_scale
    if outlier_frac > 0:
        mask = torch.rand_like(x) < outlier_frac
        spikes = torch.sign(torch.randn_like(x)) * (input_scale * 1e3)
        x = torch.where(mask, spikes, x)
    return x


def collect_for_model(model: nn.Module, x: torch.Tensor, label: str):
    model.eval()
    col = ActivationTelemetryCollector(model, capture_features_for_cka=True).attach()
    with torch.no_grad():
        _ = model(x)
    col.detach()
    return {
        "label": label,
        "num_params": count_parameters(model),
        "layers": col.layer_records,
        "self_cka": col.self_cka_matrix(),
    }, col


def main():
    parser = argparse.ArgumentParser(description="Collect activation distribution & CKA telemetry.")
    parser.add_argument("--arch", type=str, default="dual_mlp")
    parser.add_argument("--compare-arch", type=str, default=None)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--activation", type=str, default="scale_eq_odd")
    parser.add_argument("--in-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--input-scale", type=float, default=1.0)
    parser.add_argument("--outlier-frac", type=float, default=0.0)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--compare-ckpt", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    x = make_probe_input(args.arch, args.batch_size, args.input_scale, args.outlier_frac, args.in_dim, args.device)
    m1 = build_probe_model(args.arch, args.depth, args.width, args.activation, args.in_dim).to(args.device)
    if args.ckpt:
        m1.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    res1, col1 = collect_for_model(m1, x, args.arch)

    payload = {
        "config": vars(args),
        "primary": res1,
    }

    print(f"=== Activation Telemetry: {args.arch} (params={res1['num_params']:,}, scale={args.input_scale:.1e}) ===")
    for rec in res1["layers"]:
        ds = rec.get("dual_sector")
        ds_str = (
            f" | E+={ds['E_plus']:.2e} E-={ds['E_minus']:.2e} cos={ds['sector_cosine_sim']:+.2f}"
            if ds
            else ""
        )
        print(
            f"  {rec['layer']:22s} | max={rec.get('abs_max', float('nan')):.2e} | "
            f"std={rec.get('std', float('nan')):.2e} | kurt={rec.get('excess_kurtosis', float('nan')):+6.2f} | "
            f"effR={rec['normalized_effective_rank']:.3f}{ds_str}"
        )

    if args.compare_arch:
        m2 = build_probe_model(args.compare_arch, args.depth, args.width, args.activation, args.in_dim).to(args.device)
        if args.compare_ckpt:
            m2.load_state_dict(torch.load(args.compare_ckpt, map_location=args.device))
        res2, col2 = collect_for_model(m2, x, args.compare_arch)
        payload["comparison"] = res2
        # Cross-CKA matrix between primary and comparison layers
        cross = []
        for _, f1 in col1.feature_mats:
            row = [linear_cka(f1, f2) if f1.shape[0] == f2.shape[0] else float("nan") for _, f2 in col2.feature_mats]
            cross.append(row)
        payload["cross_cka"] = {
            "primary_layers": [n for n, _ in col1.feature_mats],
            "comparison_layers": [n for n, _ in col2.feature_mats],
            "matrix": cross,
        }
        print(f"\n=== Comparison Telemetry: {args.compare_arch} (params={res2['num_params']:,}) ===")
        for rec in res2["layers"]:
            print(
                f"  {rec['layer']:22s} | max={rec.get('abs_max', float('nan')):.2e} | "
                f"std={rec.get('std', float('nan')):.2e} | kurt={rec.get('excess_kurtosis', float('nan')):+6.2f} | "
                f"effR={rec['normalized_effective_rank']:.3f}"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved telemetry JSON -> {out_path}")


if __name__ == "__main__":
    main()
