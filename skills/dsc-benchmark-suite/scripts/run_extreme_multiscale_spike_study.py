#!/usr/bin/env python3
"""Comprehensive Deep-Dive Experiment:
Extreme-Value Tolerance & Normalization-Free Limits —
Testing Odd Activations (asinh vs scale_eq_odd vs dual_scale_gate vs
Scale-Preserving Robust Dual-Sector Split) against LayerNorm / RMSNorm / NoNorm
on Simultaneous Multi-Scale Preservation AND Sudden Outlier Spike Suppression
(plus Rare-Event Spike-is-Signal retention & 512-layer Zero-Norm depth limits).

Engineered for AMD Ryzen 9 9950X3D (FP64/SVD/Jacobian) + NVIDIA GTX 1080 Ti (FP32).
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SKILLS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILLS_ROOT / "dsc-arch-design" / "scripts"))
sys.path.insert(0, str(SKILLS_ROOT / "dsc-activation-telemetry" / "scripts"))
sys.path.insert(0, str(SKILLS_ROOT / "dsc-parameter-audit" / "scripts"))

from dsc_modules import (  # noqa: E402
    DualScaleGatedOdd,
    DualSectorMLP,
    RMSNorm,
    ScalePreservingRobustGate,
    StandardMLP,
    count_parameters,
    get_activation,
)
from collect_activation_stats import collect_for_model  # noqa: E402
from audit_parameters import audit_model_parameters  # noqa: E402


# =============================================================================
# Part 1: First-Principles Homogeneity, Mantissa Masking & Spike-Jacobian Probe
# =============================================================================

def run_part1_first_principles(device: str) -> Dict:
    print("=== PART 1: First-Principles Equivariance, Mantissa Masking & Spike-Jacobian ===")
    torch.manual_seed(42)

    # 1A. Exact 1-Homogeneity (Scale Equivariance) & Spike Suppression Ratio on CPU FP64
    ops = {
        "asinh": get_activation("asinh").double(),
        "scale_eq_odd": get_activation("scale_eq_odd").double(),
        "dual_scale_gate": get_activation("dual_scale_gate").double(),
        "robust_rev_asinh": ScalePreservingRobustGate("rev_asinh", init_kappa=3.5).double(),
        "robust_soft_tanh": ScalePreservingRobustGate("soft_tanh", init_kappa=3.5).double(),
        "LayerNorm": nn.LayerNorm(32).double(),
        "RMSNorm": RMSNorm(32).double(),
    }
    x_base = torch.randn(64, 32, dtype=torch.float64) * 10.0
    # Inject 1 extreme 100x spike at index 0
    x_spiked = x_base.clone()
    x_spiked[:, 0] = 1000.0 * torch.sign(x_base[:, 0] + 1e-6)

    op_audit = {}
    for name, op in ops.items():
        op.eval()
        with torch.no_grad():
            y1 = op(x_base)
            y_1e5 = op(x_base * 1e5)
            homog_err = (y_1e5 - 1e5 * y1).norm().item() / max((1e5 * y1).norm().item(), 1e-30)
            # Clean-channel distortion when 1 channel gets 100x spike!
            y_sp = op(x_spiked)
            clean_drift = (y_sp[:, 1:] - y1[:, 1:]).norm().item() / max(y1[:, 1:].norm().item(), 1e-30)
            # Spike amplification ratio: |y_sp[:, 0]| / median(|y_sp[:, 1:]|)
            med_clean_out = torch.median(y_sp[:, 1:].abs(), dim=-1).values.mean().item()
            spike_out_ratio = y_sp[:, 0].abs().mean().item() / max(med_clean_out, 1e-30)
            # Exact inverse check if supported
            inv_err = None
            if hasattr(op, "inverse"):
                try:
                    inv_err = (op.inverse(y1) - x_base).norm().item() / x_base.norm().item()
                except NotImplementedError:
                    inv_err = None
        op_audit[name] = {
            "homogeneity_err_1e5x": homog_err,
            "clean_channel_drift_under_100x_spike": clean_drift,
            "spike_to_clean_out_ratio": spike_out_ratio,
            "exact_inverse_err": inv_err,
        }
        print(
            f"  [Op {name:17s}] 1-homog_err={homog_err:.2e} | "
            f"clean_drift@100x_spike={clean_drift:.2e} | spike_out/med={spike_out_ratio:7.2f}"
            + (f" | inv_err={inv_err:.2e}" if inv_err is not None else "")
        )

    # 1B. FP32 100-Layer Dual-Door Mantissa Masking Audit on GTX 1080 Ti
    mantissa_rows = []
    act_names = ["asinh", "scale_eq_odd", "dual_scale_gate", "robust_rev_asinh", "robust_soft_tanh"]
    d, L = 64, 100
    w_scale = 0.05 / math.sqrt(d)
    torch.manual_seed(0)
    Fs = [(torch.randn(d, d) * w_scale).to(device) for _ in range(L)]
    Gs = [(torch.randn(d, d) * w_scale).to(device) for _ in range(L)]
    for aname in act_names:
        act = get_activation(aname).to(device).eval()
        for sc in [1.0, 1e4, 1e8]:
            torch.manual_seed(1)
            P = torch.randn(32, d, device=device) * sc
            C = torch.randn(32, d, device=device) * sc
            P0, C0 = P.clone(), C.clone()
            nl_ratios = []
            with torch.no_grad():
                for l in range(L):
                    upd_c = act(P) @ Fs[l]
                    nl_ratios.append((upd_c.norm() / (C.norm() + 1e-12)).item())
                    C = -C + upd_c
                    upd_p = act(C) @ Gs[l]
                    nl_ratios.append((upd_p.norm() / (P.norm() + 1e-12)).item())
                    P = -P + upd_p
                Pr, Cr = P.clone(), C.clone()
                for l in range(L - 1, -1, -1):
                    Pr = -Pr + act(Cr) @ Gs[l]
                    Cr = -Cr + act(Pr) @ Fs[l]
            inv_rel = ((Pr - P0).norm() + (Cr - C0).norm()).item() / ((P0.norm() + C0.norm()).item() + 1e-12)
            med_r = float(np.median(nl_ratios))
            mantissa_rows.append({
                "activation": aname,
                "scale": sc,
                "median_nl_to_carrier": med_r,
                "mantissa_masked": bool(med_r < 1e-6),
                "inv_rel_err": inv_rel,
            })
            print(
                f"  [FP32 L=100 {aname:17s}] scale={sc:.0e} | nl/carrier={med_r:.2e} | "
                f"masked={'YES' if med_r < 1e-6 else 'NO ':3s} | inv_rel={inv_rel:.2e}"
            )

    # 1C. FP64 Spike-Jacobian Sensitivity Probe (CPU 9950X3D)
    # Measures d(out)/d(x_spike) norm vs d(out)/d(x_clean) norm on a 12-layer network!
    jac_rows = []
    probe_models = {
        "StdMLP_LayerNorm": StandardMLP(32, 32, hidden_dim=64, depth=8, norm="layernorm", residual=True).double(),
        "StdMLP_RMSNorm": StandardMLP(32, 32, hidden_dim=64, depth=8, norm="rmsnorm", residual=True).double(),
        "StdMLP_NoNorm": StandardMLP(32, 32, hidden_dim=64, depth=8, norm="none", residual=True).double(),
        "DSC_asinh": DualSectorMLP(32, 32, hidden_dim=64, depth=8, activation="asinh", use_boost=True).double(),
        "DSC_scale_eq_odd": DualSectorMLP(32, 32, hidden_dim=64, depth=8, activation="scale_eq_odd", use_boost=True).double(),
        "DSC_dual_scale_gate": DualSectorMLP(32, 32, hidden_dim=64, depth=8, activation="dual_scale_gate", use_boost=True).double(),
        "DSC_RobustRevAsinh": DualSectorMLP(32, 32, hidden_dim=64, depth=8, activation="scale_eq_odd", stem_mode="rev_asinh_stem", use_boost=True).double(),
        "DSC_RobustDualSplit": DualSectorMLP(32, 32, hidden_dim=64, depth=8, activation="scale_eq_odd", stem_mode="dual_split", use_boost=True).double(),
    }
    torch.manual_seed(7)
    z_sp = torch.randn(32, dtype=torch.float64) * 100.0
    z_sp[0] = 10000.0  # 100x spike at dim 0
    for mname, mod in probe_models.items():
        mod.eval()
        J = torch.autograd.functional.jacobian(lambda v: mod(v.unsqueeze(0)).squeeze(0), z_sp)
        sv = torch.linalg.svdvals(J).numpy()
        p = sv / max(sv.sum(), 1e-30)
        eff_r = float(math.exp(-np.sum(p * np.log(np.clip(p, 1e-30, None)))))
        # Column 0 is sensitivity to the 100x spiked input coordinate; columns 1..31 are clean coordinates
        spike_col_norm = J[:, 0].norm().item()
        clean_col_norm = J[:, 1:].norm(dim=0).mean().item()
        spike_sens_ratio = spike_col_norm / max(clean_col_norm, 1e-30)
        jac_rows.append({
            "model": mname,
            "cond": float(sv[0] / max(sv[-1], 1e-30)),
            "jac_eff_rank": eff_r,
            "spike_col_grad_norm": spike_col_norm,
            "clean_col_grad_norm": clean_col_norm,
            "spike_to_clean_sensitivity": spike_sens_ratio,
        })
        print(
            f"  [Spike-Jac {mname:20s}] cond={sv[0]/max(sv[-1],1e-30):8.2e} | effR={eff_r:4.1f}/32 | "
            f"dY/dSpike={spike_col_norm:.2e} | dY/dClean={clean_col_norm:.2e} | ratio={spike_sens_ratio:.3f}"
        )

    return {"op_audit": op_audit, "mantissa_audit": mantissa_rows, "spike_jacobian": jac_rows}


# =============================================================================
# Part 2: Ultra-Deep Zero-Norm Limit Sweep (up to L=512 on GTX 1080 Ti)
# =============================================================================

def run_part2_ultradeep_sweep(device: str) -> List[Dict]:
    print("\n=== PART 2: Ultra-Deep Zero-Norm Limit Sweep (L=16, 64, 256, 512 on GTX 1080 Ti) ===")
    depths = [16, 64, 256, 512]
    width = 128
    batch_size = 64
    variants = [
        ("DSC_scale_eq_odd_RevO1", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="scale_eq_odd", use_boost=True, reversible_backprop=True)),
        ("DSC_asinh_RevO1", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="asinh", use_boost=True, reversible_backprop=True)),
        ("DSC_dual_scale_gate_RevO1", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="dual_scale_gate", use_boost=True, reversible_backprop=True)),
        ("DSC_RobustDualSplit_RevO1", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="scale_eq_odd", stem_mode="dual_split", use_boost=True, reversible_backprop=True)),
        ("DSC_RobustDualSplit_StdAG", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="scale_eq_odd", stem_mode="dual_split", use_boost=True, reversible_backprop=False)),
        ("StdMLP_LayerNorm", lambda d: StandardMLP(32, 32, hidden_dim=width, depth=d, norm="layernorm", residual=True)),
        ("StdMLP_RMSNorm", lambda d: StandardMLP(32, 32, hidden_dim=width, depth=d, norm="rmsnorm", residual=True)),
        ("StdMLP_NoNorm", lambda d: StandardMLP(32, 32, hidden_dim=width, depth=d, norm="none", residual=True)),
    ]
    rows = []
    for L in depths:
        for name, ctor in variants:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(0)
            model = ctor(L).to(device)
            # Test at extreme input scale 1e4 with 5% 100x spikes!
            x = torch.randn(batch_size, 32, device=device) * 1e4
            mask = torch.rand_like(x) < 0.05
            x = torch.where(mask, torch.sign(torch.randn_like(x)) * 1e6, x)
            params = count_parameters(model)
            try:
                out = model(x)
                fwd_ok = bool(torch.isfinite(out).all().item())
                if not fwd_ok:
                    rows.append({"depth": L, "model": name, "params": params, "status": "FWD_OVERFLOW"})
                    print(f"  L={L:3d} | {name:26s} | FWD_OVERFLOW")
                    continue
                loss = (out / (out.detach().std() + 1e-6)).pow(2).mean()
                loss.backward()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0
                w_grads = [
                    p.grad.detach().norm().item()
                    for n, p in model.named_parameters()
                    if p.grad is not None and p.ndim >= 2 and "stem" not in n and "head" not in n
                ]
                bwd_ok = len(w_grads) >= 2 and all(math.isfinite(g) for g in w_grads)
                ratio = w_grads[0] / max(w_grads[-1], 1e-18) if bwd_ok else float("nan")
                status = "PASS" if (bwd_ok and ratio > 1e-4 and ratio < 1e4) else ("GRAD_VANISH" if (bwd_ok and ratio <= 1e-4) else "BWD_UNSTABLE")
                rows.append({
                    "depth": L,
                    "model": name,
                    "params": params,
                    "status": status,
                    "peak_vram_mb": round(peak_mb, 2),
                    "first_to_last_grad_ratio": ratio,
                    "out_max": float(out.detach().abs().max().item()),
                })
                print(
                    f"  L={L:3d} | {name:26s} | {status:12s} | VRAM={peak_mb:6.1f} MB | "
                    f"grad(1st/last)={ratio:.2e} | out_max={out.detach().abs().max().item():.2e}"
                )
            except Exception as e:
                rows.append({"depth": L, "model": name, "params": params, "status": f"ERR:{e}"})
                print(f"  L={L:3d} | {name:26s} | ERR: {str(e)[:60]}")
            finally:
                del model
    return rows


# =============================================================================
# Part 3: Head-to-Head Multi-Scale + Zero-Shot OOD Spike Benchmark
# =============================================================================

def make_multiscale_arena(n_train: int = 6144, n_val: int = 1536, in_dim: int = 32, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    W_lin = torch.randn(in_dim, 8, generator=gen) / math.sqrt(in_dim)
    V_nl = torch.randn(in_dim, 8, generator=gen) / math.sqrt(in_dim)
    U_nl = torch.randn(in_dim, 8, generator=gen) / math.sqrt(in_dim)

    def _sample(n: int, log_min: float, log_max: float, spike_prob: float = 0.0, spike_mult: float = 1.0):
        log_s = torch.empty(n, 1).uniform_(log_min, log_max, generator=gen)
        scales = 10.0 ** log_s
        x_clean = torch.randn(n, in_dim, generator=gen) * scales
        # Ground-truth nonlinear multi-scale function:
        # Combines scale-proportional linear + nonlinear phase-coupled interaction!
        z = x_clean / scales
        nl_part = torch.sin(z @ V_nl) * torch.cos(0.5 * (z @ U_nl))
        y = (x_clean @ W_lin) + 0.6 * scales * nl_part

        if spike_prob > 0.0:
            mask = torch.rand(x_clean.shape, generator=gen) < spike_prob
            signs = torch.where(torch.rand(x_clean.shape, generator=gen) < 0.5, 1.0, -1.0)
            x_in = torch.where(mask, signs * scales * spike_mult, x_clean)
            return x_in, y
        return x_clean, y

    train_set = _sample(n_train, -1.0, 3.0)
    eval_sets = {
        "in_dist_1e-1_to_1e3": _sample(n_val, -1.0, 3.0),
        "extrap_1e3_to_1e6": _sample(n_val, 3.0, 6.0),
        "spike_3pct_25x": _sample(n_val, -1.0, 3.0, spike_prob=0.03, spike_mult=25.0),
        "spike_5pct_100x": _sample(n_val, -1.0, 3.0, spike_prob=0.05, spike_mult=100.0),
        "spike_10pct_1000x": _sample(n_val, -1.0, 3.0, spike_prob=0.10, spike_mult=1000.0),
    }
    return train_set, eval_sets


def make_spike_is_signal_arena(n_train: int = 5120, n_val: int = 1280, in_dim: int = 32, seed: int = 99):
    """Honest Counter-Test: What if the localized extreme spike IS the real signal
    (rare burst / anomaly detection across multi-scale backgrounds 10^-1..10^3)?
    Target = [burst_channel_group (4 classes) & burst_sign (2 classes) -> 8 classes]
    AND continuous scaled burst amplitude prediction!
    Tests whether Dark-Sector anomaly quarantine preserves rare real signals!
    """
    gen = torch.Generator().manual_seed(seed)

    def _sample(n: int, log_min: float, log_max: float):
        log_s = torch.empty(n, 1).uniform_(log_min, log_max, generator=gen)
        scales = 10.0 ** log_s
        x = torch.randn(n, in_dim, generator=gen) * scales
        ch = torch.randint(0, in_dim, (n,), generator=gen)
        sgn = torch.where(torch.rand(n, generator=gen) < 0.5, 1.0, -1.0)
        amp = torch.empty(n).uniform_(12.0, 30.0, generator=gen)
        for i in range(n):
            x[i, ch[i]] = sgn[i] * amp[i] * scales[i, 0]
        # 8-class target: (channel // 8) * 2 + (1 if sgn > 0 else 0)
        y_cls = (ch // (in_dim // 4)) * 2 + (sgn > 0).long()
        return x, y_cls

    return _sample(n_train, -1.0, 3.0), _sample(n_val, -1.0, 3.0), _sample(n_val, 3.0, 6.0)


def build_candidate_models(in_dim: int, out_dim: int) -> List[Tuple[str, nn.Module]]:
    # Matched parameter budgets (~65K-90K) for fair apples-to-apples comparison
    return [
        ("StdMLP_LayerNorm", StandardMLP(in_dim, out_dim, hidden_dim=128, depth=5, norm="layernorm", residual=True)),
        ("StdMLP_RMSNorm", StandardMLP(in_dim, out_dim, hidden_dim=128, depth=5, norm="rmsnorm", residual=True)),
        ("StdMLP_NoNorm", StandardMLP(in_dim, out_dim, hidden_dim=128, depth=5, norm="none", residual=True)),
        ("DSC_asinh", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="asinh", use_boost=True, stem_mode="linear")),
        ("DSC_scale_eq_odd", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="scale_eq_odd", use_boost=True, stem_mode="linear")),
        ("DSC_dual_scale_gate", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="dual_scale_gate", use_boost=True, stem_mode="linear")),
        ("DSC_RobustRevAsinh", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="scale_eq_odd", use_boost=True, stem_mode="rev_asinh_stem")),
        ("DSC_RobustDualSplit_ScaleEq", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="scale_eq_odd", use_boost=True, stem_mode="dual_split")),
        ("DSC_RobustDualSplit_DualGate", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="dual_scale_gate", use_boost=True, stem_mode="dual_split")),
        ("DSC_RobustDualSplit_InDoor", DualSectorMLP(in_dim, out_dim, hidden_dim=128, depth=8, activation="robust_soft_tanh", use_boost=True, stem_mode="dual_split")),
    ]


def eval_rel_rmse(model: nn.Module, data: Tuple[torch.Tensor, torch.Tensor], device: str) -> float:
    model.eval()
    loader = DataLoader(TensorDataset(*data), batch_size=256, shuffle=False)
    sq_sum, n_tot = 0.0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            if not torch.isfinite(pred).all():
                return float("nan")
            rel = (pred - by).pow(2).sum(dim=-1) / (by.pow(2).sum(dim=-1) + 1e-6)
            sq_sum += rel.sum().item()
            n_tot += bx.shape[0]
    return math.sqrt(max(sq_sum / max(n_tot, 1), 0.0))


def run_part3_multiscale_spike_arena(epochs: int, device: str, out_dir: Path) -> Tuple[List[Dict], Dict[str, nn.Module]]:
    print(f"\n=== PART 3: Multi-Scale Preservation + Zero-Shot OOD Spike Arena (epochs={epochs}, device={device}) ===")
    train_set, eval_sets = make_multiscale_arena()
    tr_loader = DataLoader(TensorDataset(*train_set), batch_size=128, shuffle=True)

    results = []
    trained_models = {}
    for name, model in build_candidate_models(32, 8):
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42)
        model = model.to(device)
        params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        t0 = time.perf_counter()
        diverged = False
        total_samp = 0
        for _ep in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(bx)
                rel = (pred - by).pow(2).sum(dim=-1) / (by.pow(2).sum(dim=-1) + 1e-6)
                loss = rel.mean()
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                total_samp += bx.shape[0]
            if diverged:
                break
            sched.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0

        metrics = {}
        for ename, edata in eval_sets.items():
            metrics[ename] = float("nan") if diverged else eval_rel_rmse(model, edata, device)

        # Extract learned robust stem parameters if present
        extra = {}
        if hasattr(model, "stem") and hasattr(model.stem, "core_gate"):
            extra["learned_kappa"] = float(model.stem.core_gate.kappa.detach().item())
            if hasattr(model.stem, "gamma_dark"):
                extra["learned_gamma_dark"] = float(model.stem.gamma_dark.detach().item())
        if hasattr(model, "stem") and hasattr(model.stem, "rev_gate") and getattr(model, "stem_mode", "") == "rev_asinh_stem":
            extra["learned_kappa"] = float(model.stem.rev_gate.kappa.detach().item())

        row = {
            "model": name,
            "params": params,
            "diverged": diverged,
            "peak_vram_mb": round(peak_mb, 2),
            "throughput_samp_s": round(total_samp / max(dt, 1e-6), 1),
            **metrics,
            **extra,
        }
        results.append(row)
        trained_models[name] = model
        print(
            f"  {name:30s} | P={params:6,d} | "
            f"InDist={metrics['in_dist_1e-1_to_1e3']:.4f} | "
            f"Extrap1e6={metrics['extrap_1e3_to_1e6']:.4f} | "
            f"Spk25x={metrics['spike_3pct_25x']:.4f} | "
            f"Spk100x={metrics['spike_5pct_100x']:.4f} | "
            f"Spk1000x={metrics['spike_10pct_1000x']:.4f} | "
            f"{row['throughput_samp_s']:6.0f} s/s"
        )

    # Run activation telemetry + parameter audit on key showcase models (clean 1e4 AND spiked 100x!)
    showcase = [
        "StdMLP_LayerNorm",
        "DSC_asinh",
        "DSC_scale_eq_odd",
        "DSC_dual_scale_gate",
        "DSC_RobustRevAsinh",
        "DSC_RobustDualSplit_ScaleEq",
    ]
    probe_clean = eval_sets["extrap_1e3_to_1e6"][0][:128].to(device)
    probe_spike = eval_sets["spike_5pct_100x"][0][:128].to(device)
    audits = {}
    for mname in showcase:
        mod = trained_models[mname]
        act_c, _ = collect_for_model(mod, probe_clean, f"{mname}_extrap1e6")
        act_s, _ = collect_for_model(mod, probe_spike, f"{mname}_spike100x")
        par = audit_model_parameters(mod, label=mname)
        audits[mname] = {
            "act_extrap1e6_layers": [
                {
                    "layer": r["layer"],
                    "abs_max": r.get("abs_max"),
                    "std": r.get("std"),
                    "kurt": r.get("excess_kurtosis"),
                    "eff_rank": r.get("normalized_effective_rank"),
                    "dual_sector": r.get("dual_sector"),
                }
                for r in act_c["layers"]
            ],
            "act_spike100x_layers": [
                {
                    "layer": r["layer"],
                    "abs_max": r.get("abs_max"),
                    "std": r.get("std"),
                    "kurt": r.get("excess_kurtosis"),
                    "eff_rank": r.get("normalized_effective_rank"),
                    "dual_sector": r.get("dual_sector"),
                }
                for r in act_s["layers"]
            ],
            "param_summary": par["summary"],
        }
        (out_dir / f"act_spike_{mname}.json").write_text(
            json.dumps({"config": {"input_scale": 100.0}, "primary": act_s}, indent=2), encoding="utf-8"
        )
        (out_dir / f"param_{mname}.json").write_text(json.dumps(par, indent=2), encoding="utf-8")

    return results, audits


# =============================================================================
# Part 4: Counter-Test — "Spike-is-Signal" Rare-Event Detection Benchmark
# =============================================================================

def run_part4_spike_is_signal(epochs: int, device: str) -> List[Dict]:
    print(f"\n=== PART 4: Counter-Test 'Spike-is-Signal' Rare-Event Detection (epochs={epochs}) ===")
    tr, va, ood_1e6 = make_spike_is_signal_arena()
    tr_loader = DataLoader(TensorDataset(*tr), batch_size=128, shuffle=True)

    def _eval_acc(mod, data):
        mod.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bx, by in DataLoader(TensorDataset(*data), batch_size=256):
                bx, by = bx.to(device), by.to(device)
                logits = mod(bx)
                if not torch.isfinite(logits).all():
                    return float("nan")
                ok += (logits.argmax(dim=-1) == by).sum().item()
                tot += bx.shape[0]
        return ok / max(tot, 1)

    rows = []
    for name, model in build_candidate_models(32, 8):
        torch.manual_seed(99)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        diverged = False
        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(bx)
                # Guard against huge logits causing fp32 softmax saturation only via standard CE
                loss = F.cross_entropy(logits, by)
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            if diverged:
                break
            sched.step()
        val_acc = float("nan") if diverged else _eval_acc(model, va)
        ood_acc = float("nan") if diverged else _eval_acc(model, ood_1e6)
        gamma_d = (
            float(model.stem.gamma_dark.detach().item())
            if (hasattr(model, "stem") and hasattr(model.stem, "gamma_dark"))
            else None
        )
        rows.append({
            "model": name,
            "val_acc_1e-1_to_1e3": val_acc,
            "ood_acc_1e3_to_1e6": ood_acc,
            "learned_gamma_dark": gamma_d,
            "diverged": diverged,
        })
        g_str = f" | gamma_dark={gamma_d:+.3f}" if gamma_d is not None else ""
        print(f"  {name:30s} | ValAcc={val_acc:.4f} | Extrap1e6Acc={ood_acc:.4f}{g_str}")
    return rows


# =============================================================================
# Part 5: Publication-Grade Summary Plots
# =============================================================================

def plot_study_figures(part1: Dict, part2: List[Dict], part3: List[Dict], part4: List[Dict], audits: Dict, out_dir: Path):
    # Figure 1: Multi-Scale Preservation vs Spike Suppression Pareto + All-Regime Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), dpi=150)
    fig.suptitle(
        "Extreme-Value & Normalization-Free Showdown: Multi-Scale Preservation vs Sudden Outlier Spikes (GTX 1080 Ti FP32)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Pareto Scatter (X = Extrapolation 1e3->1e6 rel-RMSE, Y = Severe 5% 100x Spike rel-RMSE, lower-left is BEST!)
    ax = axes[0]
    colors = {
        "StdMLP_LayerNorm": "#d62728",
        "StdMLP_RMSNorm": "#ff7f0e",
        "StdMLP_NoNorm": "#7f7f7f",
        "DSC_asinh": "#9467bd",
        "DSC_scale_eq_odd": "#1f77b4",
        "DSC_dual_scale_gate": "#17becf",
        "DSC_RobustRevAsinh": "#2ca02c",
        "DSC_RobustDualSplit_ScaleEq": "#006400",
        "DSC_RobustDualSplit_DualGate": "#8c564b",
        "DSC_RobustDualSplit_InDoor": "#e377c2",
    }
    for r in part3:
        x_val = r["extrap_1e3_to_1e6"]
        y_val = r["spike_5pct_100x"]
        if math.isfinite(x_val) and math.isfinite(y_val):
            marker = "s" if r["model"].startswith("Std") else ("*" if "Robust" in r["model"] else "o")
            ms = 14 if marker == "*" else 9
            ax.scatter(x_val, y_val, s=ms * 12, marker=marker, color=colors.get(r["model"], "black"), label=r["model"], zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Extreme Scale Extrapolation 1e3->1e6 (rel-RMSE, lower=better)")
    ax.set_ylabel("Zero-Shot 5% 100x Outlier Spike (rel-RMSE, lower=better)")
    ax.set_title("Pareto Frontier (Bottom-Left Wins BOTH!)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")

    # Panel B: 5-Regime Comparison for Key Architectures (Log scale rel-RMSE)
    ax = axes[1]
    key_models = [
        "StdMLP_LayerNorm",
        "StdMLP_RMSNorm",
        "DSC_asinh",
        "DSC_scale_eq_odd",
        "DSC_dual_scale_gate",
        "DSC_RobustRevAsinh",
        "DSC_RobustDualSplit_ScaleEq",
    ]
    regimes = [
        ("in_dist_1e-1_to_1e3", "In-Dist\n1e-1..1e3"),
        ("extrap_1e3_to_1e6", "Extrap\n1e3..1e6"),
        ("spike_3pct_25x", "Spike\n3% 25x"),
        ("spike_5pct_100x", "Spike\n5% 100x"),
        ("spike_10pct_1000x", "Spike\n10% 1000x"),
    ]
    rx = np.arange(len(regimes))
    for mname in key_models:
        row = next((r for r in part3 if r["model"] == mname), None)
        if row:
            ys = [row[rk] for rk, _ in regimes]
            ls = "--" if mname.startswith("Std") else "-"
            lw = 2.6 if "Robust" in mname else 1.8
            ax.plot(rx, ys, marker="o", ls=ls, lw=lw, color=colors.get(mname, None), label=mname)
    ax.set_yscale("log")
    ax.set_xticks(rx)
    ax.set_xticklabels([rl for _, rl in regimes], fontsize=8.5)
    ax.set_ylabel("rel-RMSE (Log, Lower = Better)")
    ax.set_title("Performance Across Extreme Scale & Spike Stress")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel C: Counter-Test "Spike-is-Signal" Rare-Event Accuracy (In-Dist & 1e6 Extrap)
    ax = axes[2]
    p4_map = {r["model"]: r for r in part4}
    m_order = [m for m in key_models if m in p4_map]
    y_pos = np.arange(len(m_order))
    val_accs = [p4_map[m]["val_acc_1e-1_to_1e3"] * 100 for m in m_order]
    ood_accs = [p4_map[m]["ood_acc_1e3_to_1e6"] * 100 for m in m_order]
    ax.barh(y_pos - 0.18, val_accs, height=0.34, label="In-Dist (1e-1..1e3)", color="#4c78a8")
    ax.barh(y_pos + 0.18, ood_accs, height=0.34, label="Extrap (1e3..1e6)", color="#54a24b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_order, fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Rare-Event Detection Accuracy (%)")
    ax.set_title("Counter-Test: When the Spike IS the Signal!")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig1_path = out_dir / "fig1_multiscale_vs_spike_pareto.png"
    plt.savefig(fig1_path)
    plt.close(fig)

    # Figure 2: Ultra-Deep 512-Layer Gradient Isometry + Reversible VRAM + Activation Kurtosis under 100x Spikes
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), dpi=150)
    fig.suptitle(
        "Deep Propagation Diagnostics: 512-Layer Gradient Isometry, Reversible O(1) VRAM & Activation Spike Containment",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: 1st/Last Gradient Ratio vs Depth (16..512) at Scale 1e4 + 5% 100x Spikes
    ax = axes[0]
    p2_models = [
        "DSC_RobustDualSplit_RevO1",
        "DSC_scale_eq_odd_RevO1",
        "DSC_dual_scale_gate_RevO1",
        "DSC_asinh_RevO1",
        "StdMLP_LayerNorm",
        "StdMLP_RMSNorm",
        "StdMLP_NoNorm",
    ]
    for mname in p2_models:
        pts = [(r["depth"], r.get("first_to_last_grad_ratio", np.nan)) for r in part2 if r["model"] == mname and r["status"] in ("PASS", "GRAD_VANISH")]
        if pts:
            ds, gs = zip(*pts)
            gs_plot = [max(g, 1e-12) if math.isfinite(g) else np.nan for g in gs]
            ls = "--" if mname.startswith("Std") else "-"
            ax.plot(ds, gs_plot, marker="o", ls=ls, lw=2.0, label=mname)
    ax.axhline(1.0, color="black", ls=":", lw=1.2, label="Ideal Isometry = 1.0")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Network Depth L (Zero Norm for DSC)")
    ax.set_ylabel("grad_norm(Layer 1) / grad_norm(Layer L)")
    ax.set_title("Gradient Flow Under 1e4 Scale + 5% 100x Spikes")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.2, loc="best")

    # Panel B: Peak VRAM vs Depth (Standard vs Reversible O(1) Memory)
    ax = axes[1]
    for mname in ["DSC_RobustDualSplit_RevO1", "DSC_RobustDualSplit_StdAG", "StdMLP_LayerNorm", "StdMLP_RMSNorm"]:
        pts = [(r["depth"], r.get("peak_vram_mb", np.nan)) for r in part2 if r["model"] == mname and "peak_vram_mb" in r]
        if pts:
            ds, vs = zip(*pts)
            ax.plot(ds, vs, "s-", lw=2.2, label=mname)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Network Depth L")
    ax.set_ylabel("Peak CUDA VRAM (MiB) on GTX 1080 Ti")
    ax.set_title("O(1) Reversible Backprop VRAM Scaling (up to L=512)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Layer-by-Layer Activation Kurtosis under 5% 100x Spike Probe
    ax = axes[2]
    for mname in ["StdMLP_LayerNorm", "DSC_scale_eq_odd", "DSC_asinh", "DSC_RobustRevAsinh", "DSC_RobustDualSplit_ScaleEq"]:
        if mname in audits:
            lyrs = audits[mname]["act_spike100x_layers"]
            kurts = [r["kurt"] for r in lyrs if r["kurt"] is not None and math.isfinite(r["kurt"])]
            ax.plot(np.arange(len(kurts)), kurts, "o-", lw=2.0, label=mname)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Activation Excess Kurtosis")
    ax.set_title("Internal Spike Containment (Excess Kurtosis @ 5% 100x Spikes)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig2_path = out_dir / "fig2_ultradeep_vram_and_spike_containment.png"
    plt.savefig(fig2_path)
    plt.close(fig)
    print(f"\nSaved study figures -> {fig1_path} & {fig2_path}")


def main():
    parser = argparse.ArgumentParser(description="Extreme-value multi-scale + spike deep-dive study.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default="results/extreme_multiscale_spike_study")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = run_part1_first_principles(args.device)
    p2 = run_part2_ultradeep_sweep(args.device)
    p3, audits = run_part3_multiscale_spike_arena(args.epochs, args.device, out_dir)
    p4 = run_part4_spike_is_signal(max(20, args.epochs - 5), args.device)
    plot_study_figures(p1, p2, p3, p4, audits, out_dir)

    summary = {
        "config": vars(args),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        },
        "part1_first_principles": p1,
        "part2_ultradeep_sweep": p2,
        "part3_multiscale_spike_arena": p3,
        "part4_spike_is_signal": p4,
        "audits": audits,
    }
    json_path = out_dir / "study_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved full study JSON -> {json_path}")


if __name__ == "__main__":
    main()
