#!/usr/bin/env python3
"""Direction 1 Deep-Dive: Optimizing Scale-Preserving Robust Gate & Speed.

Systematically tests:
  1) Scale estimator speed & breakdown accuracy: median vs log_geom vs fast_soft_median (sort-free O(d) GPU)
  2) Threshold init_kappa (3.5 vs 4.5 vs 5.0) + L1 dark-gate sparsity regularization (0.0 vs 0.01 vs 0.03)
  3) Sparse-periodic in-door placement (robust_every_k = 0 vs 1 vs 4) for speed + accuracy Pareto
  4) Verified across ALL 5 Multi-Scale / Extreme Extrap / 1000x Spike regimes + Spike-is-Signal counter-test!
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SKILLS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILLS_ROOT / "dsc-arch-design" / "scripts"))
sys.path.insert(0, str(SKILLS_ROOT / "dsc-benchmark-suite" / "scripts"))

from dsc_modules import DualSectorMLP, ScalePreservingRobustGate, StandardMLP, count_parameters  # noqa: E402
from run_extreme_multiscale_spike_study import (  # noqa: E402
    eval_rel_rmse,
    make_multiscale_arena,
    make_spike_is_signal_arena,
)


def bench_scale_estimators(device: str) -> List[Dict]:
    print("=== 1A. Scale Estimator Micro-Benchmark (Speed, 1-Homogeneity & 10% 1000x Spike Drift) ===")
    torch.manual_seed(42)
    x = torch.randn(512, 128, device=device) * 10.0
    x_spk = x.clone()
    mask = torch.rand_like(x) < 0.10
    x_spk = torch.where(mask, torch.sign(torch.randn_like(x)) * 10000.0, x)

    rows = []
    for sm in ["median", "log_geom", "fast_soft_median"]:
        gate = ScalePreservingRobustGate(mode="soft_tanh", init_kappa=4.8, scale_mode=sm).to(device).eval()
        # Accuracy check in FP64 on CPU for precision
        g64 = ScalePreservingRobustGate(mode="soft_tanh", init_kappa=4.8, scale_mode=sm).double().eval()
        x64 = x[:64].cpu().double()
        xs64 = x_spk[:64].cpu().double()
        with torch.no_grad():
            s_clean = g64.robust_scale(x64)
            s_spk = g64.robust_scale(xs64)
            scale_inflation = (s_spk / s_clean).mean().item()
            y1 = g64(x64)
            y1e5 = g64(x64 * 1e5)
            homog_err = (y1e5 - 1e5 * y1).norm().item() / (1e5 * y1.norm().item())

        # GPU latency micro-bench (200 iters)
        with torch.no_grad():
            for _ in range(10):
                _ = gate(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                _ = gate(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / 200 * 1e6

        row = {
            "scale_mode": sm,
            "gpu_latency_us": round(us, 2),
            "homog_err_1e5x": homog_err,
            "scale_inflation_at_10pct_1000x_spike": round(scale_inflation, 4),
        }
        rows.append(row)
        print(
            f"  {sm:18s} | GPU={us:6.1f} us | 1-homog_err={homog_err:.2e} | "
            f"scale_inflation@10%_1000x={scale_inflation:.3f}x"
        )
    return rows


def run_ablation(epochs: int, device: str, out_dir: Path) -> Dict:
    est_rows = bench_scale_estimators(device)
    train_set, eval_sets = make_multiscale_arena()
    tr_loader = DataLoader(TensorDataset(*train_set), batch_size=128, shuffle=True)
    sig_tr, sig_va, sig_ood = make_spike_is_signal_arena()
    sig_loader = DataLoader(TensorDataset(*sig_tr), batch_size=128, shuffle=True)

    configs = [
        # Baselines & previous v1 reference
        ("StdMLP_LayerNorm", lambda: StandardMLP(32, 8, hidden_dim=128, depth=5, norm="layernorm", residual=True), 0.0),
        ("v1_Med_k3.5_NoL1", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="median", init_kappa=3.5), 0.0),
        ("v1_InDoor_Med_k3.5", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="robust_soft_tanh", stem_mode="dual_split", scale_mode="median", init_kappa=3.5), 0.0),
        # v2 Optimizations: Fast Sort-Free Scale + Higher Kappa + L1 Dark Sparsity + Periodic In-Door
        ("v2_FastMed_k4.5_NoL1", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=4.5), 0.0),
        ("v2_FastMed_k4.8_L1e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=4.8), 0.01),
        ("v2_FastMed_k5.0_L3e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=5.0), 0.03),
        ("v2_LogGeom_k4.8_L1e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="log_geom", init_kappa=4.8), 0.01),
        ("v2_FastMed_Every4_k4.8_L1e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=4.8, robust_every_k=4), 0.01),
        ("v2_FastMed_AllDoor_k4.8_L1e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="robust_soft_tanh", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=4.8), 0.01),
        ("v2_FastMed_Every4_k5.0_L3e-2", lambda: DualSectorMLP(32, 8, hidden_dim=128, depth=8, activation="scale_eq_odd", stem_mode="dual_split", scale_mode="fast_soft_median", init_kappa=5.0, robust_every_k=4), 0.03),
    ]

    print(f"\n=== 1B. Direction 1 Optimization Sweep (epochs={epochs}, device={device}) ===")
    rows = []
    for name, ctor, l1_coef in configs:
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        torch.manual_seed(42)
        model = ctor().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        t0 = time.perf_counter()
        n_samp = 0
        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(bx)
                loss = ((pred - by).pow(2).sum(dim=-1) / (by.pow(2).sum(dim=-1) + 1e-6)).mean()
                if l1_coef > 0.0 and hasattr(model, "dark_gate_l1"):
                    loss = loss + l1_coef * model.dark_gate_l1()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                n_samp += bx.shape[0]
            sched.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        mets = {k: eval_rel_rmse(model, v, device) for k, v in eval_sets.items()}
        kappa_val = float(model.stem.core_gate.kappa.detach().item()) if hasattr(model, "stem") and hasattr(model.stem, "core_gate") else None
        gamma_clean = float(model.stem.gamma_dark.detach().item()) if hasattr(model, "stem") and hasattr(model.stem, "gamma_dark") else None

        # Counter-test: Verify L1 dark sparsity STILL allows opening dark sector when spike IS signal!
        torch.manual_seed(99)
        m_sig = ctor().to(device)
        opt_s = torch.optim.AdamW(m_sig.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=20)
        for _ in range(20):
            m_sig.train()
            for bx, by in sig_loader:
                bx, by = bx.to(device), by.to(device)
                opt_s.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m_sig(bx), by)
                if l1_coef > 0.0 and hasattr(m_sig, "dark_gate_l1"):
                    loss = loss + l1_coef * m_sig.dark_gate_l1()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_sig.parameters(), 2.0)
                opt_s.step()
            sched_s.step()

        m_sig.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bx, by in DataLoader(TensorDataset(*sig_ood), batch_size=256):
                bx, by = bx.to(device), by.to(device)
                ok += (m_sig(bx).argmax(dim=-1) == by).sum().item()
                tot += bx.shape[0]
        sig_acc = ok / max(tot, 1)
        gamma_sig = float(m_sig.stem.gamma_dark.detach().item()) if hasattr(m_sig, "stem") and hasattr(m_sig.stem, "gamma_dark") else None

        row = {
            "model": name,
            "params": count_parameters(model),
            "l1_dark": l1_coef,
            "throughput_samp_s": round(n_samp / max(dt, 1e-6), 1),
            "learned_kappa": kappa_val,
            "gamma_clean": gamma_clean,
            "gamma_signal": gamma_sig,
            "spike_is_signal_extrap1e6_acc": sig_acc,
            **mets,
        }
        rows.append(row)
        print(
            f"  {name:30s} | InD={mets['in_dist_1e-1_to_1e3']:.4f} | Ext1e6={mets['extrap_1e3_to_1e6']:.4f} | "
            f"Spk25x={mets['spike_3pct_25x']:.4f} | Spk100x={mets['spike_5pct_100x']:.4f} | "
            f"Spk1000x={mets['spike_10pct_1000x']:.4f} | g_cln={gamma_clean if gamma_clean is not None else 0:+.3f} "
            f"g_sig={gamma_sig if gamma_sig is not None else 0:+.3f} (SigAcc={sig_acc:.3f}) | {row['throughput_samp_s']:6.0f} s/s"
        )

    # Plot Direction 1 comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), dpi=150)
    fig.suptitle("Direction 1: Optimizing Robust Gate (Sort-Free fast_soft_median + High Kappa + Sparse Dark Gate)", fontsize=13, fontweight="bold")

    # Panel 1: Throughput vs 1000x Spike Error Pareto (Bottom-Right is BEST!)
    ax = axes[0]
    for r in rows:
        is_v2 = r["model"].startswith("v2_")
        marker = "*" if is_v2 else ("s" if r["model"].startswith("Std") else "o")
        sz = 170 if is_v2 else 90
        ax.scatter(r["throughput_samp_s"], r["spike_10pct_1000x"], s=sz, marker=marker, label=r["model"])
    ax.set_yscale("log")
    ax.set_xlabel("Training Throughput on GTX 1080 Ti (samples/sec, Higher=Better)")
    ax.set_ylabel("Zero-Shot 10% 1000x Spike Error (rel-RMSE, Lower=Better)")
    ax.set_title("Speed vs 1000x Spike Robustness Frontier")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.2, loc="best")

    # Panel 2: Spike Degradation Curve (v1 vs v2 vs LayerNorm)
    ax = axes[1]
    picks = ["StdMLP_LayerNorm", "v1_Med_k3.5_NoL1", "v2_FastMed_k4.8_L1e-2", "v2_FastMed_Every4_k5.0_L3e-2", "v2_FastMed_AllDoor_k4.8_L1e-2"]
    regimes = [("in_dist_1e-1_to_1e3", "In-Dist"), ("extrap_1e3_to_1e6", "Extrap 1e6"), ("spike_3pct_25x", "Spk 25x"), ("spike_5pct_100x", "Spk 100x"), ("spike_10pct_1000x", "Spk 1000x")]
    rx = np.arange(len(regimes))
    for p in picks:
        r = next((x for x in rows if x["model"] == p), None)
        if r:
            ax.plot(rx, [r[k] for k, _ in regimes], marker="o", lw=2.2, ls="--" if p.startswith("Std") else "-", label=p)
    ax.set_yscale("log")
    ax.set_xticks(rx)
    ax.set_xticklabels([l for _, l in regimes])
    ax.set_ylabel("rel-RMSE (Log, Lower=Better)")
    ax.set_title("v1 vs v2 Across Extreme Scale & Spike Regimes")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Adaptive Dark Gate Opening (Clean Task vs Spike-is-Signal Task!)
    ax = axes[2]
    g_rows = [r for r in rows if r["gamma_clean"] is not None]
    y_pos = np.arange(len(g_rows))
    ax.barh(y_pos - 0.18, [abs(r["gamma_clean"]) for r in g_rows], height=0.34, label="|gamma_dark| on Clean Task (want ~0)", color="#1f77b4")
    ax.barh(y_pos + 0.18, [abs(r["gamma_signal"]) for r in g_rows], height=0.34, label="|gamma_dark| on Spike-is-Signal (opens!)", color="#2ca02c")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["model"] for r in g_rows], fontsize=7.5)
    ax.set_xlabel("|gamma_dark| Magnitude")
    ax.set_title("Self-Adaptive Dark Sector Gate (Quarantine vs Open)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = out_dir / "fig_dir1_gate_optimization.png"
    plt.savefig(fig_path)
    plt.close(fig)

    payload = {"estimator_bench": est_rows, "ablation_results": rows}
    (out_dir / "dir1_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Direction 1 results & figure -> {out_dir}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default="/mnt/e/antiPlay/special/results/dir1_robust_gate_opt")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ablation(args.epochs, args.device, out_dir)


if __name__ == "__main__":
    main()
