#!/usr/bin/env python3
"""Direction 2 Deep-Dive: Replacing CNN on REAL CIFAR-10 (50K train / 10K test).

Compares parameter-matched Normalization-Free DualDoorConvNet architectures
against StandardResNet (BatchNorm, GroupNorm, NoNorm) across:
  1) Clean CIFAR-10 Test Accuracy (10,000 images)
  2) Extreme Exposure / Brightness OOD Shifts (0.05x, 50x, 500x)
  3) Extreme Sensor Hot-Pixel Spike OOD (3% +-25x, 5% +-100x)
  4) Combined Exposure + Hot-Pixel OOD (50x brightness + 3% +-25x spikes)
  5) Peak CUDA VRAM (incl. O(1) Reversible Backprop), Throughput, Activation Telemetry & Parameter Audit!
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
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

SKILLS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILLS_ROOT / "dsc-arch-design" / "scripts"))
sys.path.insert(0, str(SKILLS_ROOT / "dsc-activation-telemetry" / "scripts"))
sys.path.insert(0, str(SKILLS_ROOT / "dsc-parameter-audit" / "scripts"))

from dsc_modules import DualDoorConvNet, StandardResNetCNN, count_parameters  # noqa: E402
from collect_activation_stats import collect_for_model  # noqa: E402
from audit_parameters import audit_model_parameters  # noqa: E402


def load_cifar10_tensors(data_root: str = "/mnt/e/antiPlay/special/data/cifar10_cache"):
    """Preload full 50K train / 10K test CIFAR-10 directly into contiguous RAM tensors
    (~720 MB of 109 GB RAM) to eliminate PIL/DataLoader bottlenecks on GTX 1080 Ti.
    Raw [0, 1] pixel scale is preserved so exposure multiplier lambda*X is exact.
    """
    tr_ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True)
    te_ds = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True)
    x_tr = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    y_tr = torch.tensor(tr_ds.targets, dtype=torch.long)
    x_te = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    y_te = torch.tensor(te_ds.targets, dtype=torch.long)
    return (x_tr, y_tr), (x_te, y_te)


def gpu_cifar_augment(x: torch.Tensor) -> torch.Tensor:
    """Fast vectorized GPU RandomCrop(32, padding=4) + RandomHorizontalFlip."""
    B, C, H, W = x.shape
    # Random horizontal flip per image
    flip_mask = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)
    # Pad by 4 and apply per-batch fast crop (or 4-split crop for rich diversity)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    chunks = torch.chunk(xp, 4, dim=0)
    out = []
    for ch in chunks:
        dy = int(torch.randint(0, 9, (1,)).item())
        dx = int(torch.randint(0, 9, (1,)).item())
        out.append(ch[:, :, dy:dy + H, dx:dx + W])
    return torch.cat(out, dim=0)


def eval_cifar_suite(model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor, device: str) -> Dict[str, float]:
    model.eval()
    regimes = [
        ("clean_1x", 1.0, 0.0, 0.0),
        ("exp_0.05x", 0.05, 0.0, 0.0),
        ("exp_50x", 50.0, 0.0, 0.0),
        ("exp_500x", 500.0, 0.0, 0.0),
        ("hotpix_3pct_25x", 1.0, 0.03, 25.0),
        ("hotpix_5pct_100x", 1.0, 0.05, 100.0),
        ("combo_50x_hotpix25x", 50.0, 0.03, 25.0),
    ]
    out_accs = {}
    N = x_te.shape[0]
    bs = 512
    with torch.no_grad():
        for rname, scale, sp_prob, sp_mult in regimes:
            gen = torch.Generator(device=device).manual_seed(2026)
            ok, tot = 0, 0
            bad = False
            for start in range(0, N, bs):
                bx = x_te[start:start + bs].to(device, non_blocking=True)
                by = y_te[start:start + bs].to(device, non_blocking=True)
                x_in = bx * scale
                if sp_prob > 0.0:
                    mask = torch.rand(x_in.shape, generator=gen, device=device) < sp_prob
                    signs = torch.where(torch.rand(x_in.shape, generator=gen, device=device) < 0.5, 1.0, -1.0)
                    x_in = torch.where(mask, signs * (scale * sp_mult), x_in)
                logits = model(x_in)
                if not torch.isfinite(logits).all():
                    bad = True
                    break
                ok += (logits.argmax(dim=-1) == by).sum().item()
                tot += bx.shape[0]
            out_accs[rname] = float("nan") if bad else ok / max(tot, 1)
    return out_accs


def main():
    parser = argparse.ArgumentParser(description="Direction 2: Real CIFAR-10 CNN Replacement Benchmark.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default="/mnt/e/antiPlay/special/results/dir2_cifar10_cnn")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (x_tr, y_tr), (x_te, y_te) = load_cifar10_tensors()
    n_train = x_tr.shape[0]
    steps_per_ep = n_train // args.batch_size

    # Parameter-matched (~650K-850K params) real CIFAR-10 models!
    model_specs = [
        (
            "StdResNet_BatchNorm",
            lambda: StandardResNetCNN(3, 10, base_channels=32, stage_depths=(2, 2, 2), norm="batchnorm", activation="relu"),
            3e-3,
        ),
        (
            "StdResNet_GroupNorm",
            lambda: StandardResNetCNN(3, 10, base_channels=32, stage_depths=(2, 2, 2), norm="groupnorm", activation="relu"),
            3e-3,
        ),
        (
            "StdResNet_NoNorm",
            lambda: StandardResNetCNN(3, 10, base_channels=32, stage_depths=(2, 2, 2), norm="none", activation="relu"),
            1.5e-3,
        ),
        (
            "DSC_Conv_Standard",
            lambda: DualDoorConvNet(
                3, 10, base_channels=24, stage_depths=(2, 2, 2),
                activation="scale_eq_odd", stem_mode="standard", coupler_type="conv2",
                homogeneous_mode=False, max_stage_channels=192, use_boost=True
            ),
            2.5e-3,
        ),
        (
            "DSC_Conv_HomogDualSplit",
            lambda: DualDoorConvNet(
                3, 10, base_channels=24, stage_depths=(2, 2, 2),
                activation="fast_robust_tanh_spatial", stem_mode="dual_split", coupler_type="conv2",
                homogeneous_mode=True, scale_mode="fast_soft_median", init_kappa=4.8,
                max_stage_channels=192, use_boost=True, reversible_backprop=False
            ),
            2.5e-3,
        ),
        (
            "DSC_Conv_HomogRevO1",
            lambda: DualDoorConvNet(
                3, 10, base_channels=24, stage_depths=(2, 2, 2),
                activation="fast_robust_tanh_spatial", stem_mode="dual_split", coupler_type="conv2",
                homogeneous_mode=True, scale_mode="fast_soft_median", init_kappa=4.8,
                max_stage_channels=192, use_boost=True, reversible_backprop=True
            ),
            2.5e-3,
        ),
    ]

    print(f"=== Direction 2: REAL CIFAR-10 (50K/10K, RAM-Preloaded) CNN Showdown (epochs={args.epochs}) ===", flush=True)
    results = []
    audits = {}

    probe_x = x_te[:64].to(args.device)
    gen_p = torch.Generator(device=args.device).manual_seed(77)
    pmask = torch.rand(probe_x.shape, generator=gen_p, device=args.device) < 0.05
    psign = torch.where(torch.rand(probe_x.shape, generator=gen_p, device=args.device) < 0.5, 1.0, -1.0)
    probe_spike = torch.where(pmask, psign * 100.0, probe_x)

    for name, ctor, max_lr in model_specs:
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42)
        model = ctor().to(args.device)
        params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=max_lr, epochs=args.epochs, steps_per_epoch=steps_per_ep, pct_start=0.15
        )

        history = []
        diverged = False
        t0 = time.perf_counter()
        n_imgs = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_train)
            loss_sum, nb = 0.0, 0
            for s in range(0, steps_per_ep * args.batch_size, args.batch_size):
                idx = perm[s:s + args.batch_size]
                bx = gpu_cifar_augment(x_tr[idx].to(args.device, non_blocking=True))
                by = y_tr[idx].to(args.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = F.cross_entropy(logits, by)
                if hasattr(model, "stem") and hasattr(model.stem, "gamma_dark"):
                    loss = loss + 0.01 * model.stem.gamma_dark.abs()
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                loss_sum += loss.item()
                nb += 1
                n_imgs += bx.shape[0]
            if diverged:
                break
            if ep in (1, 5, 10, 15, args.epochs):
                model.eval()
                ok, tot = 0, 0
                with torch.no_grad():
                    for st in range(0, x_te.shape[0], 512):
                        bx = x_te[st:st + 512].to(args.device, non_blocking=True)
                        by = y_te[st:st + 512].to(args.device, non_blocking=True)
                        ok += (model(bx).argmax(dim=-1) == by).sum().item()
                        tot += bx.shape[0]
                history.append({"epoch": ep, "train_loss": loss_sum / max(nb, 1), "val_acc": ok / max(tot, 1)})

        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if args.device.startswith("cuda") else 0.0

        accs = {k: float("nan") for k in ["clean_1x", "exp_0.05x", "exp_50x", "exp_500x", "hotpix_3pct_25x", "hotpix_5pct_100x", "combo_50x_hotpix25x"]}
        if not diverged:
            accs = eval_cifar_suite(model, x_te, y_te, args.device)
            if name in ("StdResNet_BatchNorm", "StdResNet_GroupNorm", "DSC_Conv_HomogDualSplit"):
                act_s, _ = collect_for_model(model, probe_spike, f"{name}_hotpix100x")
                par = audit_model_parameters(model, label=name)
                audits[name] = {
                    "act_hotpix_layers": [
                        {
                            "layer": r["layer"],
                            "abs_max": r.get("abs_max"),
                            "kurt": r.get("excess_kurtosis"),
                            "eff_rank": r.get("normalized_effective_rank"),
                            "dual_sector": r.get("dual_sector"),
                        }
                        for r in act_s["layers"]
                    ],
                    "param_summary": par["summary"],
                }
                (out_dir / f"param_{name}.json").write_text(json.dumps(par, indent=2), encoding="utf-8")

        gamma_d = float(model.stem.gamma_dark.detach().item()) if hasattr(model, "stem") and hasattr(model.stem, "gamma_dark") else None
        row = {
            "model": name,
            "params": params,
            "diverged": diverged,
            "peak_vram_mb": round(peak_mb, 1),
            "train_time_s": round(dt, 1),
            "throughput_img_s": round(n_imgs / max(dt, 1e-6), 1),
            "learned_gamma_dark": gamma_d,
            "history": history,
            **accs,
        }
        results.append(row)
        print(
            f"  {name:24s} | P={params:7,d} | Clean={accs['clean_1x']*100:5.2f}% | "
            f"0.05x={accs['exp_0.05x']*100:5.2f}% | 500x={accs['exp_500x']*100:5.2f}% | "
            f"HP25x={accs['hotpix_3pct_25x']*100:5.2f}% | HP100x={accs['hotpix_5pct_100x']*100:5.2f}% | "
            f"Combo={accs['combo_50x_hotpix25x']*100:5.2f}% | VRAM={peak_mb:5.0f}MB | {row['throughput_img_s']:5.0f} img/s",
            flush=True,
        )
        del model

    # Plot Direction 2 Figure
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), dpi=150)
    fig.suptitle("Direction 2: REAL CIFAR-10 (50K/10K) — Zero-BatchNorm 1-Homogeneous DualDoorConvNet vs ResNet", fontsize=13, fontweight="bold")

    # Panel 1: Accuracy across all 7 Clean + Extreme OOD Vision Regimes
    ax = axes[0]
    reg_keys = [
        ("clean_1x", "Clean\n1x"),
        ("exp_0.05x", "Dark\n0.05x"),
        ("exp_50x", "Bright\n50x"),
        ("exp_500x", "Bright\n500x"),
        ("hotpix_3pct_25x", "HotPix\n3% 25x"),
        ("hotpix_5pct_100x", "HotPix\n5% 100x"),
        ("combo_50x_hotpix25x", "Combo\n50x+HP"),
    ]
    rx = np.arange(len(reg_keys))
    for r in results:
        if r["diverged"]:
            continue
        ys = [r[k] * 100 for k, _ in reg_keys]
        ls = "--" if r["model"].startswith("Std") else "-"
        lw = 2.6 if "Homog" in r["model"] else 1.8
        ax.plot(rx, ys, marker="o", ls=ls, lw=lw, label=f"{r['model']} ({r['params']//1000}K)")
    ax.set_xticks(rx)
    ax.set_xticklabels([l for _, l in reg_keys], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("CIFAR-10 Test Accuracy (%)")
    ax.set_title("Clean vs Exposure & Sensor-Spike OOD Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel 2: Peak VRAM vs Throughput Trade-off
    ax = axes[1]
    for r in results:
        if r["diverged"]:
            continue
        marker = "*" if "Homog" in r["model"] else ("s" if r["model"].startswith("Std") else "o")
        ax.scatter(r["peak_vram_mb"], r["clean_1x"] * 100, s=140 if marker == "*" else 90, marker=marker, label=r["model"])
    ax.set_xlabel("Peak CUDA VRAM on GTX 1080 Ti (MiB, Lower=Better)")
    ax.set_ylabel("Clean CIFAR-10 Accuracy (%)")
    ax.set_title("VRAM Efficiency (incl. O(1) Reversible Backprop)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 3: Activation Kurtosis under 5% 100x Hot-Pixel Spikes
    ax = axes[2]
    for mname, aud in audits.items():
        ks = [l["kurt"] for l in aud["act_hotpix_layers"] if l["kurt"] is not None and math.isfinite(l["kurt"])]
        ax.plot(np.arange(len(ks)), ks, marker="o", lw=2.0, label=mname)
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Activation Excess Kurtosis (symlog)")
    ax.set_title("Internal Hot-Pixel Spike Shockwave Containment")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig_dir2_cifar10_showdown.png")
    plt.close(fig)

    (out_dir / "dir2_cifar10_results.json").write_text(
        json.dumps({"config": vars(args), "results": results, "audits": audits}, indent=2), encoding="utf-8"
    )
    print(f"\nSaved Direction 2 CIFAR-10 results & figure -> {out_dir}")


if __name__ == "__main__":
    main()
