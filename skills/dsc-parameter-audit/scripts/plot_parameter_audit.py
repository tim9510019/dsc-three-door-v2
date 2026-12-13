#!/usr/bin/env python3
"""Render multi-panel parameter spectral, geometric, and gradient diagnostic plots
from audit_parameters.py JSON output(s).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Plot parameter & spectral audit.")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--compare", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    d1 = json.loads(Path(args.input).read_text(encoding="utf-8"))
    d2 = json.loads(Path(args.compare).read_text(encoding="utf-8")) if args.compare else None

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
    title = f"Parameter & Spectral Audit: {d1['label']}" + (f" vs {d2['label']}" if d2 else "")
    fig.suptitle(title, fontsize=13, fontweight="bold")

    m1 = d1["matrices"]
    x1 = np.arange(len(m1))

    # Panel 1: Spectral Norm & Stable Rank across layers
    ax = axes[0, 0]
    ax.plot(x1, [m["sv_max"] for m in m1], "o-", label=f"{d1['label']} sv_max", lw=2)
    if d2:
        m2 = d2["matrices"]
        x2 = np.arange(len(m2))
        ax.plot(x2, [m["sv_max"] for m in m2], "^-", label=f"{d2['label']} sv_max", lw=2)
    ax.set_title("Top Singular Value (Spectral Norm) per Weight Matrix")
    ax.set_xlabel("Matrix Index")
    ax.set_ylabel("sigma_max")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Stable Rank & Condition Number
    ax = axes[0, 1]
    ax.plot(x1, [m["stable_rank"] for m in m1], "o-", label=f"{d1['label']} stable_rank", lw=2)
    if d2:
        ax.plot(x2, [m["stable_rank"] for m in m2], "^-", label=f"{d2['label']} stable_rank", lw=2)
    ax.set_title("Weight Stable Rank (||W||_F^2 / ||W||_2^2)")
    ax.set_xlabel("Matrix Index")
    ax.set_ylabel("Stable Rank")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Sampled Singular Value Decay Curves (Early / Mid / Late)
    ax = axes[1, 0]
    if m1:
        picks = sorted(set([0, len(m1) // 2, len(m1) - 1]))
        for idx in picks:
            svs = m1[idx]["top_sv_sample"]
            ax.plot(np.arange(1, len(svs) + 1), svs, lw=1.8, label=f"{d1['label']} #{idx}")
    if d2 and d2["matrices"]:
        mid2 = len(d2["matrices"]) // 2
        svs2 = d2["matrices"][mid2]["top_sv_sample"]
        ax.plot(np.arange(1, len(svs2) + 1), svs2, "--", lw=2, label=f"{d2['label']} #{mid2}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Singular Value Spectrum Decay (Log-Log)")
    ax.set_xlabel("Rank Index")
    ax.set_ylabel("Singular Value")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Gradient-to-Weight Ratio OR J-Involution / Boost Profile
    ax = axes[1, 1]
    has_grad1 = any("grad_to_weight_ratio" in m for m in m1)
    if has_grad1:
        ax.plot(x1, [m.get("grad_to_weight_ratio", np.nan) for m in m1], "o-", label=f"{d1['label']} ||g||/||w||", lw=2)
        if d2 and any("grad_to_weight_ratio" in m for m in d2["matrices"]):
            ax.plot(x2, [m.get("grad_to_weight_ratio", np.nan) for m in d2["matrices"]], "^-", label=f"{d2['label']} ||g||/||w||", lw=2)
        ax.set_yscale("log")
        ax.set_title("Gradient-to-Weight Ratio Across Layers")
        ax.set_xlabel("Matrix Index")
        ax.set_ylabel("||grad||_F / ||W||_F")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    elif d1["boost_modules"]:
        b = d1["boost_modules"]
        ax.bar(np.arange(len(b)), [x["theta_abs_max"] for x in b], alpha=0.8, label="max |theta|")
        ax.set_title("Hyperbolic Boost Angle |theta| per Block")
        ax.set_xlabel("Block Index")
        ax.set_ylabel("|theta|")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        j_vals = [(i, m["j_visible_to_dark_ratio"]) for i, m in enumerate(m1) if m["j_visible_to_dark_ratio"] is not None]
        if j_vals:
            ax.plot([i for i, _ in j_vals], [v for _, v in j_vals], "o-", lw=2, label="||M+||/||M-||")
            ax.axhline(1.0, color="gray", ls="--")
            ax.set_title("J-Involution Visible / Dark Weight Norm Ratio")
            ax.set_xlabel("Matrix Index")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved parameter audit figure -> {out_path}")


if __name__ == "__main__":
    main()
