#!/usr/bin/env python3
"""Render multi-panel publication-quality activation diagnostic plots from
collect_activation_stats.py JSON output.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _safe_series(layers, key):
    return [r.get(key, np.nan) for r in layers]


def main():
    parser = argparse.ArgumentParser(description="Plot activation telemetry diagnostics.")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    prim = data["primary"]
    comp = data.get("comparison")

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), dpi=140)
    fig.suptitle(
        f"Activation Telemetry: {prim['label']}"
        + (f" vs {comp['label']}" if comp else "")
        + f" (input_scale={data['config'].get('input_scale', 1.0):.1e})",
        fontsize=13,
        fontweight="bold",
    )

    p_layers = prim["layers"]
    px = np.arange(len(p_layers))

    # Panel 1: Dynamic Range (abs_max & std)
    ax = axes[0, 0]
    ax.plot(px, _safe_series(p_layers, "abs_max"), "o-", label=f"{prim['label']} max", lw=2)
    ax.plot(px, _safe_series(p_layers, "std"), "s--", label=f"{prim['label']} std", alpha=0.8)
    if comp:
        cx = np.arange(len(comp["layers"]))
        ax.plot(cx, _safe_series(comp["layers"], "abs_max"), "^-", label=f"{comp['label']} max", lw=2)
        ax.plot(cx, _safe_series(comp["layers"], "std"), "v--", label=f"{comp['label']} std", alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("Dynamic Range Across Depth (Log)")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Magnitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Excess Kurtosis
    ax = axes[0, 1]
    ax.plot(px, _safe_series(p_layers, "excess_kurtosis"), "o-", label=prim["label"], lw=2)
    if comp:
        cx = np.arange(len(comp["layers"]))
        ax.plot(cx, _safe_series(comp["layers"], "excess_kurtosis"), "^-", label=comp["label"], lw=2)
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_title("Excess Kurtosis (Heavy-Tail Detector)")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Excess Kurtosis")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Normalized Effective Rank
    ax = axes[0, 2]
    ax.plot(px, _safe_series(p_layers, "normalized_effective_rank"), "o-", label=prim["label"], lw=2)
    if comp:
        cx = np.arange(len(comp["layers"]))
        ax.plot(cx, _safe_series(comp["layers"], "normalized_effective_rank"), "^-", label=comp["label"], lw=2)
    ax.set_ylim(0, 1.05)
    ax.set_title("Normalized Effective Rank (Rank Collapse Check)")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("EffRank / min(N, D)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Dual-Sector Krein Energies (if available) else Outlier Ratio
    ax = axes[1, 0]
    ds_layers = [(i, r["dual_sector"]) for i, r in enumerate(p_layers) if "dual_sector" in r]
    if ds_layers:
        idx_ds = [i for i, _ in ds_layers]
        ep = [d["E_plus"] for _, d in ds_layers]
        em = [d["E_minus"] for _, d in ds_layers]
        cos_s = [d["sector_cosine_sim"] for _, d in ds_layers]
        ax.plot(idx_ds, ep, "o-", label="E+ (Visible)", lw=2)
        ax.plot(idx_ds, em, "s--", label="E- (Dark Dual)", lw=2)
        ax.set_yscale("log")
        ax.set_title("Dual-Sector Energies & Light-Cone Alignment")
        ax.set_xlabel("Layer Index")
        ax.set_ylabel("Mean Sector Energy")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(idx_ds, cos_s, "r:", label="cos(P, C)", lw=1.8)
        ax2.set_ylim(-1.05, 1.05)
        ax2.set_ylabel("cos(P, C)", color="r")
        ax.legend(loc="upper left", fontsize=8)
    else:
        ax.plot(px, _safe_series(p_layers, "outlier_ratio_5sigma"), "o-", label=prim["label"])
        ax.set_title("5-Sigma Outlier Ratio")
        ax.set_xlabel("Layer Index")
        ax.grid(True, alpha=0.3)

    # Panel 5: Signed-Log1p Activation Histogram (Early / Mid / Late of Primary)
    ax = axes[1, 1]
    pick_indices = sorted(set([0, len(p_layers) // 2, len(p_layers) - 1]))
    for idx in pick_indices:
        h = p_layers[idx].get("signed_log1p_hist")
        if h:
            edges = np.array(h["edges"])
            centers = 0.5 * (edges[:-1] + edges[1:])
            counts = np.array(h["counts"], dtype=float)
            counts /= max(counts.sum(), 1.0)
            ax.plot(centers, counts, lw=1.8, label=f"L{idx}: {p_layers[idx]['layer'][:14]}")
    ax.set_title(f"Signed log(1+|x|) Activation Density ({prim['label']})")
    ax.set_xlabel("sign(x) * log(1 + |x|)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 6: Self-CKA or Cross-CKA Heatmap
    ax = axes[1, 2]
    if "cross_cka" in data:
        mat = np.array(data["cross_cka"]["matrix"], dtype=float)
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="magma", aspect="auto")
        ax.set_title(f"Cross-CKA ({prim['label']} vs {comp['label']})")
        ax.set_xlabel(f"{comp['label']} Layer")
        ax.set_ylabel(f"{prim['label']} Layer")
    else:
        mat = np.array(prim["self_cka"]["matrix"], dtype=float)
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_title(f"Self-CKA Matrix ({prim['label']})")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Layer")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved activation report figure -> {out_path}")


if __name__ == "__main__":
    main()
