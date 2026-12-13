#!/usr/bin/env python3
"""End-to-end training & OOD evaluation benchmark comparing Dual-Sector / Dual-Door
models against traditional FC/MLP, CNN, and Transformer baselines on GTX 1080 Ti.

Supports 3 replacement arenas:
  1. fc_extreme : Multi-scale extreme-range (1e-1..1e4 + spikes) nonlinear regression
  2. cnn_vision : Structured vision classification (+100x contrast OOD test, or real CIFAR-10)
  3. seq_recall : Causal Associative Recall / Key-Value Retrieval sequence benchmark

Optionally triggers post-training activation telemetry & parameter spectral audit.
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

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
    DualDoorConvNet,
    DualDoorSeqNet,
    DualSectorMLP,
    StandardMLP,
    StandardResNetCNN,
    StandardTransformer,
    count_parameters,
)
from collect_activation_stats import collect_for_model  # noqa: E402
from audit_parameters import audit_model_parameters  # noqa: E402


# =============================================================================
# Datasets for the 3 Replacement Arenas
# =============================================================================

def make_fc_extreme_data(n_train: int = 4096, n_val: int = 1024, in_dim: int = 32, seed: int = 42):
    """Multi-scale nonlinear regression where BOTH magnitude (spanning 10^-1 to 10^3)
    and fine nonlinear cross-feature interaction matter!
    Also builds an OOD extreme-scale test set (10x higher amplitude + 3% outlier spikes).
    """
    gen = torch.Generator().manual_seed(seed)
    W_true = torch.randn(in_dim, 8, generator=gen) / math.sqrt(in_dim)
    V_true = torch.randn(in_dim, 8, generator=gen) / math.sqrt(in_dim)

    def _gen_split(n: int, scale_pow_max: float, spike_prob: float):
        # Per-sample log-uniform scale spanning multiple orders of magnitude
        log_scales = torch.empty(n, 1).uniform_(-1.0, scale_pow_max, generator=gen)
        scales = 10.0 ** log_scales
        x = torch.randn(n, in_dim, generator=gen) * scales
        # Clean target combines scale-equivariant signal + bounded angular modulation
        # Target magnitude scales with input scale (so LayerNorm destroying scale loses signal!)
        lin = x @ W_true
        ang = torch.sin((x / (scales + 1e-6)) @ V_true)
        y = lin + 0.5 * scales * ang
        if spike_prob > 0:
            # Corrupt 3% of input channels with extreme outlier spikes; target stays clean!
            mask = torch.rand(x.shape, generator=gen) < spike_prob
            x_noisy = torch.where(mask, x * 25.0, x)
            return x_noisy, y
        return x, y

    x_tr, y_tr = _gen_split(n_train, scale_pow_max=2.5, spike_prob=0.0)
    x_va, y_va = _gen_split(n_val, scale_pow_max=2.5, spike_prob=0.0)
    x_ood, y_ood = _gen_split(n_val, scale_pow_max=3.5, spike_prob=0.03)
    return (x_tr, y_tr), (x_va, y_va), (x_ood, y_ood)


def make_cnn_vision_data(n_train: int = 3000, n_val: int = 600, use_cifar10: bool = False, seed: int = 42):
    if use_cifar10:
        import torchvision
        import torchvision.transforms as T
        tf = T.Compose([T.ToTensor()])
        root = Path("/mnt/e/antiPlay/special/data/cifar10_cache")
        tr_ds = torchvision.datasets.CIFAR10(root=str(root), train=True, download=True, transform=tf)
        va_ds = torchvision.datasets.CIFAR10(root=str(root), train=False, download=True, transform=tf)
        x_tr = torch.stack([tr_ds[i][0] for i in range(min(n_train, len(tr_ds)))])
        y_tr = torch.tensor([tr_ds[i][1] for i in range(min(n_train, len(tr_ds)))], dtype=torch.long)
        x_va = torch.stack([va_ds[i][0] for i in range(min(n_val, len(va_ds)))])
        y_va = torch.tensor([va_ds[i][1] for i in range(min(n_val, len(va_ds)))], dtype=torch.long)
        x_ood = x_va * 50.0  # Extreme brightness / dynamic-range shift OOD test
        return (x_tr, y_tr), (x_va, y_va), (x_ood, y_va.clone()), 10

    # Offline structured multi-frequency + geometric orientation synthetic 32x32x3 vision task (8 classes)
    gen = torch.Generator().manual_seed(seed)
    num_classes = 8
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")

    def _gen_split(n: int, scale_mult: float):
        imgs = torch.zeros(n, 3, 32, 32)
        labels = torch.randint(0, num_classes, (n,), generator=gen)
        for i in range(n):
            c = int(labels[i].item())
            angle = (c % 4) * (math.pi / 4.0) + float(torch.randn(1, generator=gen).item()) * 0.12
            freq = (3.5 if c < 4 else 7.0) + float(torch.randn(1, generator=gen).item()) * 0.3
            phase = float(torch.rand(1, generator=gen).item()) * 2 * math.pi
            cx = float(torch.empty(1).uniform_(-0.3, 0.3, generator=gen).item())
            cy = float(torch.empty(1).uniform_(-0.3, 0.3, generator=gen).item())
            rx = (xx - cx) * math.cos(angle) + (yy - cy) * math.sin(angle)
            ry = -(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)
            env = torch.exp(-((rx ** 2) / 0.35 + (ry ** 2) / 0.18))
            wave = torch.sin(freq * rx + phase) * env
            color = torch.tensor([0.8 + 0.2 * (c % 2), 0.7 + 0.3 * ((c // 2) % 2), 0.6 + 0.4 * ((c // 4) % 2)])
            noise = torch.randn(3, 32, 32, generator=gen) * 0.25
            imgs[i] = (wave.unsqueeze(0) * color.view(3, 1, 1) + noise) * scale_mult
        return imgs, labels

    tr = _gen_split(n_train, 1.0)
    va = _gen_split(n_val, 1.0)
    ood = _gen_split(n_val, 50.0)  # 50x dynamic-range shift OOD!
    return tr, va, ood, num_classes


def make_seq_recall_data(n_train: int = 4096, n_val: int = 1024, seq_len: int = 48, vocab_size: int = 32, seed: int = 42):
    """Causal Associative Recall / Key-Value Retrieval benchmark.
    Sequence consists of (K_1, V_1, K_2, V_2, ..., K_m, V_m, QUERY_KEY)
    and the model must predict the associated value at the final position!
    Keys in [0, vocab_size//2 - 1], Values in [vocab_size//2, vocab_size - 1].
    """
    gen = torch.Generator().manual_seed(seed)
    half = vocab_size // 2
    n_pairs = (seq_len - 1) // 2

    def _gen_split(n: int):
        xs = torch.zeros(n, seq_len, dtype=torch.long)
        ys = torch.zeros(n, dtype=torch.long)
        for i in range(n):
            keys = torch.randperm(half, generator=gen)[:n_pairs]
            # If n_pairs > half, tile keys randomly
            if n_pairs > half:
                keys = torch.randint(0, half, (n_pairs,), generator=gen)
            vals = torch.randint(half, vocab_size, (n_pairs,), generator=gen)
            for p in range(len(keys)):
                xs[i, 2 * p] = keys[p]
                xs[i, 2 * p + 1] = vals[p]
            q_idx = int(torch.randint(0, len(keys), (1,), generator=gen).item())
            # Find last occurrence of queried key for unambiguous ground truth
            q_key = keys[q_idx]
            last_pos = (keys == q_key).nonzero()[-1].item()
            xs[i, -1] = q_key
            ys[i] = vals[last_pos]
        return xs, ys

    tr = _gen_split(n_train)
    va = _gen_split(n_val)
    return tr, va, vocab_size


# =============================================================================
# Training & Evaluation Engine
# =============================================================================

def train_and_eval(
    name: str,
    model: nn.Module,
    task: str,
    tr_data: Tuple[torch.Tensor, torch.Tensor],
    va_data: Tuple[torch.Tensor, torch.Tensor],
    ood_data: Tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
) -> Dict:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = model.to(device)
    params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    tr_loader = DataLoader(TensorDataset(*tr_data), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_data), batch_size=batch_size, shuffle=False)
    ood_loader = DataLoader(TensorDataset(*ood_data), batch_size=batch_size, shuffle=False) if ood_data else None

    def _loss_and_metric(pred, target):
        if task == "fc_extreme":
            # Scale-invariant relative L2 / log-MSE so all magnitude decades contribute equally
            rel_err = (pred - target).pow(2).sum(dim=-1) / (target.pow(2).sum(dim=-1) + 1.0)
            loss = rel_err.mean()
            return loss, math.sqrt(max(loss.item(), 0.0))  # rel-RMSE (lower is better)
        if task == "cnn_vision":
            loss = F.cross_entropy(pred, target)
            acc = (pred.argmax(dim=-1) == target).float().mean().item()
            return loss, acc
        if task == "seq_recall":
            logits = pred[:, -1, :]
            loss = F.cross_entropy(logits, target)
            acc = (logits.argmax(dim=-1) == target).float().mean().item()
            return loss, acc
        raise ValueError(task)

    history = []
    diverged = False
    t_start = time.perf_counter()
    total_samples = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_metric_sum, n_batches = 0.0, 0.0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss, met = _loss_and_metric(out, by)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += loss.item()
            tr_metric_sum += met
            n_batches += 1
            total_samples += bx.shape[0]
        if diverged:
            break
        sched.step()

        model.eval()
        va_loss_sum, va_met_sum, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                l, m = _loss_and_metric(out, by)
                va_loss_sum += l.item()
                va_met_sum += m
                vn += 1
        history.append({
            "epoch": ep,
            "train_loss": tr_loss_sum / max(n_batches, 1),
            "train_metric": tr_metric_sum / max(n_batches, 1),
            "val_loss": va_loss_sum / max(vn, 1),
            "val_metric": va_met_sum / max(vn, 1),
        })

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0

    # OOD Evaluation
    ood_metric = None
    if ood_loader is not None and not diverged:
        model.eval()
        ood_sum, on = 0.0, 0
        with torch.no_grad():
            for bx, by in ood_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                if not torch.isfinite(out).all():
                    ood_sum = float("nan")
                    on = 1
                    break
                _, m = _loss_and_metric(out, by)
                ood_sum += m
                on += 1
        ood_metric = ood_sum / max(on, 1)

    metric_name = "rel_rmse (lower better)" if task == "fc_extreme" else "accuracy (higher better)"
    final_val = history[-1]["val_metric"] if history else float("nan")
    best_val = (
        min(h["val_metric"] for h in history)
        if (history and task == "fc_extreme")
        else (max(h["val_metric"] for h in history) if history else float("nan"))
    )

    print(
        f"  [{name:22s}] params={params:9,d} | status={'DIVERGED' if diverged else 'OK':8s} | "
        f"best_val={best_val:.4f} | final_val={final_val:.4f} | "
        f"ood={ood_metric if ood_metric is not None else 'N/A'} | "
        f"VRAM={peak_mb:.1f} MB | {total_samples / max(elapsed, 1e-6):.0f} samp/s"
    )

    return {
        "model_name": name,
        "task": task,
        "metric_name": metric_name,
        "params": params,
        "diverged": diverged,
        "best_val_metric": best_val,
        "final_val_metric": final_val,
        "ood_metric": ood_metric,
        "peak_vram_mb": round(peak_mb, 2),
        "train_time_s": round(elapsed, 2),
        "throughput_samples_s": round(total_samples / max(elapsed, 1e-6), 1),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="DSC vs Traditional end-to-end task benchmark.")
    parser.add_argument("--task", type=str, required=True, choices=["fc_extreme", "cnn_vision", "seq_recall"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--activation", type=str, default="scale_eq_odd")
    parser.add_argument("--use-cifar10", action="store_true")
    parser.add_argument("--run-audits", action="store_true", help="Run post-training activation & parameter audits.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default="results/task_bench")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print(f"=== Task Benchmark: {args.task} (epochs={args.epochs}, device={args.device}) ===")
    if args.task == "fc_extreme":
        tr, va, ood = make_fc_extreme_data()
        models = [
            ("DualSectorMLP_DSC", DualSectorMLP(32, 8, hidden_dim=128, depth=6, activation=args.activation, use_boost=True, ortho_mode="householder")),
            ("DualSectorMLP_LogOdd", DualSectorMLP(32, 8, hidden_dim=128, depth=6, activation="log_odd", use_boost=True)),
            ("StandardMLP_LN", StandardMLP(32, 8, hidden_dim=128, depth=5, norm="layernorm", residual=True)),
            ("StandardMLP_NoNorm", StandardMLP(32, 8, hidden_dim=128, depth=5, norm="none", residual=True)),
        ]
    elif args.task == "cnn_vision":
        tr, va, ood, n_cls = make_cnn_vision_data(use_cifar10=args.use_cifar10)
        models = [
            ("DualDoorConvNet_DSC", DualDoorConvNet(3, n_cls, base_channels=16, stage_depths=(2, 2, 2), activation=args.activation, use_boost=True)),
            ("StandardResNet_BN", StandardResNetCNN(3, n_cls, base_channels=24, stage_depths=(2, 2, 2), norm="batchnorm")),
            ("StandardResNet_NoNorm", StandardResNetCNN(3, n_cls, base_channels=24, stage_depths=(2, 2, 2), norm="none")),
        ]
    elif args.task == "seq_recall":
        tr, va, vocab = make_seq_recall_data(seq_len=33, vocab_size=24)
        ood = None
        models = [
            ("DualDoorSeqNet_DSC", DualDoorSeqNet(vocab_size=vocab, d_model=128, depth=4, activation=args.activation, use_causal_kv=True, use_boost=True)),
            ("StandardTransformer_LN", StandardTransformer(vocab_size=vocab, d_model=96, depth=3, n_heads=4, norm="layernorm")),
            ("StandardTransformer_NoNorm", StandardTransformer(vocab_size=vocab, d_model=96, depth=3, n_heads=4, norm="none")),
        ]

    results = []
    probe_x = va[0][:64].to(args.device)

    for m_name, model in models:
        res = train_and_eval(
            m_name, model, args.task, tr, va, ood,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device
        )
        results.append(res)
        ckpt_path = out_dir / f"{m_name}.pt"
        torch.save(model.state_dict(), ckpt_path)

        if args.run_audits and not res["diverged"]:
            act_res, _ = collect_for_model(model, probe_x, m_name)
            (out_dir / f"act_{m_name}.json").write_text(
                json.dumps({"config": vars(args), "primary": act_res}, indent=2), encoding="utf-8"
            )
            param_res = audit_model_parameters(model, label=m_name)
            (out_dir / f"param_{m_name}.json").write_text(json.dumps(param_res, indent=2), encoding="utf-8")

    summary = {
        "config": vars(args),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
        },
        "results": results,
    }
    bench_path = out_dir / "benchmark_summary.json"
    bench_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary & artifacts -> {out_dir}")


if __name__ == "__main__":
    main()
