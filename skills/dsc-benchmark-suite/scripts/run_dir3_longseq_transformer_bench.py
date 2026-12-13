#!/usr/bin/env python3
"""Direction 3 Deep-Dive: Replacing Transformer on Long Context (T=128..4096),
Multi-Query Associative Recall (MQAR), and Real TinyShakespeare Char-LM
on NVIDIA GTX 1080 Ti (11 GB VRAM) + AMD 9950X3D.

Compares Zero-LayerNorm, Zero-Softmax, O(T) KreinCausalLinearAttention
DualDoorSeqNet (Standard & O(1) Reversible VRAM) against StandardTransformer
(LayerNorm, RMSNorm, NoNorm).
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

from dsc_modules import DualDoorSeqNet, StandardTransformer, count_parameters  # noqa: E402
from collect_activation_stats import collect_for_model  # noqa: E402
from audit_parameters import audit_model_parameters  # noqa: E402


# =============================================================================
# Part 3A: Long-Context Scaling Frontier (T = 128 .. 4096 on GTX 1080 Ti)
# =============================================================================

def run_part3a_long_context_scaling(device: str) -> List[Dict]:
    print("=== 3A. Long-Context VRAM & Throughput Frontier (T=128..4096, B=4, L=6, d=128) ===")
    seq_lens = [128, 512, 1024, 2048, 4096]
    batch_size = 4
    d_model = 128
    depth = 6
    vocab = 65

    specs = [
        ("DSC_Seq_Krein_RevO1", lambda T: DualDoorSeqNet(vocab, d_model=d_model, depth=depth, mixer_type="krein_linear_attn", n_heads=4, robust_stem=True, reversible_backprop=True)),
        ("DSC_Seq_Krein_StdAG", lambda T: DualDoorSeqNet(vocab, d_model=d_model, depth=depth, mixer_type="krein_linear_attn", n_heads=4, robust_stem=True, reversible_backprop=False)),
        ("DSC_Seq_ConvOnly_RevO1", lambda T: DualDoorSeqNet(vocab, d_model=d_model, depth=depth, mixer_type="causal_conv", robust_stem=True, reversible_backprop=True)),
        ("StdTransformer_LN", lambda T: StandardTransformer(vocab, d_model=d_model, depth=depth, n_heads=4, max_seq_len=max(4096, T), norm="layernorm")),
        ("StdTransformer_RMSNorm", lambda T: StandardTransformer(vocab, d_model=d_model, depth=depth, n_heads=4, max_seq_len=max(4096, T), norm="rmsnorm")),
        ("StdTransformer_NoNorm", lambda T: StandardTransformer(vocab, d_model=d_model, depth=depth, n_heads=4, max_seq_len=max(4096, T), norm="none")),
    ]

    rows = []
    for T in seq_lens:
        for name, ctor in specs:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(0)
            model = None
            try:
                model = ctor(T).to(device)
                tok = torch.randint(0, vocab, (batch_size, T), device=device)
                tgt = torch.randint(0, vocab, (batch_size, T), device=device)
                params = count_parameters(model)

                # Warmup + timed step
                out = model(tok)
                loss = F.cross_entropy(out.reshape(-1, vocab), tgt.reshape(-1))
                loss.backward()
                model.zero_grad(set_to_none=True)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                t0 = time.perf_counter()
                out = model(tok)
                loss = F.cross_entropy(out.reshape(-1, vocab), tgt.reshape(-1))
                loss.backward()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0

                w_grads = [
                    p.grad.detach().norm().item()
                    for n, p in model.named_parameters()
                    if p.grad is not None and p.ndim >= 2 and "embed" not in n and "head" not in n and "stem" not in n
                ]
                grad_ok = len(w_grads) >= 2 and all(math.isfinite(g) for g in w_grads)
                grad_ratio = w_grads[0] / max(w_grads[-1], 1e-18) if grad_ok else float("nan")
                tok_s = (batch_size * T) / max(dt, 1e-9)

                row = {
                    "seq_len": T,
                    "model": name,
                    "params": params,
                    "status": "OK" if grad_ok else "NAN_GRAD",
                    "step_ms": round(dt * 1000, 2),
                    "tokens_per_s": round(tok_s, 1),
                    "peak_vram_mb": round(peak_mb, 1),
                    "grad_first_over_last": grad_ratio,
                }
                rows.append(row)
                print(
                    f"  T={T:4d} | {name:24s} | {row['status']:4s} | {row['step_ms']:7.1f} ms | "
                    f"VRAM={peak_mb:7.1f} MB | {tok_s:8.0f} tok/s | grad(1/L)={grad_ratio:.2e}"
                )
            except RuntimeError as e:
                err_tag = "OOM" if "out of memory" in str(e).lower() else "ERR"
                rows.append({"seq_len": T, "model": name, "status": err_tag, "error": str(e)[:80]})
                print(f"  T={T:4d} | {name:24s} | {err_tag} ({str(e)[:65]})")
            finally:
                if model is not None:
                    del model
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
    return rows


# =============================================================================
# Part 3B: Multi-Query Associative Recall (MQAR) at T=128 & T=512 + Spike OOD
# =============================================================================

def make_mqar_dataset(n_samples: int, seq_len: int, num_kv_pairs: int, vocab_size: int = 64, seed: int = 42):
    """Multi-Query Associative Recall (Arora et al., 2023):
    Prefix has `num_kv_pairs` unique (Key, Value) pairs.
    Remaining positions contain distractor/filler tokens interspersed with
    `num_queries` query tokens; at each query position t, the model must predict
    the associated Value at step t!
    """
    gen = torch.Generator().manual_seed(seed)
    # Token ranges: 0 = filler, 1..K = keys, K+1..V-1 = values
    n_keys = vocab_size // 2 - 1
    xs = torch.zeros((n_samples, seq_len), dtype=torch.long)
    ys = torch.full((n_samples, seq_len), -100, dtype=torch.long)  # ignore_index=-100 except at query spots
    prefix_len = 2 * num_kv_pairs
    n_queries = min(num_kv_pairs, max(8, (seq_len - prefix_len) // 4))

    for i in range(n_samples):
        keys = torch.randperm(n_keys, generator=gen)[:num_kv_pairs] + 1
        vals = torch.randint(n_keys + 1, vocab_size, (num_kv_pairs,), generator=gen)
        for p in range(num_kv_pairs):
            xs[i, 2 * p] = keys[p]
            xs[i, 2 * p + 1] = vals[p]
        # Place queries spread across [prefix_len, seq_len - 1]
        q_positions = torch.randperm(seq_len - prefix_len, generator=gen)[:n_queries] + prefix_len
        q_idx = torch.randint(0, num_kv_pairs, (n_queries,), generator=gen)
        for qp, qi in zip(q_positions, q_idx):
            xs[i, qp] = keys[qi]
            ys[i, qp] = vals[qi]
    return xs, ys


def eval_mqar(model: nn.Module, xs: torch.Tensor, ys: torch.Tensor, device: str, emb_spike_mult: float = 0.0) -> float:
    model.eval()
    loader = DataLoader(TensorDataset(xs, ys), batch_size=64, shuffle=False)
    gen = torch.Generator(device=device).manual_seed(123)
    ok, tot = 0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            if emb_spike_mult > 0.0:
                h = model.embed(bx)
                # Inject 5% extreme anomalous embedding spikes into filler/context tokens!
                mask = torch.rand(h.shape[:2], generator=gen, device=device) < 0.05
                spike = torch.randn_like(h) * emb_spike_mult
                h = torch.where(mask.unsqueeze(-1), spike, h)
                logits = model.forward_embeddings(h)
            else:
                logits = model(bx)
            if not torch.isfinite(logits).all():
                return float("nan")
            valid = by != -100
            ok += (logits.argmax(dim=-1)[valid] == by[valid]).sum().item()
            tot += valid.sum().item()
    return ok / max(tot, 1)


def run_part3b_mqar(epochs: int, device: str) -> List[Dict]:
    print(f"\n=== 3B. Multi-Query Associative Recall (T=128 & T=512 + 50x/200x Embedding Spikes) ===")
    rows = []
    for seq_len, n_kv in [(128, 16), (512, 24)]:
        vocab = 64
        tr_x, tr_y = make_mqar_dataset(4096, seq_len, n_kv, vocab_size=vocab, seed=42)
        va_x, va_y = make_mqar_dataset(512, seq_len, n_kv, vocab_size=vocab, seed=999)
        tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=64 if seq_len <= 128 else 32, shuffle=True)

        # Matched ~320K-420K params across architectures!
        models = [
            ("DSC_Seq_KreinAttn_Robust", DualDoorSeqNet(vocab, d_model=192, depth=4, activation="scale_eq_odd", mixer_type="krein_linear_attn", n_heads=6, robust_stem=True, use_boost=True)),
            ("DSC_Seq_ConvOnly", DualDoorSeqNet(vocab, d_model=192, depth=4, activation="scale_eq_odd", mixer_type="causal_conv", robust_stem=True, use_boost=True)),
            ("StdTransformer_LN", StandardTransformer(vocab, d_model=128, depth=2, n_heads=4, max_seq_len=seq_len, norm="layernorm")),
            ("StdTransformer_RMSNorm", StandardTransformer(vocab, d_model=128, depth=2, n_heads=4, max_seq_len=seq_len, norm="rmsnorm")),
            ("StdTransformer_NoNorm", StandardTransformer(vocab, d_model=128, depth=2, n_heads=4, max_seq_len=seq_len, norm="none")),
        ]

        for mname, model in models:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42)
            model = model.to(device)
            params = count_parameters(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            t0 = time.perf_counter()
            diverged = False
            for _ in range(epochs):
                model.train()
                for bx, by in tr_loader:
                    bx, by = bx.to(device), by.to(device)
                    opt.zero_grad(set_to_none=True)
                    logits = model(bx)
                    loss = F.cross_entropy(logits.reshape(-1, vocab), by.reshape(-1), ignore_index=-100)
                    if not torch.isfinite(loss):
                        diverged = True
                        break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                if diverged:
                    break
                sched.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0

            acc_clean = float("nan") if diverged else eval_mqar(model, va_x, va_y, device, 0.0)
            acc_sp50 = float("nan") if diverged else eval_mqar(model, va_x, va_y, device, 50.0)
            acc_sp200 = float("nan") if diverged else eval_mqar(model, va_x, va_y, device, 200.0)
            row = {
                "seq_len": seq_len,
                "num_kv": n_kv,
                "model": mname,
                "params": params,
                "diverged": diverged,
                "acc_clean": acc_clean,
                "acc_emb_spike_50x": acc_sp50,
                "acc_emb_spike_200x": acc_sp200,
                "peak_vram_mb": round(peak_mb, 1),
                "train_time_s": round(dt, 1),
            }
            rows.append(row)
            print(
                f"  MQAR T={seq_len:3d} (KV={n_kv:2d}) | {mname:25s} | P={params:7,d} | "
                f"Clean={acc_clean*100:5.1f}% | EmbSpk50x={acc_sp50*100:5.1f}% | EmbSpk200x={acc_sp200*100:5.1f}% | "
                f"VRAM={peak_mb:5.0f}MB | {dt:4.1f}s"
            )
            del model
    return rows


# =============================================================================
# Part 3C: Real TinyShakespeare Character-Level LM (T=256)
# =============================================================================

def run_part3c_tinyshakespeare(steps: int, device: str, out_dir: Path) -> Tuple[List[Dict], Dict]:
    print(f"\n=== 3C. Real TinyShakespeare Char-LM (T=256, steps={steps}, device={device}) ===")
    text = Path("/mnt/e/antiPlay/special/data/tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    vocab = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    tr_data, va_data = data[:n], data[n:]
    T = 256
    batch_size = 32

    def get_batch(split_tensor, gen):
        ix = torch.randint(len(split_tensor) - T - 1, (batch_size,), generator=gen)
        x = torch.stack([split_tensor[i:i + T] for i in ix]).to(device)
        y = torch.stack([split_tensor[i + 1:i + T + 1] for i in ix]).to(device)
        return x, y

    # Parameter-matched ~700K-900K param char-LMs!
    specs = [
        ("DSC_Seq_KreinAttn_Robust", lambda: DualDoorSeqNet(vocab, d_model=256, depth=4, activation="scale_eq_odd", mixer_type="krein_linear_attn", n_heads=8, robust_stem=True, use_boost=True)),
        ("DSC_Seq_KreinAttn_RevO1", lambda: DualDoorSeqNet(vocab, d_model=256, depth=4, activation="scale_eq_odd", mixer_type="krein_linear_attn", n_heads=8, robust_stem=True, use_boost=True, reversible_backprop=True)),
        ("StdTransformer_LN", lambda: StandardTransformer(vocab, d_model=128, depth=4, n_heads=4, max_seq_len=T, norm="layernorm")),
        ("StdTransformer_RMSNorm", lambda: StandardTransformer(vocab, d_model=128, depth=4, n_heads=4, max_seq_len=T, norm="rmsnorm")),
        ("StdTransformer_NoNorm", lambda: StandardTransformer(vocab, d_model=128, depth=4, n_heads=4, max_seq_len=T, norm="none")),
    ]

    results = []
    audits = {}
    probe_gen = torch.Generator().manual_seed(777)
    probe_tok, _ = get_batch(va_data, probe_gen)

    for name, ctor in specs:
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42)
        gen = torch.Generator().manual_seed(42)
        model = ctor().to(device)
        params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.perf_counter()
        diverged = False
        curve = []
        for st in range(1, steps + 1):
            model.train()
            bx, by = get_batch(tr_data, gen)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = F.cross_entropy(logits.reshape(-1, vocab), by.reshape(-1))
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            if st in (100, 300, 600, steps):
                curve.append({"step": st, "train_loss": round(loss.item(), 4)})

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.startswith("cuda") else 0.0

        # Evaluate Val Loss/BPC (clean & 50x anomalous embedding spike)
        val_loss, val_bpc, spk_loss = float("nan"), float("nan"), float("nan")
        if not diverged:
            model.eval()
            vgen = torch.Generator().manual_seed(999)
            sgen = torch.Generator(device=device).manual_seed(555)
            ls_c, ls_s = [], []
            with torch.no_grad():
                for _ in range(30):
                    bx, by = get_batch(va_data, vgen)
                    lc = F.cross_entropy(model(bx).reshape(-1, vocab), by.reshape(-1))
                    ls_c.append(lc.item())
                    # 5% 50x anomalous embedding spikes
                    h = model.embed(bx)
                    m = torch.rand(h.shape[:2], generator=sgen, device=device) < 0.05
                    h_sp = torch.where(m.unsqueeze(-1), torch.randn_like(h) * 50.0, h)
                    ls = F.cross_entropy(model.forward_embeddings(h_sp).reshape(-1, vocab), by.reshape(-1))
                    ls_s.append(ls.item() if torch.isfinite(ls) else float("nan"))
            val_loss = float(np.mean(ls_c))
            val_bpc = val_loss / math.log(2.0)
            spk_loss = float(np.mean(ls_s))

            if name in ("DSC_Seq_KreinAttn_Robust", "StdTransformer_LN"):
                act, _ = collect_for_model(model, probe_tok[:16], name)
                par = audit_model_parameters(model, label=name)
                audits[name] = {
                    "act_layers": [
                        {
                            "layer": r["layer"],
                            "abs_max": r.get("abs_max"),
                            "kurt": r.get("excess_kurtosis"),
                            "eff_rank": r.get("normalized_effective_rank"),
                            "dual_sector": r.get("dual_sector"),
                        }
                        for r in act["layers"]
                    ],
                    "param_summary": par["summary"],
                }

        tok_s = (steps * batch_size * T) / max(dt, 1e-6)
        row = {
            "model": name,
            "params": params,
            "diverged": diverged,
            "val_loss": val_loss,
            "val_bpc": val_bpc,
            "val_ppl": math.exp(min(val_loss, 20.0)) if math.isfinite(val_loss) else float("nan"),
            "emb_spike50x_val_loss": spk_loss,
            "peak_vram_mb": round(peak_mb, 1),
            "tokens_per_s": round(tok_s, 0),
            "curve": curve,
        }
        results.append(row)
        print(
            f"  CharLM | {name:26s} | P={params:7,d} | ValLoss={val_loss:.4f} (BPC={val_bpc:.3f}) | "
            f"EmbSpk50xLoss={spk_loss:.3f} | VRAM={peak_mb:5.0f}MB | {tok_s:6.0f} tok/s"
        )
        del model
    return results, audits


def plot_dir3_figure(p3a: List[Dict], p3b: List[Dict], p3c: List[Dict], out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), dpi=150)
    fig.suptitle("Direction 3: Replacing Transformer — O(T) Krein DualDoorSeqNet vs Transformer on GTX 1080 Ti (11 GB)", fontsize=13, fontweight="bold")

    # Panel 1: Long-Context Peak VRAM Scaling T=128..4096
    ax = axes[0]
    for mname in ["DSC_Seq_Krein_RevO1", "DSC_Seq_Krein_StdAG", "DSC_Seq_ConvOnly_RevO1", "StdTransformer_LN", "StdTransformer_RMSNorm"]:
        pts = [(r["seq_len"], r["peak_vram_mb"]) for r in p3a if r["model"] == mname and r["status"] == "OK"]
        if pts:
            ts, vs = zip(*pts)
            ls = "--" if mname.startswith("Std") else "-"
            lw = 2.5 if "RevO1" in mname else 1.8
            ax.plot(ts, vs, marker="o", ls=ls, lw=lw, label=mname)
        ooms = [r["seq_len"] for r in p3a if r["model"] == mname and r["status"] == "OOM"]
        if ooms:
            ax.scatter([ooms[0]], [10500], marker="x", s=160, color="red", zorder=5)
            ax.annotate(f"{mname[:8]} OOM!", (ooms[0], 9800), fontsize=7, color="red", ha="right")
    ax.axhline(11264, color="red", ls=":", lw=1.2, label="GTX 1080 Ti 11,264 MiB Limit")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sequence Length T (B=4, L=6, d=128)")
    ax.set_ylabel("Peak CUDA VRAM (MiB, Log)")
    ax.set_title("Long-Context VRAM Scaling (O(T) vs O(T^2))")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel 2: MQAR T=512 Clean vs 50x & 200x Embedding Spikes
    ax = axes[1]
    r512 = [r for r in p3b if r["seq_len"] == 512 and not r["diverged"]]
    x_pos = np.arange(len(r512))
    w = 0.25
    ax.bar(x_pos - w, [r["acc_clean"] * 100 for r in r512], width=w, label="Clean T=512")
    ax.bar(x_pos, [r["acc_emb_spike_50x"] * 100 for r in r512], width=w, label="5% 50x Emb Spike")
    ax.bar(x_pos + w, [r["acc_emb_spike_200x"] * 100 for r in r512], width=w, label="5% 200x Emb Spike")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r["model"].replace("StdTransformer_", "TF_").replace("DSC_Seq_", "DSC_") for r in r512], rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Associative Recall Accuracy (%)")
    ax.set_title("MQAR (T=512, 24 KV Pairs): Recall & Spike Robustness")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: TinyShakespeare Char-LM Val Loss (Clean vs 50x Embedding Spike)
    ax = axes[2]
    ok_c = [r for r in p3c if not r["diverged"]]
    y_pos = np.arange(len(ok_c))
    ax.barh(y_pos - 0.18, [r["val_loss"] for r in ok_c], height=0.34, label="Clean Val Loss (Lower=Better)")
    ax.barh(y_pos + 0.18, [min(r["emb_spike50x_val_loss"], 12.0) for r in ok_c], height=0.34, label="5% 50x Emb Spike Loss (capped@12)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["model"] for r in ok_c], fontsize=8)
    ax.set_xlabel("Cross-Entropy Loss (Nats, Lower=Better)")
    ax.set_title("Real TinyShakespeare Char-LM (T=256)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig_dir3_transformer_showdown.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Direction 3: Long-Context & Transformer Replacement Showdown.")
    parser.add_argument("--mqar-epochs", type=int, default=20)
    parser.add_argument("--lm-steps", type=int, default=900)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=str, default="/mnt/e/antiPlay/special/results/dir3_transformer_seq")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p3a = run_part3a_long_context_scaling(args.device)
    p3b = run_part3b_mqar(args.mqar_epochs, args.device)
    p3c, audits = run_part3c_tinyshakespeare(args.lm_steps, args.device, out_dir)
    plot_dir3_figure(p3a, p3b, p3c, out_dir)

    payload = {
        "config": vars(args),
        "part3a_long_context_scaling": p3a,
        "part3b_mqar": p3b,
        "part3c_tinyshakespeare": p3c,
        "audits": audits,
    }
    (out_dir / "dir3_transformer_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Direction 3 Transformer results & figure -> {out_dir}")


if __name__ == "__main__":
    main()
