#!/usr/bin/env python3
"""Extreme-Value Tolerance, Heavy-Tail Outlier Stress, and Ultra-Deep
Normalization-Free Propagation + O(1) Reversible VRAM Benchmark for
AMD 9950X3D + NVIDIA GTX 1080 Ti (FP32).
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch

ARCH_SCRIPTS = Path(__file__).resolve().parents[2] / "dsc-arch-design" / "scripts"
sys.path.insert(0, str(ARCH_SCRIPTS))
from dsc_modules import DualSectorMLP, StandardMLP, count_parameters  # noqa: E402


def _sync(dev: str):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def _reset_mem(dev: str):
    gc.collect()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mb(dev: str) -> float:
    if dev.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def run_extreme_scale_stress(width: int, depth: int, device: str):
    scales = [1.0, 1e2, 1e4, 1e6, 1e8]
    configs = [
        ("DSC_scale_eq_odd", lambda: DualSectorMLP(32, 32, hidden_dim=width, depth=depth, activation="scale_eq_odd", use_boost=True)),
        ("DSC_asinh", lambda: DualSectorMLP(32, 32, hidden_dim=width, depth=depth, activation="asinh", use_boost=True)),
        ("DSC_log_odd", lambda: DualSectorMLP(32, 32, hidden_dim=width, depth=depth, activation="log_odd", use_boost=True)),
        ("DSC_x_abs_x", lambda: DualSectorMLP(32, 32, hidden_dim=width, depth=depth, activation="x_abs_x", use_boost=False)),
        ("StdMLP_LayerNorm", lambda: StandardMLP(32, 32, hidden_dim=width, depth=depth, norm="layernorm", residual=True)),
        ("StdMLP_Res_NoNorm", lambda: StandardMLP(32, 32, hidden_dim=width, depth=depth, norm="none", residual=True)),
        ("StdMLP_Plain_NoNorm", lambda: StandardMLP(32, 32, hidden_dim=width, depth=depth, norm="none", residual=False)),
    ]
    rows = []
    print(f"=== A. Extreme-Value & Outlier Stress (depth={depth}, width={width}, device={device}) ===")
    for name, ctor in configs:
        for mode in ["uniform_scale", "cauchy_5pct_spike"]:
            test_scales = scales if mode == "uniform_scale" else [1.0, 1e4]
            for sc in test_scales:
                torch.manual_seed(42)
                model = ctor().to(device)
                model.train()
                x = torch.randn(64, 32, device=device) * sc
                if mode == "cauchy_5pct_spike":
                    mask = torch.rand_like(x) < 0.05
                    x = torch.where(mask, torch.sign(torch.randn_like(x)) * (sc * 1e4), x)
                x.requires_grad_(True)
                out = model(x)
                fwd_finite = bool(torch.isfinite(out).all().item())
                out_std = float(out.detach().std().item()) if fwd_finite else float("nan")
                out_max = float(out.detach().abs().max().item()) if fwd_finite else float("nan")
                # Scale sensitivity: does output scale preserve input magnitude vs erase it?
                scale_ratio = out_std / max(x.detach().std().item(), 1e-12) if fwd_finite else float("nan")

                bwd_finite = False
                grad_norm = float("nan")
                if fwd_finite:
                    loss = (out / (out.detach().abs().mean() + 1e-6)).pow(2).mean()
                    loss.backward()
                    all_g = [p.grad for p in model.parameters() if p.grad is not None]
                    bwd_finite = bool(all(torch.isfinite(g).all().item() for g in all_g))
                    if bwd_finite:
                        grad_norm = math.sqrt(sum(g.detach().pow(2).sum().item() for g in all_g))

                status = "PASS" if (fwd_finite and bwd_finite) else ("FWD_NAN_INF" if not fwd_finite else "BWD_NAN_INF")
                rows.append({
                    "model": name,
                    "mode": mode,
                    "input_scale": sc,
                    "status": status,
                    "fwd_finite": fwd_finite,
                    "bwd_finite": bwd_finite,
                    "out_std": out_std,
                    "out_max": out_max,
                    "out_to_in_std_ratio": scale_ratio,
                    "total_param_grad_norm": grad_norm,
                })
        # Compact summary line per model
        uni = [r for r in rows if r["model"] == name and r["mode"] == "uniform_scale"]
        passed = [f"{r['input_scale']:.0e}" for r in uni if r["status"] == "PASS"]
        r1 = next((r for r in uni if r["input_scale"] == 1.0), None)
        r6 = next((r for r in uni if r["input_scale"] == 1e6), None)
        ratio_str = (
            f"out/in@1e6={r6['out_to_in_std_ratio']:.2e}"
            if (r6 and r6["status"] == "PASS")
            else "out/in@1e6=FAIL"
        )
        print(f"  {name:20s} | passed_scales={passed} | {ratio_str}")
    return rows


def run_ultradeep_memory_and_grad_bench(depths, width: int, batch_size: int, device: str):
    print(f"\n=== B. Ultra-Deep No-Norm Propagation & Reversible O(1) VRAM Bench (width={width}, B={batch_size}) ===")
    rows = []
    variants = [
        ("DSC_StandardAutograd", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="scale_eq_odd", use_boost=True, reversible_backprop=False)),
        ("DSC_ReversibleO1Mem", lambda d: DualSectorMLP(32, 32, hidden_dim=width, depth=d, activation="scale_eq_odd", use_boost=True, reversible_backprop=True)),
        ("StdMLP_Res_NoNorm", lambda d: StandardMLP(32, 32, hidden_dim=width, depth=d, norm="none", residual=True)),
        ("StdMLP_LayerNorm", lambda d: StandardMLP(32, 32, hidden_dim=width, depth=d, norm="layernorm", residual=True)),
    ]
    for depth in depths:
        for name, ctor in variants:
            _reset_mem(device)
            torch.manual_seed(0)
            model = ctor(depth).to(device)
            x = torch.randn(batch_size, 32, device=device)
            params = count_parameters(model)

            try:
                # Warmup
                out = model(x)
                if not torch.isfinite(out).all():
                    rows.append({"model": name, "depth": depth, "params": params, "status": "FWD_OVERFLOW"})
                    print(f"  L={depth:4d} | {name:22s} | FWD_OVERFLOW")
                    del model
                    continue
                out.pow(2).mean().backward()
                model.zero_grad()

                _reset_mem(device)
                _sync(device)
                t0 = time.perf_counter()
                iters = 3
                for _ in range(iters):
                    model.zero_grad()
                    out = model(x)
                    loss = (out / (out.detach().std() + 1e-6)).pow(2).mean()
                    loss.backward()
                _sync(device)
                dt = (time.perf_counter() - t0) / iters
                peak_mb = _peak_mem_mb(device)

                # First-vs-last layer grad norm ratio to quantify vanishing/exploding gradient
                weight_grads = [
                    p.grad.detach().norm().item()
                    for n, p in model.named_parameters()
                    if p.grad is not None and p.ndim >= 2 and "stem" not in n and "head" not in n
                ]
                bwd_ok = all(math.isfinite(g) for g in weight_grads) and len(weight_grads) >= 2
                first_last_ratio = (
                    weight_grads[0] / max(weight_grads[-1], 1e-18) if bwd_ok else float("nan")
                )
                throughput = batch_size / max(dt, 1e-9)
                row = {
                    "model": name,
                    "depth": depth,
                    "params": params,
                    "status": "PASS" if bwd_ok else "BWD_OVERFLOW",
                    "step_ms": round(dt * 1000.0, 2),
                    "throughput_samples_s": round(throughput, 1),
                    "peak_vram_mb": round(peak_mb, 2),
                    "first_to_last_grad_ratio": first_last_ratio,
                }
                rows.append(row)
                print(
                    f"  L={depth:4d} | {name:22s} | params={params:9,d} | "
                    f"{row['step_ms']:7.2f} ms | VRAM={row['peak_vram_mb']:7.1f} MB | "
                    f"grad(first/last)={first_last_ratio:.2e}"
                )
            except RuntimeError as e:
                rows.append({"model": name, "depth": depth, "params": params, "status": f"OOM_OR_ERR: {e}"})
                print(f"  L={depth:4d} | {name:22s} | ERROR: {str(e)[:60]}")
            finally:
                del model
                _reset_mem(device)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Extreme-value and ultra-deep stress benchmark.")
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--stress-depth", type=int, default=16)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    payload = {
        "config": vars(args),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
        },
        "extreme_scale_stress": run_extreme_scale_stress(args.width, args.stress_depth, args.device),
        "ultradeep_vram_grad": run_ultradeep_memory_and_grad_bench(args.depths, args.width, args.batch_size, args.device),
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved stress benchmark -> {out_path}")


if __name__ == "__main__":
    main()
