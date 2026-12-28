"""M6.3: Blackwell-Calibrated Heterogeneous CPU/GPU Runtime & Phase 5 CL Handoff.

Hard Guardrail #2:
  NEVER reuse legacy Colab Tesla T4 thresholds (16,384 / 500,000). Thresholds are
  empirically calibrated on the active host hardware (AMD Ryzen Threadripper 9970X +
  NVIDIA RTX PRO 6000 Blackwell sm_120) and bound to a hardware fingerprint JSON.
  Any hardware mismatch triggers automatic recalibration via load_or_calibrate().

Also provides benchmark_phase5_cl_handoff(ckpt_path, device) which loads genuine
Phase 5 50M Arm 2-CL weights and measures end-to-end "online CPU Batch=1 micro-update
+ offline GPU BF16 batch consolidation" vs Always-CPU and Always-GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_CL = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-continual-learning", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _CL):
    if p not in sys.path:
        sys.path.insert(0, p)

from cl_engines import AscentSandwichCLEngine
from cl_task_stream import CLTaskLoader, TASK_IDS_4, evaluate_task_bpb
from supernova_models import build_model
from triton_supernova_ops import pytorch_butterfly_forward, pytorch_butterfly_inverse

LEGACY_T4_THRESHOLDS = {"cpu_to_gpu_fp32": 16384, "gpu_fp32_to_bf16_relay": 500000}


def get_hardware_fingerprint() -> dict:
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram_gb = round(float(line.split()[1]) / (1024.0 ** 2), 1)
                    break
    except Exception:
        pass
    gpu_name = "none"
    gpu_cc = "none"
    gpu_vram_gb = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_cc = f"{props.major}.{props.minor}"
        gpu_vram_gb = round(props.total_memory / (1024.0 ** 3), 2)
    fp = {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "gpu_cc": gpu_cc,
        "gpu_vram_gb": gpu_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
    }
    fp["hash"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return fp


def _dual_sector_kernel(
    xp: torch.Tensor,
    xm: torch.Tensor,
    th_p: torch.Tensor,
    th_m: torch.Tensor,
    phi_max: float = 0.08,
    e_scale: float = 64.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Real SUPERNOVA dual-sector butterfly + Krein Lorentz boost + 1-step rewind."""
    zm = pytorch_butterfly_forward(xm, th_m)
    zp = pytorch_butterfly_forward(xp, th_p)
    e_inv = (zp.float().pow(2).sum(dim=-1) - zm.float().pow(2).sum(dim=-1)) if xp.dtype != torch.float64 else (
        zp.pow(2).sum(dim=-1) - zm.pow(2).sum(dim=-1)
    )
    phi = phi_max * torch.tanh(e_inv / e_scale)
    c = torch.cosh(phi).unsqueeze(-1).to(dtype=xp.dtype)
    s = torch.sinh(phi).unsqueeze(-1).to(dtype=xp.dtype)
    yp = c * zp + s * zm
    ym = s * zp + c * zm
    # 1-step exact analytical rewind
    zp_r = c * yp - s * ym
    zm_r = -s * yp + c * ym
    xp_r = pytorch_butterfly_inverse(zp_r, th_p)
    xm_r = pytorch_butterfly_inverse(zm_r, th_m)
    return yp, ym, xp_r, xm_r


def _bench_fn(fn, warmup: int = 5, iters: int = 20, sync_cuda: bool = False) -> float:
    for _ in range(warmup):
        _ = fn()
    if sync_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    if sync_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / float(iters) * 1000.0


class CalibratedUnifiedRuntime:
    """Hardware-fingerprinted 3-tier heterogeneous CPU/GPU dispatcher."""

    def __init__(self, calib: dict):
        self.calib = calib
        self.fingerprint = calib["hardware_fingerprint"]
        self.t_cpu_to_gpu_fp32 = int(calib["thresholds"]["cpu_to_gpu_fp32"])
        self.t_gpu_fp32_to_bf16 = int(calib["thresholds"]["gpu_fp32_to_bf16_relay"])
        self.orig_threads = torch.get_num_threads()

    def select_tier(self, num_elements: int) -> str:
        if num_elements < self.t_cpu_to_gpu_fp32:
            return "cpu_fp64"
        if num_elements < self.t_gpu_fp32_to_bf16:
            return "gpu_fp32"
        return "gpu_bf16_relay"

    def dispatch(self, xp_cpu: torch.Tensor, xm_cpu: torch.Tensor, th_p_cpu: torch.Tensor, th_m_cpu: torch.Tensor):
        n_elem = int(xp_cpu.numel())
        tier = self.select_tier(n_elem)
        if tier == "cpu_fp64":
            prev = torch.get_num_threads()
            torch.set_num_threads(1 if n_elem <= 4096 else min(16, os.cpu_count() or 1))
            try:
                return _dual_sector_kernel(
                    xp_cpu.to(torch.float64), xm_cpu.to(torch.float64),
                    th_p_cpu.to(torch.float64), th_m_cpu.to(torch.float64),
                ), tier
            finally:
                torch.set_num_threads(prev)
        dev = torch.device("cuda:0")
        dt = torch.bfloat16 if tier == "gpu_bf16_relay" else torch.float32
        xp_g = xp_cpu.to(dev, dtype=dt)
        xm_g = xm_cpu.to(dev, dtype=dt)
        tp_g = th_p_cpu.to(dev, dtype=dt)
        tm_g = th_m_cpu.to(dev, dtype=dt)
        out = _dual_sector_kernel(xp_g, xm_g, tp_g, tm_g)
        return tuple(t.cpu() for t in out), tier

    @classmethod
    def calibrate(
        cls,
        out_path: str = "results/supernova/phase6_sys/blackwell_runtime_calibration.json",
        exponents: Tuple[int, ...] = tuple(range(8, 23)),
    ) -> "CalibratedUnifiedRuntime":
        assert torch.cuda.is_available(), "CUDA GPU required for Blackwell calibration"
        fp = get_hardware_fingerprint()
        dev = torch.device("cuda:0")
        prev_threads = torch.get_num_threads()
        rows_out = []
        torch.manual_seed(42)

        for exp in exponents:
            N = 1 << exp
            D = min(64, N)
            rows = max(1, N // D)
            S = int(round(math.log2(D)))
            iters = 40 if N <= 65536 else (20 if N <= 524288 else 8)
            warmup = 5 if N <= 524288 else 2

            xp_h = torch.randn(rows, D, dtype=torch.float64) * 0.5
            xm_h = torch.randn(rows, D, dtype=torch.float64) * 0.3
            th_p_h = torch.randn(S, D // 2, dtype=torch.float64) * 0.08
            th_m_h = torch.randn(S, D // 2, dtype=torch.float64) * 0.08

            # Tier 1: CPU FP64 (adaptive single-thread for tiny tensors to kill OpenMP barrier!)
            cpu_threads = 1 if N <= 4096 else min(16, fp["cpu_cores"])
            torch.set_num_threads(cpu_threads)
            ref_out = _dual_sector_kernel(xp_h, xm_h, th_p_h, th_m_h)
            cpu_ms = _bench_fn(lambda: _dual_sector_kernel(xp_h, xm_h, th_p_h, th_m_h), warmup=warmup, iters=iters, sync_cuda=False)
            cpu_rewind_err = float(max((ref_out[2] - xp_h).abs().max().item(), (ref_out[3] - xm_h).abs().max().item()))

            # Tier 2: Blackwell GPU FP32 (both host-originated e2e AND device-resident)
            def _gpu_fp32_e2e():
                xg = xp_h.to(dev, dtype=torch.float32); mg = xm_h.to(dev, dtype=torch.float32)
                tp = th_p_h.to(dev, dtype=torch.float32); tm = th_m_h.to(dev, dtype=torch.float32)
                o = _dual_sector_kernel(xg, mg, tp, tm)
                return o[0].cpu(), o[2].cpu()

            fp32_e2e_ms = _bench_fn(_gpu_fp32_e2e, warmup=warmup, iters=iters, sync_cuda=True)
            xg32 = xp_h.to(dev, dtype=torch.float32); mg32 = xm_h.to(dev, dtype=torch.float32)
            tp32 = th_p_h.to(dev, dtype=torch.float32); tm32 = th_m_h.to(dev, dtype=torch.float32)
            fp32_out = _dual_sector_kernel(xg32, mg32, tp32, tm32)
            fp32_dev_ms = _bench_fn(lambda: _dual_sector_kernel(xg32, mg32, tp32, tm32), warmup=warmup, iters=iters, sync_cuda=True)
            fp32_err = float((fp32_out[0].cpu().to(torch.float64) - ref_out[0]).abs().max().item())

            # Tier 3: Blackwell GPU BF16-MixedRelay (state math FP32-safe, tensor HBM BF16)
            def _gpu_bf16_e2e():
                xg = xp_h.to(dev, dtype=torch.bfloat16); mg = xm_h.to(dev, dtype=torch.bfloat16)
                tp = th_p_h.to(dev, dtype=torch.bfloat16); tm = th_m_h.to(dev, dtype=torch.bfloat16)
                o = _dual_sector_kernel(xg, mg, tp, tm)
                return o[0].cpu(), o[2].cpu()

            bf16_e2e_ms = _bench_fn(_gpu_bf16_e2e, warmup=warmup, iters=iters, sync_cuda=True)
            xg16 = xp_h.to(dev, dtype=torch.bfloat16); mg16 = xm_h.to(dev, dtype=torch.bfloat16)
            tp16 = th_p_h.to(dev, dtype=torch.bfloat16); tm16 = th_m_h.to(dev, dtype=torch.bfloat16)
            bf16_out = _dual_sector_kernel(xg16, mg16, tp16, tm16)
            bf16_dev_ms = _bench_fn(lambda: _dual_sector_kernel(xg16, mg16, tp16, tm16), warmup=warmup, iters=iters, sync_cuda=True)
            bf16_err = float((bf16_out[0].cpu().to(torch.float64) - ref_out[0]).abs().max().item())

            cpu_vs_gpu_gain_pct = (1.0 - cpu_ms / max(1e-9, fp32_e2e_ms)) * 100.0
            gpu_speedup_e2e = cpu_ms / max(1e-9, min(fp32_e2e_ms, bf16_e2e_ms))
            gpu_speedup_dev = cpu_ms / max(1e-9, min(fp32_dev_ms, bf16_dev_ms))

            rows_out.append({
                "exp": exp,
                "num_elements": N,
                "shape": [rows, D],
                "cpu_threads": cpu_threads,
                "cpu_fp64_ms": round(cpu_ms, 5),
                "cpu_rewind_err": cpu_rewind_err,
                "gpu_fp32_e2e_ms": round(fp32_e2e_ms, 5),
                "gpu_fp32_dev_ms": round(fp32_dev_ms, 5),
                "gpu_fp32_max_err": fp32_err,
                "gpu_bf16_e2e_ms": round(bf16_e2e_ms, 5),
                "gpu_bf16_dev_ms": round(bf16_dev_ms, 5),
                "gpu_bf16_max_err": bf16_err,
                "cpu_faster_pct": round(cpu_vs_gpu_gain_pct, 2),
                "best_gpu_speedup_e2e": round(gpu_speedup_e2e, 2),
                "best_gpu_speedup_dev": round(gpu_speedup_dev, 2),
                "winner_e2e": "cpu_fp64" if cpu_ms <= min(fp32_e2e_ms, bf16_e2e_ms) else ("gpu_fp32" if fp32_e2e_ms <= bf16_e2e_ms else "gpu_bf16_relay"),
            })
            print(f"[CALIB N=2^{exp:2d}={N:7d}] CPU={cpu_ms:8.4f}ms | GPU32={fp32_e2e_ms:7.4f}ms (dev {fp32_dev_ms:6.4f}) | "
                  f"GPU16={bf16_e2e_ms:7.4f}ms (dev {bf16_dev_ms:6.4f}) | win={rows_out[-1]['winner_e2e']}", flush=True)

        torch.set_num_threads(prev_threads)

        # Derive Blackwell-specific crossover thresholds empirically
        t_c2g = rows_out[-1]["num_elements"]
        for r in rows_out:
            if r["winner_e2e"] != "cpu_fp64":
                t_c2g = int(r["num_elements"])
                break
        t_32_16 = rows_out[-1]["num_elements"]
        for r in rows_out:
            if r["num_elements"] >= t_c2g and r["gpu_bf16_e2e_ms"] < r["gpu_fp32_e2e_ms"]:
                t_32_16 = int(r["num_elements"])
                break

        best_cpu_pct = max(r["cpu_faster_pct"] for r in rows_out)
        best_gpu_x_e2e = max(r["best_gpu_speedup_e2e"] for r in rows_out)
        best_gpu_x_dev = max(r["best_gpu_speedup_dev"] for r in rows_out)

        calib = {
            "module": "M6.3_CalibratedUnifiedRuntime",
            "hardware_fingerprint": fp,
            "legacy_t4_thresholds_rejected": LEGACY_T4_THRESHOLDS,
            "thresholds": {
                "cpu_to_gpu_fp32": t_c2g,
                "gpu_fp32_to_bf16_relay": t_32_16,
            },
            "thresholds_differ_from_t4": (
                t_c2g != LEGACY_T4_THRESHOLDS["cpu_to_gpu_fp32"]
                or t_32_16 != LEGACY_T4_THRESHOLDS["gpu_fp32_to_bf16_relay"]
            ),
            "summary": {
                "best_cpu_faster_pct_light": round(best_cpu_pct, 2),
                "best_gpu_speedup_e2e_heavy": round(best_gpu_x_e2e, 2),
                "best_gpu_speedup_dev_heavy": round(best_gpu_x_dev, 2),
                "go_gate_cpu_ge_25pct": bool(best_cpu_pct >= 25.0),
                "go_gate_gpu_ge_50x": bool(max(best_gpu_x_e2e, best_gpu_x_dev) >= 50.0),
            },
            "sweep": rows_out,
        }
        if out_path:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(calib, f, indent=2, ensure_ascii=False)
        return cls(calib)

    @classmethod
    def load_or_calibrate(cls, calib_path: str = "results/supernova/phase6_sys/blackwell_runtime_calibration.json") -> "CalibratedUnifiedRuntime":
        cur_fp = get_hardware_fingerprint()
        if os.path.exists(calib_path):
            saved = json.load(open(calib_path, "r", encoding="utf-8"))
            if saved.get("hardware_fingerprint", {}).get("hash") == cur_fp["hash"]:
                return cls(saved)
            print(f"[AUTO-RECALIBRATE] Hardware fingerprint mismatch ({saved.get('hardware_fingerprint', {}).get('hash')} != {cur_fp['hash']}); recalibrating...", flush=True)
        return cls.calibrate(out_path=calib_path)


def benchmark_phase5_cl_handoff(
    ckpt_candidates: Optional[List[str]] = None,
    device: torch.device = torch.device("cuda:0"),
    runtime: Optional[CalibratedUnifiedRuntime] = None,
) -> dict:
    """Load genuine Phase 5 50M Arm 2-CL checkpoint & benchmark heterogeneous CL runtime."""
    if ckpt_candidates is None:
        ckpt_candidates = [
            "results/supernova/phase5_cl/ckpts/ckpt_s5c_arm2_cl_fixed_after_T4.pt",
            "results/supernova/phase5_cl/ckpts/ckpt_s5c_arm2_cl_fixed_after_T6.pt",
            "results/supernova/phase5_cl/ckpts/ckpt_s5c_arm2_cl_grow_after_T4.pt",
        ]
    ckpt_path = next((p for p in ckpt_candidates if os.path.exists(p)), None)
    is_genuine_p5 = ckpt_path is not None

    torch.manual_seed(42)
    model_gpu = build_model("arm2", "50m", use_triton=True, tp_size=1).to(device)
    cl_cfg = {}
    eng_state = None
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_gpu.load_state_dict(ck["model_state"], strict=False)
        cl_cfg = ck.get("cl_cfg") or {}
        eng_state = ck.get("engine_cl_state")
    else:
        print("[WARN] No Phase 5 checkpoint found yet; falling back to freshly initialized 50M Arm 2-CL for benchmark schema.", flush=True)

    cpu_state = {k: v.detach().cpu().clone() for k, v in model_gpu.state_dict().items()}
    model_cpu = build_model("arm2", "50m", use_triton=False, tp_size=1).to("cpu")
    model_cpu.load_state_dict(cpu_state, strict=True)

    def _restore_cl(eng: AscentSandwichCLEngine, dev: torch.device):
        if eng_state is None:
            return
        eng.cl_num_tasks = int(eng_state.get("cl_num_tasks", 0))
        eng.tau_M = float(eng_state.get("tau_M", 0.5))
        eng.s_M = float(eng_state.get("s_M", 0.25))
        for attr in ("omega_cum", "anchor_p", "codec_omega", "codec_anchor"):
            src = eng_state.get(attr) or {}
            setattr(eng, attr, {k: v.to(dev) for k, v in src.items()})

    eng_gpu = AscentSandwichCLEngine(
        model_gpu, lr=1e-3, use_amp=True, cl_enabled=True,
        tau_q=cl_cfg.get("tau_q", 0.5), eta_min=cl_cfg.get("eta_min", 0.15),
        lambda_cl=cl_cfg.get("lambda_cl", 4.0), gamma_depth=cl_cfg.get("gamma_depth", 2.0),
        dtheta_max=cl_cfg.get("dtheta_max", 0.002), alpha_bot=cl_cfg.get("alpha_bot", 0.15),
        top_lambda_scale=cl_cfg.get("top_lambda_scale", 0.0),
    )
    eng_cpu = AscentSandwichCLEngine(
        model_cpu, lr=1e-3, use_amp=False, cl_enabled=True,
        tau_q=cl_cfg.get("tau_q", 0.5), eta_min=cl_cfg.get("eta_min", 0.15),
        lambda_cl=cl_cfg.get("lambda_cl", 4.0), gamma_depth=cl_cfg.get("gamma_depth", 2.0),
        dtheta_max=cl_cfg.get("dtheta_max", 0.002), alpha_bot=cl_cfg.get("alpha_bot", 0.15),
        top_lambda_scale=cl_cfg.get("top_lambda_scale", 0.0),
    )
    _restore_cl(eng_gpu, device)
    _restore_cl(eng_cpu, torch.device("cpu"))

    # Pre-update Test BPB baseline on T1..T4
    pre_bpb = {t: evaluate_task_bpb(model_gpu, "arm2_cl", t, "test", device, num_batches=4, batch_size=16, window_bytes=1024, seed=2026) for t in TASK_IDS_4}

    # 1. Online Single-Sample Micro-Updates (Batch=1, T in {16, 32, 64, 128})
    online_table = []
    prev_th = torch.get_num_threads()
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    for T in (16, 32, 64, 128):
        lo = CLTaskLoader("T2", split="train", window_bytes=T, batch_size=1, seed=42)
        b_cpu = lo.get_byte_batch(torch.device("cpu"), batch_size=1)
        b_gpu = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b_cpu.items()}
        # Warmup
        _ = eng_cpu.step(b_cpu["input_ids"], b_cpu["targets"], b_cpu["utf8_s_in"], b_cpu["utf8_s_target"], b_cpu["is_utf8_text"])
        _ = eng_gpu.step(b_gpu["input_ids"], b_gpu["targets"], b_gpu["utf8_s_in"], b_gpu["utf8_s_target"], b_gpu["is_utf8_text"])
        torch.cuda.synchronize()
        # Measure host-originated online micro-update
        t0 = time.perf_counter()
        for _ in range(5):
            _ = eng_cpu.step(b_cpu["input_ids"], b_cpu["targets"], b_cpu["utf8_s_in"], b_cpu["utf8_s_target"], b_cpu["is_utf8_text"])
        cpu_ms = (time.perf_counter() - t0) / 5.0 * 1000.0

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(5):
            bg = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b_cpu.items()}
            _ = eng_gpu.step(bg["input_ids"], bg["targets"], bg["utf8_s_in"], bg["utf8_s_target"], bg["is_utf8_text"])
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
        gpu_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        online_table.append({
            "batch_size": 1,
            "seq_len_bytes": T,
            "cpu_fp32_ms": round(cpu_ms, 3),
            "gpu_bf16_ms": round(gpu_ms, 3),
            "gpu_peak_vram_gb": round(gpu_vram_gb, 3),
            "cpu_faster": bool(cpu_ms < gpu_ms),
            "ratio_gpu_over_cpu": round(gpu_ms / max(1e-9, cpu_ms), 3),
        })

    # 2. Offline Batch Consolidation (Batch=64, T=1024 GPU vs small scaled CPU estimate)
    lo_off = CLTaskLoader("T2", split="train", window_bytes=1024, batch_size=64, seed=99)
    b_off_cpu = lo_off.get_byte_batch(torch.device("cpu"), batch_size=64)
    # Time 1 CPU micro-sample Batch=4 T=1024 -> linear scale estimate (avoids stalling CPU 10 min)
    b_c4 = {k: (v[:4] if torch.is_tensor(v) else v) for k, v in b_off_cpu.items()}
    t0 = time.perf_counter()
    _ = eng_cpu.step(b_c4["input_ids"], b_c4["targets"], b_c4["utf8_s_in"], b_c4["utf8_s_target"], b_c4["is_utf8_text"])
    cpu_b64_est_ms = (time.perf_counter() - t0) * 1000.0 * 16.0

    # Warmup GPU Batch=64, T=1024
    b_off_gpu = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b_off_cpu.items()}
    _ = eng_gpu.step(b_off_gpu["input_ids"], b_off_gpu["targets"], b_off_gpu["utf8_s_in"], b_off_gpu["utf8_s_target"], b_off_gpu["is_utf8_text"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = eng_gpu.step(b_off_gpu["input_ids"], b_off_gpu["targets"], b_off_gpu["utf8_s_in"], b_off_gpu["utf8_s_target"], b_off_gpu["is_utf8_text"])
    torch.cuda.synchronize()
    gpu_b64_ms = (time.perf_counter() - t0) / 3.0 * 1000.0
    gpu_off_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

    # 3. End-to-End Hybrid Session (50 online B=1 T=32 updates + 1 offline B=64 T=1024 consolidation)
    lo_stream = CLTaskLoader("T4", split="train", window_bytes=32, batch_size=1, seed=314)
    stream_batches = [lo_stream.get_byte_batch(torch.device("cpu"), batch_size=1) for _ in range(50)]
    t0 = time.perf_counter()
    for sb in stream_batches:
        _ = eng_cpu.step(sb["input_ids"], sb["targets"], sb["utf8_s_in"], sb["utf8_s_target"], sb["is_utf8_text"])
    t_50_cpu = (time.perf_counter() - t0) * 1000.0
    # Sync updated weights to GPU for offline consolidation step
    t_sync0 = time.perf_counter()
    model_gpu.load_state_dict({k: v.to(device) for k, v in model_cpu.state_dict().items()}, strict=True)
    torch.cuda.synchronize()
    t_sync_ms = (time.perf_counter() - t_sync0) * 1000.0
    t_off0 = time.perf_counter()
    _ = eng_gpu.step(b_off_gpu["input_ids"], b_off_gpu["targets"], b_off_gpu["utf8_s_in"], b_off_gpu["utf8_s_target"], b_off_gpu["is_utf8_text"])
    torch.cuda.synchronize()
    t_off_ms = (time.perf_counter() - t_off0) * 1000.0

    # Compare Always-GPU 50 online updates
    t0 = time.perf_counter()
    for sb in stream_batches:
        sg = {k: v.to(device) if torch.is_tensor(v) else v for k, v in sb.items()}
        _ = eng_gpu.step(sg["input_ids"], sg["targets"], sg["utf8_s_in"], sg["utf8_s_target"], sg["is_utf8_text"])
    torch.cuda.synchronize()
    t_50_gpu = (time.perf_counter() - t0) * 1000.0

    post_bpb = {t: evaluate_task_bpb(model_gpu, "arm2_cl", t, "test", device, num_batches=4, batch_size=16, window_bytes=1024, seed=2026) for t in TASK_IDS_4}
    torch.set_num_threads(prev_th)

    always_cpu_ms = t_50_cpu + cpu_b64_est_ms
    always_gpu_ms = t_50_gpu + t_off_ms
    hybrid_ms = t_50_cpu + t_sync_ms + t_off_ms

    return {
        "ckpt_path": ckpt_path,
        "genuine_phase5_ckpt": is_genuine_p5,
        "online_micro_updates_b1": online_table,
        "offline_consolidation_b64_t1024": {
            "cpu_fp32_est_ms": round(cpu_b64_est_ms, 2),
            "gpu_bf16_ms": round(gpu_b64_ms, 2),
            "gpu_speedup_over_cpu": round(cpu_b64_est_ms / max(1e-9, gpu_b64_ms), 2),
            "gpu_peak_vram_gb": round(gpu_off_vram_gb, 3),
        },
        "hybrid_session_50online_plus_1offline": {
            "online_50_cpu_ms": round(t_50_cpu, 2),
            "online_50_gpu_ms": round(t_50_gpu, 2),
            "cpu_to_gpu_sync_ms": round(t_sync_ms, 2),
            "offline_1_gpu_ms": round(t_off_ms, 2),
            "total_always_cpu_ms": round(always_cpu_ms, 2),
            "total_always_gpu_ms": round(always_gpu_ms, 2),
            "total_hybrid_ms": round(hybrid_ms, 2),
            "hybrid_speedup_vs_always_cpu": round(always_cpu_ms / max(1e-9, hybrid_ms), 2),
            "hybrid_online_vram_gb": 0.0,
        },
        "pre_update_test_bpb": pre_bpb,
        "post_update_test_bpb": post_bpb,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/supernova/phase6_sys/blackwell_runtime_calibration.json")
    ap.add_argument("--handoff-only", action="store_true")
    args = ap.parse_args()
    if args.handoff_only:
        res = benchmark_phase5_cl_handoff()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    rt = CalibratedUnifiedRuntime.calibrate(out_path=args.out)
    print(json.dumps(rt.calib["thresholds"], indent=2))
    print(json.dumps(rt.calib["summary"], indent=2))


if __name__ == "__main__":
    main()
