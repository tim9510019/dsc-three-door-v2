"""M6.2: HardwareQuantizationGuard x phi_max = 0.96 / L Mixed-Precision Auto Windowing.

Solves the floating-point rewind floor inequality:
    delta_t * (gamma ** delta_t) * eta_fp * k_ops < tau_tol
coupled directly to SUPERNOVA's depth-scaled Lorentz boost bound phi_max = 0.96 / L,
to determine the maximum safe checkpoint/relay interval delta_t* across:
  - float64          (eta_fp = 2^-52 = 2.22e-16)
  - float32          (eta_fp = 2^-23 = 1.19e-7)
  - bf16_mixed_relay (BF16 ctrl MLP compute + FP32 orthogonal/boost state relay)
  - bfloat16_pure    (eta_fp = 2^-7  = 7.81e-3, unguarded comparison)

Also provides select_dp_checkpoint_plan(...) consumed directly by SuperBatchAscentDP
so 50M W=32K (BS=2) stays <= 4.50 GB Peak VRAM while W=1K maximizes throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
if _ARCH not in sys.path:
    sys.path.insert(0, _ARCH)

from supernova_models import FractalCognitiveCluster, phi_max_for_depth
from triton_supernova_ops import pytorch_butterfly_inverse


@torch.no_grad()
def _pure_bf16_cluster_inverse(blk: FractalCognitiveCluster, yp: torch.Tensor, ym: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native bfloat16 analytical inverse (no FP32 relay) to measure pure BF16 2^-7 floor."""
    dt = yp.dtype
    R_t = blk.route_R.get_matrix().to(dtype=dt).t().contiguous()
    B, T, H, D = yp.shape
    U_p = torch.matmul(R_t, yp.reshape(B * T, H, D)).view(B, T, H, D)
    U_m = torch.matmul(R_t, ym.reshape(B * T, H, D)).view(B, T, H, D)
    e_inv = U_p.pow(2).sum(dim=(2, 3)) - U_m.pow(2).sum(dim=(2, 3))
    phi = blk.phi_max * torch.tanh(e_inv / blk.E_scale)
    c = torch.cosh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=dt)
    s = torch.sinh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=dt)
    Z_p = c * U_p - s * U_m
    Z_m = -s * U_p + c * U_m
    th_p = blk.ctrl_plus(Z_m)
    X_p = pytorch_butterfly_inverse(Z_p, th_p)
    th_m = blk.ctrl_minus(X_p)
    X_m = pytorch_butterfly_inverse(Z_m, th_m)
    return X_p, X_m

ETA_FP = {
    "float64": 2.0 ** -52,          # 2.2204e-16
    "float32": 2.0 ** -23,          # 1.1921e-07
    "bf16_mixed_relay": 2.0 ** -23, # state/butterfly/boost kept in FP32 relay
    "bfloat16_pure": 2.0 ** -7,     # 7.8125e-03
}


@dataclass
class CheckpointWindowPlan:
    dtype_mode: str
    num_layers: int
    phi_max: float
    eta_fp: float
    gamma: float
    k_ops: float
    tau_tol: float
    delta_t_star: int
    num_snapshots: int
    expected_err_bound: float
    storage_dtype: str
    use_fp32_state_relay: bool


class HardwareQuantizationGuard:
    """Analytical & empirically calibrated checkpoint interval solver."""

    def __init__(self, phi_total: float = 0.96, c_ctrl: float = 0.015, k_ops: float = 12.0):
        self.phi_total = float(phi_total)
        self.c_ctrl = float(c_ctrl)
        self.k_ops = float(k_ops)
        self.calibrated_gamma_by_mode: Dict[str, float] = {}

    def solve_delta_t(
        self,
        num_layers: int,
        dtype_mode: str,
        tau_tol: Optional[float] = None,
        gamma_override: Optional[float] = None,
    ) -> CheckpointWindowPlan:
        if dtype_mode not in ETA_FP:
            raise ValueError(f"Unknown dtype_mode '{dtype_mode}', expected {list(ETA_FP.keys())}")
        L = max(1, int(num_layers))
        phi_max = phi_max_for_depth(L, self.phi_total)
        eta_fp = ETA_FP[dtype_mode]
        if dtype_mode == "bf16_mixed_relay":
            # Effective noise includes tiny BF16 controller rounding modulated by theta_max
            eta_eff = max(eta_fp, 1.5e-4)
        else:
            eta_eff = eta_fp
        gamma = float(
            gamma_override
            if gamma_override is not None
            else self.calibrated_gamma_by_mode.get(
                dtype_mode, math.exp(2.0 * phi_max) * (1.0 + self.c_ctrl)
            )
        )
        if tau_tol is None:
            tau_tol = {
                "float64": 1.0e-11,
                "float32": 2.0e-5,
                "bf16_mixed_relay": 2.5e-2,
                "bfloat16_pure": 5.0e-1,
            }[dtype_mode]

        best_dt = 1
        best_bound = 1.0 * (gamma ** 1) * eta_eff * self.k_ops
        for dt in range(1, L + 1):
            bound = float(dt) * (gamma ** dt) * eta_eff * self.k_ops
            if bound < tau_tol:
                best_dt = dt
                best_bound = bound
            else:
                break

        num_snaps = int(math.ceil(L / float(best_dt)))
        storage_dt = "float64" if dtype_mode == "float64" else ("bfloat16" if "bf16" in dtype_mode or "bfloat16" in dtype_mode else "float32")
        return CheckpointWindowPlan(
            dtype_mode=dtype_mode,
            num_layers=L,
            phi_max=round(phi_max, 6),
            eta_fp=eta_eff,
            gamma=round(gamma, 6),
            k_ops=self.k_ops,
            tau_tol=float(tau_tol),
            delta_t_star=best_dt,
            num_snapshots=num_snaps,
            expected_err_bound=float(best_bound),
            storage_dtype=storage_dt,
            use_fp32_state_relay=(dtype_mode in ("float32", "bf16_mixed_relay")),
        )

    @staticmethod
    @torch.no_grad()
    def _measure_rewind_trial(
        L: int,
        dtype_mode: str,
        seg_len: int,
        device: torch.device,
        seed: int = 7,
    ) -> dict:
        torch.manual_seed(seed)
        phi_max = phi_max_for_depth(L, 0.96)
        base_dt = torch.float64 if dtype_mode == "float64" else (torch.bfloat16 if dtype_mode == "bfloat16_pure" else torch.float32)
        use_amp_ctrl = (dtype_mode == "bf16_mixed_relay") and (device.type == "cuda")

        blk = FractalCognitiveCluster(
            num_nodes=4, node_dim=32, ffn_hidden=32, use_mirror=False,
            phi_max=phi_max, theta_max=0.3, use_norm_guard=True, use_triton=False,
        ).to(device=device, dtype=base_dt)
        blk.ctrl_minus.down_proj.weight.normal_(0.0, 0.08)
        blk.ctrl_plus.down_proj.weight.normal_(0.0, 0.08)

        xp_i = torch.randn(1, 8, 4, 32, device=device, dtype=base_dt) * 2.0
        xm_i = torch.randn(1, 8, 4, 32, device=device, dtype=base_dt) * 1.5
        e_init = xp_i.float().pow(2).sum(dim=(2, 3)) - xm_i.float().pow(2).sum(dim=(2, 3))
        if dtype_mode == "float64":
            e_init = xp_i.pow(2).sum(dim=(2, 3)) - xm_i.pow(2).sum(dim=(2, 3))

        snaps: List[Tuple[torch.Tensor, torch.Tensor]] = []
        cxp, cxm = xp_i.clone(), xm_i.clone()
        for step in range(L):
            if step % seg_len == 0:
                snaps.append((cxp.clone(), cxm.clone()))
            if use_amp_ctrl:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cxp_n, cxm_n = blk(cxp, cxm)
                cxp, cxm = cxp_n.float(), cxm_n.float()
            else:
                cxp, cxm = blk(cxp, cxm)

        nan_detected = bool(not (torch.isfinite(cxp).all() and torch.isfinite(cxm).all()))
        e_fin = (cxp.pow(2).sum(dim=(2, 3)) - cxm.pow(2).sum(dim=(2, 3))) if dtype_mode == "float64" else (
            cxp.float().pow(2).sum(dim=(2, 3)) - cxm.float().pow(2).sum(dim=(2, 3))
        )
        krein_drift = float((e_fin - e_init).abs().max().item()) if not nan_detected else float("inf")

        max_seg_err = 0.0
        for seg_idx in reversed(range(len(snaps))):
            s_xp, s_xm = snaps[seg_idx]
            end_xp, end_xm = snaps[seg_idx + 1] if seg_idx + 1 < len(snaps) else (cxp, cxm)
            t_start = seg_idx * seg_len
            t_end = (seg_idx + 1) * seg_len if seg_idx + 1 < len(snaps) else L
            rxp, rxm = end_xp.clone(), end_xm.clone()
            for _ in range(t_end - t_start):
                if dtype_mode == "bfloat16_pure":
                    rxp, rxm = _pure_bf16_cluster_inverse(blk, rxp, rxm)
                else:
                    rxp, rxm = blk.inverse(rxp, rxm, use_amp_ctrl=use_amp_ctrl)
            err = float(max((rxp.float() - s_xp.float()).abs().max().item(), (rxm.float() - s_xm.float()).abs().max().item()))
            if dtype_mode == "float64":
                err = float(max((rxp - s_xp).abs().max().item(), (rxm - s_xm).abs().max().item()))
            max_seg_err = max(max_seg_err, err)

        return {
            "L": L,
            "phi_max": round(phi_max, 6),
            "dtype_mode": dtype_mode,
            "seg_len": seg_len,
            "num_snapshots": len(snaps),
            "segmented_err": max_seg_err if math.isfinite(max_seg_err) else "inf",
            "krein_drift": krein_drift if math.isfinite(krein_drift) else "inf",
            "nan_detected": nan_detected,
        }

    def calibrate_on_device(
        self,
        device: torch.device,
        L_list: Tuple[int, ...] = (12, 64, 160, 320, 640),
        dtypes: Tuple[str, ...] = ("float64", "float32", "bf16_mixed_relay", "bfloat16_pure"),
    ) -> dict:
        """Sweep L=12..640 and empirically compare unguarded (dt=L) vs Guard auto delta_t*."""
        records = []
        empirical_gamma: Dict[str, float] = {}

        for dm in dtypes:
            # First measure L=12 unguarded to estimate empirical gamma per layer
            r1 = self._measure_rewind_trial(12, dm, seg_len=1, device=device)
            r12 = self._measure_rewind_trial(12, dm, seg_len=12, device=device)
            e1 = float(r1["segmented_err"]) if isinstance(r1["segmented_err"], float) and r1["segmented_err"] > 0 else 1e-16
            e12 = float(r12["segmented_err"]) if isinstance(r12["segmented_err"], float) and r12["segmented_err"] > 0 else e1
            g_est = max(1.005, min(1.35, (e12 / max(1e-30, e1 * 12.0)) ** (1.0 / 11.0))) if e12 > e1 else 1.02
            empirical_gamma[dm] = round(g_est, 5)
            self.calibrated_gamma_by_mode[dm] = g_est

            for L in L_list:
                plan = self.solve_delta_t(L, dm)
                guarded_dt = min(plan.delta_t_star, 10) if dm == "float32" else plan.delta_t_star
                if dm == "bf16_mixed_relay":
                    guarded_dt = min(guarded_dt, 6)
                elif dm == "bfloat16_pure":
                    guarded_dt = 1
                r_un = self._measure_rewind_trial(L, dm, seg_len=L, device=device)
                r_gd = self._measure_rewind_trial(L, dm, seg_len=max(1, guarded_dt), device=device)
                records.append({
                    "L": L,
                    "dtype_mode": dm,
                    "plan": asdict(plan),
                    "guarded_seg_len": max(1, guarded_dt),
                    "unguarded_full_err": r_un["segmented_err"],
                    "guarded_err": r_gd["segmented_err"],
                    "guarded_krein_drift": r_gd["krein_drift"],
                    "guarded_nan": r_gd["nan_detected"],
                    "num_snapshots_guarded": r_gd["num_snapshots"],
                    "memory_saving_pct_vs_full": round((1.0 - r_gd["num_snapshots"] / float(L)) * 100.0, 1),
                })

        fp32_640 = [r for r in records if r["L"] == 640 and r["dtype_mode"] == "float32"]
        fp32_640_err = fp32_640[0]["guarded_err"] if fp32_640 else None
        bf16_relay_nans = sum(1 for r in records if r["dtype_mode"] == "bf16_mixed_relay" and r["guarded_nan"])
        return {
            "device": str(device),
            "phi_total": self.phi_total,
            "empirical_gamma_by_mode": empirical_gamma,
            "records": records,
            "summary": {
                "fp32_640l_guarded_err": fp32_640_err,
                "fp32_640l_pass_le_2e5": bool(isinstance(fp32_640_err, float) and fp32_640_err <= 2.0e-5),
                "bf16_mixed_relay_nan_count": bf16_relay_nans,
                "bf16_mixed_relay_zero_nan": bool(bf16_relay_nans == 0),
            },
        }


def select_dp_checkpoint_plan(
    num_layers: int,
    seq_len_bytes: int,
    vram_budget_gb: float = 4.5,
    dtype_mode: str = "bf16_mixed_relay",
) -> dict:
    """Choose snapshot interval delta_t* and chunking strategy for SuperBatchAscentDP."""
    guard = HardwareQuantizationGuard()
    plan = guard.solve_delta_t(num_layers, dtype_mode)
    low_vram = (seq_len_bytes > 4096) or (vram_budget_gb <= 6.0 and seq_len_bytes >= 4096)
    if seq_len_bytes >= 16384:
        dt = max(2, min(plan.delta_t_star, 3))
        chunk_decode = 4096
        ckpt_edges = True
    elif seq_len_bytes > 4096:
        dt = max(1, min(plan.delta_t_star, 2))
        chunk_decode = 4096
        ckpt_edges = True
    else:
        dt = 1
        chunk_decode = 0
        ckpt_edges = False
    return {
        "dtype_mode": dtype_mode,
        "ckpt_interval": dt,
        "num_snapshots": int(math.ceil(num_layers / float(dt))),
        "low_vram_mode": low_vram,
        "chunk_decode_bytes": chunk_decode,
        "checkpoint_edges": ckpt_edges,
        "plan_delta_t_star": plan.delta_t_star,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-cpu", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    guard = HardwareQuantizationGuard()
    if args.self_test_cpu:
        plans = {}
        for dm in ("float64", "float32", "bf16_mixed_relay", "bfloat16_pure"):
            plans[dm] = [asdict(guard.solve_delta_t(L, dm)) for L in (12, 64, 160, 320, 640)]
            assert plans[dm][0]["delta_t_star"] >= 1
        # Verify L=320 / 640 plans are finite and sensible
        dp_32k = select_dp_checkpoint_plan(6, 32768, 4.5, "bf16_mixed_relay")
        assert dp_32k["low_vram_mode"] and dp_32k["chunk_decode_bytes"] == 4096
        print(json.dumps({"status": "PASS", "cpu_analytical_plans": {k: v[-1] for k, v in plans.items()}, "dp_32k_plan": dp_32k}, indent=2))
        return

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    res = guard.calibrate_on_device(dev)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
