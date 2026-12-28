"""M6.4: Strictly CI-Only IEEE-754 FP64 Deterministic Call Layer & Cross-Hardware Gate.

Hard Guardrail #1:
  DeterministicCallLayer MUST NEVER be enabled during 50M / 150M / 165M production
  training or throughput benchmarks. Passing any production scale/training/throughput
  tag raises RuntimeError immediately.

Standard Regression Workload ("10-step forward + 10-step rewind + 1-step clamping"):
  - Chain A (Dynamical Core): FractalCognitiveCluster (H=4, D=32, FP64)
  - Chain B (Multi-Layer Model): 4-layer SupernovaModel backbone (H=4, D=32, L=4, FP64)
  Both weights and inputs are ALWAYS created on CPU in FP64 first and copied to the
  target device so CPU (MT19937) and CUDA (Philox) start from bit-identical inputs.
  Go Gate: max_abs_err <= 1.0e-14 across Linux CPU and Blackwell GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from supernova_models import FractalCognitiveCluster, SupernovaConfig, SupernovaModel, phi_max_for_depth
from triton_supernova_ops import pytorch_butterfly_forward, pytorch_butterfly_inverse

_FORBIDDEN_TAGS = ("50m", "150m", "165m", "train", "throughput", "prod", "production")


class DeterministicCallLayer:
    """Context manager locking strict IEEE-754 float64 + deterministic algorithms for CI ONLY."""

    def __init__(self, seed: int = 2026, allow_ci_only: bool = True, model_scale_tag: str = "ci_unit"):
        tag_l = str(model_scale_tag).lower()
        if not allow_ci_only:
            raise RuntimeError(
                "DeterministicCallLayer Guardrail #1: allow_ci_only must be True "
                "(FP64 deterministic layer is strictly forbidden outside CI regression)."
            )
        for bad in _FORBIDDEN_TAGS:
            if bad in tag_l:
                raise RuntimeError(
                    f"DeterministicCallLayer Guardrail #1: Forbidden model_scale_tag='{model_scale_tag}' "
                    f"(matched '{bad}'). Never enable FP64 deterministic mode on production training/benchmarks!"
                )
        self.seed = int(seed)
        self.model_scale_tag = model_scale_tag
        self._saved: Dict[str, object] = {}

    def __enter__(self) -> "DeterministicCallLayer":
        self._saved = {
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "cudnn_det": torch.backends.cudnn.deterministic,
            "cudnn_bench": torch.backends.cudnn.benchmark,
            "det_algos": torch.are_deterministic_algorithms_enabled(),
            "default_dtype": torch.get_default_dtype(),
            "cublas_cfg": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.set_default_dtype(torch.float64)
        self.reseed(self.seed)
        return self

    @staticmethod
    def reseed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def __exit__(self, exc_type, exc, tb) -> None:
        torch.set_default_dtype(self._saved["default_dtype"])  # type: ignore[arg-type]
        torch.use_deterministic_algorithms(bool(self._saved["det_algos"]), warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = bool(self._saved["tf32_matmul"])
        torch.backends.cudnn.allow_tf32 = bool(self._saved["tf32_cudnn"])
        torch.backends.cudnn.deterministic = bool(self._saved["cudnn_det"])
        torch.backends.cudnn.benchmark = bool(self._saved["cudnn_bench"])
        prev_cublas = self._saved["cublas_cfg"]
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(prev_cublas)


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float64).numpy(), dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().cpu().to(torch.float64) - b.detach().cpu().to(torch.float64)).abs().max().item())


def _pure_fp64_codec_encode(byte_ids: torch.Tensor, utf8_s: torch.Tensor, P_thetas: torch.Tensor, half_d: int) -> torch.Tensor:
    # Exact modular Fermat range reduction: ((131 * b) * m) % 257 keeps angles in [0, 2*pi)!
    m_int = torch.arange(1, half_d + 1, dtype=torch.long, device=byte_ids.device)
    hop = (131 * byte_ids) % 257
    angle_idx = (hop.unsqueeze(-1) * m_int) % 257
    phase = (2.0 * math.pi / 257.0) * angle_idx.to(torch.float64) + utf8_s.unsqueeze(-1).to(torch.float64) * (2.0 * math.pi / 3.0)
    wave = torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)
    return pytorch_butterfly_forward(wave, P_thetas)


def _pure_fp64_codec_logits(out_wave: torch.Tensor, utf8_s: torch.Tensor, P_thetas: torch.Tensor, logit_scale: torch.Tensor, half_d: int) -> torch.Tensor:
    u = pytorch_butterfly_inverse(out_wave, P_thetas)
    psi = (utf8_s.unsqueeze(-1).to(torch.float64) * (2.0 * math.pi / 3.0)).expand(out_wave.shape[0], out_wave.shape[1], half_d)
    u_c, u_s = u.chunk(2, dim=-1)
    c, s = torch.cos(psi), torch.sin(psi)
    u_tilde = torch.cat([u_c * c + u_s * s, -u_c * s + u_s * c], dim=-1)
    b_all = torch.arange(257, dtype=torch.long, device=out_wave.device)
    hop_all = (131 * b_all) % 257
    m_int = torch.arange(1, half_d + 1, dtype=torch.long, device=out_wave.device)
    ang = (2.0 * math.pi / 257.0) * ((hop_all.unsqueeze(-1) * m_int.unsqueeze(0)) % 257).to(torch.float64)
    basis = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
    raw = F.linear(u_tilde, basis) / float(half_d)
    return raw * logit_scale.clamp(min=0.5, max=100.0)


def _build_chain_a_cpu(seed: int) -> Tuple[FractalCognitiveCluster, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    blk = FractalCognitiveCluster(
        num_nodes=4, node_dim=32, ffn_hidden=32, use_mirror=False,
        phi_max=0.08, theta_max=0.6, use_norm_guard=True, use_triton=False,
    ).to(device="cpu", dtype=torch.float64)
    with torch.no_grad():
        blk.ctrl_minus.down_proj.weight.normal_(0.0, 0.08)
        blk.ctrl_plus.down_proj.weight.normal_(0.0, 0.08)
    u = torch.randn(2, 8, 4, 32, dtype=torch.float64) * math.pi
    xp = torch.cos(u)
    xm = 0.5 * torch.sin(u)
    t_shift = torch.randn(2, 8, 4, 32, dtype=torch.float64) * 0.05
    return blk, xp, xm, t_shift


def _build_chain_b_cpu(seed: int) -> Tuple[SupernovaModel, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed + 101)
    cfg = SupernovaConfig(
        name="ci_chain_b", num_nodes=4, node_dim=32, num_layers=4, ffn_hidden=32,
        mirror_every=2, phi_max=phi_max_for_depth(4, 0.96), theta_max=0.6,
        use_norm_guard=True, use_z2_potential=True, use_triton=False,
    )
    model = SupernovaModel(cfg).to(device="cpu", dtype=torch.float64)
    byte_ids = torch.randint(0, 128, (2, 16), dtype=torch.long)
    targets = torch.randint(0, 128, (2, 16), dtype=torch.long)
    utf8_s = torch.zeros_like(byte_ids)
    return model, byte_ids, targets, utf8_s


def run_standard_ci_chain(device: torch.device, seed: int = 2026) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Execute standard '10-step forward + 10-step rewind + 1-step clamping' on target device."""
    with DeterministicCallLayer(seed=seed, allow_ci_only=True, model_scale_tag="ci_unit"):
        # ------------------------------------------------------------------
        # Chain A: Dynamical Core (10-step fwd + 10-step rewind + 1-step clamp)
        # ------------------------------------------------------------------
        blk_cpu, xp_cpu, xm_cpu, ts_cpu = _build_chain_a_cpu(seed)
        blk = blk_cpu.to(device=device, dtype=torch.float64)
        xp0 = xp_cpu.to(device=device, dtype=torch.float64)
        xm0 = xm_cpu.to(device=device, dtype=torch.float64)
        t_shift = ts_cpu.to(device=device, dtype=torch.float64)

        with torch.no_grad():
            e_init = xp0.pow(2).sum(dim=(2, 3)) - xm0.pow(2).sum(dim=(2, 3))
            cxp, cxm = xp0.clone(), xm0.clone()
            for _ in range(10):
                cxp, cxm = blk(cxp, cxm)
            fwd10_p, fwd10_m = cxp.clone(), cxm.clone()
            e_final = fwd10_p.pow(2).sum(dim=(2, 3)) - fwd10_m.pow(2).sum(dim=(2, 3))
            krein_a = float((e_final - e_init).abs().max().item())

            rxp, rxm = fwd10_p.clone(), fwd10_m.clone()
            for _ in range(10):
                rxp, rxm = blk.inverse(rxp, rxm)
            rew10_p, rew10_m = rxp.clone(), rxm.clone()
            rewind_err_a = max(_max_abs_diff(rew10_p, xp0), _max_abs_diff(rew10_m, xm0))

        # 1-step bidirectional sandwich clamping (strictly detached leaf!)
        eta = 0.30
        in_p = rew10_p.detach().requires_grad_(True)
        in_m = rew10_m.detach().requires_grad_(True)
        assert in_p.grad_fn is None and in_m.grad_fn is None
        T_p = (fwd10_p.detach() + t_shift).detach()
        T_m = (fwd10_m.detach() - 0.5 * t_shift).detach()
        sp, sm = blk(in_p, in_m)
        S_star_p = ((1.0 - eta) * sp.detach() + eta * T_p).detach()
        S_star_m = ((1.0 - eta) * sm.detach() + eta * T_m).detach()
        loss_a = 0.5 * (F.mse_loss(sp, S_star_p) + F.mse_loss(sm, S_star_m))
        loss_a.backward()
        with torch.no_grad():
            for p in blk.parameters():
                if p.grad is not None:
                    p.sub_(0.05 * p.grad)
            blk.zero_grad(set_to_none=True)
            clamped_p, clamped_m = blk(xp0, xm0)
        w_after_a = blk.ctrl_plus.down_proj.weight.detach().clone()

        # ------------------------------------------------------------------
        # Chain B: 4-Layer SupernovaModel FP64 (fwd + 4L rewind + 1-step adjoint clamp)
        # ------------------------------------------------------------------
        m_cpu, b_cpu, y_cpu, s_cpu = _build_chain_b_cpu(seed)
        model = m_cpu.to(device=device, dtype=torch.float64)
        byte_ids = b_cpu.to(device=device)
        targets = y_cpu.to(device=device)
        utf8_s = s_cpu.to(device=device)
        half_d = model.half_d
        B, T = byte_ids.shape
        rope_cs = model._get_rope_cos_sin(T, device, torch.float64)

        with torch.no_grad():
            wave0 = _pure_fp64_codec_encode(byte_ids, utf8_s, model.codec.P_param.thetas, half_d)
            xp_b0 = wave0.view(B, T, model.cfg.num_nodes, model.cfg.node_dim)
            xm_b0 = 0.5 * torch.flip(xp_b0, dims=[-1])
            xp_b, xm_b = xp_b0.clone(), xm_b0.clone()
            for blk_l in model.clusters:
                xp_b, xm_b = blk_l(xp_b, xm_b, rope_cos_sin=rope_cs)
            bfwd_p, bfwd_m = xp_b.clone(), xm_b.clone()

            rxp_b, rxm_b = bfwd_p.clone(), bfwd_m.clone()
            for blk_l in reversed(model.clusters):
                rxp_b, rxm_b = blk_l.inverse(rxp_b, rxm_b, rope_cos_sin=rope_cs)
            rewind_err_b = max(_max_abs_diff(rxp_b, xp_b0), _max_abs_diff(rxm_b, xm_b0))

        # 1-step strictly decoupled adjoint sandwich clamping
        sp_leaf = bfwd_p.detach().requires_grad_(True)
        assert sp_leaf.grad_fn is None
        ow = sp_leaf.reshape(B, T, model.D)
        logits_b = _pure_fp64_codec_logits(ow, utf8_s, model.codec.P_param.thetas, model.codec.logit_scale, half_d)
        loss_b = F.cross_entropy(logits_b.reshape(-1, 257), targets.reshape(-1))
        loss_b.backward()
        g_p = sp_leaf.grad.detach()
        g_m = torch.zeros_like(g_p)
        model.codec.zero_grad(set_to_none=True)

        cur_p, cur_m = bfwd_p.detach(), bfwd_m.detach()
        step_scale = 0.1
        for blk_l in reversed(model.clusters):
            with torch.no_grad():
                prv_p, prv_m = blk_l.inverse(cur_p, cur_m, rope_cos_sin=rope_cs)
            inp_p = prv_p.detach().requires_grad_(True)
            inp_m = prv_m.detach().requires_grad_(True)
            assert inp_p.grad_fn is None and inp_m.grad_fn is None
            pp, pm = blk_l(inp_p, inp_m, rope_cos_sin=rope_cs)
            rp = (pp - pp.detach()) + step_scale * g_p
            rm = (pm - pm.detach()) + step_scale * g_m
            ll = 0.5 * (rp.pow(2).sum() + rm.pow(2).sum()) / step_scale
            ll.backward()
            g_p = inp_p.grad.detach()
            g_m = inp_m.grad.detach()
            with torch.no_grad():
                for p in blk_l.parameters():
                    if p.grad is not None:
                        p.sub_(0.01 * p.grad)
                blk_l.zero_grad(set_to_none=True)
            cur_p, cur_m = prv_p.detach(), prv_m.detach()

        w_after_b = model.clusters[0].ctrl_plus.down_proj.weight.detach().clone()

    tensors = {
        "chain_a_fwd10_p": fwd10_p.detach().cpu(),
        "chain_a_fwd10_m": fwd10_m.detach().cpu(),
        "chain_a_rew10_p": rew10_p.detach().cpu(),
        "chain_a_rew10_m": rew10_m.detach().cpu(),
        "chain_a_clamped_p": clamped_p.detach().cpu(),
        "chain_a_clamped_m": clamped_m.detach().cpu(),
        "chain_a_w_after": w_after_a.detach().cpu(),
        "chain_b_fwd_p": bfwd_p.detach().cpu(),
        "chain_b_rew_p": rxp_b.detach().cpu(),
        "chain_b_loss": loss_b.detach().cpu().reshape(1),
        "chain_b_w_after": w_after_b.detach().cpu(),
    }
    meta = {
        "device": str(device),
        "chain_a_krein_drift": krein_a,
        "chain_a_rewind_err": rewind_err_a,
        "chain_a_loss": float(loss_a.detach().item()),
        "chain_b_rewind_err": rewind_err_b,
        "chain_b_loss": float(loss_b.detach().item()),
        "autograd_cut_verified": True,
        "sha256": {k: _tensor_sha256(v) for k, v in tensors.items()},
    }
    return tensors, meta


def _test_guardrail_blocks_production() -> bool:
    for bad_tag in ("50m_train", "165m_throughput", "prod_eval"):
        raised = False
        try:
            with DeterministicCallLayer(seed=2026, allow_ci_only=True, model_scale_tag=bad_tag):
                pass
        except RuntimeError:
            raised = True
        if not raised:
            return False
    raised2 = False
    try:
        with DeterministicCallLayer(seed=2026, allow_ci_only=False, model_scale_tag="ci_unit"):
            pass
    except RuntimeError:
        raised2 = True
    return raised2


def run_ci_gate(
    out_path: str = "results/supernova/phase6_sys/ci_deterministic_equivalence.json",
    cpu_only: bool = False,
    verify_golden: Optional[str] = None,
    seed: int = 2026,
    tol: float = 1.0e-14,
) -> dict:
    guardrail_ok = _test_guardrail_blocks_production()
    assert guardrail_ok, "Guardrail #1 FAILED to block production tags!"

    cpu_t, cpu_meta = run_standard_ci_chain(torch.device("cpu"), seed=seed)
    # Repeatability check on CPU (bit-exact 0.0)
    cpu_t2, _ = run_standard_ci_chain(torch.device("cpu"), seed=seed)
    cpu_repeat_err = max(_max_abs_diff(cpu_t[k], cpu_t2[k]) for k in cpu_t)

    result: dict = {
        "module": "M6.4_DeterministicCallLayer",
        "seed": seed,
        "tolerance": tol,
        "guardrail_blocks_production": guardrail_ok,
        "host_platform": platform.platform(),
        "torch_version": torch.__version__,
        "cpu_summary": cpu_meta,
        "cpu_repeat_max_abs_err": cpu_repeat_err,
        "golden_samples": {
            k: cpu_t[k].flatten()[:16].tolist() for k in sorted(cpu_t.keys())
        },
    }

    if verify_golden is not None:
        ref = json.load(open(verify_golden, "r", encoding="utf-8"))
        sample_errs = {}
        for k, ref_vals in ref["golden_samples"].items():
            cur_vals = np.array(cpu_t[k].flatten()[: len(ref_vals)].tolist(), dtype=np.float64)
            sample_errs[k] = float(np.max(np.abs(cur_vals - np.array(ref_vals, dtype=np.float64))))
        max_gold_err = max(sample_errs.values())
        result["verify_golden_path"] = verify_golden
        result["verify_golden_errors"] = sample_errs
        result["verify_golden_max_abs_err"] = max_gold_err
        result["verify_golden_pass"] = bool(max_gold_err <= tol)
        return result

    if (not cpu_only) and torch.cuda.is_available():
        gpu_t, gpu_meta = run_standard_ci_chain(torch.device("cuda:0"), seed=seed)
        per_key_err = {k: _max_abs_diff(cpu_t[k], gpu_t[k]) for k in sorted(cpu_t.keys())}
        per_key_rel = {}
        for k in sorted(cpu_t.keys()):
            a = cpu_t[k].detach().cpu().to(torch.float64)
            b = gpu_t[k].detach().cpu().to(torch.float64)
            per_key_rel[k] = float((a - b).norm().item() / max(1e-12, a.norm().item()))
        max_err = max(per_key_err.values())
        max_rel_err = max(per_key_rel.values())
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["gpu_summary"] = gpu_meta
        result["cpu_vs_gpu_errors"] = per_key_err
        result["cpu_vs_gpu_norm_rel_errors"] = per_key_rel
        result["max_abs_err"] = max_err
        result["max_norm_rel_err"] = max_rel_err
        result["go_gate_pass"] = bool(max_err <= tol and cpu_repeat_err == 0.0 and guardrail_ok)
    else:
        result["gpu_tested"] = False
        result["max_abs_err"] = cpu_repeat_err
        result["go_gate_pass"] = bool(cpu_repeat_err == 0.0 and guardrail_ok)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--out", default="results/supernova/phase6_sys/ci_deterministic_equivalence.json")
    ap.add_argument("--verify-golden", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tol", type=float, default=1.0e-14)
    args = ap.parse_args()

    res = run_ci_gate(
        out_path="" if args.verify_golden else args.out,
        cpu_only=args.cpu_only,
        verify_golden=args.verify_golden,
        seed=args.seed,
        tol=args.tol,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "golden_samples"}, indent=2, ensure_ascii=False))
    if not res.get("go_gate_pass", res.get("verify_golden_pass", False)):
        sys.exit(1)
    print(f"[PASS] M6.4 DeterministicCallLayer CI Gate | max_abs_err={res.get('max_abs_err', res.get('verify_golden_max_abs_err')):.3e}")


if __name__ == "__main__":
    main()
