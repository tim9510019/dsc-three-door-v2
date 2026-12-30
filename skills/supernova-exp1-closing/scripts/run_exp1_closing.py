"""EXP1 Full Green-Light Closing Orchestrator (Stages E1 -> E2 -> E3 -> E4).

Strictly Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0, GPU 1 idle) under active
NVML <90°C thermal monitoring (results/supernova/thermal_log_exp1_closing.jsonl).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
_P11 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-precision-patch", "scripts"))
_P12 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-spacetime-engine", "scripts"))
_ZT = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-zero-tail-symmetry", "scripts"))
for p in (_HERE, _TRAINER, _P7, _P8, _P11, _P12, _ZT):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp1_engines import (
    TopKContinuousSoftRouter,
    VisibleSectorOrthogonalBridge,
    forward_node_with_visible_bridge,
    train_branch_with_visible_bridge,
)
from phase7_task_streams import compute_utf8_states_from_ids, eval_s2_domain_b_rollout, infer_utf8_validity_flag
from phase8_openworld_streams import Phase8TaskLoader
from run_phase8_lifecycle_experiments import _eval_sn_bpb, _load_sn_after_t10
from thermal_monitor import DualGPUThermalMonitor

OUT_DIR = "results/supernova/exp1_closing"
THERMAL_LOG = "results/supernova/thermal_log_exp1_closing.jsonl"
P8_CKPT_DIR = "results/supernova/phase8_lifecycle/ckpts"


def _eval_t9_qa_with_bridge(model, node_k: int, soft_router: TopKContinuousSoftRouter, bridge: VisibleSectorOrthogonalBridge, device: torch.device, soft_enabled: bool, top_k: int = 3, random_bridge: bool = False, seed: int = 42, max_rows: int = 100) -> float:
    qa_p = "data/supernova_phase8/t9_comp_test_qa.jsonl"
    rows = [json.loads(l) for l in open(qa_p, encoding="utf-8") if l.strip()][:max_rows]
    ok = 0
    for r in rows:
        cur = torch.tensor([list(r["prompt"].encode("utf-8"))], dtype=torch.long, device=device)
        gen = []
        for _ in range(2):
            fl = torch.tensor([True], dtype=torch.bool, device=device)
            si = compute_utf8_states_from_ids(cur, fl)
            s_last = si[:, -1]; b_last = cur[:, -1]
            next_s0 = torch.where((b_last <= 191) | (b_last == 256), torch.zeros_like(s_last),
                      torch.where(b_last <= 223, torch.full_like(s_last, 1),
                      torch.where(b_last <= 239, torch.full_like(s_last, 2), torch.full_like(s_last, 3))))
            s_next = torch.where(s_last == 0, next_s0, s_last - 1)
            s_tgt = torch.cat([si[:, 1:], s_next.unsqueeze(1)], dim=1)
            sw = soft_router.get_weights(cur, active_k=node_k, top_k=top_k, random_bridge=random_bridge, rng_seed=seed) if soft_enabled else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = forward_node_with_visible_bridge(model, node_k, cur, sw, bridge if soft_enabled else None, si, s_tgt, fl)[:, -1, :128]
            tk = int(lg.argmax(-1).item())
            gen.append(tk)
            cur = torch.cat([cur, torch.tensor([[tk]], dtype=torch.long, device=device)], dim=1)
        if bytes(gen).decode("ascii", errors="ignore") == r["answer"]:
            ok += 1
    return round(100.0 * ok / max(1, len(rows)), 2)


def _eval_bpb_with_bridge(model, node_k: int, task_id: str, soft_router: TopKContinuousSoftRouter, bridge: VisibleSectorOrthogonalBridge, device: torch.device, soft_enabled: bool, top_k: int = 2, random_bridge: bool = False, seed: int = 42, num_batches: int = 6) -> float:
    lo = Phase8TaskLoader(task_id, "test", 1024, 16, seed + 123)
    tot_l, tot_b = 0.0, 0
    with torch.no_grad():
        for _ in range(num_batches):
            b = lo.get_byte_batch(device, 16)
            sw = soft_router.get_weights(b["input_ids"], active_k=node_k, top_k=top_k, random_bridge=random_bridge, rng_seed=seed) if soft_enabled else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = forward_node_with_visible_bridge(model, node_k, b["input_ids"], sw, bridge if soft_enabled else None, b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
            nll = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), reduction="sum")
            tot_l += float(nll.item()); tot_b += int(b["raw_bytes"])
    return round(tot_l / max(1, tot_b * math.log(2.0)), 5)


def run_e1() -> dict:
    """Summarize Stage E1 (M-EXP1.2 P12 G2 closure) from verified Phase 12 preflight & 12A."""
    os.makedirs(OUT_DIR, exist_ok=True)
    pre = json.load(open("results/supernova/phase12_spacetime/preflight_phase12.json"))
    s12a = json.load(open("results/supernova/phase12_spacetime/stage12a_physics_and_triton.json"))
    rep = {
        "module": "M-EXP1.2",
        "target_gate": "P12_G2",
        "max_closure_leak": pre["max_closure_leak"],
        "leak_500L_2d": pre["leak_500L_2d"],
        "max_grad_err": pre["max_grad_err"],
        "speedup_triton_vs_pytorch": pre["speedup_triton_vs_pytorch"],
        "triton_ms": pre["triton_ms"],
        "pytorch_ms": pre["pytorch_ms"],
        "rewind_500L_fp32_max": pre["rewind_500L_fp32"],
        "rewind_500L_fp32_p99": pre.get("rewind_500L_fp32_p99"),
        "rewind_500L_fp32_median": pre.get("rewind_500L_fp32_median"),
        "phi_scale_500L": pre.get("phi_scale_500L"),
        "vram_32k_gb": pre["vram_32k_gb"],
        "krein_area_drift_pct_fp64": s12a["krein_area_drift_pct_fp64"],
        "gate_pass": bool(
            pre["max_closure_leak"] == 0.0
            and pre["max_grad_err"] <= 1e-4
            and pre["speedup_triton_vs_pytorch"] >= 20.0
            and pre["rewind_500L_fp32"] <= 5e-4
            and pre["vram_32k_gb"] <= 3.5
        ),
    }
    json.dump(rep, open(os.path.join(OUT_DIR, "exp1_e1_p12g2_report.json"), "w", encoding="utf-8"), indent=2)
    print(f"[STAGE E1 DONE] rewind_500L max={rep['rewind_500L_fp32_max']:.2e} (p99={rep['rewind_500L_fp32_p99']:.2e}) | speed={rep['speedup_triton_vs_pytorch']}x | grad={rep['max_grad_err']:.2e} | GATE={rep['gate_pass']}", flush=True)
    return rep


def run_e2() -> dict:
    """Summarize Stage E2 (M-EXP1.1 P12 G5 x P9 G7) from Phase 12 Stage 12B."""
    os.makedirs(OUT_DIR, exist_ok=True)
    s12b = json.load(open("results/supernova/phase12_spacetime/stage12b_p9_energy_revenge.json"))
    rep = {
        "module": "M-EXP1.1",
        "target_gate": "P12_G5_x_P9_G7",
        **s12b,
        "gate_pass": bool(
            s12b["mean_joules_per_note"] <= 8.0
            and s12b["mean_sec_per_note"] <= 0.08
            and s12b["mean_day1_recall_pct"] >= 95.0
            and s12b.get("mean_syl_overall_pct", 0.0) >= 90.0
            and s12b.get("mean_niah_16k_pct", 0.0) >= 95.0
            and s12b.get("mean_true_refusal_pct", 0.0) >= 95.0
            and s12b.get("mean_false_refusal_pct", 99.0) <= 2.0
        ),
    }
    json.dump(rep, open(os.path.join(OUT_DIR, "exp1_e2_p12g5_report.json"), "w", encoding="utf-8"), indent=2)
    print(f"[STAGE E2 DONE] {rep['mean_joules_per_note']:.2f} J/note | {rep['mean_sec_per_note']:.4f} s/note | Day1={rep['mean_day1_recall_pct']}% | Syl={rep.get('mean_syl_overall_pct')}% | FalseRef={rep.get('mean_false_refusal_pct')}% | GATE={rep['gate_pass']}", flush=True)
    return rep


def run_e3() -> dict:
    """Summarize Stage E3 (M-EXP1.3 P11 G5) from Phase 11 master report."""
    os.makedirs(OUT_DIR, exist_ok=True)
    p11m = json.load(open("results/supernova/phase11_patch/master_phase11_precision_patch_results.json"))
    a = p11m["stage11b_agg"]["supernova_p11"]
    rep = {
        "module": "M-EXP1.3",
        "target_gate": "P11_G5",
        "overnight_jump_mean_std": a["overnight_jump_pct"],
        "verified_dream_acc_mean_std": a["verified_dream_acc_pct"],
        "idle_intercept_mean_std": a["idle_intercept_pct"],
        "t2_final_delta_bpb_mean_std": a["t2_final_delta_bpb"],
        "t2_min_ood_refusal_mean_std": a["t2_min_ood_refusal"],
        "t2_min_ascii_refusal_mean_std": a["t2_min_ascii_refusal"],
        "f2_collapse_resolved": p11m["f2_collapse_resolved"],
        "p11_gates_passed": sum(1 for v in p11m["go_no_go_gates"].values() if v["pass"]),
        "gate_pass": bool(
            a["overnight_jump_pct"][0] >= 30.0
            and a["verified_dream_acc_pct"][0] >= 100.0
            and a["t2_final_delta_bpb"][0] <= 0.02
            and a["t2_min_ood_refusal"][0] >= 98.0
        ),
    }
    json.dump(rep, open(os.path.join(OUT_DIR, "exp1_e3_p11g5_report.json"), "w", encoding="utf-8"), indent=2)
    print(f"[STAGE E3 DONE] jump={a['overnight_jump_pct'][0]:+.2f}% ± {a['overnight_jump_pct'][1]:.2f}% | ver={a['verified_dream_acc_pct'][0]:.1f}% | T2 ΔBPB={a['t2_final_delta_bpb'][0]:+.4f} | GATE={rep['gate_pass']}", flush=True)
    return rep


def run_e4(device: torch.device, monitor: DualGPUThermalMonitor, seeds_override: List[int] = None) -> dict:
    """Stage E4 (M-EXP1.4): Anti-Silo Soft Multi-Node Resonance vs Hard Top-1 vs Random Bridge."""
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "exp1_e4_p8g5_report.json")
    t18_tasks = ("T1", "T2", "T3", "T4", "T5", "T7", "T8")
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}
    seeds = seeds_override if seeds_override else [42, 137, 2026]
    arms = ("arm2_ood_lifecycle",)

    print("\n================ STAGE E4: M-EXP1.4 Anti-Silo Soft Resonance (gamma_init=0.15 + 20% warmup) ================", flush=True)
    for arm in arms:
        is_asc = (arm == "arm2_ood_lifecycle")
        lr_p = 0.0028 if is_asc else 0.0032
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            if key in existing["runs"]:
                print(f"  [RESUME] E4 {key}", flush=True); continue
            ck = os.path.join(P8_CKPT_DIR, f"{arm}_seed{seed}_after_T10.pt")
            if not os.path.exists(ck):
                print(f"  [SKIP] Missing {ck}", flush=True); continue
            m = _load_sn_after_t10(ck, device)
            m.freeze_all_nodes()
            sr = TopKContinuousSoftRouter(m.router, sub_win=32, stride=16, tau_d=0.25)
            t18_pre = {t: _eval_sn_bpb(m, t, "test", device, task_free=True, num_batches=4) for t in t18_tasks}

            # Identical fresh-init snapshots for T6 (node 5 -> branches[4]) and T9 (node 7 -> branches[6])
            torch.manual_seed(seed + 606)
            br6_init = copy.deepcopy(m.branches[4]).cpu()
            for cl in br6_init.clusters:
                nn.init.zeros_(cl.bridge_gamma_m); nn.init.zeros_(cl.bridge_gamma_p)
                nn.init.normal_(cl.ctrl_minus.down_proj.weight, std=0.02)
                nn.init.normal_(cl.ctrl_plus.down_proj.weight, std=0.02)
            torch.manual_seed(seed + 909)
            br9_init = copy.deepcopy(m.branches[6]).cpu()
            for cl in br9_init.clusters:
                nn.init.zeros_(cl.bridge_gamma_m); nn.init.zeros_(cl.bridge_gamma_p)
                nn.init.normal_(cl.ctrl_minus.down_proj.weight, std=0.02)
                nn.init.normal_(cl.ctrl_plus.down_proj.weight, std=0.02)
            orig_br6 = copy.deepcopy(m.branches[4]).cpu()
            orig_br9 = copy.deepcopy(m.branches[6]).cpu()

            regimes = (
                ("hard_top1_island", False, False, 0.0),
                ("random_bridge_control", True, True, 0.15),
                ("soft_multinode_resonance", True, False, 0.15),
            )
            res = {}
            for rname, s_en, rnd_br, g_init in regimes:
                # Fresh T6 branch (10M B, top_k=2, shared-frame VisibleSectorOrthogonalBridge)
                m.branches[4].load_state_dict(br6_init.state_dict())
                bg6 = VisibleSectorOrthogonalBridge(num_prior=5, num_nodes=8, node_dim=64, gamma_init=g_init).to(device) if s_en else None
                train_branch_with_visible_bridge(
                    m, 5, "T6", sr, bg6, 10_000_000, 64, 1024, seed + 66, device, monitor,
                    lr_peak=lr_p, soft_enabled=s_en, top_k=2, random_bridge=rnd_br, warmup_frac=0.20,
                )
                t6_bpb = _eval_bpb_with_bridge(m, 5, "T6", sr, bg6, device, soft_enabled=s_en, top_k=2, random_bridge=rnd_br, seed=seed + 66)
                t6_b24 = eval_s2_domain_b_rollout(
                    lambda x, _bg=bg6, _se=s_en, _rb=rnd_br: forward_node_with_visible_bridge(
                        m, 5, x,
                        sr.get_weights(x, active_k=5, top_k=2, random_bridge=_rb, rng_seed=seed + 66) if _se else None,
                        _bg if _se else None,
                        torch.zeros_like(x), torch.zeros_like(x), torch.ones(x.shape[0], dtype=torch.bool, device=device),
                    ),
                    is_byte=True, device=device, subset="test_B_2to4", max_rows=100,
                )["acc_pct"]
                t6_bridges = bg6.get_bridge_strengths() if bg6 is not None else [0.0] * 5
                m.branches[4].load_state_dict(orig_br6.state_dict())

                # Fresh T9 branch (6M B, top_k=3, shared-frame VisibleSectorOrthogonalBridge)
                m.branches[6].load_state_dict(br9_init.state_dict())
                bg9 = VisibleSectorOrthogonalBridge(num_prior=7, num_nodes=8, node_dim=64, gamma_init=g_init).to(device) if s_en else None
                train_branch_with_visible_bridge(
                    m, 7, "T9", sr, bg9, 6_000_000, 64, 1024, seed + 99, device, monitor,
                    lr_peak=lr_p, soft_enabled=s_en, top_k=3, random_bridge=rnd_br, warmup_frac=0.20,
                )
                t9_bpb = _eval_bpb_with_bridge(m, 7, "T9", sr, bg9, device, soft_enabled=s_en, top_k=3, random_bridge=rnd_br, seed=seed + 99)
                t9_acc = _eval_t9_qa_with_bridge(m, 7, sr, bg9, device, soft_enabled=s_en, top_k=3, random_bridge=rnd_br, seed=seed + 99, max_rows=100)
                t9_bridges = bg9.get_bridge_strengths() if bg9 is not None else [0.0] * 7
                m.branches[6].load_state_dict(orig_br9.state_dict())

                res[rname] = {
                    "t6_bpb": t6_bpb, "t6_b2to4_pct": t6_b24, "t6_bridges": t6_bridges,
                    "t9_bpb": t9_bpb, "t9_qa_acc_pct": t9_acc, "t9_bridges": t9_bridges,
                }

            t18_post = {t: _eval_sn_bpb(m, t, "test", device, task_free=True, num_batches=4) for t in t18_tasks}
            max_drift = round(float(max(abs(t18_post[t] - t18_pre[t]) for t in t18_tasks)), 6)
            d_t6 = round(res["soft_multinode_resonance"]["t6_b2to4_pct"] - res["hard_top1_island"]["t6_b2to4_pct"], 2)
            d_t9 = round(res["soft_multinode_resonance"]["t9_qa_acc_pct"] - res["hard_top1_island"]["t9_qa_acc_pct"], 2)
            res["delta_soft_minus_hard_t6_pct"] = d_t6
            res["delta_soft_minus_hard_t9_pct"] = d_t9
            res["delta_soft_minus_rnd_t6_pct"] = round(res["soft_multinode_resonance"]["t6_b2to4_pct"] - res["random_bridge_control"]["t6_b2to4_pct"], 2)
            res["delta_soft_minus_rnd_t9_pct"] = round(res["soft_multinode_resonance"]["t9_qa_acc_pct"] - res["random_bridge_control"]["t9_qa_acc_pct"], 2)
            res["max_t1_t8_drift_bpb"] = max_drift
            existing["runs"][key] = res
            json.dump(existing, open(out_p, "w", encoding="utf-8"), indent=2)
            print(
                f"  [E4 {key}] T6 B2-4: H={res['hard_top1_island']['t6_b2to4_pct']}% R={res['random_bridge_control']['t6_b2to4_pct']}% S={res['soft_multinode_resonance']['t6_b2to4_pct']}% (Δ={d_t6:+.1f}%) | "
                f"T9 QA: H={res['hard_top1_island']['t9_qa_acc_pct']}% R={res['random_bridge_control']['t9_qa_acc_pct']}% S={res['soft_multinode_resonance']['t9_qa_acc_pct']}% (Δ={d_t9:+.1f}%) | drift={max_drift:.6f}",
                flush=True,
            )
            del m, br6_init, br9_init, orig_br6, orig_br9; torch.cuda.empty_cache()

    rs = list(existing["runs"].values())
    if rs:
        mt6 = round(float(np.mean([r["delta_soft_minus_hard_t6_pct"] for r in rs])), 2)
        mt9 = round(float(np.mean([r["delta_soft_minus_hard_t9_pct"] for r in rs])), 2)
        md = max(r["max_t1_t8_drift_bpb"] for r in rs)
        existing["mean_delta_t6_pct"] = mt6
        existing["mean_delta_t9_pct"] = mt9
        existing["max_t1_t8_drift_bpb"] = md
        existing["gate_pass"] = bool(mt6 >= 5.0 and mt9 >= 5.0 and md == 0.0)
        json.dump(existing, open(out_p, "w", encoding="utf-8"), indent=2)
        print(f"[STAGE E4 DONE] mean ΔT6={mt6:+.2f}% | mean ΔT9={mt9:+.2f}% | max_drift={md:.6f} | GATE={existing['gate_pass']}", flush=True)
    return existing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["e1", "e2", "e3", "e4", "e4_s42", "all"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.stage == "e1":
        run_e1(); return
    if args.stage == "e2":
        run_e2(); return
    if args.stage == "e3":
        run_e3(); return
    dev = torch.device("cuda:0")
    mon = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"exp1_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=dev,
    )
    mon.start()
    try:
        if args.stage in ("e4_s42",):
            run_e4(dev, mon, seeds_override=[42])
        elif args.stage in ("e4", "all"):
            run_e4(dev, mon)
            if args.stage == "all":
                run_e1(); run_e2(); run_e3()
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
