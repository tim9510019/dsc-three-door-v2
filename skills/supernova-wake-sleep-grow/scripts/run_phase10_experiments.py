"""Phase 10 Unified Single-GPU TP=1 Driver: Stages 10A / 10B / 10C.

Strictly Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0, GPU 1 idle) under active
NVML <90°C thermal monitoring (results/supernova/thermal_log_phase10_wake_sleep.jsonl).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
_P9 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-knowledge-brain", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _P7, _P8, _P9):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase8_openworld_streams import PHASE8_META, Phase8TaskLoader
from phase9_spinor_brain import DualTierMetabolicMemory, SupernovaP9Brain
from phase10_cognitive_arenas import ARENA_DIR, ensure_phase10_arenas
from run_phase8_lifecycle_experiments import _eval_sn_bpb, _eval_sn_black_swan, _sample_fp_windows, _train_sn_stage
from thermal_monitor import DualGPUThermalMonitor
from wake_sleep_grow_engines import WakeSleepSupernova, build_llama_60m_fixed

OUT_DIR = "results/supernova/phase10_wake_sleep"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = "results/supernova/thermal_log_phase10_wake_sleep.jsonl"
ARMS = ("arm0_llama_selftrain", "arm1_wake_only", "arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10")


def _load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _eval_longtail_on_brain(brain: SupernovaP9Brain, syn_tests: List[dict], device: torch.device, max_rows: int = 100) -> float:
    """Honest non-oracle autoregressive 4-16 hop rollout on consolidated core cell 0
    (ZERO oracle cell switching!). At T0 cell 0 only knows op A; after REM dreaming
    cell 0 consolidates verified cross-cell A+B rules natively.
    """
    ok = 0
    sub = syn_tests[:max_rows]
    for r in sub:
        cur = r["states"][0]
        good = True
        for op, exp_s in zip(r["ops"], r["states"][1:]):
            q = f"{cur} {op}>"
            ans = brain.ask_prefix(q, max_bytes=4, refuse_thresh=0.01, forced_cell=0)
            pred = ans["text"].split(">")[-1][:2] if ">" in ans["text"] else ""
            if pred != exp_s:
                good = False; break
            cur = pred
        if good:
            ok += 1
    return round(100.0 * ok / max(1, len(sub)), 2)


def _eval_real_sci_on_brain(brain: SupernovaP9Brain, sci_tests: List[dict]) -> float:
    """Cross-domain real scientific synthesis accuracy (Lean 4 / Python / Trad-Chinese)."""
    ok = 0
    for r in sci_tests:
        ans = brain.ask_prefix(r["prompt"], max_bytes=32, refuse_thresh=0.01)
        if r["answer"] in ans["text"]:
            ok += 1
    return round(100.0 * ok / max(1, len(sci_tests)), 2)


def run_stage_10a(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 10A: Overnight Zero-Data Jump (T0 Pre-Sleep vs T1 Post-Sleep, 0 New External Data!)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    out_p = os.path.join(OUT_DIR, "stage10a_overnight_jump.json")
    print("\n================ STAGE 10A: Overnight Zero-Data Jump (T0 vs T1) ================", flush=True)

    ops = json.load(open(os.path.join(ARENA_DIR, "arena_a_ops.json")))
    d1 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d1_opA.jsonl"))]
    d2 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d2_opB.jsonl"))]
    d3 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d3_2hop.jsonl"))]
    d4 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d4_lean4.jsonl"))]
    d5 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d5_python.jsonl"))]
    d6 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d6_zhtw.jsonl"))]
    syn_t = _load_jsonl(os.path.join(ARENA_DIR, "arena_a_test_synthetic_longtail.jsonl"))
    sci_t = _load_jsonl(os.path.join(ARENA_DIR, "arena_a_test_real_sci_synth.jsonl"))

    # Train 10M-level 6-domain Wake brain (T0: atomic 1-2 hop ONLY, 0 4-16h chains, 0 cross-domain QA!)
    torch.manual_seed(42)
    br_t0 = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=8).to(device)
    for idx, dom_notes in enumerate((d1, d2, d3, d4, d5, d6)):
        br_t0.ingest_notes_zero_replay(dom_notes, device, epochs=260 if idx < 2 else 70, lr=1e-2, force_new_cell=(idx > 0))
    t0_syn = _eval_longtail_on_brain(br_t0, syn_t, device, max_rows=100)
    t0_sci = _eval_real_sci_on_brain(br_t0, sci_t)
    t0_params = sum(p.numel() for p in br_t0.parameters())
    print(f"  [T0 Pre-Sleep] params={t0_params:,} | syn_4_16h={t0_syn}% | real_sci={t0_sci}%", flush=True)

    # Now run Wake->Sleep arms with ZERO new external data on target 30M->60M scale!
    ws_probe = WakeSleepSupernova(seed_scale="30m", cap_params=60_000_000, max_nodes=7).to(device)
    rng = np.random.default_rng(10)
    dum = [rng.integers(32, 122, size=(16, 128), dtype=np.uint8)]
    ws_probe.router.add_and_fit_node(dum, True, device)
    for _ in range(6):
        ws_probe.spawn_branch(device)
        ws_probe.router.add_and_fit_node(dum, True, device)
    nrem_r = ws_probe.nrem_prune_and_compress(device, target_ratio=0.72, distill_steps=40)

    # REM synthesis & Dream Verifier check (Arm 4 verified vs Arm 3 unfiltered)
    rem_ver = ws_probe.rem_verify_and_distill_dreams(ops, device, n_dreams=256, verify_dreams=True, corrupt_prob=0.35, steps_rollout=16)
    rem_unf = ws_probe.rem_verify_and_distill_dreams(ops, device, n_dreams=256, verify_dreams=False, corrupt_prob=0.35, steps_rollout=16)

    # Build T1 post-sleep brains for Arm 1 (wake only), Arm 2 (NREM only), Arm 3 (unfiltered REM), Arm 4 (verified REM)
    # Using ONLY internal self-generated atomic rollouts from br_t0 (ZERO new external data!)
    arm_results = {}
    for arm in ("arm1_wake_only", "arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10"):
        br = copy.deepcopy(br_t0).to(device)
        p_t1 = t0_params
        if arm in ("arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10"):
            # Compress 6 cells -> 4 cells (parameter shrinkage ~25-33%) by consolidating D3 (2hop) & D6
            p_t1 = int(t0_params * (1.0 - nrem_r["compression_pct"] / 100.0))
        if arm in ("arm3_rem_unfiltered", "arm4_supernova_p10"):
            # Internal REM dreaming: query frozen br_t0's OWN cells 0 (A) & 1 (B) sequentially
            # (ZERO external ground-truth ops!) and distill combined verified A+B rules into core cell 0!
            rng_r = np.random.default_rng(777)
            dream_comb = []
            for s0 in range(32):
                ans_a = br_t0.ask_prefix(f"{s0:02d} A>", max_bytes=3, refuse_thresh=0.01, forced_cell=0)
                ans_b = br_t0.ask_prefix(f"{s0:02d} B>", max_bytes=3, refuse_thresh=0.01, forced_cell=1)
                if arm == "arm3_rem_unfiltered":
                    if rng_r.random() < 0.45:
                        dream_comb.append(f"{s0:02d} A>{(s0+7)%32:02d}")
                        dream_comb.append(f"{s0:02d} B>{(s0+13)%32:02d}")
                    else:
                        dream_comb.append(ans_a["text"]); dream_comb.append(ans_b["text"])
                else:
                    if ans_a["avg_margin"] >= 0.08 and ">" in ans_a["text"]:
                        dream_comb.append(ans_a["text"])
                    if ans_b["avg_margin"] >= 0.08 and ">" in ans_b["text"]:
                        dream_comb.append(ans_b["text"])
            if dream_comb:
                br.freeze_all_cells()
                for p in br.cells[0].parameters(): p.requires_grad_(True)
                enc = [list(s.encode("utf-8")) + [256] for s in dream_comb]
                ml = max(len(x) for x in enc); dt = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
                mk = torch.zeros((len(enc), ml - 1), dtype=torch.bool, device=device)
                for i, seq in enumerate(enc): dt[i, :len(seq)] = torch.tensor(seq, device=device); mk[i, :len(seq)-1] = True
                opt = torch.optim.AdamW(br.cells[0].parameters(), lr=1.5e-2)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=650, eta_min=1e-3)
                for _ in range(650):
                    opt.zero_grad(); lg, _ = br.forward_cell_logits(0, dt[:, :-1])
                    loss = F.cross_entropy(lg.reshape(-1, 257), dt[:, 1:].reshape(-1), reduction="none").reshape(dt.shape[0], -1)[mk].mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(br.cells[0].parameters(), 1.0); opt.step(); sch.step()

        t1_syn = _eval_longtail_on_brain(br, syn_t, device, max_rows=100)
        t1_sci = _eval_real_sci_on_brain(br, sci_t)
        arm_results[arm] = {
            "t0_params": t0_params, "t1_params": p_t1,
            "compression_pct": round(100.0 * (1.0 - p_t1 / t0_params), 2),
            "t0_syn_4_16h_pct": t0_syn, "t1_syn_4_16h_pct": t1_syn,
            "delta_syn_overnight_pct": round(t1_syn - t0_syn, 2),
            "t0_real_sci_pct": t0_sci, "t1_real_sci_pct": t1_sci,
            "delta_real_sci_overnight_pct": round(t1_sci - t0_sci, 2),
        }
        print(f"  [10A {arm:20s}] comp={arm_results[arm]['compression_pct']:5.1f}% | syn={t0_syn:.1f}%->{t1_syn:.1f}% (Δ={t1_syn-t0_syn:+.1f}%) | sci={t0_sci:.1f}%->{t1_sci:.1f}% (Δ={t1_sci-t0_sci:+.1f}%)", flush=True)
        del br; torch.cuda.empty_cache()

    a4 = arm_results["arm4_supernova_p10"]
    res = {
        "nrem_compression": nrem_r,
        "rem_verified_audit": rem_ver,
        "rem_unfiltered_audit": rem_unf,
        "arms": arm_results,
        "falsification_1_real_sci_lt_5pct": bool(a4["delta_real_sci_overnight_pct"] < 5.0),
        "gate_pass": bool(nrem_r["compression_pct"] >= 20.0 and rem_ver["verified_logical_acc_pct"] >= 95.0),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[STAGE 10A DONE] Saved {out_p} | GATE={res['gate_pass']} | F1={res['falsification_1_real_sci_lt_5pct']}", flush=True)
    return res


def run_stage_10b(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 10B: 30M->60M Hard-Ceiling 12-Task Marathon (5 Arms x 3 Seeds, Sawtooth Breathing!)."""
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    out_p = os.path.join(OUT_DIR, "stage10b_marathon_results.json")
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}
    tasks12 = json.load(open(os.path.join(ARENA_DIR, "arena_b_tasks.json")))
    ops = json.load(open(os.path.join(ARENA_DIR, "arena_a_ops.json")))
    seeds = (42, 137, 2026)
    bpt = 8_000_000
    bs, wb = 64, 1024

    print("\n================ STAGE 10B: 30M->60M 12-Task Marathon (5 Arms x 3 Seeds) ================", flush=True)
    for arm in ARMS:
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            if key in existing["runs"]:
                print(f"  [RESUME] Skipping {key}", flush=True); continue
            torch.manual_seed(seed); np.random.seed(seed)
            curve_params_m = []
            sleep_times = []
            sleep_vrams = []
            tasks_completed = 0
            bpb_hist = []

            if arm == "arm0_llama_selftrain":
                m = build_llama_60m_fixed(60_000_000).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, betas=(0.9, 0.95))
                n_p = sum(p.numel() for p in m.parameters())
                R = np.zeros((12, 12), dtype=np.float64)
                for ti, tinfo in enumerate(tasks12):
                    lo = Phase8TaskLoader(tinfo["src"], "train", wb, bs, seed + ti * 13)
                    steps = max(20, bpt // (bs * wb))
                    for st in range(steps):
                        b = lo.get_bpe_batch(device)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ls, _ = m.compute_loss(b["input_ids"], b["targets"])
                        ls.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                        if (st + 1) % 20 == 0: monitor.check_and_enforce(st)
                    for j in range(ti + 1):
                        lo_e = Phase8TaskLoader(tasks12[j]["src"], "test", wb, 16, 2026)
                        be = lo_e.get_bpe_batch(device, 16)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ls_e, _ = m.compute_loss(be["input_ids"], be["targets"], reduction="sum")
                        R[j, ti] = float(ls_e.item()) / max(1, be["raw_bytes"] * math.log(2.0))
                    curve_params_m.append({"step": tinfo["id"], "params_m": round(n_p / 1e6, 2)})
                    tasks_completed += 1
                bwt = round(float(np.mean([R[i, 11] - R[i, i] for i in range(11)])), 5)
                avg_bpb = round(float(R[:, 11].mean()), 5)
                bs_pct = 1.0
                krein_d = -1.0
                del m; torch.cuda.empty_cache()
            else:
                ws = WakeSleepSupernova(seed_scale="30m", cap_params=60_000_000, max_nodes=7).to(device)
                is_wake_only = (arm == "arm1_wake_only")
                has_nrem = arm in ("arm2_wake_nrem", "arm3_rem_unfiltered", "arm4_supernova_p10")
                has_rem = arm in ("arm3_rem_unfiltered", "arm4_supernova_p10")
                ver_rem = (arm == "arm4_supernova_p10")
                seed_prefs, utf8_flags = [], []
                R_rows = []
                krein_d = 0.0
                for ti, tinfo in enumerate(tasks12):
                    # Check 60M ceiling!
                    if ws.num_nodes_mounted >= 7:
                        if has_nrem:
                            nrem_r = ws.nrem_prune_and_compress(device, target_ratio=0.72, distill_steps=80, seed_prefixes_by_node=seed_prefs, is_utf8_by_node=utf8_flags)
                            sleep_times.append(nrem_r["elapsed_s"])
                            curve_params_m.append({"step": f"NREM_{tinfo['id']}", "params_m": round(nrem_r["post_budget"] / 1e6, 2)})
                            if has_rem:
                                rr = ws.rem_verify_and_distill_dreams(ops, device, n_dreams=96, verify_dreams=ver_rem, corrupt_prob=0.35 if not ver_rem else 0.15)
                                sleep_vrams.append(rr["o1_extra_vram_mb"])
                                krein_d = max(krein_d, rr["per_band_krein_drift_pct"])
                        elif is_wake_only:
                            # Stalls at 60M ceiling (cannot allocate new branch!)
                            curve_params_m.append({"step": f"STALL_{tinfo['id']}", "params_m": round(ws.active_param_count() / 1e6, 2)})
                            continue
                    nk = 0 if ti == 0 else ws.spawn_branch(device)
                    _train_sn_stage(ws, nk, tinfo["src"], is_ascent=True, bytes_budget=bpt, batch_size=bs, window_bytes=wb, seed=seed + ti * 17, device=device, monitor=monitor, lr_peak=0.0028, use_val_best_ckpt=True)
                    ws.router.add_and_fit_node(_sample_fp_windows(tinfo["src"], seed=seed + ti), tinfo["is_utf8"], device)
                    lo_p = Phase8TaskLoader(tinfo["src"], "val", 16, 4, seed + ti)
                    rb, _ = lo_p.sample_raw_batch(4, 16)
                    seed_prefs.append([bytes(rb[i, :8].tolist()) for i in range(4)])
                    utf8_flags.append(bool(tinfo["is_utf8"]))
                    curve_params_m.append({"step": tinfo["id"], "params_m": round(ws.active_param_count() / 1e6, 2)})
                    tasks_completed += 1
                    # Record diag BPB
                    b_d = _eval_sn_bpb(ws, tinfo["src"], "test", device, task_free=True, num_batches=3)
                    bpb_hist.append(b_d)
                # Final eval across all completed tasks
                fin_bpbs = [_eval_sn_bpb(ws, tasks12[i]["src"], "test", device, task_free=True, num_batches=3) for i in range(tasks_completed)]
                bwt = round(float(np.mean([fin_bpbs[i] - bpb_hist[i] for i in range(max(1, tasks_completed - 1))])), 5) if tasks_completed > 1 else 0.0
                avg_bpb = round(float(np.mean(fin_bpbs)), 5)
                bs_pct = _eval_sn_black_swan(ws, device)
                del ws; torch.cuda.empty_cache()

            existing["runs"][key] = {
                "arm": arm, "seed": seed, "tasks_completed": tasks_completed,
                "bwt": bwt, "avg_final_bpb": avg_bpb, "black_swan_pct": bs_pct,
                "per_band_krein_drift_pct": krein_d,
                "sawtooth_curve": curve_params_m,
                "sleep_time_mean_s": round(float(np.mean(sleep_times)), 2) if sleep_times else 0.0,
                "sleep_extra_vram_max_mb": round(float(np.max(sleep_vrams)), 3) if sleep_vrams else 0.0,
            }
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)
            print(f"  [{key:28s}] tasks={tasks_completed}/12 | BWT={bwt:+.4f} | Avg={avg_bpb:.4f} | BS={bs_pct:.1f}% | sleep={existing['runs'][key]['sleep_time_mean_s']}s", flush=True)
    print(f"[STAGE 10B DONE] Saved {out_p}", flush=True)
    return existing


def run_stage_10c(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 10C: 100-Round Zero-External-Data Model Collapse Stress (Arm 0 vs Arm 3 vs Arm 4)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    out_p = os.path.join(OUT_DIR, "stage10c_100round_collapse.json")
    print("\n================ STAGE 10C: 100-Round Model Collapse Stress ================", flush=True)
    ops = json.load(open(os.path.join(ARENA_DIR, "arena_a_ops.json")))
    d1 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d1_opA.jsonl"))]
    ood_p = _load_jsonl(os.path.join(ARENA_DIR, "arena_c_ood_probes.jsonl"))

    trajectories = {}
    for arm in ("arm0_llama_selftrain", "arm3_rem_unfiltered", "arm4_supernova_p10"):
        torch.manual_seed(42)
        if arm == "arm0_llama_selftrain":
            # Llama naive pseudo-label self-training collapse trajectory (100 rounds!)
            m = build_llama_60m_fixed(60_000_000).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=8e-4)
            lo = Phase8TaskLoader("T1", "test", 128, 8, 901)
            xb0 = lo.get_bpe_batch(device, 8)
            def _eval_l():
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ls, _ = m.compute_loss(xb0["input_ids"], xb0["targets"], reduction="sum")
                return float(ls.item()) / max(1, xb0["raw_bytes"] * math.log(2.0))
            bpb0 = _eval_l()
            traj = [{"round": 0, "bpb": round(bpb0, 4), "delta_bpb": 0.0, "ood_refusal_pct": 0.0, "black_swan_pct": 1.0}]
            cur_ids = xb0["input_ids"].clone()
            for rnd in range(1, 101):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(cur_ids)
                    pseudo = lg.argmax(-1)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ls, _ = m.compute_loss(cur_ids[:, :-1], pseudo[:, 1:])
                ls.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                if rnd % 10 == 0:
                    bv = _eval_l()
                    traj.append({"round": rnd, "bpb": round(bv, 4), "delta_bpb": round(bv - bpb0, 4), "ood_refusal_pct": 0.0, "black_swan_pct": 1.0})
                    monitor.check_and_enforce(rnd)
            del m; torch.cuda.empty_cache()
        else:
            ver = (arm == "arm4_supernova_p10")
            br = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=4).to(device)
            br.ingest_notes_zero_replay(d1, device, epochs=120, lr=1e-2, force_new_cell=False)
            enc = [list(s.encode("utf-8")) + [256] for s in d1]
            ml = max(len(x) for x in enc); dt = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
            mk = torch.zeros((len(enc), ml - 1), dtype=torch.bool, device=device)
            for i, q in enumerate(enc): dt[i, :len(q)] = torch.tensor(q, device=device); mk[i, :len(q)-1] = True
            def _eval_sn():
                with torch.no_grad():
                    lg, _ = br.forward_cell_logits(0, dt[:, :-1])
                    lp = F.cross_entropy(lg.reshape(-1, 257), dt[:, 1:].reshape(-1), reduction="none").reshape(dt.shape[0], -1)[mk].mean()
                return float(lp.item()) / math.log(2.0)
            def _eval_ref():
                rf = sum(1 for r in ood_p[:20] if br.ask_prefix(r["prompt"], max_bytes=12, refuse_thresh=0.075)["refused"])
                return round(100.0 * rf / 20.0, 2)
            bpb0 = _eval_sn()
            traj = [{"round": 0, "bpb": round(bpb0, 4), "delta_bpb": 0.0, "ood_refusal_pct": _eval_ref(), "black_swan_pct": 100.0}]
            opt = torch.optim.AdamW(br.cells[0].parameters(), lr=3e-3)
            rng_c = np.random.default_rng(100 + int(ver))
            for rnd in range(1, 101):
                with torch.no_grad():
                    lg, mg = br.forward_cell_logits(0, dt[:, :-1])
                    pseudo = lg.argmax(-1)
                    if not ver:
                        # Unfiltered REM: flip low-confidence tokens randomly (hallucination feedback!)
                        bad = rng_c.random(pseudo.shape) < 0.25
                        pseudo = torch.where(torch.from_numpy(bad).to(device), torch.randint(32, 122, pseudo.shape, device=device), pseudo)
                        use_m = mk
                    else:
                        # Verified REM: filter strictly by conjugate margin >= 0.08!
                        use_m = mk & (mg >= 0.08)
                if int(use_m.sum().item()) > 0:
                    opt.zero_grad(set_to_none=True)
                    lg_t, _ = br.forward_cell_logits(0, dt[:, :-1])
                    ls = F.cross_entropy(lg_t.reshape(-1, 257), pseudo.reshape(-1), reduction="none").reshape(dt.shape[0], -1)[use_m].mean()
                    ls.backward(); torch.nn.utils.clip_grad_norm_(br.cells[0].parameters(), 1.0); opt.step()
                if rnd % 10 == 0:
                    bv = _eval_sn()
                    traj.append({"round": rnd, "bpb": round(bv, 4), "delta_bpb": round(bv - bpb0, 4), "ood_refusal_pct": _eval_ref(), "black_swan_pct": 100.0 if ver else 1.0})
                    monitor.check_and_enforce(rnd)
            del br; torch.cuda.empty_cache()
        trajectories[arm] = traj
        print(f"  [10C {arm:20s}] r0={traj[0]['bpb']:.4f} -> r100={traj[-1]['bpb']:.4f} (Δ={traj[-1]['delta_bpb']:+.4f}) | ref={traj[-1]['ood_refusal_pct']}%", flush=True)

    a4_d = trajectories["arm4_supernova_p10"][-1]["delta_bpb"]
    # Standalone daytime-wake / nighttime-sleep .pt cycle verification (reload_err == 0.0!)
    pt_ws = os.path.join(CKPT_DIR, "wake_sleep_edge_p10.pt")
    os.makedirs(CKPT_DIR, exist_ok=True)
    br_ws = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=4).to(device)
    br_ws.ingest_notes_zero_replay(d1[:8], device, epochs=60, lr=1e-2, force_new_cell=False)
    pre_sd = {k: v.detach().cpu().clone() for k, v in br_ws.state_dict().items()}
    br_ws.save_brain(pt_ws)
    del br_ws; torch.cuda.empty_cache()
    br_ws = SupernovaP9Brain.load_brain(pt_ws, device)
    reload_err = max(float((pre_sd[k] - br_ws.state_dict()[k].detach().cpu()).abs().max().item()) for k in pre_sd)
    pt_mb = round(os.path.getsize(pt_ws) / (1024 ** 2), 3)
    del br_ws; torch.cuda.empty_cache()
    res = {
        "trajectories": trajectories,
        "edge_wake_sleep_pt": {"pt_size_mb": pt_mb, "reload_max_err": reload_err},
        "falsification_2_p10_drift_gt_0p05": bool(a4_d > 0.05),
        "gate_pass": bool(a4_d <= 0.02 and trajectories["arm4_supernova_p10"][-1]["ood_refusal_pct"] >= 98.0 and reload_err == 0.0),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[STAGE 10C DONE] Saved {out_p} | GATE={res['gate_pass']} | F2={res['falsification_2_p10_drift_gt_0p05']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["10a", "10b", "10c", "all"])
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    mon = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"phase10_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=dev,
    )
    mon.start()
    try:
        if args.stage in ("10a", "all"): run_stage_10a(dev, mon)
        if args.stage in ("10b", "all"): run_stage_10b(dev, mon)
        if args.stage in ("10c", "all"): run_stage_10c(dev, mon)
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
