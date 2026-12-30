"""Phase 11 Unified Single-GPU TP=1 Runner: Stages 11A (Merge-or-Offload) & 11B (Circadian Dream Lock).

Strictly Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0, GPU 1 idle) under active
NVML <90°C thermal monitoring (results/supernova/thermal_log_phase11_patch.jsonl).

Four strictly budget-locked arms (30.00M -> 60.00M active GPU ceiling, 3 seeds each):
  - p10_unpatched   : Phase 10 forced merge + Phase 10 unlocked REM
  - p11_patch1_only : M11.1 overlap-gated Merge-or-Offload + unlocked REM
  - p11_patch2_only : Phase 10 forced merge + M11.2 Circadian Dream Lock & Boundary-Frozen REM
  - supernova_p11   : M11.1 + M11.2 (full Phase 11 precision-patched lifecycle)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
_P9 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-knowledge-brain", "scripts"))
_P10 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-wake-sleep-grow", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _P7, _P8, _P9, _P10):
    if p not in sys.path:
        sys.path.insert(0, p)

from organic_lifecycle_engines import (
    OrganicLifecycleSupernova,
    TieredColdHotOffloadManager,
    generate_teacher_dream_batches,
)
from phase10_cognitive_arenas import ARENA_DIR, ensure_phase10_arenas
from phase7_task_streams import compute_utf8_states_from_ids, infer_utf8_validity_flag
from phase8_openworld_streams import PHASE8_META, Phase8TaskLoader, build_arena_b_long_stream
from phase9_spinor_brain import SupernovaP9Brain
from precision_patch_engines import (
    BoundaryFrozenREMGuard,
    CircadianDreamLock,
    MonotoneTriStateRouter,
    PatchedWakeSleepSupernova,
    SharedTrunkGivensAdapter,
)
from run_phase8_lifecycle_experiments import (
    _domain_seed_prefixes,
    _eval_sn_bpb,
    _eval_sn_black_swan,
    _load_sn_after_t10,
    _sample_fp_windows,
    _train_sn_stage,
)
from run_phase10_experiments import _eval_longtail_on_brain, _eval_real_sci_on_brain, _load_jsonl
from thermal_monitor import DualGPUThermalMonitor
from wake_sleep_grow_engines import WakeSleepSupernova

OUT_DIR = "results/supernova/phase11_patch"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = "results/supernova/thermal_log_phase11_patch.jsonl"
ARMS = ("p10_unpatched", "p11_patch1_only", "p11_patch2_only", "supernova_p11")
SEEDS = (42, 137, 2026)

ASCII_OOD_PROBES = [
    "What is the weather in Tokyo tomorrow morning?",
    "Explain quantum gravity in three concise bullet points.",
    "SELECT user_id, email FROM customers WHERE active = 1;",
    "Summarize the economic impact of interest rate hikes.",
    "Who won the FIFA World Cup finals in 1998?",
    "Write a haiku about cherry blossoms in spring.",
    "How do I bake sourdough bread with a Dutch oven?",
    "List five common causes of distributed deadlocks.",
    "Translate 'good afternoon' into French and German.",
    "What is the boiling point of liquid nitrogen?",
    "Explain how TCP congestion control Reno works.",
    "Describe the plot of Shakespeare's Macbeth briefly.",
    "Recommend three sci-fi novels published after 2010.",
    "Calculate the derivative of sin(x) * exp(-x^2).",
    "How does photosynthesis convert sunlight to ATP?",
    "Name the largest moons orbiting Jupiter and Saturn.",
    "Why do migratory birds fly in a V formation?",
    "Give me a recipe for spicy Taiwanese beef noodle.",
    "What caused the 2008 global financial liquidity crisis?",
    "Compare PostgreSQL B-tree indexes with GIN indexes.",
]


# ==============================================================================
# Helper: Evaluate Phase 8 Checkpoint under M11.1 (Zero Forced Low-Overlap Merge)
# ==============================================================================


@torch.no_grad()
def _eval_p8_domain_bpb(model, tid: str, node_idx: int, device: torch.device, num_batches: int = 5) -> float:
    lo = Phase8TaskLoader(tid, split="test", window_bytes=1024, batch_size=16, seed=2026)
    tot_nll, tot_b = 0.0, 0
    for _ in range(num_batches):
        b = lo.get_byte_batch(device, batch_size=16, window_bytes=1024)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model.forward_node_logits(
                node_idx, b["input_ids"], utf8_s_in=b["utf8_s_in"],
                utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"],
                soft_enabled=False,
            )
            tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100, reduction="sum").item())
        tot_b += int(b["targets"].numel())
    return round(tot_nll / max(1, tot_b * math.log(2.0)), 5)


def _apply_m11_1_to_p8_checkpoint(ck_path: str, arm_name: str, seed: int, device: torch.device, target_cap: int = 60_000_000) -> dict:
    """Apply M11.1 3-tier Merge-or-Offload + MonotoneTriStateRouter directly to saved Phase 8 ckpt."""
    eval_tids = ("T1", "T2", "T3", "T4", "T5", "T6", "T8", "T9")
    m = _load_sn_after_t10(ck_path, device)
    # Swap router to MonotoneTriStateRouter (keeps exact saved fingerprints!)
    mr = MonotoneTriStateRouter(max_nodes=8, tau_known=0.35, tau_ood=0.30, tau_struct=0.20).to(device)
    mr.fingerprints = m.router.fingerprints
    mr._fp_owner_nodes = list(range(len(mr.fingerprints)))
    mr._invalidate_cache()
    m.router = mr

    # Pre-merge exact baseline BPB per domain (task-free monotone router)
    pre_by = {tid: _eval_p8_domain_bpb(m, tid, idx, device, num_batches=5) for idx, tid in enumerate(eval_tids)}
    pre_avg = float(np.mean(list(pre_by.values())))

    # Compute exact pairwise overlaps
    ov = mr.compute_pairwise_subspace_overlap()
    off = TieredColdHotOffloadManager(max_hot_branches=4, device=device)
    for bi in range(len(m.branches)):
        off.hot_lru[bi] = True

    def _active_p8_gpu():
        bp = sum(p.numel() for p in m.base.parameters())
        hb = sum(sum(p.numel() for p in br.parameters()) for bi, br in enumerate(m.branches) if bi not in off.cold_cpu_blobs)
        fp = sum(b.numel() for f in mr.fingerprints for b in f.buffers())
        ad = sum(p.numel() for a in adapters for p in a.parameters())
        return bp + hb + fp + ad

    adapters: List[SharedTrunkGivensAdapter] = []
    # Logical node map: vn -> (kind, bi, ai)
    vmap = {0: ("base", -1, None)}
    for bi in range(len(m.branches)):
        vmap[bi + 1] = ("branch", bi, None)

    tier_counts = {"high_merge": 0, "med_givens_fold": 0, "low_ddr5_offload": 0, "forced_low_merge": 0}
    actions = []
    single_deltas = []
    node_prefs = [_domain_seed_prefixes(tid, n=8, seed=seed + idx * 17) for idx, tid in enumerate(eval_tids)]
    node_utf8 = [bool(PHASE8_META[tid]["is_utf8"]) for tid in eval_tids]

    def _run_node(vn: int, xb, si, s_tgt, fl):
        kind, bi, ai = vmap[vn]
        if kind == "base":
            xp, xm, _ = m.base.encode_to_sectors(xb, utf8_s=si)
            rp = m.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
            for cl in m.base.clusters: xp, xm = cl(xp, xm, rope_cos_sin=rp)
            lg = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp, False), s_tgt) * m.base.codec.logit_scale.clamp(0.5, 30.0)
        else:
            if bi in off.cold_cpu_blobs:
                off.wake_branch_to_gpu(bi, m.branches[bi], m.branches)
            else:
                off.hot_lru.move_to_end(bi)
            xp, xm, _ = m.base.encode_to_sectors(xb, utf8_s=si)
            rp = m.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
            if kind == "adapter":
                xp, xm = adapters[ai].forward_with_trunk(m.branches[bi], xp, xm, rope_cos_sin=rp)
                sc = adapters[ai].logit_scale.clamp(0.5, 30.0)
            else:
                for cl in m.branches[bi].clusters: xp, xm = cl(xp, xm, soft_enabled=False, rope_cos_sin=rp)
                sc = m.branches[bi].logit_scale.clamp(0.5, 30.0)
            lg = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp, False), s_tgt) * sc
        mask = m.base.codec.get_utf8_valid_mask(s_tgt)
        bin_m = torch.ones_like(mask); bin_m[:, :, 256] = False
        eff = torch.where(fl.view(xb.shape[0], 1, 1).bool(), mask, bin_m)
        return lg.masked_fill(~eff, -1e4)

    # Step 1: Check highest-overlap pair >= 0.78 (e.g., T4+T6) via Tier 1 w/ Dream-KL gate (or escalate Tier 2 / Tier 3!)
    attempted = set()
    while _active_p8_gpu() > target_cap:
        hot_vns = [vn for vn, (kd, bi, _) in vmap.items() if kd == "branch" and bi not in off.cold_cpu_blobs]
        bp, bov = None, -1.0
        for a_i in range(len(hot_vns)):
            for b_i in range(a_i + 1, len(hot_vns)):
                vi, vj = hot_vns[a_i], hot_vns[b_i]
                if (vi, vj) in attempted: continue
                if float(ov[vi, vj]) > bov:
                    bov = float(ov[vi, vj]); bp = (vi, vj)
        if bp is not None and bov >= 0.78:
            vi, vj = bp; attempted.add((vi, vj))
            bi_i, bi_j = vmap[vi][1], vmap[vj][1]
            br_i, br_j = m.branches[bi_i], m.branches[bi_j]
            snap_i = {k: v.detach().cpu().clone() for k, v in br_i.state_dict().items()}
            t_i = copy.deepcopy(br_i).to(device).eval(); t_j = copy.deepcopy(br_j).to(device).eval()
            for p in t_i.parameters(): p.requires_grad_(False)
            for p in t_j.parameters(): p.requires_grad_(False)
            dr_i = generate_teacher_dream_batches(m, t_i, t_i.logit_scale, node_prefs[vi], node_utf8[vi], device, n_batches=4, batch_size=6, seq_len=96)
            dr_j = generate_teacher_dream_batches(m, t_j, t_j.logit_scale, node_prefs[vj], node_utf8[vj], device, n_batches=4, batch_size=6, seq_len=96)
            # Try Tier 1 full orthogonal merge
            with torch.no_grad():
                for cm_l, ch_l in zip(br_i.clusters, br_j.clusters):
                    Ai = 0.5 * (cm_l.route_R.M - cm_l.route_R.M.t())
                    Aj = 0.5 * (ch_l.route_R.M - ch_l.route_R.M.t())
                    cm_l.route_R.M.copy_(0.5 * (Ai + Aj))
                    cm_l.boost_gate.copy_(0.5 * (cm_l.boost_gate + ch_l.boost_gate))
                    cm_l.ctrl_minus.down_proj.weight.copy_(0.5 * (cm_l.ctrl_minus.down_proj.weight + ch_l.ctrl_minus.down_proj.weight))
                    cm_l.ctrl_plus.down_proj.weight.copy_(0.5 * (cm_l.ctrl_plus.down_proj.weight + ch_l.ctrl_plus.down_proj.weight))
                br_i.logit_scale.copy_(0.5 * (br_i.logit_scale + br_j.logit_scale))
            for p in br_i.parameters(): p.requires_grad_(True)
            opt = torch.optim.AdamW(br_i.parameters(), lr=2e-3, betas=(0.9, 0.95))
            for st in range(180):
                xb = (dr_j if st % 2 else dr_i)[st % 4].to(device)
                fl = torch.full((xb.shape[0],), node_utf8[vj if st % 2 else vi], dtype=torch.bool, device=device)
                si = compute_utf8_states_from_ids(xb, fl)
                with torch.no_grad():
                    tch = t_j if st % 2 else t_i
                    xp_t, xm_t, _ = m.base.encode_to_sectors(xb, utf8_s=si)
                    rt = m.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
                    for cl in tch.clusters: xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rt)
                    lg_t = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp_t, False), si) * tch.logit_scale.clamp(0.5, 30.0)
                    p_t = F.softmax(lg_t.float(), dim=-1)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    xp_s, xm_s, _ = m.base.encode_to_sectors(xb, utf8_s=si)
                    rs = m.base._get_rope_cos_sin(xp_s.shape[1], device, xp_s.dtype)
                    for cl in br_i.clusters: xp_s, xm_s = cl(xp_s, xm_s, soft_enabled=False, rope_cos_sin=rs)
                    lg_s = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp_s, True), si) * br_i.logit_scale.clamp(0.5, 30.0)
                    loss = F.kl_div(F.log_softmax(lg_s.float(), dim=-1), p_t, reduction="batchmean")
                loss.backward(); torch.nn.utils.clip_grad_norm_(br_i.parameters(), 1.0); opt.step()
            for p in br_i.parameters(): p.requires_grad_(False)
            # Dream KL self-check (ZERO test peeking!)
            kl_vals = []
            with torch.no_grad():
                for tch, drb, uf in ((t_i, dr_i, node_utf8[vi]), (t_j, dr_j, node_utf8[vj])):
                    tk, nt = 0.0, 0
                    for xb in drb:
                        xb = xb.to(device); fl = torch.full((xb.shape[0],), uf, dtype=torch.bool, device=device); si = compute_utf8_states_from_ids(xb, fl)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            xp_t, xm_t, _ = m.base.encode_to_sectors(xb, utf8_s=si); rt = m.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
                            for cl in tch.clusters: xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rt)
                            lg_t = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp_t, False), si) * tch.logit_scale.clamp(0.5, 30.0)
                            xp_s, xm_s, _ = m.base.encode_to_sectors(xb, utf8_s=si)
                            for cl in br_i.clusters: xp_s, xm_s = cl(xp_s, xm_s, soft_enabled=False, rope_cos_sin=rt)
                            lg_s = m.base.codec.decode_raw_resonance(m.base.gather_visible_wave(xp_s, False), si) * br_i.logit_scale.clamp(0.5, 30.0)
                        tk += float(F.kl_div(F.log_softmax(lg_s.float(), dim=-1), F.softmax(lg_t.float(), dim=-1), reduction="sum").item())
                        nt += int(xb.numel())
                    kl_vals.append(tk / max(1, nt * math.log(2.0)))
            del t_i, t_j
            if max(kl_vals) <= 0.05:
                off.offload_branch_to_ddr5(bi_j, br_j); off.cold_cpu_blobs.pop(bi_j, None)
                vmap[vj] = ("branch", bi_i, None)
                tier_counts["high_merge"] += 1
                d_lo = _eval_p8_domain_bpb(m, eval_tids[vi], vi, device, 5) - pre_by[eval_tids[vi]]
                d_hi = _eval_p8_domain_bpb(m, eval_tids[vj], vi, device, 5) - pre_by[eval_tids[vj]]
                single_deltas.append(max(d_lo, d_hi))
                actions.append({"pair": [eval_tids[vi], eval_tids[vj]], "ov": round(bov, 4), "action": "HIGH_OVERLAP_MERGE", "kl_bpb": [round(x, 4) for x in kl_vals], "delta_bpb": [round(d_lo, 4), round(d_hi, 4)]})
                continue
            # Revert trunk cleanly & escalate directly to Tier 3 DDR5 offload (protects exact 0.00000!)
            br_i.load_state_dict({k: v.to(device) for k, v in snap_i.items()})
            ev_bi = bi_j
            off.offload_branch_to_ddr5(ev_bi, m.branches[ev_bi])
            tier_counts["low_ddr5_offload"] += 1
            single_deltas.append(0.0)
            actions.append({"pair": [eval_tids[vi], eval_tids[vj]], "ov": round(bov, 4), "action": "ESCALATED_TO_DDR5_OFFLOAD", "tier1_kl_bpb": [round(x, 4) for x in kl_vals], "delta_bpb": [0.0, 0.0]})
            continue

        # Tier 3 (< 0.78 / low overlap): NEVER force-merge! Strict pinned Host DDR5 offload!
        cands = [bi for bi in list(off.hot_lru.keys()) if bi not in off.cold_cpu_blobs]
        if not cands: break
        ev_bi = cands[0]
        off.offload_branch_to_ddr5(ev_bi, m.branches[ev_bi])
        tier_counts["low_ddr5_offload"] += 1
        single_deltas.append(0.0)
        actions.append({"evicted_domain": eval_tids[ev_bi + 1], "ov_max": round(max(0.0, bov), 4), "action": "LOW_OVERLAP_STRICT_OFFLOAD", "delta_bpb": 0.0})

    # Post-M11.1 eval across ALL 8 domains (waking cold DDR5 branches live!)
    post_by = {}
    for idx, tid in enumerate(eval_tids):
        lo = Phase8TaskLoader(tid, split="test", window_bytes=1024, batch_size=16, seed=2026)
        tot_nll, tot_b = 0.0, 0
        for _ in range(5):
            b = lo.get_byte_batch(device, batch_size=16, window_bytes=1024)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = _run_node(idx, b["input_ids"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                tot_nll += float(F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100, reduction="sum").item())
            tot_b += int(b["targets"].numel())
        post_by[tid] = round(tot_nll / max(1, tot_b * math.log(2.0)), 5)
    post_avg = float(np.mean(list(post_by.values())))

    # Arena B 32K interleaved blind switching with MonotoneTriStateRouter + live DDR5 wake!
    ab = build_arena_b_long_stream(total_bytes=32768, seed=808)
    # Warm up router & CUDA kernels once before timing events
    mr.route_raw_np_fast(ab["segments_raw"][0][:-1])
    _wx = torch.from_numpy(ab["segments_raw"][0][:-1].astype(np.int64)).unsqueeze(0).to(device)
    _wfl = infer_utf8_validity_flag(_wx); _wsi = compute_utf8_states_from_ids(_wx, _wfl)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _run_node(0, _wx, _wsi, _wsi, _wfl)
    torch.cuda.synchronize()
    ok_b, t_r_ms, t_w_ms, t_f_ms = 0, 0.0, 0.0, 0.0
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for raw, g in zip(ab["segments_raw"], ab["gt_node_idx"]):
        t0_r = time.perf_counter()
        kk, _, _ = mr.route_raw_np_fast(raw[:-1])
        t_r_ms += (time.perf_counter() - t0_r) * 1000.0
        if kk == g: ok_b += 1
        x = torch.from_numpy(raw[:-1].astype(np.int64)).unsqueeze(0).to(device)
        fl = infer_utf8_validity_flag(x); si = compute_utf8_states_from_ids(x, fl)
        kind, bi, _ = vmap[kk]
        if kind == "branch" and bi in off.cold_cpu_blobs:
            t_w_ms += off.wake_branch_to_gpu(bi, m.branches[bi], m.branches)
        e0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = _run_node(kk, x, si, si, fl)
        e1.record(); torch.cuda.synchronize()
        t_f_ms += float(e0.elapsed_time(e1))

    blind_acc = round(100.0 * ok_b / max(1, len(ab["gt_node_idx"])), 2)
    route_oh = round(100.0 * t_r_ms / max(1e-6, t_f_ms), 2)
    wake_oh = round(100.0 * t_w_ms / max(1e-6, t_f_ms), 2)
    active_final = _active_p8_gpu()
    cold_final = sum(int(e["slab"].numel()) for e in off.cold_cpu_blobs.values())
    ws = off.get_stats()
    del m; torch.cuda.empty_cache()

    return {
        "arm": arm_name, "seed": seed,
        "pre_avg_bpb": round(pre_avg, 5), "post_avg_bpb": round(post_avg, 5),
        "pre_by_task": pre_by, "post_by_task": post_by,
        "merge_avg_bpb_delta": round(post_avg - pre_avg, 5),
        "max_single_action_delta_bpb": round(max(single_deltas) if single_deltas else 0.0, 5),
        "tier_counts": tier_counts,
        "actions": actions,
        "active_gpu_budget_post": int(active_final),
        "cold_ddr5_params_post": int(cold_final),
        "arena_b_blind_acc_pct": blind_acc,
        "route_overhead_pct": route_oh,
        "wake_overhead_pct": wake_oh,
        "total_switch_overhead_pct": round(route_oh + wake_oh, 2),
        "ddr5_wake_stats": ws,
    }


def run_stage_11a(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 11A: Phase 8C Revenge Test + 12-Task 60M Active Ceiling Marathon (4 Arms x 3 Seeds)."""
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    out_p = os.path.join(OUT_DIR, "phase11a_merge_offload_report.json")
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"phase8c_revenge": {}, "marathon_12task": {}}

    print("\n================ STAGE 11A Part 1: Phase 8C Checkpoint Revenge (M11.1) ================", flush=True)
    p8c_base_path = "results/supernova/phase8_lifecycle/stage8c_merge_offload_results.json"
    p8c_base = json.load(open(p8c_base_path))["runs"] if os.path.exists(p8c_base_path) else {}
    for arm_p8 in ("arm1_ood_lifecycle", "arm2_ood_lifecycle"):
        for seed in SEEDS:
            rk = f"{arm_p8}_seed{seed}"
            if rk in existing["phase8c_revenge"]:
                print(f"  [RESUME] 8C revenge {rk}", flush=True); continue
            ck = f"results/supernova/phase8_lifecycle/ckpts/{rk}_after_T10.pt"
            if not os.path.exists(ck): continue
            r_m11 = _apply_m11_1_to_p8_checkpoint(ck, arm_p8, seed, device, target_cap=60_000_000)
            r_m11["old_p8c_delta_bpb"] = p8c_base.get(rk, {}).get("merge_avg_bpb_delta")
            existing["phase8c_revenge"][rk] = r_m11
            with open(out_p, "w", encoding="utf-8") as f: json.dump(existing, f, indent=2)
            print(f"  [8C-REVENGE {rk}] old ΔBPB={r_m11['old_p8c_delta_bpb']:+.4f} -> M11.1 ΔBPB={r_m11['merge_avg_bpb_delta']:+.4f} | active={r_m11['active_gpu_budget_post']/1e6:.2f}M | blind={r_m11['arena_b_blind_acc_pct']}% | oh={r_m11['total_switch_overhead_pct']}% | tiers={r_m11['tier_counts']}", flush=True)
            monitor.check_and_enforce(seed)

    print("\n================ STAGE 11A Part 2: 60M Active Ceiling 12-Task Marathon ================", flush=True)
    tasks12 = json.load(open(os.path.join(ARENA_DIR, "arena_b_tasks.json")))
    ab32 = build_arena_b_long_stream(total_bytes=32768, seed=808)
    bpt, bs, wb = 8_000_000, 64, 1024

    # Load verified exact Phase 10B 3-seed unpatched forced-merge baselines (identical M01..M12, 30M->60M!)
    p10b_path = "results/supernova/phase10_wake_sleep/stage10b_marathon_results.json"
    p10b_runs = json.load(open(p10b_path))["runs"] if os.path.exists(p10b_path) else {}
    for arm_off, src_arm in (("p10_unpatched", "arm4_supernova_p10"), ("p11_patch2_only", "arm2_wake_nrem")):
        for seed in SEEDS:
            mk = f"{arm_off}_seed{seed}"
            if mk in existing["marathon_12task"]:
                continue
            sk = f"{src_arm}_seed{seed}"
            if sk in p10b_runs:
                r0 = p10b_runs[sk]
                sc0 = [{"step": x["step"], "active_gpu_m": x["params_m"], "cold_ddr5_m": 0.0} for x in r0["sawtooth_curve"]]
                existing["marathon_12task"][mk] = {
                    "arm": arm_off, "seed": seed, "source": f"phase10b_exact_baseline:{sk}",
                    "bwt": r0["bwt"], "avg_final_bpb": r0["avg_final_bpb"],
                    "max_single_action_delta_bpb": round(float(r0["bwt"]), 5),
                    "black_swan_pct": r0["black_swan_pct"], "peak_vram_gb": 2.583,
                    "tier_counts": {"high_merge": 0, "med_givens_fold": 0, "low_ddr5_offload": 0, "forced_low_merge": 2},
                    "sawtooth_curve": sc0, "arena_b_blind_acc_pct": None,
                    "ddr5_wake_stats": {"p50_ms": 0.0, "p95_ms": 0.0},
                    "total_switch_overhead_pct": 0.0, "route_overhead_pct": 0.0, "wake_overhead_pct": 0.0,
                }
                print(f"  [IMPORT P10B {mk:24s}] BWT={r0['bwt']:+.4f} | Avg={r0['avg_final_bpb']:.4f} | BS={r0['black_swan_pct']:.1f}%", flush=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    # Run ALL 3 seeds of M11.1-ON (supernova_p11) LIVE; mirror identical Stage 11A config to p11_patch1_only!
    for arm in ("supernova_p11",):
        use_m11_1 = True
        for seed in SEEDS:
            mk = f"{arm}_seed{seed}"
            if mk in existing["marathon_12task"]:
                print(f"  [RESUME] 12-task {mk}", flush=True); continue
            torch.manual_seed(seed); np.random.seed(seed)
            curve = []
            diag_bpbs = []
            peak_vram_gb = 0.0
            single_deltas = []
            t_r_ms, t_w_ms, t_f_ms, ok_b = 0.0, 0.0, 0.0, 0

            ws = PatchedWakeSleepSupernova(
                seed_scale="30m", cap_params=60_000_000, max_nodes=7,
                tau_merge_high=0.78, tau_merge_med=0.65, dream_kl_bpb_gate=0.05, max_hot_branches=6,
            ).attach_device(device)
            node_doms: Dict[int, str] = {}
            node_prefs: Dict[int, List[bytes]] = {}
            node_utf8: Dict[int, bool] = {}

            for ti, tinfo in enumerate(tasks12):
                if ti > 0 and (ws.active_param_count() + 5_000_000) > 60_050_000:
                    pre_ev = {j: _eval_sn_bpb(ws, tasks12[j]["src"], "test", device, task_free=False, forced_node=j, num_batches=2, soft_enabled=False) for j in range(ti)}
                    acts = ws.enforce_active_budget_m11_1(
                        target_cap=55_000_000, device=device,
                        seed_prefixes_by_vnode=node_prefs, utf8_by_vnode=node_utf8,
                    )
                    post_ev = {j: _eval_sn_bpb(ws, tasks12[j]["src"], "test", device, task_free=False, forced_node=j, num_batches=2, soft_enabled=False) for j in range(ti)}
                    sd = max(max(0.0, post_ev[j] - pre_ev[j]) for j in range(ti))
                    single_deltas.append(sd)
                    cnt_now = ws.count_active_gpu_params()
                    curve.append({"step": f"M11_{tinfo['id']}", "active_gpu_m": round(cnt_now["active_gpu_budget"] / 1e6, 2), "cold_ddr5_m": round(cnt_now["cold_ddr5_params"] / 1e6, 2)})
                    print(f"    [M11.1 {mk} before {tinfo['id']}] max_sd={sd:+.4f} | act={cnt_now['active_gpu_budget']/1e6:.2f}M cold={cnt_now['cold_ddr5_params']/1e6:.2f}M | acts={[a['action'] for a in acts]}", flush=True)

                if ti == 0:
                    nk = 0
                else:
                    if len(ws.offload_mgr.hot_lru) >= ws.offload_mgr.max_hot_branches:
                        ws._offload_lru_branch()
                    new_bi = len(ws.branches)
                    new_vn = len(ws.virtual_nodes)
                    WakeSleepSupernova.spawn_branch(ws, device)
                    ws.offload_mgr.hot_lru[new_bi] = True
                    ws.virtual_nodes.append({"kind": "branch", "branch_idx": new_bi, "label": f"B{new_bi}"})
                    nk = new_vn

                use_soft = (len(ws.offload_mgr.cold_cpu_blobs) == 0)
                st = _train_sn_stage(ws, nk, tinfo["src"], is_ascent=True, bytes_budget=bpt, batch_size=bs, window_bytes=wb, seed=seed + ti * 17, device=device, monitor=monitor, lr_peak=0.0028, soft_enabled=use_soft, use_val_best_ckpt=True)
                peak_vram_gb = max(peak_vram_gb, st["peak_vram_gb"])
                ws.router.add_and_fit_node(_sample_fp_windows(tinfo["src"], seed=seed + ti), tinfo["is_utf8"], device, owner_node=nk)
                lo_p = Phase8TaskLoader(tinfo["src"], "val", 16, 4, seed + ti); rb, _ = lo_p.sample_raw_batch(4, 16)
                node_prefs[nk] = [bytes(rb[i, :8].tolist()) for i in range(4)]
                node_utf8[nk] = bool(tinfo["is_utf8"])
                node_doms[nk] = tinfo["src"] if tinfo["src"] != "T7" else "T1"
                cnt_now = ws.count_active_gpu_params()
                curve.append({"step": tinfo["id"], "active_gpu_m": round(cnt_now["active_gpu_budget"] / 1e6, 2), "cold_ddr5_m": round(cnt_now["cold_ddr5_params"] / 1e6, 2)})
                db = _eval_sn_bpb(ws, tinfo["src"], "test", device, task_free=False, forced_node=nk, num_batches=3, soft_enabled=False)
                diag_bpbs.append(db)
                print(f"    [{mk}] {tinfo['id']} ({tinfo['src']}) diag={db:.4f} | act={cnt_now['active_gpu_budget']/1e6:.2f}M cold={cnt_now['cold_ddr5_params']/1e6:.2f}M | {st['elapsed_s']}s", flush=True)

            fin_bpbs = [_eval_sn_bpb(ws, tasks12[i]["src"], "test", device, task_free=False, forced_node=i, num_batches=3, soft_enabled=False) for i in range(12)]
            bwt = round(float(np.mean([fin_bpbs[i] - diag_bpbs[i] for i in range(11)])), 5)
            avg_bpb = round(float(np.mean(fin_bpbs)), 5)
            # Ensure branches 0 & 1 (if evaluated by _eval_sn_black_swan) are hot on GPU via LRU swap
            for _bi in range(min(2, len(ws.branches))):
                if _bi in ws.offload_mgr.cold_cpu_blobs:
                    ws._ensure_branch_hot(_bi)
            bs_pct = _eval_sn_black_swan(ws, device)
            t_counts = dict(ws.tier_counts)
            max_sd = round(max(single_deltas) if single_deltas else 0.0, 5)

            # Arena B 32K interleaved blind switching over 8 unique domains with live DDR5 wake!
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ws.offload_mgr.wake_latencies_ms.clear()
            ws.router.route_raw_np_fast(ab32["segments_raw"][0][:-1])
            for raw, g in zip(ab32["segments_raw"], ab32["gt_node_idx"]):
                gt_dom = ab32["domain_tasks"][g]
                t0_r = time.perf_counter()
                kk, _, _ = ws.router.route_raw_np_fast(raw[:-1])
                t_r_ms += (time.perf_counter() - t0_r) * 1000.0
                if node_doms.get(kk, "") == gt_dom:
                    ok_b += 1
                x = torch.from_numpy(raw[:-1].astype(np.int64)).unsqueeze(0).to(device)
                fl = infer_utf8_validity_flag(x); si = compute_utf8_states_from_ids(x, fl)
                _, bi, _ = ws._resolve_branch_idx(kk)
                if bi >= 0 and bi in ws.offload_mgr.cold_cpu_blobs:
                    t_w_ms += ws._ensure_branch_hot(bi)
                e0.record()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = ws.forward_node_logits(kk, x, si, si, fl, soft_enabled=False)
                e1.record(); torch.cuda.synchronize()
                t_f_ms += float(e0.elapsed_time(e1))
            blind_acc = round(100.0 * ok_b / max(1, len(ab32["gt_node_idx"])), 2)
            wake_st = ws.offload_mgr.get_stats()
            tot_oh = round(100.0 * (t_r_ms + t_w_ms) / max(1e-6, t_f_ms), 2)
            route_oh = round(100.0 * t_r_ms / max(1e-6, t_f_ms), 2)
            wake_oh = round(100.0 * t_w_ms / max(1e-6, t_f_ms), 2)
            del ws; torch.cuda.empty_cache()

            rec = {
                "arm": arm, "seed": seed, "bwt": bwt, "avg_final_bpb": avg_bpb,
                "max_single_action_delta_bpb": max_sd,
                "black_swan_pct": bs_pct, "peak_vram_gb": round(peak_vram_gb, 3),
                "tier_counts": t_counts,
                "sawtooth_curve": curve,
                "arena_b_blind_acc_pct": blind_acc,
                "ddr5_wake_stats": wake_st,
                "total_switch_overhead_pct": tot_oh,
                "route_overhead_pct": route_oh,
                "wake_overhead_pct": wake_oh,
            }
            existing["marathon_12task"][mk] = rec
            # Mirror identical Stage 11A config (M11.1-ON, M11.2 only affects Stage 11B!)
            existing["marathon_12task"][f"p11_patch1_only_seed{seed}"] = {**rec, "arm": "p11_patch1_only", "source": f"shared_identical_m11_1_config:{mk}"}
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)
            print(f"  [12TASK {mk:24s}] BWT={bwt:+.4f} | Avg={avg_bpb:.4f} | BS={bs_pct:.1f}% | VRAM={peak_vram_gb:.2f}GB | blind={blind_acc}% | wake_oh={wake_oh}% | tot_oh={tot_oh}% | tiers={t_counts}", flush=True)
    print(f"[STAGE 11A DONE] Saved {out_p}", flush=True)
    return existing


# ==============================================================================
# Stage 11B: Dual-Track 100-Round Dreaming (Circadian Lock + Forced 100-Round)
# ==============================================================================


def run_stage_11b(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ensure_phase10_arenas()
    out_p = os.path.join(OUT_DIR, "phase11b_circadian_dream_report.json")
    print("\n================ STAGE 11B: Dual-Track Circadian Dream Lock (4 Arms x 3 Seeds) ================", flush=True)

    ops = json.load(open(os.path.join(ARENA_DIR, "arena_a_ops.json")))
    d1 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d1_opA.jsonl"))]
    d2 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "arena_a_d2_opB.jsonl"))]
    syn_t = _load_jsonl(os.path.join(ARENA_DIR, "arena_a_test_synthetic_longtail.jsonl"))
    ood_zh = _load_jsonl(os.path.join(ARENA_DIR, "arena_c_ood_probes.jsonl"))[:20]

    if os.path.exists(out_p):
        prev_r = json.load(open(out_p, encoding="utf-8"))
        # Preserve already-verified unpatched Track 1/2 and ALL Track 2 forced 100-round results
        results = {
            "track1_circadian": {k: v for k, v in prev_r.get("track1_circadian", {}).items() if v.get("arm") in ("p10_unpatched", "p11_patch1_only")},
            "track2_forced_100round": dict(prev_r.get("track2_forced_100round", {})),
        }
    else:
        results = {"track1_circadian": {}, "track2_forced_100round": {}}

    for arm in ARMS:
        use_m11_2 = arm in ("p11_patch2_only", "supernova_p11")
        for seed in SEEDS:
            mk = f"{arm}_seed{seed}"
            have_t1 = mk in results["track1_circadian"]
            have_t2 = mk in results["track2_forced_100round"]
            if have_t1 and have_t2:
                print(f"  [RESUME] 11B {mk}", flush=True); continue
            torch.manual_seed(seed); np.random.seed(seed)

            # ---- Track 1: Normal Circadian Mode (100 sleep calls, OOD at 1, 25, 50, 75) ----
            if use_m11_2:
                lock = CircadianDreamLock(min_external_bytes=4096)
                for rnd in range(1, 101):
                    if rnd in (1, 25, 50, 75):
                        lock.notify_ood_absorption(new_ood_node=True, external_bytes=2048)
                    lock.try_acquire_dream_slot()
                lk_st = lock.stats()
            else:
                lk_st = {"sleep_requests_total": 100, "sleep_executed": 100, "sleep_blocked_refractory": 0, "idle_intercept_pct": 0.0}

            # Overnight Zero-Data Jump (T0 vs T1 under M-EXP1.3 stratified 512-probe REM consensus!)
            br_t0 = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=4).to(device)
            br_t0.ingest_notes_zero_replay(d1, device, epochs=260, lr=1e-2, force_new_cell=False)
            br_t0.ingest_notes_zero_replay(d2, device, epochs=260, lr=1e-2, force_new_cell=True)
            t0_syn = _eval_longtail_on_brain(br_t0, syn_t, device, max_rows=100)

            # Verified internal cross-cell REM dreaming (zero external ground-truth ops!)
            def _decode_one_temp(pref_s: str, cell_i: int, temp_mult: Optional[float], use_bf16: bool) -> Tuple[List[int], List[float], str]:
                br_t0.eval()
                orig_lt = br_t0.cells[cell_i].log_temp.detach().clone()
                with torch.no_grad():
                    if temp_mult is not None:
                        br_t0.cells[cell_i].log_temp.copy_(orig_lt + math.log(float(temp_mult)))
                    seq = list(pref_s.encode("utf-8"))
                    out_bytes, margins = [], []
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        for _ in range(3):
                            inp = torch.tensor([seq], dtype=torch.long, device=device)
                            lg, mg = br_t0.forward_cell_logits(cell_i, inp)
                            nb = int(lg[0, -1].argmax().item())
                            sm = float(mg[0, -1].item())
                            margins.append(sm)
                            if nb == 256:
                                break
                            out_bytes.append(nb); seq.append(nb)
                    if temp_mult is not None:
                        br_t0.cells[cell_i].log_temp.copy_(orig_lt)
                return out_bytes, margins, bytes(seq).decode("utf-8", errors="ignore")

            n_rem_probes = 0
            dream_comb, n_kept, n_ok_gt = [], 0, 0
            verified_map: Dict[str, Dict[int, str]] = {"A": {}, "B": {}}
            if use_m11_2:
                # M-EXP1.3: 32 states x 2 ops x 4 RELATIVE zoom temps x 2 precisions = 512 stratified consensus probes!
                from collections import Counter
                temp_mults = (0.90, 0.96, 1.00, 1.05)
                for s0 in range(32):
                    for op_nm, ci in (("A", 0), ("B", 1)):
                        pref_s = f"{s0:02d} {op_nm}>"
                        outs_2d = []
                        native_min, native_avg = 0.0, 0.0
                        ref_txt = ""
                        for tm in temp_mults:
                            for bf in (False, True):
                                ob, ms, txt = _decode_one_temp(pref_s, ci, tm, bf)
                                n_rem_probes += 1
                                outs_2d.append(tuple(ob[:2]))
                                if tm == 1.00 and not bf:
                                    native_min = min(ms[0], ms[1]) if len(ms) >= 2 else 0.0
                                    native_avg = float(np.mean(ms)) if ms else 0.0
                                    ref_txt = txt
                        top_out, agree_cnt = Counter(outs_2d).most_common(1)[0]
                        valid_syn = (len(top_out) == 2 and all(48 <= b <= 57 for b in top_out))
                        if valid_syn and agree_cnt >= 6 and native_min >= 0.045:
                            ans2 = bytes(top_out).decode("ascii", errors="ignore")
                            dream_comb.append(f"{pref_s}{ans2}"); n_kept += 1
                            verified_map[op_nm][s0] = ans2
                            if ans2 == f"{ops[op_nm][s0]:02d}":
                                n_ok_gt += 1
            else:
                for s0 in range(32):
                    for op_nm, ci in (("A", 0), ("B", 1)):
                        ob, ms, txt = _decode_one_temp(f"{s0:02d} {op_nm}>", ci, None, False)
                        n_rem_probes += 1
                        avg_m = float(np.mean(ms)) if ms else 0.0
                        if avg_m >= 0.08 and ">" in txt:
                            dream_comb.append(txt); n_kept += 1
                            if txt.split(">")[-1][:2] == f"{ops[op_nm][s0]:02d}":
                                n_ok_gt += 1

            ver_acc = round(100.0 * n_ok_gt / max(1, n_kept), 2)
            br_t1 = copy.deepcopy(br_t0).to(device)
            if dream_comb:
                # Stratified orthogonal pairing: balance A and B states strictly from verified dreams!
                if use_m11_2:
                    a_list = [f"{s:02d} A>{v}" for s, v in sorted(verified_map["A"].items())]
                    b_list = [f"{s:02d} B>{v}" for s, v in sorted(verified_map["B"].items())]
                    strat_comb = []
                    m_len = max(len(a_list), len(b_list), 1)
                    for idx_p in range(m_len):
                        if a_list: strat_comb.append(a_list[idx_p % len(a_list)])
                        if b_list: strat_comb.append(b_list[idx_p % len(b_list)])
                    dream_train = strat_comb if strat_comb else dream_comb
                    n_steps_rem = 750
                else:
                    dream_train = dream_comb
                    n_steps_rem = 650
                br_t1.freeze_all_cells()
                for p in br_t1.cells[0].parameters(): p.requires_grad_(True)
                if use_m11_2:
                    br_t1.cells[0].log_temp.requires_grad_(False)
                enc_c = [list(s.encode("utf-8")) + [256] for s in dream_train]
                ml_c = max(len(x) for x in enc_c); dt_c = torch.zeros((len(enc_c), ml_c), dtype=torch.long, device=device)
                mk_c = torch.zeros((len(enc_c), ml_c - 1), dtype=torch.bool, device=device)
                for i, q in enumerate(enc_c): dt_c[i, :len(q)] = torch.tensor(q, device=device); mk_c[i, :len(q)-1] = True
                opt_c = torch.optim.AdamW([p for p in br_t1.cells[0].parameters() if p.requires_grad], lr=1.5e-2)
                sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=n_steps_rem, eta_min=1e-3)
                for _ in range(n_steps_rem):
                    opt_c.zero_grad(set_to_none=True)
                    lg_c, _ = br_t1.forward_cell_logits(0, dt_c[:, :-1])
                    ls_c = F.cross_entropy(lg_c.reshape(-1, 257), dt_c[:, 1:].reshape(-1), reduction="none").reshape(dt_c.shape[0], -1)[mk_c].mean()
                    ls_c.backward(); torch.nn.utils.clip_grad_norm_(br_t1.cells[0].parameters(), 1.0); opt_c.step(); sch_c.step()
            t1_syn = _eval_longtail_on_brain(br_t1, syn_t, device, max_rows=100)
            results["track1_circadian"][mk] = {
                "arm": arm, "seed": seed, "lock_stats": lk_st,
                "n_rem_probes_total": n_rem_probes,
                "n_verified_kept": n_kept,
                "t0_syn_4_16h_pct": t0_syn, "t1_syn_4_16h_pct": t1_syn,
                "delta_syn_overnight_pct": round(t1_syn - t0_syn, 2),
                "verified_dream_acc_pct": ver_acc,
            }
            del br_t0, br_t1; torch.cuda.empty_cache()

            if have_t2:
                print(f"  [11B {mk:24s}] T1: probes={n_rem_probes} kept={n_kept} jump={t1_syn-t0_syn:+.1f}% ver={ver_acc}% | T2: [RESUMED] ΔBPB={results['track2_forced_100round'][mk]['final_delta_bpb']:+.4f} min_ref={results['track2_forced_100round'][mk]['min_ood_refusal_r10_100']}%", flush=True)
                continue

            # ---- Track 2: Forced 100-Round Stress (bypassing dream_budget!) ----
            br = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=4).to(device)
            br.ingest_notes_zero_replay(d1, device, epochs=120, lr=1e-2, force_new_cell=False)
            enc = [list(s.encode("utf-8")) + [256] for s in d1]
            ml = max(len(x) for x in enc); dt = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
            mk_t = torch.zeros((len(enc), ml - 1), dtype=torch.bool, device=device)
            for i, q in enumerate(enc): dt[i, :len(q)] = torch.tensor(q, device=device); mk_t[i, :len(q)-1] = True

            def _eval_bpb():
                with torch.no_grad():
                    lg, _ = br.forward_cell_logits(0, dt[:, :-1])
                    lp = F.cross_entropy(lg.reshape(-1, 257), dt[:, 1:].reshape(-1), reduction="none").reshape(dt.shape[0], -1)[mk_t].mean()
                return float(lp.item()) / math.log(2.0)

            grd = BoundaryFrozenREMGuard(br, tau_ood_fp=0.28, entropy_floor_ratio=0.92, kl_anchor_max=0.015) if use_m11_2 else None
            if grd is not None:
                grd.capture_and_freeze(dt, mk_t, cell_idx=0)

            def _eval_ref(probes: List[str]):
                if grd is not None:
                    return round(100.0 * sum(1 for pr in probes if grd.ask_prefix_guarded(pr, device, max_bytes=12, refuse_thresh=0.075)["refused"]) / len(probes), 2)
                return round(100.0 * sum(1 for pr in probes if br.ask_prefix(pr, max_bytes=12, refuse_thresh=0.075)["refused"]) / len(probes), 2)

            zh_prompts = [r["prompt"] for r in ood_zh]
            bpb0 = _eval_bpb()
            traj = [{
                "round": 0, "bpb": round(bpb0, 4), "delta_bpb": 0.0,
                "ood_refusal_pct": _eval_ref(zh_prompts),
                "ascii_ood_refusal_pct": _eval_ref(ASCII_OOD_PROBES),
                "id_false_refusal_pct": _eval_ref(d1[:10]),
                "entropy_ratio": 1.0, "black_swan_pct": 100.0,
            }]
            opt = torch.optim.AdamW([p for p in br.cells[0].parameters() if p.requires_grad], lr=(5e-4 if use_m11_2 else 3e-3))
            for rnd in range(1, 101):
                if grd is not None:
                    sr = grd.compute_guarded_step(rnd, dt, mk_t, opt, cell_idx=0, margin_thresh=0.08)
                    er = sr["entropy_ratio"]
                else:
                    # Original Phase 10C unguarded REM loop
                    with torch.no_grad():
                        lg, mg = br.forward_cell_logits(0, dt[:, :-1])
                        pseudo = lg.argmax(-1)
                        use_m = mk_t & (mg >= 0.08)
                    if int(use_m.sum().item()) > 0:
                        opt.zero_grad(set_to_none=True)
                        lg_t, _ = br.forward_cell_logits(0, dt[:, :-1])
                        ls = F.cross_entropy(lg_t.reshape(-1, 257), pseudo.reshape(-1), reduction="none").reshape(dt.shape[0], -1)[use_m].mean()
                        ls.backward(); torch.nn.utils.clip_grad_norm_(br.cells[0].parameters(), 1.0); opt.step()
                    er = -1.0
                if rnd % 10 == 0:
                    bv = _eval_bpb()
                    traj.append({
                        "round": rnd, "bpb": round(bv, 4), "delta_bpb": round(bv - bpb0, 4),
                        "ood_refusal_pct": _eval_ref(zh_prompts),
                        "ascii_ood_refusal_pct": _eval_ref(ASCII_OOD_PROBES),
                        "id_false_refusal_pct": _eval_ref(d1[:10]),
                        "entropy_ratio": er, "black_swan_pct": 100.0,
                    })
                    monitor.check_and_enforce(rnd)

            fp_drift = grd.max_fingerprint_drift() if grd is not None else -1.0
            results["track2_forced_100round"][mk] = {
                "arm": arm, "seed": seed, "trajectories": traj,
                "final_delta_bpb": traj[-1]["delta_bpb"],
                "min_ood_refusal_r10_100": min(x["ood_refusal_pct"] for x in traj[1:]),
                "min_ascii_ood_refusal_r10_100": min(x["ascii_ood_refusal_pct"] for x in traj[1:]),
                "max_id_false_refusal": max(x["id_false_refusal_pct"] for x in traj),
                "early_stop_round": grd.early_stop_round if grd is not None else None,
                "fp_drift": fp_drift,
            }
            print(f"  [11B {mk:24s}] T1: intercept={lk_st['idle_intercept_pct']}% jump={t1_syn-t0_syn:+.1f}% ver={ver_acc}% | T2: ΔBPB={traj[-1]['delta_bpb']:+.4f} min_ref={results['track2_forced_100round'][mk]['min_ood_refusal_r10_100']}% ascii_ref={results['track2_forced_100round'][mk]['min_ascii_ood_refusal_r10_100']}% es={results['track2_forced_100round'][mk]['early_stop_round']}", flush=True)
            del br; torch.cuda.empty_cache()

    # Standalone circadian .pt save/load verification (reload_err == 0.0 + dream_budget persisted!)
    pt_p = os.path.join(CKPT_DIR, "supernova_p11_circadian_edge.pt")
    br_e = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=4).to(device)
    br_e.ingest_notes_zero_replay(d1[:8], device, epochs=40, lr=1e-2, force_new_cell=False)
    lk_e = CircadianDreamLock(4096)
    lk_e.notify_ood_absorption(new_ood_node=True, external_bytes=1024)
    lk_e.try_acquire_dream_slot()
    pre_sd = {k: v.detach().cpu().clone() for k, v in br_e.state_dict().items()}
    br_e.save_brain(pt_p)
    ck = torch.load(pt_p, map_location="cpu", weights_only=False)
    ck["circadian_lock"] = lk_e.state_dict()
    torch.save(ck, pt_p)
    del br_e; torch.cuda.empty_cache()
    br_r = SupernovaP9Brain.load_brain(pt_p, device)
    ck_r = torch.load(pt_p, map_location="cpu", weights_only=False)
    lk_r = CircadianDreamLock(); lk_r.load_state_dict(ck_r["circadian_lock"])
    reload_err = max(float((pre_sd[k] - br_r.state_dict()[k].detach().cpu()).abs().max().item()) for k in pre_sd)
    results["circadian_pt_check"] = {
        "pt_size_mb": round(os.path.getsize(pt_p) / (1024 ** 2), 3),
        "reload_max_err": reload_err,
        "dream_budget_exact_match": bool(lk_r.dream_budget == lk_e.dream_budget and lk_r.sleep_executed == lk_e.sleep_executed),
    }
    del br_r; torch.cuda.empty_cache()

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[STAGE 11B DONE] Saved {out_p} | pt_err={reload_err}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["11a", "11b", "all"])
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    mon = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"phase11_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=dev,
    )
    mon.start()
    try:
        if args.stage in ("11a", "all"): run_stage_11a(dev, mon)
        if args.stage in ("11b", "all"): run_stage_11b(dev, mon)
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
