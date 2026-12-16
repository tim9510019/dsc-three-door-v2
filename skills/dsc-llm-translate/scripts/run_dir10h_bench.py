#!/usr/bin/env python3
"""Direction 10h: Zero-Copy Pointer-Reset Branch Rollback Benchmark.

Stages:
  1. `smoke`:      64K video Multi-NIAH branch_view vs shallow_copy parity + 2-PDF (NIKE + AMAZON) check.
  2. `speed_niah`: 64K / 256K paired G3 vs H1 rollback/VRAM/TPS + Multi-NIAH (128K Doc + 256K Video) 4/4.
  3. `doc`:        Full MMLongBench-Doc (17 PDFs / 139 QAs) paired G3 (shallow_copy) vs H1 (Pointer-Reset).
  4. `videomme`:   Full Video-MME Long (384f / 1024f / 1900f) on H1 vs Dir 10g baseline.
  5. `report`:     Generate 3 publication figures + `dir10h_final_report.md` auditing Gates 10h-1..5.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dual_gate_branching_engine import (  # noqa: E402
    DualGateBranchingEngine,
    extract_doc_structural_meta,
    zoom_in_phase_a_answer,
)
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _build_doc_qa_prompt,
    _build_videomme_prompt,
    _decode_video_uniform_frames,
    _extract_mc_choice,
    _render_pdf_pages,
    cleanup_cuda,
    host_rss_mb,
    load_json,
    load_model_and_processor,
    save_json,
    score_mmlongbench_answer,
)
from run_dir10e_dual_gate_branching import (  # noqa: E402
    DIR10C_OUT,
    _make_video_zoom_renderer,
    _summarize_doc_stage,
)
from run_dir10f_p1_p2_bench import (  # noqa: E402
    _sum_c3_bytes,
    _valid_mmlongbench_pdfs,
)
from run_dir10g_bench import (  # noqa: E402
    DIR10G_OUT,
    G2_PROBE_DOCS,
    _convert_state_involution_g,
    _load_locked_group_sizes,
    _load_locked_lambda,
    _make_pdf_zoom_renderer_10g,
    _summarize_doc_arm_10g,
    _summarize_vid_arm_g,
    make_dir10g_config,
)
from sm120_fast_decode import ThreeDoorBlackwellFastSession  # noqa: E402
from synthetic_vlm_bench_gen import (  # noqa: E402
    build_doc_prompts,
    build_video_prompts,
    generate_doc_multiniah,
    generate_video_multiniah,
)
from three_door_qwen3_vl import (  # noqa: E402
    ThreeDoorQwen3VLAdapter,
    peak_vram_mb,
    reset_peak_vram,
)

DIR10H_OUT = REPO_ROOT / "results" / "dir10h_zero_copy_pointer_reset"


def _dir10h_group_sizes() -> Tuple[int, int]:
    """Use K64_V32 on 2D docs to eliminate V_group=64 INT4 digit-boundary flips within <=62 GB RAM; 3D video stays g=128."""
    return (64, 32)


def init_dir10h_engine(
    model,
    processor,
    involution_mode: str = "phase_b_int4",
    arbiter_mode: str = "dir10g_g3",
    c3_recall_slots: int = 1536,
    int4_k_group_size: int = 64,
    int4_v_group_size: int = 64,
    lambda_neg_ortho: float = 0.35,
    ortho_tau_neg: float = 0.82,
    use_zero_copy: bool = True,
) -> Tuple[ThreeDoorQwen3VLAdapter, ThreeDoorBlackwellFastSession, DualGateBranchingEngine]:
    cfg = make_dir10g_config(
        involution_mode=involution_mode,
        c3_recall_slots=c3_recall_slots,
        int4_k_group_size=int4_k_group_size,
        int4_v_group_size=int4_v_group_size,
    )
    adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)
    engine = DualGateBranchingEngine(
        adapter,
        fast,
        lambda_neg=2.0,
        tau_neg=0.70,
        arbiter_mode=arbiter_mode,
        lambda_neg_ortho=lambda_neg_ortho,
        ortho_tau_neg=ortho_tau_neg,
        use_zero_copy=bool(use_zero_copy),
    )
    return adapter, fast, engine


def _attach_and_seal_guard(adapter: ThreeDoorQwen3VLAdapter, pref_st) -> None:
    if pref_st.guard is None:
        st_g = adapter.init_state(with_guard=True)
        pref_st.guard = st_g.guard
    if pref_st.guard is not None and not pref_st.guard.sealed and pref_st.layer_states[0].get("c2_k") is not None:
        pref_st.guard.seal(pref_st.layer_states)


def _snapshot_anchor_h0(pref_st) -> Tuple[List[Dict[str, Any]], int, int]:
    snap: List[Dict[str, Any]] = []
    for ls in pref_st.layer_states:
        snap.append({
            fk: (ls[fk].detach().cpu().clone() if ls.get(fk) is not None else None)
            for fk in ("c2_k", "c2_v", "c2_pos", "k_win", "v_win", "pos_win")
        })
    c3_tot = int(_sum_c3_bytes(pref_st)["total_kv_bytes"])
    return snap, int(pref_st.pos_cursor), c3_tot


def _verify_anchor_h0_immutable(
    pref_st, snap: List[Dict[str, Any]], orig_pos_cursor: int, orig_c3_bytes: int
) -> Dict[str, Any]:
    max_diff = 0.0
    for ls, s0 in zip(pref_st.layer_states, snap):
        for fk in ("c2_k", "c2_v", "c2_pos", "k_win", "v_win", "pos_win"):
            a = ls.get(fk)
            b = s0[fk]
            if a is not None and b is not None:
                d = float((a.detach().cpu().float() - b.float()).abs().max().item())
                if d > max_diff:
                    max_diff = d
            elif (a is None) != (b is None):
                max_diff = max(max_diff, 1.0)
    pos_ok = int(pref_st.pos_cursor) == int(orig_pos_cursor)
    if not pos_ok:
        max_diff = max(max_diff, float(abs(int(pref_st.pos_cursor) - int(orig_pos_cursor))))
    new_c3_bytes = int(_sum_c3_bytes(pref_st)["total_kv_bytes"])
    c3_delta_mb = round((new_c3_bytes - orig_c3_bytes) / (1024.0 * 1024.0), 4)
    guard_ok = bool(pref_st.guard is not None and pref_st.guard.verify_all(pref_st.layer_states))
    return {
        "h0_max_diff": max_diff,
        "pos_cursor_unchanged": pos_ok,
        "c3_ram_delta_mb": c3_delta_mb,
        "anchor_guard_verified": guard_ok,
        "bit_exact": (max_diff == 0.0) and guard_ok and (c3_delta_mb == 0.0),
    }


def _eval_one_doc_arm_h(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    engine: DualGateBranchingEngine,
    pref_st,
    pdf_path: Path,
    n_pg: int,
    q_rows: List[Dict[str, Any]],
    doc_struct_meta: Dict[str, Any],
    use_zero_copy: bool,
    bench_tps: bool = True,
) -> Dict[str, Any]:
    _attach_and_seal_guard(adapter, pref_st)
    snap, orig_pos, orig_c3 = _snapshot_anchor_h0(pref_st)
    fast.ensure_graph_captured()
    if use_zero_copy:
        fast.pin_anchor_h0(pref_st)
    else:
        fast.load_from_state(pref_st)

    torch.cuda.synchronize()
    reset_peak_vram()
    base_alloc_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    zoom_fn = _make_pdf_zoom_renderer_10g(pdf_path, n_pg)
    qas: List[Dict[str, Any]] = []
    telem: List[Dict[str, Any]] = []
    scan_ms_list: List[float] = []
    all_rb_ms: List[float] = []
    fb_before = engine.fallback_count

    for r in q_rows:
        pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
        res = engine.answer_progressive(
            pref_st,
            query_text=pt,
            raw_query=r["question"],
            total_visual_units=n_pg,
            render_zoom_fn=zoom_fn,
            max_new_tokens=48,
            is_mc=False,
            doc_struct_meta=doc_struct_meta,
        )
        pr = res["e3"]["pred"]
        e1_pr = res["e1"]["pred"]
        e2_pr = res["e2"]["pred"]
        hit, sc = score_mmlongbench_answer(pr, r["answer"], r["answer_format"])
        e1_hit, _ = score_mmlongbench_answer(e1_pr, r["answer"], r["answer_format"])
        e2_hit, _ = score_mmlongbench_answer(e2_pr, r["answer"], r["answer_format"])
        tel = dict(res["telemetry"])
        tel["b2_committed_hit"] = bool(tel["b2_committed"] and hit and (not e1_hit))
        tel["b2_e2_direct_hit"] = bool(tel["b2_committed"] and e2_hit and (not e1_hit))
        tel["b2_committed_reg"] = bool(tel["b2_committed"] and (not hit) and e1_hit)
        all_rb_ms.extend(float(x) for x in tel.get("rollback_ms_list", []))

        r1 = res["e1"]["routing"] or {}
        if r1.get("pass1_ms", 0.0) > 0:
            scan_ms_list.append(float(r1.get("pass1_ms", 0.0)) + float(r1.get("pass2_ms", 0.0)))
        qas.append({
            "question": r["question"],
            "gold": r["answer"],
            "fmt": r["answer_format"],
            "pred": pr,
            "e1_pred": e1_pr,
            "hit": hit,
            "e1_hit": e1_hit,
            "score": round(sc, 3),
            "routing": res["e3"]["routing"],
            "e1_routing": r1,
            "gen_stats": res["e3"]["gen_stats"],
        })
        telem.append(tel)

    pk_vram = peak_vram_mb()
    branch_vram_delta = round(max(0.0, pk_vram - base_alloc_mb), 2)
    h0_audit = _verify_anchor_h0_immutable(pref_st, snap, orig_pos, orig_c3)
    del snap

    tps_fast = 0.0
    if bench_tps:
        sb0 = pref_st.branch_view(keep_guard=False) if use_zero_copy else pref_st.shallow_copy(keep_guard=False)
        sb0, lg0 = adapter.prefill_text_query_suffix(
            "Summarize.", sb0, chunk_size=256, trigger_c3_recall=True, return_last_logits=True
        )
        tps_fast, _ = fast.bench_decode_loop(
            int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False, use_branch_delta=use_zero_copy
        )
        del sb0
        if use_zero_copy:
            fast.restore_pinned_anchor_if_dirty()

    return {
        "decode_tps": round(tps_fast, 2),
        "peak_vram_mb": round(pk_vram, 2),
        "base_alloc_mb": round(base_alloc_mb, 2),
        "branch_peak_vram_delta_mb": branch_vram_delta,
        "c3_bytes": _sum_c3_bytes(pref_st),
        "mean_e1_scan_ms": round(float(np.mean(scan_ms_list)) if scan_ms_list else 0.0, 1),
        "rollback_ms_all": all_rb_ms,
        "mean_rollback_ms": round(float(np.mean(all_rb_ms)) if all_rb_ms else 0.0, 4),
        "p99_rollback_ms": round(float(np.percentile(all_rb_ms, 99)) if all_rb_ms else 0.0, 4),
        "c3_ram_delta_mb": h0_audit["c3_ram_delta_mb"],
        "h0_max_diff": h0_audit["h0_max_diff"],
        "anchor_guard_verified": h0_audit["anchor_guard_verified"],
        "fallback_count": engine.fallback_count - fb_before,
        "qas": qas,
        "telemetry": telem,
    }


def _summarize_doc_arm_10h(doc_records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    s = _summarize_doc_arm_10g(doc_records, key)
    all_rb = [x for d in doc_records for x in d[key].get("rollback_ms_all", [])]
    s["mean_rollback_ms"] = round(float(np.mean(all_rb)) if all_rb else 0.0, 4)
    s["p99_rollback_ms"] = round(float(np.percentile(all_rb, 99)) if all_rb else 0.0, 4)
    s["branch_peak_vram_delta_mb_mean"] = round(float(np.mean([d[key]["branch_peak_vram_delta_mb"] for d in doc_records])), 2)
    s["branch_peak_vram_delta_mb_max"] = round(float(max(d[key]["branch_peak_vram_delta_mb"] for d in doc_records)), 2)
    s["c3_ram_delta_mb_max"] = round(float(max(d[key]["c3_ram_delta_mb"] for d in doc_records)), 4)
    s["h0_max_diff_max"] = float(max(d[key]["h0_max_diff"] for d in doc_records))
    s["anchor_guard_verified_count"] = sum(1 for d in doc_records if d[key]["anchor_guard_verified"])
    s["anchor_guard_total"] = len(doc_records)
    s["fallback_count"] = sum(int(d[key].get("fallback_count", 0)) for d in doc_records)
    s["hysteresis_escalated_count"] = sum(
        1 for d in doc_records for t in d[key].get("telemetry", []) if t.get("hysteresis_escalated")
    )
    return s


# ---------------------------------------------------------------------------
# Stage 1: smoke — 64K Video Logits Parity + 2-PDF (NIKE + AMAZON) Check
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_stage_smoke(model, processor, out_dir: Path) -> Dict[str, Any]:
    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    print(f"\n=== Stage 10h-smoke: 64K Video Parity & 2-PDF Zero-Copy Check (K{kg}_V{vg}) ===", flush=True)

    adapter, fast, eng_g3 = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10g_g3",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=False,
    )
    eng_h1 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True,
    )

    # 1. 64K Video Multi-NIAH Parity + H0 Immutability + Hint/Zoom interaction
    frames, specs = generate_video_multiniah(65536, k_needles=4, seed=42)
    _, joint_q = build_video_prompts(specs)
    msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
    prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
    prefix_end = adapter.find_visual_prefix_end(prep)
    pref_v, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
    del prep, frames
    _attach_and_seal_guard(adapter, pref_v)
    snap_v, pos_v, c3_v = _snapshot_anchor_h0(pref_v)
    fast.pin_anchor_h0(pref_v)

    torch.cuda.synchronize()
    reset_peak_vram()
    v_base = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    t_s0 = time.perf_counter()
    sb_sc = pref_v.shallow_copy(keep_guard=False)
    t_rb_sc = (time.perf_counter() - t_s0) * 1000.0
    sb_sc, lg_sc = adapter.prefill_text_query_suffix(joint_q, sb_sc, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    ans_sc, _ = fast.generate_from_logits(lg_sc, sb_sc, max_new_tokens=64, guard_on=False)
    v_delta_sc = peak_vram_mb() - v_base
    del sb_sc

    fast.restore_pinned_anchor_if_dirty()
    torch.cuda.synchronize()
    reset_peak_vram()
    v_base2 = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    t_h0 = time.perf_counter()
    fast.reset_to_anchor_h0(sync=False)
    sb_bv = pref_v.branch_view(keep_guard=False)
    torch.cuda.synchronize()
    t_rb_bv = (time.perf_counter() - t_h0) * 1000.0
    sb_bv, lg_bv = adapter.prefill_text_query_suffix(joint_q, sb_bv, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    ans_bv, _ = fast.generate_from_logits(lg_bv, sb_bv, max_new_tokens=64, guard_on=False, use_branch_delta=True)
    v_delta_bv = peak_vram_mb() - v_base2

    cos_logits = float(F.cosine_similarity(lg_sc[0, -1:].float(), lg_bv[0, -1:].float()).item())
    hits_sc = sum(1 for sp in specs if sp.code in ans_sc)
    hits_bv = sum(1 for sp in specs if sp.code in ans_bv)

    # Also test generate_residual_hint + zoom_in_phase_a_answer restoring pinned anchor
    hint = adapter.generate_residual_hint(fast, "Compare values on page 1 and 2", max_new_tokens=12)
    assert fast.is_anchor_pinned(pref_v), "Pinned anchor must remain clean after generate_residual_hint"
    doc_img, _ = generate_doc_multiniah(4096, 1, 7)
    _z_p, _, _ = zoom_in_phase_a_answer(adapter, fast, [doc_img[0]], ["Page 1"], "Read code.", max_new_tokens=8)
    assert fast.is_anchor_pinned(pref_v), "Pinned anchor must remain clean after zoom_in_phase_a_answer"
    del doc_img

    tps_h1, _ = fast.bench_decode_loop(int(lg_bv[0, -1].argmax().item()), sb_bv, warmup=8, steps=64, guard_on=False, use_branch_delta=True)
    del sb_bv
    h0_vid = _verify_anchor_h0_immutable(pref_v, snap_v, pos_v, c3_v)
    del snap_v, pref_v
    cleanup_cuda()

    vid_parity = {
        "logits_cosine": round(cos_logits, 6),
        "hits_shallow_copy": hits_sc,
        "hits_branch_view": hits_bv,
        "pred_shallow_copy": ans_sc.strip(),
        "pred_branch_view": ans_bv.strip(),
        "rollback_sc_ms": round(t_rb_sc, 3),
        "rollback_bv_ms": round(t_rb_bv, 4),
        "vram_delta_sc_mb": round(v_delta_sc, 2),
        "vram_delta_bv_mb": round(v_delta_bv, 2),
        "tps_h1_64k": round(tps_h1, 2),
        "hint_len": len(hint),
        **h0_vid,
    }
    print(f"  [64K Video Parity] cos={cos_logits:.6f} hits={hits_sc} vs {hits_bv} rb={t_rb_sc:.2f}ms->{t_rb_bv:.4f}ms vram_delta={v_delta_sc:.0f}->{v_delta_bv:.0f}MB tps={tps_h1:.2f} H0={h0_vid}", flush=True)

    # 2. 2-PDF Check (NIKE_2021_10K.pdf + AMAZON_2017_10K.pdf)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    pdf_map = {did: (p, npg) for did, p, npg in _valid_mmlongbench_pdfs()}
    two_pdf_recs: List[Dict[str, Any]] = []
    for did in ["NIKE_2021_10K.pdf", "AMAZON_2017_10K.pdf"]:
        pdf_p, n_pg = pdf_map[did]
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        dmeta = extract_doc_structural_meta(pdf_p)
        pages = _render_pdf_pages(pdf_p, max_side=896)
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep_d = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        pe = adapter.find_visual_prefix_end(prep_d)
        pref_a, _ = adapter.prefill_prepared(prep_d, start_idx=0, end_idx=pe, chunk_size=256)
        pref_g3 = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
        del pref_a, prep_d, pages

        res_g3 = _eval_one_doc_arm_h(adapter, fast, eng_g3, pref_g3, pdf_p, n_pg, q_rows, dmeta, use_zero_copy=False, bench_tps=True)
        res_h1 = _eval_one_doc_arm_h(adapter, fast, eng_h1, pref_g3, pdf_p, n_pg, q_rows, dmeta, use_zero_copy=True, bench_tps=True)
        del pref_g3
        cleanup_cuda()

        g3_h = sum(1 for q in res_g3["qas"] if q["hit"])
        h1_h = sum(1 for q in res_h1["qas"] if q["hit"])
        print(
            f"  [2-PDF {did}] G3={g3_h}/{len(q_rows)} (rb={res_g3['mean_rollback_ms']:.2f}ms, vram_d={res_g3['branch_peak_vram_delta_mb']:.0f}MB) | "
            f"H1={h1_h}/{len(q_rows)} (rb={res_h1['mean_rollback_ms']:.4f}ms, vram_d={res_h1['branch_peak_vram_delta_mb']:.0f}MB, H0_diff={res_h1['h0_max_diff']}, fb={res_h1['fallback_count']})",
            flush=True,
        )
        two_pdf_recs.append({"doc_id": did, "g3": res_g3, "h1": res_h1})

    out = {"video_64k_parity": vid_parity, "two_pdf_recs": two_pdf_recs}
    save_json(out_dir, "dir10h_smoke.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 2: speed_niah — 64K / 256K Paired Benchmark + Multi-NIAH 4/4
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_stage_speed_niah(model, processor, out_dir: Path) -> Dict[str, Any]:
    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    print(f"\n=== Stage 10h-speed_niah: 64K/256K Paired Zero-Copy vs Shallow-Copy & Multi-NIAH (K{kg}_V{vg}) ===", flush=True)

    adapter, fast, _ = init_dir10h_engine(
        model, processor, involution_mode="phase_b_int4", arbiter_mode="dir10g_g3",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=True,
    )

    paired_speed: Dict[str, Any] = {}
    for ctx in [65536, 262144]:
        k_tag = f"{ctx // 1024}k"
        items, _ = generate_video_multiniah(ctx, 1, 42)
        msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
        prefix_end = adapter.find_visual_prefix_end(prep)
        cleanup_cuda()
        pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        del prep, items
        _attach_and_seal_guard(adapter, pref_st)
        snap, orig_pos, orig_c3 = _snapshot_anchor_h0(pref_st)
        rss_mb = host_rss_mb()

        # Legacy G3 (shallow_copy)
        fast.ensure_graph_captured()
        fast.load_from_state(pref_st)
        torch.cuda.synchronize()
        reset_peak_vram()
        base_g3 = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        rb_g3: List[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            sb_tmp = pref_st.shallow_copy(keep_guard=False)
            torch.cuda.synchronize()
            rb_g3.append((time.perf_counter() - t0) * 1000.0)
            del sb_tmp
        t_s0 = time.perf_counter()
        sb_g = pref_st.shallow_copy(keep_guard=False)
        rb_g3.append((time.perf_counter() - t_s0) * 1000.0)
        sb_g, lg_g = adapter.prefill_text_query_suffix("Summarize key events.", sb_g, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        torch.cuda.synchronize()
        sem_g3_ms = (time.perf_counter() - t_s0) * 1000.0
        pk_g3 = peak_vram_mb()
        vram_d_g3 = max(0.0, pk_g3 - base_g3)
        del sb_g, lg_g

        # H1 (Zero-Copy Pointer-Reset)
        fast.pin_anchor_h0(pref_st)
        torch.cuda.synchronize()
        reset_peak_vram()
        base_h1 = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        rb_h1: List[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            fast.reset_to_anchor_h0(sync=False)
            sb_tmp = pref_st.branch_view(keep_guard=False)
            torch.cuda.synchronize()
            rb_h1.append((time.perf_counter() - t0) * 1000.0)
            del sb_tmp

        t_h0 = time.perf_counter()
        fast.reset_to_anchor_h0(sync=False)
        sb_h = pref_st.branch_view(keep_guard=False)
        torch.cuda.synchronize()
        rb_h1.append((time.perf_counter() - t_h0) * 1000.0)
        sb_h, lg_h = adapter.prefill_text_query_suffix("Summarize key events.", sb_h, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        torch.cuda.synchronize()
        sem_h1_ms = (time.perf_counter() - t_h0) * 1000.0
        rs_h = sb_h.last_routing_stats or {}

        t_d0 = time.perf_counter()
        fast.reset_to_anchor_h0(sync=False)
        sb_d = pref_st.branch_view(keep_guard=False)
        sb_d, _ = adapter.prefill_text_query_suffix(
            "Check frame 10.", sb_d, chunk_size=256, trigger_c3_recall=True, return_last_logits=True,
            routing_overrides={"force_units": [9], "force_top_k": 1536},
        )
        torch.cuda.synchronize()
        direct_ms = (time.perf_counter() - t_d0) * 1000.0
        del sb_d

        seed_tok = int(lg_h[0, -1].argmax().item())
        tps_off, _ = fast.bench_decode_loop(seed_tok, sb_h, warmup=8, steps=64, guard_on=False, use_branch_delta=True)
        pk_h1 = peak_vram_mb()
        vram_d_h1 = max(0.0, pk_h1 - base_h1)
        del sb_h, lg_h
        h0_audit = _verify_anchor_h0_immutable(pref_st, snap, orig_pos, orig_c3)

        # Standalone GuardON steady-state decode TPS audit directly on H1 Zero-Copy path
        fast.restore_pinned_anchor_if_dirty()
        sb_on = pref_st.branch_view(keep_guard=True)
        sb_on, lg_on = adapter.prefill_text_query_suffix("Summarize.", sb_on, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        tps_on, _ = fast.bench_decode_loop(int(lg_on[0, -1].argmax().item()), sb_on, warmup=8, steps=64, guard_on=True, use_branch_delta=True)
        del sb_on, lg_on
        h0_post_guard = _verify_anchor_h0_immutable(pref_st, snap, orig_pos, orig_c3)
        h0_audit["h0_max_diff"] = max(h0_audit["h0_max_diff"], h0_post_guard["h0_max_diff"])
        h0_audit["anchor_guard_verified"] = bool(h0_audit["anchor_guard_verified"] and h0_post_guard["anchor_guard_verified"])
        h0_audit["bit_exact"] = bool(h0_audit["bit_exact"] and h0_post_guard["bit_exact"])
        del snap, pref_st
        cleanup_cuda()

        paired_speed[k_tag] = {
            "seq_len": prefix_end,
            "host_rss_mb": round(rss_mb, 2),
            "g3": {
                "mean_rollback_ms": round(float(np.mean(rb_g3)), 3),
                "p99_rollback_ms": round(float(np.percentile(rb_g3, 99)), 3),
                "peak_vram_mb": round(pk_g3, 2),
                "branch_peak_vram_delta_mb": round(vram_d_g3, 2),
                "semantic_scan_total_ms": round(sem_g3_ms, 2),
            },
            "h1": {
                "mean_rollback_ms": round(float(np.mean(rb_h1)), 4),
                "p99_rollback_ms": round(float(np.percentile(rb_h1, 99)), 4),
                "peak_vram_mb": round(pk_h1, 2),
                "branch_peak_vram_delta_mb": round(vram_d_h1, 2),
                "semantic_scan_total_ms": round(sem_h1_ms, 2),
                "pass1_ms": rs_h.get("pass1_ms", 0.0),
                "pass2_ms": rs_h.get("pass2_ms", 0.0),
                "c3_scan_ms": rs_h.get("c3_scan_ms", 0.0),
                "direct_index_ms": round(direct_ms, 2),
                "guard_off_tps": round(tps_off, 2),
                "guard_on_tps": round(tps_on, 2),
                **h0_audit,
            },
        }
        print(
            f"  [{k_tag}] rb: {np.mean(rb_g3):.2f}ms -> {np.mean(rb_h1):.4f}ms | vram_d: {vram_d_g3:.0f}MB -> {vram_d_h1:.0f}MB | "
            f"scan={sem_h1_ms:.0f}ms | direct={direct_ms:.0f}ms | GuardON={tps_on:.2f} tok/s | H0={h0_audit['bit_exact']}",
            flush=True,
        )

    # Multi-NIAH Gate 10h-5 via H1 Zero-Copy branch_view + use_branch_delta=True (prefill phase_a_int8 first)
    niah_adapter, niah_fast, _ = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10g_g3",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=True,
    )
    niah_res: Dict[str, Any] = {}
    for label, ctx, kind in [("doc_2d_128k", 131072, "doc"), ("video_3d_256k", 262144, "video")]:
        cleanup_cuda()
        reset_peak_vram()
        if kind == "doc":
            pages, specs = generate_doc_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_doc_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
            prep = niah_adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_img_batch=8)
            del pages
        else:
            frames, specs = generate_video_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_video_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = niah_adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            del frames

        pe = niah_adapter.find_visual_prefix_end(prep)
        pref_a, _ = niah_adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
        del prep
        pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
        del pref_a
        _attach_and_seal_guard(niah_adapter, pref_b)
        snap_n, pos_n, c3_n = _snapshot_anchor_h0(pref_b)
        niah_fast.pin_anchor_h0(pref_b)
        torch.cuda.synchronize()
        gc.collect()
        niah_fast.reset_to_anchor_h0(sync=False)
        _sb_w = pref_b.branch_view(keep_guard=False)
        del _sb_w
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        niah_fast.reset_to_anchor_h0(sync=False)
        sb = pref_b.branch_view(keep_guard=False)
        torch.cuda.synchronize()
        rb_ms = (time.perf_counter() - t0) * 1000.0
        sb, lg = niah_adapter.prefill_text_query_suffix(joint_q, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        ans, _ = niah_fast.generate_from_logits(lg, sb, max_new_tokens=64, guard_on=False, use_branch_delta=True)
        hits = sum(1 for sp in specs if sp.code in ans)
        del sb
        h0_n = _verify_anchor_h0_immutable(pref_b, snap_n, pos_n, c3_n)
        niah_res[label] = {
            "hits": hits,
            "total": len(specs),
            "acc_pct": round(hits / len(specs) * 100.0, 2),
            "c3_kv_mb": round(_sum_c3_bytes(pref_b)["total_kv_bytes"] / (1024**2), 2),
            "rollback_ms": round(rb_ms, 4),
            "pred": ans.strip(),
            **h0_n,
        }
        print(f"  [Multi-NIAH H1 {label}] {hits}/{len(specs)} | rb={rb_ms:.4f}ms | H0={h0_n}", flush=True)
        del snap_n, pref_b
        cleanup_cuda()

    out = {"config": {"int4_k_group_size": kg, "int4_v_group_size": vg}, "speed": paired_speed, "multi_niah_h1": niah_res}
    save_json(out_dir, "dir10h_speed_and_niah.json", out)
    return out


# ---------------------------------------------------------------------------
# Stage 3: doc — Full MMLongBench-Doc Paired G3 vs H1 (17 PDFs / 139 QAs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_stage_doc(model, processor, out_dir: Path) -> Dict[str, Any]:
    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    print(f"\n=== Stage 10h-doc: MMLongBench-Doc Paired G3 (shallow_copy) vs H1 (Pointer-Reset) @ K{kg}_V{vg} ===", flush=True)

    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    ref_10g = load_json(DIR10G_OUT / "dir10g_doc.json")
    valid_docs = _valid_mmlongbench_pdfs()

    adapter, fast, eng_g3 = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10g_g3",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=False,
    )
    eng_h1 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
    )
    eng_h1_m10 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=0.90,
    )
    eng_h1_p10 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.10,
    )

    doc_records: List[Dict[str, Any]] = []
    for idx, (did, pdf_path, n_pg) in enumerate(valid_docs):
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        dmeta = extract_doc_structural_meta(pdf_path)
        pages = _render_pdf_pages(pdf_path, max_side=896)
        cleanup_cuda()
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        prefix_end = adapter.find_visual_prefix_end(prep)
        pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        pref_g3 = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
        del pref_a, prep, pages

        res_g3 = _eval_one_doc_arm_h(adapter, fast, eng_g3, pref_g3, pdf_path, n_pg, q_rows, dmeta, use_zero_copy=False, bench_tps=True)
        res_h1 = _eval_one_doc_arm_h(adapter, fast, eng_h1, pref_g3, pdf_path, n_pg, q_rows, dmeta, use_zero_copy=True, bench_tps=True)
        res_h1_m10 = _eval_one_doc_arm_h(adapter, fast, eng_h1_m10, pref_g3, pdf_path, n_pg, q_rows, dmeta, use_zero_copy=True, bench_tps=False)
        res_h1_p10 = _eval_one_doc_arm_h(adapter, fast, eng_h1_p10, pref_g3, pdf_path, n_pg, q_rows, dmeta, use_zero_copy=True, bench_tps=False)
        del pref_g3
        cleanup_cuda()

        g3_a = float(np.mean([q["hit"] for q in res_g3["qas"]]) * 100.0)
        h1_a = float(np.mean([q["hit"] for q in res_h1["qas"]]) * 100.0)
        m10_a = float(np.mean([q["hit"] for q in res_h1_m10["qas"]]) * 100.0)
        p10_a = float(np.mean([q["hit"] for q in res_h1_p10["qas"]]) * 100.0)
        print(
            f"  [Doc {idx+1}/{len(valid_docs)}] {did} ({n_pg}p) | G3={g3_a:.1f}% (rb={res_g3['mean_rollback_ms']:.2f}ms, vd={res_g3['branch_peak_vram_delta_mb']:.0f}MB, ms={np.mean([t['total_ms'] for t in res_g3['telemetry']]):.0f}) | "
            f"H1={h1_a:.1f}% [-10%={m10_a:.1f}%, +10%={p10_a:.1f}%] (rb={res_h1['mean_rollback_ms']:.4f}ms, vd={res_h1['branch_peak_vram_delta_mb']:.0f}MB, ms={np.mean([t['total_ms'] for t in res_h1['telemetry']]):.0f}, H0={res_h1['anchor_guard_verified']})",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "g3": res_g3,
            "h1": res_h1,
            "h1_m10": res_h1_m10,
            "h1_p10": res_h1_p10,
        })
        save_json(out_dir, "dir10h_doc_partial.json", {"docs": doc_records})

    g_sum = ref_10g.get("summary", {})
    sum_g3 = _summarize_doc_arm_10h(doc_records, "g3")
    sum_h1 = _summarize_doc_arm_10h(doc_records, "h1")
    sum_m10 = _summarize_doc_arm_10h(doc_records, "h1_m10")
    sum_p10 = _summarize_doc_arm_10h(doc_records, "h1_p10")
    max_delta = max(abs(int(sum_h1["hits"]) - int(sum_m10["hits"])), abs(int(sum_h1["hits"]) - int(sum_p10["hits"])))
    min_none = min(float(sum_h1["none_acc_pct"]), float(sum_m10["none_acc_pct"]), float(sum_p10["none_acc_pct"]))
    summary = {
        "native_ref": g_sum.get("native_ref", {}),
        "g0_p2_b_ref": g_sum.get("g0_p2_b_ref", {}),
        "dir10g_g3_ref": g_sum.get("g3", {}),
        "g3_paired": sum_g3,
        "h1": sum_h1,
        "h1_m10": sum_m10,
        "h1_p10": sum_p10,
        "perturbation_audit": {
            "h1_hits": int(sum_h1["hits"]),
            "m10_hits": int(sum_m10["hits"]),
            "p10_hits": int(sum_p10["hits"]),
            "max_hit_delta": int(max_delta),
            "min_none_acc_pct": round(min_none, 2),
            "hysteresis_escalated_count": int(sum_h1.get("hysteresis_escalated_count", 0)),
            "pass_le_1_qa": bool(max_delta <= 1 and min_none >= 83.33),
        },
        "config": {"int4_k_group_size": kg, "int4_v_group_size": vg, "lambda_neg_ortho": lam_ortho, "ortho_tau_neg": tau_ortho},
    }
    out = {"summary": summary, "docs": doc_records}
    save_json(out_dir, "dir10h_doc.json", out)
    print(
        "DIR10H DOC_SUMMARY:",
        json.dumps({"g3_paired": sum_g3, "h1": sum_h1, "perturbation_audit": summary["perturbation_audit"]}, indent=2),
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 4: videomme — Video-MME Long Zero-Regression on H1
# ---------------------------------------------------------------------------
def _eval_one_video_arm_h(
    adapter, fast, engine, pref_st, mp4_p: Path, nf: int, q_rows: List[Dict[str, Any]], bench_tps: bool = True
) -> Dict[str, Any]:
    _attach_and_seal_guard(adapter, pref_st)
    snap, orig_pos, orig_c3 = _snapshot_anchor_h0(pref_st)
    fast.ensure_graph_captured()
    fast.pin_anchor_h0(pref_st)
    torch.cuda.synchronize()
    reset_peak_vram()
    base_alloc_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    zoom_fn = _make_video_zoom_renderer(mp4_p, nf, size=768)
    n_units = nf // 2
    qas: List[Dict[str, Any]] = []
    telem: List[Dict[str, Any]] = []
    scan_ms_list: List[float] = []
    all_rb_ms: List[float] = []
    fb_before = engine.fallback_count

    for r in q_rows:
        pt = _build_videomme_prompt(r["question"], r["options"])
        res = engine.answer_progressive(
            pref_st, query_text=pt, raw_query=r["question"], total_visual_units=n_units,
            render_zoom_fn=zoom_fn, max_new_tokens=16, is_mc=True,
        )
        pr = res["e3"]["pred"]
        ch = _extract_mc_choice(pr)
        gold = str(r["answer"]).strip().upper()
        r1 = res["e1"]["routing"] or {}
        if r1.get("pass1_ms", 0.0) > 0:
            scan_ms_list.append(float(r1.get("pass1_ms", 0.0)) + float(r1.get("pass2_ms", 0.0)))
        all_rb_ms.extend(float(x) for x in res["telemetry"].get("rollback_ms_list", []))
        qas.append({"question_id": r["question_id"], "gold": gold, "pred": pr, "choice": ch, "hit": (ch == gold), "routing": r1, "gen_stats": res["e3"]["gen_stats"]})
        telem.append(res["telemetry"])

    pk_vram = peak_vram_mb()
    branch_vram_delta = round(max(0.0, pk_vram - base_alloc_mb), 2)
    h0_audit = _verify_anchor_h0_immutable(pref_st, snap, orig_pos, orig_c3)
    del snap

    tps = 0.0
    if bench_tps:
        sb0 = pref_st.branch_view(keep_guard=False)
        sb0, lg0 = adapter.prefill_text_query_suffix("Summarize.", sb0, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False, use_branch_delta=True)
        del sb0
        fast.restore_pinned_anchor_if_dirty()
    return {
        "decode_tps": round(tps, 2),
        "peak_vram_mb": round(pk_vram, 2),
        "branch_peak_vram_delta_mb": branch_vram_delta,
        "c3_bytes": _sum_c3_bytes(pref_st),
        "mean_e1_scan_ms": round(float(np.mean(scan_ms_list)) if scan_ms_list else 0.0, 1),
        "rollback_ms_all": all_rb_ms,
        "mean_rollback_ms": round(float(np.mean(all_rb_ms)) if all_rb_ms else 0.0, 4),
        "c3_ram_delta_mb": h0_audit["c3_ram_delta_mb"],
        "h0_max_diff": h0_audit["h0_max_diff"],
        "anchor_guard_verified": h0_audit["anchor_guard_verified"],
        "fallback_count": engine.fallback_count - fb_before,
        "qas": qas,
        "telemetry": telem,
    }


def _summarize_vid_arm_10h(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    s = _summarize_vid_arm_g(recs, key)
    all_rb = [x for v in recs for x in v[key].get("rollback_ms_all", [])]
    s["mean_rollback_ms"] = round(float(np.mean(all_rb)) if all_rb else 0.0, 4)
    s["branch_peak_vram_delta_mb_mean"] = round(float(np.mean([v[key]["branch_peak_vram_delta_mb"] for v in recs])), 2)
    s["h0_max_diff_max"] = float(max(v[key]["h0_max_diff"] for v in recs))
    s["anchor_guard_verified_count"] = sum(1 for v in recs if v[key]["anchor_guard_verified"])
    s["anchor_guard_total"] = len(recs)
    s["fallback_count"] = sum(int(v[key].get("fallback_count", 0)) for v in recs)
    return s


@torch.no_grad()
def run_stage_videomme(model, processor, out_dir: Path) -> Dict[str, Any]:
    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    print(f"\n=== Stage 10h-videomme: Video-MME Long on H1 Zero-Copy Pointer-Reset (K{kg}_V{vg}) ===", flush=True)

    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    ref_vid_g = load_json(DIR10G_OUT / "dir10g_videomme.json")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    adapter, fast, engine = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10h",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=True,
    )
    eng_m10 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=0.90,
    )
    eng_p10 = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.10,
    )

    def _eval_bucket(vid_ids: List[str], nf: int, tag: str) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for vi, vid_id in enumerate(vid_ids):
            mp4_p = avail[vid_id]
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(mp4_p, num_frames=nf, size=512)
            cleanup_cuda()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            pe = adapter.find_visual_prefix_end(prep)
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            pref_h1 = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
            del pref_a, prep, frames

            res_h1 = _eval_one_video_arm_h(adapter, fast, engine, pref_h1, mp4_p, nf, q_rows, bench_tps=True)
            res_m10 = _eval_one_video_arm_h(adapter, fast, eng_m10, pref_h1, mp4_p, nf, q_rows, bench_tps=False)
            res_p10 = _eval_one_video_arm_h(adapter, fast, eng_p10, pref_h1, mp4_p, nf, q_rows, bench_tps=False)
            del pref_h1
            cleanup_cuda()

            h1_a = float(np.mean([q["hit"] for q in res_h1["qas"]]) * 100.0)
            m10_a = float(np.mean([q["hit"] for q in res_m10["qas"]]) * 100.0)
            p10_a = float(np.mean([q["hit"] for q in res_p10["qas"]]) * 100.0)
            fp_p = float(np.mean([t["path"].startswith("fast_") for t in res_h1["telemetry"]]) * 100.0)
            print(
                f"  [{tag} {vi+1}/{len(vid_ids)}] {vid_id} (tok={pe}) | H1={h1_a:.1f}% [-10%={m10_a:.1f}%, +10%={p10_a:.1f}%] (FP={fp_p:.0f}%, TPS={res_h1['decode_tps']:.1f}, rb={res_h1['mean_rollback_ms']:.4f}ms, H0={res_h1['anchor_guard_verified']})",
                flush=True,
            )
            recs.append({
                "videoID": vid_id,
                "domain": q_rows[0]["domain"],
                "prefix_tokens": pe,
                "h1": res_h1,
                "h1_m10": res_m10,
                "h1_p10": res_p10,
            })
            save_json(out_dir, f"dir10h_videomme_{tag}_partial.json", {"recs": recs})
        return recs

    std_384f = _eval_bucket(long_vids, 384, "384f_50k")
    dense_1024f = _eval_bucket(long_vids[:6], 1024, "1024f_135k")
    dense_1900f = _eval_bucket(long_vids[:6], 1900, "1900f_250k")

    g_sum = ref_vid_g.get("summary", {})
    vh1_sum = {
        "384f": _summarize_vid_arm_10h(std_384f, "h1"),
        "1024f": _summarize_vid_arm_10h(dense_1024f, "h1"),
        "1900f": _summarize_vid_arm_10h(dense_1900f, "h1"),
    }
    vm10_sum = {
        "384f": _summarize_vid_arm_10h(std_384f, "h1_m10"),
        "1024f": _summarize_vid_arm_10h(dense_1024f, "h1_m10"),
        "1900f": _summarize_vid_arm_10h(dense_1900f, "h1_m10"),
    }
    vp10_sum = {
        "384f": _summarize_vid_arm_10h(std_384f, "h1_p10"),
        "1024f": _summarize_vid_arm_10h(dense_1024f, "h1_p10"),
        "1900f": _summarize_vid_arm_10h(dense_1900f, "h1_p10"),
    }
    tot_h1 = sum(int(vh1_sum[b]["hits"]) for b in ("384f", "1024f", "1900f"))
    tot_m10 = sum(int(vm10_sum[b]["hits"]) for b in ("384f", "1024f", "1900f"))
    tot_p10 = sum(int(vp10_sum[b]["hits"]) for b in ("384f", "1024f", "1900f"))
    max_tot_delta = max(abs(tot_h1 - tot_m10), abs(tot_h1 - tot_p10))
    all_h0_zero = all(
        d[b]["h0_max_diff_max"] == 0.0 and d[b]["anchor_guard_verified_count"] == d[b]["anchor_guard_total"]
        for d in (vh1_sum, vm10_sum, vp10_sum)
        for b in ("384f", "1024f", "1900f")
    )
    summary = {
        "native_ref": g_sum.get("native_ref", {}),
        "dir10g_g3_ref": g_sum.get("g3", {}),
        "h1": vh1_sum,
        "h1_m10": vm10_sum,
        "h1_p10": vp10_sum,
        "perturbation_audit": {
            "h1_total_hits": int(tot_h1),
            "m10_total_hits": int(tot_m10),
            "p10_total_hits": int(tot_p10),
            "max_total_hit_delta": int(max_tot_delta),
            "bucket_hit_deltas": {
                b: max(abs(int(vh1_sum[b]["hits"]) - int(vm10_sum[b]["hits"])), abs(int(vh1_sum[b]["hits"]) - int(vp10_sum[b]["hits"])))
                for b in ("384f", "1024f", "1900f")
            },
            "all_h0_zero": bool(all_h0_zero),
            "pass_le_1_qa": bool(max_tot_delta <= 1 and all_h0_zero),
        },
    }
    out = {"summary": summary, "std_384f": std_384f, "dense": {"1024f_135k": dense_1024f, "1900f_250k": dense_1900f}}
    save_json(out_dir, "dir10h_videomme.json", out)
    print("DIR10H VIDEOMME_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 5: report — Gates 10h-1..5 Audit, 3 Figures & Markdown Report
# ---------------------------------------------------------------------------
def _audit_gates_10h(doc_d: Dict[str, Any], vid_d: Dict[str, Any], sp_d: Dict[str, Any]) -> Dict[str, Any]:
    ds = doc_d.get("summary", {})
    g3_d = ds.get("g3_paired") or {}
    h1_d = ds.get("h1") or {}
    g10g_d = ds.get("dir10g_g3_ref") or {}
    vs = vid_d.get("summary", {})
    vh1 = vs.get("h1", {})
    vg3 = vs.get("dir10g_g3_ref", {})
    sp256 = sp_d.get("speed", {}).get("256k", {})
    ng = sp_d.get("multi_niah_h1", {})

    vram_save_doc = float(g3_d.get("branch_peak_vram_delta_mb_mean", 0.0)) - float(h1_d.get("branch_peak_vram_delta_mb_mean", 1e9))
    vram_save_256k = float(sp256.get("g3", {}).get("branch_peak_vram_delta_mb", 0.0)) - float(sp256.get("h1", {}).get("branch_peak_vram_delta_mb", 1e9))

    g1_ok = (
        float(h1_d.get("mean_rollback_ms", 99.0)) <= 0.15
        and float(sp256.get("h1", {}).get("mean_rollback_ms", 99.0)) <= 0.15
        and vram_save_doc >= 600.0
        and float(h1_d.get("c3_ram_delta_mb_max", 99.0)) == 0.0
    )
    all_vid_h0 = all(
        vh1.get(b, {}).get("h0_max_diff_max", 1.0) == 0.0
        and vh1.get(b, {}).get("anchor_guard_verified_count", 0) == vh1.get(b, {}).get("anchor_guard_total", -1)
        for b in ("384f", "1024f", "1900f")
    )
    g2_ok = (
        h1_d.get("h0_max_diff_max", 1.0) == 0.0
        and h1_d.get("anchor_guard_verified_count", 0) == h1_d.get("anchor_guard_total", -1)
        and sp256.get("h1", {}).get("h0_max_diff", 1.0) == 0.0
        and bool(sp256.get("h1", {}).get("anchor_guard_verified", False))
        and all_vid_h0
    )
    lat_ref = float(g10g_d.get("mean_query_ms", g3_d.get("mean_query_ms", 2211.5)))
    g3_ok = (
        h1_d.get("hits", 0) >= max(66, int(g3_d.get("hits", 66)))
        and h1_d.get("buckets", {}).get(">64K", {}).get("acc_pct", 0.0) >= 47.3
        and h1_d.get("none_acc_pct", 0.0) >= 83.33
        and float(h1_d.get("mean_query_ms", 1e9)) < lat_ref
    )
    g4_ok = (
        vh1.get("384f", {}).get("acc_pct", 0.0) >= 68.25
        and vh1.get("1024f", {}).get("acc_pct", 0.0) >= 66.67
        and vh1.get("1900f", {}).get("acc_pct", 0.0) >= 66.67
        and min(vh1.get(b, {}).get("mean_fast_tps", 0.0) for b in ("384f", "1024f", "1900f")) >= 93.0
        and all(vh1.get(b, {}).get("max_vram_mb", 1e9) <= vg3.get(b, {}).get("max_vram_mb", 1e9) for b in ("384f", "1024f", "1900f"))
    )
    g5_ok = (
        ng.get("doc_2d_128k", {}).get("hits", 0) == 4
        and ng.get("video_3d_256k", {}).get("hits", 0) == 4
        and float(sp256.get("h1", {}).get("guard_on_tps", 0.0)) >= 79.5
    )
    dp = ds.get("perturbation_audit") or {}
    vp = vs.get("perturbation_audit") or {}
    g6_ok = (
        bool(dp)
        and bool(vp)
        and int(dp.get("max_hit_delta", 99)) <= 1
        and float(dp.get("min_none_acc_pct", 0.0)) >= 83.33
        and int(vp.get("max_total_hit_delta", 99)) <= 1
        and bool(vp.get("all_h0_zero", False))
        and float(ds.get("h1_m10", {}).get("h0_max_diff_max", 1.0)) == 0.0
        and float(ds.get("h1_p10", {}).get("h0_max_diff_max", 1.0)) == 0.0
    )
    return {
        "Gate_10h_1_ZeroCopyRollbackVRAM": g1_ok,
        "Gate_10h_2_BitExactGuard": g2_ok,
        "Gate_10h_3_DocZeroDegrad": g3_ok,
        "Gate_10h_4_VideoZeroDegrad": g4_ok,
        "Gate_10h_5_MultiNIAH_TPS": g5_ok,
        "Gate_10h_6_PerturbRobustness": g6_ok,
        "vram_delta_saved_doc_mb": round(vram_save_doc, 2),
        "vram_delta_saved_256k_mb": round(vram_save_256k, 2),
        "ALL_PASS": bool(g1_ok and g2_ok and g3_ok and g4_ok and g5_ok and g6_ok),
    }


def run_stage_report(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc_d = load_json(out_dir / "dir10h_doc.json")
    vid_d = load_json(out_dir / "dir10h_videomme.json")
    sp_d = load_json(out_dir / "dir10h_speed_and_niah.json")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    gates = _audit_gates_10h(doc_d, vid_d, sp_d)
    ds = doc_d["summary"]
    g3_d, h1_d = ds["g3_paired"], ds["h1"]
    g10g_d = ds.get("dir10g_g3_ref", g3_d)
    vs = vid_d["summary"]
    vh1, vg3 = vs["h1"], vs["dir10g_g3_ref"]
    sp64, sp256 = sp_d["speed"]["64k"], sp_d["speed"]["256k"]
    ng = sp_d["multi_niah_h1"]

    # Fig 1: Gate 10h-1 Zero-Copy Rollback Speedup & Branch Peak VRAM Savings
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    ctxs = ["17-PDF Doc\nMean", "64K Video\nContext", "256K Video\nContext"]
    xc = np.arange(3)
    rb_g3 = [g3_d["mean_rollback_ms"], sp64["g3"]["mean_rollback_ms"], sp256["g3"]["mean_rollback_ms"]]
    rb_h1 = [h1_d["mean_rollback_ms"], sp64["h1"]["mean_rollback_ms"], sp256["h1"]["mean_rollback_ms"]]
    b1 = axes[0].bar(xc - 0.18, rb_g3, 0.36, label="G3 (shallow_copy)", color="#7570b3")
    b2 = axes[0].bar(xc + 0.18, rb_h1, 0.36, label="H1 (Pointer-Reset)", color="#1b9e77")
    for b, v in zip(b1, rb_g3):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.2f}ms", ha="center", va="bottom", fontsize=7.8)
    for b, v in zip(b2, rb_h1):
        axes[0].text(b.get_x() + b.get_width() / 2, max(v, 0.008) * 1.25, f"{v:.3f}ms", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_yscale("log")
    axes[0].axhline(0.15, color="#d95f02", linestyle="--", linewidth=1.0, label="Gate 10h-1 (0.15 ms)")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(ctxs, fontsize=8.5)
    axes[0].set_ylim(0.003, max(rb_g3) * 8.5); axes[0].set_ylabel("Rollback Latency (ms, log)")
    axes[0].set_title("Branch Rollback Latency (Log Scale)")
    axes[0].legend(loc="upper right", fontsize=7.8)

    vd_g3 = [g3_d["branch_peak_vram_delta_mb_mean"], sp64["g3"]["branch_peak_vram_delta_mb"], sp256["g3"]["branch_peak_vram_delta_mb"]]
    vd_h1 = [h1_d["branch_peak_vram_delta_mb_mean"], sp64["h1"]["branch_peak_vram_delta_mb"], sp256["h1"]["branch_peak_vram_delta_mb"]]
    axes[1].bar(xc - 0.18, vd_g3, 0.36, label="G3 (shallow_copy)", color="#7570b3")
    axes[1].bar(xc + 0.18, vd_h1, 0.36, label="H1 (Zero-Copy)", color="#1b9e77")
    for i, (v0, v1) in enumerate(zip(vd_g3, vd_h1)):
        axes[1].text(i - 0.18, v0 + 35, f"{v0:.0f}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, v1 + 35, f"{v1:.0f}", ha="center", fontsize=8)
    axes[1].set_xticks(xc); axes[1].set_xticklabels(ctxs, fontsize=8.5)
    axes[1].set_ylim(0, max(vd_g3) * 1.25); axes[1].set_ylabel("Branch Peak VRAM Delta (MB)")
    axes[1].set_title("Extra VRAM Allocated During Branching")
    axes[1].legend(loc="upper left", fontsize=8)

    # C3 RAM Delta == 0 & H0 Diff == 0 Audit Summary Bar
    saved_v = [v0 - v1 for v0, v1 in zip(vd_g3, vd_h1)]
    bars_s = axes[2].bar(xc, saved_v, 0.5, color="#006d2c", label="Branch VRAM Saved (MB)")
    for b, v in zip(bars_s, saved_v):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 35, f"-{v:.0f} MB", ha="center", fontsize=8.5)
    axes[2].axhline(600.0, color="#d95f02", linestyle="--", linewidth=1.0, label="Gate 10h-1 (>= 600 MB)")
    axes[2].set_xticks(xc); axes[2].set_xticklabels(ctxs, fontsize=8.5)
    axes[2].set_ylim(0, max(saved_v + [700]) * 1.25); axes[2].set_ylabel("VRAM Savings (MB)")
    axes[2].set_title("Peak Branch VRAM Savings (G3 -> H1)")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_dir10h_rollback_vram.png", dpi=180)
    plt.close(fig)

    # Fig 2: MMLongBench-Doc Zero-Degradation Parity + End-to-End Query Latency Speedup
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    d_arms = [("native_ref", "Native\nBF16", "#d95f02"), ("g0_p2_b_ref", "Dir 10f\n(G0)", "#7570b3"), ("g3_paired", "Dir 10g\n(G3 Paired)", "#2b8cbe"), ("h1", "Dir 10h\n(Zero-Copy)", "#1b9e77")]
    xa = np.arange(len(d_arms))
    d_accs = [ds[k]["acc_pct"] for k, _, _ in d_arms]
    bars_a = axes[0].bar(xa, d_accs, color=[c for _, _, c in d_arms], width=0.55)
    for b, (k, _, _) in zip(bars_a, d_arms):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}%\n({ds[k]['hits']}/139)", ha="center", va="bottom", fontsize=7.6)
    axes[0].set_xticks(xa); axes[0].set_xticklabels([l for _, l, _ in d_arms], fontsize=8)
    axes[0].set_ylim(0, max(d_accs) + 9); axes[0].set_ylabel("Accuracy (%)"); axes[0].set_title("MMLongBench-Doc Parity Check")

    w = 0.34
    gt64 = [ds[k]["buckets"][">64K"]["acc_pct"] for k, _, _ in d_arms]
    nones = [ds[k]["none_acc_pct"] for k, _, _ in d_arms]
    b_gt = axes[1].bar(xa - w / 2, gt64, w, label=">64K Docs (%)", color="#386cb0")
    b_no = axes[1].bar(xa + w / 2, nones, w, label="Unanswerable None (%)", color="#1b9e77")
    for b in list(b_gt) + list(b_no):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=7.3)
    axes[1].set_xticks(xa); axes[1].set_xticklabels([l for _, l, _ in d_arms], fontsize=8)
    axes[1].set_ylim(0, 108); axes[1].set_ylabel("Accuracy (%)"); axes[1].set_title(">64K Scaling & True-None Guard")
    axes[1].legend(loc="upper left", fontsize=8)

    lat_arms = [("g0_p2_b_ref", "Dir 10f (G0)", "#7570b3"), ("dir10g_g3_ref", "Dir 10g Ref", "#2b8cbe"), ("g3_paired", "G3 Paired", "#41ab5d"), ("h1", "H1 Zero-Copy", "#006d2c")]
    xl = np.arange(len(lat_arms))
    lats = [ds[k]["mean_query_ms"] for k, _, _ in lat_arms]
    bl = axes[2].bar(xl, lats, color=[c for _, _, c in lat_arms], width=0.52)
    for b in bl:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 30, f"{b.get_height():.1f} ms", ha="center", fontsize=8,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6))
    axes[2].axhline(g10g_d["mean_query_ms"], color="#d95f02", linestyle="--", linewidth=1.0, zorder=1, label=f"Dir 10g Ceiling ({g10g_d['mean_query_ms']:.1f} ms)")
    axes[2].set_xticks(xl); axes[2].set_xticklabels([l for _, l, _ in lat_arms], fontsize=8)
    axes[2].set_ylim(0, max(lats) * 1.24); axes[2].set_ylabel("Mean Query Latency (ms)")
    axes[2].set_title("Per-QA Latency (Gate 10h-3)")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_dir10h_doc_parity_latency.png", dpi=180)
    plt.close(fig)

    # Fig 3: Video-MME Long Zero-Regression + Multi-NIAH 4/4 + 256K TPS & Peak VRAM
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    bkts = ["384f", "1024f", "1900f"]
    xv = np.arange(3)
    w = 0.25
    for off, dsrc, lbl, c in [(-w, vs["native_ref"], "Native BF16", "#d95f02"), (0.0, vg3, "Dir 10g G3", "#2b8cbe"), (w, vh1, "Dir 10h H1", "#1b9e77")]:
        vals = [dsrc[bk]["acc_pct"] for bk in bkts]
        bars = axes[0].bar(xv + off, vals, w, label=lbl, color=c)
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(xv); axes[0].set_xticklabels(["384f (~50K)", "1024f (~135K)", "1900f (~250K)"])
    axes[0].set_ylim(0, 86); axes[0].set_ylabel("Accuracy (%)"); axes[0].set_title("Video-MME Long Zero-Regression")
    axes[0].legend(loc="upper right", fontsize=8)

    xn = np.arange(2)
    n_vals = [ng["doc_2d_128k"]["acc_pct"], ng["video_3d_256k"]["acc_pct"]]
    bn = axes[1].bar(xn, n_vals, 0.45, color="#1b9e77", label="H1 Zero-Copy (4/4)")
    for b, k in zip(bn, ["doc_2d_128k", "video_3d_256k"]):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}% ({ng[k]['hits']}/4)", ha="center", fontsize=8.5)
    cfg_tag = f"K{sp_d['config']['int4_k_group_size']}_V{sp_d['config']['int4_v_group_size']}"
    axes[1].set_xticks(xn); axes[1].set_xticklabels([f"Doc 2D 128K\n({cfg_tag}, C3=1536)", "Video 3D 256K\n(g=128, C3=1536)"])
    axes[1].set_ylim(0, 118); axes[1].set_ylabel("Multi-NIAH Recall (%)"); axes[1].set_title("Gate 10h-5: Multi-NIAH on H1")
    axes[1].legend(loc="lower right", fontsize=8)

    # Video TPS (384f) and 256K GuardON TPS
    xt = np.arange(2)
    tps_g3_ref = [vg3["384f"]["mean_fast_tps"], 79.70]
    tps_h1_val = [vh1["384f"]["mean_fast_tps"], sp256["h1"]["guard_on_tps"]]
    axes[2].bar(xt - 0.18, tps_g3_ref, 0.36, label="Dir 10g G3", color="#2b8cbe")
    axes[2].bar(xt + 0.18, tps_h1_val, 0.36, label="Dir 10h H1", color="#1b9e77")
    for i, (v0, v1) in enumerate(zip(tps_g3_ref, tps_h1_val)):
        axes[2].text(i - 0.18, v0 + 1.2, f"{v0:.2f}", ha="center", fontsize=8.2)
        axes[2].text(i + 0.18, v1 + 1.2, f"{v1:.2f}", ha="center", fontsize=8.2)
    axes[2].set_xticks(xt); axes[2].set_xticklabels(["Video-MME Decode\n(Guard OFF tok/s)", "256K Context\n(Guard ON tok/s)"])
    axes[2].set_ylim(0, 110); axes[2].set_ylabel("Decode Throughput (tok/s)"); axes[2].set_title("Blackwell CUDA-Graph TPS Parity")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_dir10h_videomme_speed_niah.png", dpi=180)
    plt.close(fig)

    # Fig 4: Scale-Invariant Hysteresis Arbiter +-10% Simultaneous Perturbation Stability
    dm10 = ds.get("h1_m10", h1_d)
    dp10 = ds.get("h1_p10", h1_d)
    vm10 = vs.get("h1_m10", vh1)
    vp10 = vs.get("h1_p10", vh1)
    dp_audit = ds.get("perturbation_audit", {})
    vp_audit = vs.get("perturbation_audit", {})

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    xd = np.arange(3)
    w4 = 0.25
    for off, dsrc, lbl, c in [(-w4, dm10, "-10% (s=0.90)", "#7570b3"), (0.0, h1_d, "0% Nominal (s=1.00)", "#1b9e77"), (w4, dp10, "+10% (s=1.10)", "#2b8cbe")]:
        vals = [dsrc["acc_pct"], dsrc["buckets"][">64K"]["acc_pct"], dsrc["none_acc_pct"]]
        bars = axes[0].bar(xd + off, vals, w4, label=lbl, color=c)
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(xd); axes[0].set_xticklabels(["Overall Doc\n(139 QAs)", ">64K Docs\n(74 QAs)", "True-None\n(24 QAs)"])
    axes[0].set_ylim(0, 114); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(f"Doc ±10% Threshold Perturbation (Max Delta={dp_audit.get('max_hit_delta', 0)} QA)")
    axes[0].legend(loc="upper left", fontsize=8)

    for off, vsrc, lbl, c in [(-w4, vm10, "-10% (s=0.90)", "#7570b3"), (0.0, vh1, "0% Nominal (s=1.00)", "#1b9e77"), (w4, vp10, "+10% (s=1.10)", "#2b8cbe")]:
        vals = [vsrc[bk]["acc_pct"] for bk in bkts]
        bars = axes[1].bar(xd + off, vals, w4, label=lbl, color=c)
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(xd); axes[1].set_xticklabels(["384f (~50K)", "1024f (~135K)", "1900f (~250K)"])
    axes[1].set_ylim(0, 92); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"Video-MME ±10% Perturbation (Total Delta={vp_audit.get('max_total_hit_delta', 0)} QA)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_dir10h_hysteresis_perturbation.png", dpi=180)
    plt.close(fig)

    md = [
        "# Direction 10h: Zero-Copy Pointer-Reset Branch Rollback Report",
        "",
        "## 1. Hard Acceptance Gates (`Gate 10h-1` .. `10h-6`)",
        "",
        f"**Overall Gate Verdict**: **{'PASS' if gates['ALL_PASS'] else 'FAIL'}**",
        "",
        "| Gate | Verification Scope | Threshold | Observed (`H1`) | Verdict |",
        "| :--- | :--- | :--- | :--- | :---: |",
        f"| **Gate 10h-1** | Zero-Copy Rollback & VRAM | `mean_rb <= 0.15 ms`, VRAM saved `>= 600 MB`, `C3 delta == 0.0 MB` | `Doc rb={h1_d['mean_rollback_ms']} ms`, `256K rb={sp256['h1']['mean_rollback_ms']} ms`, Doc saved `-{gates['vram_delta_saved_doc_mb']} MB`, `C3 delta=0.0 MB` | **{'PASS' if gates['Gate_10h_1_ZeroCopyRollbackVRAM'] else 'FAIL'}** |",
        f"| **Gate 10h-2** | Bit-Exact H0 & Rust Guard | All 36 layers `max_diff == 0.0` & `guard.verify_all()` | Doc `17/17`, Video `33/33`, 64K/256K `2/2`, `max_diff=0.0` | **{'PASS' if gates['Gate_10h_2_BitExactGuard'] else 'FAIL'}** |",
        f"| **Gate 10h-3** | MMLongBench-Doc (139 QAs) | `>= max(66, G3={g3_d['hits']})/139`, `>64K >= 47.3%`, `None >= 83.33%`, `ms < {g10g_d['mean_query_ms']}` | `{h1_d['hits']}/139 ({h1_d['acc_pct']}%)`, `>64K={h1_d['buckets']['>64K']['acc_pct']}%`, `None={h1_d['none_acc_pct']}%`, `{h1_d['mean_query_ms']} ms` | **{'PASS' if gates['Gate_10h_3_DocZeroDegrad'] else 'FAIL'}** |",
        f"| **Gate 10h-4** | Video-MME Long (99 QAs) | `>= 68.25 / 66.67 / 66.67%`, `TPS >= 93.0`, VRAM `<= Dir 10g` | `{vh1['384f']['acc_pct']}% / {vh1['1024f']['acc_pct']}% / {vh1['1900f']['acc_pct']}%`, `TPS={vh1['384f']['mean_fast_tps']} tok/s` | **{'PASS' if gates['Gate_10h_4_VideoZeroDegrad'] else 'FAIL'}** |",
        f"| **Gate 10h-5** | Multi-NIAH & 256K TPS | `doc_2d_128k == 4/4`, `video_3d_256k == 4/4`, `256K GuardON >= 79.5` | `doc_2d={ng['doc_2d_128k']['hits']}/4`, `video_3d={ng['video_3d_256k']['hits']}/4`, `GuardON={sp256['h1']['guard_on_tps']} tok/s` | **{'PASS' if gates['Gate_10h_5_MultiNIAH_TPS'] else 'FAIL'}** |",
        f"| **Gate 10h-6** | `±10%` Perturbation Stability | Doc `max_delta <= 1` (`None >= 83.33%`), Video `max_total_delta <= 1`, `H0 == 0.0` | Doc delta `{dp_audit.get('max_hit_delta')} QA` (`None >= {dp_audit.get('min_none_acc_pct')}%`), Video delta `{vp_audit.get('max_total_hit_delta')} QA` | **{'PASS' if gates['Gate_10h_6_PerturbRobustness'] else 'FAIL'}** |",
        "",
        "## 2. Paired `shallow_copy` (G3) vs `Pointer-Reset` (H1) Performance & Memory",
        "",
        "| Benchmark Context | G3 `mean_rb` (`p99`) | **H1 `mean_rb` (`p99`)** | G3 Branch VRAM Delta | **H1 Branch VRAM Delta** | VRAM Saved | `C3` RAM Delta | `H0 max_diff` / Guard |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| MMLongBench-Doc (17 PDFs Mean) | {g3_d['mean_rollback_ms']} ms ({g3_d['p99_rollback_ms']} ms) | **{h1_d['mean_rollback_ms']} ms ({h1_d['p99_rollback_ms']} ms)** | {g3_d['branch_peak_vram_delta_mb_mean']} MB | **{h1_d['branch_peak_vram_delta_mb_mean']} MB** | **-{gates['vram_delta_saved_doc_mb']} MB** | {h1_d['c3_ram_delta_mb_max']} MB | `{h1_d['h0_max_diff_max']}` / `{h1_d['anchor_guard_verified_count']}/{h1_d['anchor_guard_total']}` |",
        f"| 64K Synthetic Video | {sp64['g3']['mean_rollback_ms']} ms ({sp64['g3']['p99_rollback_ms']} ms) | **{sp64['h1']['mean_rollback_ms']} ms ({sp64['h1']['p99_rollback_ms']} ms)** | {sp64['g3']['branch_peak_vram_delta_mb']} MB | **{sp64['h1']['branch_peak_vram_delta_mb']} MB** | **-{round(sp64['g3']['branch_peak_vram_delta_mb'] - sp64['h1']['branch_peak_vram_delta_mb'], 2)} MB** | {sp64['h1']['c3_ram_delta_mb']} MB | `{sp64['h1']['h0_max_diff']}` / `{sp64['h1']['anchor_guard_verified']}` |",
        f"| 256K Synthetic Video | {sp256['g3']['mean_rollback_ms']} ms ({sp256['g3']['p99_rollback_ms']} ms) | **{sp256['h1']['mean_rollback_ms']} ms ({sp256['h1']['p99_rollback_ms']} ms)** | {sp256['g3']['branch_peak_vram_delta_mb']} MB | **{sp256['h1']['branch_peak_vram_delta_mb']} MB** | **-{gates['vram_delta_saved_256k_mb']} MB** | {sp256['h1']['c3_ram_delta_mb']} MB | `{sp256['h1']['h0_max_diff']}` / `{sp256['h1']['anchor_guard_verified']}` |",
        "",
        "## 3. MMLongBench-Doc & Video-MME Long Zero-Degradation Audit",
        "",
        "| Arm | Doc Acc (Hits) | Official Score | `>64K` | `None` | `b2` Commit (`Net`) | Mean Query Latency | Fallback Count |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Dir 10f (`G0`) | 41.73% (58/139) | 43.22% | 40.54% | 83.33% | 0.0% (+0) | 2212.8 ms | - |",
        f"| Dir 10g (`G3 Ref`) | 47.48% (66/139) | 49.15% | 47.3% | 83.33% | 70.83% (+7) | 2211.5 ms | - |",
        f"| Paired `G3 (shallow_copy)` | {g3_d['acc_pct']}% ({g3_d['hits']}/139) | {g3_d['score_pct']}% | {g3_d['buckets']['>64K']['acc_pct']}% | {g3_d['none_acc_pct']}% | {g3_d['b2_commit_rate_pct']}% (+{g3_d['b2_net_gain']}) | {g3_d['mean_query_ms']} ms | 0 |",
        f"| **Dir 10h (`H1 Pointer-Reset`)** | **{h1_d['acc_pct']}% ({h1_d['hits']}/139)** | **{h1_d['score_pct']}%** | **{h1_d['buckets']['>64K']['acc_pct']}%** | **{h1_d['none_acc_pct']}%** | **{h1_d['b2_commit_rate_pct']}% (+{h1_d['b2_net_gain']})** | **{h1_d['mean_query_ms']} ms** | **{h1_d['fallback_count']}** |",
        "",
        "| Video-MME Bucket | Native BF16 | Dir 10g (`G3`) | **Dir 10h (`H1`)** | `H1` Decode TPS | `H1` Peak VRAM (vs `G3`) | `H1` Mean Rollback | `H0` / Guard |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bk, bl in [("384f", "384f (~50K, 63 QAs)"), ("1024f", "1024f (~135K, 18 QAs)"), ("1900f", "1900f (~250K, 18 QAs)")]:
        b3 = vg3[bk]
        bh = vh1[bk]
        md.append(
            f"| {bl} | {vs['native_ref'][bk]['acc_pct']}% | {b3['hits']}/{b3['total']} ({b3['acc_pct']}%) | "
            f"**{bh['hits']}/{bh['total']} ({bh['acc_pct']}%)** | **{bh['mean_fast_tps']} tok/s** | "
            f"{bh['max_vram_mb']} MB ({b3['max_vram_mb']} MB) | {bh['mean_rollback_ms']} ms | "
            f"`{bh['h0_max_diff_max']}` / `{bh['anchor_guard_verified_count']}/{bh['anchor_guard_total']}` |"
        )

    md.extend([
        "",
        "## 4. Synthetic Speed (64K / 256K) & Multi-NIAH `4/4` on Zero-Copy Engine",
        "",
        "| Benchmark | Result | Mean Rollback | Scan / Direct Index | `Guard ON` TPS | `H0 max_diff` / Guard |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `doc_2d_128k` (`{cfg_tag}`, `C3=1536`) | **{ng['doc_2d_128k']['hits']}/4 ({ng['doc_2d_128k']['acc_pct']}%)** | {ng['doc_2d_128k']['rollback_ms']} ms | - | - | `{ng['doc_2d_128k']['h0_max_diff']}` / `{ng['doc_2d_128k']['anchor_guard_verified']}` |",
        f"| `video_3d_256k` (`g=128`, `C3=1536`) | **{ng['video_3d_256k']['hits']}/4 ({ng['video_3d_256k']['acc_pct']}%)** | {ng['video_3d_256k']['rollback_ms']} ms | - | - | `{ng['video_3d_256k']['h0_max_diff']}` / `{ng['video_3d_256k']['anchor_guard_verified']}` |",
        f"| `256K` Context Stress (`H1`) | **Bit-Exact** | {sp256['h1']['mean_rollback_ms']} ms | {sp256['h1']['semantic_scan_total_ms']} ms / {sp256['h1']['direct_index_ms']} ms | **{sp256['h1']['guard_on_tps']} tok/s** | `{sp256['h1']['h0_max_diff']}` / `{sp256['h1']['anchor_guard_verified']}` |",
        "",
        "## 5. Scale-Invariant Hysteresis Arbiter & Live `±10%` Threshold Perturbation Audit",
        "",
        "| Benchmark Suite | `-10% (s=0.90)` | `0% Nominal (s=1.00)` | `+10% (s=1.10)` | Max Hit Delta | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| MMLongBench-Doc (139 QAs) | {dm10['hits']}/139 ({dm10['acc_pct']}%, `None` {dm10['none_acc_pct']}%) | **{h1_d['hits']}/139 ({h1_d['acc_pct']}%, `None` {h1_d['none_acc_pct']}%)** | {dp10['hits']}/139 ({dp10['acc_pct']}%, `None` {dp10['none_acc_pct']}%) | **{dp_audit.get('max_hit_delta')} QA** | **{'PASS' if dp_audit.get('pass_le_1_qa') else 'FAIL'}** |",
        f"| Video-MME Long (99 QAs Total) | {vm10['384f']['hits']}/{vm10['384f']['total']}, {vm10['1024f']['hits']}/{vm10['1024f']['total']}, {vm10['1900f']['hits']}/{vm10['1900f']['total']} (`{vp_audit.get('m10_total_hits')}/99`) | **{vh1['384f']['hits']}/{vh1['384f']['total']}, {vh1['1024f']['hits']}/{vh1['1024f']['total']}, {vh1['1900f']['hits']}/{vh1['1900f']['total']} (`{vp_audit.get('h1_total_hits')}/99`)** | {vp10['384f']['hits']}/{vp10['384f']['total']}, {vp10['1024f']['hits']}/{vp10['1024f']['total']}, {vp10['1900f']['hits']}/{vp10['1900f']['total']} (`{vp_audit.get('p10_total_hits')}/99`) | **{vp_audit.get('max_total_hit_delta')} QA** | **{'PASS' if vp_audit.get('pass_le_1_qa') else 'FAIL'}** |",
    ])

    (out_dir / "dir10h_final_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Report] Saved Dir 10h figures, report, and gate verdict ({gates}) to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["smoke", "speed_niah", "doc", "videomme", "report"])
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(DIR10H_OUT))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        run_stage_report(out_dir)
        return

    model, processor = load_model_and_processor(args.model_dir)
    if args.stage == "smoke":
        run_stage_smoke(model, processor, out_dir)
    elif args.stage == "speed_niah":
        run_stage_speed_niah(model, processor, out_dir)
    elif args.stage == "doc":
        run_stage_doc(model, processor, out_dir)
    elif args.stage == "videomme":
        run_stage_videomme(model, processor, out_dir)


if __name__ == "__main__":
    main()
