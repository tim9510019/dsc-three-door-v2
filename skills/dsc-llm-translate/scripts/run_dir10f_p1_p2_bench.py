#!/usr/bin/env python3
"""Direction 10f: P1 (Self-Phase-Locking Arbiter) + P2 (Module I Involution J^2=I) Benchmark.

Step 1 (P1): Pure routing upgrade (`arbiter_mode="p1_lock"`) preserving E3 gains while
  recovering True-None precision (>= 83.3%) and cutting Zoom triggers (< 50%).
Step 2 (P2): Multiplier-free common/differential-mode decomposition (X_+, X_-):
  - Phase A (`phase_a_int8`): Half-volume Pass-1/2 scan over X_+, lossless INT8 X_- restoration
  - Phase B (`phase_b_int4`): Asymmetric INT8 X_+ & packed INT4 X_- (-25% KV payload bytes)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dual_gate_branching_engine import DualGateBranchingEngine  # noqa: E402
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
    _make_pdf_zoom_renderer,
    _make_video_zoom_renderer,
    _summarize_doc_stage,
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
    ThreeDoorVLMConfig,
    peak_vram_mb,
    reset_peak_vram,
)

DIR10E_OUT = REPO_ROOT / "results" / "dir10e_dual_gate_branching"


def make_dir10f_config(involution_mode: str = "off", c3_recall_slots: int = 1536) -> ThreeDoorVLMConfig:
    return ThreeDoorVLMConfig(
        window_size=256,
        sink_size=4,
        c2_exact_cap=8192,
        c2_slots=4096,
        door2_stratified_ratio=0.15,
        c3_recall_slots=int(c3_recall_slots),
        c3_span_mode="unified_structural",
        c3_two_pass_routing=True,
        c3_probe_layers=(8, 12, 16, 20, 24, 28, 32),
        c3_prior_weight_shallow=0.55,
        c3_prior_weight_mid=0.40,
        c3_prior_weight_deep=0.25,
        c3_unit_temp=0.85,
        c3_unit_z_floor=0.8,
        c3_shared_ratio=0.65,
        c3_conf_gate_low=0.0,
        c3_conf_gate_high=0.0,
        c3_involution_mode=str(involution_mode),
    )


def init_dir10f_engine(
    model,
    processor,
    involution_mode: str = "off",
    arbiter_mode: str = "p1_lock",
    c3_recall_slots: int = 1536,
) -> Tuple[ThreeDoorQwen3VLAdapter, ThreeDoorBlackwellFastSession, DualGateBranchingEngine]:
    cfg = make_dir10f_config(involution_mode=involution_mode, c3_recall_slots=c3_recall_slots)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)
    engine = DualGateBranchingEngine(adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode=arbiter_mode)
    return adapter, fast, engine


def _convert_state_involution(state, target_mode: str):
    cp = state.shallow_copy(keep_guard=False)
    for st in cp.layer_states:
        if st.get("c3_archive") is not None:
            st["c3_archive"] = st["c3_archive"].clone_with_involution_mode(target_mode)
    return cp


def _sum_c3_bytes(state) -> Dict[str, int]:
    acc = {"common_kv_bytes": 0, "diff_kv_bytes": 0, "total_kv_bytes": 0, "meta_bytes": 0, "total_bytes": 0}
    for st in state.layer_states:
        ar = st.get("c3_archive")
        if ar is not None:
            mb = ar.memory_bytes()
            for k in acc:
                acc[k] += mb[k]
    return acc


def _valid_mmlongbench_pdfs() -> List[Tuple[str, Path, int]]:
    pdfs = sorted(glob.glob(str(REPO_ROOT / "data" / "mmlongbench_doc" / "documents" / "*.pdf")))
    valid_docs: List[Tuple[str, Path, int]] = []
    for p in pdfs:
        bn = os.path.basename(p)
        if "dr-vorappt" in bn or bn == "mmdetection-readthedocs-io-en-v2.18.0.pdf":
            continue
        try:
            n_pg = len(pdfium.PdfDocument(p))
            if n_pg <= 200:
                valid_docs.append((bn, Path(p), n_pg))
        except Exception:
            pass
    return valid_docs


# ---------------------------------------------------------------------------
# Phase 1 (P1): Pure Routing & Self-Phase-Locking Arbiter on MMLongBench-Doc
# ---------------------------------------------------------------------------
def _eval_one_doc_arm(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    engine: DualGateBranchingEngine,
    pref_st,
    pdf_path: Path,
    n_pg: int,
    q_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    zoom_fn = _make_pdf_zoom_renderer(pdf_path, n_pg)
    qas: List[Dict[str, Any]] = []
    telem: List[Dict[str, Any]] = []
    scan_ms_list: List[float] = []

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
        )
        pr = res["e3"]["pred"]
        hit, sc = score_mmlongbench_answer(pr, r["answer"], r["answer_format"])
        r1 = res["e1"]["routing"] or {}
        if r1.get("pass1_ms", 0.0) > 0:
            scan_ms_list.append(float(r1.get("pass1_ms", 0.0)) + float(r1.get("pass2_ms", 0.0)))
        qas.append({
            "question": r["question"],
            "gold": r["answer"],
            "fmt": r["answer_format"],
            "pred": pr,
            "hit": hit,
            "score": round(sc, 3),
            "routing": res["e3"]["routing"],
            "gen_stats": res["e3"]["gen_stats"],
        })
        telem.append(res["telemetry"])

    sb0, lg0 = adapter.prefill_text_query_suffix(
        "Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True
    )
    tps_fast, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False)
    pk_vram = peak_vram_mb()
    del sb0

    return {
        "decode_tps": round(tps_fast, 2),
        "peak_vram_mb": round(pk_vram, 2),
        "c3_bytes": _sum_c3_bytes(pref_st),
        "mean_e1_scan_ms": round(float(np.mean(scan_ms_list)) if scan_ms_list else 0.0, 1),
        "qas": qas,
        "telemetry": telem,
    }


def _summarize_doc_arm_full(doc_records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    s = _summarize_doc_stage(doc_records, key)
    all_t = [t for d in doc_records for t in d[key]["telemetry"]]
    p_counts: Dict[str, int] = {}
    for t in all_t:
        p_counts[t["path"]] = p_counts.get(t["path"], 0) + 1
    s["mean_tps"] = round(float(np.mean([d[key]["decode_tps"] for d in doc_records])), 2)
    s["max_vram_mb"] = round(float(max(d[key]["peak_vram_mb"] for d in doc_records)), 2)
    s["fast_path_pct"] = round(float(np.mean([t["path"].startswith("fast_") for t in all_t]) * 100.0), 2)
    s["zoom_trigger_pct"] = round(float(np.mean([t["zoom_ran"] for t in all_t]) * 100.0), 2)
    s["b2_trigger_pct"] = round(float(np.mean([t["b2_ran"] for t in all_t]) * 100.0), 2)
    s["mean_query_ms"] = round(float(np.mean([t["total_ms"] for t in all_t])), 1)
    s["mean_e1_scan_ms"] = round(float(np.mean([d[key]["mean_e1_scan_ms"] for d in doc_records if d[key]["mean_e1_scan_ms"] > 0])), 1)
    s["total_c3_kv_mb"] = round(sum(d[key]["c3_bytes"]["total_kv_bytes"] for d in doc_records) / (1024.0 * 1024.0), 2)
    s["path_counts"] = p_counts
    return s


def run_phase_p1_doc(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10f-P1: Self-Phase-Locking Arbiter on Full MMLongBench-Doc (17 PDFs / 139 QAs) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    ref_10e = load_json(DIR10E_OUT / "dir10e_mmlongbench_doc.json")
    ref_by_id = {d["doc_id"]: d for d in ref_10e.get("docs", [])}
    valid_docs = _valid_mmlongbench_pdfs()

    adapter, fast, engine = init_dir10f_engine(model, processor, involution_mode="off", arbiter_mode="p1_lock")
    doc_records: List[Dict[str, Any]] = []

    for idx, (did, pdf_path, n_pg) in enumerate(valid_docs):
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=896)
        cleanup_cuda()
        reset_peak_vram()
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        prefix_end = adapter.find_visual_prefix_end(prep)
        pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        del prep, pages

        res_p1 = _eval_one_doc_arm(adapter, fast, engine, pref_st, pdf_path, n_pg, q_rows)
        del pref_st
        cleanup_cuda()

        ref = ref_by_id.get(did, {})
        nat_ref = ref.get("native", {})
        e0_ref = ref.get("dir10c_unified_v25", {})
        e3_ref = ref.get("e3", {})
        nat_acc = float(np.mean([q["hit"] for q in nat_ref.get("qas", [])]) * 100.0) if nat_ref.get("qas") else 0.0
        e3_acc = float(np.mean([q["hit"] for q in e3_ref.get("qas", [])]) * 100.0) if e3_ref.get("qas") else 0.0
        p1_acc = float(np.mean([q["hit"] for q in res_p1["qas"]]) * 100.0)
        zm_pct = float(np.mean([t["zoom_ran"] for t in res_p1["telemetry"]]) * 100.0)
        print(
            f"  [Doc {idx+1}/{len(valid_docs)}] {did} ({n_pg}p, tok={prefix_end}) | Nat={nat_acc:.1f}% | 10e-E3={e3_acc:.1f}% | "
            f"P1-Lock={p1_acc:.1f}% (Zoom={zm_pct:.0f}%, TPS={res_p1['decode_tps']:.1f}, VRAM={res_p1['peak_vram_mb']:.0f}MB)",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "native": nat_ref,
            "dir10c_unified_v25": e0_ref,
            "dir10e_e3": e3_ref,
            "p1_lock": res_p1,
        })
        save_json(out_dir, "dir10f_p1_doc_partial.json", {"docs": doc_records})

    e10_sum = ref_10e.get("summary", {})
    summary = {
        "native_ref": e10_sum.get("native_ref", {}),
        "dir10c_ref": e10_sum.get("e0_dir10c_ref", {}),
        "dir10e_e3_ref": e10_sum.get("e3", {}) | {"routing_telemetry": e10_sum.get("routing_telemetry", {})},
        "p1_lock": _summarize_doc_arm_full(doc_records, "p1_lock"),
    }
    out = {"summary": summary, "docs": doc_records}
    save_json(out_dir, "dir10f_p1_doc.json", out)
    print("DIR10F P1_DOC_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 2A (P2): Native Write/Scan Microbenchmark & Synthetic Multi-NIAH Gate
# ---------------------------------------------------------------------------
def run_phase_p2_speed_and_niah(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10f-P2 Speed & Multi-NIAH: Baseline vs Phase A (INT8 X_-) vs Phase B (INT4 X_-) ===", flush=True)
    modes = ("off", "phase_a_int8", "phase_b_int4")
    bench_ctx: Dict[str, Any] = {}

    for ctx in [65536, 262144]:
        k_tag = f"{ctx // 1024}k"
        items, _ = generate_video_multiniah(ctx, 1, 42)
        msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
        prep = None
        bench_ctx[k_tag] = {}

        for mode in modes:
            adapter, fast, _ = init_dir10f_engine(model, processor, involution_mode=mode, arbiter_mode="p1_lock")
            if prep is None:
                prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
            prefix_end = adapter.find_visual_prefix_end(prep)
            cleanup_cuda()
            reset_peak_vram()

            t_pref0 = time.perf_counter()
            pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
            torch.cuda.synchronize()
            pref_s = time.perf_counter() - t_pref0
            c3_bytes = _sum_c3_bytes(pref_st)
            rss_mb = host_rss_mb()

            # Timed Semantic Pass-1 + Pass-2 scan
            t_s0 = time.perf_counter()
            sb_s = pref_st.shallow_copy(keep_guard=False)
            sb_s, lg_s = adapter.prefill_text_query_suffix("Summarize key events.", sb_s, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            torch.cuda.synchronize()
            sem_ms = (time.perf_counter() - t_s0) * 1000.0
            rs_s = sb_s.last_routing_stats or {}

            # Timed O(1) Direct-Index lookup (`recall_by_units`)
            t_d0 = time.perf_counter()
            sb_d = pref_st.shallow_copy(keep_guard=False)
            sb_d, _ = adapter.prefill_text_query_suffix(
                "Check frame 10.", sb_d, chunk_size=256, trigger_c3_recall=True, return_last_logits=True,
                routing_overrides={"force_units": [9], "force_top_k": 1536},
            )
            torch.cuda.synchronize()
            direct_ms = (time.perf_counter() - t_d0) * 1000.0
            del sb_d

            # Guard OFF / ON Decode TPS (re-sealing fresh guard safely)
            seed_tok = int(lg_s[0, -1].argmax().item())
            tps_off, _ = fast.bench_decode_loop(seed_tok, sb_s.shallow_copy(keep_guard=False), warmup=8, steps=64, guard_on=False)
            st_g = adapter.init_state(with_guard=True)
            sb_s.guard = st_g.guard
            sb_s.guard.seal(sb_s.layer_states)
            tps_on, ms_on = fast.bench_decode_loop(seed_tok, sb_s, warmup=8, steps=64, guard_on=True)
            pk_vram = peak_vram_mb()
            del sb_s, pref_st
            cleanup_cuda()

            bench_ctx[k_tag][mode] = {
                "seq_len": prefix_end,
                "prefill_s": round(pref_s, 2),
                "host_rss_mb": round(rss_mb, 2),
                "peak_vram_mb": round(pk_vram, 2),
                "c3_bytes": c3_bytes,
                "pass1_ms": rs_s.get("pass1_ms", 0.0),
                "pass2_ms": rs_s.get("pass2_ms", 0.0),
                "c3_p1_ms": rs_s.get("c3_p1_ms", 0.0),
                "c3_p2_ms": rs_s.get("c3_p2_ms", 0.0),
                "c3_scan_ms": rs_s.get("c3_scan_ms", 0.0),
                "semantic_scan_total_ms": round(sem_ms, 2),
                "direct_index_ms": round(direct_ms, 2),
                "guard_off_tps": round(tps_off, 2),
                "guard_on_tps": round(tps_on, 2),
                "top_units": rs_s.get("top_vis_units", []),
            }

        b0 = bench_ctx[k_tag]["off"]
        for mode in ("phase_a_int8", "phase_b_int4"):
            bm = bench_ctx[k_tag][mode]
            bm["kv_saved_pct"] = round((1.0 - bm["c3_bytes"]["total_kv_bytes"] / max(1, b0["c3_bytes"]["total_kv_bytes"])) * 100.0, 2)
            bm["scan_speedup_x"] = round(b0["semantic_scan_total_ms"] / max(1e-3, bm["semantic_scan_total_ms"]), 2)
            bm["c3_scan_speedup_x"] = round(b0["c3_scan_ms"] / max(1e-3, bm["c3_scan_ms"]), 2)
            bm["pass1_speedup_x"] = round(b0["pass1_ms"] / max(1e-3, bm["pass1_ms"]), 2)
        print(
            f"  [{k_tag}] off: scan={b0['semantic_scan_total_ms']:.0f}ms (c3={b0['c3_scan_ms']:.0f}ms, p1={b0['pass1_ms']:.0f}ms), direct={b0['direct_index_ms']:.0f}ms, kv={b0['c3_bytes']['total_kv_bytes']/1e6:.1f}MB | "
            f"PhaseA: scan={bench_ctx[k_tag]['phase_a_int8']['semantic_scan_total_ms']:.0f}ms ({bench_ctx[k_tag]['phase_a_int8']['scan_speedup_x']}x, c3={bench_ctx[k_tag]['phase_a_int8']['c3_scan_speedup_x']}x), direct={bench_ctx[k_tag]['phase_a_int8']['direct_index_ms']:.0f}ms | "
            f"PhaseB: scan={bench_ctx[k_tag]['phase_b_int4']['semantic_scan_total_ms']:.0f}ms ({bench_ctx[k_tag]['phase_b_int4']['scan_speedup_x']}x, c3={bench_ctx[k_tag]['phase_b_int4']['c3_scan_speedup_x']}x), kv_saved={bench_ctx[k_tag]['phase_b_int4']['kv_saved_pct']}%, 256K_ON={bench_ctx[k_tag]['phase_b_int4']['guard_on_tps']} tok/s",
            flush=True,
        )
        del prep, items
        cleanup_cuda()

    # Synthetic Multi-NIAH Zero-Regression Gate (K=4) across Phase A and Phase B
    niah_gate: Dict[str, Any] = {}
    for label, ctx, kind in [("doc_2d_128k", 131072, "doc"), ("video_3d_256k", 262144, "video")]:
        adapter_a, fast_a, _ = init_dir10f_engine(model, processor, involution_mode="phase_a_int8", c3_recall_slots=4096)
        cleanup_cuda()
        reset_peak_vram()
        if kind == "doc":
            pages, specs = generate_doc_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_doc_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
            prep = adapter_a.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_img_batch=8)
            del pages
        else:
            frames, specs = generate_video_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_video_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter_a.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            del frames

        prefix_end = adapter_a.find_visual_prefix_end(prep)
        pref_a, _ = adapter_a.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        pref_b = _convert_state_involution(pref_a, "phase_b_int4")
        del prep

        niah_gate[label] = {}
        # Test C3=1536 and C3=4096 on Doc 128K; standard C3=1536 on Video 256K
        c3_budgets = [1536, 4096] if kind == "doc" else [1536]
        for st_arm, mname in [(pref_a, "phase_a_int8"), (pref_b, "phase_b_int4")]:
            niah_gate[label][mname] = {}
            for k_bud in c3_budgets:
                adapter_a.tcfg.c3_recall_slots = int(k_bud)
                sb = st_arm.shallow_copy(keep_guard=False)
                sb, lg = adapter_a.prefill_text_query_suffix(joint_q, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
                ans, _ = fast_a.generate_from_logits(lg, sb, max_new_tokens=64, guard_on=False)
                hits = sum(1 for sp in specs if sp.code in ans)
                niah_gate[label][mname][f"c3_{k_bud}"] = {"hits": hits, "total": len(specs), "acc_pct": round(hits / len(specs) * 100.0, 2), "pred": ans.strip()}
                del sb
        print(f"  [NIAH {label}] {json.dumps(niah_gate[label])}", flush=True)
        del pref_a, pref_b
        cleanup_cuda()

    out = {"speed_and_memory": bench_ctx, "multi_niah_gate": niah_gate}
    save_json(out_dir, "dir10f_p2_speed_and_niah.json", out)
    return out


# ---------------------------------------------------------------------------
# Phase 2B (P2): Paired MMLongBench-Doc (Phase A INT8 X_- & Phase B INT4 X_-)
# ---------------------------------------------------------------------------
def run_phase_p2_doc(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10f-P2 Doc: P1 + Module I Involution (Phase A vs Phase B) on 17 PDFs ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    ref_p1 = load_json(out_dir / "dir10f_p1_doc.json")
    p1_by_id = {d["doc_id"]: d for d in ref_p1.get("docs", [])}
    valid_docs = _valid_mmlongbench_pdfs()

    adapter, fast, engine = init_dir10f_engine(model, processor, involution_mode="phase_a_int8", arbiter_mode="p1_lock")
    doc_records: List[Dict[str, Any]] = []

    for idx, (did, pdf_path, n_pg) in enumerate(valid_docs):
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=896)
        cleanup_cuda()
        reset_peak_vram()
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        prefix_end = adapter.find_visual_prefix_end(prep)
        pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        pref_b = _convert_state_involution(pref_a, "phase_b_int4")
        del prep, pages

        reset_peak_vram()
        res_a = _eval_one_doc_arm(adapter, fast, engine, pref_a, pdf_path, n_pg, q_rows)
        reset_peak_vram()
        res_b = _eval_one_doc_arm(adapter, fast, engine, pref_b, pdf_path, n_pg, q_rows)
        del pref_a, pref_b
        cleanup_cuda()

        r1 = p1_by_id.get(did, {})
        p1_acc = float(np.mean([q["hit"] for q in r1.get("p1_lock", {}).get("qas", [])]) * 100.0) if r1 else 0.0
        a_acc = float(np.mean([q["hit"] for q in res_a["qas"]]) * 100.0)
        b_acc = float(np.mean([q["hit"] for q in res_b["qas"]]) * 100.0)
        print(
            f"  [Doc {idx+1}/{len(valid_docs)}] {did} ({n_pg}p) | P1-INT8={p1_acc:.1f}% | "
            f"P2-A={a_acc:.1f}% (scan={res_a['mean_e1_scan_ms']:.0f}ms) | "
            f"P2-B={b_acc:.1f}% (scan={res_b['mean_e1_scan_ms']:.0f}ms, kv={res_b['c3_bytes']['total_kv_bytes']/1e6:.1f}MB)",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "native": r1.get("native", {}),
            "dir10c_unified_v25": r1.get("dir10c_unified_v25", {}),
            "p1_lock": r1.get("p1_lock", {}),
            "p2_phase_a_int8": res_a,
            "p2_phase_b_int4": res_b,
        })
        save_json(out_dir, "dir10f_p2_doc_partial.json", {"docs": doc_records})

    summary = {
        "native_ref": ref_p1["summary"]["native_ref"],
        "dir10c_ref": ref_p1["summary"]["dir10c_ref"],
        "dir10e_e3_ref": ref_p1["summary"]["dir10e_e3_ref"],
        "p1_lock_ref": ref_p1["summary"]["p1_lock"],
        "p2_phase_a_int8": _summarize_doc_arm_full(doc_records, "p2_phase_a_int8"),
        "p2_phase_b_int4": _summarize_doc_arm_full(doc_records, "p2_phase_b_int4"),
    }
    out = {"summary": summary, "docs": doc_records}
    save_json(out_dir, "dir10f_p2_doc.json", out)
    print("DIR10F P2_DOC_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 2C (P2): Paired Video-MME Long (P1 vs P2 Phase A vs P2 Phase B)
# ---------------------------------------------------------------------------
def _eval_one_video_arm(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    engine: DualGateBranchingEngine,
    pref_st,
    mp4_p: Path,
    nf: int,
    q_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    zoom_fn = _make_video_zoom_renderer(mp4_p, nf, size=768)
    n_units = nf // 2
    qas: List[Dict[str, Any]] = []
    telem: List[Dict[str, Any]] = []
    scan_ms_list: List[float] = []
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
        qas.append({"question_id": r["question_id"], "gold": gold, "pred": pr, "choice": ch, "hit": (ch == gold), "routing": r1, "gen_stats": res["e3"]["gen_stats"]})
        telem.append(res["telemetry"])

    sb0, lg0 = adapter.prefill_text_query_suffix("Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False)
    pk_vram = peak_vram_mb()
    del sb0
    return {
        "decode_tps": round(tps, 2),
        "peak_vram_mb": round(pk_vram, 2),
        "c3_bytes": _sum_c3_bytes(pref_st),
        "mean_e1_scan_ms": round(float(np.mean(scan_ms_list)) if scan_ms_list else 0.0, 1),
        "qas": qas,
        "telemetry": telem,
    }


def _summarize_vid_arm(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    qas = [q for v in recs for q in v[key]["qas"]]
    tels = [t for v in recs for t in v[key]["telemetry"]]
    hits = sum(1 for q in qas if q["hit"])
    return {
        "hits": hits,
        "total": len(qas),
        "acc_pct": round(hits / max(1, len(qas)) * 100.0, 2),
        "mean_fast_tps": round(float(np.mean([v[key]["decode_tps"] for v in recs])), 2),
        "max_vram_mb": round(float(max(v[key]["peak_vram_mb"] for v in recs)), 2),
        "fast_path_pct": round(float(np.mean([t["path"].startswith("fast_") for t in tels]) * 100.0), 2),
        "mean_e1_scan_ms": round(float(np.mean([v[key]["mean_e1_scan_ms"] for v in recs if v[key]["mean_e1_scan_ms"] > 0])), 1),
        "total_c3_kv_mb": round(sum(v[key]["c3_bytes"]["total_kv_bytes"] for v in recs) / (1024.0 * 1024.0), 2),
    }


def run_phase_p2_videomme(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10f-VideoMME: P1 vs P2-A vs P2-B Paired Zero-Regression Suite ===", flush=True)
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    ref_vid = load_json(DIR10C_OUT / "dir10c_videomme.json")
    ref_384 = {v["videoID"]: v for v in ref_vid.get("std_384f", [])}
    ref_dense = {tag: {v["videoID"]: v for v in recs} for tag, recs in ref_vid.get("dense", {}).items()}

    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    adapter, fast, engine = init_dir10f_engine(model, processor, involution_mode="off", arbiter_mode="p1_lock")

    def _eval_bucket(vid_ids: List[str], nf: int, tag: str, ref_map: Dict[str, Any]) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for vi, vid_id in enumerate(vid_ids):
            mp4_p = avail[vid_id]
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(mp4_p, num_frames=nf, size=512)
            cleanup_cuda()
            reset_peak_vram()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            prefix_end = adapter.find_visual_prefix_end(prep)
            pref_off, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
            del prep, frames

            pref_a = _convert_state_involution(pref_off, "phase_a_int8")
            pref_b = _convert_state_involution(pref_a, "phase_b_int4")

            reset_peak_vram()
            res_p1 = _eval_one_video_arm(adapter, fast, engine, pref_off, mp4_p, nf, q_rows)
            reset_peak_vram()
            res_a = _eval_one_video_arm(adapter, fast, engine, pref_a, mp4_p, nf, q_rows)
            reset_peak_vram()
            res_b = _eval_one_video_arm(adapter, fast, engine, pref_b, mp4_p, nf, q_rows)
            del pref_off, pref_a, pref_b
            cleanup_cuda()

            ref = ref_map.get(vid_id, {})
            nat_acc = float(np.mean([q["hit"] for q in ref.get("native", {}).get("qas", [])]) * 100.0) if ref.get("native") else 0.0
            c10_acc = float(np.mean([q["hit"] for q in ref.get("dir10c_unified_v25", {}).get("qas", [])]) * 100.0) if ref.get("dir10c_unified_v25") else 0.0
            p1_a = float(np.mean([q["hit"] for q in res_p1["qas"]]) * 100.0)
            a_a = float(np.mean([q["hit"] for q in res_a["qas"]]) * 100.0)
            b_a = float(np.mean([q["hit"] for q in res_b["qas"]]) * 100.0)
            print(
                f"  [{tag} {vi+1}/{len(vid_ids)}] {vid_id} (tok={prefix_end}) | Nat={nat_acc:.1f}% | 10c={c10_acc:.1f}% | "
                f"P1={p1_a:.1f}% ({res_p1['mean_e1_scan_ms']:.0f}ms) | P2-A={a_a:.1f}% ({res_a['mean_e1_scan_ms']:.0f}ms) | "
                f"P2-B={b_a:.1f}% ({res_b['mean_e1_scan_ms']:.0f}ms, TPS={res_b['decode_tps']:.1f})",
                flush=True,
            )
            recs.append({
                "videoID": vid_id,
                "domain": q_rows[0]["domain"],
                "prefix_tokens": prefix_end,
                "native": ref.get("native", {}),
                "dir10c_unified_v25": ref.get("dir10c_unified_v25", {}),
                "p1_lock": res_p1,
                "p2_phase_a_int8": res_a,
                "p2_phase_b_int4": res_b,
            })
            save_json(out_dir, f"dir10f_videomme_{tag}_partial.json", {"recs": recs})
        return recs

    std_384f = _eval_bucket(long_vids, 384, "384f_50k", ref_384)
    dense_1024f = _eval_bucket(long_vids[:6], 1024, "1024f_135k", ref_dense.get("1024f_135k", {}))
    dense_1900f = _eval_bucket(long_vids[:6], 1900, "1900f_250k", ref_dense.get("1900f_250k", {}))

    r_sum = ref_vid.get("summary", {})
    summary = {
        "native_ref": {
            "384f": {"acc_pct": r_sum.get("std_384f_native_acc_pct"), "tps": r_sum.get("std_384f_native_mean_tps")},
            "1024f": {"acc_pct": r_sum.get("dense_1024f_native_acc_pct"), "tps": r_sum.get("dense_1024f_native_mean_tps")},
            "1900f": {"acc_pct": r_sum.get("dense_1900f_native_acc_pct"), "tps": r_sum.get("dense_1900f_native_mean_tps")},
        },
        "dir10c_ref": {
            "384f": {"acc_pct": r_sum.get("std_384f_dir10c_acc_pct"), "tps": r_sum.get("std_384f_dir10c_mean_tps")},
            "1024f": {"acc_pct": r_sum.get("dense_1024f_dir10c_acc_pct"), "tps": r_sum.get("dense_1024f_dir10c_mean_tps")},
            "1900f": {"acc_pct": r_sum.get("dense_1900f_dir10c_acc_pct"), "tps": r_sum.get("dense_1900f_dir10c_mean_tps")},
        },
    }
    for arm_k in ("p1_lock", "p2_phase_a_int8", "p2_phase_b_int4"):
        summary[arm_k] = {
            "384f": _summarize_vid_arm(std_384f, arm_k),
            "1024f": _summarize_vid_arm(dense_1024f, arm_k),
            "1900f": _summarize_vid_arm(dense_1900f, arm_k),
        }

    out = {"summary": summary, "std_384f": std_384f, "dense": {"1024f_135k": dense_1024f, "1900f_250k": dense_1900f}}
    save_json(out_dir, "dir10f_p2_videomme.json", out)
    print("DIR10F VIDEOMME_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 3: Plot 3 Figures & Generate Markdown Report
# ---------------------------------------------------------------------------
def run_phase_plot(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p1_d = load_json(out_dir / "dir10f_p1_doc.json")
    sp_d = load_json(out_dir / "dir10f_p2_speed_and_niah.json")
    p2_d = load_json(out_dir / "dir10f_p2_doc.json")
    vid_d = load_json(out_dir / "dir10f_p2_videomme.json")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    ds = p2_d.get("summary") or p1_d.get("summary") or {}
    if ds:
        # Fig 1: P1 + P2 on MMLongBench-Doc (Acc, None Recovery, Zoom Rate)
        fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9))
        keys = [k for k in ("native_ref", "dir10c_ref", "dir10e_e3_ref", "p1_lock_ref", "p2_phase_a_int8", "p2_phase_b_int4") if k in ds]
        lbl_map = {
            "native_ref": "Native\nBF16", "dir10c_ref": "Dir 10c\n(E0)", "dir10e_e3_ref": "Dir 10e\n(E3)",
            "p1_lock_ref": "Dir 10f\nP1-Lock", "p2_phase_a_int8": "Dir 10f\nP1+P2-A", "p2_phase_b_int4": "Dir 10f\nP1+P2-B",
        }
        cols = ["#d95f02", "#7570b3", "#66a61e", "#2b8cbe", "#41ab5d", "#1b9e77"][: len(keys)]
        xs = np.arange(len(keys))

        accs = [ds[k]["acc_pct"] for k in keys]
        bars = axes[0].bar(xs, accs, color=cols, width=0.58)
        for b, k in zip(bars, keys):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.2f}%\n({ds[k]['hits']}/139)", ha="center", va="bottom", fontsize=7.2)
        axes[0].set_xticks(xs); axes[0].set_xticklabels([lbl_map[k] for k in keys], fontsize=8.0)
        axes[0].set_ylim(0, max(accs) + 9)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("MMLongBench-Doc: P1 Arbiter + P2 Involution")

        nones = [ds[k]["none_acc_pct"] for k in keys]
        anls = [ds[k]["score_pct"] for k in keys]
        w = 0.36
        b1 = axes[1].bar(xs - w / 2, nones, w, label="Unanswerable (None %)", color="#1b9e77")
        b2 = axes[1].bar(xs + w / 2, anls, w, label="ANLS Score (%)", color="#386cb0")
        for b in list(b1) + list(b2):
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.8)
        axes[1].set_xticks(xs); axes[1].set_xticklabels([lbl_map[k] for k in keys], fontsize=8.0)
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Percentage (%)")
        axes[1].set_title("True-None Guard Recovery & ANLS")
        axes[1].legend(loc="upper left", fontsize=8)

        z_keys = [k for k in ("dir10e_e3_ref", "p1_lock_ref", "p2_phase_a_int8", "p2_phase_b_int4") if k in ds]
        xz = np.arange(len(z_keys))
        zooms = [ds[k].get("routing_telemetry", ds[k]).get("zoom_trigger_pct", 0.0) for k in z_keys]
        fasts = [ds[k].get("routing_telemetry", ds[k]).get("fast_path_pct", 0.0) for k in z_keys]
        bz = axes[2].bar(xz - w / 2, zooms, w, label="Zoom Trigger Rate (%)", color="#e6ab02")
        bf = axes[2].bar(xz + w / 2, fasts, w, label="1-Hop Fast Path (%)", color="#1b9e77")
        for b in list(bz) + list(bf):
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
        axes[2].set_xticks(xz); axes[2].set_xticklabels([lbl_map[k] for k in z_keys], fontsize=8.0)
        axes[2].set_ylim(0, 88)
        axes[2].set_ylabel("Rate (%)")
        axes[2].set_title("Zoom Trigger Cut & Fast-Path Efficiency")
        axes[2].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_dir10f_p1_arbiter_breakthrough.png", dpi=180)
        plt.close(fig)

    sp = sp_d.get("speed_and_memory", {})
    if sp:
        # Fig 2: Module I Involution Scan Speedup + O(1) Direct-Index + Exact -25% KV Bytes
        fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.8))
        modes = ["off", "phase_a_int8", "phase_b_int4"]
        mlbls = ["Baseline INT8\n(off)", "P2 Phase A\n(X_+ Scan, INT8 X_-)", "P2 Phase B\n(X_+ Scan, INT4 X_-)"]
        xm = np.arange(3)
        w = 0.34
        s64 = [sp["64k"][m]["semantic_scan_total_ms"] for m in modes]
        s256 = [sp["256k"][m]["semantic_scan_total_ms"] for m in modes]
        b1 = axes[0].bar(xm - w / 2, s64, w, label="64K Cold Scan (ms)", color="#386cb0")
        b2 = axes[0].bar(xm + w / 2, s256, w, label="256K Cold Scan (ms)", color="#1b9e77")
        for b in list(b1) + list(b2):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + max(s256) * 0.015, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)
        axes[0].set_xticks(xm); axes[0].set_xticklabels(mlbls, fontsize=8)
        axes[0].set_ylim(0, max(s256) * 1.18)
        axes[0].set_ylabel("Pass-1 + Pass-2 Latency (ms)")
        axes[0].set_title("Door-3 Half-Volume Scan Acceleration")
        axes[0].legend(loc="upper right", fontsize=8)

        d256 = [sp["256k"][m]["direct_index_ms"] for m in modes]
        p1_256 = [sp["256k"][m]["pass1_ms"] for m in modes]
        b3 = axes[1].bar(xm - w / 2, p1_256, w, label="256K Pass-1 (ms)", color="#7570b3")
        b4 = axes[1].bar(xm + w / 2, d256, w, label="256K Direct Index (ms)", color="#66a61e")
        for b in list(b3) + list(b4):
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(p1_256 + d256) * 0.02, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)
        axes[1].set_xticks(xm); axes[1].set_xticklabels(mlbls, fontsize=8)
        axes[1].set_ylim(0, max(p1_256 + d256) * 1.22)
        axes[1].set_ylabel("Latency (ms)")
        axes[1].set_title("256K Pass-1 Scan & Chunk-Indexed Gather")
        axes[1].legend(loc="upper right", fontsize=8)

        kv256 = [sp["256k"][m]["c3_bytes"]["total_kv_bytes"] / (1024.0 * 1024.0 * 1024.0) for m in modes]
        bk = axes[2].bar(xm, kv256, color=["#7570b3", "#41ab5d", "#1b9e77"], width=0.52)
        for b, m in zip(bk, modes):
            sv = sp["256k"][m].get("kv_saved_pct", 0.0)
            lbl = f"{b.get_height():.2f} GB" + (f"\n(-{sv:.1f}%)" if sv > 0 else "")
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + max(kv256) * 0.02, lbl, ha="center", va="bottom", fontsize=8)
        axes[2].set_xticks(xm); axes[2].set_xticklabels(mlbls, fontsize=8)
        axes[2].set_ylim(0, max(kv256) * 1.22)
        axes[2].set_ylabel("C3 KV Archive Host RAM (GB)")
        axes[2].set_title("256K Cold KV Payload: INT4 Detail Compression")
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_dir10f_p2_involution_scan_and_ram.png", dpi=180)
        plt.close(fig)

    vs = vid_d.get("summary", {})
    if vs:
        # Fig 3: Full Zero-Regression Matrix (Video-MME Long + Multi-NIAH)
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
        bkts = ["384f", "1024f", "1900f"]
        blbls = ["384f (~50K, 63 QAs)", "1024f (~135K, 18 QAs)", "1900f (~250K, 18 QAs)"]
        xr = np.arange(3)
        w = 0.16
        arms = [
            (-2 * w, "native_ref", "Native BF16", "#d95f02"),
            (-1 * w, "dir10c_ref", "Dir 10c", "#7570b3"),
            (0.0, "p1_lock", "Dir 10f P1", "#2b8cbe"),
            (1 * w, "p2_phase_a_int8", "Dir 10f P1+P2-A", "#41ab5d"),
            (2 * w, "p2_phase_b_int4", "Dir 10f P1+P2-B", "#1b9e77"),
        ]
        for off, k, lbl, c in arms:
            vals = [vs[k][bk]["acc_pct"] for bk in bkts]
            bars = axes[0].bar(xr + off, vals, w, label=lbl, color=c)
            for b in bars:
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.3)
        axes[0].set_xticks(xr); axes[0].set_xticklabels(blbls)
        axes[0].set_ylim(0, 86)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("Video-MME Long Zero-Regression Matrix")
        axes[0].legend(loc="upper right", fontsize=7.5)

        tps_arms = [
            (-1.5 * w, "native_ref", "Native BF16", "#d95f02", "tps"),
            (-0.5 * w, "dir10c_ref", "Dir 10c", "#7570b3", "tps"),
            (0.5 * w, "p2_phase_a_int8", "P1+P2-A", "#41ab5d", "mean_fast_tps"),
            (1.5 * w, "p2_phase_b_int4", "P1+P2-B", "#1b9e77", "mean_fast_tps"),
        ]
        for off, k, lbl, c, tk in tps_arms:
            vals = [vs[k][bk][tk] for bk in bkts]
            bars = axes[1].bar(xr + off, vals, w * 1.25, label=lbl, color=c)
            for b in bars:
                axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.8)
        axes[1].set_xticks(xr); axes[1].set_xticklabels(blbls)
        axes[1].set_ylim(0, 118)
        axes[1].set_ylabel("Fast-Path Decode Speed (tok/s)")
        axes[1].set_title("Video-MME Real Decode Throughput (O(1) Flat)")
        axes[1].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_dir10f_full_zero_regression_matrix.png", dpi=180)
        plt.close(fig)

    # Write concise Markdown report
    md: List[str] = [
        "# Direction 10f: P1 Self-Phase-Locking Arbiter & P2 Module I Involution Report",
        "",
        "## 1. MMLongBench-Doc (17 Real Long PDFs, 139 QAs)",
        "",
        "| System | Overall Acc | ANLS | `None` Acc | `<=32K` | `32K–64K` | `>64K` | Zoom % | Fast-Path % | Mean TPS | C3 KV RAM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if ds:
        for k, nm in [
            ("native_ref", "Native BF16 Full-KV"),
            ("dir10c_ref", "Dir 10c (E0, C3=1536)"),
            ("dir10e_e3_ref", "Dir 10e (E3 Unconstrained)"),
            ("p1_lock_ref", "**Dir 10f P1-Lock (INT8)**"),
            ("p2_phase_a_int8", "**Dir 10f P1+P2-A (X_+ Scan, INT8 X_-)**"),
            ("p2_phase_b_int4", "**Dir 10f P1+P2-B (X_+ Scan, INT4 X_-)**"),
        ]:
            if k not in ds:
                continue
            s = ds[k]
            b = s["buckets"]
            rt = s.get("routing_telemetry", s)
            zm = rt.get("zoom_trigger_pct", "-")
            fp = rt.get("fast_path_pct", "-")
            tps = s.get("mean_tps", s.get("mean_fast_tps", "-"))
            kv_mb = s.get("total_c3_kv_mb", "-")
            md.append(
                f"| {nm} | **{s['hits']}/{s['total']} ({s['acc_pct']}%)** | {s['score_pct']}% | "
                f"{s['none_hits']}/{s['none_total']} ({s['none_acc_pct']}%) | "
                f"{b['<=32K']['acc_pct']}% | {b['32K-64K']['acc_pct']}% | {b['>64K']['acc_pct']}% | "
                f"{zm}% | {fp}% | {tps} tok/s | {kv_mb} MB |"
            )

    if sp:
        md += [
            "",
            "## 2. P2 Involution Microbenchmark & Synthetic Multi-NIAH Zero-Regression",
            "",
            "| Context | Mode | C3 KV Payload (MB) | KV Saved | Pass-1 (ms) | Pass-1+2 Scan (ms) | Direct Index (ms) | 256K TPS (Guard ON) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k_tag in ("64k", "256k"):
            for m in ("off", "phase_a_int8", "phase_b_int4"):
                r = sp[k_tag][m]
                md.append(
                    f"| {k_tag.upper()} | `{m}` | {r['c3_bytes']['total_kv_bytes']/(1024**2):.1f} MB | "
                    f"{r.get('kv_saved_pct', 0.0):.2f}% | {r['pass1_ms']} ms | "
                    f"{r['semantic_scan_total_ms']} ms ({r.get('scan_speedup_x', 1.0)}x) | "
                    f"{r['direct_index_ms']} ms | {r['guard_on_tps']} tok/s |"
                )
        ng = sp_d.get("multi_niah_gate", {})
        if ng:
            md += ["", f"- **Synthetic Multi-NIAH Gate (K=4)**: `{json.dumps(ng)}`"]

    if vs:
        md += [
            "",
            "## 3. Video-MME Long Zero-Regression (21 Vids @ 384f, 6 @ 1024f/1900f)",
            "",
            "| Split | Native BF16 | Dir 10c | Dir 10f P1 | Dir 10f P1+P2-A | **Dir 10f P1+P2-B** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for bk in ("384f", "1024f", "1900f"):
            md.append(
                f"| {bk} | {vs['native_ref'][bk]['acc_pct']}% ({vs['native_ref'][bk]['tps']}) | "
                f"{vs['dir10c_ref'][bk]['acc_pct']}% ({vs['dir10c_ref'][bk]['tps']}) | "
                f"{vs['p1_lock'][bk]['acc_pct']}% | {vs['p2_phase_a_int8'][bk]['acc_pct']}% | "
                f"**{vs['p2_phase_b_int4'][bk]['acc_pct']}%** ({vs['p2_phase_b_int4'][bk]['mean_fast_tps']} tok/s) |"
            )

    (out_dir / "dir10f_final_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Plot] Saved Dir 10f figures and report into {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", type=str, required=True,
        choices=["p1_doc", "p2_speed_and_niah", "p2_doc", "p2_videomme", "plot", "all"],
    )
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "dir10f_p1_p2"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "plot":
        run_phase_plot(out_dir)
        return

    model, processor = load_model_and_processor(args.model_dir)
    if args.phase in ("p1_doc", "all"):
        run_phase_p1_doc(model, processor, out_dir)
    if args.phase in ("p2_speed_and_niah", "all"):
        run_phase_p2_speed_and_niah(model, processor, out_dir)
    if args.phase in ("p2_doc", "all"):
        run_phase_p2_doc(model, processor, out_dir)
    if args.phase in ("p2_videomme", "all"):
        run_phase_p2_videomme(model, processor, out_dir)
    if args.phase == "all":
        run_phase_plot(out_dir)


if __name__ == "__main__":
    main()
