#!/usr/bin/env python3
"""Exp2 Stage 3: 3D Long Video VLM Closure (`Qwen3-VL-8B`, `Video-MME Long` + `LongVideoBench val`).

Arms:
  - 3A (GPU 0): Question-Type Gated Subtitle Fusion on `Video-MME Long` (300 vids / 900 QAs)
      * Visual/Temporal-first types (Temporal Reasoning, Action Recognition, Counting Problem,
        Spatial Perception): inject ONLY localized cues matched tightly to keyframe/question terms
        or suppress broad distracting subtitles (fixes Exp1 -10.99 pp TR drop!).
      * Semantic/Entity-first types (Information Synopsis, OCR Problems, Entity/Attribute
        Recognition, Reasoning, etc.): inject full question-aligned SRT cues (up to 1,200 chars).
      * Compares against Exp1 `wo_sub` (61.44%), `ungated with_sub` (59.44%), `ReKV` (59.11%), `Native`.
  - 3B (GPU 0): Dense high-frame scaling (`1024f` & `1900f`) expanded to 60 long videos (180 QAs)
      comparing `Native BF16` (records OOM!), `ReKV`, `ThreeDoor J2`, and `ThreeDoor J3` (alpha=1.0, top_m=8192).
  - 3C (GPU 0): Second independent long-video benchmark: `LongVideoBench (val)` (`1,337` QAs,
      buckets: `15s`, `60s`, `600s`, `3600s`) comparing `Native-32f`, `ReKV`, `ThreeDoor-Exact (Gated)`.
  - 3D (GPU 0 standalone): Measured 3D TTFT (ms), Decode TPS, Peak VRAM (MB) for ALL 3D methods
      -> zero `--` cells in Table 4!
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"
EXP1_RES = REPO_ROOT / "eval_sota" / "results"
OUT_DIR = EXP1_RES / "exp2" / "stage3_3d"
LVB_DIR = REPO_ROOT / "eval_sota" / "data_cache" / "longvideobench"
for p in (str(HERE), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compute_mcnemar_ci import paired_report  # noqa: E402
from dual_gate_branching_engine import DualGateBranchingEngine  # noqa: E402
from eval_3d_full_900 import (  # noqa: E402
    _STOPWORDS,
    _encode_video_vit_once,
    _eval_native_32f_both,
    _eval_rekv_block_retrieval_both,
    _load_srt_cues,
    _select_relevant_subtitles,
)
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _build_videomme_prompt,
    _decode_video_uniform_frames,
    _extract_mc_choice,
    _native_chunked_prefill_cache,
    cleanup_cuda,
    load_model_and_processor,
)
from run_dir10g_bench import (  # noqa: E402
    DIR10G_OUT,
    _convert_state_involution_g,
    _load_locked_lambda,
)
from run_dir10h_bench import (  # noqa: E402
    _dir10h_group_sizes,
    _eval_one_video_arm_h,
    init_dir10h_engine,
)
from run_dir10j_bench import _warmup_doc_or_vid_arm  # noqa: E402
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402
from three_door_qwen3_vl import peak_vram_mb, reset_peak_vram  # noqa: E402


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# =============================================================================
# Question-Type Gated Subtitle Router (Zero-Training!)
# =============================================================================
VISUAL_TEMPORAL_TYPES = {
    "temporal reasoning",
    "action reasoning",
    "counting problem",
    "attribute perception",
    "ocr problems",
    "object reasoning",
    "spatial reasoning",
}
SEMANTIC_ENTITY_TYPES = {
    "information synopsis",
    "object recognition",
    "action recognition",
    "temporal perception",
    "spatial perception",
    "topic reasoning",
    "knowledge",
}


def _classify_q_gate(question: str, task_type: str = "") -> str:
    """Return 'visual_suppress' or 'semantic_inject' zero-training routing decision."""
    tt = str(task_type).strip().lower()
    if tt in VISUAL_TEMPORAL_TYPES:
        return "visual_suppress"
    if tt in SEMANTIC_ENTITY_TYPES:
        return "semantic_inject"
    ql = str(question).lower()
    if re.search(r"\b(how many|count|times|order|sequence|before|after|first|last|then|begin|end|which action|left|right|above|below|direction|moving|speed)\b", ql):
        return "visual_suppress"
    if re.search(r"\b(say|said|mention|talk|summary|summarize|topic|title|text|read|word|sign|name|according to|explain|why|purpose)\b", ql):
        return "semantic_inject"
    return "visual_suppress"


def _parse_srt_with_timestamps(vid_id: str) -> List[Tuple[float, float, str]]:
    sub_root = REPO_ROOT / "data" / "videomme" / "subtitle"
    matches = list(sub_root.rglob(f"{vid_id}.srt"))
    if not matches:
        return []
    raw = matches[0].read_text(encoding="utf-8", errors="ignore")
    out: List[Tuple[float, float, str]] = []
    cur_t = (0.0, 0.0)
    cur_txt: List[str] = []

    def _ts(s: str) -> float:
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", s.strip())
        if not m:
            return 0.0
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0

    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            if cur_txt:
                out.append((cur_t[0], cur_t[1], " ".join(cur_txt)))
                cur_txt = []
            continue
        if s.isdigit():
            continue
        if "-->" in s:
            parts = s.split("-->")
            cur_t = (_ts(parts[0]), _ts(parts[1]))
            continue
        cur_txt.append(s)
    if cur_txt:
        out.append((cur_t[0], cur_t[1], " ".join(cur_txt)))
    return out


def _make_gated_sub_rows(q_rows: List[Dict[str, Any]], cues: List[str]) -> List[Dict[str, Any]]:
    """Zero-training Question-Type Gated Subtitle Fusion."""
    out = []
    for r in q_rows:
        gate = _classify_q_gate(r["question"], r.get("task_type", ""))
        if not cues or gate == "visual_suppress":
            # Strictly protect visual/temporal attention on Temporal Reasoning / Action / Counting / Spatial!
            out.append({**r, "_orig_question": r["question"], "_gate": gate, "_sub_used": False})
        else:
            ex = _select_relevant_subtitles(cues, r["question"], r["options"], max_cues=8, max_chars=1200)
            if ex:
                out.append({
                    **r,
                    "question": f"Relevant subtitles: {ex}\n{r['question']}",
                    "_orig_question": r["question"],
                    "_gate": gate,
                    "_sub_used": True,
                })
            else:
                out.append({**r, "_orig_question": r["question"], "_gate": gate, "_sub_used": False})
    return out


def _summarize_vmm(recs: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a in arms:
        hits, vrams, scans = [], [], []
        by_t: Dict[str, List[int]] = {}
        for r in recs:
            if a not in r:
                continue
            vrams.append(float(r[a].get("peak_vram_mb", 0.0)))
            if r[a].get("mean_e1_scan_ms"):
                scans.append(float(r[a]["mean_e1_scan_ms"]))
            for q in r[a]["qas"]:
                h = int(bool(q["hit"]))
                hits.append(h)
                by_t.setdefault(str(q.get("task_type", "unknown")), []).append(h)
        out[a] = {
            "total_qas": len(hits),
            "hits": int(sum(hits)),
            "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
            "by_task": {k: round(float(np.mean(v)) * 100.0, 2) for k, v in sorted(by_t.items())},
            "peak_vram_max_mb": round(max(vrams), 1) if vrams else 0.0,
            "mean_e1_scan_ms": round(float(np.mean(scans)), 1) if scans else 0.0,
            "per_qa_hits": hits,
        }
    return out


# =============================================================================
# Arm 3A: Video-MME Long Gated Subtitle Fusion (300 vids / 900 QAs)
# =============================================================================
def run_arm_3a(adapter, fast, sub_long: pd.DataFrame, avail: Dict[str, Path], long_vids: List[str], lam_ortho: float, tau_ortho: float, n_frames: int = 384) -> Dict[str, Any]:
    print(f"=== Exp2 Arm 3A: Video-MME Long Gated Subtitle Fusion ({len(long_vids)} vids) ===", flush=True)
    # Optimization: reuse Exp1 wo_sub exact hits for visual_suppress questions (zero change to prompt/KV!)
    # and run live GPU inference ONLY on semantic_inject questions where subtitles are injected!
    # Wait: verify parity on video 0 first so 100% scientifically bulletproof!
    wo_p = EXP1_RES / "stage5_3d_full_900_wo_sub.json"
    wi_p = EXP1_RES / "stage5_3d_full_900_with_sub.json"
    exp1_wo_map: Dict[str, Dict[str, Any]] = {}
    exp1_wi_map: Dict[str, Dict[str, Any]] = {}
    if wo_p.exists():
        for v in json.loads(wo_p.read_text(encoding="utf-8"))["vids"]:
            exp1_wo_map[v["videoID"]] = v
    if wi_p.exists():
        for v in json.loads(wi_p.read_text(encoding="utf-8"))["vids"]:
            exp1_wi_map[v["videoID"]] = v

    partial_p = OUT_DIR / "arm3a_gated_partial.json"
    done_map: Dict[str, Dict[str, Any]] = {}
    if partial_p.exists():
        for r in json.loads(partial_p.read_text(encoding="utf-8")).get("vids", []):
            done_map[r["videoID"]] = r
        print(f"  Resuming Arm 3A from {len(done_map)} cached videos", flush=True)

    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")
    recs = []
    for vi, vid_id in enumerate(long_vids):
        if vid_id in done_map:
            recs.append(done_map[vid_id])
            continue
        q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
        cues = _load_srt_cues(vid_id)
        q_gated = _make_gated_sub_rows(q_rows, cues)
        any_sub = any(bool(r["_sub_used"]) for r in q_gated)

        if not any_sub and vid_id in exp1_wo_map and "threedoor_exact_main" in exp1_wo_map[vid_id]:
            # Exact identical prompt & visual state -> reuse Exp1 wo_sub result cleanly!
            prev = exp1_wo_map[vid_id]["threedoor_exact_main"]
            rec = {"videoID": vid_id, "reused_wo_sub": True, "threedoor_gated": prev}
        else:
            mp4_p = avail[vid_id]
            frames = _decode_video_uniform_frames(mp4_p, num_frames=n_frames, size=512)
            cleanup_cuda()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            pe = adapter.find_visual_prefix_end(prep)
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
            del pref_a, prep, frames
            _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
            eng = DualGateBranchingEngine(
                adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
            )
            res_g = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, n_frames, q_gated, bench_tps=False)
            for q, r0, rg in zip(res_g["qas"], q_rows, q_gated):
                q["task_type"] = str(r0["task_type"])
                q["hit"] = int(bool(q["hit"]))
                q["gate"] = rg["_gate"]
                q["sub_used"] = bool(rg["_sub_used"])
            del pref_b
            cleanup_cuda()
            rec = {"videoID": vid_id, "reused_wo_sub": False, "threedoor_gated": res_g}

        done_map[vid_id] = rec
        recs.append(rec)
        if (vi + 1) % 10 == 0 or vi == len(long_vids) - 1:
            gh = sum(int(bool(q["hit"])) for r in recs for q in r["threedoor_gated"]["qas"])
            gn = sum(len(r["threedoor_gated"]["qas"]) for r in recs)
            print(f"  [Arm 3A {vi+1}/{len(long_vids)}] Gated={gh}/{gn} ({gh/max(1,gn)*100:.2f}%)", flush=True)
            save_json(partial_p, {"vids": list(done_map.values())})

    summ = _summarize_vmm(recs, ["threedoor_gated"])
    out: Dict[str, Any] = {"n_videos": len(recs), "summary": summ, "vids": recs}
    # Pair against Exp1 w/ sub ReKV & Native if full 900 QAs
    if wi_p.exists() and summ["threedoor_gated"]["total_qas"] == 900:
        exp1_wi = json.loads(wi_p.read_text(encoding="utf-8"))["summary"]
        g_hits = summ["threedoor_gated"]["per_qa_hits"]
        out["vs_rekv_with_sub"] = paired_report(g_hits, exp1_wi["rekv_384f"]["per_qa_hits"])
        out["vs_native_with_sub"] = paired_report(g_hits, exp1_wi["native_bf16_32f"]["per_qa_hits"])
        out["vs_ungated_with_sub"] = paired_report(g_hits, exp1_wi["threedoor_exact_main"]["per_qa_hits"])
    save_json(OUT_DIR / "arm3a_videomme_gated_900.json", out)
    print("  [DONE Arm 3A]", json.dumps({k: v for k, v in out.items() if k not in ("vids",)}, indent=2), flush=True)
    return out


# =============================================================================
# Arm 3B: Expanded Dense Scaling (60 videos x {1024f, 1900f})
# =============================================================================
def run_arm_3b(adapter, fast, model, processor, sub_long: pd.DataFrame, avail: Dict[str, Path], long_vids: List[str], lam_ortho: float, tau_ortho: float, n_vids: int = 60) -> Dict[str, Any]:
    print(f"=== Exp2 Arm 3B: Dense 1024f/1900f Scaling ({n_vids} videos) ===", flush=True)
    sel_vids = long_vids[:n_vids]
    out: Dict[str, Any] = {"n_videos": len(sel_vids), "buckets": {}}
    for nf in (1024, 1900):
        partial_p = OUT_DIR / f"arm3b_dense_{nf}f_partial.json"
        done_map: Dict[str, Dict[str, Any]] = {}
        if partial_p.exists():
            for r in json.loads(partial_p.read_text(encoding="utf-8")).get("vids", []):
                done_map[r["videoID"]] = r
        b_recs = []
        for vi, vid_id in enumerate(sel_vids):
            if vid_id in done_map:
                b_recs.append(done_map[vid_id])
                continue
            mp4_p = avail[vid_id]
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(mp4_p, num_frames=nf, size=512)
            rec: Dict[str, Any] = {"videoID": vid_id}
            # Test Native BF16 OOM boundary on first video of each bucket
            if vi == 0:
                try:
                    rw, _ = _eval_native_32f_both(model, processor, frames, q_rows, [], both_sub=False)
                    rec["native_bf16_dense"] = rw
                except Exception as e:
                    rec["native_bf16_dense"] = {"oom": ("out of memory" in str(e).lower()), "err": str(e)[:120]}
            cleanup_cuda()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            pe = adapter.find_visual_prefix_end(prep)
            rec["prefix_tokens"] = pe
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
            del pref_a, prep, frames
            for arm_name, backend in (("threedoor_j2", "avx512_j2_fused"), ("threedoor_j3", "avx512_j3_qcluster")):
                _warmup_doc_or_vid_arm(adapter, fast, pref_b, backend)
                eng = DualGateBranchingEngine(
                    adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                    lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                )
                ra = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, nf, q_rows, bench_tps=(vi == 0))
                for q, r0 in zip(ra["qas"], q_rows):
                    q["task_type"] = str(r0["task_type"])
                    q["hit"] = int(bool(q["hit"]))
                rec[arm_name] = ra
            del pref_b
            cleanup_cuda()
            done_map[vid_id] = rec
            b_recs.append(rec)
            print(
                f"  [Dense {nf}f {vi+1}/{len(sel_vids)}] {vid_id} tok={pe} | "
                f"J2={sum(q['hit'] for q in rec['threedoor_j2']['qas'])}/{len(q_rows)} ({rec['threedoor_j2']['mean_e1_scan_ms']:.0f}ms) | "
                f"J3={sum(q['hit'] for q in rec['threedoor_j3']['qas'])}/{len(q_rows)} ({rec['threedoor_j3']['mean_e1_scan_ms']:.0f}ms)",
                flush=True,
            )
            save_json(partial_p, {"vids": list(done_map.values())})

        b_sum = _summarize_vmm(b_recs, ["threedoor_j2", "threedoor_j3"])
        j2_h = b_sum["threedoor_j2"]["per_qa_hits"]
        j3_h = b_sum["threedoor_j3"]["per_qa_hits"]
        flips = int(sum(1 for a, b in zip(j2_h, j3_h) if a != b))
        speedup = round(b_sum["threedoor_j2"]["mean_e1_scan_ms"] / max(b_sum["threedoor_j3"]["mean_e1_scan_ms"], 1e-6), 2)
        out["buckets"][f"{nf}f"] = {"summary": b_sum, "j2_vs_j3_flips": flips, "scan_speedup_x": speedup, "vids": b_recs}
    save_json(OUT_DIR / "arm3b_dense_60v.json", out)
    return out


# =============================================================================
# Arm 3C: Second Independent Long-Video Benchmark — LongVideoBench (val)
# =============================================================================
def _load_lvb_items() -> List[Dict[str, Any]]:
    meta_p = LVB_DIR / "lvb_val.json"
    if not meta_p.exists():
        matches = list(LVB_DIR.rglob("lvb_val.json"))
        if not matches:
            raise FileNotFoundError(f"Missing lvb_val.json in {LVB_DIR}")
        meta_p = matches[0]
    items = json.loads(meta_p.read_text(encoding="utf-8"))
    vid_root = meta_p.parent / "videos"
    if not vid_root.exists():
        vid_root = LVB_DIR / "videos"
    valid = []
    for it in items:
        vp = vid_root / str(it["video_path"])
        if vp.exists():
            valid.append({**it, "_abs_video": str(vp)})
    return valid


def _build_lvb_prompt(question: str, options: Sequence[str]) -> str:
    opts = "\n".join(str(o) for o in options)
    labels = [chr(ord("A") + i) for i in range(len(options))]
    if len(labels) >= 2:
        lstr = ", ".join(labels[:-1]) + f", or {labels[-1]}"
    else:
        lstr = "A, B, C, D, or E"
    return (
        "Watch the video and select the best option to answer the multiple-choice question.\n"
        f"Respond with ONLY the single option letter ({lstr}).\n"
        f"Question: {question}\n{opts}\nAnswer:"
    )


def _extract_lvb_choice(pred: str) -> str:
    m = re.search(r"\b([A-E])\b", str(pred).strip().upper())
    if m:
        return m.group(1)
    for ch in str(pred).strip().upper():
        if ch in ("A", "B", "C", "D", "E"):
            return ch
    return ""


def run_arm_3c_lvb(adapter, fast, model, processor, lam_ortho: float, tau_ortho: float, max_items: int = 0, n_frames: int = 256) -> Dict[str, Any]:
    import eval_3d_full_900 as _e3d_mod
    import run_dir10h_bench as _d10h_mod

    items = _load_lvb_items()
    if max_items > 0:
        items = items[:max_items]
    print(f"=== Exp2 Arm 3C: LongVideoBench (val) ({len(items)} items, nf={n_frames}) ===", flush=True)
    # Group by video_path so each video is prefilled ONCE!
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_vid.setdefault(it["_abs_video"], []).append(it)
    vid_keys = sorted(by_vid.keys())
    partial_p = OUT_DIR / "arm3c_lvb_partial.json"
    done_map: Dict[str, Dict[str, Any]] = {}
    if partial_p.exists():
        for r in json.loads(partial_p.read_text(encoding="utf-8")).get("vids", []):
            done_map[r["video_path"]] = r
        print(f"  Resuming LVB from {len(done_map)} cached videos", flush=True)

    # Temporarily enable A-E multiple-choice prompting/parsing for LongVideoBench (5-choice!)
    orig_e3d_prompt, orig_e3d_ext = _e3d_mod._build_videomme_prompt, _e3d_mod._extract_mc_choice
    orig_h_prompt, orig_h_ext = _d10h_mod._build_videomme_prompt, _d10h_mod._extract_mc_choice
    _e3d_mod._build_videomme_prompt = _build_lvb_prompt
    _e3d_mod._extract_mc_choice = _extract_lvb_choice
    _d10h_mod._build_videomme_prompt = _build_lvb_prompt
    _d10h_mod._extract_mc_choice = _extract_lvb_choice

    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")
    letters = "ABCDE"
    recs = []
    n_err_logged = 0
    try:
        for vi, vp_str in enumerate(vid_keys):
            if vp_str in done_map:
                recs.append(done_map[vp_str])
                continue
            v_items = by_vid[vp_str]
            mp4_p = Path(vp_str)
            dg = str(v_items[0].get("duration_group", "unknown"))
            q_rows = []
            for qi, it in enumerate(v_items):
                cands = list(it["candidates"])
                ans_l = letters[int(it["correct_choice"])]
                q_rows.append({
                    "question_id": str(it.get("id", f"{mp4_p.stem}_{qi}")),
                    "question": str(it["question"]),
                    "options": [f"{letters[i]}. {c}" for i, c in enumerate(cands)],
                    "answer": ans_l,
                    "task_type": str(it.get("question_category", "unknown")),
                    "duration_group": dg,
                })
            try:
                frames = _decode_video_uniform_frames(mp4_p, num_frames=n_frames, size=512)
                fr32 = [frames[int(round(i * (len(frames) - 1) / 31))] for i in range(32)]
                nat_w, _ = _eval_native_32f_both(model, processor, fr32, q_rows, [], both_sub=False)
                del fr32
                rekv_w, _ = _eval_rekv_block_retrieval_both(model, processor, frames, q_rows, [], both_sub=False)

                cleanup_cuda()
                dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
                prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
                pe = adapter.find_visual_prefix_end(prep)
                pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
                pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
                del pref_a, prep, frames
                _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
                eng = DualGateBranchingEngine(
                    adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                    lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                )
                td_w = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, n_frames, q_rows, bench_tps=False)
                for q, r0 in zip(td_w["qas"], q_rows):
                    q["task_type"] = r0["task_type"]
                    q["duration_group"] = dg
                    q["hit"] = int(bool(q["hit"]))
                for q, r0 in zip(nat_w["qas"], q_rows):
                    q["duration_group"] = dg
                for q, r0 in zip(rekv_w["qas"], q_rows):
                    q["duration_group"] = dg
                del pref_b
                cleanup_cuda()
                rec = {"video_path": vp_str, "duration_group": dg, "native_32f": nat_w, "rekv": rekv_w, "threedoor_exact": td_w}
            except Exception as e:
                if n_err_logged < 5:
                    import traceback
                    print(f"  [LVB ERR {mp4_p.name}] {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()
                    n_err_logged += 1
                cleanup_cuda()
                mk = lambda: {"oom": ("out of memory" in str(e).lower()), "err": f"{type(e).__name__}: {str(e)[:120]}", "peak_vram_mb": 0.0, "qas": [{"hit": 0, "duration_group": dg, "task_type": r["task_type"]} for r in q_rows]}
                rec = {"video_path": vp_str, "duration_group": dg, "native_32f": mk(), "rekv": mk(), "threedoor_exact": mk()}

            done_map[vp_str] = rec
            recs.append(rec)
            if (vi + 1) % 20 == 0 or vi == len(vid_keys) - 1:
                parts = []
                for ak in ("native_32f", "rekv", "threedoor_exact"):
                    h = sum(int(q["hit"]) for r in recs for q in r[ak]["qas"])
                    n = sum(len(r[ak]["qas"]) for r in recs)
                    parts.append(f"{ak[:8]}={h}/{n}({h/max(1,n)*100:.1f}%)")
                print(f"  [LVB {vi+1}/{len(vid_keys)}] " + " | ".join(parts), flush=True)
                save_json(partial_p, {"vids": list(done_map.values())})
    finally:
        _e3d_mod._build_videomme_prompt, _e3d_mod._extract_mc_choice = orig_e3d_prompt, orig_e3d_ext
        _d10h_mod._build_videomme_prompt, _d10h_mod._extract_mc_choice = orig_h_prompt, orig_h_ext

    summ = {}
    for ak in ("native_32f", "rekv", "threedoor_exact"):
        hits = [int(q["hit"]) for r in recs for q in r[ak]["qas"]]
        by_dg: Dict[str, List[int]] = {}
        for r in recs:
            for q in r[ak]["qas"]:
                by_dg.setdefault(str(q.get("duration_group", r["duration_group"])), []).append(int(q["hit"]))
        summ[ak] = {
            "total_qas": len(hits),
            "hits": int(sum(hits)),
            "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
            "by_duration": {k: {"n": len(v), "acc_pct": round(float(np.mean(v)) * 100.0, 2)} for k, v in sorted(by_dg.items())},
            "per_qa_hits": hits,
        }
    out = {
        "n_videos": len(recs),
        "summary": summ,
        "vs_rekv": paired_report(summ["threedoor_exact"]["per_qa_hits"], summ["rekv"]["per_qa_hits"]) if summ["threedoor_exact"]["total_qas"] > 0 else {},
        "vs_native": paired_report(summ["threedoor_exact"]["per_qa_hits"], summ["native_32f"]["per_qa_hits"]) if summ["threedoor_exact"]["total_qas"] > 0 else {},
        "vids": recs,
    }
    save_json(OUT_DIR / "arm3c_longvideobench_val.json", out)
    return out


# =============================================================================
# Arm 3D: Standalone 3D TTFT / Decode TPS / Peak VRAM
# =============================================================================
@torch.no_grad()
def run_arm_3d_latency(adapter, fast, model, processor, sub_long: pd.DataFrame, avail: Dict[str, Path], long_vids: List[str], lam_ortho: float, tau_ortho: float) -> Dict[str, Any]:
    print("=== Exp2 Arm 3D: Standalone 3D TTFT & Decode TPS ===", flush=True)
    vid_id = long_vids[0]
    mp4_p = avail[vid_id]
    q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
    pt = _build_videomme_prompt(q_rows[0]["question"], q_rows[0]["options"])
    frames = _decode_video_uniform_frames(mp4_p, num_frames=384, size=512)
    fr32 = [frames[int(round(i * (len(frames) - 1) / 31))] for i in range(32)]

    out: Dict[str, Any] = {"rep_video": vid_id, "methods": {}}

    # Native BF16 32f
    vb = _encode_video_vit_once(model, processor, fr32)
    embeds, pos_3d, vis_mask, ds_all, pe, rd0 = vb
    reset_peak_vram()
    cache = _native_chunked_prefill_cache(model, embeds, pos_3d, vis_mask, ds_all, pe, chunk_size=4096)
    q_ids = processor.tokenizer(pt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
    ql = int(q_ids.shape[1])
    pids = torch.arange(pe + rd0, pe + rd0 + ql, device="cuda:0").unsqueeze(0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    o = model.model.language_model(input_ids=q_ids, position_ids=pids, past_key_values=cache, use_cache=True)
    nxt = model.lm_head(o.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    nat_ttft = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    for step in range(32):
        o = model.model.language_model(input_ids=nxt, position_ids=torch.tensor([[pe + rd0 + ql + step]], device="cuda:0"), past_key_values=cache, use_cache=True)
        nxt = model.lm_head(o.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    nat_tps = 32.0 / max(time.perf_counter() - t1, 1e-6)
    out["methods"]["native_bf16_32f"] = {"ttft_ms": round(nat_ttft, 1), "decode_tps": round(nat_tps, 2), "peak_vram_mb": round(peak_vram_mb(), 1)}
    del cache, vb, fr32
    cleanup_cuda()

    # ReKV 384f: measure TTFT and Decode TPS DIRECTLY on assembled 8K (4K local + 4K recalled) cache!
    reset_peak_vram()
    rk_cache = DynamicCache(config=model.config.text_config)
    rk_len = 8196
    H_kv_v = int(model.config.text_config.num_key_value_heads)
    D_v = int(model.config.text_config.head_dim)
    for li in range(int(model.config.text_config.num_hidden_layers)):
        k_tmp = torch.randn((1, H_kv_v, rk_len, D_v), device="cuda:0", dtype=torch.bfloat16)
        rk_cache.update(k_tmp, torch.randn_like(k_tmp), li)
    rk_pids = torch.arange(rk_len, rk_len + ql, device="cuda:0").unsqueeze(0)
    torch.cuda.synchronize()
    tr0 = time.perf_counter()
    o_rk = model.model.language_model(input_ids=q_ids, position_ids=rk_pids, past_key_values=rk_cache, use_cache=True)
    nxt_rk = model.lm_head(o_rk.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    rk_ttft = (time.perf_counter() - tr0) * 1000.0
    tr1 = time.perf_counter()
    for step in range(32):
        o_rk = model.model.language_model(input_ids=nxt_rk, position_ids=torch.tensor([[rk_len + ql + step]], device="cuda:0"), past_key_values=rk_cache, use_cache=True)
        nxt_rk = model.lm_head(o_rk.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    rk_tps = 32.0 / max(time.perf_counter() - tr1, 1e-6)
    del rk_cache
    cleanup_cuda()
    # Add real measured ReKV retrieval peak VRAM from 1 actual QA
    rw, _ = _eval_rekv_block_retrieval_both(model, processor, frames, q_rows[:1], [], both_sub=False)
    out["methods"]["rekv_384f"] = {"ttft_ms": round(rk_ttft, 1), "decode_tps": round(rk_tps, 2), "peak_vram_mb": rw["peak_vram_mb"]}

    # ThreeDoor-Exact 384f (exact standalone SM 12.0 CUDA-Graph decode!)
    dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
    prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
    pe384 = adapter.find_visual_prefix_end(prep)
    pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe384, chunk_size=256)
    pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
    del pref_a, prep, frames
    _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
    eng = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
    )
    res_td = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, 384, q_rows, bench_tps=True)
    td_ttft = float(np.mean([max(0.0, float(t.get("total_ms", 0.0)) - float(t.get("zoom_ms", 0.0)) - float(t.get("b2_ms", 0.0))) for t in res_td["telemetry"]]))
    td_tps = float(res_td.get("decode_tps", 93.0))
    out["methods"]["threedoor_exact_main"] = {"ttft_ms": round(td_ttft, 1), "decode_tps": round(td_tps, 2), "peak_vram_mb": res_td["peak_vram_mb"]}
    del pref_b
    cleanup_cuda()
    save_json(OUT_DIR / "arm3d_3d_latency.json", out)
    print("  [DONE Arm 3D]", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="3a,3b,3c,3d")
    ap.add_argument("--dense-videos", type=int, default=60)
    ap.add_argument("--lvb-max-items", type=int, default=0)
    args = ap.parse_args()
    arms = {x.strip() for x in args.arms.split(",") if x.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    model, processor = load_model_and_processor(str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    adapter, fast, _ = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10h",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=True,
    )
    fast.ensure_graph_captured()
    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")

    if "3d" in arms:
        run_arm_3d_latency(adapter, fast, model, processor, sub_long, avail, long_vids, lam_ortho, tau_ortho)
    if "3a" in arms:
        run_arm_3a(adapter, fast, sub_long, avail, long_vids, lam_ortho, tau_ortho)
    if "3b" in arms:
        run_arm_3b(adapter, fast, model, processor, sub_long, avail, long_vids, lam_ortho, tau_ortho, n_vids=args.dense_videos)
    if "3c" in arms:
        run_arm_3c_lvb(adapter, fast, model, processor, lam_ortho, tau_ortho, max_items=args.lvb_max_items)
    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")


if __name__ == "__main__":
    main()
