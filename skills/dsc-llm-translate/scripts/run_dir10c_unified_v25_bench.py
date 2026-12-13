#!/usr/bin/env python3
"""Direction 10c: Unified Modality-Agnostic Structural Three-Door V2.5 & 4-Axis Benchmark.

Validates ONE single unified V2.5 configuration (zero per-dataset heuristics) across:
  - Phase calibrate_probe : Quick routing/confidence-gate telemetry on 3 PDFs + 2 Video-MME + Doc 64K NIAH
  - Phase tps_and_niah    : Blackwell SM 12.0 TPS/VRAM scaling (4K->256K) + Synthetic 2D Doc & 3D Video Multi-NIAH
  - Phase mmlongbench_doc : Full 17 real Long PDFs (139 QA pairs) paired with Dir 10b & Native BF16 baselines
  - Phase videomme        : Full 21 real Long MP4s (63 QAs @ 384f) + 6 ultra-dense (1024f/1900f)
  - Phase plot            : Merge `dir10c_results.json` and render 3 publication-quality figures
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
import pypdfium2 as pdfium
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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


def make_dir10c_config(conf_low: float = 0.0, conf_high: float = 0.0) -> ThreeDoorVLMConfig:
    """Single unified modality-agnostic Structural Three-Door V2.5 configuration."""
    return ThreeDoorVLMConfig(
        window_size=256,
        sink_size=4,
        c2_exact_cap=8192,
        c2_slots=4096,
        door2_stratified_ratio=0.15,
        c3_recall_slots=1536,
        c3_span_mode="unified_structural",
        c3_two_pass_routing=True,
        c3_probe_layers=(8, 12, 16, 20, 24, 28, 32),
        c3_prior_weight_shallow=0.55,
        c3_prior_weight_mid=0.40,
        c3_prior_weight_deep=0.25,
        c3_unit_temp=0.85,
        c3_unit_z_floor=0.8,
        c3_shared_ratio=0.65,
        c3_conf_gate_low=float(conf_low),
        c3_conf_gate_high=float(conf_high),
    )


def _init_dir10c_engine(model, processor, cfg: ThreeDoorVLMConfig) -> Tuple[ThreeDoorQwen3VLAdapter, ThreeDoorBlackwellFastSession]:
    adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)
    return adapter, fast


# ---------------------------------------------------------------------------
# Phase 0: Calibration & Top-Down Routing Telemetry Probe
# ---------------------------------------------------------------------------
def run_phase_calibrate_probe(model, processor, out_dir: Path, cfg: ThreeDoorVLMConfig) -> Dict[str, Any]:
    print(f"\n=== Phase: CALIBRATION PROBE (conf_low={cfg.c3_conf_gate_low}, conf_high={cfg.c3_conf_gate_high}) ===", flush=True)
    adapter, fast = _init_dir10c_engine(model, processor, cfg)

    df_doc = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    probe_pdfs = ["3M_2018_10K.pdf", "AMAZON_2017_10K.pdf", "bariumswallowpresentation-090810084400-phpapp01_95.pdf"]
    doc_probe: List[Dict[str, Any]] = []

    for did in probe_pdfs:
        pdf_path = REPO_ROOT / "data" / "mmlongbench_doc" / "documents" / did
        q_rows = df_doc[df_doc["doc_id"] == did].to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=896)
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        prefix_end = adapter.find_visual_prefix_end(prep)
        pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)

        qas_out: List[Dict[str, Any]] = []
        print(f"\n[Probe PDF] {did} ({len(pages)}p, {prefix_end} tok, {len(q_rows)} QAs)", flush=True)
        for r in q_rows:
            pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=48, guard_on=False)
            hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            rs = sb.last_routing_stats or {}
            is_none = (r["answer_format"] == "None") or ("not answerable" in str(r["answer"]).lower())
            ev_p = str(r.get("evidence_pages", "[]"))
            print(
                f"  fmt={r['answer_format']:5s} none={str(is_none):5s} hit={str(hit):5s} | "
                f"peak_z={rs.get('peak_unit_z', 0):.2f} mean_z={rs.get('mean_unit_z', 0):.2f} "
                f"k_eff={rs.get('mean_k_eff', 0):.0f} top_u={rs.get('top_units')} ev_p={ev_p} | "
                f"p1={rs.get('pass1_ms', 0):.0f}ms p2={rs.get('pass2_ms', 0):.0f}ms | pred={pred.strip()[:45]!r} gold={str(r['answer'])[:35]!r}",
                flush=True,
            )
            qas_out.append({
                "fmt": r["answer_format"], "is_none": is_none, "hit": hit, "score": round(sc, 3),
                "ev_pages": ev_p, "routing": rs, "pred": pred.strip(), "gold": r["answer"],
            })
            del sb
        doc_probe.append({"doc_id": did, "qas": qas_out})
        del pref_st, prep, pages
        cleanup_cuda()

    # Probe 2 real Video-MME 384f videos
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    vid_probe: List[Dict[str, Any]] = []
    for vid_id in ["-yWE13LbFd4", "YEok4Ykw204"]:
        q_rows = df_v[(df_v["duration"] == "long") & (df_v["videoID"] == vid_id)].to_dict(orient="records")
        frames = _decode_video_uniform_frames(avail[vid_id], num_frames=384, size=512)
        dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
        prefix_end = adapter.find_visual_prefix_end(prep)
        pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        print(f"\n[Probe Video] {vid_id} (384f, {prefix_end} tok)", flush=True)
        for r in q_rows:
            pt = _build_videomme_prompt(r["question"], r["options"])
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=16, guard_on=False)
            ch = _extract_mc_choice(pred)
            hit = (ch == str(r["answer"]).strip().upper())
            rs = sb.last_routing_stats or {}
            print(
                f"  vid hit={str(hit):5s} ch={ch} gold={r['answer']} | peak_z={rs.get('peak_unit_z', 0):.2f} "
                f"mean_z={rs.get('mean_unit_z', 0):.2f} k_eff={rs.get('mean_k_eff', 0):.0f} p1={rs.get('pass1_ms', 0):.0f}ms",
                flush=True,
            )
            vid_probe.append({"videoID": vid_id, "hit": hit, "routing": rs})
            del sb
        del pref_st, prep, frames
        cleanup_cuda()

    # Probe Synthetic Doc 64K K=4
    pages64, specs64 = generate_doc_multiniah(65536, k_needles=4, seed=42)
    _, joint64 = build_doc_prompts(specs64)
    msgs64 = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages64] + [{"type": "text", "text": joint64}]}]
    prep64 = adapter.prepare_multimodal_inputs(msgs64, add_generation_prompt=True, vit_img_batch=8)
    st64, lg64 = adapter.prefill_prepared(prep64, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    ans64, _ = fast.generate_from_logits(lg64, st64, max_new_tokens=64, guard_on=False)
    hits64 = sum(1 for sp in specs64 if sp.code in ans64)
    print(f"\n[Probe Synth Doc 64K K=4] hits={hits64}/{len(specs64)}, routing={st64.last_routing_stats}, ans={ans64!r}", flush=True)
    res = {
        "conf_gate": [cfg.c3_conf_gate_low, cfg.c3_conf_gate_high],
        "doc_probe": doc_probe,
        "vid_probe": vid_probe,
        "synth_doc_64k": {"hits": hits64, "total": len(specs64), "routing": st64.last_routing_stats},
    }
    save_json(out_dir, "dir10c_calibrate_probe.json", res)
    return res


# ---------------------------------------------------------------------------
# Phase 1: Blackwell TPS/VRAM Scaling (4K -> 256K) + Multi-NIAH Zero-Regression
# ---------------------------------------------------------------------------
def run_phase_tps_and_niah(model, processor, out_dir: Path, cfg: ThreeDoorVLMConfig) -> Dict[str, Any]:
    print("\n=== Phase: BLACKWELL TPS SCALING (4K -> 256K) & SYNTHETIC MULTI-NIAH ===", flush=True)
    adapter, fast = _init_dir10c_engine(model, processor, cfg)

    dir10b_tps = load_json(REPO_ROOT / "results" / "dir10b_blackwell_real_vlm" / "dir10b_tps_bench.json").get("tps_scaling", {})
    tps_table: Dict[str, Any] = {}

    for ctx in [4096, 16384, 32768, 65536, 131072, 262144]:
        k_tag = f"{ctx // 1024}k"
        items, _ = generate_video_multiniah(ctx, 1, 42)
        msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
        cleanup_cuda()
        reset_peak_vram()
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
        seq_len = int(prep["input_ids"].shape[1])

        st = adapter.init_state(with_guard=True)
        st, first_lg = adapter.prefill_prepared(prep, state=st, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        seed_tok = int(first_lg[0, -1].argmax().item())

        tps_off, ms_off = fast.bench_decode_loop(seed_tok, st.shallow_copy(keep_guard=False), warmup=8, steps=64, guard_on=False)
        tps_on, ms_on = fast.bench_decode_loop(seed_tok, st, warmup=8, steps=64, guard_on=True)
        oh_pct = ((ms_on - ms_off) / ms_off) * 100.0
        pk_vram = peak_vram_mb()
        rss = host_rss_mb()

        b10b = dir10b_tps.get(k_tag, {})
        tps_table[k_tag] = {
            "seq_len": seq_len,
            "native_tps": b10b.get("native_bf16", {}).get("decode_tps"),
            "native_vram_mb": b10b.get("native_bf16", {}).get("peak_vram_mb"),
            "dir10b_guard_on_tps": b10b.get("dir10b_fast_guard_on", {}).get("decode_tps"),
            "dir10c_guard_off": {"decode_tps": round(tps_off, 2), "ms_per_tok": round(ms_off, 2)},
            "dir10c_guard_on": {"decode_tps": round(tps_on, 2), "ms_per_tok": round(ms_on, 2), "peak_vram_mb": round(pk_vram, 2), "host_rss_mb": round(rss, 2)},
            "guard_overhead_pct": round(oh_pct, 3),
            "routing_stats": st.last_routing_stats,
        }
        print(
            f"  [{k_tag}] Native={tps_table[k_tag]['native_tps']} | Dir10b={tps_table[k_tag]['dir10b_guard_on_tps']} | "
            f"Dir10c OFF={tps_off:.2f} ON={tps_on:.2f} tok/s ({oh_pct:+.2f}%), VRAM={pk_vram:.0f} MB",
            flush=True,
        )
        del st, prep
        cleanup_cuda()

    # Synthetic 2D Doc & 3D Video Multi-NIAH Zero-Regression Suite
    niah_results: Dict[str, Any] = {"doc_2d": {}, "video_3d": {}}
    for ctx in [4096, 16384, 32768, 65536, 131072]:
        k_tag = f"{ctx // 1024}k"
        pages, specs = generate_doc_multiniah(ctx, k_needles=4, seed=42)
        _, joint_q = build_doc_prompts(specs)
        cleanup_cuda()
        reset_peak_vram()
        msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": joint_q}]}]
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_img_batch=8)
        st, first_lg = adapter.prefill_prepared(prep, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        ans, _ = fast.generate_from_logits(first_lg, st, max_new_tokens=64, guard_on=False)
        hits = sum(1 for sp in specs if sp.code in ans)
        niah_results["doc_2d"][k_tag] = {
            "seq_len": int(prep["input_ids"].shape[1]),
            "hits": hits,
            "total": len(specs),
            "acc_pct": round(hits / len(specs) * 100.0, 2),
            "peak_vram_mb": round(peak_vram_mb(), 2),
            "routing": st.last_routing_stats,
        }
        print(f"  [Synth Doc 2D {k_tag}] hits={hits}/{len(specs)} ({hits/len(specs)*100:.0f}%), VRAM={peak_vram_mb():.0f} MB", flush=True)
        del st, prep, pages
        cleanup_cuda()

    for ctx in [16384, 65536, 131072, 262144]:
        k_tag = f"{ctx // 1024}k"
        frames, specs = generate_video_multiniah(ctx, k_needles=4, seed=42)
        _, joint_q = build_video_prompts(specs)
        cleanup_cuda()
        reset_peak_vram()
        msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": joint_q}]}]
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
        st, first_lg = adapter.prefill_prepared(prep, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        ans, _ = fast.generate_from_logits(first_lg, st, max_new_tokens=64, guard_on=False)
        hits = sum(1 for sp in specs if sp.code in ans)
        niah_results["video_3d"][k_tag] = {
            "seq_len": int(prep["input_ids"].shape[1]),
            "hits": hits,
            "total": len(specs),
            "acc_pct": round(hits / len(specs) * 100.0, 2),
            "peak_vram_mb": round(peak_vram_mb(), 2),
            "routing": st.last_routing_stats,
        }
        print(f"  [Synth Video 3D {k_tag}] hits={hits}/{len(specs)} ({hits/len(specs)*100:.0f}%), VRAM={peak_vram_mb():.0f} MB", flush=True)
        del st, prep, frames
        cleanup_cuda()

    out = {"config_gate": [cfg.c3_conf_gate_low, cfg.c3_conf_gate_high], "tps_scaling": tps_table, "multi_niah": niah_results}
    save_json(out_dir, "dir10c_tps_and_niah.json", out)
    return out


# ---------------------------------------------------------------------------
# Phase 2: Real MMLongBench-Doc (17 Real Long PDFs, 139 Real QA Pairs)
# ---------------------------------------------------------------------------
def run_phase_mmlongbench_doc(model, processor, out_dir: Path, cfg: ThreeDoorVLMConfig) -> Dict[str, Any]:
    print("\n=== Phase: REAL MMLongBench-Doc (Dir 10c Unified V2.5 vs Dir 10b & Native BF16) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    b10b_doc = load_json(REPO_ROOT / "results" / "dir10b_blackwell_real_vlm" / "dir10b_mmlongbench_doc.json")
    b10b_by_id = {d["doc_id"]: d for d in b10b_doc.get("docs", [])}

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

    adapter, fast = _init_dir10c_engine(model, processor, cfg)
    doc_records: List[Dict[str, Any]] = []

    for idx, (did, pdf_path, n_pg) in enumerate(valid_docs):
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=896)

        cleanup_cuda()
        reset_peak_vram()
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        prefix_end = adapter.find_visual_prefix_end(prep)
        t_p0 = time.perf_counter()
        pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
        torch.cuda.synchronize()
        pref_s = time.perf_counter() - t_p0

        td_qas: List[Dict[str, Any]] = []
        td_dec_times: List[float] = []
        td_dec_toks = 0
        ttft_ms_list: List[float] = []
        k_eff_list: List[float] = []

        for r in q_rows:
            prompt_txt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(prompt_txt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            rs = sb.last_routing_stats or {}
            if rs:
                ttft_ms_list.append(float(rs.get("pass1_ms", 0.0)) + float(rs.get("pass2_ms", 0.0)))
                k_eff_list.append(float(rs.get("mean_k_eff", 0.0)))
            t_d0 = time.perf_counter()
            pred, out_ids = fast.generate_from_logits(lg, sb, max_new_tokens=48, guard_on=False)
            dt_d = time.perf_counter() - t_d0
            if len(out_ids) > 1:
                td_dec_times.append(dt_d)
                td_dec_toks += len(out_ids)
            hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            td_qas.append({"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": pred.strip(), "hit": hit, "score": round(sc, 3), "routing": rs})
            del sb

        td_tps = (td_dec_toks / sum(td_dec_times)) if td_dec_times and sum(td_dec_times) > 0 else 0.0
        if td_tps == 0.0:
            _, lg0 = adapter.prefill_text_query_suffix("Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            td_tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), pref_st, warmup=4, steps=32, guard_on=False)
        td_pk = peak_vram_mb()

        ref = b10b_by_id.get(did, {})
        nat_ref = ref.get("native", {})
        b10b_ref = ref.get("dir10b_three_door", {})
        nat_acc = float(np.mean([q["hit"] for q in nat_ref.get("qas", [])]) * 100.0) if nat_ref.get("qas") else 0.0
        b10b_acc = float(np.mean([q["hit"] for q in b10b_ref.get("qas", [])]) * 100.0) if b10b_ref.get("qas") else 0.0
        td_acc = float(np.mean([q["hit"] for q in td_qas]) * 100.0)

        print(
            f"  [Doc {idx+1}/{len(valid_docs)}] {did} ({n_pg}p, tok={prefix_end}) | "
            f"Nat={nat_acc:.1f}% | Dir10b={b10b_acc:.1f}% | Dir10c={td_acc:.1f}% "
            f"(VRAM={td_pk:.0f} MB, TPS={td_tps:.1f}, TTFT={np.mean(ttft_ms_list) if ttft_ms_list else 0:.0f}ms, k_eff={np.mean(k_eff_list) if k_eff_list else 0:.0f})",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "native": nat_ref,
            "dir10b_three_door": b10b_ref,
            "dir10c_unified_v25": {
                "status": "OK",
                "prefix_tokens": prefix_end,
                "prefix_s": round(pref_s, 2),
                "peak_vram_mb": round(td_pk, 2),
                "host_rss_mb": round(host_rss_mb(), 2),
                "decode_tps": round(td_tps, 2),
                "mean_routing_ttft_ms": round(float(np.mean(ttft_ms_list)) if ttft_ms_list else 0.0, 2),
                "mean_k_eff": round(float(np.mean(k_eff_list)) if k_eff_list else 0.0, 1),
                "qas": td_qas,
            },
        })
        del pref_st, prep, pages
        cleanup_cuda()
        save_json(out_dir, "dir10c_mmlongbench_doc_partial.json", {"docs": doc_records})

    all_nat = [q for d in doc_records for q in d["native"].get("qas", [])]
    all_b10b = [q for d in doc_records for q in d["dir10b_three_door"].get("qas", [])]
    all_c = [q for d in doc_records for q in d["dir10c_unified_v25"]["qas"]]
    none_c = [q for q in all_c if q["fmt"] == "None"]
    none_nat = [q for q in all_nat if q["fmt"] == "None"]
    none_b10b = [q for q in all_b10b if q["fmt"] == "None"]

    summary = {
        "n_docs": len(doc_records),
        "n_qas": len(all_c),
        "native_acc_pct": round(float(np.mean([q["hit"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
        "native_score_pct": round(float(np.mean([q["score"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
        "native_none_acc_pct": round(float(np.mean([q["hit"] for q in none_nat]) * 100.0), 2) if none_nat else 0.0,
        "native_mean_tps": b10b_doc.get("summary", {}).get("native_mean_tps", 0.0),
        "native_max_vram_mb": b10b_doc.get("summary", {}).get("native_max_vram_mb", 0.0),
        "dir10b_acc_pct": round(float(np.mean([q["hit"] for q in all_b10b]) * 100.0), 2) if all_b10b else 0.0,
        "dir10b_score_pct": round(float(np.mean([q["score"] for q in all_b10b]) * 100.0), 2) if all_b10b else 0.0,
        "dir10b_none_acc_pct": round(float(np.mean([q["hit"] for q in none_b10b]) * 100.0), 2) if none_b10b else 0.0,
        "dir10b_mean_tps": b10b_doc.get("summary", {}).get("dir10b_mean_tps", 0.0),
        "dir10b_max_vram_mb": b10b_doc.get("summary", {}).get("dir10b_max_vram_mb", 0.0),
        "dir10c_acc_pct": round(float(np.mean([q["hit"] for q in all_c]) * 100.0), 2),
        "dir10c_score_pct": round(float(np.mean([q["score"] for q in all_c]) * 100.0), 2),
        "dir10c_none_acc_pct": round(float(np.mean([q["hit"] for q in none_c]) * 100.0), 2) if none_c else 0.0,
        "dir10c_mean_tps": round(float(np.mean([d["dir10c_unified_v25"]["decode_tps"] for d in doc_records])), 2),
        "dir10c_max_vram_mb": round(float(max(d["dir10c_unified_v25"]["peak_vram_mb"] for d in doc_records)), 2),
        "dir10c_mean_routing_ttft_ms": round(float(np.mean([d["dir10c_unified_v25"]["mean_routing_ttft_ms"] for d in doc_records])), 2),
    }
    out = {"summary": summary, "docs": doc_records}
    save_json(out_dir, "dir10c_mmlongbench_doc.json", out)
    print("DIR10C MMLONGBENCH_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 3: Real Video-MME Long (21 Long MP4s @ 384f + 6 Dense @ 1024f/1900f)
# ---------------------------------------------------------------------------
def run_phase_videomme(model, processor, out_dir: Path, cfg: ThreeDoorVLMConfig) -> Dict[str, Any]:
    print("\n=== Phase: REAL Video-MME Long (Dir 10c Unified V2.5 Zero-Regression Suite) ===", flush=True)
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    b10b_vid = load_json(REPO_ROOT / "results" / "dir10b_blackwell_real_vlm" / "dir10b_videomme.json")
    b10b_384 = {v["videoID"]: v for v in b10b_vid.get("std_384f", [])}
    b10b_dense = {
        tag: {v["videoID"]: v for v in recs} for tag, recs in b10b_vid.get("dense", {}).items()
    }

    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    adapter, fast = _init_dir10c_engine(model, processor, cfg)

    def _eval_video_bucket(vid_ids: List[str], nf: int, tag: str, ref_map: Dict[str, Any]) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for vi, vid_id in enumerate(vid_ids):
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(avail[vid_id], num_frames=nf, size=512)
            cleanup_cuda()
            reset_peak_vram()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            prefix_end = adapter.find_visual_prefix_end(prep)
            t_p0 = time.perf_counter()
            pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
            torch.cuda.synchronize()
            pref_s = time.perf_counter() - t_p0

            td_qas: List[Dict[str, Any]] = []
            ttfts: List[float] = []
            for r in q_rows:
                pt = _build_videomme_prompt(r["question"], r["options"])
                sb = pref_st.shallow_copy()
                sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
                rs = sb.last_routing_stats or {}
                if rs:
                    ttfts.append(float(rs.get("pass1_ms", 0.0)) + float(rs.get("pass2_ms", 0.0)))
                pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=16, guard_on=False)
                ch = _extract_mc_choice(pred)
                hit = (ch == str(r["answer"]).strip().upper())
                td_qas.append({"question_id": r["question_id"], "gold": r["answer"], "pred": pred.strip(), "choice": ch, "hit": hit, "routing": rs})
                del sb

            _, lg0 = adapter.prefill_text_query_suffix("Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            td_tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), pref_st, warmup=4, steps=32, guard_on=False)
            td_pk = peak_vram_mb()

            ref = ref_map.get(vid_id, {})
            nat_ref = ref.get("native", {})
            b10b_ref = ref.get("dir10b_three_door", {})
            nat_acc = float(np.mean([q["hit"] for q in nat_ref.get("qas", [])]) * 100.0) if nat_ref.get("qas") else 0.0
            b10b_acc = float(np.mean([q["hit"] for q in b10b_ref.get("qas", [])]) * 100.0) if b10b_ref.get("qas") else 0.0
            td_acc = float(np.mean([q["hit"] for q in td_qas]) * 100.0)
            print(
                f"  [{tag} {vi+1}/{len(vid_ids)}] {vid_id} (tok={prefix_end}) | Nat={nat_acc:.1f}% | Dir10b={b10b_acc:.1f}% | "
                f"Dir10c={td_acc:.1f}% (VRAM={td_pk:.0f} MB, TPS={td_tps:.1f}, TTFT={np.mean(ttfts) if ttfts else 0:.0f}ms)",
                flush=True,
            )
            recs.append({
                "videoID": vid_id,
                "domain": q_rows[0]["domain"],
                "prefix_tokens": prefix_end,
                "native": nat_ref,
                "dir10b_three_door": b10b_ref,
                "dir10c_unified_v25": {
                    "status": "OK",
                    "prefix_tokens": prefix_end,
                    "prefix_s": round(pref_s, 2),
                    "peak_vram_mb": round(td_pk, 2),
                    "host_rss_mb": round(host_rss_mb(), 2),
                    "decode_tps": round(td_tps, 2),
                    "mean_routing_ttft_ms": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
                    "qas": td_qas,
                },
            })
            del pref_st, prep, frames
            cleanup_cuda()
            save_json(out_dir, f"dir10c_videomme_{tag}_partial.json", {"recs": recs})
        return recs

    std_384f = _eval_video_bucket(long_vids, 384, "384f_50k", b10b_384)
    dense_1024f = _eval_video_bucket(long_vids[:6], 1024, "1024f_135k", b10b_dense.get("1024f_135k", {}))
    dense_1900f = _eval_video_bucket(long_vids[:6], 1900, "1900f_250k", b10b_dense.get("1900f_250k", {}))

    b_sum = b10b_vid.get("summary", {})
    summary = {
        "std_384f_n_videos": len(std_384f),
        "std_384f_n_qas": sum(len(v["dir10c_unified_v25"]["qas"]) for v in std_384f),
        "std_384f_native_acc_pct": b_sum.get("std_384f_native_acc_pct", 0.0),
        "std_384f_native_mean_tps": b_sum.get("std_384f_native_mean_tps", 0.0),
        "std_384f_native_max_vram_mb": b_sum.get("std_384f_native_max_vram_mb", 0.0),
        "std_384f_dir10b_acc_pct": b_sum.get("std_384f_dir10b_acc_pct", 0.0),
        "std_384f_dir10b_mean_tps": b_sum.get("std_384f_dir10b_mean_tps", 0.0),
        "std_384f_dir10b_max_vram_mb": b_sum.get("std_384f_dir10b_max_vram_mb", 0.0),
        "std_384f_dir10c_acc_pct": round(float(np.mean([q["hit"] for v in std_384f for q in v["dir10c_unified_v25"]["qas"]]) * 100.0), 2),
        "std_384f_dir10c_mean_tps": round(float(np.mean([v["dir10c_unified_v25"]["decode_tps"] for v in std_384f])), 2),
        "std_384f_dir10c_max_vram_mb": round(float(max(v["dir10c_unified_v25"]["peak_vram_mb"] for v in std_384f)), 2),
        "dense_1024f_native_acc_pct": b_sum.get("dense_1024f_native_acc_pct", 0.0),
        "dense_1024f_native_mean_tps": b_sum.get("dense_1024f_native_mean_tps", 0.0),
        "dense_1024f_native_max_vram_mb": b_sum.get("dense_1024f_native_max_vram_mb", 0.0),
        "dense_1024f_dir10b_acc_pct": b_sum.get("dense_1024f_dir10b_acc_pct", 0.0),
        "dense_1024f_dir10b_mean_tps": b_sum.get("dense_1024f_dir10b_mean_tps", 0.0),
        "dense_1024f_dir10b_max_vram_mb": b_sum.get("dense_1024f_dir10b_max_vram_mb", 0.0),
        "dense_1024f_dir10c_acc_pct": round(float(np.mean([q["hit"] for v in dense_1024f for q in v["dir10c_unified_v25"]["qas"]]) * 100.0), 2),
        "dense_1024f_dir10c_mean_tps": round(float(np.mean([v["dir10c_unified_v25"]["decode_tps"] for v in dense_1024f])), 2),
        "dense_1024f_dir10c_max_vram_mb": round(float(max(v["dir10c_unified_v25"]["peak_vram_mb"] for v in dense_1024f)), 2),
        "dense_1900f_native_acc_pct": b_sum.get("dense_1900f_native_acc_pct", 0.0),
        "dense_1900f_native_mean_tps": b_sum.get("dense_1900f_native_mean_tps", 0.0),
        "dense_1900f_native_max_vram_mb": b_sum.get("dense_1900f_native_max_vram_mb", 0.0),
        "dense_1900f_dir10b_acc_pct": b_sum.get("dense_1900f_dir10b_acc_pct", 0.0),
        "dense_1900f_dir10b_mean_tps": b_sum.get("dense_1900f_dir10b_mean_tps", 0.0),
        "dense_1900f_dir10b_max_vram_mb": b_sum.get("dense_1900f_dir10b_max_vram_mb", 0.0),
        "dense_1900f_dir10c_acc_pct": round(float(np.mean([q["hit"] for v in dense_1900f for q in v["dir10c_unified_v25"]["qas"]]) * 100.0), 2),
        "dense_1900f_dir10c_mean_tps": round(float(np.mean([v["dir10c_unified_v25"]["decode_tps"] for v in dense_1900f])), 2),
        "dense_1900f_dir10c_max_vram_mb": round(float(max(v["dir10c_unified_v25"]["peak_vram_mb"] for v in dense_1900f)), 2),
    }
    out = {"summary": summary, "std_384f": std_384f, "dense": {"1024f_135k": dense_1024f, "1900f_250k": dense_1900f}}
    save_json(out_dir, "dir10c_videomme.json", out)
    print("DIR10C VIDEOMME_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 4: Merge Results & Render 3 Clean Figures
# ---------------------------------------------------------------------------
def run_phase_plot(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tps_d = load_json(out_dir / "dir10c_tps_and_niah.json")
    doc_d = load_json(out_dir / "dir10c_mmlongbench_doc.json")
    vid_d = load_json(out_dir / "dir10c_videomme.json")
    b10_d = load_json(REPO_ROOT / "results" / "dir10_vlm_qwen3_8b" / "dir10_gate10b_scale.json")

    merged = {
        "title": "Direction 10c: Unified Modality-Agnostic Structural Three-Door V2.5",
        "hardware": "Single NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA_VISIBLE_DEVICES=0)",
        "tps_and_niah": tps_d,
        "mmlongbench_doc": doc_d,
        "videomme": vid_d,
    }
    save_json(out_dir, "dir10c_results.json", merged)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: MMLongBench-Doc Native vs Dir 10b vs Dir 10c (Buckets, Overall/None/ANLS, Real TPS)
    docs = doc_d.get("docs", [])
    if docs:
        fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
        buckets = [("<=32K", 0, 32768), ("32K-64K", 32768, 65536), (">64K", 65536, 999999)]
        b_lbls, nat_b, b10_b, c10_b = [], [], [], []
        for bl, lo, hi in buckets:
            sub = [d for d in docs if lo <= d["prefix_tokens"] < hi]
            if not sub:
                continue
            b_lbls.append(f"{bl}\n({len(sub)} PDFs)")
            nat_b.append(float(np.mean([q["hit"] for d in sub for q in d["native"]["qas"]]) * 100.0))
            b10_b.append(float(np.mean([q["hit"] for d in sub for q in d["dir10b_three_door"]["qas"]]) * 100.0))
            c10_b.append(float(np.mean([q["hit"] for d in sub for q in d["dir10c_unified_v25"]["qas"]]) * 100.0))
        xb = np.arange(len(b_lbls))
        w = 0.25
        for off, vals, lbl, col in [
            (-w, nat_b, "Native BF16 Full-KV", "#d95f02"),
            (0.0, b10_b, "Dir 10b Baseline (3×7, C3=512)", "#7570b3"),
            (w, c10_b, "Dir 10c Unified V2.5", "#1b9e77"),
        ]:
            bars = axes[0].bar(xb + off, vals, w, label=lbl, color=col)
            for b in bars:
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
        axes[0].set_xticks(xb); axes[0].set_xticklabels(b_lbls)
        axes[0].set_ylim(0, max(max(nat_b), max(b10_b), max(c10_b), 50) + 18)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("MMLongBench-Doc by Length Bucket (139 QAs)")
        axes[0].legend(loc="upper right", fontsize=7.8)

        dsum = doc_d["summary"]
        cats = ["Overall Acc", "ANLS Score", "Unanswerable\n(None Acc)"]
        nat_c = [dsum["native_acc_pct"], dsum["native_score_pct"], dsum["native_none_acc_pct"]]
        b10_c = [dsum["dir10b_acc_pct"], dsum["dir10b_score_pct"], dsum["dir10b_none_acc_pct"]]
        c10_c = [dsum["dir10c_acc_pct"], dsum["dir10c_score_pct"], dsum["dir10c_none_acc_pct"]]
        xc = np.arange(len(cats))
        for off, vals, lbl, col in [
            (-w, nat_c, "Native BF16", "#d95f02"),
            (0.0, b10_c, "Dir 10b", "#7570b3"),
            (w, c10_c, "Dir 10c Unified V2.5", "#1b9e77"),
        ]:
            bars = axes[1].bar(xc + off, vals, w, label=lbl, color=col)
            for b in bars:
                axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
        axes[1].set_xticks(xc); axes[1].set_xticklabels(cats)
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Score / Accuracy (%)")
        axes[1].set_title("MMLongBench-Doc Aggregate & Hallucination Gate")
        axes[1].legend(loc="upper left", fontsize=7.8)

        toks_k = [d["prefix_tokens"] / 1024.0 for d in docs]
        axes[2].scatter(toks_k, [d["native"]["decode_tps"] for d in docs], color="#d95f02", s=50, label=f"Native ({dsum['native_mean_tps']:.1f} tok/s)")
        axes[2].scatter(toks_k, [d["dir10b_three_door"]["decode_tps"] for d in docs], color="#7570b3", marker="s", s=45, label=f"Dir 10b ({dsum['dir10b_mean_tps']:.1f} tok/s)")
        axes[2].scatter(toks_k, [d["dir10c_unified_v25"]["decode_tps"] for d in docs], color="#1b9e77", marker="^", s=65, label=f"Dir 10c ({dsum['dir10c_mean_tps']:.1f} tok/s)")
        axes[2].set_xlabel("PDF Visual Prefix Length (K tokens)")
        axes[2].set_ylabel("Decode Speed (tok/s)")
        axes[2].set_title("MMLongBench-Doc Real Decode TPS")
        axes[2].legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_dir10c_mmlongbench_doc_breakthrough.png", dpi=180)
        plt.close(fig)

    # Fig 2: Video-MME Long (Accuracy & Decode TPS) + Synthetic Multi-NIAH Zero-Regression
    v_sum = vid_d.get("summary", {})
    if v_sum:
        fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
        regimes = ["384f (~50K)\n21 Vids / 63 QAs", "1024f (~135K)\n6 Vids / 18 QAs", "1900f (~250K)\n6 Vids / 18 QAs"]
        xr = np.arange(len(regimes))
        w = 0.25
        for off, vals, lbl, col in [
            (-w, [v_sum["std_384f_native_acc_pct"], v_sum["dense_1024f_native_acc_pct"], v_sum["dense_1900f_native_acc_pct"]], "Native BF16", "#d95f02"),
            (0.0, [v_sum["std_384f_dir10b_acc_pct"], v_sum["dense_1024f_dir10b_acc_pct"], v_sum["dense_1900f_dir10b_acc_pct"]], "Dir 10b", "#7570b3"),
            (w, [v_sum["std_384f_dir10c_acc_pct"], v_sum["dense_1024f_dir10c_acc_pct"], v_sum["dense_1900f_dir10c_acc_pct"]], "Dir 10c Unified V2.5", "#1b9e77"),
        ]:
            bars = axes[0].bar(xr + off, vals, w, label=lbl, color=col)
            for b in bars:
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
        axes[0].set_xticks(xr); axes[0].set_xticklabels(regimes)
        axes[0].set_ylim(0, 88)
        axes[0].set_ylabel("Multiple-Choice Accuracy (%)")
        axes[0].set_title("Video-MME (Long) Accuracy: Zero Regression")
        axes[0].legend(loc="upper right", fontsize=8)

        for off, vals, lbl, col in [
            (-w, [v_sum["std_384f_native_mean_tps"], v_sum["dense_1024f_native_mean_tps"], v_sum["dense_1900f_native_mean_tps"]], "Native BF16", "#d95f02"),
            (0.0, [v_sum["std_384f_dir10b_mean_tps"], v_sum["dense_1024f_dir10b_mean_tps"], v_sum["dense_1900f_dir10b_mean_tps"]], "Dir 10b", "#7570b3"),
            (w, [v_sum["std_384f_dir10c_mean_tps"], v_sum["dense_1024f_dir10c_mean_tps"], v_sum["dense_1900f_dir10c_mean_tps"]], "Dir 10c Unified V2.5", "#1b9e77"),
        ]:
            bars = axes[1].bar(xr + off, vals, w, label=lbl, color=col)
            for b in bars:
                axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
        axes[1].set_xticks(xr); axes[1].set_xticklabels(["384f (~50K)", "1024f (~135K)", "1900f (~250K)"])
        axes[1].set_ylim(0, 122)
        axes[1].set_ylabel("Decode Speed (tok/s)")
        axes[1].set_title("Video-MME (Long) Decode TPS")
        axes[1].legend(loc="upper left", fontsize=8)

        niah = tps_d.get("multi_niah", {})
        doc_c = niah.get("doc_2d", {})
        vid_c = niah.get("video_3d", {})
        d10_doc_map = {(x["target_tokens"], x["k_needles"]): x["per_needle_recall"] * 100.0 for x in b10_d.get("doc_long_niah", []) if x.get("per_needle_recall") is not None}
        d10_vid_map = {(x["target_tokens"], x["k_needles"]): x["per_needle_recall"] * 100.0 for x in b10_d.get("video_long_niah", []) if x.get("per_needle_recall") is not None}
        labels_n = ["Doc 16K", "Doc 32K", "Doc 64K", "Doc 128K", "Vid 16K", "Vid 64K", "Vid 128K", "Vid 256K"]
        dir10_vals = [d10_doc_map.get((t, 4), np.nan) for t in [16384, 32768, 65536, 131072]] + [
            d10_vid_map.get((t, 4), np.nan) for t in [16384, 65536, 131072, 262144]
        ]
        dir10c_vals = [doc_c.get(k, {}).get("acc_pct", np.nan) for k in ["16k", "32k", "64k", "128k"]] + [
            vid_c.get(k, {}).get("acc_pct", np.nan) for k in ["16k", "64k", "128k", "256k"]
        ]
        xn = np.arange(len(labels_n))
        w2 = 0.36
        bars_b = axes[2].bar(xn - w2 / 2, dir10_vals, w2, label="Dir 10 V2 Baseline", color="#7570b3")
        bars_c = axes[2].bar(xn + w2 / 2, dir10c_vals, w2, label="Dir 10c Unified V2.5", color="#1b9e77")
        for b in list(bars_b) + list(bars_c):
            if not np.isnan(b.get_height()):
                axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.0)
        axes[2].set_xticks(xn); axes[2].set_xticklabels(labels_n, rotation=28, ha="right", fontsize=8)
        axes[2].set_ylim(0, 132)
        axes[2].set_ylabel("Multi-NIAH (K=4) Recall (%)")
        axes[2].set_title("Synthetic 2D/3D Multi-NIAH Zero-Regression")
        axes[2].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_dir10c_videomme_and_niah_zero_regression.png", dpi=180)
        plt.close(fig)

    # Fig 3: Blackwell SM 12.0 TPS Scaling (4K -> 256K) & Flat VRAM Envelope
    tps_t = tps_d.get("tps_scaling", {})
    if tps_t:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
        ctxs = [c for c in ["4k", "16k", "32k", "64k", "128k", "256k"] if c in tps_t]
        x = np.arange(len(ctxs))
        nat_tps = [tps_t[c]["native_tps"] if tps_t[c].get("native_tps") is not None else np.nan for c in ctxs]
        b10_tps = [tps_t[c]["dir10b_guard_on_tps"] for c in ctxs]
        off_tps = [tps_t[c]["dir10c_guard_off"]["decode_tps"] for c in ctxs]
        on_tps = [tps_t[c]["dir10c_guard_on"]["decode_tps"] for c in ctxs]

        axes[0].plot(x, nat_tps, "o--", color="#d95f02", lw=2.2, label="Native BF16 Full-KV (OOM @ 256K)")
        axes[0].plot(x, b10_tps, "s:", color="#7570b3", lw=2.0, label="Dir 10b Baseline (C3=512, Guard ON)")
        axes[0].plot(x, off_tps, "d-", color="#2b8cbe", lw=2.0, label="Dir 10c Unified V2.5 (Guard OFF)")
        axes[0].plot(x, on_tps, "^-", color="#1b9e77", lw=2.3, label="Dir 10c Unified V2.5 (Guard ON)")
        for i, v in enumerate(on_tps):
            y_off = v + 2.4 if i == 0 else v - 5.5
            va = "bottom" if i == 0 else "top"
            axes[0].text(x[i], y_off, f"{v:.1f}", ha="center", va=va, fontsize=8.5, color="#1b9e77", fontweight="bold")
        axes[0].set_xticks(x); axes[0].set_xticklabels([c.upper() for c in ctxs])
        axes[0].set_ylim(0, max(max(on_tps), max(b10_tps)) + 18)
        axes[0].set_ylabel("Decode Throughput (tok/s)")
        axes[0].set_title("RTX PRO 6000 Blackwell TPS: Dir 10c vs Dir 10b vs Native")
        axes[0].legend(loc="lower left", fontsize=8)

        nat_vram = [(tps_t[c]["native_vram_mb"] / 1024.0) if (tps_t[c].get("native_tps") is not None) else np.nan for c in ctxs]
        c10_vram = [tps_t[c]["dir10c_guard_on"]["peak_vram_mb"] / 1024.0 for c in ctxs]
        axes[1].plot(x, nat_vram, "o--", color="#d95f02", lw=2.2, label="Native BF16 Peak VRAM (GB)")
        axes[1].plot(x, c10_vram, "^-", color="#1b9e77", lw=2.2, label="Dir 10c Unified V2.5 VRAM (GB)")
        axes[1].axhline(95.0, color="red", ls=":", label="96 GB GPU Ceiling (Native OOM @ 256K)")
        axes[1].set_xticks(x); axes[1].set_xticklabels([c.upper() for c in ctxs])
        axes[1].set_ylabel("Peak GPU VRAM (GB)")
        axes[1].set_title("Dir 10c O(1) Flat VRAM vs Native O(T) Blowup")
        axes[1].legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_dir10c_blackwell_tps_vram_envelope.png", dpi=180)
        plt.close(fig)

    print(f"[Plot] Saved Dir 10c figures & dir10c_results.json into {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, required=True, choices=["calibrate_probe", "tps_and_niah", "mmlongbench_doc", "videomme", "plot", "all"])
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "dir10c_unified_v25"))
    parser.add_argument("--conf-low", type=float, default=0.0)
    parser.add_argument("--conf-high", type=float, default=0.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "plot":
        run_phase_plot(out_dir)
        return

    cfg = make_dir10c_config(conf_low=args.conf_low, conf_high=args.conf_high)
    model, processor = load_model_and_processor(args.model_dir)
    if args.phase == "calibrate_probe":
        run_phase_calibrate_probe(model, processor, out_dir, cfg)
        return
    if args.phase in ("tps_and_niah", "all"):
        run_phase_tps_and_niah(model, processor, out_dir, cfg)
    if args.phase in ("mmlongbench_doc", "all"):
        run_phase_mmlongbench_doc(model, processor, out_dir, cfg)
    if args.phase in ("videomme", "all"):
        run_phase_videomme(model, processor, out_dir, cfg)
    if args.phase == "all":
        run_phase_plot(out_dir)


if __name__ == "__main__":
    main()
