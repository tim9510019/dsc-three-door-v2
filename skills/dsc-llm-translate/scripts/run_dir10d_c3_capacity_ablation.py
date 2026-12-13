#!/usr/bin/env python3
"""Direction 10d: Paired Controlled A/B Ablation — Fixed C3=4096 vs Adaptive C3_max=4096.

Shares ONE visual prefix prefill per document / video / synthetic context across:
  - Arm A (`fixed_c3_4096`)       : Unified V2.5, C2=4096, C3=4096 fixed
  - Arm B (`adaptive_c3_max4096`) : Unified V2.5, C2=4096, C3 adaptive [1536..4096]
Both arms are strictly modality-agnostic (zero `if pdf / if video` logic) and share ONE
pre-captured Blackwell SM 12.0 CUDA Graph (`max_c2_eff=8448`).

Reference baselines (`Native BF16 Full-KV` & `Dir 10c Unified V2.5 C3=1536`) are loaded
directly from `results/dir10c_unified_v25/` without re-running.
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
    BF16RollingC2Guard,
    ThreeDoorQwen3VLAdapter,
    ThreeDoorVLMConfig,
    peak_vram_mb,
    reset_peak_vram,
)

DIR10C_OUT = REPO_ROOT / "results" / "dir10c_unified_v25"
ARMS = ("fixed_c3_4096", "adaptive_c3_max4096")


def make_dir10d_base_config() -> ThreeDoorVLMConfig:
    """Base Unified V2.5 config sized up front for C3_max=4096 static CUDA Graph buffers."""
    return ThreeDoorVLMConfig(
        window_size=256,
        sink_size=4,
        c2_exact_cap=8192,
        c2_slots=4096,
        door2_stratified_ratio=0.15,
        c3_recall_slots=4096,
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
        c3_adaptive_budget=False,
        c3_min_slots=1536,
        c3_demand_z_thresh=1.5,
        c3_demand_max_units=6,
    )


def set_arm(adapter: ThreeDoorQwen3VLAdapter, arm_name: str) -> None:
    """Switch between Arm A and Arm B without touching CUDA Graph buffer sizing."""
    adapter.tcfg.c3_recall_slots = 4096
    adapter.tcfg.c3_min_slots = 1536
    adapter.tcfg.c3_demand_z_thresh = 1.5
    adapter.tcfg.c3_demand_max_units = 6
    if arm_name == "fixed_c3_4096":
        adapter.tcfg.c3_adaptive_budget = False
    elif arm_name == "adaptive_c3_max4096":
        adapter.tcfg.c3_adaptive_budget = True
    else:
        raise ValueError(f"Unknown arm: {arm_name}")


def init_dir10d_engine(model, processor) -> Tuple[ThreeDoorQwen3VLAdapter, ThreeDoorBlackwellFastSession]:
    cfg = make_dir10d_base_config()
    adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)
    return adapter, fast


def _attach_sealed_guard(adapter: ThreeDoorQwen3VLAdapter, state) -> None:
    state.guard = BF16RollingC2Guard(
        num_layers=adapter.num_layers,
        num_kv_heads=adapter.num_kv_heads,
        words_per_page=adapter.tcfg.guard_words_per_page,
        rolling_stripes=adapter.tcfg.guard_rolling_stripes,
        verify_stride=adapter.tcfg.guard_verify_stride,
    )
    state.guard.seal(state.layer_states)


# ---------------------------------------------------------------------------
# Phase 1: Blackwell SM 12.0 TPS Scaling (4K -> 256K) & Paired Multi-NIAH Check
# ---------------------------------------------------------------------------
def run_phase_tps(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10d-TPS: Blackwell SM 12.0 Scaling (4K -> 256K) & Paired Multi-NIAH ===", flush=True)
    adapter, fast = init_dir10d_engine(model, processor)
    ref_tps = load_json(DIR10C_OUT / "dir10c_tps_and_niah.json").get("tps_scaling", {})
    tps_table: Dict[str, Any] = {}

    for ctx in [4096, 32768, 65536, 131072, 262144]:
        k_tag = f"{ctx // 1024}k"
        items, _ = generate_video_multiniah(ctx, 1, 42)
        msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
        cleanup_cuda()
        reset_peak_vram()
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
        seq_len = int(prep["input_ids"].shape[1])
        prefix_end = adapter.find_visual_prefix_end(prep)

        pref_st = adapter.init_state(with_guard=False)
        pref_st, _ = adapter.prefill_prepared(prep, state=pref_st, start_idx=0, end_idx=prefix_end, chunk_size=256)

        row: Dict[str, Any] = {
            "seq_len": seq_len,
            "native_tps": ref_tps.get(k_tag, {}).get("native_tps"),
            "native_vram_mb": ref_tps.get(k_tag, {}).get("native_vram_mb"),
            "dir10c_guard_on_tps": ref_tps.get(k_tag, {}).get("dir10c_guard_on", {}).get("decode_tps"),
            "dir10c_vram_mb": ref_tps.get(k_tag, {}).get("dir10c_guard_on", {}).get("peak_vram_mb"),
        }

        for arm in ARMS:
            set_arm(adapter, arm)
            reset_peak_vram()
            sb = pref_st.shallow_copy(keep_guard=False)
            sb, lg = adapter.prefill_text_query_suffix("Summarize.", sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            seed_tok = int(lg[0, -1].argmax().item())

            tps_off, ms_off = fast.bench_decode_loop(seed_tok, sb.shallow_copy(keep_guard=False), warmup=8, steps=64, guard_on=False)
            _attach_sealed_guard(adapter, sb)
            tps_on, ms_on = fast.bench_decode_loop(seed_tok, sb, warmup=8, steps=64, guard_on=True)
            oh_pct = ((ms_on - ms_off) / ms_off) * 100.0
            pk_vram = peak_vram_mb()
            row[arm] = {
                "guard_off": {"decode_tps": round(tps_off, 2), "ms_per_tok": round(ms_off, 2)},
                "guard_on": {
                    "decode_tps": round(tps_on, 2),
                    "ms_per_tok": round(ms_on, 2),
                    "peak_vram_mb": round(pk_vram, 2),
                    "host_rss_mb": round(host_rss_mb(), 2),
                },
                "guard_overhead_pct": round(oh_pct, 3),
                "routing_stats": sb.last_routing_stats or {},
            }
            del sb

        a_rs = row["fixed_c3_4096"]["routing_stats"]
        b_rs = row["adaptive_c3_max4096"]["routing_stats"]
        print(
            f"  [{k_tag}] Nat={row['native_tps']} | 10c={row['dir10c_guard_on_tps']} | "
            f"Fixed4096 ON={row['fixed_c3_4096']['guard_on']['decode_tps']:.2f} "
            f"(k_eff={a_rs.get('mean_k_eff', 0):.0f}, VRAM={row['fixed_c3_4096']['guard_on']['peak_vram_mb']:.0f}MB) | "
            f"Adapt4096 ON={row['adaptive_c3_max4096']['guard_on']['decode_tps']:.2f} "
            f"(k_eff={b_rs.get('mean_k_eff', 0):.0f}, sig_u={b_rs.get('mean_sig_units', 0):.1f}, "
            f"dem={b_rs.get('mean_demand_tok', 0):.0f}, VRAM={row['adaptive_c3_max4096']['guard_on']['peak_vram_mb']:.0f}MB)",
            flush=True,
        )
        tps_table[k_tag] = row
        del pref_st, prep
        cleanup_cuda()

    # Paired Synthetic Multi-NIAH Spot Check: Doc 2D 128K (dir10c=75%) & Video 3D 256K (dir10c=100%)
    niah_spot: Dict[str, Any] = {}
    for label, ctx, mod_kind in [("doc_2d_128k", 131072, "doc"), ("video_3d_256k", 262144, "video")]:
        cleanup_cuda()
        reset_peak_vram()
        if mod_kind == "doc":
            pages, specs = generate_doc_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_doc_prompts(specs)
            dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
            prep_d = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
            del pages
        else:
            frames, specs = generate_video_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_video_prompts(specs)
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep_d = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            del frames

        prefix_end = adapter.find_visual_prefix_end(prep_d)
        pref_st, _ = adapter.prefill_prepared(prep_d, start_idx=0, end_idx=prefix_end, chunk_size=256)
        spot_res: Dict[str, Any] = {"seq_len": prefix_end, "arms": {}}
        for arm in ARMS:
            set_arm(adapter, arm)
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(joint_q, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            ans, _ = fast.generate_from_logits(lg, sb, max_new_tokens=64, guard_on=False)
            hits = sum(1 for sp in specs if sp.code in ans)
            spot_res["arms"][arm] = {
                "hits": hits,
                "total": len(specs),
                "acc_pct": round(hits / len(specs) * 100.0, 2),
                "routing": sb.last_routing_stats or {},
                "pred": ans.strip(),
            }
            del sb
        print(
            f"  [NIAH {label}] Fixed4096={spot_res['arms']['fixed_c3_4096']['hits']}/4 "
            f"(k_eff={spot_res['arms']['fixed_c3_4096']['routing'].get('mean_k_eff', 0):.0f}) | "
            f"Adapt4096={spot_res['arms']['adaptive_c3_max4096']['hits']}/4 "
            f"(k_eff={spot_res['arms']['adaptive_c3_max4096']['routing'].get('mean_k_eff', 0):.0f})",
            flush=True,
        )
        niah_spot[label] = spot_res
        del pref_st, prep_d
        cleanup_cuda()

    out = {"tps_scaling": tps_table, "multi_niah_spot": niah_spot}
    save_json(out_dir, "dir10d_tps_and_niah.json", out)
    return out


# ---------------------------------------------------------------------------
# Shared Helpers for Paired Evaluation
# ---------------------------------------------------------------------------
def _eval_doc_arm(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    arm: str,
    pref_st,
    q_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    set_arm(adapter, arm)
    qas: List[Dict[str, Any]] = []
    dec_times: List[float] = []
    dec_toks = 0
    ttfts: List[float] = []
    k_effs: List[float] = []
    sig_us: List[float] = []
    dems: List[float] = []

    for r in q_rows:
        pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
        sb = pref_st.shallow_copy()
        sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        rs = sb.last_routing_stats or {}
        if rs:
            ttfts.append(float(rs.get("pass1_ms", 0.0)) + float(rs.get("pass2_ms", 0.0)))
            k_effs.append(float(rs.get("mean_k_eff", 0.0)))
            sig_us.append(float(rs.get("mean_sig_units", 0.0)))
            dems.append(float(rs.get("mean_demand_tok", 0.0)))
        t0 = time.perf_counter()
        pred, out_ids = fast.generate_from_logits(lg, sb, max_new_tokens=48, guard_on=False)
        dt = time.perf_counter() - t0
        if len(out_ids) > 1:
            dec_times.append(dt)
            dec_toks += len(out_ids)
        hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
        qas.append({
            "question": r["question"],
            "gold": r["answer"],
            "fmt": r["answer_format"],
            "pred": pred.strip(),
            "hit": hit,
            "score": round(sc, 3),
            "routing": rs,
        })
        del sb

    tps = (dec_toks / sum(dec_times)) if dec_times and sum(dec_times) > 0 else 0.0
    if tps == 0.0:
        sb0, lg0 = adapter.prefill_text_query_suffix(
            "Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True
        )
        tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False)
        del sb0

    return {
        "decode_tps": round(tps, 2),
        "peak_vram_mb": round(peak_vram_mb(), 2),
        "host_rss_mb": round(host_rss_mb(), 2),
        "mean_routing_ttft_ms": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
        "mean_k_eff": round(float(np.mean(k_effs)) if k_effs else 0.0, 1),
        "mean_sig_units": round(float(np.mean(sig_us)) if sig_us else 0.0, 2),
        "mean_demand_tok": round(float(np.mean(dems)) if dems else 0.0, 1),
        "qas": qas,
    }


def _summarize_doc_arm(doc_records: List[Dict[str, Any]], arm_key: str) -> Dict[str, Any]:
    all_q = [q for d in doc_records for q in d[arm_key]["qas"]]
    none_q = [q for q in all_q if q.get("fmt") == "None"]
    hits = sum(1 for q in all_q if q["hit"])
    b_stats: Dict[str, Any] = {}
    for bl, lo, hi in [("<=32K", 0, 32768), ("32K-64K", 32768, 65536), (">64K", 65536, 999999)]:
        bq = [q for d in doc_records if lo <= d["prefix_tokens"] < hi for q in d[arm_key]["qas"]]
        b_stats[bl] = {
            "hits": sum(1 for q in bq if q["hit"]),
            "total": len(bq),
            "acc_pct": round(float(np.mean([q["hit"] for q in bq]) * 100.0), 2) if bq else 0.0,
        }
    k_effs = [q["routing"].get("mean_k_eff", 0.0) for q in all_q if q.get("routing")]
    ttfts = [d[arm_key]["mean_routing_ttft_ms"] for d in doc_records if "mean_routing_ttft_ms" in d[arm_key]]
    return {
        "hits": hits,
        "total": len(all_q),
        "acc_pct": round(hits / max(1, len(all_q)) * 100.0, 2),
        "score_pct": round(float(np.mean([q["score"] for q in all_q]) * 100.0), 2),
        "none_hits": sum(1 for q in none_q if q["hit"]),
        "none_total": len(none_q),
        "none_acc_pct": round(float(np.mean([q["hit"] for q in none_q]) * 100.0), 2) if none_q else 0.0,
        "buckets": b_stats,
        "mean_tps": round(float(np.mean([d[arm_key]["decode_tps"] for d in doc_records])), 2),
        "max_vram_mb": round(float(max(d[arm_key]["peak_vram_mb"] for d in doc_records)), 2),
        "mean_k_eff": round(float(np.mean(k_effs)), 1) if k_effs else 0.0,
        "mean_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
    }


def _finalize_doc_results(doc_records: List[Dict[str, Any]], ref_doc: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    nat_only_track: List[Dict[str, Any]] = []
    c10_only_track: List[Dict[str, Any]] = []
    for d in doc_records:
        did = d["doc_id"]
        for nq, cq, aq, bq in zip(
            d["native"]["qas"], d["dir10c_unified_v25"]["qas"], d["fixed_c3_4096"]["qas"], d["adaptive_c3_max4096"]["qas"]
        ):
            rec = {
                "doc_id": did,
                "fmt": cq["fmt"],
                "question": nq["question"],
                "gold": cq["gold"],
                "nat_pred": nq["pred"],
                "c10_pred": cq["pred"],
                "fixed_4096_hit": aq["hit"],
                "fixed_4096_pred": aq["pred"],
                "fixed_4096_top_u": (aq.get("routing") or {}).get("top_units", []),
                "adapt_4096_hit": bq["hit"],
                "adapt_4096_pred": bq["pred"],
                "adapt_4096_k_eff": (bq.get("routing") or {}).get("mean_k_eff", 0.0),
                "adapt_4096_top_u": (bq.get("routing") or {}).get("top_units", []),
            }
            if nq["hit"] and not cq["hit"]:
                nat_only_track.append(rec)
            elif cq["hit"] and not nq["hit"]:
                c10_only_track.append(rec)

    nat_sum = ref_doc.get("summary", {})
    summary = {
        "n_docs": len(doc_records),
        "n_qas": sum(len(d["fixed_c3_4096"]["qas"]) for d in doc_records),
        "native_ref": _summarize_doc_arm(doc_records, "native") | {"mean_tps": nat_sum.get("native_mean_tps", 0.0), "max_vram_mb": nat_sum.get("native_max_vram_mb", 0.0)},
        "dir10c_ref": _summarize_doc_arm(doc_records, "dir10c_unified_v25"),
        "fixed_c3_4096": _summarize_doc_arm(doc_records, "fixed_c3_4096"),
        "adaptive_c3_max4096": _summarize_doc_arm(doc_records, "adaptive_c3_max4096"),
        "nat_only_ok_recovered": {
            "total": len(nat_only_track),
            "fixed_c3_4096_hits": sum(1 for x in nat_only_track if x["fixed_4096_hit"]),
            "adaptive_c3_max4096_hits": sum(1 for x in nat_only_track if x["adapt_4096_hit"]),
        },
        "dir10c_only_ok_retained": {
            "total": len(c10_only_track),
            "fixed_c3_4096_hits": sum(1 for x in c10_only_track if x["fixed_4096_hit"]),
            "adaptive_c3_max4096_hits": sum(1 for x in c10_only_track if x["adapt_4096_hit"]),
        },
    }
    out = {
        "summary": summary,
        "nat_only_ok_track": nat_only_track,
        "c10_only_ok_track": c10_only_track,
        "docs": doc_records,
    }
    save_json(out_dir, "dir10d_mmlongbench_doc.json", out)
    print("DIR10D MMLONGBENCH_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 2: Paired MMLongBench-Doc (17 Real Long PDFs, 139 Real QA Pairs)
# ---------------------------------------------------------------------------
def run_phase_mmlongbench_doc(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10d-Doc: Paired MMLongBench-Doc (17 PDFs / 139 QAs) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    ref_doc = load_json(DIR10C_OUT / "dir10c_mmlongbench_doc.json")
    ref_by_id = {d["doc_id"]: d for d in ref_doc.get("docs", [])}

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

    adapter, fast = init_dir10d_engine(model, processor)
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

        reset_peak_vram()
        res_a = _eval_doc_arm(adapter, fast, "fixed_c3_4096", pref_st, q_rows)
        reset_peak_vram()
        res_b = _eval_doc_arm(adapter, fast, "adaptive_c3_max4096", pref_st, q_rows)

        ref = ref_by_id.get(did, {})
        nat_ref = ref.get("native", {})
        c10_ref = ref.get("dir10c_unified_v25", {})
        nat_acc = float(np.mean([q["hit"] for q in nat_ref.get("qas", [])]) * 100.0) if nat_ref.get("qas") else 0.0
        c10_acc = float(np.mean([q["hit"] for q in c10_ref.get("qas", [])]) * 100.0) if c10_ref.get("qas") else 0.0
        a_acc = float(np.mean([q["hit"] for q in res_a["qas"]]) * 100.0)
        b_acc = float(np.mean([q["hit"] for q in res_b["qas"]]) * 100.0)

        print(
            f"  [Doc {idx+1}/{len(valid_docs)}] {did} ({n_pg}p, tok={prefix_end}) | "
            f"Nat={nat_acc:.1f}% | 10c={c10_acc:.1f}% | Fixed4096={a_acc:.1f}% (TPS={res_a['decode_tps']:.1f}, VRAM={res_a['peak_vram_mb']:.0f}) | "
            f"Adapt4096={b_acc:.1f}% (k={res_b['mean_k_eff']:.0f}, TPS={res_b['decode_tps']:.1f})",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "prefix_s": round(pref_s, 2),
            "native": nat_ref,
            "dir10c_unified_v25": c10_ref,
            "fixed_c3_4096": res_a,
            "adaptive_c3_max4096": res_b,
        })
        del pref_st, prep, pages
        cleanup_cuda()
        save_json(out_dir, "dir10d_mmlongbench_doc_partial.json", {"docs": doc_records})

    return _finalize_doc_results(doc_records, ref_doc, out_dir)


# ---------------------------------------------------------------------------
# Phase 3: Paired Video-MME Long (21 Vids @ 384f + 6 Dense @ 1024f / 1900f)
# ---------------------------------------------------------------------------
def _eval_video_arm(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    arm: str,
    pref_st,
    q_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    set_arm(adapter, arm)
    qas: List[Dict[str, Any]] = []
    ttfts: List[float] = []
    k_effs: List[float] = []
    sig_us: List[float] = []
    dems: List[float] = []

    for r in q_rows:
        pt = _build_videomme_prompt(r["question"], r["options"])
        sb = pref_st.shallow_copy()
        sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        rs = sb.last_routing_stats or {}
        if rs:
            ttfts.append(float(rs.get("pass1_ms", 0.0)) + float(rs.get("pass2_ms", 0.0)))
            k_effs.append(float(rs.get("mean_k_eff", 0.0)))
            sig_us.append(float(rs.get("mean_sig_units", 0.0)))
            dems.append(float(rs.get("mean_demand_tok", 0.0)))
        pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=16, guard_on=False)
        ch = _extract_mc_choice(pred)
        hit = (ch == str(r["answer"]).strip().upper())
        qas.append({"question_id": r["question_id"], "gold": r["answer"], "pred": pred.strip(), "choice": ch, "hit": hit, "routing": rs})
        del sb

    # Benchmark steady-state TPS on a REAL C3-recalled state (`sb0`, NEVER un-recalled `pref_st`)
    sb0, lg0 = adapter.prefill_text_query_suffix(
        "Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True
    )
    tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=32, guard_on=False)
    del sb0

    return {
        "decode_tps": round(tps, 2),
        "peak_vram_mb": round(peak_vram_mb(), 2),
        "host_rss_mb": round(host_rss_mb(), 2),
        "mean_routing_ttft_ms": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
        "mean_k_eff": round(float(np.mean(k_effs)) if k_effs else 0.0, 1),
        "mean_sig_units": round(float(np.mean(sig_us)) if sig_us else 0.0, 2),
        "mean_demand_tok": round(float(np.mean(dems)) if dems else 0.0, 1),
        "qas": qas,
    }


def _summarize_vid_bucket(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    qas = [q for v in recs for q in v[key]["qas"]]
    hits = sum(1 for q in qas if q["hit"])
    return {
        "hits": hits,
        "total": len(qas),
        "acc_pct": round(hits / max(1, len(qas)) * 100.0, 2),
        "mean_tps": round(float(np.mean([v[key]["decode_tps"] for v in recs])), 2),
        "max_vram_mb": round(float(max(v[key]["peak_vram_mb"] for v in recs)), 2),
        "mean_k_eff": round(float(np.mean([v[key].get("mean_k_eff", 0.0) for v in recs])), 1),
    }


def run_phase_videomme(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase 10d-VideoMME: Paired Video-MME Long Zero-Regression Suite ===", flush=True)
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    ref_vid = load_json(DIR10C_OUT / "dir10c_videomme.json")
    ref_384 = {v["videoID"]: v for v in ref_vid.get("std_384f", [])}
    ref_dense = {tag: {v["videoID"]: v for v in recs} for tag, recs in ref_vid.get("dense", {}).items()}

    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    adapter, fast = init_dir10d_engine(model, processor)

    def _eval_bucket(vid_ids: List[str], nf: int, tag: str, ref_map: Dict[str, Any]) -> List[Dict[str, Any]]:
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

            reset_peak_vram()
            res_a = _eval_video_arm(adapter, fast, "fixed_c3_4096", pref_st, q_rows)
            reset_peak_vram()
            res_b = _eval_video_arm(adapter, fast, "adaptive_c3_max4096", pref_st, q_rows)

            ref = ref_map.get(vid_id, {})
            nat_ref = ref.get("native", {})
            c10_ref = ref.get("dir10c_unified_v25", {})
            nat_acc = float(np.mean([q["hit"] for q in nat_ref.get("qas", [])]) * 100.0) if nat_ref.get("qas") else 0.0
            c10_acc = float(np.mean([q["hit"] for q in c10_ref.get("qas", [])]) * 100.0) if c10_ref.get("qas") else 0.0
            a_acc = float(np.mean([q["hit"] for q in res_a["qas"]]) * 100.0)
            b_acc = float(np.mean([q["hit"] for q in res_b["qas"]]) * 100.0)
            print(
                f"  [{tag} {vi+1}/{len(vid_ids)}] {vid_id} (tok={prefix_end}) | Nat={nat_acc:.1f}% | 10c={c10_acc:.1f}% | "
                f"Fixed4096={a_acc:.1f}% (TPS={res_a['decode_tps']:.1f}) | "
                f"Adapt4096={b_acc:.1f}% (k={res_b['mean_k_eff']:.0f}, TPS={res_b['decode_tps']:.1f})",
                flush=True,
            )
            recs.append({
                "videoID": vid_id,
                "domain": q_rows[0]["domain"],
                "prefix_tokens": prefix_end,
                "prefix_s": round(pref_s, 2),
                "native": nat_ref,
                "dir10c_unified_v25": c10_ref,
                "fixed_c3_4096": res_a,
                "adaptive_c3_max4096": res_b,
            })
            del pref_st, prep, frames
            cleanup_cuda()
            save_json(out_dir, f"dir10d_videomme_{tag}_partial.json", {"recs": recs})
        return recs

    std_384f = _eval_bucket(long_vids, 384, "384f_50k", ref_384)
    dense_1024f = _eval_bucket(long_vids[:6], 1024, "1024f_135k", ref_dense.get("1024f_135k", {}))
    dense_1900f = _eval_bucket(long_vids[:6], 1900, "1900f_250k", ref_dense.get("1900f_250k", {}))

    r_sum = ref_vid.get("summary", {})
    summary = {
        "native_ref": {
            "384f": {"acc_pct": r_sum.get("std_384f_native_acc_pct"), "tps": r_sum.get("std_384f_native_mean_tps"), "vram_mb": r_sum.get("std_384f_native_max_vram_mb")},
            "1024f": {"acc_pct": r_sum.get("dense_1024f_native_acc_pct"), "tps": r_sum.get("dense_1024f_native_mean_tps"), "vram_mb": r_sum.get("dense_1024f_native_max_vram_mb")},
            "1900f": {"acc_pct": r_sum.get("dense_1900f_native_acc_pct"), "tps": r_sum.get("dense_1900f_native_mean_tps"), "vram_mb": r_sum.get("dense_1900f_native_max_vram_mb")},
        },
        "dir10c_ref": {
            "384f": {"acc_pct": r_sum.get("std_384f_dir10c_acc_pct"), "tps": r_sum.get("std_384f_dir10c_mean_tps"), "vram_mb": r_sum.get("std_384f_dir10c_max_vram_mb")},
            "1024f": {"acc_pct": r_sum.get("dense_1024f_dir10c_acc_pct"), "tps": r_sum.get("dense_1024f_dir10c_mean_tps"), "vram_mb": r_sum.get("dense_1024f_dir10c_max_vram_mb")},
            "1900f": {"acc_pct": r_sum.get("dense_1900f_dir10c_acc_pct"), "tps": r_sum.get("dense_1900f_dir10c_mean_tps"), "vram_mb": r_sum.get("dense_1900f_dir10c_max_vram_mb")},
        },
        "fixed_c3_4096": {
            "384f": _summarize_vid_bucket(std_384f, "fixed_c3_4096"),
            "1024f": _summarize_vid_bucket(dense_1024f, "fixed_c3_4096"),
            "1900f": _summarize_vid_bucket(dense_1900f, "fixed_c3_4096"),
        },
        "adaptive_c3_max4096": {
            "384f": _summarize_vid_bucket(std_384f, "adaptive_c3_max4096"),
            "1024f": _summarize_vid_bucket(dense_1024f, "adaptive_c3_max4096"),
            "1900f": _summarize_vid_bucket(dense_1900f, "adaptive_c3_max4096"),
        },
    }
    out = {"summary": summary, "std_384f": std_384f, "dense": {"1024f_135k": dense_1024f, "1900f_250k": dense_1900f}}
    save_json(out_dir, "dir10d_videomme.json", out)
    print("DIR10D VIDEOMME_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 4: Markdown Ablation Summary Report
# ---------------------------------------------------------------------------
def run_phase_summary(out_dir: Path) -> None:
    tps_d = load_json(out_dir / "dir10d_tps_and_niah.json")
    doc_d = load_json(out_dir / "dir10d_mmlongbench_doc.json")
    vid_d = load_json(out_dir / "dir10d_videomme.json")

    d_sum = doc_d.get("summary", {})
    v_sum = vid_d.get("summary", {})
    tps_t = tps_d.get("tps_scaling", {})
    niah = tps_d.get("multi_niah_spot", {})

    lines: List[str] = [
        "# Direction 10d: Controlled C3 Capacity Ablation (Fixed 4096 vs Adaptive max 4096)",
        "",
        "## 1. MMLongBench-Doc (17 Real Long PDFs, 139 QA Pairs)",
        "",
        "| System | Overall Acc | ANLS Score | None Acc | <=32K | 32K-64K | >64K | Mean k_eff | Mean TPS | Max VRAM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, key in [
        ("Native BF16 Full-KV", "native_ref"),
        ("Dir 10c Unified V2.5 (C3=1536)", "dir10c_ref"),
        ("Arm A: Fixed C3=4096", "fixed_c3_4096"),
        ("Arm B: Adaptive C3_max=4096", "adaptive_c3_max4096"),
    ]:
        s = d_sum.get(key, {})
        b = s.get("buckets", {})
        lines.append(
            f"| {lbl} | {s.get('hits')}/{s.get('total')} ({s.get('acc_pct')}%) | {s.get('score_pct')}% | "
            f"{s.get('none_hits')}/{s.get('none_total')} ({s.get('none_acc_pct')}%) | "
            f"{b.get('<=32K', {}).get('acc_pct')}% | {b.get('32K-64K', {}).get('acc_pct')}% | {b.get('>64K', {}).get('acc_pct')}% | "
            f"{s.get('mean_k_eff', '-')} | {s.get('mean_tps')} tok/s | {s.get('max_vram_mb'):.1f} MB |"
        )

    rec = d_sum.get("nat_only_ok_recovered", {})
    ret = d_sum.get("dir10c_only_ok_retained", {})
    lines += [
        "",
        f"- **9 Native-ONLY-OK Recovery**: Fixed C3=4096 recovered `{rec.get('fixed_c3_4096_hits')}/{rec.get('total')}`, Adaptive C3_max=4096 recovered `{rec.get('adaptive_c3_max4096_hits')}/{rec.get('total')}`.",
        f"- **6 Dir10c-ONLY-OK Retention**: Fixed C3=4096 retained `{ret.get('fixed_c3_4096_hits')}/{ret.get('total')}`, Adaptive C3_max=4096 retained `{ret.get('adaptive_c3_max4096_hits')}/{ret.get('total')}`.",
        "",
        "| Doc | Question (Truncated) | Gold | Arm A Fixed-4096 | Arm B Adapt-4096 (k_eff) |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ]
    for x in doc_d.get("nat_only_ok_track", []):
        lines.append(
            f"| {x['doc_id']} | {x['question'][:60]} | `{x['gold']}` | "
            f"{'PASS' if x['fixed_4096_hit'] else 'FAIL'} (`{x['fixed_4096_pred'][:28]}`) | "
            f"{'PASS' if x['adapt_4096_hit'] else 'FAIL'} (`{x['adapt_4096_pred'][:28]}`, k={x['adapt_4096_k_eff']:.0f}) |"
        )

    lines += [
        "",
        "## 2. Video-MME Long (21 Vids @ 384f, 6 Vids @ 1024f/1900f)",
        "",
        "| Bucket | Native BF16 | Dir 10c (C3=1536) | Arm A: Fixed C3=4096 | Arm B: Adaptive C3_max=4096 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for tag, lbl in [("384f", "384f (~50K, 63 QAs)"), ("1024f", "1024f (~135K, 18 QAs)"), ("1900f", "1900f (~250K, 18 QAs)")]:
        nr = v_sum.get("native_ref", {}).get(tag, {})
        cr = v_sum.get("dir10c_ref", {}).get(tag, {})
        ar = v_sum.get("fixed_c3_4096", {}).get(tag, {})
        br = v_sum.get("adaptive_c3_max4096", {}).get(tag, {})
        lines.append(
            f"| {lbl} | {nr.get('acc_pct')}% ({nr.get('tps')} tok/s) | {cr.get('acc_pct')}% ({cr.get('tps')} tok/s) | "
            f"{ar.get('acc_pct')}% (k={ar.get('mean_k_eff')}, {ar.get('mean_tps')} tok/s, {ar.get('max_vram_mb'):.0f} MB) | "
            f"{br.get('acc_pct')}% (k={br.get('mean_k_eff')}, {br.get('mean_tps')} tok/s, {br.get('max_vram_mb'):.0f} MB) |"
        )

    lines += [
        "",
        "## 3. Blackwell SM 12.0 TPS & VRAM Envelope (4K -> 256K, Guard ON)",
        "",
        "| Context | Native BF16 | Dir 10c (C3=1536) | Arm A: Fixed C3=4096 (k_eff) | Arm B: Adaptive C3_max=4096 (k_eff) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for ctx in ["4k", "32k", "64k", "128k", "256k"]:
        if ctx not in tps_t:
            continue
        r = tps_t[ctx]
        nat_s = f"{r['native_tps']} tok/s" if r.get("native_tps") is not None else "OOM"
        a = r.get("fixed_c3_4096", {})
        b = r.get("adaptive_c3_max4096", {})
        lines.append(
            f"| {ctx.upper()} ({r['seq_len']:,}) | {nat_s} | {r['dir10c_guard_on_tps']} tok/s | "
            f"{a.get('guard_on', {}).get('decode_tps')} tok/s (k={a.get('routing_stats', {}).get('mean_k_eff', 0):.0f}, "
            f"{a.get('guard_on', {}).get('peak_vram_mb'):.0f} MB, oh={a.get('guard_overhead_pct'):+.2f}%) | "
            f"{b.get('guard_on', {}).get('decode_tps')} tok/s (k={b.get('routing_stats', {}).get('mean_k_eff', 0):.0f}, "
            f"{b.get('guard_on', {}).get('peak_vram_mb'):.0f} MB, oh={b.get('guard_overhead_pct'):+.2f}%) |"
        )

    if niah:
        lines += ["", "## 4. Synthetic Multi-NIAH Spot Check (K=4)", ""]
        for lbl, rec_n in niah.items():
            a = rec_n["arms"]["fixed_c3_4096"]
            b = rec_n["arms"]["adaptive_c3_max4096"]
            lines.append(
                f"- `{lbl}` ({rec_n['seq_len']:,} tok): Fixed C3=4096 = `{a['hits']}/{a['total']}` ({a['acc_pct']}%) | "
                f"Adaptive C3_max=4096 = `{b['hits']}/{b['total']}` ({b['acc_pct']}%, k_eff={b['routing'].get('mean_k_eff', 0):.0f})"
            )

    summary_path = out_dir / "dir10d_ablation_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summary] Wrote {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, required=True, choices=["tps", "mmlongbench_doc", "videomme", "summary", "all"])
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "dir10d_c3_capacity_ablation"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "summary":
        run_phase_summary(out_dir)
        return

    model, processor = load_model_and_processor(args.model_dir)
    if args.phase in ("tps", "all"):
        run_phase_tps(model, processor, out_dir)
    if args.phase in ("mmlongbench_doc", "all"):
        run_phase_mmlongbench_doc(model, processor, out_dir)
    if args.phase in ("videomme", "all"):
        run_phase_videomme(model, processor, out_dir)
    if args.phase == "all":
        run_phase_summary(out_dir)


if __name__ == "__main__":
    main()
