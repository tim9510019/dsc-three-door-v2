#!/usr/bin/env python3
"""Exp1 Stage 4: Full 2D MMLongBench-Doc (ALL 135 PDFs / 1,091 QAs) on single GPU 0.

Arms evaluated apples-to-apples per PDF (with incremental JSON resume!):
  - native_bf16             : Native BF16 Full-KV chunked prefill (records honest OOM if >96G!)
  - streamingllm_8k         : Sliding window 8,192 (S_0=4 + recent 8,188), zero C3 cold archive
  - vstar_zoom_only         : StreamingLLM 8,192 + single-page 1568px zoom (no C3 cold archive)
  - threedoor_cachebase     : Door 2 + Door 3 C3 AVX-512 J2 (e1: no Zoom, no Branch-2) [FREE from e1!]
  - threedoor_exact_unif4   : Full Dual-Gate + AVX-512 J2 with uniform g=64 INT4 (K64_V64)
  - threedoor_exact_main    : Full Dir 10j Final (K64_V32 + AVX-512 J2 + H0 zero-copy + Dual-Vacuum + Zoom)

All results saved with per-QA binary hits in `eval_sota/results/stage4_2d_full_1091.json`
for Stage 6 exact two-tailed McNemar p-values and 5,000x Bootstrap 95% CI.
"""
from __future__ import annotations

import argparse
import gc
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
from PIL import Image
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"
OUT_DIR = REPO_ROOT / "eval_sota" / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dual_gate_branching_engine import (  # noqa: E402
    DualGateBranchingEngine,
    extract_doc_structural_meta,
)
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _build_doc_qa_prompt,
    _native_chunked_prefill_cache,
    _native_decode_one_qa,
    _render_pdf_pages,
    cleanup_cuda,
    load_model_and_processor,
    save_json,
    score_mmlongbench_answer,
)
from run_dir10g_bench import (  # noqa: E402
    DIR10G_OUT,
    _convert_state_involution_g,
    _load_locked_lambda,
)
from run_dir10h_bench import (  # noqa: E402
    _dir10h_group_sizes,
    init_dir10h_engine,
)
from run_dir10j_bench import (  # noqa: E402
    _CachedPdfZoomRenderer,
    _eval_one_doc_arm_j,
    _warmup_doc_or_vid_arm,
)
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402
from three_door_qwen3_vl import peak_vram_mb, reset_peak_vram  # noqa: E402


REPAIRED_PDF_DIR = REPO_ROOT / "eval_sota" / "data_cache" / "repaired_pdfs"


def _all_mmlongbench_docs(df: pd.DataFrame) -> List[Tuple[str, Path, int]]:
    doc_dir = REPO_ROOT / "data" / "mmlongbench_doc" / "documents"
    out: List[Tuple[str, Path, int]] = []
    for did in sorted(df["doc_id"].unique().tolist()):
        p = doc_dir / str(did)
        if not p.exists():
            print(f"[WARN] Missing PDF: {did}", flush=True)
            continue
        for cand in (p, REPAIRED_PDF_DIR / str(did)):
            if not cand.exists():
                continue
            try:
                doc = pdfium.PdfDocument(str(cand))
                n_pg = len(doc)
                doc.close()
                if cand != p:
                    print(f"[INFO] Using GS-repaired fallback for {did} ({n_pg} pages)", flush=True)
                out.append((str(did), cand, int(n_pg)))
                break
            except Exception as e:
                if cand == p and (REPAIRED_PDF_DIR / str(did)).exists():
                    continue
                print(f"[WARN] Unreadable PDF {did} ({cand}): {e}", flush=True)
    return out


@torch.no_grad()
def _streamingllm_chunked_prefill_cache(
    model,
    embeds: torch.Tensor,
    pos_3d: torch.Tensor,
    vis_mask: torch.Tensor,
    ds_all: List[torch.Tensor],
    prefix_end: int,
    win: int = 8192,
    sink: int = 4,
    chunk_size: int = 2048,
):
    """StreamingLLM S_0=4 + recent (win-4) eviction cache with exact monotonic 3D mRoPE."""
    base_cache = DynamicCache(config=model.config.text_config)
    pos_4d_full = torch.cat([torch.arange(prefix_end, device="cuda:0").view(1, 1, -1), pos_3d], dim=0)
    ds_off = 0
    recent = win - sink
    n_layers = int(model.config.text_config.num_hidden_layers)
    for cs in range(0, prefix_end, chunk_size):
        ce = min(prefix_end, cs + chunk_size)
        vm_c = vis_mask[:, cs:ce]
        n_vis = int(vm_c.sum().item())
        ds_c = [d[ds_off : ds_off + n_vis] for d in ds_all] if n_vis > 0 else None
        ds_off += n_vis
        model.model.language_model(
            input_ids=None,
            position_ids=pos_4d_full[:, :, cs:ce],
            inputs_embeds=embeds[:, cs:ce, :],
            visual_pos_masks=vm_c if n_vis > 0 else None,
            deepstack_visual_embeds=ds_c,
            past_key_values=base_cache,
            cache_position=torch.arange(cs, ce, device="cuda:0", dtype=torch.long),
            use_cache=True,
        )
        cur_len = base_cache.get_seq_length()
        if cur_len > win:
            for li in range(n_layers):
                kl = base_cache.layers[li].keys
                vl = base_cache.layers[li].values
                base_cache.layers[li].keys = torch.cat([kl[:, :, :sink, :], kl[:, :, -recent:, :]], dim=2).contiguous()
                base_cache.layers[li].values = torch.cat([vl[:, :, :sink, :], vl[:, :, -recent:, :]], dim=2).contiguous()
    return base_cache


@torch.no_grad()
def _encode_pdf_vit_once(model, processor, pages: List[Image.Image]):
    """Encode ViT features ONCE per PDF so native_bf16 & streamingllm_8k share them."""
    dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
    inp = processor.apply_chat_template(dummy_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = inp["input_ids"][0]
    ve = torch.nonzero(ids == 151653, as_tuple=False).squeeze(-1)
    prefix_end = int(ve[-1].item()) + 1 if ve.numel() > 0 else int(ids.shape[0])

    prefix_ids = inp["input_ids"][:, :prefix_end].to("cuda:0")
    prefix_mm = inp["mm_token_type_ids"][:, :prefix_end].to("cuda:0")
    img_grid = inp["image_grid_thw"].to("cuda:0")
    pos_3d, rope_deltas = model.model.get_rope_index(prefix_ids, prefix_mm, image_grid_thw=img_grid)
    rd0 = int(rope_deltas.view(-1)[0].item())

    vis_dtype = model.model.visual.dtype
    pv = inp["pixel_values"]
    img_embs, ds_chunks = [], [[] for _ in range(len(model.model.visual.deepstack_visual_indexes))]
    pv_off = 0
    for s in range(0, int(img_grid.shape[0]), 8):
        e = min(int(img_grid.shape[0]), s + 8)
        g_c = img_grid[s:e]
        np_c = int((g_c[:, 0] * g_c[:, 1] * g_c[:, 2]).sum().item())
        vo = model.model.visual(pv[pv_off : pv_off + np_c].to("cuda:0", dtype=vis_dtype), grid_thw=g_c, return_dict=True)
        pv_off += np_c
        img_embs.append(vo.pooler_output)
        for di, df in enumerate(vo.deepstack_features):
            ds_chunks[di].append(df)
        del vo
    img_emb_all = torch.cat(img_embs, dim=0)
    ds_all = [torch.cat(ch, dim=0) for ch in ds_chunks]
    del img_embs, ds_chunks, prefix_mm, img_grid

    embeds = model.get_input_embeddings()(prefix_ids)
    img_mask = (prefix_ids == model.config.image_token_id)
    embeds[img_mask] = img_emb_all.to(embeds.dtype)
    del img_emb_all, prefix_ids, inp
    return embeds, pos_3d, img_mask, ds_all, prefix_end, rd0


@torch.no_grad()
def _eval_vstar_zoom_only(
    model,
    processor,
    n_pages: int,
    q_rows: List[Dict[str, Any]],
    zoom_fn: _CachedPdfZoomRenderer,
) -> Dict[str, Any]:
    """Single-page 1568px zoom only (NO full-PDF prefill, NO C3 cold archive)."""
    import re as _re
    cleanup_cuda()
    reset_peak_vram()
    qa_res = []
    t_list = []
    try:
        for r in q_rows:
            pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            t0 = time.perf_counter()
            m = _re.search(r"\b(?:page|slide|p\.)\s*(\d+)\b", str(r["question"]).lower())
            uid = max(0, min(n_pages - 1, int(m.group(1)) - 1)) if m else 0
            z_imgs, _ = zoom_fn([uid], max_side=1568)
            z_msgs = [{"role": "user", "content": [{"type": "image", "image": z_imgs[0]}, {"type": "text", "text": pt}]}]
            z_inp = processor.apply_chat_template(z_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
            out_ids = model.generate(**z_inp, max_new_tokens=48, do_sample=False)
            pred = processor.tokenizer.decode(out_ids[0, z_inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ms = (time.perf_counter() - t0) * 1000.0
            t_list.append(ms)
            hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            qa_res.append({
                "question": r["question"], "gold": r["answer"], "fmt": r["answer_format"],
                "pred": pred, "hit": int(bool(hit)), "score": round(float(sc), 3), "latency_ms": round(ms, 1),
            })
        pk_mb = peak_vram_mb()
        cleanup_cuda()
        return {"oom": False, "prefix_tokens": 0, "peak_vram_mb": round(pk_mb, 1), "mean_query_ms": round(float(np.mean(t_list)), 1), "qas": qa_res}
    except Exception as e:
        cleanup_cuda()
        is_oom = ("out of memory" in str(e).lower())
        qa_res = [{"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": "", "hit": 0, "score": 0.0, "oom": is_oom} for r in q_rows]
        return {"oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "mean_query_ms": 0.0, "qas": qa_res}


@torch.no_grad()
def _eval_native_or_streaming(
    model,
    processor,
    q_rows: List[Dict[str, Any]],
    mode: str = "native_bf16",
    win: int = 8192,
    vit_bundle: Optional[Tuple[Any, ...]] = None,
) -> Dict[str, Any]:
    cleanup_cuda()
    reset_peak_vram()
    try:
        embeds, pos_3d, img_mask, ds_all, prefix_end, rd0 = vit_bundle
        if mode == "native_bf16":
            base_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, chunk_size=4096)
        else:
            base_cache = _streamingllm_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, win=win, sink=4, chunk_size=2048)
        cleanup_cuda()

        qa_res = []
        t_list = []
        for r in q_rows:
            pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            t0 = time.perf_counter()
            pred, _, _ = _native_decode_one_qa(
                model, processor.tokenizer, base_cache, prefix_end, rd0, pt, max_new_tokens=48
            )
            ms = (time.perf_counter() - t0) * 1000.0
            t_list.append(ms)
            hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            qa_res.append({
                "question": r["question"],
                "gold": r["answer"],
                "fmt": r["answer_format"],
                "pred": pred,
                "hit": int(bool(hit)),
                "score": round(float(sc), 3),
                "latency_ms": round(ms, 1),
            })
        pk_mb = peak_vram_mb()
        del base_cache
        cleanup_cuda()
        return {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk_mb, 1), "mean_query_ms": round(float(np.mean(t_list)), 1), "qas": qa_res}
    except Exception as e:
        cleanup_cuda()
        is_oom = ("out of memory" in str(e).lower())
        qa_res = [{"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": "", "hit": 0, "score": 0.0, "oom": is_oom} for r in q_rows]
        return {"oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "mean_query_ms": 0.0, "qas": qa_res}


def _summarize_stage4(records: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a in arms:
        hits, scores, q_ms, vrams, toks = [], [], [], [], []
        by_len = {"<=32K": [], "32K-64K": [], ">64K": []}
        none_h = []
        oom_docs = 0
        for rec in records:
            if a not in rec:
                continue
            r = rec[a]
            if r.get("oom"):
                oom_docs += 1
            vrams.append(float(r.get("peak_vram_mb", 0.0)))
            ptok = int(rec.get("prefix_tokens", r.get("prefix_tokens", 0)))
            bkey = "<=32K" if ptok <= 32768 else ("32K-64K" if ptok <= 65536 else ">64K")
            for q in r["qas"]:
                h = int(bool(q["hit"]))
                hits.append(h)
                scores.append(float(q.get("score", h)))
                by_len[bkey].append(h)
                if str(q.get("gold", "")).strip().lower() in ("not answerable", "none"):
                    none_h.append(h)
                if q.get("latency_ms"):
                    q_ms.append(float(q["latency_ms"]))
        out[a] = {
            "total_qas": len(hits),
            "hits": int(sum(hits)),
            "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
            "mean_score_pct": round(float(np.mean(scores)) * 100.0, 2) if scores else 0.0,
            "none_acc_pct": round(float(np.mean(none_h)) * 100.0, 2) if none_h else 0.0,
            "none_n": len(none_h),
            "by_len": {k: {"n": len(v), "acc_pct": round(float(np.mean(v)) * 100.0, 2) if v else 0.0} for k, v in by_len.items()},
            "oom_docs": oom_docs,
            "peak_vram_max_mb": round(max(vrams), 1) if vrams else 0.0,
            "mean_query_ms": round(float(np.mean(q_ms)), 1) if q_ms else 0.0,
            "per_qa_hits": hits,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="native_bf16,streamingllm_8k,vstar_zoom_only,threedoor_exact_unif4,threedoor_exact_main")
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=999)
    ap.add_argument("--max-pages-render", type=int, default=200)
    args = ap.parse_args()

    req_arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    print(f"=== Exp1 Stage 4: Full MMLongBench-Doc (135 PDFs / 1,091 QAs) arms={req_arms} ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    docs = _all_mmlongbench_docs(df)
    print(f"Discovered {len(docs)} valid PDFs ({len(df)} total QAs)", flush=True)

    partial_path = OUT_DIR / "stage4_2d_full_1091_partial.json"
    done_map: Dict[str, Dict[str, Any]] = {}
    if partial_path.exists():
        prev = json.loads(partial_path.read_text(encoding="utf-8"))
        for r in prev.get("docs", []):
            done_map[r["doc_id"]] = r
        print(f"Resuming from {len(done_map)} cached PDFs", flush=True)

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

    target_docs = docs[args.start_idx : min(len(docs), args.end_idx)]
    records: List[Dict[str, Any]] = []
    for idx, (did, pdf_path, n_pg) in enumerate(target_docs):
        if did in done_map and all(a in done_map[did] for a in req_arms):
            records.append(done_map[did])
            continue
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        rec: Dict[str, Any] = done_map.get(did, {"doc_id": did, "doc_type": str(q_rows[0]["doc_type"]), "pages": n_pg, "n_qas": len(q_rows)})

        # Render giant PDFs (>200 pages) slightly lower max_side only if needed to fit CPU RAM/prefill cleanly
        eff_side = args.max_side if n_pg <= args.max_pages_render else 672
        pages = _render_pdf_pages(pdf_path, max_side=eff_side)
        zoom_fn = _CachedPdfZoomRenderer(pdf_path, n_pg)
        dmeta = extract_doc_structural_meta(pdf_path)

        try:
            # vstar_zoom_only needs NO full-PDF ViT encode or prefill!
            if "vstar_zoom_only" in req_arms and "vstar_zoom_only" not in rec:
                rec["vstar_zoom_only"] = _eval_vstar_zoom_only(model, processor, n_pg, q_rows, zoom_fn)

            # Share ONE ViT encode across native_bf16 and streamingllm_8k!
            need_nat = ("native_bf16" in req_arms and "native_bf16" not in rec)
            need_strm = ("streamingllm_8k" in req_arms and "streamingllm_8k" not in rec)
            if need_nat or need_strm:
                try:
                    vit_bundle = _encode_pdf_vit_once(model, processor, pages)
                    rec["prefix_tokens"] = int(vit_bundle[4])
                except Exception as e:
                    is_oom = ("out of memory" in str(e).lower())
                    cleanup_cuda()
                    err_rec = {
                        "oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0,
                        "peak_vram_mb": round(peak_vram_mb(), 1), "mean_query_ms": 0.0,
                        "qas": [{"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": "", "hit": 0, "score": 0.0, "oom": is_oom} for r in q_rows],
                    }
                    vit_bundle = None
                    if need_nat:
                        rec["native_bf16"] = dict(err_rec)
                    if need_strm:
                        rec["streamingllm_8k"] = dict(err_rec)

                if vit_bundle is not None:
                    if need_nat:
                        rec["native_bf16"] = _eval_native_or_streaming(
                            model, processor, q_rows, mode="native_bf16", win=8192, vit_bundle=vit_bundle
                        )
                    if need_strm:
                        rec["streamingllm_8k"] = _eval_native_or_streaming(
                            model, processor, q_rows, mode="streamingllm_8k", win=8192, vit_bundle=vit_bundle
                        )
                    del vit_bundle
                    cleanup_cuda()

            # ThreeDoor-Exact (main + cachebase e1 free!) and optional uniform INT4 K64_V64
            need_td = ("threedoor_exact_main" in req_arms and "threedoor_exact_main" not in rec)
            need_u4 = ("threedoor_exact_unif4" in req_arms and "threedoor_exact_unif4" not in rec)
            if need_td or need_u4:
                cleanup_cuda()
                dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
                prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
                prefix_end = adapter.find_visual_prefix_end(prep)
                rec["prefix_tokens"] = prefix_end
                pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
                del prep

                if need_td:
                    pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
                    _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
                    eng = DualGateBranchingEngine(
                        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                    )
                    res_m = _eval_one_doc_arm_j(adapter, fast, eng, pref_b, pdf_path, n_pg, q_rows, dmeta, bench_tps=False, zoom_fn=zoom_fn)
                    del pref_b
                    # Extract BOTH cachebase (e1) and exact_main (e3)!
                    cb_qas = []
                    main_qas = []
                    for q, t in zip(res_m["qas"], res_m["telemetry"]):
                        cb_qas.append({
                            "question": q["question"], "gold": q["gold"], "fmt": q["fmt"],
                            "pred": q["e1_pred"], "hit": int(bool(q["e1_hit"])),
                            "latency_ms": round(float(t.get("e1_ms", t.get("total_ms", 0.0))), 1),
                        })
                        main_qas.append({
                            "question": q["question"], "gold": q["gold"], "fmt": q["fmt"],
                            "pred": q["pred"], "hit": int(bool(q["hit"])), "score": q["score"],
                            "latency_ms": round(float(t.get("total_ms", 0.0)), 1),
                            "zoom_used": bool(t.get("zoom_used", False)),
                            "b2_ran": bool(t.get("b2_ran", False)),
                            "b2_committed": bool(t.get("b2_committed", False)),
                        })
                    rec["threedoor_cachebase"] = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": res_m["peak_vram_mb"], "qas": cb_qas}
                    rec["threedoor_exact_main"] = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": res_m["peak_vram_mb"], "mean_rollback_ms": res_m["mean_rollback_ms"], "qas": main_qas}

                if need_u4:
                    pref_u4 = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=64, int4_v_group_size=64)
                    _warmup_doc_or_vid_arm(adapter, fast, pref_u4, "avx512_j2_fused")
                    eng_u = DualGateBranchingEngine(
                        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                    )
                    res_u = _eval_one_doc_arm_j(adapter, fast, eng_u, pref_u4, pdf_path, n_pg, q_rows, dmeta, bench_tps=False, zoom_fn=zoom_fn)
                    del pref_u4
                    u4_qas = [{
                        "question": q["question"], "gold": q["gold"], "fmt": q["fmt"],
                        "pred": q["pred"], "hit": int(bool(q["hit"])), "score": q["score"],
                        "latency_ms": round(float(t.get("total_ms", 0.0)), 1),
                    } for q, t in zip(res_u["qas"], res_u["telemetry"])]
                    rec["threedoor_exact_unif4"] = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": res_u["peak_vram_mb"], "qas": u4_qas}

                del pref_a
        finally:
            zoom_fn.close()
            del pages
            cleanup_cuda()

        done_map[did] = rec
        records.append(rec)
        if (idx + 1) % 1 == 0:
            parts = []
            for ak in ("native_bf16", "streamingllm_8k", "vstar_zoom_only", "threedoor_cachebase", "threedoor_exact_unif4", "threedoor_exact_main"):
                if ak in rec:
                    h = sum(int(bool(q["hit"])) for q in rec[ak]["qas"])
                    parts.append(f"{ak[:6]}={h}/{len(q_rows)}" + ("(OOM)" if rec[ak].get("oom") else ""))
            print(f"  [Doc {idx+1}/{len(target_docs)}] {did} ({n_pg}p, tok={rec.get('prefix_tokens',0)}) | " + " ".join(parts), flush=True)
            partial_path.write_text(json.dumps({"docs": list(done_map.values())}, indent=2), encoding="utf-8")

    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
    all_arms = ["native_bf16", "streamingllm_8k", "vstar_zoom_only", "threedoor_cachebase", "threedoor_exact_unif4", "threedoor_exact_main"]
    all_arms = [a for a in all_arms if any(a in r for r in records)]
    summary = _summarize_stage4(records, all_arms)
    out = {"summary": summary, "docs": records}
    save_json(OUT_DIR, "stage4_2d_full_1091.json", out)
    print("\n=== STAGE 4 SUMMARY ===", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_qa_hits"} for k, v in summary.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
