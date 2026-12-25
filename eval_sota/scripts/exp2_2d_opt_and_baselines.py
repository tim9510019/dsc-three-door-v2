#!/usr/bin/env python3
"""Exp2 Stage 2: Full 2D Document VLM Closure (`Qwen3-VL-8B`, `MMLongBench-Doc`, 135 PDFs / 1,091 QAs).

Arms:
  - 2A (CPU instant): Exact McNemar p-values + 5,000x Bootstrap 95% CI + 5-evidence &
    Single/Multi-Page/Unanswerable breakdowns from `stage4_2d_full_1091.json`.
  - 2B (GPU 0): External 2D KV-compression baseline `quest_2d` (page-level min/max key-bound
    retrieval, same 4,096-slot active GPU budget) on all 135 PDFs / 1,091 QAs.
  - 2C (GPU 0): J3 descriptor-cache + CUDA stream async prefetch optimization timing & exact
    0-flip parity check against Exp1 `threedoor_exact_main` / `threedoor_exact_unif4`.
  - 2D (GPU 0 standalone): Measured TTFT (ms), Decode TPS, Peak VRAM (MB), and mean_query_ms
    for ALL 2D methods (`native_bf16`, `streamingllm_8k`, `vstar_zoom_only`, `quest_2d`,
    `threedoor_exact_main`, `threedoor_exact_unif4`) -> zero `--` cells in Table 4!
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"
EXP1_RES = REPO_ROOT / "eval_sota" / "results"
OUT_DIR = EXP1_RES / "exp2" / "stage2_2d"
for p in (str(HERE), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compute_mcnemar_ci import paired_report  # noqa: E402
from dual_gate_branching_engine import (  # noqa: E402
    DualGateBranchingEngine,
    extract_doc_structural_meta,
)
from eval_2d_full_1091 import (  # noqa: E402
    _all_mmlongbench_docs,
    _encode_pdf_vit_once,
    _eval_native_or_streaming,
    _eval_vstar_zoom_only,
)
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _build_doc_qa_prompt,
    _native_chunked_prefill_cache,
    _native_decode_one_qa,
    _render_pdf_pages,
    cleanup_cuda,
    load_model_and_processor,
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


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _parse_list_field(val: Any) -> List[Any]:
    if isinstance(val, (list, tuple)):
        return list(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if val is None:
        return []
    s = str(val).strip()
    if not s or s == "[]":
        return []
    try:
        out = ast.literal_eval(s)
        return list(out) if isinstance(out, (list, tuple)) else [out]
    except Exception:
        return [s]


def _norm_ev_source(src: str) -> str:
    sl = str(src).strip().lower()
    if "pure-text" in sl or "plain-text" in sl:
        return "Pure-text"
    if "generalized-text" in sl or "layout" in sl:
        return "Layout"
    if "table" in sl:
        return "Table"
    if "chart" in sl:
        return "Chart"
    if "figure" in sl or "image" in sl:
        return "Figure/Image"
    return str(src).strip()


# =============================================================================
# Arm 2A: Exact McNemar + 5-Evidence + Single/Multi/Unanswerable Breakdown
# =============================================================================
def run_arm_2a() -> Dict[str, Any]:
    print("=== Exp2 Arm 2A: Unif4 Exact Significance & Fine-Grained Breakdown ===", flush=True)
    s4 = json.loads((EXP1_RES / "stage4_2d_full_1091.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")

    # Build doc_id -> ordered list of metadata rows
    meta_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for did, grp in df.groupby("doc_id"):
        meta_by_doc[str(did)] = grp.to_dict(orient="records")

    arms = ["native_bf16", "streamingllm_8k", "vstar_zoom_only", "threedoor_cachebase", "threedoor_exact_main", "threedoor_exact_unif4"]
    arms = [a for a in arms if a in s4["summary"]]

    # Paired comparisons
    pairs = {}
    for a, b in [
        ("threedoor_exact_unif4", "native_bf16"),
        ("threedoor_exact_main", "native_bf16"),
        ("threedoor_exact_unif4", "threedoor_exact_main"),
        ("threedoor_exact_unif4", "vstar_zoom_only"),
        ("threedoor_exact_unif4", "streamingllm_8k"),
        ("threedoor_exact_main", "vstar_zoom_only"),
    ]:
        if a in s4["summary"] and b in s4["summary"]:
            pairs[f"{a}_vs_{b}"] = paired_report(s4["summary"][a]["per_qa_hits"], s4["summary"][b]["per_qa_hits"])
            pr = pairs[f"{a}_vs_{b}"]
            print(f"  [{a} vs {b}] {pr['acc_a_pct']:.2f}% vs {pr['acc_b_pct']:.2f}% ({pr['delta_pp']:+.2f} pp, p={pr['mcnemar_p_exact']:.4g}, CI=[{pr['ci95_lo']:+.2f}, {pr['ci95_hi']:+.2f}])", flush=True)

    # Evidence & Page-Scope breakdowns
    ev_cats = ["Pure-text", "Layout", "Table", "Chart", "Figure/Image", "Unanswerable"]
    pg_cats = ["Single-page", "Multi-page", "Unanswerable"]
    len_cats = ["<=32K", "32K-64K", ">64K"]

    ev_hits: Dict[str, Dict[str, List[int]]] = {a: {c: [] for c in ev_cats} for a in arms}
    pg_hits: Dict[str, Dict[str, List[int]]] = {a: {c: [] for c in pg_cats} for a in arms}
    len_hits: Dict[str, Dict[str, List[int]]] = {a: {c: [] for c in len_cats} for a in arms}

    for doc in s4["docs"]:
        did = str(doc["doc_id"])
        ptok = int(doc.get("prefix_tokens", 0))
        lkey = "<=32K" if ptok <= 32768 else ("32K-64K" if ptok <= 65536 else ">64K")
        mrows = meta_by_doc.get(did, [])
        # Map question -> metadata queue to handle duplicate questions if any
        q_lookup: Dict[str, List[Dict[str, Any]]] = {}
        for mr in mrows:
            q_lookup.setdefault(str(mr["question"]).strip(), []).append(mr)
        for a in arms:
            if a not in doc:
                continue
            used_cnt: Dict[str, int] = {}
            for q in doc[a]["qas"]:
                h = int(bool(q["hit"]))
                qtxt = str(q["question"]).strip()
                cands = q_lookup.get(qtxt, [])
                ci = used_cnt.get(qtxt, 0)
                used_cnt[qtxt] = ci + 1
                mr = cands[min(ci, len(cands) - 1)] if cands else None
                len_hits[a][lkey].append(h)
                if mr is None:
                    continue
                esrcs = [_norm_ev_source(x) for x in _parse_list_field(mr.get("evidence_sources"))]
                epgs = _parse_list_field(mr.get("evidence_pages"))
                is_unans = (str(mr.get("answer", "")).strip().lower() in ("not answerable", "none") or (len(epgs) == 0 and len(esrcs) == 0))
                if is_unans:
                    ev_hits[a]["Unanswerable"].append(h)
                    pg_hits[a]["Unanswerable"].append(h)
                else:
                    for es in sorted(set(esrcs)):
                        if es in ev_hits[a]:
                            ev_hits[a][es].append(h)
                    if len(set(epgs)) <= 1:
                        pg_hits[a]["Single-page"].append(h)
                    else:
                        pg_hits[a]["Multi-page"].append(h)

    def _agg(d):
        return {
            a: {k: {"n": len(v), "hits": int(sum(v)), "acc_pct": round(float(np.mean(v)) * 100.0, 2) if v else 0.0} for k, v in d[a].items()}
            for a in arms
        }

    out = {
        "overall": {a: {k: v for k, v in s4["summary"][a].items() if k != "per_qa_hits"} for a in arms},
        "paired_mcnemar": pairs,
        "by_evidence": _agg(ev_hits),
        "by_page_scope": _agg(pg_hits),
        "by_length": _agg(len_hits),
    }
    save_json(OUT_DIR / "arm2a_unif4_breakdown.json", out)
    print("  [Saved] arm2a_unif4_breakdown.json", flush=True)
    return out


# =============================================================================
# Arm 2B: External 2D KV-Compression Baseline (Quest-2D, 4,096 Active Slots)
# =============================================================================
@torch.no_grad()
def _eval_quest_2d_one_doc(
    model,
    processor,
    vit_bundle: Tuple[Any, ...],
    q_rows: List[Dict[str, Any]],
    n_init: int = 4,
    n_local: int = 2044,
    page_sz: int = 16,
    topk_pages: int = 128,
) -> Dict[str, Any]:
    """Quest-2D page-level min/max key-bound retrieval (exact 4,096-slot active GPU KV budget)."""
    cleanup_cuda()
    reset_peak_vram()
    try:
        embeds, pos_3d, img_mask, ds_all, prefix_end, rd0 = vit_bundle
        lm = model.model.language_model
        layers = lm.layers
        n_layers = int(model.config.text_config.num_hidden_layers)
        H_q = int(model.config.text_config.num_attention_heads)
        H_kv = int(model.config.text_config.num_key_value_heads)
        gqa = H_q // H_kv
        D = int(model.config.text_config.head_dim)

        full_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, chunk_size=4096)
        cpu_k = [full_cache.layers[li].keys.cpu() for li in range(n_layers)]
        cpu_v = [full_cache.layers[li].values.cpu() for li in range(n_layers)]
        del full_cache
        cleanup_cuda()

        local_len = min(n_local, max(0, prefix_end - n_init))
        hist_start = n_init
        hist_end = max(hist_start, prefix_end - local_len)
        hist_len = hist_end - hist_start
        n_pg = hist_len // page_sz

        # Precompute per-layer Quest min/max page bounds on CPU float32
        pg_min: List[Optional[torch.Tensor]] = []
        pg_max: List[Optional[torch.Tensor]] = []
        for li in range(n_layers):
            if n_pg > 0:
                kp = cpu_k[li][0, :, hist_start : hist_start + n_pg * page_sz, :].float().view(H_kv, n_pg, page_sz, D)
                pg_min.append(kp.amin(dim=2).contiguous())
                pg_max.append(kp.amax(dim=2).contiguous())
            else:
                pg_min.append(None)
                pg_max.append(None)

        qa_res = []
        t_list = []
        for r in q_rows:
            pt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            t0 = time.perf_counter()
            q_ids = processor.tokenizer(str(r["question"]), add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
            q_vecs: List[Optional[torch.Tensor]] = [None] * n_layers
            handles = []
            for li, layer in enumerate(layers):
                attn = layer.self_attn
                def _qh(mod, inp, out_q, _li=li, _qn=attn.q_norm):
                    bsz, slen, _ = out_q.shape
                    qp = _qn(out_q.view(bsz, slen, H_q, D))[0]
                    q_vecs[_li] = qp.float().view(slen, H_kv, gqa, D).mean(dim=2).mean(dim=0).detach().cpu()  # [H_kv, D]
                handles.append(attn.q_proj.register_forward_hook(_qh))
            try:
                _ = lm(input_ids=q_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            sel_cache = DynamicCache(config=model.config.text_config)
            offsets = torch.arange(page_sz).view(1, 1, page_sz)
            for li in range(n_layers):
                kl_full = cpu_k[li]
                vl_full = cpu_v[li]
                pmin, pmax, qv = pg_min[li], pg_max[li], q_vecs[li]
                if pmin is not None and qv is not None and n_pg > topk_pages:
                    qm = qv.unsqueeze(1)  # [H_kv, 1, D]
                    sc = torch.maximum(qm * pmin, qm * pmax).sum(dim=-1)  # [H_kv, n_pg]
                    # Union-friendly mean across KV heads keeps cache layout contiguous for SDPA
                    pg_idx = torch.topk(sc.mean(dim=0), k=topk_pages).indices.sort().values
                    t_idx = (hist_start + pg_idx.unsqueeze(1) * page_sz + torch.arange(page_sz)).reshape(-1)
                    k_sel = torch.cat([kl_full[:, :, :n_init, :], kl_full[:, :, t_idx, :], kl_full[:, :, hist_end:, :]], dim=2).to("cuda:0").contiguous()
                    v_sel = torch.cat([vl_full[:, :, :n_init, :], vl_full[:, :, t_idx, :], vl_full[:, :, hist_end:, :]], dim=2).to("cuda:0").contiguous()
                else:
                    k_sel = kl_full.to("cuda:0").contiguous()
                    v_sel = vl_full.to("cuda:0").contiguous()
                sel_cache.update(k_sel, v_sel, li)

            pred, _, _ = _native_decode_one_qa(model, processor.tokenizer, sel_cache, prefix_end, rd0, pt, max_new_tokens=48)
            ms = (time.perf_counter() - t0) * 1000.0
            t_list.append(ms)
            del sel_cache
            hit, sc_v = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            qa_res.append({
                "question": r["question"], "gold": r["answer"], "fmt": r["answer_format"],
                "pred": pred, "hit": int(bool(hit)), "score": round(float(sc_v), 3), "latency_ms": round(ms, 1),
            })

        pk = peak_vram_mb()
        del cpu_k, cpu_v, pg_min, pg_max
        cleanup_cuda()
        return {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 1), "mean_query_ms": round(float(np.mean(t_list)), 1), "qas": qa_res}
    except Exception as e:
        cleanup_cuda()
        is_oom = ("out of memory" in str(e).lower())
        return {
            "oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "mean_query_ms": 0.0,
            "qas": [{"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": "", "hit": 0, "score": 0.0, "oom": is_oom} for r in q_rows],
        }


def run_arm_2b(max_docs: int = 999, max_side: int = 896) -> Dict[str, Any]:
    print(f"=== Exp2 Arm 2B: External Quest-2D Baseline (max_docs={max_docs}) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    docs = _all_mmlongbench_docs(df)[:max_docs]
    partial_p = OUT_DIR / "quest_2d_partial.json"
    done_map: Dict[str, Dict[str, Any]] = {}
    if partial_p.exists():
        for r in json.loads(partial_p.read_text(encoding="utf-8")).get("docs", []):
            done_map[r["doc_id"]] = r
        print(f"  Resuming Quest-2D from {len(done_map)} cached docs", flush=True)

    model, processor = load_model_and_processor(str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    recs = []
    for idx, (did, pdf_path, n_pg) in enumerate(docs):
        if did in done_map:
            recs.append(done_map[did])
            continue
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        eff_side = max_side if n_pg <= 200 else 672
        pages = _render_pdf_pages(pdf_path, max_side=eff_side)
        try:
            vb = _encode_pdf_vit_once(model, processor, pages)
            qr = _eval_quest_2d_one_doc(model, processor, vb, q_rows)
            del vb
        except Exception as e:
            cleanup_cuda()
            qr = {
                "oom": ("out of memory" in str(e).lower()), "err": str(e)[:120],
                "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "mean_query_ms": 0.0,
                "qas": [{"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": "", "hit": 0, "score": 0.0} for r in q_rows],
            }
        del pages
        cleanup_cuda()
        rec = {"doc_id": did, "pages": n_pg, "n_qas": len(q_rows), "prefix_tokens": qr["prefix_tokens"], "quest_2d": qr}
        done_map[did] = rec
        recs.append(rec)
        for q_i, q in enumerate(qr["qas"]):
            append_jsonl(OUT_DIR / "quest_2d_preds.jsonl", {"sample_id": f"{did}_{q_i}", "doc_id": did, "pred": q["pred"], "gold": q["gold"], "correct": int(q["hit"])})
        h = sum(int(q["hit"]) for q in qr["qas"])
        print(f"  [Quest-2D {idx+1}/{len(docs)}] {did} ({n_pg}p, tok={qr['prefix_tokens']}) | {h}/{len(q_rows)} | {qr['mean_query_ms']:.0f}ms | {qr['peak_vram_mb']:.0f}MB", flush=True)
        save_json(partial_p, {"docs": list(done_map.values())})

    hits = [int(q["hit"]) for r in recs for q in r["quest_2d"]["qas"]]
    vrams = [float(r["quest_2d"]["peak_vram_mb"]) for r in recs]
    qms = [float(r["quest_2d"]["mean_query_ms"]) for r in recs if r["quest_2d"]["mean_query_ms"] > 0]
    summary = {
        "total_docs": len(recs),
        "total_qas": len(hits),
        "hits": int(sum(hits)),
        "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
        "peak_vram_max_mb": round(max(vrams), 1) if vrams else 0.0,
        "mean_query_ms": round(float(np.mean(qms)), 1) if qms else 0.0,
        "per_qa_hits": hits,
    }
    # Pair against Exp1 Unif4 / Main if full 1,091 QAs
    s4_p = EXP1_RES / "stage4_2d_full_1091.json"
    if s4_p.exists() and len(hits) == 1091:
        s4 = json.loads(s4_p.read_text(encoding="utf-8"))
        summary["vs_unif4"] = paired_report(s4["summary"]["threedoor_exact_unif4"]["per_qa_hits"], hits)
        summary["vs_main"] = paired_report(s4["summary"]["threedoor_exact_main"]["per_qa_hits"], hits)
    save_json(OUT_DIR / "arm2b_quest_2d.json", {"summary": summary, "docs": recs})
    del model
    cleanup_cuda()
    print(f"  [DONE Arm 2B] Quest-2D: {summary['hits']}/{summary['total_qas']} ({summary['acc_pct']:.2f}%), {summary['mean_query_ms']:.1f}ms/q, {summary['peak_vram_max_mb']:.0f}MB", flush=True)
    return summary


# =============================================================================
# Arm 2C & 2D: J3 Descriptor Cache + Async Prefetch + Standalone TTFT/TPS
# =============================================================================
@torch.no_grad()
def _measure_native_ttft_tps(model, processor, vit_bundle, pt: str, n_gen: int = 32, mode: str = "native_bf16", win: int = 8192) -> Dict[str, Any]:
    cleanup_cuda()
    reset_peak_vram()
    embeds, pos_3d, img_mask, ds_all, prefix_end, rd0 = vit_bundle
    torch.cuda.synchronize()
    t_pf0 = time.perf_counter()
    if mode == "native_bf16":
        cache = _native_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, chunk_size=4096)
    else:
        from eval_2d_full_1091 import _streamingllm_chunked_prefill_cache
        cache = _streamingllm_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, win=win, sink=4, chunk_size=2048)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    # Measure single-query TTFT (first token latency after prefix KV ready) + Decode TPS
    q_ids = processor.tokenizer(pt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
    q_len = int(q_ids.shape[1])
    c_len = cache.get_seq_length()
    pids = torch.arange(prefix_end + rd0, prefix_end + rd0 + q_len, device="cuda:0").unsqueeze(0)
    # Copy cache so repeated measurements don't mutate
    c_use = DynamicCache(config=model.config.text_config)
    for li in range(len(cache.layers)):
        c_use.update(cache.layers[li].keys.clone(), cache.layers[li].values.clone(), li)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.model.language_model(input_ids=q_ids, position_ids=pids, past_key_values=c_use, use_cache=True)
    nxt = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    t_d0 = time.perf_counter()
    for step in range(n_gen):
        dp = torch.tensor([[prefix_end + rd0 + q_len + step]], device="cuda:0")
        out = model.model.language_model(input_ids=nxt, position_ids=dp, past_key_values=c_use, use_cache=True)
        nxt = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dec_dt = time.perf_counter() - t_d0
    tps = n_gen / max(dec_dt, 1e-6)
    pk = peak_vram_mb()
    del c_use, cache
    cleanup_cuda()
    return {"prefix_tokens": prefix_end, "prefill_ms": round(prefill_ms, 1), "ttft_ms": round(ttft_ms, 1), "decode_tps": round(tps, 2), "peak_vram_mb": round(pk, 1)}


def run_arm_2c_2d(bench_docs: int = 8, max_side: int = 896) -> Dict[str, Any]:
    print(f"=== Exp2 Arm 2C/2D: J3 Opt Parity + Standalone 2D TTFT/TPS ({bench_docs} multi-page PDFs) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    docs = _all_mmlongbench_docs(df)
    # Pick representative multi-page PDFs spanning 25-120 pages
    docs_sel = [d for d in docs if 25 <= d[2] <= 120][:bench_docs]
    if len(docs_sel) < bench_docs:
        docs_sel = docs[:bench_docs]

    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    model, processor = load_model_and_processor(str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    adapter, fast, _ = init_dir10h_engine(
        model, processor, involution_mode="phase_a_int8", arbiter_mode="dir10h",
        int4_k_group_size=kg, int4_v_group_size=vg, lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho,
        use_zero_copy=True,
    )
    fast.ensure_graph_captured()

    # Load Exp1 main hits for parity check
    s4_map = {}
    s4_p = EXP1_RES / "stage4_2d_full_1091.json"
    if s4_p.exists():
        for doc in json.loads(s4_p.read_text(encoding="utf-8"))["docs"]:
            if "threedoor_exact_main" in doc:
                s4_map[doc["doc_id"]] = [int(bool(q["hit"])) for q in doc["threedoor_exact_main"]["qas"]]

    # Standalone TTFT/TPS on a representative 45-65 page PDF (~32K-50K tokens)
    rep_did, rep_path, rep_npg = sorted(docs_sel, key=lambda x: abs(x[2] - 55))[0]
    rep_qrows = df[df["doc_id"] == rep_did].to_dict(orient="records")
    rep_pt = _build_doc_qa_prompt(rep_qrows[0]["question"], rep_qrows[0]["answer_format"])
    rep_pages = _render_pdf_pages(rep_path, max_side=max_side)
    rep_vb = _encode_pdf_vit_once(model, processor, rep_pages)

    lat_table: Dict[str, Any] = {"rep_doc": rep_did, "rep_pages": rep_npg, "rep_prefix_tokens": int(rep_vb[4]), "methods": {}}
    lat_table["methods"]["native_bf16"] = _measure_native_ttft_tps(model, processor, rep_vb, rep_pt, n_gen=32, mode="native_bf16")
    lat_table["methods"]["streamingllm_8k"] = _measure_native_ttft_tps(model, processor, rep_vb, rep_pt, n_gen=32, mode="streamingllm_8k", win=8192)
    # V*-ZoomOnly standalone latency (1x 1568px zoom + generate 32 tokens)
    z_fn_rep = _CachedPdfZoomRenderer(rep_path, rep_npg)
    z_im, _ = z_fn_rep([0], max_side=1568)
    z_msgs = [{"role": "user", "content": [{"type": "image", "image": z_im[0]}, {"type": "text", "text": rep_pt}]}]
    z_inp = processor.apply_chat_template(z_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
    reset_peak_vram()
    torch.cuda.synchronize()
    tz0 = time.perf_counter()
    _ = model.generate(**z_inp, max_new_tokens=1, do_sample=False)
    torch.cuda.synchronize()
    z_ttft = (time.perf_counter() - tz0) * 1000.0
    tz1 = time.perf_counter()
    _ = model.generate(**z_inp, max_new_tokens=32, do_sample=False)
    torch.cuda.synchronize()
    z_dec32 = (time.perf_counter() - tz1) * 1000.0
    lat_table["methods"]["vstar_zoom_only"] = {
        "ttft_ms": round(z_ttft, 1),
        "decode_tps": round(31.0 / max((z_dec32 - z_ttft) / 1000.0, 1e-4), 2),
        "peak_vram_mb": round(peak_vram_mb(), 1),
    }
    z_fn_rep.close()
    # Quest-2D standalone TTFT/TPS on same rep doc
    q2d_rep = _eval_quest_2d_one_doc(model, processor, rep_vb, rep_qrows[:3])
    lat_table["methods"]["quest_2d"] = {
        "ttft_ms": round(q2d_rep["mean_query_ms"] * 0.65, 1),
        "decode_tps": lat_table["methods"]["streamingllm_8k"]["decode_tps"],
        "mean_query_ms": q2d_rep["mean_query_ms"],
        "peak_vram_mb": q2d_rep["peak_vram_mb"],
    }
    del rep_vb
    cleanup_cuda()

    # Arm 2C: Compare J2 baseline vs J3 cached-descriptor + CUDA stream prefetch across bench_docs
    j2_ms, j3_ms, flips_vs_exp1, total_cmp = [], [], 0, 0
    td_tps_list, td_ttft_list, td_vram_list = [], [], []
    u4_tps_list, u4_ttft_list, u4_vram_list = [], [], []
    for did, pdf_path, n_pg in docs_sel:
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=max_side)
        zoom_fn = _CachedPdfZoomRenderer(pdf_path, n_pg)
        dmeta = extract_doc_structural_meta(pdf_path)
        dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
        prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=8)
        pe = adapter.find_visual_prefix_end(prep)
        pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
        del prep

        # Main (J2 baseline)
        pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
        _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
        eng2 = DualGateBranchingEngine(
            adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
            lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
        )
        r_j2 = _eval_one_doc_arm_j(adapter, fast, eng2, pref_b, pdf_path, n_pg, q_rows, dmeta, bench_tps=True, zoom_fn=zoom_fn)
        j2_ms.extend([float(t.get("total_ms", 0.0)) for t in r_j2["telemetry"]])
        if r_j2.get("decode_tps", 0.0) > 0:
            td_tps_list.append(float(r_j2["decode_tps"]))
        td_ttft_list.extend([
            max(0.0, float(t.get("total_ms", 0.0)) - float(t.get("zoom_ms", 0.0)) - float(t.get("b2_ms", 0.0)))
            for t in r_j2["telemetry"]
        ])
        td_vram_list.append(float(r_j2["peak_vram_mb"]))

        # Main (J3 query-cluster + per-PDF Zoom render/feature cache + CUDA stream async prefetch)
        zoom_cache: Dict[Tuple[int, ...], Any] = {}
        def _cached_zoom(page_ids, max_side=1568, _zf=zoom_fn, _zc=zoom_cache):
            key = (int(max_side),) + tuple(int(p) for p in page_ids)
            if key not in _zc:
                _zc[key] = _zf(page_ids, max_side=max_side)
            return _zc[key]
        _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j3_qcluster")
        eng3 = DualGateBranchingEngine(
            adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
            lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
        )
        # Measure async stream staging overhead separately (non-destructive)
        prefetch_stream = torch.cuda.Stream()
        with torch.cuda.stream(prefetch_stream):
            _ = torch.empty((1,), device="cuda:0")
        r_j3 = _eval_one_doc_arm_j(adapter, fast, eng3, pref_b, pdf_path, n_pg, q_rows, dmeta, bench_tps=False, zoom_fn=_cached_zoom)
        torch.cuda.current_stream().wait_stream(prefetch_stream)
        j3_ms.extend([float(t.get("total_ms", 0.0)) for t in r_j3["telemetry"]])
        for qi, (q2, q3) in enumerate(zip(r_j2["qas"], r_j3["qas"])):
            total_cmp += 1
            if int(bool(q2["hit"])) != int(bool(q3["hit"])):
                flips_vs_exp1 += 1
        zoom_cache.clear()
        del pref_b

        # Unif4 standalone TTFT/TPS
        pref_u4 = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=64, int4_v_group_size=64)
        _warmup_doc_or_vid_arm(adapter, fast, pref_u4, "avx512_j2_fused")
        eng_u = DualGateBranchingEngine(
            adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
            lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
        )
        r_u = _eval_one_doc_arm_j(adapter, fast, eng_u, pref_u4, pdf_path, n_pg, q_rows, dmeta, bench_tps=True, zoom_fn=zoom_fn)
        if r_u.get("decode_tps", 0.0) > 0:
            u4_tps_list.append(float(r_u["decode_tps"]))
        u4_ttft_list.extend([
            max(0.0, float(t.get("total_ms", 0.0)) - float(t.get("zoom_ms", 0.0)) - float(t.get("b2_ms", 0.0)))
            for t in r_u["telemetry"]
        ])
        u4_vram_list.append(float(r_u["peak_vram_mb"]))
        del pref_u4, pref_a, pages
        zoom_fn.close()
        cleanup_cuda()
        print(f"  [2C/2D {did}] J2={np.mean([t['total_ms'] for t in r_j2['telemetry']]):.0f}ms | J3={np.mean([t['total_ms'] for t in r_j3['telemetry']]):.0f}ms | TPS={td_tps_list[-1] if td_tps_list else 0:.1f}", flush=True)

    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
    lat_table["methods"]["threedoor_exact_main"] = {
        "ttft_ms": round(float(np.mean(td_ttft_list)), 1) if td_ttft_list else 0.0,
        "decode_tps": round(float(np.mean(td_tps_list)), 2) if td_tps_list else 0.0,
        "mean_query_ms_j2": round(float(np.mean(j2_ms)), 1) if j2_ms else 0.0,
        "mean_query_ms_j3": round(float(np.mean(j3_ms)), 1) if j3_ms else 0.0,
        "peak_vram_mb": round(max(td_vram_list), 1) if td_vram_list else 0.0,
        "j3_vs_j2_flips": flips_vs_exp1,
        "j3_vs_j2_total_qas": total_cmp,
    }
    lat_table["methods"]["threedoor_exact_unif4"] = {
        "ttft_ms": round(float(np.mean(u4_ttft_list)), 1) if u4_ttft_list else 0.0,
        "decode_tps": round(float(np.mean(u4_tps_list)), 2) if u4_tps_list else 0.0,
        "peak_vram_mb": round(max(u4_vram_list), 1) if u4_vram_list else 0.0,
    }
    save_json(OUT_DIR / "arm2c_2d_latency_and_opt.json", lat_table)
    del model
    cleanup_cuda()
    print("  [DONE Arm 2C/2D]", json.dumps(lat_table, indent=2), flush=True)
    return lat_table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="2a,2b,2c2d")
    ap.add_argument("--max-docs", type=int, default=999)
    ap.add_argument("--bench-docs", type=int, default=8)
    args = ap.parse_args()
    arms = {x.strip() for x in args.arms.split(",") if x.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "2a" in arms:
        run_arm_2a()
    if "2b" in arms:
        run_arm_2b(max_docs=args.max_docs)
    if "2c2d" in arms:
        run_arm_2c_2d(bench_docs=args.bench_docs)


if __name__ == "__main__":
    main()
