#!/usr/bin/env python3
"""Exp1 Stage 5: Full 3D Video-MME Long (300 videos / 900 QAs, shared w/o sub & w/ sub) + Faithful ReKV.

Runs strictly on single GPU 0 (`CUDA_VISIBLE_DEVICES=0`) with incremental resume checkpointing.
Arms:
  - native_bf16_32f      : Native BF16 uniform 32f (matches standard Video-MME baseline)
  - rekv_384f            : Faithful ReKV streaming block-level pre-RoPE K-centroid retrieval
                           (eval_sota/repos/ReKV/model/attention/kv_cache_manager.py:422-469)
  - threedoor_exact_g64  : Dir 10j J2 AVX-512 with uniform g=64 INT4
  - threedoor_exact_main : Dir 10j Final (J2 AVX-512 + K128_V128 + H0 zero-copy + Dual-Gate)

By default (`--both-sub-modes`), prefills EACH video ONCE per arm and evaluates BOTH
`w/o sub` and `w/ sub` (SRT injection) on that exact prefilled KV state, writing:
  - eval_sota/results/stage5_3d_full_900_wo_sub.json
  - eval_sota/results/stage5_3d_full_900_with_sub.json

With `--dense-scaling`, also runs 6-video dense 1024f & 1900f J2 vs J3 (alpha=1.0, top_m=8192):
  - eval_sota/results/stage5_3d_dense_1024_1900.json
"""
from __future__ import annotations

import argparse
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
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"
OUT_DIR = REPO_ROOT / "eval_sota" / "results"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dual_gate_branching_engine import DualGateBranchingEngine  # noqa: E402
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _build_videomme_prompt,
    _decode_video_uniform_frames,
    _extract_mc_choice,
    _native_chunked_prefill_cache,
    _native_decode_one_qa,
    cleanup_cuda,
    load_model_and_processor,
    save_json,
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


import re

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "this", "that", "these", "those",
    "what", "which", "who", "when", "where", "why", "how", "does", "did", "do",
    "and", "or", "not", "it", "its", "as", "into", "about", "video", "following",
}
SUBTITLE_POLICY = "top_6_lexical_cues_max900chars"


def _load_srt_cues(vid_id: str) -> List[str]:
    sub_root = REPO_ROOT / "data" / "videomme" / "subtitle"
    matches = list(sub_root.rglob(f"{vid_id}.srt"))
    if not matches:
        return []
    raw = matches[0].read_text(encoding="utf-8", errors="ignore")
    cues: List[str] = []
    cur: List[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            if cur:
                cues.append(" ".join(cur))
                cur = []
            continue
        if s.isdigit() or "-->" in s:
            continue
        cur.append(s)
    if cur:
        cues.append(" ".join(cur))
    return cues


def _select_relevant_subtitles(
    cues: List[str],
    question: str,
    options: Sequence[str],
    max_cues: int = 6,
    max_chars: int = 900,
) -> str:
    if not cues:
        return ""
    q_toks = {
        w for w in re.findall(r"[a-z0-9]+", (str(question) + " " + " ".join(str(o) for o in options)).lower())
        if len(w) >= 2 and w not in _STOPWORDS
    }
    scored = []
    for idx, c in enumerate(cues):
        c_toks = set(re.findall(r"[a-z0-9]+", c.lower()))
        ov = len(q_toks & c_toks)
        scored.append((ov, idx))
    if any(ov > 0 for ov, _ in scored):
        top = sorted(scored, key=lambda x: (-x[0], x[1]))[:max_cues]
        chosen_idx = sorted(i for _, i in top)
    else:
        n = min(max_cues, len(cues))
        chosen_idx = [int(round(i * (len(cues) - 1) / max(1, n - 1))) for i in range(n)]
    picked = []
    total_len = 0
    for i in chosen_idx:
        seg = cues[i].strip()
        if not seg:
            continue
        add_len = len(seg) + (3 if picked else 0)
        if total_len + add_len > max_chars:
            rem = max_chars - total_len - (3 if picked else 0)
            if rem >= 24:
                picked.append(seg[:rem].rstrip())
            break
        picked.append(seg)
        total_len += add_len
    return " | ".join(picked)


def _make_sub_rows(q_rows: List[Dict[str, Any]], cues: List[str]) -> List[Dict[str, Any]]:
    if not cues:
        return q_rows
    out = []
    for r in q_rows:
        ex = _select_relevant_subtitles(cues, r["question"], r["options"], max_cues=6, max_chars=900)
        if ex:
            out.append({**r, "question": f"Relevant subtitles: {ex}\n{r['question']}", "_orig_question": r["question"]})
        else:
            out.append({**r, "_orig_question": r["question"]})
    return out


@torch.no_grad()
def _encode_video_vit_once(model, processor, frames):
    dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
    inp = processor.apply_chat_template(dummy_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = inp["input_ids"][0]
    ve = torch.nonzero(ids == 151653, as_tuple=False).squeeze(-1)
    prefix_end = int(ve[-1].item()) + 1 if ve.numel() > 0 else int(ids.shape[0])

    prefix_ids = inp["input_ids"][:, :prefix_end].to("cuda:0")
    prefix_mm = inp["mm_token_type_ids"][:, :prefix_end].to("cuda:0")
    vid_grid = inp["video_grid_thw"].to("cuda:0")
    pos_3d, rope_deltas = model.model.get_rope_index(prefix_ids, prefix_mm, video_grid_thw=vid_grid)
    rd0 = int(rope_deltas.view(-1)[0].item())

    vis_dtype = model.model.visual.dtype
    pvv = inp["pixel_values_videos"]
    v_embs, ds_chunks = [], [[] for _ in range(len(model.model.visual.deepstack_visual_indexes))]
    pv_off = 0
    for s in range(0, int(vid_grid.shape[0]), 16):
        e = min(int(vid_grid.shape[0]), s + 16)
        g_c = vid_grid[s:e]
        np_c = int((g_c[:, 0] * g_c[:, 1] * g_c[:, 2]).sum().item())
        vo = model.model.visual(pvv[pv_off : pv_off + np_c].to("cuda:0", dtype=vis_dtype), grid_thw=g_c, return_dict=True)
        pv_off += np_c
        v_embs.append(vo.pooler_output)
        for di, df in enumerate(vo.deepstack_features):
            ds_chunks[di].append(df)
        del vo
    emb_all = torch.cat(v_embs, dim=0)
    ds_all = [torch.cat(ch, dim=0) for ch in ds_chunks]
    del v_embs, ds_chunks, prefix_mm, vid_grid

    embeds = model.get_input_embeddings()(prefix_ids)
    vis_mask = (prefix_ids == model.config.video_token_id)
    embeds[vis_mask] = emb_all.to(embeds.dtype)
    del emb_all, prefix_ids, inp
    return embeds, pos_3d, vis_mask, ds_all, prefix_end, rd0


@torch.no_grad()
def _eval_native_32f_both(
    model,
    processor,
    frames32,
    q_rows_wo: List[Dict[str, Any]],
    q_rows_with: List[Dict[str, Any]],
    both_sub: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    cleanup_cuda()
    reset_peak_vram()
    try:
        embeds, pos_3d, vis_mask, ds_all, prefix_end, rd0 = _encode_video_vit_once(model, processor, frames32)
        base_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, vis_mask, ds_all, prefix_end, chunk_size=4096)
        del embeds, pos_3d, vis_mask, ds_all
        cleanup_cuda()

        def _score(rows):
            qas = []
            for r in rows:
                pt = _build_videomme_prompt(r["question"], r["options"])
                pred, _, _ = _native_decode_one_qa(model, processor.tokenizer, base_cache, prefix_end, rd0, pt, max_new_tokens=16)
                ch = _extract_mc_choice(pred)
                hit = int(ch == str(r["answer"]).strip().upper())
                qas.append({"question": r["question"], "gold": r["answer"], "pred": pred, "choice": ch, "hit": hit, "task_type": str(r["task_type"])})
            return qas

        qas_wo = _score(q_rows_wo)
        qas_wi = _score(q_rows_with) if both_sub else None
        pk = peak_vram_mb()
        del base_cache
        cleanup_cuda()
        r_wo = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 1), "qas": qas_wo}
        r_wi = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 1), "qas": qas_wi} if both_sub else None
        return r_wo, r_wi
    except Exception as e:
        cleanup_cuda()
        is_oom = "out of memory" in str(e).lower()
        mk = lambda rows: {"oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "qas": [{"question": r["question"], "gold": r["answer"], "hit": 0, "task_type": str(r["task_type"])} for r in rows]}
        return mk(q_rows_wo), (mk(q_rows_with) if both_sub else None)


@torch.no_grad()
def _eval_rekv_block_retrieval_both(
    model,
    processor,
    frames,
    q_rows_wo: List[Dict[str, Any]],
    q_rows_with: List[Dict[str, Any]],
    both_sub: bool = True,
    n_init: int = 4,
    n_local: int = 4096,
    block_sz: int = 128,
    topk_blocks: int = 32,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Faithful ReKV streaming block-level KV retrieval (Becomebright/ReKV ICLR'25).

    Matches `eval_sota/repos/ReKV/model/attention/kv_cache_manager.py:422-469`:
      1. Hooks each layer's pre-RoPE `self_attn.k_proj` (with Qwen3-VL `k_norm`) during
         chunked prefill, storing mean representative key centroids `block_k[li]` per
         `block_sz=128` tokens (`[n_blk, H_kv * D]`).
      2. Per query, runs a lightweight question-only forward (no past KV, ~2 ms) hooking
         each layer's `self_attn.q_proj` (with `q_norm`), averages across GQA group and
         query tokens (`[H_kv * D]`), computes dot-product against `block_k[li]`, selects
         `topk_blocks=32` (4,096 tokens) + `n_init=4` + `n_local=4096` recent window.
    """
    cleanup_cuda()
    reset_peak_vram()
    try:
        embeds, pos_3d, vis_mask, ds_all, prefix_end, rd0 = _encode_video_vit_once(model, processor, frames)
        lm = model.model.language_model
        layers = lm.layers
        n_layers = int(model.config.text_config.num_hidden_layers)
        H_q = int(model.config.text_config.num_attention_heads)
        H_kv = int(model.config.text_config.num_key_value_heads)
        gqa = H_q // H_kv
        D = int(model.config.text_config.head_dim)

        # Hook pre-RoPE k_proj + k_norm per layer to build authentic ReKV block centroids on CPU
        pre_k_chunks: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
        handles = []
        for li, layer in enumerate(layers):
            attn = layer.self_attn
            def _k_hook(mod, inp, out_k, _li=li, _kn=attn.k_norm):
                bsz, slen, _ = out_k.shape
                kp = _kn(out_k.view(bsz, slen, H_kv, D))[0]  # [slen, H_kv, D]
                pre_k_chunks[_li].append(kp.detach().cpu().to(torch.float16))
            handles.append(attn.k_proj.register_forward_hook(_k_hook))

        try:
            full_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, vis_mask, ds_all, prefix_end, chunk_size=4096)
        finally:
            for h in handles:
                h.remove()

        cpu_k = [full_cache.layers[li].keys.cpu() for li in range(n_layers)]
        cpu_v = [full_cache.layers[li].values.cpu() for li in range(n_layers)]
        del full_cache, embeds, ds_all, vis_mask, pos_3d
        cleanup_cuda()

        local_len = min(n_local, max(0, prefix_end - n_init))
        hist_start = n_init
        hist_end = max(hist_start, prefix_end - local_len)
        hist_len = hist_end - hist_start
        n_blk = hist_len // block_sz

        # Build representative mean key centroids [n_blk, H_kv * D] per layer (CPU float32)
        block_k: List[Optional[torch.Tensor]] = []
        for li in range(n_layers):
            k_all = torch.cat(pre_k_chunks[li], dim=0)  # [prefix_end, H_kv, D]
            pre_k_chunks[li].clear()
            if n_blk > 0:
                kb = k_all[hist_start : hist_start + n_blk * block_sz].float().view(n_blk, block_sz, H_kv * D)
                block_k.append(kb.mean(dim=1).contiguous())  # [n_blk, H_kv * D]
            else:
                block_k.append(None)
            del k_all
        del pre_k_chunks

        def _score_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            qas = []
            for r in rows:
                pt = _build_videomme_prompt(r["question"], r["options"])
                # Faithful ReKV query-token forward (question only, no past KV) hooking q_proj + q_norm
                q_text_only = r.get("_orig_question", r["question"])
                q_ids = processor.tokenizer(q_text_only, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
                q_vecs: List[Optional[torch.Tensor]] = [None] * n_layers
                q_handles = []
                for li, layer in enumerate(layers):
                    attn = layer.self_attn
                    def _q_hook(mod, inp, out_q, _li=li, _qn=attn.q_norm):
                        bsz, slen, _ = out_q.shape
                        qp = _qn(out_q.view(bsz, slen, H_q, D))[0]  # [slen, H_q, D]
                        qg = qp.float().view(slen, H_kv, gqa, D).mean(dim=2).mean(dim=0)  # [H_kv, D]
                        q_vecs[_li] = qg.reshape(-1).detach().cpu()  # [H_kv * D]
                    q_handles.append(attn.q_proj.register_forward_hook(_q_hook))
                try:
                    _ = lm(input_ids=q_ids, use_cache=False)
                finally:
                    for h in q_handles:
                        h.remove()

                sel_cache = DynamicCache(config=model.config.text_config)
                for li in range(n_layers):
                    kl_full = cpu_k[li]
                    vl_full = cpu_v[li]
                    bk = block_k[li]
                    qv = q_vecs[li]
                    if bk is not None and qv is not None and n_blk > topk_blocks:
                        logits = bk @ qv  # [n_blk] (exact ReKV dot product!)
                        top_b = torch.topk(logits, k=topk_blocks).indices.sort().values
                        idx_t = (hist_start + top_b.unsqueeze(1) * block_sz + torch.arange(block_sz)).reshape(-1)
                        k_parts = [kl_full[:, :, :n_init, :], kl_full[:, :, idx_t, :], kl_full[:, :, hist_end:, :]]
                        v_parts = [vl_full[:, :, :n_init, :], vl_full[:, :, idx_t, :], vl_full[:, :, hist_end:, :]]
                        k_sel = torch.cat(k_parts, dim=2).to("cuda:0").contiguous()
                        v_sel = torch.cat(v_parts, dim=2).to("cuda:0").contiguous()
                    else:
                        k_sel = kl_full.to("cuda:0").contiguous()
                        v_sel = vl_full.to("cuda:0").contiguous()
                    sel_cache.update(k_sel, v_sel, li)

                pred, _, _ = _native_decode_one_qa(model, processor.tokenizer, sel_cache, prefix_end, rd0, pt, max_new_tokens=16)
                ch = _extract_mc_choice(pred)
                hit = int(ch == str(r["answer"]).strip().upper())
                qas.append({"question": r["question"], "gold": r["answer"], "pred": pred, "choice": ch, "hit": hit, "task_type": str(r["task_type"])})
                del sel_cache
            return qas

        qas_wo = _score_rows(q_rows_wo)
        qas_wi = _score_rows(q_rows_with) if both_sub else None
        pk = peak_vram_mb()
        del cpu_k, cpu_v, block_k
        cleanup_cuda()
        r_wo = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 1), "qas": qas_wo}
        r_wi = {"oom": False, "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 1), "qas": qas_wi} if both_sub else None
        return r_wo, r_wi
    except Exception as e:
        cleanup_cuda()
        is_oom = "out of memory" in str(e).lower()
        mk = lambda rows: {"oom": is_oom, "err": str(e)[:120], "prefix_tokens": 0, "peak_vram_mb": round(peak_vram_mb(), 1), "qas": [{"question": r["question"], "gold": r["answer"], "hit": 0, "task_type": str(r["task_type"])} for r in rows]}
        return mk(q_rows_wo), (mk(q_rows_with) if both_sub else None)


def _summarize_stage5(recs: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a in arms:
        hits, vrams, scan_ms = [], [], []
        by_task: Dict[str, List[int]] = {}
        for r in recs:
            if a not in r:
                continue
            vrams.append(float(r[a].get("peak_vram_mb", 0.0)))
            if r[a].get("mean_e1_scan_ms"):
                scan_ms.append(float(r[a]["mean_e1_scan_ms"]))
            for q in r[a]["qas"]:
                h = int(bool(q["hit"]))
                hits.append(h)
                by_task.setdefault(str(q.get("task_type", "unknown")), []).append(h)
        out[a] = {
            "total_qas": len(hits),
            "hits": int(sum(hits)),
            "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
            "by_task": {k: round(float(np.mean(v)) * 100.0, 2) for k, v in sorted(by_task.items())},
            "peak_vram_max_mb": round(max(vrams), 1) if vrams else 0.0,
            "mean_e1_scan_ms": round(float(np.mean(scan_ms)), 1) if scan_ms else 0.0,
            "per_qa_hits": hits,
        }
    return out


def _run_dense_scaling(adapter, fast, sub_long: pd.DataFrame, avail: Dict[str, Path], long_vids: List[str], lam_ortho: float, tau_ortho: float) -> None:
    """6-video dense 1024f & 1900f J2 vs J3 (alpha=1.0, top_m=8192) verification."""
    print("\n=== Stage 5 Dense Scaling: 6 videos x {1024f, 1900f} J2 vs J3 ===", flush=True)
    dense_vids = long_vids[:6]
    out: Dict[str, Any] = {"videos": dense_vids, "buckets": {}}
    for nf in (1024, 1900):
        b_recs = []
        for vi, vid_id in enumerate(dense_vids):
            mp4_p = avail[vid_id]
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(mp4_p, num_frames=nf, size=512)
            cleanup_cuda()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            pe = adapter.find_visual_prefix_end(prep)
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
            del pref_a, prep, frames
            rec: Dict[str, Any] = {"videoID": vid_id, "prefix_tokens": pe}
            for arm_name, backend in (("threedoor_exact_main", "avx512_j2_fused"), ("threedoor_cluster_j3", "avx512_j3_qcluster")):
                _warmup_doc_or_vid_arm(adapter, fast, pref_b, backend)
                eng = DualGateBranchingEngine(
                    adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                    lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                )
                res_a = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, nf, q_rows, bench_tps=True)
                for q, r0 in zip(res_a["qas"], q_rows):
                    q["task_type"] = str(r0["task_type"])
                    q["hit"] = int(bool(q["hit"]))
                rec[arm_name] = res_a
            del pref_b
            cleanup_cuda()
            print(
                f"  [Dense {nf}f {vi+1}/6] {vid_id} tok={pe} | "
                f"J2={sum(q['hit'] for q in rec['threedoor_exact_main']['qas'])}/{len(q_rows)} ({rec['threedoor_exact_main']['mean_e1_scan_ms']:.0f}ms) | "
                f"J3={sum(q['hit'] for q in rec['threedoor_cluster_j3']['qas'])}/{len(q_rows)} ({rec['threedoor_cluster_j3']['mean_e1_scan_ms']:.0f}ms)",
                flush=True,
            )
            b_recs.append(rec)
        out["buckets"][f"{nf}f"] = {
            "summary": _summarize_stage5(b_recs, ["threedoor_exact_main", "threedoor_cluster_j3"]),
            "vids": b_recs,
        }
    save_json(OUT_DIR, "stage5_3d_dense_1024_1900.json", out)
    print("DENSE DONE:", json.dumps({k: {a: {kk: vv for kk, vv in av.items() if kk != "per_qa_hits"} for a, av in v["summary"].items()} for k, v in out["buckets"].items()}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-frames", type=int, default=384)
    ap.add_argument("--max-videos", type=int, default=300)
    ap.add_argument("--both-sub-modes", action="store_true", default=True)
    ap.add_argument("--wo-sub-only", action="store_true")
    ap.add_argument("--dense-scaling", action="store_true")
    ap.add_argument("--g64-ablation-videos", type=int, default=0)
    ap.add_argument("--arms", default="native_bf16_32f,rekv_384f,threedoor_exact_main")
    args = ap.parse_args()

    both_sub = (not args.wo_sub_only) and args.both_sub_modes
    req_arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())[: args.max_videos]
    print(f"=== Exp1 Stage 5: Video-MME Long ({len(long_vids)} vids / {len(sub_long[sub_long['videoID'].isin(long_vids)])} QAs) nf={args.n_frames} both_sub={both_sub} arms={req_arms} ===", flush=True)

    p_wo = OUT_DIR / "stage5_3d_full_900_wo_sub_partial.json"
    p_wi = OUT_DIR / "stage5_3d_full_900_with_sub_partial.json"
    done_wo: Dict[str, Dict[str, Any]] = {}
    done_wi: Dict[str, Dict[str, Any]] = {}
    if p_wo.exists():
        for r in json.loads(p_wo.read_text(encoding="utf-8")).get("vids", []):
            done_wo[r["videoID"]] = r
    if both_sub and p_wi.exists():
        for r in json.loads(p_wi.read_text(encoding="utf-8")).get("vids", []):
            done_wi[r["videoID"]] = r
    if done_wo:
        print(f"Resuming from {len(done_wo)} cached videos (wo_sub) / {len(done_wi)} (with_sub)", flush=True)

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

    if args.dense_scaling:
        _run_dense_scaling(adapter, fast, sub_long, avail, long_vids, lam_ortho, tau_ortho)

    recs_wo, recs_wi = [], []
    g64_ablation_recs = []
    g64_n = int(args.g64_ablation_videos)

    for vi, vid_id in enumerate(long_vids):
        have_wo = vid_id in done_wo and all(a in done_wo[vid_id] for a in req_arms)
        have_wi = (not both_sub) or (vid_id in done_wi and all(a in done_wi[vid_id] for a in req_arms))
        need_g64_abl = (g64_n > 0 and vi < g64_n)
        if have_wo and have_wi and not need_g64_abl:
            recs_wo.append(done_wo[vid_id])
            if both_sub:
                recs_wi.append(done_wi[vid_id])
            continue

        mp4_p = avail[vid_id]
        q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
        sub_cues = _load_srt_cues(vid_id) if both_sub else []
        q_rows_with = _make_sub_rows(q_rows, sub_cues) if both_sub else []

        rec_wo = done_wo.get(vid_id, {"videoID": vid_id, "domain": str(q_rows[0]["domain"]), "has_sub": False})
        rec_wi = done_wi.get(vid_id, {"videoID": vid_id, "domain": str(q_rows[0]["domain"]), "has_sub": bool(sub_cues)}) if both_sub else {}

        # Decode `nf` frames ONCE per video and derive `frames32` in RAM!
        need_nat = "native_bf16_32f" in req_arms and ("native_bf16_32f" not in rec_wo or (both_sub and "native_bf16_32f" not in rec_wi))
        need_rekv = "rekv_384f" in req_arms and ("rekv_384f" not in rec_wo or (both_sub and "rekv_384f" not in rec_wi))
        need_td = "threedoor_exact_main" in req_arms and ("threedoor_exact_main" not in rec_wo or (both_sub and "threedoor_exact_main" not in rec_wi))
        need_g64 = ("threedoor_exact_g64" in req_arms and ("threedoor_exact_g64" not in rec_wo or (both_sub and "threedoor_exact_g64" not in rec_wi))) or need_g64_abl

        if need_nat or need_rekv or need_td or need_g64:
            frames = _decode_video_uniform_frames(mp4_p, num_frames=args.n_frames, size=512)
            # 1. Native BF16 32f (subsampled directly from RAM frames!)
            if need_nat:
                fr32 = [frames[int(round(i * (len(frames) - 1) / 31))] for i in range(32)]
                rw, rs = _eval_native_32f_both(model, processor, fr32, q_rows, q_rows_with, both_sub=both_sub)
                rec_wo["native_bf16_32f"] = rw
                if both_sub and rs is not None:
                    rec_wi["native_bf16_32f"] = rs
                del fr32
                cleanup_cuda()

            # 2. Faithful ReKV 384f
            if need_rekv:
                rw, rs = _eval_rekv_block_retrieval_both(model, processor, frames, q_rows, q_rows_with, both_sub=both_sub)
                rec_wo["rekv_384f"] = rw
                if both_sub and rs is not None:
                    rec_wi["rekv_384f"] = rs

            # 3. ThreeDoor arms (single shared visual prefill!)
            if need_td or need_g64:
                cleanup_cuda()
                dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
                prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
                pe = adapter.find_visual_prefix_end(prep)
                rec_wo["prefix_tokens"] = pe
                if both_sub:
                    rec_wi["prefix_tokens"] = pe
                pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
                del prep

                def _run_td_arm(pref_st, arm_key: str, store_main: bool = True):
                    _warmup_doc_or_vid_arm(adapter, fast, pref_st, "avx512_j2_fused")
                    eng = DualGateBranchingEngine(
                        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                    )
                    res_wo = _eval_one_video_arm_h(adapter, fast, eng, pref_st, mp4_p, args.n_frames, q_rows, bench_tps=False)
                    for q, r0 in zip(res_wo["qas"], q_rows):
                        q["task_type"] = str(r0["task_type"])
                        q["hit"] = int(bool(q["hit"]))
                    if store_main:
                        rec_wo[arm_key] = res_wo
                    res_wi = res_wo
                    if both_sub and sub_cues:
                        eng2 = DualGateBranchingEngine(
                            adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                            lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
                        )
                        res_wi = _eval_one_video_arm_h(adapter, fast, eng2, pref_st, mp4_p, args.n_frames, q_rows_with, bench_tps=False)
                        for q, r0 in zip(res_wi["qas"], q_rows):
                            q["task_type"] = str(r0["task_type"])
                            q["hit"] = int(bool(q["hit"]))
                    if store_main and both_sub:
                        rec_wi[arm_key] = res_wi
                    return res_wo, res_wi

                if need_td:
                    pref_b = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
                    _run_td_arm(pref_b, "threedoor_exact_main", store_main=True)
                    del pref_b
                if need_g64:
                    pref_g = _convert_state_involution_g(pref_a, "phase_b_int4", int4_k_group_size=64, int4_v_group_size=64)
                    g_wo, g_wi = _run_td_arm(pref_g, "threedoor_exact_g64", store_main=("threedoor_exact_g64" in req_arms))
                    if need_g64_abl:
                        g64_ablation_recs.append({
                            "videoID": vid_id,
                            "threedoor_exact_g64": g_wo,
                            "threedoor_exact_main": rec_wo.get("threedoor_exact_main", {}),
                        })
                    del pref_g
                del pref_a
            del frames
            cleanup_cuda()

        done_wo[vid_id] = rec_wo
        recs_wo.append(rec_wo)
        if both_sub:
            done_wi[vid_id] = rec_wi
            recs_wi.append(rec_wi)

        ps_wo = " ".join(f"{ak[:8]}={sum(int(bool(q['hit'])) for q in rec_wo[ak]['qas'])}/{len(q_rows)}" for ak in req_arms if ak in rec_wo)
        ps_wi = (" | SUB: " + " ".join(f"{ak[:8]}={sum(int(bool(q['hit'])) for q in rec_wi[ak]['qas'])}/{len(q_rows)}" for ak in req_arms if ak in rec_wi)) if both_sub else ""
        print(f"  [{vi+1}/{len(long_vids)}] {vid_id} (sub={'Y' if sub_cues else 'N'}) | WO: {ps_wo}{ps_wi}", flush=True)
        p_wo.write_text(json.dumps({"vids": list(done_wo.values())}, indent=2), encoding="utf-8")
        if both_sub:
            p_wi.write_text(json.dumps({"vids": list(done_wi.values())}, indent=2), encoding="utf-8")

    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
    if g64_ablation_recs:
        g_sum = _summarize_stage5(g64_ablation_recs, ["threedoor_exact_g64", "threedoor_exact_main"])
        save_json(OUT_DIR, "stage5_3d_g64_ablation_30v.json", {"n_videos": len(g64_ablation_recs), "summary": g_sum, "vids": g64_ablation_recs})
        print("\n=== STAGE 5 (g64 ablation) SUMMARY ===", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_qa_hits"} for k, v in g_sum.items()}, indent=2), flush=True)

    sum_wo = _summarize_stage5(recs_wo, req_arms)
    save_json(OUT_DIR, "stage5_3d_full_900_wo_sub.json", {"tag": "wo_sub", "subtitle_policy": "none", "n_frames": args.n_frames, "n_videos": len(recs_wo), "summary": sum_wo, "vids": recs_wo})
    print("\n=== STAGE 5 (wo_sub) SUMMARY ===", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_qa_hits"} for k, v in sum_wo.items()}, indent=2), flush=True)
    if both_sub:
        sum_wi = _summarize_stage5(recs_wi, req_arms)
        save_json(OUT_DIR, "stage5_3d_full_900_with_sub.json", {"tag": "with_sub", "subtitle_policy": SUBTITLE_POLICY, "n_frames": args.n_frames, "n_videos": len(recs_wi), "summary": sum_wi, "vids": recs_wi})
        print("\n=== STAGE 5 (with_sub) SUMMARY ===", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_qa_hits"} for k, v in sum_wi.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
