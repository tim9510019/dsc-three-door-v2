#!/usr/bin/env python3
"""Direction 10 Benchmark Runner: Qwen3-VL-8B (Native BF16) -> Unified 2D/3D Three-Door V2.

Hardware envelope: Single NVIDIA RTX PRO 6000 Blackwell (CUDA_VISIBLE_DEVICES=0, 96 GB).
Phases:
  - smoke          : Phase A parity (max_abs_diff, cosine, KL, Top-1), prefix+suffix equivalence,
                     J-parity SwiGLU check, and Doc/Video needle readability.
  - gate10a        : <= 8K lossless parity (Doc 4K/8K K=4, Video 4K/8K K=4) vs Native BF16.
  - gate10b_ablation: Controlled 5-way ablation at 32K K=4 & 64K K=4 (Doc & Video) + 3D cross-frame.
  - gate10b_scale  : Long-context scaling 16K->128K Doc & 16K->256K Video (+ Native OOM check).
  - gate10c_10d    : Module XI 50,000x visual spikes, BF16 8-Stripe tamper-heal, 64K rollback,
                     and RTX PRO 6000 4K->256K Decode TPS & VRAM scaling.
  - plot           : Merge JSONs, render 3 publication figures, write final report & update SKILL.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from synthetic_vlm_bench_gen import (
    NeedleSpec,
    build_doc_prompts,
    build_video_prompts,
    generate_doc_multiniah,
    generate_video_multiniah,
)
from three_door_qwen3_vl import (
    ThreeDoorQwen3VLAdapter,
    ThreeDoorVLMConfig,
    ThreeDoorVLMState,
    peak_vram_mb,
    reset_peak_vram,
)


def host_rss_mb() -> float:
    """Return current / peak resident set size (VmRSS / VmHWM) in MB."""
    rss_kb = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    except Exception:
        pass
    if rss_kb is not None:
        return rss_kb / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def host_hwm_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def configure_processor(processor: Any) -> Any:
    processor.video_processor.do_sample_frames = False
    processor.video_processor.size = {"longest_edge": 512 * 512 * 2500, "shortest_edge": 4096}
    return processor


def load_model_and_processor(model_dir: str, attn_impl: str = "sdpa"):
    processor = configure_processor(AutoProcessor.from_pretrained(model_dir))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map={"": "cuda:0"},
    ).eval()
    return model, processor


def extract_6digit_hit(pred: str, code: str) -> bool:
    if code in pred:
        return True
    digits = re.findall(r"\d{6}", pred)
    return code in digits


def build_haystack_messages(modality: str, items: Sequence[Any], question: str) -> List[Dict[str, Any]]:
    if modality == "doc":
        content = [{"type": "image", "image": im} for im in items] + [{"type": "text", "text": question}]
    else:
        content = [{"type": "video", "video": list(items)}, {"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


def compute_needle_token_ranges(prep: Dict[str, Any], specs: Sequence[NeedleSpec]) -> Dict[str, Tuple[int, int]]:
    """Map each needle key to its [start_seq_pos, end_seq_pos] range via frame_uid."""
    frm = prep["frame_uid"]
    ranges: Dict[str, Tuple[int, int]] = {}
    for sp in specs:
        mask = (frm == sp.location_idx)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            ranges[sp.key] = (int(idx[0].item()), int(idx[-1].item()))
    return ranges


def evaluate_three_door_multiniah(
    adapter: ThreeDoorQwen3VLAdapter,
    modality: str,
    target_tokens: int,
    k_needles: int,
    seed: int = 42,
    cross_frame_3d: bool = False,
    vit_img_batch: int = 8,
    vit_vid_pairs_batch: int = 16,
    chunk_size: int = 256,
    max_new_tokens: int = 16,
    include_joint: bool = False,
) -> Dict[str, Any]:
    if modality == "doc":
        items, specs = generate_doc_multiniah(target_tokens, k_needles=k_needles, seed=seed)
        per_q, joint_q = build_doc_prompts(specs)
    else:
        items, specs = generate_video_multiniah(
            target_tokens, k_needles=k_needles, seed=seed, cross_frame_3d=cross_frame_3d
        )
        per_q, joint_q = build_video_prompts(specs)

    # Prepare visual haystack + placeholder query once, then prefill up to visual prefix end
    msgs = build_haystack_messages(modality, items, per_q[0][2])
    reset_peak_vram()
    t0 = time.perf_counter()
    prep = adapter.prepare_multimodal_inputs(
        msgs, add_generation_prompt=True, vit_img_batch=vit_img_batch, vit_vid_pairs_batch=vit_vid_pairs_batch
    )
    prefix_end = adapter.find_visual_prefix_end(prep)
    needle_ranges = compute_needle_token_ranges(prep, specs)

    t_pf0 = time.perf_counter()
    prefix_state, _ = adapter.prefill_prepared(
        prep, start_idx=0, end_idx=prefix_end, chunk_size=chunk_size, trigger_c3_recall=False, return_last_logits=False
    )
    torch.cuda.synchronize()
    prefix_s = time.perf_counter() - t_pf0

    c3_total_l0 = (
        prefix_state.layer_states[0]["c3_archive"].total_tokens
        if prefix_state.layer_states[0].get("c3_archive") is not None
        else 0
    )
    c2_len_l0 = int(prefix_state.layer_states[0]["c2_k"].shape[2]) if prefix_state.layer_states[0].get("c2_k") is not None else 0

    per_key_res: List[Dict[str, Any]] = []
    hits = 0
    c3_recall_hits = 0
    recall_times_ms: List[float] = []

    for sp, (_, code, q_text) in zip(specs, per_q):
        st_b = prefix_state.shallow_copy()
        t_q0 = time.perf_counter()
        st_b, first_logits = adapter.prefill_text_query_suffix(
            q_text, st_b, chunk_size=chunk_size, trigger_c3_recall=True, return_last_logits=True
        )
        torch.cuda.synchronize()
        recall_times_ms.append((time.perf_counter() - t_q0) * 1000.0)

        # Inspect whether C3 or C2 contains tokens from target needle range
        lo, hi = needle_ranges.get(sp.key, (-1, -1))
        in_c2_or_recall = False
        if lo >= 0:
            for li_check in (0, adapter.num_layers // 2, adapter.num_layers - 1):
                st_l = st_b.layer_states[li_check]
                p_eff = st_l.get("c2_pos_eff") if st_l.get("c2_pos_eff") is not None else st_l.get("c2_pos")
                if p_eff is not None and ((p_eff >= lo) & (p_eff <= hi)).any():
                    in_c2_or_recall = True
                    break
        if in_c2_or_recall:
            c3_recall_hits += 1

        pred, _ = adapter.generate_from_logits(first_logits, st_b, max_new_tokens=max_new_tokens)
        hit = extract_6digit_hit(pred, code)
        if hit:
            hits += 1
        per_key_res.append(
            {
                "key": sp.key,
                "depth": round(sp.depth, 3),
                "location_idx": sp.location_idx,
                "code": code,
                "pred": pred.strip(),
                "hit": hit,
                "needle_tok_range": [lo, hi],
                "in_c2_or_recall": in_c2_or_recall,
            }
        )
        del st_b

    joint_res = None
    if include_joint:
        st_j = prefix_state.shallow_copy()
        st_j, j_logits = adapter.prefill_text_query_suffix(
            joint_q, st_j, chunk_size=chunk_size, trigger_c3_recall=True, return_last_logits=True
        )
        j_pred, _ = adapter.generate_from_logits(j_logits, st_j, max_new_tokens=max(48, k_needles * 16))
        j_hits = sum(1 for sp in specs if extract_6digit_hit(j_pred, sp.code))
        joint_res = {"hits": j_hits, "recall": j_hits / float(k_needles), "pred": j_pred.strip()}
        del st_j

    total_s = time.perf_counter() - t0
    pk_vram = peak_vram_mb()
    rss = host_rss_mb()
    hwm = host_hwm_mb()
    del prefix_state, prep
    cleanup_cuda()

    return {
        "modality": modality,
        "target_tokens": target_tokens,
        "prefix_tokens": prefix_end,
        "k_needles": k_needles,
        "cross_frame_3d": cross_frame_3d,
        "status": "OK",
        "hits": hits,
        "per_needle_recall": hits / float(k_needles),
        "all_k_exact": hits == k_needles,
        "c2_or_recall_coverage": c3_recall_hits / float(k_needles),
        "c2_slots_used_l0": c2_len_l0,
        "c3_tokens_l0": c3_total_l0,
        "prefix_s": round(prefix_s, 3),
        "mean_query_recall_ms": round(float(np.mean(recall_times_ms)), 2),
        "total_s": round(total_s, 3),
        "peak_vram_mb": round(pk_vram, 2),
        "host_rss_mb": round(rss, 2),
        "host_hwm_mb": round(hwm, 2),
        "per_key": per_key_res,
        "joint_prompt": joint_res,
    }


def evaluate_native_multiniah(
    model: Any,
    processor: Any,
    modality: str,
    target_tokens: int,
    k_needles: int,
    seed: int = 42,
    cross_frame_3d: bool = False,
    max_new_tokens: int = 16,
    include_joint: bool = False,
) -> Dict[str, Any]:
    if modality == "doc":
        items, specs = generate_doc_multiniah(target_tokens, k_needles=k_needles, seed=seed)
        per_q, joint_q = build_doc_prompts(specs)
    else:
        items, specs = generate_video_multiniah(
            target_tokens, k_needles=k_needles, seed=seed, cross_frame_3d=cross_frame_3d
        )
        per_q, joint_q = build_video_prompts(specs)

    cleanup_cuda()
    reset_peak_vram()
    t0 = time.perf_counter()
    hits = 0
    per_key_res: List[Dict[str, Any]] = []
    prefix_tokens = 0

    try:
        for sp, (_, code, q_text) in zip(specs, per_q):
            msgs = build_haystack_messages(modality, items, q_text)
            inp = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            prefix_tokens = int(inp["input_ids"].shape[1])
            inp_gpu = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
            with torch.no_grad():
                out = model.generate(**inp_gpu, max_new_tokens=max_new_tokens, do_sample=False)
            pred = processor.batch_decode(out[:, inp_gpu["input_ids"].shape[1] :], skip_special_tokens=True)[0]
            hit = extract_6digit_hit(pred, code)
            if hit:
                hits += 1
            per_key_res.append(
                {"key": sp.key, "depth": round(sp.depth, 3), "code": code, "pred": pred.strip(), "hit": hit}
            )
            del inp, inp_gpu, out

        joint_res = None
        if include_joint:
            msgs_j = build_haystack_messages(modality, items, joint_q)
            inp_j = processor.apply_chat_template(
                msgs_j, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            inp_j_gpu = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inp_j.items()}
            with torch.no_grad():
                out_j = model.generate(**inp_j_gpu, max_new_tokens=max(48, k_needles * 16), do_sample=False)
            j_pred = processor.batch_decode(out_j[:, inp_j_gpu["input_ids"].shape[1] :], skip_special_tokens=True)[0]
            j_hits = sum(1 for sp in specs if extract_6digit_hit(j_pred, sp.code))
            joint_res = {"hits": j_hits, "recall": j_hits / float(k_needles), "pred": j_pred.strip()}
            del inp_j, inp_j_gpu, out_j

        torch.cuda.synchronize()
        total_s = time.perf_counter() - t0
        pk_vram = peak_vram_mb()
        cleanup_cuda()
        return {
            "modality": modality,
            "target_tokens": target_tokens,
            "seq_tokens": prefix_tokens,
            "k_needles": k_needles,
            "cross_frame_3d": cross_frame_3d,
            "status": "OK",
            "hits": hits,
            "per_needle_recall": hits / float(k_needles),
            "all_k_exact": hits == k_needles,
            "total_s": round(total_s, 3),
            "peak_vram_mb": round(pk_vram, 2),
            "host_rss_mb": round(host_rss_mb(), 2),
            "per_key": per_key_res,
            "joint_prompt": joint_res,
        }
    except torch.OutOfMemoryError as e:
        cleanup_cuda()
        return {
            "modality": modality,
            "target_tokens": target_tokens,
            "seq_tokens": prefix_tokens,
            "k_needles": k_needles,
            "status": "OOM",
            "error": str(e)[:160],
            "peak_vram_mb": round(peak_vram_mb(), 2),
        }


def save_partial(out_dir: Path, name: str, data: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {p}", flush=True)


def run_phase_smoke(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: SMOKE (Parity, Prefix+Suffix Equivalence, J-Parity SwiGLU) ===", flush=True)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096))
    doc_pages, doc_specs = generate_doc_multiniah(4096, k_needles=4, seed=42)
    med = adapter.calibrate_door1(sample_img=doc_pages[0])
    per_q, _ = build_doc_prompts(doc_specs)
    msgs = build_haystack_messages("doc", doc_pages, per_q[0][2])

    inp = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    inp_gpu = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
    with torch.no_grad():
        nat_sdpa_logits = model(**inp_gpu).logits[:, -1, :].float().cpu()

    # Check BF16 eager vs sdpa noise floor
    model.model.language_model.config._attn_implementation = "eager"
    with torch.no_grad():
        nat_eager_logits = model(**inp_gpu).logits[:, -1, :].float().cpu()
    model.model.language_model.config._attn_implementation = "sdpa"
    del inp_gpu

    prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
    _, td_full_logits = adapter.prefill_prepared(prep, chunk_size=256, return_last_logits=True)
    td_full_logits = td_full_logits[:, -1, :].float().cpu()

    # Verify prefix + suffix equivalence
    p_end = adapter.find_visual_prefix_end(prep)
    st_p, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=p_end, chunk_size=256, return_last_logits=False)
    st_p, td_split_logits = adapter.prefill_text_query_suffix(per_q[0][2], st_p, chunk_size=256, return_last_logits=True)
    td_split_logits = td_split_logits[:, -1, :].float().cpu()

    # Verify J-parity hyperbolic SwiGLU equivalence
    adapter.tcfg.verify_j_parity_swiglu = True
    _, td_j_logits = adapter.prefill_prepared(prep, chunk_size=256, return_last_logits=True)
    td_j_logits = td_j_logits[:, -1, :].float().cpu()
    adapter.tcfg.verify_j_parity_swiglu = False

    def _cmp(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
        cos = float(F.cosine_similarity(a, b, dim=-1).item())
        p_a = F.softmax(a, dim=-1)
        kl = float(F.kl_div(F.log_softmax(b, dim=-1), p_a, reduction="batchmean").item())
        return {
            "max_abs_diff": round(float((a - b).abs().max().item()), 5),
            "cosine_sim": round(cos, 7),
            "kl_div": round(kl, 7),
            "top1_match": int(a.argmax(dim=-1).item()) == int(b.argmax(dim=-1).item()),
        }

    res = {
        "door1_median_norm": round(med, 4),
        "door1_triggers_clean": int(adapter.door1_activations),
        "native_eager_vs_sdpa_floor": _cmp(nat_sdpa_logits, nat_eager_logits),
        "native_sdpa_vs_threedoor_phaseA": _cmp(nat_sdpa_logits, td_full_logits),
        "threedoor_full_vs_prefix_suffix": _cmp(td_full_logits, td_split_logits),
        "threedoor_silu_vs_j_parity_hyp": _cmp(td_full_logits, td_j_logits),
    }
    print("SMOKE_RESULTS:", json.dumps(res, indent=2), flush=True)
    del st_p, prep
    cleanup_cuda()
    save_partial(out_dir, "dir10_smoke.json", res)
    return res


def run_phase_gate10a(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: GATE 10A (<= 8K Lossless Parity: Doc & Video 4K/8K) ===", flush=True)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096))
    doc_sample, _ = generate_doc_multiniah(4096, k_needles=1, seed=99)
    adapter.calibrate_door1(sample_img=doc_sample[0])

    results: Dict[str, Any] = {}
    for mod, ctx, seed in [
        ("doc", 4096, 42),
        ("doc", 8192, 42),
        ("video", 4096, 42),
        ("video", 8192, 42),
    ]:
        tag = f"{mod}_{ctx // 1024}k_k4"
        print(f"Running {tag} (Native vs Three-Door V2)...", flush=True)
        nat = evaluate_native_multiniah(model, processor, mod, ctx, k_needles=4, seed=seed, include_joint=(ctx == 4096))
        td = evaluate_three_door_multiniah(adapter, mod, ctx, k_needles=4, seed=seed, include_joint=(ctx == 4096))
        results[tag] = {"native": nat, "three_door_v2": td}
        print(
            f"  -> {tag}: Native={nat.get('hits')}/4 ({nat.get('per_needle_recall', 0)*100:.0f}%), "
            f"ThreeDoor={td['hits']}/4 ({td['per_needle_recall']*100:.0f}%), "
            f"d1_trig={adapter.door1_activations}",
            flush=True,
        )
    results["door1_clean_triggers"] = int(adapter.door1_activations)
    save_partial(out_dir, "dir10_gate10a.json", results)
    return results


def run_phase_gate10b_ablation(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: GATE 10B ABLATION (32K & 64K Doc + Video + 3D Cross-Frame) ===", flush=True)
    doc_sample, _ = generate_doc_multiniah(4096, k_needles=1, seed=99)

    variants = [
        ("v2_no_c3", ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096, enable_c3_archive=False)),
        (
            "v2_c3_1d_raw",
            ThreeDoorVLMConfig(
                c2_exact_cap=8192, c2_slots=4096, enable_c3_archive=True,
                c3_span_mode="1d", c3_query_salience_mode="none",
                door2_modality_split=False, door2_spatial_pool_2d=False,
            ),
        ),
        (
            "v2_c3_2d3d_raw",
            ThreeDoorVLMConfig(
                c2_exact_cap=8192, c2_slots=4096, enable_c3_archive=True,
                c3_span_mode="2d_3d_st", c3_query_salience_mode="none",
                door2_modality_split=True, door2_spatial_pool_2d=True,
            ),
        ),
        (
            "v2_full_2d3d_sal",
            ThreeDoorVLMConfig(
                c2_exact_cap=8192, c2_slots=4096, enable_c3_archive=True,
                c3_span_mode="2d_3d_st", c3_query_salience_mode="zscore_salience",
                door2_modality_split=True, door2_spatial_pool_2d=True,
            ),
        ),
    ]

    ablation: Dict[str, Any] = {}
    for mod, ctx, seed in [("doc", 32768, 42), ("video", 32768, 42), ("doc", 65536, 43), ("video", 65536, 43)]:
        tag = f"{mod}_{ctx // 1024}k_k4"
        ablation[tag] = {}
        print(f"\n--- Ablation {tag} ---", flush=True)
        nat = evaluate_native_multiniah(model, processor, mod, ctx, k_needles=4, seed=seed)
        ablation[tag]["native_bf16"] = nat
        print(f"  [native_bf16] status={nat['status']} hits={nat.get('hits')}/4 vram={nat.get('peak_vram_mb')} MB", flush=True)

        for vname, vcfg in variants:
            adapter = ThreeDoorQwen3VLAdapter(model, processor, vcfg)
            adapter.calibrate_door1(sample_img=doc_sample[0])
            res = evaluate_three_door_multiniah(adapter, mod, ctx, k_needles=4, seed=seed)
            ablation[tag][vname] = res
            print(
                f"  [{vname}] hits={res['hits']}/4 ({res['per_needle_recall']*100:.0f}%), "
                f"c3_cov={res['c2_or_recall_coverage']*100:.0f}%, vram={res['peak_vram_mb']:.0f} MB",
                flush=True,
            )
            del adapter
            cleanup_cuda()

    # 3D Cross-Frame Split test at 32K Video
    print("\n--- 3D Cross-Frame Split Ablation (Video 32K K=4) ---", flush=True)
    cf_res = {}
    for vname, vcfg in [variants[0], variants[1], variants[3]]:
        adapter = ThreeDoorQwen3VLAdapter(model, processor, vcfg)
        adapter.calibrate_door1(sample_img=doc_sample[0])
        res = evaluate_three_door_multiniah(adapter, "video", 32768, k_needles=4, seed=77, cross_frame_3d=True)
        cf_res[vname] = res
        print(f"  [cross_frame_3d | {vname}] hits={res['hits']}/4 ({res['per_needle_recall']*100:.0f}%)", flush=True)
        del adapter
        cleanup_cuda()
    ablation["video_32k_k4_crossframe_3d"] = cf_res

    save_partial(out_dir, "dir10_gate10b_ablation.json", ablation)
    return ablation


def run_phase_gate10b_scale(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: GATE 10B LONG-SCALE (16K-128K Doc & 16K-256K Video) ===", flush=True)
    doc_sample, _ = generate_doc_multiniah(4096, k_needles=1, seed=99)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096))
    adapter.calibrate_door1(sample_img=doc_sample[0])

    doc_runs = [
        (16384, 4, 42),
        (32768, 4, 42),
        (32768, 8, 44),
        (65536, 4, 43),
        (131072, 4, 45),
    ]
    vid_runs = [
        (16384, 4, 42),
        (32768, 4, 42),
        (32768, 8, 44),
        (65536, 4, 43),
        (131072, 4, 45),
        (262144, 4, 46),
    ]

    scale_res: Dict[str, Any] = {"doc_long_niah": [], "video_long_niah": [], "native_long_probe": []}
    for ctx, k_n, sd in doc_runs:
        print(f"Running Doc {ctx//1024}K K={k_n}...", flush=True)
        r = evaluate_three_door_multiniah(adapter, "doc", ctx, k_needles=k_n, seed=sd)
        scale_res["doc_long_niah"].append(r)
        print(f"  -> hits={r['hits']}/{k_n} ({r['per_needle_recall']*100:.0f}%), vram={r['peak_vram_mb']:.0f} MB, ram={r['host_rss_mb']:.0f} MB", flush=True)
        save_partial(out_dir, "dir10_gate10b_scale_partial.json", scale_res)

    for ctx, k_n, sd in vid_runs:
        print(f"Running Video {ctx//1024}K K={k_n}...", flush=True)
        r = evaluate_three_door_multiniah(adapter, "video", ctx, k_needles=k_n, seed=sd)
        scale_res["video_long_niah"].append(r)
        print(f"  -> hits={r['hits']}/{k_n} ({r['per_needle_recall']*100:.0f}%), vram={r['peak_vram_mb']:.0f} MB, ram={r['host_rss_mb']:.0f} MB", flush=True)
        save_partial(out_dir, "dir10_gate10b_scale_partial.json", scale_res)

    # Probe Native BF16 Full-KV memory & OOM wall across 16K..256K Video (single query to test memory envelope)
    for ctx in [16384, 32768, 65536, 131072, 262144]:
        print(f"Probing Native BF16 Full-KV envelope at Video {ctx//1024}K...", flush=True)
        nr = evaluate_native_multiniah(model, processor, "video", ctx, k_needles=1, seed=42)
        scale_res["native_long_probe"].append(nr)
        print(f"  -> Native {ctx//1024}K: status={nr['status']}, vram={nr.get('peak_vram_mb')} MB", flush=True)
        if nr["status"] == "OOM":
            break

    save_partial(out_dir, "dir10_gate10b_scale.json", scale_res)
    return scale_res


def _eval_native_spike_ppl(model, processor, prep: Dict[str, Any], spike_positions: Sequence[int], spike_scale: float, med_norm: float, suffix_start: int) -> Dict[str, Any]:
    embeds = prep["inputs_embeds"].to("cuda:0", dtype=torch.bfloat16)
    if spike_positions and spike_scale > 0.0:
        embeds = embeds.clone()
        d = torch.ones((1, 1, embeds.shape[-1]), device="cuda:0", dtype=torch.float32)
        d = (d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)) * (med_norm * spike_scale)
        for sp in spike_positions:
            embeds[:, sp : sp + 1, :] = embeds[:, sp : sp + 1, :] + d.to(embeds.dtype)

    pos_3d = prep["pos_4d"][1:].to("cuda:0")
    vm = prep["visual_pos_masks"].to("cuda:0")
    ds = [x.to("cuda:0", dtype=torch.bfloat16) for x in prep["deepstack_visual_embeds"]] if prep["deepstack_visual_embeds"] is not None else None
    with torch.no_grad():
        out = model.model.language_model(
            input_ids=None,
            position_ids=pos_3d,
            inputs_embeds=embeds,
            visual_pos_masks=vm,
            deepstack_visual_embeds=ds,
        )
        logits = model.lm_head(out.last_hidden_state[:, suffix_start - 1 : -1, :]).float()
        targets = prep["input_ids"][:, suffix_start:].to("cuda:0")
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        ppl = float(torch.exp(loss).item()) if torch.isfinite(loss) else float("inf")
        finite = bool(torch.isfinite(logits).all().item() and math.isfinite(ppl))
    del embeds, out, logits
    cleanup_cuda()
    return {"ppl": round(ppl, 4) if math.isfinite(ppl) else None, "finite": finite}


def _eval_threedoor_spike_ppl(adapter: ThreeDoorQwen3VLAdapter, prep: Dict[str, Any], spike_positions: Sequence[int], spike_scale: float, suffix_start: int) -> Dict[str, Any]:
    adapter.door1_activations = 0
    total_t = int(prep["input_ids"].shape[1])
    st, _ = adapter.prefill_prepared(
        prep, start_idx=0, end_idx=suffix_start, chunk_size=256,
        trigger_c3_recall=False, return_last_logits=False,
        spike_positions=spike_positions, spike_scale=spike_scale,
    )
    ids = prep["input_ids"][0].tolist()
    losses: List[float] = []
    # Also apply spike if any spike_position falls in [suffix_start, total_t)
    sp_set = set(int(p) for p in spike_positions)
    for idx_t in range(suffix_start, total_t):
        tok_in = ids[idx_t - 1]
        # Run step_t1 (or inject burst if idx_t-1 is spiked)
        tok_t = torch.tensor([[tok_in]], device=adapter.device, dtype=torch.long)
        x = adapter.model.get_input_embeddings()(tok_t)
        if (idx_t - 1) in sp_set and spike_scale > 0.0:
            d = torch.ones((1, 1, x.shape[-1]), device=adapter.device, dtype=torch.float32)
            d = (d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)) * (adapter.door1_median_norm * spike_scale)
            x = x + d.to(x.dtype)
        p_seq = st.pos_cursor
        pos_cur = torch.tensor([p_seq], device=adapter.device, dtype=torch.long)
        rd = int(st.rope_delta.view(-1)[0].item()) if st.rope_delta is not None else 0
        pos_3d = torch.full((3, 1, 1), p_seq + rd, device=adapter.device, dtype=torch.long)
        cos, sin = adapter.model.model.language_model.rotary_emb(x, pos_3d)
        frm_cur = torch.tensor([-1], device=adapter.device, dtype=torch.int32)
        yx_cur = torch.zeros((1, 2), device=adapter.device, dtype=torch.int16)
        mod_cur = torch.zeros((1,), device=adapter.device, dtype=torch.int8)
        x, _ = adapter._door1_anomaly_quarantine(x)
        for li in range(adapter.num_layers):
            x = adapter._layer_forward_three_door(
                li, x, cos, sin, pos_cur, frm_cur, yx_cur, mod_cur, st.layer_states[li], trigger_c3_recall=False
            )
        st.pos_cursor = p_seq + 1
        lg = adapter.model.lm_head(adapter.model.model.language_model.norm(x[:, -1:, :])).float()
        tgt = torch.tensor([ids[idx_t]], device=adapter.device, dtype=torch.long)
        losses.append(float(F.cross_entropy(lg[:, -1, :], tgt).item()))

    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(min(mean_loss, 80.0)))
    finite = bool(all(math.isfinite(x) for x in losses))
    trig = int(adapter.door1_activations)
    del st
    cleanup_cuda()
    return {"ppl": round(ppl, 4), "finite": finite, "door1_triggers": trig}


def _bench_native_tps(model, processor, modality: str, ctx: int, decode_steps: int = 32) -> Dict[str, Any]:
    from transformers.cache_utils import DynamicCache
    items, _ = (generate_doc_multiniah(ctx, 1, 42) if modality == "doc" else generate_video_multiniah(ctx, 1, 42))
    msgs = build_haystack_messages(modality, items, "Summarize the status in one line.")
    cleanup_cuda()
    reset_peak_vram()
    try:
        inp = processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        seq_len = int(inp["input_ids"].shape[1])
        # Build embeddings via bounded ViT so only LLM KV cache tests Native scaling cleanly
        inp_gpu = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        with torch.no_grad():
            cache = DynamicCache(config=model.config.text_config)
            out = model(**inp_gpu, past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            rd = model.model.rope_deltas
            del inp_gpu, out

            # Warmup 4 steps, measure remaining steps
            times: List[float] = []
            cur_pos = seq_len
            for s in range(decode_steps):
                t0 = time.perf_counter()
                tok_t = torch.tensor([[next_tok]], device="cuda:0", dtype=torch.long)
                p3 = torch.full((3, 1, 1), cur_pos, device="cuda:0", dtype=torch.long) + rd.view(1, 1, 1)
                pos_4 = torch.cat([torch.tensor([[[cur_pos]]], device="cuda:0"), p3], dim=0)
                o = model.model.language_model(input_ids=tok_t, position_ids=pos_4, past_key_values=cache, use_cache=True)
                lg = model.lm_head(o.last_hidden_state[:, -1:, :])
                next_tok = int(lg[0, -1].argmax().item())
                torch.cuda.synchronize()
                if s >= 4:
                    times.append(time.perf_counter() - t0)
                cur_pos += 1
        ms_tok = float(np.mean(times)) * 1000.0
        tps = 1000.0 / ms_tok
        pk = peak_vram_mb()
        del cache
        cleanup_cuda()
        return {"status": "OK", "seq_len": seq_len, "decode_tps": round(tps, 2), "ms_per_tok": round(ms_tok, 2), "peak_vram_mb": round(pk, 2)}
    except torch.OutOfMemoryError as e:
        cleanup_cuda()
        return {"status": "OOM", "error": str(e)[:120], "peak_vram_mb": round(peak_vram_mb(), 2)}


def _bench_threedoor_tps(adapter: ThreeDoorQwen3VLAdapter, ctx: int, guard_on: bool, decode_steps: int = 32) -> Dict[str, Any]:
    items, _ = generate_video_multiniah(ctx, 1, 42)
    msgs = build_haystack_messages("video", items, "Summarize the status in one line.")
    cleanup_cuda()
    reset_peak_vram()
    prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
    seq_len = int(prep["input_ids"].shape[1])
    st = adapter.init_state(with_guard=guard_on)
    st, logits = adapter.prefill_prepared(prep, state=st, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    next_tok = int(logits[0, -1].argmax().item())
    times: List[float] = []
    for s in range(decode_steps):
        t0 = time.perf_counter()
        logits = adapter.step_t1(next_tok, st, decode_step_idx=s)
        next_tok = int(logits[0, -1].argmax().item())
        torch.cuda.synchronize()
        if s >= 4:
            times.append(time.perf_counter() - t0)
    ms_tok = float(np.mean(times)) * 1000.0
    tps = 1000.0 / ms_tok
    pk = peak_vram_mb()
    rss = host_rss_mb()
    g_stats = dict(st.guard.stats) if st.guard is not None else {}
    del st, prep
    cleanup_cuda()
    return {
        "status": "OK",
        "seq_len": seq_len,
        "decode_tps": round(tps, 2),
        "ms_per_tok": round(ms_tok, 2),
        "peak_vram_mb": round(pk, 2),
        "host_rss_mb": round(rss, 2),
        "guard_stats": g_stats,
    }


def run_phase_gate10c_10d(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: GATE 10C (Cayley Spikes) & 10D (BF16 Guard, 64K Rollback, TPS) ===", flush=True)
    doc_sample, _ = generate_doc_multiniah(4096, k_needles=1, seed=99)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096))
    med = adapter.calibrate_door1(sample_img=doc_sample[0])

    # --- Gate 10C: Multimodal Visual & Text-Continuation Embedding Spikes (200x, 10,000x, 50,000x) ---
    print("\n[Gate 10C] Multimodal Cayley Spike PPL & Survival...", flush=True)
    doc_pages, doc_specs = generate_doc_multiniah(4096, k_needles=4, seed=42)
    msgs_c = [
        {"role": "user", "content": [{"type": "image", "image": doc_pages[0]}, {"type": "text", "text": "Transcribe the document section header and audit channel code."}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"The header is TECHNICAL DOSSIER SEC-001 and the AUDIT CHANNEL ALPHA code is {doc_specs[0].code}."}]},
    ]
    prep_c = adapter.prepare_multimodal_inputs(msgs_c, add_generation_prompt=False)
    vis_idx = torch.nonzero(prep_c["visual_pos_masks"][0], as_tuple=False).squeeze(-1)
    txt_start = int(vis_idx[-1].item()) + 2
    vis_burst = list(range(int(vis_idx[-8].item()), int(vis_idx[-4].item())))
    txt_burst = list(range(txt_start + 2, txt_start + 6))

    gate10c = {"clean": {}, "vis_burst_spikes": {}, "txt_burst_spikes": {}}
    gate10c["clean"]["native"] = _eval_native_spike_ppl(model, processor, prep_c, [], 0.0, med, txt_start)
    gate10c["clean"]["three_door_v2"] = _eval_threedoor_spike_ppl(adapter, prep_c, [], 0.0, txt_start)
    print(f"  Clean -> Native PPL={gate10c['clean']['native']['ppl']} | ThreeDoor PPL={gate10c['clean']['three_door_v2']['ppl']} (triggers={gate10c['clean']['three_door_v2']['door1_triggers']})", flush=True)
    for sc in [200.0, 10000.0, 50000.0]:
        nv = _eval_native_spike_ppl(model, processor, prep_c, vis_burst, sc, med, txt_start)
        tv = _eval_threedoor_spike_ppl(adapter, prep_c, vis_burst, sc, txt_start)
        gate10c["vis_burst_spikes"][str(int(sc))] = {"native": nv, "three_door_v2": tv}

        nt = _eval_native_spike_ppl(model, processor, prep_c, txt_burst, sc, med, txt_start)
        tt = _eval_threedoor_spike_ppl(adapter, prep_c, txt_burst, sc, txt_start)
        gate10c["txt_burst_spikes"][str(int(sc))] = {"native": nt, "three_door_v2": tt}
        print(
            f"  Spike {int(sc)}x -> VisBurst Native={nv['ppl']} vs 3Door={tv['ppl']} (trig={tv['door1_triggers']}) | "
            f"TxtBurst Native={nt['ppl']} vs 3Door={tt['ppl']} (trig={tt['door1_triggers']})",
            flush=True,
        )
    del prep_c
    cleanup_cuda()

    # --- Gate 10D-1: BF16 8-Stripe Multi-Head Tamper -> Rust Heal (Doc 16K K=4, Phase B) ---
    print("\n[Gate 10D-1] BF16 8-Stripe 36-Layer Multi-Head Tamper -> Rust Heal (Doc 16K K=4)...", flush=True)
    doc16, specs16 = generate_doc_multiniah(16384, k_needles=4, seed=42)
    pq16, _ = build_doc_prompts(specs16)
    msgs16 = build_haystack_messages("doc", doc16, pq16[0][2])
    prep16 = adapter.prepare_multimodal_inputs(msgs16, add_generation_prompt=True)
    p_end16 = adapter.find_visual_prefix_end(prep16)
    st16 = adapter.init_state(with_guard=True)
    st16, _ = adapter.prefill_prepared(prep16, start_idx=0, end_idx=p_end16, state=st16, chunk_size=256)
    st16.guard.seal(st16.layer_states)

    def _run_4q(base_st: ThreeDoorVLMState) -> int:
        h = 0
        for _, code, qt in pq16:
            sb = base_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(qt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            pr, _ = adapter.generate_from_logits(lg, sb, max_new_tokens=16)
            if extract_6digit_hit(pr, code):
                h += 1
            del sb
        return h

    clean_hits = _run_4q(st16)
    # Save ground-truth BF16 u16 snapshot before tamper
    orig_u16 = torch.stack(
        [st16.layer_states[li]["c2_k"][0, :8, :1, :48].contiguous().view(torch.uint16) for li in range(adapter.num_layers)],
        dim=0,
    ).cpu().numpy().copy()

    # Corrupt 2 u64 words (indices 0..3 and 27..30 -> 6 scalars) across ALL 8 KV heads x 36 layers = 1,728 scalars (576 u64 words)
    for li in range(adapter.num_layers):
        c2_k = st16.layer_states[li]["c2_k"]
        c2_k[0, :8, 0, 0:3] = float("nan")
        c2_k[0, :8, 0, 27:30] = float("inf")
        vv = st16.layer_states[li].get("c2_vac_vis")
        if vv is not None:
            vv["k"][0, :8, 0, 0:3] = float("nan")
            vv["k"][0, :8, 0, 27:30] = float("inf")

    unhealed_hits = _run_4q(st16)
    t_h0 = time.perf_counter()
    healed_words = st16.guard.verify_and_heal_all_stripes(st16.layer_states)
    heal_ms = (time.perf_counter() - t_h0) * 1000.0

    healed_u16 = torch.stack(
        [st16.layer_states[li]["c2_k"][0, :8, :1, :48].contiguous().view(torch.uint16) for li in range(adapter.num_layers)],
        dim=0,
    ).cpu().numpy()
    orig_f32 = torch.from_numpy(orig_u16.copy()).view(torch.bfloat16).float()
    healed_f32 = torch.from_numpy(healed_u16.copy()).view(torch.bfloat16).float()
    tamper_max_diff = float((orig_f32 - healed_f32).abs().max().item())
    tamper_u16_exact = bool(np.array_equal(orig_u16, healed_u16))
    post_heal_hits = _run_4q(st16)

    tamper_res = {
        "protected_pages": adapter.num_layers * 8,
        "corrupted_bf16_scalars": adapter.num_layers * 8 * 6,
        "clean_hits": clean_hits,
        "unhealed_hits": unhealed_hits,
        "healed_u64_words": int(healed_words),
        "heal_latency_ms": round(heal_ms, 3),
        "max_abs_diff": tamper_max_diff,
        "u16_bit_exact": tamper_u16_exact,
        "post_heal_hits": post_heal_hits,
    }
    print("  Tamper-Heal:", tamper_res, flush=True)
    del st16, prep16
    cleanup_cuda()

    # --- Gate 10D-2: 64K Long-Video Multi-Turn Branching Rollback ---
    print("\n[Gate 10D-2] 64K Long-Video Multi-Turn Branching Rollback...", flush=True)
    vid64, specs64 = generate_video_multiniah(65536, k_needles=4, seed=43)
    vq64, _ = build_video_prompts(specs64)
    msgs64 = build_haystack_messages("video", vid64, vq64[0][2])
    prep64 = adapter.prepare_multimodal_inputs(msgs64, add_generation_prompt=True)
    p_end64 = adapter.find_visual_prefix_end(prep64)
    st64 = adapter.init_state(with_guard=True)
    st64, _ = adapter.prefill_prepared(prep64, start_idx=0, end_idx=p_end64, state=st64, chunk_size=256)
    st64.guard.seal(st64.layer_states)
    ckpt64 = st64.shallow_copy(keep_guard=True)

    # Branch A (ALPHA)
    st_a = ckpt64.shallow_copy()
    st_a, lg_a = adapter.prefill_text_query_suffix(vq64[0][2], st_a, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    pred_a, _ = adapter.generate_from_logits(lg_a, st_a, max_new_tokens=16)
    da_a, db_a = ckpt64.guard.record_turn_delta("ALPHA", st_a.pos_cursor)
    t_rb0 = time.perf_counter()
    ckpt64.guard.rollback_turn_delta(da_a, db_a)
    st_b = ckpt64.shallow_copy()
    rb_a_ms = (time.perf_counter() - t_rb0) * 1000.0
    del st_a

    # Branch B (BRAVO)
    st_b, lg_b = adapter.prefill_text_query_suffix(vq64[1][2], st_b, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    pred_b, _ = adapter.generate_from_logits(lg_b, st_b, max_new_tokens=16)
    da_b, db_b = ckpt64.guard.record_turn_delta("BRAVO", st_b.pos_cursor)
    t_rb1 = time.perf_counter()
    ckpt64.guard.rollback_turn_delta(da_b, db_b)
    st_a2 = ckpt64.shallow_copy()
    rb_b_ms = (time.perf_counter() - t_rb1) * 1000.0
    del st_b

    # Replay Branch A
    st_a2, lg_a2 = adapter.prefill_text_query_suffix(vq64[0][2], st_a2, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    pred_a2, _ = adapter.generate_from_logits(lg_a2, st_a2, max_new_tokens=16)
    replay_diff = float((lg_a - lg_a2).abs().max().item())
    rollback_res = {
        "ctx_tokens": p_end64,
        "branch_a": {"key": vq64[0][0], "code": vq64[0][1], "pred": pred_a.strip(), "hit": extract_6digit_hit(pred_a, vq64[0][1]), "rollback_ms": round(rb_a_ms, 3)},
        "branch_b": {"key": vq64[1][0], "code": vq64[1][1], "pred": pred_b.strip(), "hit": extract_6digit_hit(pred_b, vq64[1][1]), "rollback_ms": round(rb_b_ms, 3)},
        "replay_max_logits_diff": replay_diff,
        "replay_pred_exact": (pred_a == pred_a2),
    }
    print("  64K Rollback:", rollback_res, flush=True)
    del ckpt64, st64, st_a2, prep64
    cleanup_cuda()

    # --- Gate 10D-3: Single RTX PRO 6000 BF16 Throughput & Memory Scaling (4K -> 256K) ---
    print("\n[Gate 10D-3] RTX PRO 6000 BF16 Decode TPS & VRAM Scaling (4K -> 256K)...", flush=True)
    tps_table: Dict[str, Any] = {}
    native_alive = True
    for ctx in [4096, 16384, 32768, 65536, 131072, 262144]:
        k_tag = f"{ctx // 1024}k"
        nat_t = _bench_native_tps(model, processor, "video", ctx) if native_alive else {"status": "SKIPPED_PREV_OOM"}
        if nat_t.get("status") == "OOM":
            native_alive = False
        td_off = _bench_threedoor_tps(adapter, ctx, guard_on=False)
        td_on = _bench_threedoor_tps(adapter, ctx, guard_on=True)
        oh_pct = ((td_on["ms_per_tok"] - td_off["ms_per_tok"]) / td_off["ms_per_tok"]) * 100.0
        tps_table[k_tag] = {
            "native_bf16": nat_t,
            "threedoor_guard_off": td_off,
            "threedoor_guard_on": td_on,
            "guard_overhead_pct": round(oh_pct, 3),
        }
        print(
            f"  [{k_tag}] Native={nat_t.get('decode_tps', nat_t['status'])} tok/s ({nat_t.get('peak_vram_mb', '-')} MB) | "
            f"3Door OFF={td_off['decode_tps']} | 3Door ON={td_on['decode_tps']} ({oh_pct:+.2f}%), VRAM={td_on['peak_vram_mb']:.0f} MB",
            flush=True,
        )

    out_data = {
        "gate10c_spikes": gate10c,
        "gate10d_tamper_heal": tamper_res,
        "gate10d_rollback_64k": rollback_res,
        "gate10d_tps_vram_scaling": tps_table,
    }
    save_partial(out_dir, "dir10_gate10c_10d.json", out_data)
    return out_data


def _load_json_if_exists(p: Path) -> Dict[str, Any]:
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def run_phase_plot_and_report(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    smoke = _load_json_if_exists(out_dir / "dir10_smoke.json")
    g10a = _load_json_if_exists(out_dir / "dir10_gate10a.json")
    g10b_ab = _load_json_if_exists(out_dir / "dir10_gate10b_ablation.json")
    g10b_sc = _load_json_if_exists(out_dir / "dir10_gate10b_scale.json")
    g10cd = _load_json_if_exists(out_dir / "dir10_gate10c_10d.json")

    merged = {
        "title": "Direction 10: Zero-Training Qwen3-VL-8B (Native BF16) -> Unified 2D/3D Spatio-Temporal Three-Door V2",
        "hardware": "Single NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA_VISIBLE_DEVICES=0) + Threadripper 9970X",
        "config": {"c2_exact_cap": 8192, "c2_slots": 4096, "c3_recall_slots": 512, "window_size": 256, "sink_size": 4},
        "smoke": smoke,
        "gate10a": g10a,
        "gate10b_ablation": g10b_ab,
        "gate10b_scale": g10b_sc,
        "gate10c_10d": g10cd,
    }
    save_partial(out_dir, "dir10_results.json", merged)

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: <=8K Parity & 32K/64K Controlled Ablation
    if g10a and g10b_ab:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        # Panel A: Gate 10A <=8K Recall
        tags_a = ["doc_4k_k4", "doc_8k_k4", "video_4k_k4", "video_8k_k4"]
        labels_a = ["Doc 4K\n(K=4)", "Doc 8K\n(K=4)", "Video 4K\n(K=4)", "Video 8K\n(K=4)"]
        nat_a = [g10a[t]["native"].get("per_needle_recall", 0.0) * 100.0 for t in tags_a]
        td_a = [g10a[t]["three_door_v2"].get("per_needle_recall", 0.0) * 100.0 for t in tags_a]
        x = np.arange(len(tags_a))
        w = 0.34
        b1 = axes[0].bar(x - w / 2, nat_a, w, label="Native BF16", color="#d95f02")
        b2 = axes[0].bar(x + w / 2, td_a, w, label="Dir 10 Three-Door V2 (8192/4096)", color="#1b9e77")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels_a)
        axes[0].set_ylim(0, 118)
        axes[0].set_ylabel("Per-Needle Recall (%)")
        axes[0].set_title("Gate 10A: <= 8K Lossless Multimodal Parity")
        axes[0].legend(loc="lower right")
        for bar in list(b1) + list(b2):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=9)

        # Panel B: 32K & 64K Ablation
        ab_tags = ["doc_32k_k4", "video_32k_k4", "doc_64k_k4", "video_64k_k4"]
        ab_labels = ["Doc 32K", "Video 32K", "Doc 64K", "Video 64K"]
        v_keys = ["v2_no_c3", "v2_c3_1d_raw", "v2_c3_2d3d_raw", "v2_full_2d3d_sal"]
        v_names = ["No C3", "C3 + 1D + RawQ (Dir9-style)", "C3 + 2D/3D ST + RawQ", "Full V2 (2D/3D + Z-Salience + Split)"]
        colors = ["#7570b3", "#e6ab02", "#66a61e", "#1b9e77"]
        x2 = np.arange(len(ab_tags))
        w2 = 0.19
        for vi, (vk, vn, col) in enumerate(zip(v_keys, v_names, colors)):
            vals = [g10b_ab[t][vk].get("per_needle_recall", 0.0) * 100.0 for t in ab_tags]
            bars = axes[1].bar(x2 + (vi - 1.5) * w2, vals, w2, label=vn, color=col)
            for bar in bars:
                axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(ab_labels)
        axes[1].set_ylim(0, 136)
        axes[1].set_ylabel("Per-Needle Recall (%)")
        axes[1].set_title("Gate 10B: Controlled 32K / 64K Ablation (K=4)")
        axes[1].legend(loc="upper center", ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_dir10_8k_parity_and_ablation.png", dpi=180)
        plt.close(fig)

    # Fig 2: Long-Context Doc (16K-128K) & Video (16K-256K) Multi-NIAH Scaling
    if g10b_sc:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        doc_l = g10b_sc.get("doc_long_niah", [])
        if doc_l:
            d_labels = [f"{r['target_tokens']//1024}K\nK={r['k_needles']}" for r in doc_l]
            d_vals = [r["per_needle_recall"] * 100.0 for r in doc_l]
            bars = axes[0].bar(np.arange(len(d_labels)), d_vals, width=0.52, color="#1b9e77")
            for bar in bars:
                axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=9)
            axes[0].set_xticks(np.arange(len(d_labels)))
            axes[0].set_xticklabels(d_labels)
            axes[0].set_ylim(0, 118)
            axes[0].set_ylabel("Per-Needle Recall (%)")
            axes[0].set_title("2D High-Res Document Multi-NIAH (16K–128K)")

        vid_l = g10b_sc.get("video_long_niah", [])
        if vid_l:
            v_labels = [f"{r['target_tokens']//1024}K\nK={r['k_needles']}" for r in vid_l]
            v_vals = [r["per_needle_recall"] * 100.0 for r in vid_l]
            bars = axes[1].bar(np.arange(len(v_labels)), v_vals, width=0.52, color="#2b8cbe")
            for bar in bars:
                axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=9)
            axes[1].set_xticks(np.arange(len(v_labels)))
            axes[1].set_xticklabels(v_labels)
            axes[1].set_ylim(0, 118)
            axes[1].set_ylabel("Per-Needle Recall (%)")
            axes[1].set_title("3D Long-Video Multi-NIAH (16K–256K)")

        fig.tight_layout()
        fig.savefig(out_dir / "fig2_dir10_doc_and_video_multiniah.png", dpi=180)
        plt.close(fig)

    # Fig 3: RTX PRO 6000 BF16 VRAM, Decode TPS & Rust Guard Overhead
    tps_t = g10cd.get("gate10d_tps_vram_scaling", {})
    if tps_t:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        ctxs = ["4k", "16k", "32k", "64k", "128k", "256k"]
        ctxs = [c for c in ctxs if c in tps_t]
        x = np.arange(len(ctxs))

        nat_tps = [tps_t[c]["native_bf16"].get("decode_tps", 0.0) if tps_t[c]["native_bf16"].get("status") == "OK" else np.nan for c in ctxs]
        off_tps = [tps_t[c]["threedoor_guard_off"]["decode_tps"] for c in ctxs]
        on_tps = [tps_t[c]["threedoor_guard_on"]["decode_tps"] for c in ctxs]

        axes[0].plot(x, nat_tps, "o--", color="#d95f02", linewidth=2, label="Native BF16 Full-KV")
        axes[0].plot(x, off_tps, "s-", color="#7570b3", linewidth=2, label="Three-Door V2 (Guard OFF)")
        axes[0].plot(x, on_tps, "^-", color="#1b9e77", linewidth=2, label="Three-Door V2 (8-Stripe Guard ON)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([c.upper() for c in ctxs])
        axes[0].set_ylabel("Decode Throughput (tok/s)")
        axes[0].set_title("Single RTX PRO 6000 BF16 Decode TPS (4K–256K)")
        axes[0].legend(loc="best", fontsize=8)

        nat_vram = [tps_t[c]["native_bf16"].get("peak_vram_mb", np.nan) / 1024.0 if tps_t[c]["native_bf16"].get("status") == "OK" else np.nan for c in ctxs]
        on_vram = [tps_t[c]["threedoor_guard_on"]["peak_vram_mb"] / 1024.0 for c in ctxs]
        axes[1].plot(x, nat_vram, "o--", color="#d95f02", linewidth=2, label="Native BF16 Peak VRAM (GB)")
        axes[1].plot(x, on_vram, "^-", color="#1b9e77", linewidth=2, label="Three-Door V2 Peak VRAM (GB)")
        axes[1].axhline(95.6, color="red", linestyle=":", label="RTX PRO 6000 96 GB Ceiling")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([c.upper() for c in ctxs])
        axes[1].set_ylabel("Peak GPU VRAM (GB)")
        axes[1].set_title("Single RTX PRO 6000 Memory Envelope (O(T) vs O(1))")
        axes[1].legend(loc="best", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "fig3_dir10_pro6000_vram_tps_and_guard.png", dpi=180)
        plt.close(fig)

    print(f"[Plot] Saved figures & dir10_results.json into {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=["smoke", "gate10a", "gate10b_ablation", "gate10b_scale", "gate10c_10d", "plot", "all"],
    )
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "dir10_vlm_qwen3_8b"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "plot":
        run_phase_plot_and_report(out_dir)
        return

    model, processor = load_model_and_processor(args.model_dir)
    if args.phase in ("smoke", "all"):
        run_phase_smoke(model, processor, out_dir)
    if args.phase in ("gate10a", "all"):
        run_phase_gate10a(model, processor, out_dir)
    if args.phase in ("gate10b_ablation", "all"):
        run_phase_gate10b_ablation(model, processor, out_dir)
    if args.phase in ("gate10b_scale", "all"):
        run_phase_gate10b_scale(model, processor, out_dir)
    if args.phase in ("gate10c_10d", "all"):
        run_phase_gate10c_10d(model, processor, out_dir)
    if args.phase == "all":
        run_phase_plot_and_report(out_dir)


if __name__ == "__main__":
    main()
