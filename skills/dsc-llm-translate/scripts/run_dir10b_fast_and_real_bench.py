#!/usr/bin/env python3
"""Direction 10b Benchmark Suite:
  1. Blackwell SM 12.0 Triton + CUDA-Graph T=1 Decode TPS vs Native BF16 & Dir 10 Eager (4K -> 256K)
  2. Real MMLongBench-Doc (17 real 40-198 page PDFs, 139 real QA pairs)
  3. Real Video-MME Long (21 real 30-60 min MP4s, 63 real QA pairs @ ~50K + 135K/250K ultra-dense)
  4. Publication Figures & Final Report
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import glob
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import torch
import torch.nn.functional as F
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

from sm120_fast_decode import ThreeDoorBlackwellFastSession
from synthetic_vlm_bench_gen import generate_doc_multiniah, generate_video_multiniah
from three_door_qwen3_vl import (
    ThreeDoorQwen3VLAdapter,
    ThreeDoorVLMConfig,
    ThreeDoorVLMState,
    peak_vram_mb,
    reset_peak_vram,
)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def host_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def configure_processor(processor: Any) -> Any:
    processor.video_processor.do_sample_frames = False
    processor.video_processor.size = {"longest_edge": 512 * 512 * 2500, "shortest_edge": 4096}
    return processor


def load_model_and_processor(model_dir: str):
    processor = configure_processor(AutoProcessor.from_pretrained(model_dir))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    return model, processor


def save_json(out_dir: Path, name: str, data: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {p}", flush=True)


def load_json(p: Path) -> Dict[str, Any]:
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Phase 1: Blackwell SM 12.0 Triton + CUDA-Graph TPS Scaling & Profiling
# ---------------------------------------------------------------------------
def _bench_native_tps(model, processor, ctx: int, decode_steps: int = 64) -> Dict[str, Any]:
    items, _ = generate_video_multiniah(ctx, 1, 42)
    msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
    cleanup_cuda()
    reset_peak_vram()
    try:
        inp = processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        seq_len = int(inp["input_ids"].shape[1])
        inp_gpu = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        with torch.no_grad():
            cache = DynamicCache(config=model.config.text_config)
            out = model(**inp_gpu, past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            rd = model.model.rope_deltas
            del inp_gpu, out

            times: List[float] = []
            cur_pos = seq_len
            for s in range(decode_steps + 8):
                t0 = time.perf_counter()
                tok_t = torch.tensor([[next_tok]], device="cuda:0", dtype=torch.long)
                p3 = torch.full((3, 1, 1), cur_pos, device="cuda:0", dtype=torch.long) + rd.view(1, 1, 1)
                pos_4 = torch.cat([torch.tensor([[[cur_pos]]], device="cuda:0"), p3], dim=0)
                o = model.model.language_model(input_ids=tok_t, position_ids=pos_4, past_key_values=cache, use_cache=True)
                lg = model.lm_head(o.last_hidden_state[:, -1:, :])
                next_tok = int(lg[0, -1].argmax().item())
                torch.cuda.synchronize()
                if s >= 8:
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


def _profile_fast_stages(fast: ThreeDoorBlackwellFastSession) -> Dict[str, float]:
    """CUDA-event micro-profiling of one 36-layer step_t1 breakdown."""
    from sm120_triton_ops import (
        triton_qknorm_mrope_scatter_t1,
        triton_residual_add_rmsnorm_bf16,
        triton_rmsnorm_door1_bf16,
        triton_swiglu_bf16,
        triton_three_door_flash_decode_t1,
    )

    lm = fast.model.model.language_model
    layers = lm.layers
    t_gemv, t_attn, t_micro = 0.0, 0.0, 0.0
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Warmup
    fast._decode_graph.replay()
    torch.cuda.synchronize()

    n_rep = 20
    gemv_ms, attn_ms, micro_ms = [], [], []
    for _ in range(n_rep):
        g_sum, a_sum, m_sum = 0.0, 0.0, 0.0
        for li in range(fast.num_layers):
            layer = layers[li]
            attn = layer.self_attn

            ev0.record()
            triton_rmsnorm_door1_bf16(fast.x_buf, layer.input_layernorm.weight, fast.norm_buf, eps=fast.rms_eps, door1_enabled=(li == 0))
            ev1.record(); torch.cuda.synchronize(); m_sum += ev0.elapsed_time(ev1)

            ev0.record()
            torch.mm(fast.norm_buf, layer._w_qkv_t, out=fast.qkv_buf)
            ev1.record(); torch.cuda.synchronize(); g_sum += ev0.elapsed_time(ev1)

            ev0.record()
            triton_qknorm_mrope_scatter_t1(
                fast.qkv_buf[0], attn.q_norm.weight, attn.k_norm.weight, fast.inv_freq_half,
                fast.pos_rope_buf, fast.p_len_buf, fast.q_buf, fast.p_k_buf[li], fast.p_v_buf[li], fast.p_kp_buf[li], eps=fast.rms_eps
            )
            ev1.record(); torch.cuda.synchronize(); m_sum += ev0.elapsed_time(ev1)

            ev0.record()
            triton_three_door_flash_decode_t1(
                fast.q_buf, fast.p_k_buf[li], fast.p_v_buf[li], fast.p_len_buf,
                fast.c2_k_buf[li], fast.c2_v_buf[li], fast.c2_lens_buf[li],
                fast.mid_o_buf, fast.mid_lse_buf, fast.attn_out_buf[0], scale=fast.scale
            )
            ev1.record(); torch.cuda.synchronize(); a_sum += ev0.elapsed_time(ev1)

            ev0.record()
            torch.mm(fast.attn_out_buf, layer._w_o_t, out=fast.o_buf)
            ev1.record(); torch.cuda.synchronize(); g_sum += ev0.elapsed_time(ev1)

            ev0.record()
            triton_residual_add_rmsnorm_bf16(fast.x_buf, fast.o_buf, layer.post_attention_layernorm.weight, fast.norm_buf, eps=fast.rms_eps)
            ev1.record(); torch.cuda.synchronize(); m_sum += ev0.elapsed_time(ev1)

            ev0.record()
            torch.mm(fast.norm_buf, layer._w_gu_t, out=fast.gu_buf)
            ev1.record(); torch.cuda.synchronize(); g_sum += ev0.elapsed_time(ev1)

            ev0.record()
            triton_swiglu_bf16(fast.gu_buf[0], fast.swiglu_buf[0], inter_size=fast.inter_size, use_j_parity=False)
            ev1.record(); torch.cuda.synchronize(); m_sum += ev0.elapsed_time(ev1)

            ev0.record()
            torch.mm(fast.swiglu_buf, layer._w_down_t, out=fast.mlp_out_buf)
            ev1.record(); torch.cuda.synchronize(); g_sum += ev0.elapsed_time(ev1)
            fast.x_buf.add_(fast.mlp_out_buf)

        ev0.record()
        torch.mm(fast.norm_buf, fast.model._lm_head_t, out=fast.logits_buf)
        ev1.record(); torch.cuda.synchronize(); g_sum += ev0.elapsed_time(ev1)
        gemv_ms.append(g_sum); attn_ms.append(a_sum); micro_ms.append(m_sum)

    return {
        "gemv_ms": round(float(np.mean(gemv_ms)), 3),
        "triton_three_door_attn_ms": round(float(np.mean(attn_ms)), 3),
        "triton_micro_ops_ms": round(float(np.mean(micro_ms)), 3),
    }


def run_phase_tps_bench(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: BLACKWELL SM 12.0 TPS BENCH (4K -> 256K) ===", flush=True)
    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096, c3_recall_slots=512))
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)

    # Load Dir 10 eager TPS results for comparison if present
    dir10_cd = load_json(REPO_ROOT / "results" / "dir10_vlm_qwen3_8b" / "dir10_gate10c_10d.json").get("gate10d_tps_vram_scaling", {})

    tps_table: Dict[str, Any] = {}
    native_alive = True
    stage_profile_16k: Dict[str, float] = {}

    for ctx in [4096, 16384, 32768, 65536, 131072, 262144]:
        k_tag = f"{ctx // 1024}k"
        nat_t = _bench_native_tps(model, processor, ctx) if native_alive else {"status": "SKIPPED_PREV_OOM"}
        if nat_t.get("status") == "OOM":
            native_alive = False

        items, _ = generate_video_multiniah(ctx, 1, 42)
        msgs = [{"role": "user", "content": [{"type": "video", "video": items}, {"type": "text", "text": "Summarize."}]}]
        cleanup_cuda()
        reset_peak_vram()
        prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True)
        seq_len = int(prep["input_ids"].shape[1])

        st = adapter.init_state(with_guard=True)
        st, first_lg = adapter.prefill_prepared(prep, state=st, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        seed_tok = int(first_lg[0, -1].argmax().item())

        tps_off, ms_off = fast.bench_decode_loop(seed_tok, st, warmup=8, steps=64, guard_on=False)
        tps_on, ms_on = fast.bench_decode_loop(seed_tok, st, warmup=8, steps=64, guard_on=True)
        oh_pct = ((ms_on - ms_off) / ms_off) * 100.0
        pk_vram = peak_vram_mb()
        rss = host_rss_mb()

        if ctx == 16384:
            fast.load_from_state(st)
            stage_profile_16k = _profile_fast_stages(fast)
            print("  [Profile @ 16K eager event sum]:", stage_profile_16k, flush=True)

        eager_tps = dir10_cd.get(k_tag, {}).get("threedoor_guard_on", {}).get("decode_tps")
        tps_table[k_tag] = {
            "seq_len": seq_len,
            "native_bf16": nat_t,
            "dir10_eager_tps": eager_tps,
            "dir10b_fast_guard_off": {"decode_tps": round(tps_off, 2), "ms_per_tok": round(ms_off, 2)},
            "dir10b_fast_guard_on": {
                "decode_tps": round(tps_on, 2),
                "ms_per_tok": round(ms_on, 2),
                "peak_vram_mb": round(pk_vram, 2),
                "host_rss_mb": round(rss, 2),
            },
            "guard_overhead_pct": round(oh_pct, 3),
        }
        print(
            f"  [{k_tag}] Native={nat_t.get('decode_tps', nat_t['status'])} tok/s ({nat_t.get('peak_vram_mb', '-')} MB) | "
            f"Eager={eager_tps} | Dir10b OFF={tps_off:.2f} | Dir10b ON={tps_on:.2f} tok/s ({oh_pct:+.2f}%), VRAM={pk_vram:.0f} MB",
            flush=True,
        )
        del st, prep
        cleanup_cuda()

    out = {"tps_scaling": tps_table, "stage_profile_16k": stage_profile_16k}
    save_json(out_dir, "dir10b_tps_bench.json", out)
    return out


# ---------------------------------------------------------------------------
# Phase 2: Real MMLongBench-Doc (17 Real Long PDFs, 139 Real QA Pairs)
# ---------------------------------------------------------------------------
def _render_pdf_pages(pdf_path: Path, max_side: int = 896) -> List[Image.Image]:
    doc = pdfium.PdfDocument(str(pdf_path))
    pages: List[Image.Image] = []
    for i in range(len(doc)):
        page = doc[i]
        w, h = page.get_size()
        scale = float(max_side) / max(float(w), float(h), 1.0)
        bmp = page.render(scale=scale)
        pil_img = bmp.to_pil().convert("RGB")
        pages.append(pil_img)
    return pages


def _normalize_str(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\$,%]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .\"'`")


def _extract_number(s: str) -> Optional[float]:
    cleaned = str(s).replace(",", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return float(m[0])
    except Exception:
        return None


def score_mmlongbench_answer(pred: str, gold: str, fmt: str) -> Tuple[bool, float]:
    """Official-style MMLongBench-Doc scoring across Int/Float/Str/List/None."""
    p_clean = str(pred).strip()
    g_clean = str(gold).strip()
    p_low = p_clean.lower()
    g_low = g_clean.lower()

    if fmt == "None" or "not answerable" in g_low:
        hit = ("not answerable" in p_low) or ("unanswerable" in p_low) or ("cannot be determined" in p_low) or ("not mentioned" in p_low)
        return hit, 1.0 if hit else 0.0

    if "not answerable" in p_low:
        return False, 0.0

    if fmt in ("Int", "Float"):
        pv = _extract_number(p_clean)
        gv = _extract_number(g_clean)
        if pv is not None and gv is not None:
            # Handle percentage vs decimal equivalence (e.g., 12.1% vs 12.1)
            tol = max(1e-4, abs(gv) * 0.015)
            hit = abs(pv - gv) <= tol
            if (not hit) and ("%" in g_clean):
                hit = abs(pv * 100.0 - gv) <= max(1e-4, abs(gv) * 0.015)
            return hit, 1.0 if hit else 0.0

    if fmt == "List":
        try:
            g_list = ast.literal_eval(g_clean)
            if not isinstance(g_list, list):
                g_list = [g_clean]
        except Exception:
            g_list = [x.strip() for x in g_clean.split(",") if x.strip()]
        g_norm = [_normalize_str(x) for x in g_list]
        matched = sum(1 for x in g_norm if x and (x in _normalize_str(p_clean)))
        rec = matched / max(1, len(g_norm))
        return rec >= 0.999, rec

    # Str
    pn = _normalize_str(p_clean)
    gn = _normalize_str(g_clean)
    if not gn:
        return False, 0.0
    if gn in pn or pn == gn:
        return True, 1.0
    # Token overlap F1
    pt = set(pn.split())
    gt = set(gn.split())
    if not pt or not gt:
        return False, 0.0
    inter = len(pt & gt)
    f1 = (2.0 * inter) / (len(pt) + len(gt))
    return f1 >= 0.75, f1


def _build_doc_qa_prompt(q: str, fmt: str) -> str:
    return (
        "Read the attached multi-page document carefully and answer the question concisely.\n"
        "Rules: Give ONLY the final answer (number, short phrase, or list). "
        "If the document does not provide enough information to answer, reply exactly: Not answerable.\n"
        f"Question: {q}"
    )


def _native_chunked_prefill_cache(
    model,
    embeds: torch.Tensor,
    pos_3d: torch.Tensor,
    vis_mask: torch.Tensor,
    ds_all: List[torch.Tensor],
    prefix_end: int,
    chunk_size: int = 4096,
):
    """Exact causal chunked prefill into DynamicCache with zero gradient graph retention."""
    base_cache = DynamicCache(config=model.config.text_config)
    pos_4d_full = torch.cat([torch.arange(prefix_end, device="cuda:0").view(1, 1, -1), pos_3d], dim=0)
    ds_off = 0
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
    return base_cache


def _native_decode_one_qa(
    model,
    tokenizer,
    base_cache,
    prefix_end: int,
    rd0: int,
    prompt_txt: str,
    max_new_tokens: int,
) -> Tuple[str, int, float]:
    """Decode one QA in-place on shared `base_cache`, then crop back to `prefix_end`."""
    suf_ids = tokenizer(
        f"{prompt_txt}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt"
    )["input_ids"].to("cuda:0")
    q_len = int(suf_ids.shape[1])
    p_seq = torch.arange(prefix_end, prefix_end + q_len, device="cuda:0", dtype=torch.long)
    p_4d = torch.cat([p_seq.view(1, 1, q_len), (p_seq + rd0).view(1, 1, q_len).expand(3, 1, q_len)], dim=0)
    eos_ids = {int(model.config.text_config.eos_token_id), 151645, 151643}
    out_ids: List[int] = []
    dt_s = 0.0
    try:
        o = model.model.language_model(
            input_ids=suf_ids,
            position_ids=p_4d,
            past_key_values=base_cache,
            cache_position=p_seq,
            use_cache=True,
        )
        lg = model.lm_head(o.last_hidden_state[:, -1:, :])
        cur_tok = int(lg[0, -1].argmax().item())
        cur_pos = prefix_end + q_len
        t_d0 = time.perf_counter()
        for _ in range(max_new_tokens):
            if cur_tok in eos_ids:
                break
            out_ids.append(cur_tok)
            tok_t = torch.tensor([[cur_tok]], device="cuda:0", dtype=torch.long)
            p4 = torch.cat([
                torch.tensor([[[cur_pos]]], device="cuda:0"),
                torch.full((3, 1, 1), cur_pos + rd0, device="cuda:0"),
            ], dim=0)
            o1 = model.model.language_model(
                input_ids=tok_t,
                position_ids=p4,
                past_key_values=base_cache,
                cache_position=torch.tensor([cur_pos], device="cuda:0", dtype=torch.long),
                use_cache=True,
            )
            lg1 = model.lm_head(o1.last_hidden_state[:, -1:, :])
            cur_tok = int(lg1[0, -1].argmax().item())
            cur_pos += 1
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t_d0
    finally:
        base_cache.crop(prefix_end)
    pred = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return pred, len(out_ids), dt_s


def _native_probe_decode_tps(model, tokenizer, base_cache, prefix_end: int, rd0: int, warmup: int = 4, steps: int = 32) -> float:
    """Measure fixed-step Native BF16 decode TPS without early EOS stop, then crop cache."""
    suf_ids = tokenizer("Summarize.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda:0")
    q_len = int(suf_ids.shape[1])
    p_seq = torch.arange(prefix_end, prefix_end + q_len, device="cuda:0", dtype=torch.long)
    p_4d = torch.cat([p_seq.view(1, 1, q_len), (p_seq + rd0).view(1, 1, q_len).expand(3, 1, q_len)], dim=0)
    times: List[float] = []
    try:
        o = model.model.language_model(
            input_ids=suf_ids,
            position_ids=p_4d,
            past_key_values=base_cache,
            cache_position=p_seq,
            use_cache=True,
        )
        cur_tok = int(model.lm_head(o.last_hidden_state[:, -1:, :])[0, -1].argmax().item())
        cur_pos = prefix_end + q_len
        for s in range(warmup + steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tok_t = torch.tensor([[cur_tok]], device="cuda:0", dtype=torch.long)
            p4 = torch.cat([
                torch.tensor([[[cur_pos]]], device="cuda:0"),
                torch.full((3, 1, 1), cur_pos + rd0, device="cuda:0"),
            ], dim=0)
            o1 = model.model.language_model(
                input_ids=tok_t,
                position_ids=p4,
                past_key_values=base_cache,
                cache_position=torch.tensor([cur_pos], device="cuda:0", dtype=torch.long),
                use_cache=True,
            )
            cur_tok = int(model.lm_head(o1.last_hidden_state[:, -1:, :])[0, -1].argmax().item())
            torch.cuda.synchronize()
            if s >= warmup:
                times.append(time.perf_counter() - t0)
            cur_pos += 1
    finally:
        base_cache.crop(prefix_end)
    return float(len(times) / sum(times)) if times and sum(times) > 0 else 0.0


def _eval_native_pdf_questions(model, processor, pages: List[Image.Image], q_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate all questions on one PDF with Native BF16 using chunked prefill & in-place cache crop."""
    cleanup_cuda()
    reset_peak_vram()
    dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
    inp = processor.apply_chat_template(dummy_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = inp["input_ids"][0]
    ve = torch.nonzero(ids == 151653, as_tuple=False).squeeze(-1)
    prefix_end = int(ve[-1].item()) + 1 if ve.numel() > 0 else int(ids.shape[0])

    try:
        with torch.no_grad():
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

            base_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, img_mask, ds_all, prefix_end, chunk_size=4096)
            del embeds, ds_all, img_mask, pos_3d
            cleanup_cuda()

            qa_results: List[Dict[str, Any]] = []
            decode_times: List[float] = []
            decode_toks: int = 0
            for r in q_rows:
                prompt_txt = _build_doc_qa_prompt(r["question"], r["answer_format"])
                pred, n_tok, dt_s = _native_decode_one_qa(
                    model, processor.tokenizer, base_cache, prefix_end, rd0, prompt_txt, max_new_tokens=48
                )
                if n_tok > 1:
                    decode_times.append(dt_s)
                    decode_toks += n_tok
                hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
                qa_results.append({"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": pred, "hit": hit, "score": round(sc, 3)})

            if decode_times and sum(decode_times) > 0:
                tps = decode_toks / sum(decode_times)
            else:
                tps = _native_probe_decode_tps(model, processor.tokenizer, base_cache, prefix_end, rd0, warmup=4, steps=32)

            pk = peak_vram_mb()
            del base_cache
            cleanup_cuda()
            return {"status": "OK", "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 2), "decode_tps": round(tps, 2), "qas": qa_results}
    except torch.OutOfMemoryError as e:
        cleanup_cuda()
        return {"status": "OOM", "prefix_tokens": prefix_end, "peak_vram_mb": round(peak_vram_mb(), 2), "error": str(e)[:120], "qas": []}


def run_phase_mmlongbench_doc(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: REAL MMLongBench-Doc (17 Real Long PDFs, 139 QA Pairs) ===", flush=True)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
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

    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096, c3_recall_slots=512))
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)

    doc_records: List[Dict[str, Any]] = []
    for did, pdf_path, n_pg in valid_docs:
        sub = df[df["doc_id"] == did]
        q_rows = sub.to_dict(orient="records")
        pages = _render_pdf_pages(pdf_path, max_side=896)
        print(f"Doc {did} ({n_pg} pages, {len(q_rows)} QAs)...", flush=True)

        # Native BF16
        nat_res = _eval_native_pdf_questions(model, processor, pages, q_rows)

        # Dir 10b Blackwell Three-Door V2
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
        for r in q_rows:
            prompt_txt = _build_doc_qa_prompt(r["question"], r["answer_format"])
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(prompt_txt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            t_d0 = time.perf_counter()
            pred, out_ids = fast.generate_from_logits(lg, sb, max_new_tokens=48, guard_on=False)
            dt_d = time.perf_counter() - t_d0
            if len(out_ids) > 1:
                td_dec_times.append(dt_d)
                td_dec_toks += len(out_ids)
            hit, sc = score_mmlongbench_answer(pred, r["answer"], r["answer_format"])
            td_qas.append({"question": r["question"], "gold": r["answer"], "fmt": r["answer_format"], "pred": pred.strip(), "hit": hit, "score": round(sc, 3)})
            del sb

        td_pk = peak_vram_mb()
        td_tps = (td_dec_toks / sum(td_dec_times)) if td_dec_times and sum(td_dec_times) > 0 else 0.0
        nat_acc = np.mean([q["hit"] for q in nat_res["qas"]]) * 100.0 if nat_res["qas"] else 0.0
        td_acc = np.mean([q["hit"] for q in td_qas]) * 100.0
        print(
            f"  -> tok={prefix_end} | Native: {nat_res['status']} acc={nat_acc:.1f}% vram={nat_res['peak_vram_mb']} MB tps={nat_res.get('decode_tps', '-')}"
            f" | Dir10b: acc={td_acc:.1f}% vram={td_pk:.0f} MB tps={td_tps:.1f}",
            flush=True,
        )
        doc_records.append({
            "doc_id": did,
            "doc_type": q_rows[0]["doc_type"],
            "pages": n_pg,
            "prefix_tokens": prefix_end,
            "native": nat_res,
            "dir10b_three_door": {
                "status": "OK",
                "prefix_tokens": prefix_end,
                "prefix_s": round(pref_s, 2),
                "peak_vram_mb": round(td_pk, 2),
                "host_rss_mb": round(host_rss_mb(), 2),
                "decode_tps": round(td_tps, 2),
                "qas": td_qas,
            },
        })
        del pref_st, prep, pages
        cleanup_cuda()
        save_json(out_dir, "dir10b_mmlongbench_doc_partial.json", {"docs": doc_records})

    # Aggregate summary
    all_nat = [q for d in doc_records for q in d["native"]["qas"]]
    all_td = [q for d in doc_records for q in d["dir10b_three_door"]["qas"]]
    summary = {
        "n_docs": len(doc_records),
        "n_qas": len(all_td),
        "native_acc_pct": round(float(np.mean([q["hit"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
        "native_score_pct": round(float(np.mean([q["score"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
        "native_oom_docs": sum(1 for d in doc_records if d["native"]["status"] == "OOM"),
        "native_mean_tps": round(float(np.mean([d["native"]["decode_tps"] for d in doc_records if d["native"]["status"] == "OK" and d["native"]["decode_tps"] > 0])), 2),
        "native_max_vram_mb": round(float(max(d["native"]["peak_vram_mb"] for d in doc_records)), 2),
        "dir10b_acc_pct": round(float(np.mean([q["hit"] for q in all_td]) * 100.0), 2),
        "dir10b_score_pct": round(float(np.mean([q["score"] for q in all_td]) * 100.0), 2),
        "dir10b_mean_tps": round(float(np.mean([d["dir10b_three_door"]["decode_tps"] for d in doc_records if d["dir10b_three_door"]["decode_tps"] > 0])), 2),
        "dir10b_max_vram_mb": round(float(max(d["dir10b_three_door"]["peak_vram_mb"] for d in doc_records)), 2),
    }
    out = {"summary": summary, "docs": doc_records}
    save_json(out_dir, "dir10b_mmlongbench_doc.json", out)
    print("MMLONGBENCH_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 3: Real Video-MME Long (21 Real 30-60 min MP4s, 63 QA Pairs)
# ---------------------------------------------------------------------------
def _decode_video_uniform_frames(mp4_path: Path, num_frames: int, size: int = 512) -> List[Image.Image]:
    """Decode `num_frames` evenly spaced frames at crisp `size x size` via PyAV seeking."""
    container = av.open(str(mp4_path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    dur = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else 0.0
    if dur <= 0.0 and container.duration:
        dur = float(container.duration) / av.time_base
    if dur <= 0.0:
        dur = 1800.0

    frames: List[Image.Image] = []
    targets = np.linspace(0.02 * dur, 0.98 * dur, num_frames)
    for t_sec in targets:
        pts = int(t_sec / float(stream.time_base))
        container.seek(pts, any_frame=False, backward=True, stream=stream)
        got = None
        for frm in container.decode(video=0):
            got = frm.to_image().convert("RGB").resize((size, size), Image.BICUBIC)
            break
        if got is None and frames:
            got = frames[-1].copy()
        elif got is None:
            got = Image.new("RGB", (size, size), (0, 0, 0))
        frames.append(got)
    container.close()
    return frames


def _build_videomme_prompt(question: str, options: Sequence[str]) -> str:
    opts = "\n".join(str(o) for o in options)
    return (
        "Watch the video and select the best option to answer the multiple-choice question.\n"
        "Respond with ONLY the single option letter (A, B, C, or D).\n"
        f"Question: {question}\n{opts}\nAnswer:"
    )


def _extract_mc_choice(pred: str) -> str:
    m = re.search(r"\b([A-D])\b", str(pred).strip().upper())
    if m:
        return m.group(1)
    for ch in str(pred).strip().upper():
        if ch in ("A", "B", "C", "D"):
            return ch
    return ""


def _eval_native_video_questions(model, processor, frames: List[Image.Image], q_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cleanup_cuda()
    reset_peak_vram()
    dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
    inp = processor.apply_chat_template(dummy_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = inp["input_ids"][0]
    ve = torch.nonzero(ids == 151653, as_tuple=False).squeeze(-1)
    prefix_end = int(ve[-1].item()) + 1 if ve.numel() > 0 else int(ids.shape[0])

    try:
        with torch.no_grad():
            prefix_ids = inp["input_ids"][:, :prefix_end].to("cuda:0")
            prefix_mm = inp["mm_token_type_ids"][:, :prefix_end].to("cuda:0")
            vid_grid = inp["video_grid_thw"].to("cuda:0")
            pos_3d, rope_deltas = model.model.get_rope_index(prefix_ids, prefix_mm, video_grid_thw=vid_grid)
            rd0 = int(rope_deltas.view(-1)[0].item())

            vis_dtype = model.model.visual.dtype
            pvv = inp["pixel_values_videos"]
            v_embs, ds_chunks = [], [[] for _ in range(len(model.model.visual.deepstack_visual_indexes))]
            pv_off = 0
            for row in vid_grid:
                t_tot, h_p, w_p = int(row[0].item()), int(row[1].item()), int(row[2].item())
                for ts in range(0, t_tot, 16):
                    te = min(t_tot, ts + 16)
                    c_t = te - ts
                    np_c = c_t * h_p * w_p
                    g_c = torch.tensor([[c_t, h_p, w_p]], device="cuda:0", dtype=vid_grid.dtype)
                    vo = model.model.visual(pvv[pv_off : pv_off + np_c].to("cuda:0", dtype=vis_dtype), grid_thw=g_c, return_dict=True)
                    pv_off += np_c
                    v_embs.append(vo.pooler_output)
                    for di, df in enumerate(vo.deepstack_features):
                        ds_chunks[di].append(df)
                    del vo
            v_emb_all = torch.cat(v_embs, dim=0)
            ds_all = [torch.cat(ch, dim=0) for ch in ds_chunks]
            del v_embs, ds_chunks, prefix_mm, vid_grid

            embeds = model.get_input_embeddings()(prefix_ids)
            vid_mask = (prefix_ids == model.config.video_token_id)
            embeds[vid_mask] = v_emb_all.to(embeds.dtype)
            del v_emb_all, prefix_ids, inp

            base_cache = _native_chunked_prefill_cache(model, embeds, pos_3d, vid_mask, ds_all, prefix_end, chunk_size=4096)
            del embeds, ds_all, vid_mask, pos_3d
            cleanup_cuda()

            qa_results: List[Dict[str, Any]] = []
            for r in q_rows:
                pt = _build_videomme_prompt(r["question"], r["options"])
                pred, _, _ = _native_decode_one_qa(
                    model, processor.tokenizer, base_cache, prefix_end, rd0, pt, max_new_tokens=16
                )
                choice = _extract_mc_choice(pred)
                hit = (choice == str(r["answer"]).strip().upper())
                qa_results.append({"question_id": r["question_id"], "gold": r["answer"], "pred": pred, "choice": choice, "hit": hit})

            # Apples-to-apples 32-step Native BF16 Decode TPS probe matching Dir 10b
            tps = _native_probe_decode_tps(model, processor.tokenizer, base_cache, prefix_end, rd0, warmup=4, steps=32)
            pk = peak_vram_mb()
            del base_cache
            cleanup_cuda()
            return {"status": "OK", "prefix_tokens": prefix_end, "peak_vram_mb": round(pk, 2), "decode_tps": round(tps, 2), "qas": qa_results}
    except torch.OutOfMemoryError as e:
        cleanup_cuda()
        return {"status": "OOM", "prefix_tokens": prefix_end, "peak_vram_mb": round(peak_vram_mb(), 2), "error": str(e)[:120], "qas": []}


def run_phase_videomme(model, processor, out_dir: Path) -> Dict[str, Any]:
    print("\n=== Phase: REAL Video-MME Long (21 Real Videos, 63 QA Pairs + Ultra-Dense 1024/1900 Frames) ===", flush=True)
    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}
    sub_long = df_v[(df_v["duration"] == "long") & (df_v["videoID"].isin(avail.keys()))]
    long_vids = sorted(sub_long["videoID"].unique().tolist())

    adapter = ThreeDoorQwen3VLAdapter(model, processor, ThreeDoorVLMConfig(c2_exact_cap=8192, c2_slots=4096, c3_recall_slots=512))
    doc_s, _ = generate_doc_multiniah(4096, 1, 99)
    adapter.calibrate_door1(sample_img=doc_s[0])
    fast = ThreeDoorBlackwellFastSession(adapter)

    # 1. Standard Long Regime: 384 frames (~50K tokens) across all 21 real Long videos (63 QAs)
    vid_records_384: List[Dict[str, Any]] = []
    for vi, vid_id in enumerate(long_vids):
        q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
        frames = _decode_video_uniform_frames(avail[vid_id], num_frames=384, size=512)
        print(f"[{vi+1}/{len(long_vids)}] Video {vid_id} (384 frames, {len(q_rows)} QAs)...", flush=True)

        nat_res = _eval_native_video_questions(model, processor, frames, q_rows)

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
        for r in q_rows:
            pt = _build_videomme_prompt(r["question"], r["options"])
            sb = pref_st.shallow_copy()
            sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=16, guard_on=False)
            ch = _extract_mc_choice(pred)
            hit = (ch == str(r["answer"]).strip().upper())
            td_qas.append({"question_id": r["question_id"], "gold": r["answer"], "pred": pred.strip(), "choice": ch, "hit": hit})
            del sb
        # Measure clean 32-step decode TPS on this real 50K video state
        _, lg0 = adapter.prefill_text_query_suffix("Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        td_tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), pref_st, warmup=4, steps=32, guard_on=False)
        td_pk = peak_vram_mb()

        nat_acc = np.mean([q["hit"] for q in nat_res["qas"]]) * 100.0 if nat_res["qas"] else 0.0
        td_acc = np.mean([q["hit"] for q in td_qas]) * 100.0
        print(
            f"  -> tok={prefix_end} | Native: acc={nat_acc:.1f}% vram={nat_res['peak_vram_mb']} MB"
            f" | Dir10b: acc={td_acc:.1f}% vram={td_pk:.0f} MB tps={td_tps:.1f}",
            flush=True,
        )
        vid_records_384.append({
            "videoID": vid_id,
            "domain": q_rows[0]["domain"],
            "prefix_tokens": prefix_end,
            "native": nat_res,
            "dir10b_three_door": {
                "status": "OK",
                "prefix_tokens": prefix_end,
                "prefix_s": round(pref_s, 2),
                "peak_vram_mb": round(td_pk, 2),
                "decode_tps": round(td_tps, 2),
                "qas": td_qas,
            },
        })
        del pref_st, prep, frames
        cleanup_cuda()
        save_json(out_dir, "dir10b_videomme_partial.json", {"std_384f": vid_records_384})

    # 2. Ultra-Dense Stress Regime: 1024 frames (~135K) & 1900 frames (~250K) on first 6 Long videos (18 QAs)
    dense_records: Dict[str, List[Dict[str, Any]]] = {"1024f_135k": [], "1900f_250k": []}
    for tag, nf in [("1024f_135k", 1024), ("1900f_250k", 1900)]:
        print(f"\n--- Ultra-Dense Real Video-MME ({tag}) ---", flush=True)
        for vid_id in long_vids[:6]:
            q_rows = sub_long[sub_long["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(avail[vid_id], num_frames=nf, size=512)
            nat_res = _eval_native_video_questions(model, processor, frames, q_rows) if nf == 1024 else {"status": "SKIP_OR_OOM"}
            if nf == 1900 and vid_id == long_vids[0]:
                # Probe Native once at 1900 frames (~250K) to document OOM
                nat_res = _eval_native_video_questions(model, processor, frames, q_rows[:1])

            cleanup_cuda()
            reset_peak_vram()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=16)
            prefix_end = adapter.find_visual_prefix_end(prep)
            pref_st, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=prefix_end, chunk_size=256)
            td_qas = []
            for r in q_rows:
                pt = _build_videomme_prompt(r["question"], r["options"])
                sb = pref_st.shallow_copy()
                sb, lg = adapter.prefill_text_query_suffix(pt, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
                pred, _ = fast.generate_from_logits(lg, sb, max_new_tokens=16, guard_on=False)
                ch = _extract_mc_choice(pred)
                td_qas.append({"question_id": r["question_id"], "gold": r["answer"], "pred": pred.strip(), "choice": ch, "hit": (ch == str(r["answer"]).strip().upper())})
                del sb
            _, lg0 = adapter.prefill_text_query_suffix("Summarize.", pref_st.shallow_copy(), chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
            td_tps, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), pref_st, warmup=4, steps=32, guard_on=False)
            td_pk = peak_vram_mb()
            print(f"  [{tag}] {vid_id} tok={prefix_end} | Native={nat_res.get('status')} | Dir10b acc={np.mean([q['hit'] for q in td_qas])*100:.1f}%, VRAM={td_pk:.0f} MB, TPS={td_tps:.1f}", flush=True)
            dense_records[tag].append({
                "videoID": vid_id,
                "prefix_tokens": prefix_end,
                "native": nat_res,
                "dir10b_three_door": {"status": "OK", "peak_vram_mb": round(td_pk, 2), "host_rss_mb": round(host_rss_mb(), 2), "decode_tps": round(td_tps, 2), "qas": td_qas},
            })
            del pref_st, prep, frames
            cleanup_cuda()

    all_nat384 = [q for v in vid_records_384 for q in v["native"]["qas"]]
    all_td384 = [q for v in vid_records_384 for q in v["dir10b_three_door"]["qas"]]
    nat_tps_32 = [v["native"].get("decode_tps", 0.0) for v in vid_records_384 if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
    nat_1024_q = [q for v in dense_records["1024f_135k"] for q in v["native"]["qas"]]
    nat_1024_tps = [v["native"].get("decode_tps", 0.0) for v in dense_records["1024f_135k"] if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
    nat_1900_q = [q for v in dense_records["1900f_250k"] for q in v["native"]["qas"]]
    nat_1900_tps = [v["native"].get("decode_tps", 0.0) for v in dense_records["1900f_250k"] if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
    summary = {
        "std_384f_n_videos": len(vid_records_384),
        "std_384f_n_qas": len(all_td384),
        "std_384f_native_acc_pct": round(float(np.mean([q["hit"] for q in all_nat384]) * 100.0), 2) if all_nat384 else 0.0,
        "std_384f_native_mean_tps": round(float(np.mean(nat_tps_32)), 2) if nat_tps_32 else 0.0,
        "std_384f_native_max_vram_mb": round(float(max(v["native"]["peak_vram_mb"] for v in vid_records_384)), 2),
        "std_384f_dir10b_acc_pct": round(float(np.mean([q["hit"] for q in all_td384]) * 100.0), 2),
        "std_384f_dir10b_max_vram_mb": round(float(max(v["dir10b_three_door"]["peak_vram_mb"] for v in vid_records_384)), 2),
        "std_384f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in vid_records_384])), 2),
        "dense_1024f_dir10b_acc_pct": round(float(np.mean([q["hit"] for v in dense_records["1024f_135k"] for q in v["dir10b_three_door"]["qas"]]) * 100.0), 2),
        "dense_1024f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in dense_records["1024f_135k"]])), 2),
        "dense_1024f_dir10b_max_vram_mb": round(float(max(v["dir10b_three_door"]["peak_vram_mb"] for v in dense_records["1024f_135k"])), 2),
        "dense_1024f_native_acc_pct": round(float(np.mean([q["hit"] for q in nat_1024_q]) * 100.0), 2) if nat_1024_q else 0.0,
        "dense_1024f_native_mean_tps": round(float(np.mean(nat_1024_tps)), 2) if nat_1024_tps else 0.0,
        "dense_1024f_native_max_vram_mb": round(float(max((v["native"].get("peak_vram_mb", 0.0) for v in dense_records["1024f_135k"]), default=0.0)), 2),
        "dense_1900f_dir10b_acc_pct": round(float(np.mean([q["hit"] for v in dense_records["1900f_250k"] for q in v["dir10b_three_door"]["qas"]]) * 100.0), 2),
        "dense_1900f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in dense_records["1900f_250k"]])), 2),
        "dense_1900f_dir10b_max_vram_mb": round(float(max(v["dir10b_three_door"]["peak_vram_mb"] for v in dense_records["1900f_250k"])), 2),
        "dense_1900f_native_acc_pct": round(float(np.mean([q["hit"] for q in nat_1900_q]) * 100.0), 2) if nat_1900_q else 0.0,
        "dense_1900f_native_mean_tps": round(float(np.mean(nat_1900_tps)), 2) if nat_1900_tps else 0.0,
        "dense_1900f_native_max_vram_mb": round(float(max((v["native"].get("peak_vram_mb", 0.0) for v in dense_records["1900f_250k"]), default=0.0)), 2),
        "dense_1900f_native_oom_videos": sum(1 for v in dense_records["1900f_250k"] if v["native"].get("status") != "OK"),
    }
    out = {"summary": summary, "std_384f": vid_records_384, "dense": dense_records}
    save_json(out_dir, "dir10b_videomme.json", out)
    print("VIDEOMME_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 3b: Refresh Native BF16 Baselines Only (Preserving Dir 10b JSON Data)
# ---------------------------------------------------------------------------
def run_phase_fix_native_real(model, processor, out_dir: Path) -> None:
    print("\n=== Phase: REFRESH FIXED NATIVE BF16 REAL BASELINES ===", flush=True)

    # Part A: MMLongBench-Doc Native refresh
    doc_path = out_dir / "dir10b_mmlongbench_doc.json"
    if doc_path.exists():
        doc_data = load_json(doc_path)
        df_doc = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
        docs = doc_data.get("docs", [])
        for idx, doc in enumerate(docs):
            did = doc["doc_id"]
            pdf_file = REPO_ROOT / "data" / "mmlongbench_doc" / "documents" / did
            q_rows = df_doc[df_doc["doc_id"] == did].to_dict(orient="records")
            pages = _render_pdf_pages(pdf_file, max_side=896)
            nat_res = _eval_native_pdf_questions(model, processor, pages, q_rows)
            doc["native"] = nat_res
            nat_acc = float(np.mean([q["hit"] for q in nat_res["qas"]]) * 100.0) if nat_res["qas"] else 0.0
            td_acc = float(np.mean([q["hit"] for q in doc["dir10b_three_door"]["qas"]]) * 100.0)
            print(
                f"  [Doc {idx+1}/{len(docs)}] {did} (tok={doc['prefix_tokens']}) | "
                f"Native: {nat_res['status']} acc={nat_acc:.1f}% vram={nat_res['peak_vram_mb']} MB tps={nat_res.get('decode_tps', 0.0)} | "
                f"Dir10b: acc={td_acc:.1f}% vram={doc['dir10b_three_door']['peak_vram_mb']} MB tps={doc['dir10b_three_door']['decode_tps']}",
                flush=True,
            )
            del pages
            cleanup_cuda()
            save_json(out_dir, "dir10b_mmlongbench_doc_native_partial.json", {"docs": docs})

        all_nat = [q for d in docs for q in d["native"]["qas"]]
        all_td = [q for d in docs for q in d["dir10b_three_door"]["qas"]]
        nat_tps_vals = [d["native"]["decode_tps"] for d in docs if d["native"].get("status") == "OK" and d["native"].get("decode_tps", 0.0) > 0]
        td_tps_vals = [d["dir10b_three_door"]["decode_tps"] for d in docs if d["dir10b_three_door"].get("decode_tps", 0.0) > 0]
        doc_data["summary"] = {
            "n_docs": len(docs),
            "n_qas": len(all_td),
            "native_acc_pct": round(float(np.mean([q["hit"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
            "native_score_pct": round(float(np.mean([q["score"] for q in all_nat]) * 100.0), 2) if all_nat else 0.0,
            "native_oom_docs": sum(1 for d in docs if d["native"].get("status") != "OK"),
            "native_mean_tps": round(float(np.mean(nat_tps_vals)), 2) if nat_tps_vals else 0.0,
            "native_max_vram_mb": round(float(max((d["native"].get("peak_vram_mb", 0.0) for d in docs), default=0.0)), 2),
            "dir10b_acc_pct": round(float(np.mean([q["hit"] for q in all_td]) * 100.0), 2) if all_td else 0.0,
            "dir10b_score_pct": round(float(np.mean([q["score"] for q in all_td]) * 100.0), 2) if all_td else 0.0,
            "dir10b_mean_tps": round(float(np.mean(td_tps_vals)), 2) if td_tps_vals else 0.0,
            "dir10b_max_vram_mb": round(float(max((d["dir10b_three_door"].get("peak_vram_mb", 0.0) for d in docs), default=0.0)), 2),
        }
        save_json(out_dir, "dir10b_mmlongbench_doc.json", doc_data)
        print("UPDATED MMLONGBENCH_SUMMARY:", json.dumps(doc_data["summary"], indent=2), flush=True)

    # Part B: Video-MME Native refresh
    vid_path = out_dir / "dir10b_videomme.json"
    if vid_path.exists():
        vid_data = load_json(vid_path)
        df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
        mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
        avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}

        std_recs = vid_data.get("std_384f", [])
        for idx, v in enumerate(std_recs):
            vid_id = v["videoID"]
            q_rows = df_v[(df_v["duration"] == "long") & (df_v["videoID"] == vid_id)].to_dict(orient="records")
            frames = _decode_video_uniform_frames(avail[vid_id], num_frames=384, size=512)
            nat_res = _eval_native_video_questions(model, processor, frames, q_rows)
            v["native"] = nat_res
            nat_acc = float(np.mean([q["hit"] for q in nat_res["qas"]]) * 100.0) if nat_res["qas"] else 0.0
            td_acc = float(np.mean([q["hit"] for q in v["dir10b_three_door"]["qas"]]) * 100.0)
            print(
                f"  [Vid 384f {idx+1}/{len(std_recs)}] {vid_id} | "
                f"Native: {nat_res['status']} acc={nat_acc:.1f}% vram={nat_res['peak_vram_mb']} MB tps={nat_res.get('decode_tps', 0.0)} | "
                f"Dir10b: acc={td_acc:.1f}% vram={v['dir10b_three_door']['peak_vram_mb']} MB tps={v['dir10b_three_door']['decode_tps']}",
                flush=True,
            )
            del frames
            cleanup_cuda()
            save_json(out_dir, "dir10b_videomme_native_partial.json", {"std_384f": std_recs, "dense": vid_data.get("dense", {})})

        dense = vid_data.get("dense", {})
        for tag, nf in [("1024f_135k", 1024), ("1900f_250k", 1900)]:
            recs = dense.get(tag, [])
            for idx, v in enumerate(recs):
                vid_id = v["videoID"]
                q_rows = df_v[(df_v["duration"] == "long") & (df_v["videoID"] == vid_id)].to_dict(orient="records")
                frames = _decode_video_uniform_frames(avail[vid_id], num_frames=nf, size=512)
                nat_res = _eval_native_video_questions(model, processor, frames, q_rows)
                v["native"] = nat_res
                nat_acc = float(np.mean([q["hit"] for q in nat_res["qas"]]) * 100.0) if nat_res["qas"] else 0.0
                td_acc = float(np.mean([q["hit"] for q in v["dir10b_three_door"]["qas"]]) * 100.0)
                print(
                    f"  [Vid {tag} {idx+1}/{len(recs)}] {vid_id} | "
                    f"Native: {nat_res['status']} acc={nat_acc:.1f}% vram={nat_res.get('peak_vram_mb', 0.0)} MB tps={nat_res.get('decode_tps', 0.0)} | "
                    f"Dir10b: acc={td_acc:.1f}% vram={v['dir10b_three_door']['peak_vram_mb']} MB tps={v['dir10b_three_door']['decode_tps']}",
                    flush=True,
                )
                del frames
                cleanup_cuda()
                save_json(out_dir, "dir10b_videomme_native_partial.json", {"std_384f": std_recs, "dense": dense})

        all_nat384 = [q for v in std_recs for q in v["native"].get("qas", [])]
        all_td384 = [q for v in std_recs for q in v["dir10b_three_door"].get("qas", [])]
        nat_384_tps = [v["native"]["decode_tps"] for v in std_recs if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
        d1024 = dense.get("1024f_135k", [])
        d1900 = dense.get("1900f_250k", [])
        nat_1024_q = [q for v in d1024 for q in v["native"].get("qas", [])]
        nat_1024_tps = [v["native"]["decode_tps"] for v in d1024 if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
        nat_1900_q = [q for v in d1900 for q in v["native"].get("qas", [])]
        nat_1900_tps = [v["native"]["decode_tps"] for v in d1900 if v["native"].get("status") == "OK" and v["native"].get("decode_tps", 0.0) > 0]
        vid_data["summary"] = {
            "std_384f_n_videos": len(std_recs),
            "std_384f_n_qas": len(all_td384),
            "std_384f_native_acc_pct": round(float(np.mean([q["hit"] for q in all_nat384]) * 100.0), 2) if all_nat384 else 0.0,
            "std_384f_native_mean_tps": round(float(np.mean(nat_384_tps)), 2) if nat_384_tps else 0.0,
            "std_384f_native_max_vram_mb": round(float(max((v["native"].get("peak_vram_mb", 0.0) for v in std_recs), default=0.0)), 2),
            "std_384f_native_oom_videos": sum(1 for v in std_recs if v["native"].get("status") != "OK"),
            "std_384f_dir10b_acc_pct": round(float(np.mean([q["hit"] for q in all_td384]) * 100.0), 2) if all_td384 else 0.0,
            "std_384f_dir10b_max_vram_mb": round(float(max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in std_recs), default=0.0)), 2),
            "std_384f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in std_recs])), 2) if std_recs else 0.0,
            "dense_1024f_dir10b_acc_pct": round(float(np.mean([q["hit"] for v in d1024 for q in v["dir10b_three_door"]["qas"]]) * 100.0), 2) if d1024 else 0.0,
            "dense_1024f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in d1024])), 2) if d1024 else 0.0,
            "dense_1024f_dir10b_max_vram_mb": round(float(max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in d1024), default=0.0)), 2),
            "dense_1024f_native_acc_pct": round(float(np.mean([q["hit"] for q in nat_1024_q]) * 100.0), 2) if nat_1024_q else 0.0,
            "dense_1024f_native_mean_tps": round(float(np.mean(nat_1024_tps)), 2) if nat_1024_tps else 0.0,
            "dense_1024f_native_max_vram_mb": round(float(max((v["native"].get("peak_vram_mb", 0.0) for v in d1024), default=0.0)), 2),
            "dense_1024f_native_oom_videos": sum(1 for v in d1024 if v["native"].get("status") != "OK"),
            "dense_1900f_dir10b_acc_pct": round(float(np.mean([q["hit"] for v in d1900 for q in v["dir10b_three_door"]["qas"]]) * 100.0), 2) if d1900 else 0.0,
            "dense_1900f_dir10b_mean_tps": round(float(np.mean([v["dir10b_three_door"]["decode_tps"] for v in d1900])), 2) if d1900 else 0.0,
            "dense_1900f_dir10b_max_vram_mb": round(float(max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in d1900), default=0.0)), 2),
            "dense_1900f_native_acc_pct": round(float(np.mean([q["hit"] for q in nat_1900_q]) * 100.0), 2) if nat_1900_q else 0.0,
            "dense_1900f_native_mean_tps": round(float(np.mean(nat_1900_tps)), 2) if nat_1900_tps else 0.0,
            "dense_1900f_native_max_vram_mb": round(float(max((v["native"].get("peak_vram_mb", 0.0) for v in d1900), default=0.0)), 2),
            "dense_1900f_native_oom_videos": sum(1 for v in d1900 if v["native"].get("status") != "OK"),
        }
        save_json(out_dir, "dir10b_videomme.json", vid_data)
        print("UPDATED VIDEOMME_SUMMARY:", json.dumps(vid_data["summary"], indent=2), flush=True)


# ---------------------------------------------------------------------------
# Phase 4: Merge Results & Generate 3 Publication-Quality Figures
# ---------------------------------------------------------------------------
def run_phase_plot(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tps_d = load_json(out_dir / "dir10b_tps_bench.json")
    doc_d = load_json(out_dir / "dir10b_mmlongbench_doc.json")
    vid_d = load_json(out_dir / "dir10b_videomme.json")

    merged = {
        "title": "Direction 10b: Blackwell SM 12.0 Triton+CUDAGraph Fast Three-Door VLM & Real Benchmarks",
        "hardware": "Single NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA_VISIBLE_DEVICES=0)",
        "tps_bench": tps_d,
        "mmlongbench_doc": doc_d,
        "videomme": vid_d,
    }
    save_json(out_dir, "dir10b_results.json", merged)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: TPS Breakthrough + Stage Breakdown & VRAM Envelope
    tps_t = tps_d.get("tps_scaling", {})
    if tps_t:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
        ctxs = [c for c in ["4k", "16k", "32k", "64k", "128k", "256k"] if c in tps_t]
        x = np.arange(len(ctxs))
        nat_tps = [tps_t[c]["native_bf16"].get("decode_tps", np.nan) if tps_t[c]["native_bf16"].get("status") == "OK" else np.nan for c in ctxs]
        eag_tps = [tps_t[c].get("dir10_eager_tps") or np.nan for c in ctxs]
        off_tps = [tps_t[c]["dir10b_fast_guard_off"]["decode_tps"] for c in ctxs]
        on_tps = [tps_t[c]["dir10b_fast_guard_on"]["decode_tps"] for c in ctxs]

        axes[0].plot(x, nat_tps, "o--", color="#d95f02", lw=2.2, label="Native BF16 Full-KV")
        axes[0].plot(x, eag_tps, "d:", color="#7570b3", lw=2.0, label="Dir 10 PyTorch Eager")
        axes[0].plot(x, off_tps, "s-", color="#2b8cbe", lw=2.2, label="Dir 10b Triton+CUDAGraph (Guard OFF)")
        axes[0].plot(x, on_tps, "^-", color="#1b9e77", lw=2.2, label="Dir 10b Triton+CUDAGraph (8-Stripe Guard ON)")
        for i, v in enumerate(on_tps):
            axes[0].text(x[i], v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color="#1b9e77", fontweight="bold")
        axes[0].set_xticks(x); axes[0].set_xticklabels([c.upper() for c in ctxs])
        axes[0].set_ylim(0, max(on_tps) + 18)
        axes[0].set_ylabel("Decode Throughput (tok/s)")
        axes[0].set_title("RTX PRO 6000 BF16 Decode TPS: Dir 10b vs Native")
        axes[0].legend(loc="center right", fontsize=8)

        nat_vram = [tps_t[c]["native_bf16"].get("peak_vram_mb", np.nan) / 1024.0 if tps_t[c]["native_bf16"].get("status") == "OK" else np.nan for c in ctxs]
        on_vram = [tps_t[c]["dir10b_fast_guard_on"]["peak_vram_mb"] / 1024.0 for c in ctxs]
        axes[1].plot(x, nat_vram, "o--", color="#d95f02", lw=2.2, label="Native BF16 Peak VRAM (GB)")
        axes[1].plot(x, on_vram, "^-", color="#1b9e77", lw=2.2, label="Dir 10b Triton+CUDAGraph VRAM (GB)")
        axes[1].axhline(95.0, color="red", ls=":", label="96 GB GPU Ceiling (Native OOM @ 256K)")
        axes[1].set_xticks(x); axes[1].set_xticklabels([c.upper() for c in ctxs])
        axes[1].set_ylabel("Peak GPU VRAM (GB)")
        axes[1].set_title("O(1) Flat VRAM vs Native O(T) Blowup")
        axes[1].legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_dir10b_blackwell_tps_breakthrough.png", dpi=180)
        plt.close(fig)

    # Fig 2: Real MMLongBench-Doc Accuracy, VRAM & Decode TPS
    docs = doc_d.get("docs", [])
    if docs:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        buckets = [("<=32K", 0, 32768), ("32K-64K", 32768, 65536), (">64K", 65536, 999999)]
        b_labels, nat_acc_b, td_acc_b, nat_oom_b = [], [], [], []
        for bl, lo, hi in buckets:
            sub_d = [d for d in docs if lo <= d["prefix_tokens"] < hi]
            if not sub_d:
                continue
            nq = [q["hit"] for d in sub_d for q in d["native"]["qas"]]
            tq = [q["hit"] for d in sub_d for q in d["dir10b_three_door"]["qas"]]
            b_labels.append(f"{bl}\n({len(sub_d)} PDFs)")
            nat_oom_b.append(all(d["native"].get("status") != "OK" for d in sub_d))
            nat_acc_b.append(np.mean(nq) * 100.0 if nq else 0.0)
            td_acc_b.append(np.mean(tq) * 100.0 if tq else 0.0)
        xb = np.arange(len(b_labels))
        w = 0.34
        b1 = axes[0].bar(xb - w / 2, nat_acc_b, w, label="Native BF16", color="#d95f02")
        b2 = axes[0].bar(xb + w / 2, td_acc_b, w, label="Dir 10b Three-Door V2", color="#1b9e77")
        for i, bar in enumerate(b1):
            lbl = "OOM" if nat_oom_b[i] else f"{bar.get_height():.1f}%"
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, lbl, ha="center", va="bottom", fontsize=8.5)
        for bar in b2:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
        axes[0].set_xticks(xb); axes[0].set_xticklabels(b_labels)
        axes[0].set_ylim(0, max(max(nat_acc_b, default=50), max(td_acc_b, default=50)) + 16)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title(f"MMLongBench-Doc Accuracy ({doc_d['summary']['n_qas']} QAs)")
        axes[0].legend(loc="upper right", fontsize=8)

        toks_k = [d["prefix_tokens"] / 1024.0 for d in docs]
        nat_v_doc = [d["native"]["peak_vram_mb"] / 1024.0 if d["native"].get("status") == "OK" else np.nan for d in docs]
        td_v_doc = [d["dir10b_three_door"]["peak_vram_mb"] / 1024.0 for d in docs]
        axes[1].scatter(toks_k, nat_v_doc, color="#d95f02", s=55, label="Native BF16 Peak VRAM (GB)")
        axes[1].scatter(toks_k, td_v_doc, color="#1b9e77", marker="^", s=65, label="Dir 10b Peak VRAM (GB)")
        axes[1].set_xlabel("PDF Visual Prefix Length (K tokens)")
        axes[1].set_ylabel("Peak GPU VRAM (GB)")
        axes[1].set_title("MMLongBench-Doc Peak VRAM")
        axes[1].legend(loc="upper left", fontsize=8)

        nat_t_doc = [d["native"]["decode_tps"] if d["native"].get("status") == "OK" else np.nan for d in docs]
        td_t_doc = [d["dir10b_three_door"]["decode_tps"] for d in docs]
        axes[2].scatter(toks_k, nat_t_doc, color="#d95f02", s=55, label="Native BF16 Decode TPS")
        axes[2].scatter(toks_k, td_t_doc, color="#1b9e77", marker="^", s=65, label="Dir 10b Decode TPS")
        axes[2].set_xlabel("PDF Visual Prefix Length (K tokens)")
        axes[2].set_ylabel("Real Answer Decode TPS (tok/s)")
        axes[2].set_title("MMLongBench-Doc Answer Decode TPS")
        axes[2].legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_dir10b_mmlongbench_doc_real.png", dpi=180)
        plt.close(fig)

    # Fig 3: Real Video-MME (Long) Accuracy, VRAM & Decode TPS across 384f (~50K) & 1024f/1900f (135K/250K)
    v_sum = vid_d.get("summary", {})
    if v_sum:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        regimes = ["384f (~50K)\n21 Videos / 63 QAs", "1024f (~135K)\n6 Videos / 18 QAs", "1900f (~250K)\n6 Videos / 18 QAs"]
        std_recs = vid_d.get("std_384f", [])
        d1024 = vid_d.get("dense", {}).get("1024f_135k", [])
        d1900 = vid_d.get("dense", {}).get("1900f_250k", [])
        bucket_recs = [std_recs, d1024, d1900]
        nat_all_oom = [all(v["native"].get("status") != "OK" for v in recs) if recs else True for recs in bucket_recs]

        nat_va = [
            v_sum.get("std_384f_native_acc_pct", 0.0),
            v_sum.get("dense_1024f_native_acc_pct", 0.0),
            v_sum.get("dense_1900f_native_acc_pct", 0.0),
        ]
        td_va = [
            v_sum.get("std_384f_dir10b_acc_pct", 0.0),
            v_sum.get("dense_1024f_dir10b_acc_pct", 0.0),
            v_sum.get("dense_1900f_dir10b_acc_pct", 0.0),
        ]
        xr = np.arange(len(regimes))
        w = 0.34
        b1 = axes[0].bar(xr - w / 2, nat_va, w, label="Native BF16 (Chunked ViT/Prefill)", color="#d95f02")
        b2 = axes[0].bar(xr + w / 2, td_va, w, label="Dir 10b Three-Door V2", color="#1b9e77")
        for i, bar in enumerate(b1):
            lbl = "OOM" if nat_all_oom[i] else f"{bar.get_height():.1f}%"
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, lbl, ha="center", va="bottom", fontsize=8.5)
        for bar in b2:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
        axes[0].set_xticks(xr); axes[0].set_xticklabels(regimes)
        axes[0].set_ylim(0, max(max(nat_va), max(td_va), 60) + 18)
        axes[0].set_ylabel("Multiple-Choice Accuracy (%)")
        axes[0].set_title("Video-MME (Long) Accuracy")
        axes[0].legend(loc="upper right", fontsize=8)

        nat_vram_r = [
            max((v["native"].get("peak_vram_mb", 0.0) for v in std_recs), default=0.0) / 1024.0,
            max((v["native"].get("peak_vram_mb", 0.0) for v in d1024), default=0.0) / 1024.0,
            max((v["native"].get("peak_vram_mb", 0.0) for v in d1900), default=0.0) / 1024.0,
        ]
        td_vram_r = [
            max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in std_recs), default=0.0) / 1024.0,
            max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in d1024), default=0.0) / 1024.0,
            max((v["dir10b_three_door"].get("peak_vram_mb", 0.0) for v in d1900), default=0.0) / 1024.0,
        ]
        b3 = axes[1].bar(xr - w / 2, nat_vram_r, w, label="Native BF16 Peak VRAM (GB)", color="#d95f02")
        b4 = axes[1].bar(xr + w / 2, td_vram_r, w, label="Dir 10b Peak VRAM (GB)", color="#1b9e77")
        for i, bar in enumerate(b3):
            lbl = f"{bar.get_height():.1f}G\n(OOM)" if nat_all_oom[i] else f"{bar.get_height():.1f}G"
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, lbl, ha="center", va="bottom", fontsize=8)
        for bar in b4:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}G", ha="center", va="bottom", fontsize=8)
        axes[1].axhline(95.0, color="red", ls=":", label="RTX PRO 6000 96 GB Ceiling")
        axes[1].set_xticks(xr); axes[1].set_xticklabels(["384f (~50K)", "1024f (~135K)", "1900f (~250K)"])
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Peak GPU VRAM (GB)")
        axes[1].set_title("Video-MME (Long) VRAM Envelope")
        axes[1].legend(loc="upper left", fontsize=8)

        nat_tps_r = [
            v_sum.get("std_384f_native_mean_tps", 0.0),
            v_sum.get("dense_1024f_native_mean_tps", 0.0),
            v_sum.get("dense_1900f_native_mean_tps", 0.0),
        ]
        td_tps_r = [
            v_sum.get("std_384f_dir10b_mean_tps", 0.0),
            v_sum.get("dense_1024f_dir10b_mean_tps", 0.0) or np.mean([v["dir10b_three_door"]["decode_tps"] for v in d1024] or [0.0]),
            v_sum.get("dense_1900f_dir10b_mean_tps", 0.0) or np.mean([v["dir10b_three_door"]["decode_tps"] for v in d1900] or [0.0]),
        ]
        b5 = axes[2].bar(xr - w / 2, nat_tps_r, w, label="Native BF16 Decode TPS", color="#d95f02")
        b6 = axes[2].bar(xr + w / 2, td_tps_r, w, label="Dir 10b Decode TPS", color="#1b9e77")
        for i, bar in enumerate(b5):
            lbl = "OOM" if nat_all_oom[i] else f"{bar.get_height():.1f}"
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, lbl, ha="center", va="bottom", fontsize=8.5)
        for bar in b6:
            axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
        axes[2].set_xticks(xr); axes[2].set_xticklabels(["384f (~50K)", "1024f (~135K)", "1900f (~250K)"])
        axes[2].set_ylim(0, max(max(nat_tps_r), max(td_tps_r), 80) + 26)
        axes[2].set_ylabel("Real Decode Speed (tok/s)")
        axes[2].set_title("Video-MME (Long) Decode TPS")
        axes[2].legend(loc="upper left", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "fig3_dir10b_videomme_long_real.png", dpi=180)
        plt.close(fig)

    print(f"[Plot] Saved Dir 10b figures & dir10b_results.json into {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, required=True, choices=["tps_bench", "mmlongbench_doc", "videomme", "fix_native_real", "plot", "all"])
    parser.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "dir10b_blackwell_real_vlm"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "plot":
        run_phase_plot(out_dir)
        return

    model, processor = load_model_and_processor(args.model_dir)
    if args.phase in ("tps_bench", "all"):
        run_phase_tps_bench(model, processor, out_dir)
    if args.phase in ("mmlongbench_doc", "all"):
        run_phase_mmlongbench_doc(model, processor, out_dir)
    if args.phase in ("videomme", "all"):
        run_phase_videomme(model, processor, out_dir)
    if args.phase == "fix_native_real":
        run_phase_fix_native_real(model, processor, out_dir)
    if args.phase == "all":
        run_phase_plot(out_dir)


if __name__ == "__main__":
    main()
