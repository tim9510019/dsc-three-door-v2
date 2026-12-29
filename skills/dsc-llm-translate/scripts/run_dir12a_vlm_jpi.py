#!/usr/bin/env python3
"""Direction 12 — Track A (Dir 12A): Qwen3-VL-8B Weight J_pi* + Input B_c/B_r Composition.

Arms:
  - A0 (ref): Native BF16 (`eval_sota/results/exp2/stage2_2d/arm2a_unif4_breakdown.json`)
  - A1 (ref): Dir 10j V12.5 BF16 weights + B_c/B_r 1568px zoom + C3-KV + H0
  - A2 (run): Uniform INT4 g128 (`K_hot=0`, `inv_s=None`) + B_c/B_r + C3-KV + H0
  - A3 (run): Dir 12A Full-Composition (`J_pi*` INT4/BF16 <= 6.0 GB + ViT INT8-row + BF16 merger
              + B_c/B_r 1568px zoom + C3-KV + H0)

Strictly non-invasive: does NOT modify any Dir 1-11d or Exp1/Exp2 scripts/JSONs.
All outputs saved under `results/dir12_unified_jpi_closure/`.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
EVAL_SCRIPTS = REPO_ROOT / "eval_sota" / "scripts"
OUT_DIR = REPO_ROOT / "results" / "dir12_unified_jpi_closure"
CALIB_CACHE = OUT_DIR / "dir12a_vlm_calib.pt"
for p in (str(SCRIPTS_DIR), str(EVAL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compute_mcnemar_ci import paired_report  # noqa: E402
from dir11d_s5plus_and_hybrid import FusedINT8RowA16LinearSM120  # noqa: E402
from dir12_jpi_kernels import (  # noqa: E402
    Dir12DualSectorBlackwellFastSession,
    Dir12UniformInt4Linear,
    build_dual_sector_gptq_linear,
    compute_hinv_from_hessian,
    fuse_layers_qkv_gu,
    patch_dual_sector_fast_gemv,
)
from dual_gate_branching_engine import (  # noqa: E402
    DualGateBranchingEngine,
    extract_doc_structural_meta,
)
from eval_2d_full_1091 import _all_mmlongbench_docs  # noqa: E402
from fused_dual_sector_kernel import (  # noqa: E402
    FusedDualSectorLinearSM120,
    FusedFP8LinearSM120,
    pack_int4_asym_split_half,
    unpack_int4_asym_split_half,
)
from jepa_weight_split_ops import EmbeddingU8  # noqa: E402
from run_dir10b_fast_and_real_bench import (  # noqa: E402
    _decode_video_uniform_frames,
    _render_pdf_pages,
    cleanup_cuda,
    load_model_and_processor,
)
from run_dir10g_bench import (  # noqa: E402
    DIR10G_OUT,
    _convert_state_involution_g,
    _load_locked_lambda,
    make_dir10g_config,
)
from run_dir10h_bench import (  # noqa: E402
    _attach_and_seal_guard,
    _dir10h_group_sizes,
    _eval_one_video_arm_h,
    _snapshot_anchor_h0,
    _verify_anchor_h0_immutable,
)
from run_dir10j_bench import (  # noqa: E402
    _CachedPdfZoomRenderer,
    _eval_one_doc_arm_j,
    _measure_warmed_rollback_ms,
    _warmup_doc_or_vid_arm,
)
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402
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


def _convert_state_involution_inplace(
    state, target_mode: str, int4_k_group_size: int = 128, int4_v_group_size: int = 128
):
    """Convert C3 archive involution mode in-place layer-by-layer (zero duplicate GPU C2 clone!)."""
    for st in state.layer_states:
        if st.get("c3_archive") is not None:
            st["c3_archive"] = st["c3_archive"].clone_with_involution_mode(
                target_mode,
                int4_k_group_size=int4_k_group_size,
                int4_v_group_size=int4_v_group_size,
            )
    return state


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _set_sub(root: nn.Module, dotted: str, new_m: nn.Module) -> None:
    parts = dotted.split(".")
    p = root
    for x in parts[:-1]:
        p = getattr(p, x)
    setattr(p, parts[-1], new_m)


# =============================================================================
# 1. Zero-Leakage 64-Sample Multimodal Calibration (32 Video + 32 Doc Images)
#    Strictly disjoint from MMLongBench-Doc (135 PDFs) & Video-MME!
# =============================================================================
def _render_synthetic_doc_image(text: str, seed: int, size: Tuple[int, int] = (768, 960)) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size, (252, 252, 250))
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
        font_b = font
    dr.rectangle([28, 24, size[0] - 28, 60], fill=(32, 58, 96))
    dr.text((40, 32), f"Technical Report Section {seed + 1}", fill=(255, 255, 255), font=font_b)
    # 2-column prose
    words = text.split()[:260]
    y = 78
    for col in range(2):
        cx = 32 if col == 0 else size[0] // 2 + 12
        cw = size[0] // 2 - 44
        yy = y
        sub = words[col * 120 : (col + 1) * 120]
        line = ""
        for w in sub:
            cand = (line + " " + w).strip()
            if len(cand) * 7.2 > cw:
                dr.text((cx, yy), line, fill=(24, 24, 28), font=font)
                yy += 20
                line = w
                if yy > 520:
                    break
            else:
                line = cand
        if line and yy <= 520:
            dr.text((cx, yy), line, fill=(24, 24, 28), font=font)
    # Dense numeric table (exercises OCR/digit activations!)
    ty = 550
    dr.rectangle([32, ty, size[0] - 32, ty + 28], fill=(226, 232, 240))
    cols = [44, 220, 380, 540]
    for cx, htxt in zip(cols, ["Metric", "FY2023", "FY2024", "Delta %"]):
        dr.text((cx, ty + 6), htxt, fill=(15, 23, 42), font=font_b)
    for r in range(8):
        ry = ty + 32 + r * 36
        if r % 2 == 1:
            dr.rectangle([32, ry - 4, size[0] - 32, ry + 26], fill=(245, 247, 250))
        v1 = rng.randint(100, 9999)
        v2 = rng.randint(100, 9999)
        dl = (v2 - v1) / max(1, v1) * 100.0
        for cx, cell in zip(cols, [f"Item-{r+1} Rev", f"${v1:,}.0", f"${v2:,}.0", f"{dl:+.1f}%"]):
            dr.text((cx, ry), cell, fill=(20, 20, 24), font=font)
    return img


@torch.no_grad()
def collect_dir12a_calib(
    model: nn.Module,
    processor,
    n_vid: int = 32,
    n_doc: int = 32,
    cache_path: Path = CALIB_CACHE,
    force: bool = False,
) -> Dict[str, Any]:
    if cache_path.exists() and not force:
        d = torch.load(cache_path, weights_only=False)
        print(f"[Dir12A-Calib] Loaded cached stats from {cache_path} ({d['n_vid']}v + {d['n_doc']}d)", flush=True)
        return d

    dev = next(model.parameters()).device
    layers = model.model.language_model.layers
    n_layers = len(layers)
    site_names = ["qkv", "o", "gu", "down"]
    act_sq: Dict[Tuple[int, str], torch.Tensor] = {}
    cnt_a: Dict[Tuple[int, str], int] = {}
    samples: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    rng_g = torch.Generator(device="cpu").manual_seed(20261212)

    def _rec(li: int, site: str, x: torch.Tensor) -> None:
        xf = x.reshape(-1, x.shape[-1]).detach().float()
        key = (li, site)
        if key not in act_sq:
            act_sq[key] = torch.zeros((xf.shape[-1],), device=dev, dtype=torch.float64)
            cnt_a[key] = 0
            samples[key] = []
        act_sq[key] += xf.pow(2).sum(dim=0).to(torch.float64)
        cnt_a[key] += int(xf.shape[0])
        n_pick = min(8, int(xf.shape[0]))
        idx = torch.randint(0, int(xf.shape[0]), (n_pick,), generator=rng_g).to(dev)
        samples[key].append(xf.index_select(0, idx).to(torch.bfloat16).cpu())

    handles = []
    for li, layer in enumerate(layers):
        handles.append(layer.self_attn.q_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec(_li, "qkv", inp[0])))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec(_li, "o", inp[0])))
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec(_li, "gu", inp[0])))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec(_li, "down", inp[0])))

    t0 = time.perf_counter()
    # 32 disjoint TempCompass videos (strictly separate from Video-MME!)
    tc_vids = sorted((REPO_ROOT / "data" / "dir11_benchmarks" / "tempcompass" / "videos").rglob("*.mp4"))
    rng = random.Random(42)
    sel_vids = sorted(rng.sample(tc_vids, min(n_vid, len(tc_vids))))
    print(f"[Dir12A-Calib] Streaming {len(sel_vids)} disjoint TempCompass videos + {n_doc} synthetic doc images...", flush=True)
    for vi, vp in enumerate(sel_vids):
        try:
            fr = _decode_video_uniform_frames(vp, num_frames=8, size=512)
            msgs = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": "Summarize the motion, direction, and objects visible in the video."}]}]
            inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            inp = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
            _ = model(**inp, use_cache=False)
            del fr, inp
        except Exception as e:
            print(f"  [calib vid skip {vp.name}] {e}", flush=True)
        if (vi + 1) % 8 == 0:
            print(f"  vid calib {vi+1}/{len(sel_vids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 32 synthetic doc images from narrativeqa.jsonl (strictly separate from MMLongBench-Doc!)
    nqa_path = REPO_ROOT / "eval_sota" / "data_cache" / "longbench_en16" / "narrativeqa.jsonl"
    nqa_rows = [json.loads(ln)["context"] for ln in nqa_path.read_text(encoding="utf-8").splitlines()[:n_doc]]
    for di, ctx in enumerate(nqa_rows):
        im = _render_synthetic_doc_image(ctx, seed=di)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "Read the table values, calculate the delta percentage, and summarize the text."}]}]
        inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inp = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        _ = model(**inp, use_cache=False)
        del im, inp
        if (di + 1) % 8 == 0:
            print(f"  doc calib {di+1}/{len(nqa_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()

    sites: Dict[str, Any] = {}
    for li in range(n_layers):
        for sn in site_names:
            k = (li, sn)
            ar = (act_sq[k] / max(1, cnt_a[k])).sqrt().float().cpu()
            xs = torch.cat(samples[k], dim=0).contiguous()
            sites[f"{li}:{sn}"] = {"act_rms": ar, "x_samples": xs}

    out = {"n_vid": len(sel_vids), "n_doc": len(nqa_rows), "sites": sites}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    cleanup_cuda()
    print(f"[Dir12A-Calib] Saved {cache_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


# =============================================================================
# 2. AWQ Smooth-Scale Search & In-Place A3 / A2 Conversion
# =============================================================================
@torch.no_grad()
def _search_awq_inv_s(
    w_cat: torch.Tensor,
    act_rms: torch.Tensor,
    x_calib: torch.Tensor,
    hot_idx: torch.Tensor,
    alphas: Sequence[float] = (0.0, 0.25, 0.40, 0.55),
) -> torch.Tensor:
    dev = w_cat.device
    K = int(w_cat.shape[1])
    ar = act_rms.to(dev, dtype=torch.float32).clamp_min(1e-6)
    xf = x_calib.to(dev, dtype=torch.float32)
    n_rows = int(w_cat.shape[0])
    w_sub = w_cat[:: max(1, n_rows // 2048)].detach().float() if n_rows > 4096 else w_cat.detach().float()
    y_ref = xf @ w_sub.T
    hi_l = hot_idx.to(dev, dtype=torch.int64)
    best_err = float("inf")
    best_s = torch.ones((K,), device=dev, dtype=torch.float32)
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones((K,), device=dev, dtype=torch.float32)
        else:
            s = ar.pow(alpha)
            s = (s / s.mean().clamp_min(1e-6)).clamp(0.15, 6.0)
        ws = w_sub * s.view(1, K)
        if hi_l.numel() > 0:
            wc = ws.clone()
            wc.index_fill_(1, hi_l, 0.0)
            qw, sc, bi = pack_int4_asym_split_half(wc, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
            w_hat.index_copy_(1, hi_l, ws.index_select(1, hi_l))
        else:
            qw, sc, bi = pack_int4_asym_split_half(ws, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
        err = float(((xf / s.view(1, K)) @ w_hat.T - y_ref).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_s = s
    return (1.0 / best_s).to(torch.bfloat16).contiguous()


@torch.no_grad()
def _measure_vlm_weight_gb(model: nn.Module) -> Dict[str, float]:
    seen = set()
    lm_hot = lm_cold = vit_b = merger_b = emb_b = head_b = other_b = 0
    for nm, m in model.named_modules():
        if id(m) in seen:
            continue
        if isinstance(m, FusedDualSectorLinearSM120):
            seen.add(id(m))
            lm_hot += m.nbytes_hot()
            lm_cold += m.nbytes_cold()
        elif isinstance(m, Dir12UniformInt4Linear):
            seen.add(id(m))
            lm_cold += m.nbytes_weight()
        elif isinstance(m, FusedINT8RowA16LinearSM120):
            seen.add(id(m))
            vit_b += m.nbytes_weight()
        elif isinstance(m, FusedFP8LinearSM120):
            seen.add(id(m))
            head_b += m.nbytes_weight()
        elif isinstance(m, EmbeddingU8):
            seen.add(id(m))
            emb_b += m.nbytes_weight()
    for nm, p in model.named_parameters(recurse=True):
        nb = p.numel() * p.element_size()
        if "merger" in nm:
            merger_b += nb
        elif "visual.blocks." in nm:
            vit_b += nb
        elif "embed_tokens" in nm:
            emb_b += nb
        elif "lm_head" in nm:
            head_b += nb
        else:
            other_b += nb
    tot = lm_hot + lm_cold + vit_b + merger_b + emb_b + head_b + other_b
    return {
        "lm_hot_gb": round(lm_hot / 1024**3, 3),
        "lm_cold_gb": round(lm_cold / 1024**3, 3),
        "vit_gb": round(vit_b / 1024**3, 3),
        "merger_gb": round(merger_b / 1024**3, 3),
        "emb_gb": round(emb_b / 1024**3, 3),
        "head_gb": round(head_b / 1024**3, 3),
        "other_gb": round(other_b / 1024**3, 3),
        "total_weight_gb": round(tot / 1024**3, 3),
    }


def _quantize_vit_int8_inplace(model: nn.Module, keep_vit_edge_bf16: bool = False) -> int:
    dev = next(model.parameters()).device
    n_blocks = len(model.model.visual.blocks)
    vit_targets = []
    for nm, m in model.model.visual.named_modules():
        if isinstance(m, nn.Linear) and nm.startswith("blocks."):
            bi = int(nm.split(".")[1])
            if keep_vit_edge_bf16 and (bi < 4 or bi >= n_blocks - 3):
                continue
            vit_targets.append((nm, m))
    for nm, lin in vit_targets:
        _set_sub(model.model.visual, nm, FusedINT8RowA16LinearSM120(lin).to(dev))
    return len(vit_targets)


def _ds_from_cached_tensors(d: Dict[str, torch.Tensor], dev: torch.device) -> FusedDualSectorLinearSM120:
    ds = FusedDualSectorLinearSM120.__new__(FusedDualSectorLinearSM120)
    nn.Module.__init__(ds)
    qw = d["qw_u4"].to(dev, non_blocking=True).contiguous()
    sc = d["sc"].to(dev, non_blocking=True).contiguous()
    bi = d["bi"].to(dev, non_blocking=True).contiguous()
    hi = d["hot_idx"].to(dev, dtype=torch.int32, non_blocking=True).contiguous()
    wh = d["w_hot"].to(dev, dtype=torch.bfloat16, non_blocking=True).contiguous()
    N, K = int(qw.shape[0]), int(qw.shape[1]) * 2
    ds.in_features = K
    ds.out_features = N
    ds.group_size = 64
    ds.inv_s = None
    ds.register_buffer("w_fp8_scale", torch.ones((1, N), device=dev, dtype=torch.float32))
    ds.register_buffer("hot_idx", hi)
    ds.register_buffer("w_hot", wh)
    ds.register_buffer("qw_u4", qw)
    ds.register_buffer("sc", sc)
    ds.register_buffer("bi", bi)
    if d.get("bias") is not None:
        ds.register_buffer("bias", d["bias"].to(dev, dtype=torch.bfloat16).contiguous())
    else:
        ds.bias = None
    ds._staged_qw_u4 = None
    ds._staged_sc = None
    ds._staged_bi = None
    ds.cold_bypass = False
    ds.gemv_rows_per_prog = 8
    ds.gemv_num_warps = 4
    ds.gemv_num_stages = 2
    ds.gemv_use_u32 = False
    return ds


@torch.no_grad()
def convert_qwen3_vl_to_a3_gptq(
    model: nn.Module,
    processor,
    k_hot_4096: int = 128,
    k_hot_12288: int = 256,
    quantize_vit_int8: bool = True,
    keep_vit_edge_bf16: bool = False,
    n_vid: int = 32,
    n_doc: int = 32,
    group_layers: int = 6,
    damp_pct: float = 0.01,
    weights_cache: Path = OUT_DIR / "dir12a_a3_gptq_weights.pt",
    rebuild_cache: bool = False,
) -> Dict[str, Any]:
    """Convert Qwen3-VL-8B in-place using exact Dual-Sector J_pi*-GPTQ (ZERO phantom error, exact BF16 prefill)."""
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    layers = model.model.language_model.layers
    n_layers = len(layers)
    meta_req = {
        "k_hot_4096": int(k_hot_4096),
        "k_hot_12288": int(k_hot_12288),
        "quantize_vit_int8": bool(quantize_vit_int8),
        "keep_vit_edge_bf16": bool(keep_vit_edge_bf16),
        "n_vid": int(n_vid),
        "n_doc": int(n_doc),
        "damp_pct": float(damp_pct),
        "ver": "jpi_gptq_v1",
    }

    # Quantize ViT FIRST so LM GPTQ Hessians adapt directly to quantized ViT features!
    n_vit = _quantize_vit_int8_inplace(model, keep_vit_edge_bf16=keep_vit_edge_bf16) if quantize_vit_int8 else 0

    # Fast reload from cache if metadata matches
    if weights_cache.exists() and not rebuild_cache:
        ck = torch.load(weights_cache, map_location="cpu", weights_only=False)
        if ck.get("meta") == meta_req:
            n_lm = 0
            for li, layer in enumerate(layers):
                ld = ck["layers"][li]
                for ap, d_mod in ld.items():
                    _set_sub(layer, ap, _ds_from_cached_tensors(d_mod, dev))
                    n_lm += 1
            n_fused = fuse_layers_qkv_gu(layers, mod_cls=FusedDualSectorLinearSM120)
            n_patched = patch_dual_sector_fast_gemv(model, exact_bf16_prefill=True)
            if isinstance(model.model.language_model.embed_tokens, nn.Embedding):
                model.model.language_model.embed_tokens = EmbeddingU8(model.model.language_model.embed_tokens).to(dev)
            if isinstance(model.lm_head, nn.Linear):
                model.lm_head = FusedFP8LinearSM120(model.lm_head).to(dev)
            cleanup_cuda()
            wb = _measure_vlm_weight_gb(model)
            info = {
                "quant_mode": "jpi_gptq_v1_cached",
                "n_lm_ds": n_lm, "n_fused": n_fused, "n_patched": n_patched, "n_vit_i8": n_vit,
                "k_hot_4096": k_hot_4096, "k_hot_12288": k_hot_12288,
                "quantize_vit_int8": quantize_vit_int8, "keep_vit_edge_bf16": keep_vit_edge_bf16,
                "build_s": round(time.perf_counter() - t0, 1), **wb,
            }
            print(f"[Dir12A-A3-GPTQ] Reloaded cache: {json.dumps(info)}", flush=True)
            return info

    # Prepare 64 zero-leakage multimodal inputs ONCE on CPU (strictly disjoint from MMLongBench-Doc & Video-MME!)
    calib_inputs: List[Dict[str, Any]] = []
    tc_vids = sorted((REPO_ROOT / "data" / "dir11_benchmarks" / "tempcompass" / "videos").rglob("*.mp4"))
    sel_vids = sorted(random.Random(42).sample(tc_vids, min(n_vid, len(tc_vids))))
    print(f"[Dir12A-A3-GPTQ] Preparing {len(sel_vids)} disjoint videos + {n_doc} synthetic doc images on CPU...", flush=True)
    for vp in sel_vids:
        try:
            fr = _decode_video_uniform_frames(vp, num_frames=8, size=512)
            msgs = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": "Summarize the motion, direction, and objects visible in the video."}]}]
            inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            calib_inputs.append(inp)
            del fr
        except Exception as e:
            print(f"  [gptq calib vid skip {vp.name}] {e}", flush=True)
    nqa_path = REPO_ROOT / "eval_sota" / "data_cache" / "longbench_en16" / "narrativeqa.jsonl"
    nqa_rows = [json.loads(ln)["context"] for ln in nqa_path.read_text(encoding="utf-8").splitlines()[:n_doc]]
    for di, ctx in enumerate(nqa_rows):
        im = _render_synthetic_doc_image(ctx, seed=di)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "Read the table values, calculate the delta percentage, and summarize the text."}]}]
        inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        calib_inputs.append(inp)
        del im
    print(f"[Dir12A-A3-GPTQ] Prepared {len(calib_inputs)} inputs in {time.perf_counter()-t0:.1f}s. Running {group_layers}-layer groups...", flush=True)

    cache_layers: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {}
    n_lm = 0
    n_fused = 0
    n_patched = 0

    for g_start in range(0, n_layers, group_layers):
        g_end = min(n_layers, g_start + group_layers)
        t_g = time.perf_counter()
        H_acc: Dict[Tuple[int, str], torch.Tensor] = {}

        def _rec_h(li: int, site: str, x: torch.Tensor) -> None:
            xf = x.reshape(-1, x.shape[-1]).detach().float()
            k = (li, site)
            if k not in H_acc:
                H_acc[k] = torch.zeros((xf.shape[-1], xf.shape[-1]), device=dev, dtype=torch.float32)
            H_acc[k].addmm_(xf.T, xf)

        handles = []
        for li in range(g_start, g_end):
            layer = layers[li]
            handles.append(layer.self_attn.q_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec_h(_li, "qkv", inp[0])))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec_h(_li, "o", inp[0])))
            handles.append(layer.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec_h(_li, "gu", inp[0])))
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, inp, _li=li: _rec_h(_li, "down", inp[0])))

        for inp_cpu in calib_inputs:
            inp_g = {k: v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in inp_cpu.items()}
            _ = model(**inp_g, use_cache=False)
            del inp_g

        for h in handles:
            h.remove()

        # Quantize each layer in this group with exact Dual-Sector J_pi*-GPTQ
        for li in range(g_start, g_end):
            layer = layers[li]
            attn, mlp = layer.self_attn, layer.mlp
            groups = [
                ("qkv", [attn.q_proj, attn.k_proj, attn.v_proj], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], k_hot_4096),
                ("o", [attn.o_proj], ["self_attn.o_proj"], k_hot_4096),
                ("gu", [mlp.gate_proj, mlp.up_proj], ["mlp.gate_proj", "mlp.up_proj"], k_hot_4096),
                ("down", [mlp.down_proj], ["mlp.down_proj"], k_hot_12288),
            ]
            ld_cpu: Dict[str, Dict[str, torch.Tensor]] = {}
            for sn, mods, aps, kh in groups:
                H = H_acc.pop((li, sn))
                ar = torch.diag(H).clamp_min(1e-8).sqrt()
                w_cat = torch.cat([m.weight.detach() for m in mods], dim=0)
                sens = ar * w_cat.float().norm(dim=0)
                _, top_i = torch.topk(sens, k=min(kh, w_cat.shape[1] // 4), largest=True, sorted=True)
                hot_idx = top_i.sort().values.to(torch.int32).contiguous()
                del w_cat, sens, ar
                Hinv = compute_hinv_from_hessian(H, damp_pct=damp_pct)
                del H
                for mo, ap in zip(mods, aps):
                    ds = build_dual_sector_gptq_linear(mo, Hinv, hot_idx=hot_idx, inv_s=None, group_size=64)
                    _set_sub(layer, ap, ds)
                    ld_cpu[ap] = {
                        "hot_idx": ds.hot_idx.detach().cpu(),
                        "w_hot": ds.w_hot.detach().cpu(),
                        "qw_u4": ds.qw_u4.detach().cpu(),
                        "sc": ds.sc.detach().cpu(),
                        "bi": ds.bi.detach().cpu(),
                        "bias": ds.bias.detach().cpu() if ds.bias is not None else None,
                    }
                    n_lm += 1
                del Hinv
            cache_layers[li] = ld_cpu

        grp_layers = [layers[li] for li in range(g_start, g_end)]
        n_fused += fuse_layers_qkv_gu(grp_layers, mod_cls=FusedDualSectorLinearSM120)
        for gl in grp_layers:
            n_patched += patch_dual_sector_fast_gemv(gl, exact_bf16_prefill=True)
        H_acc.clear()
        cleanup_cuda()
        print(f"  [GPTQ Group L{g_start:02d}-L{g_end-1:02d}] done in {time.perf_counter()-t_g:.1f}s (alloc={torch.cuda.memory_allocated(dev)/1024**3:.2f}GB)", flush=True)

    del calib_inputs
    if isinstance(model.model.language_model.embed_tokens, nn.Embedding):
        model.model.language_model.embed_tokens = EmbeddingU8(model.model.language_model.embed_tokens).to(dev)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head = FusedFP8LinearSM120(model.lm_head).to(dev)
    cleanup_cuda()

    weights_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta_req, "layers": cache_layers}, weights_cache)
    wb = _measure_vlm_weight_gb(model)
    info = {
        "quant_mode": "jpi_gptq_v1",
        "n_lm_ds": n_lm, "n_fused": n_fused, "n_patched": n_patched, "n_vit_i8": n_vit,
        "k_hot_4096": k_hot_4096, "k_hot_12288": k_hot_12288,
        "quantize_vit_int8": quantize_vit_int8, "keep_vit_edge_bf16": keep_vit_edge_bf16,
        "build_s": round(time.perf_counter() - t0, 1), **wb,
    }
    print(f"[Dir12A-A3-GPTQ] Built & cached {weights_cache.name}: {json.dumps(info)}", flush=True)
    return info


@torch.no_grad()
def convert_qwen3_vl_to_a3(
    model: nn.Module,
    calib_stats: Dict[str, Any],
    k_hot_4096: int = 64,
    k_hot_12288: int = 128,
    quantize_vit_int8: bool = True,
    keep_vit_edge_bf16: bool = False,
) -> Dict[str, Any]:
    """Convert Qwen3-VL-8B in-place into Dir 12A `A3` (J_pi* LLM + U8 emb + FP8 head + INT8-row ViT + BF16 merger)."""
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    layers = model.model.language_model.layers
    n_lm = 0
    for li, layer in enumerate(layers):
        attn, mlp = layer.self_attn, layer.mlp
        groups = [
            ("qkv", [attn.q_proj, attn.k_proj, attn.v_proj], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], k_hot_4096),
            ("o", [attn.o_proj], ["self_attn.o_proj"], k_hot_4096),
            ("gu", [mlp.gate_proj, mlp.up_proj], ["mlp.gate_proj", "mlp.up_proj"], k_hot_4096),
            ("down", [mlp.down_proj], ["mlp.down_proj"], k_hot_12288),
        ]
        for sn, mods, aps, kh in groups:
            sd = calib_stats["sites"][f"{li}:{sn}"]
            ar = sd["act_rms"].to(dev, dtype=torch.float32)
            xc = sd["x_samples"]
            w_cat = torch.cat([m.weight.detach() for m in mods], dim=0)
            sens = ar * w_cat.float().norm(dim=0)
            _, top_i = torch.topk(sens, k=min(kh, w_cat.shape[1] // 4), largest=True, sorted=True)
            hot_idx = top_i.sort().values.to(torch.int32).contiguous()
            inv_s = _search_awq_inv_s(w_cat, ar, xc, hot_idx)
            for mo, ap in zip(mods, aps):
                _set_sub(layer, ap, FusedDualSectorLinearSM120.from_linear(mo, hot_idx=hot_idx, inv_s=inv_s, group_size=64).to(dev))
                n_lm += 1

    n_fused = fuse_layers_qkv_gu(layers, mod_cls=FusedDualSectorLinearSM120)
    n_patched = patch_dual_sector_fast_gemv(model)

    # Convert embed_tokens -> EmbeddingU8 & lm_head -> FusedFP8LinearSM120
    if isinstance(model.model.language_model.embed_tokens, nn.Embedding):
        model.model.language_model.embed_tokens = EmbeddingU8(model.model.language_model.embed_tokens).to(dev)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head = FusedFP8LinearSM120(model.lm_head).to(dev)

    # Optional ViT blocks INT8-row (mergers strictly preserved in BF16!)
    n_vit = 0
    if quantize_vit_int8:
        n_blocks = len(model.model.visual.blocks)
        vit_targets = []
        for nm, m in model.model.visual.named_modules():
            if isinstance(m, nn.Linear) and nm.startswith("blocks."):
                bi = int(nm.split(".")[1])
                if keep_vit_edge_bf16 and (bi < 4 or bi >= n_blocks - 3):
                    continue
                vit_targets.append((nm, m))
        for nm, lin in vit_targets:
            _set_sub(model.model.visual, nm, FusedINT8RowA16LinearSM120(lin).to(dev))
            n_vit += 1

    cleanup_cuda()
    wb = _measure_vlm_weight_gb(model)
    info = {
        "n_lm_ds": n_lm, "n_fused": n_fused, "n_patched": n_patched, "n_vit_i8": n_vit,
        "quantize_vit_int8": quantize_vit_int8, "keep_vit_edge_bf16": keep_vit_edge_bf16,
        "build_s": round(time.perf_counter() - t0, 1), **wb,
    }
    print(f"[Dir12A-A3] Converted: {json.dumps(info)}", flush=True)
    return info


@torch.no_grad()
def convert_qwen3_vl_to_a2(model: nn.Module) -> Dict[str, Any]:
    """Convert Qwen3-VL-8B in-place into Dir 12A `A2` Uniform INT4 g128 control (K_hot=0, inv_s=None)."""
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    layers = model.model.language_model.layers
    n_lm = 0
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        for ap, mo in [
            ("self_attn.q_proj", attn.q_proj),
            ("self_attn.k_proj", attn.k_proj),
            ("self_attn.v_proj", attn.v_proj),
            ("self_attn.o_proj", attn.o_proj),
            ("mlp.gate_proj", mlp.gate_proj),
            ("mlp.up_proj", mlp.up_proj),
            ("mlp.down_proj", mlp.down_proj),
        ]:
            _set_sub(layer, ap, Dir12UniformInt4Linear.from_linear(mo).to(dev))
            n_lm += 1
    n_fused = fuse_layers_qkv_gu(layers, mod_cls=Dir12UniformInt4Linear)
    if isinstance(model.model.language_model.embed_tokens, nn.Embedding):
        model.model.language_model.embed_tokens = EmbeddingU8(model.model.language_model.embed_tokens).to(dev)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head = FusedFP8LinearSM120(model.lm_head).to(dev)
    # Also quantize ViT blocks to INT8-row so A2 matches A3 on visual footprint? Keep uniform comparison clean!
    for nm, m in [(n, mod) for n, mod in model.model.visual.named_modules() if isinstance(mod, nn.Linear) and n.startswith("blocks.")]:
        _set_sub(model.model.visual, nm, FusedINT8RowA16LinearSM120(m).to(dev))
    cleanup_cuda()
    wb = _measure_vlm_weight_gb(model)
    info = {"n_lm_u4": n_lm, "n_fused": n_fused, "build_s": round(time.perf_counter() - t0, 1), **wb}
    print(f"[Dir12A-A2] Converted: {json.dumps(info)}", flush=True)
    return info


def _build_engine_from_quantized(adapter: ThreeDoorQwen3VLAdapter, lam_ortho: float, tau_ortho: float):
    fast = Dir12DualSectorBlackwellFastSession(adapter)
    fast.ensure_graph_captured()
    eng = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
    )
    return fast, eng


def _summarize_doc_recs(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    hits, scores, none_h, vrams, qms, rbs = [], [], [], [], [], []
    by_len = {"<=32K": [], "32K-64K": [], ">64K": []}
    for r in recs:
        vrams.append(float(r.get("peak_vram_mb", 0.0)))
        if r.get("mean_rollback_ms") is not None:
            rbs.append(float(r["mean_rollback_ms"]))
        ptok = int(r.get("prefix_tokens", 0))
        bk = "<=32K" if ptok <= 32768 else ("32K-64K" if ptok <= 65536 else ">64K")
        for q in r["qas"]:
            h = int(bool(q["hit"]))
            hits.append(h)
            scores.append(float(q.get("score", h)))
            by_len[bk].append(h)
            if str(q.get("gold", "")).strip().lower() in ("not answerable", "none"):
                none_h.append(h)
            if q.get("latency_ms"):
                qms.append(float(q["latency_ms"]))
    return {
        "n_docs": len(recs),
        "total_qas": len(hits),
        "hits": int(sum(hits)),
        "acc_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
        "mean_score_pct": round(float(np.mean(scores)) * 100.0, 2) if scores else 0.0,
        "none_acc_pct": round(float(np.mean(none_h)) * 100.0, 2) if none_h else 0.0,
        "none_n": len(none_h),
        "by_len": {k: {"n": len(v), "acc_pct": round(float(np.mean(v)) * 100.0, 2) if v else 0.0} for k, v in by_len.items()},
        "peak_vram_max_mb": round(max(vrams), 1) if vrams else 0.0,
        "peak_vram_max_gb": round(max(vrams) / 1024.0, 2) if vrams else 0.0,
        "mean_query_ms": round(float(np.mean(qms)), 1) if qms else 0.0,
        "mean_rollback_ms": round(float(np.mean(rbs)), 4) if rbs else 0.0,
        "per_qa_hits": hits,
    }


def _eval_doc_suite(
    adapter, fast, lam_ortho: float, tau_ortho: float, kg: int, vg: int,
    docs: List[Tuple[str, Path, int]], df: pd.DataFrame, partial_path: Path, tag: str, max_side: int = 896,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")
    done_map: Dict[str, Dict[str, Any]] = {}
    if partial_path.exists():
        for r in json.loads(partial_path.read_text(encoding="utf-8")).get("docs", []):
            done_map[r["doc_id"]] = r
        print(f"  [{tag}] Resuming from {len(done_map)}/{len(docs)} cached PDFs", flush=True)

    recs = []
    for idx, (did, pdf_path, n_pg) in enumerate(docs):
        if did in done_map:
            recs.append(done_map[did])
            continue
        q_rows = df[df["doc_id"] == did].to_dict(orient="records")
        eff_side = max_side if n_pg <= 200 else 672
        pages = _render_pdf_pages(pdf_path, max_side=eff_side)
        zoom_fn = _CachedPdfZoomRenderer(pdf_path, n_pg)
        dmeta = extract_doc_structural_meta(pdf_path)
        try:
            cleanup_cuda()
            reset_peak_vram()
            dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=4)
            pe = adapter.find_visual_prefix_end(prep)
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            del prep
            pref_b = _convert_state_involution_inplace(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
            _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
            eng = DualGateBranchingEngine(
                adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
            )
            res = _eval_one_doc_arm_j(adapter, fast, eng, pref_b, pdf_path, n_pg, q_rows, dmeta, bench_tps=False, zoom_fn=zoom_fn)
            del pref_b, pref_a
            qas = [{
                "question": q["question"], "gold": q["gold"], "fmt": q["fmt"],
                "pred": q["pred"], "hit": int(bool(q["hit"])), "score": q["score"],
                "latency_ms": round(float(t.get("total_ms", 0.0)), 1),
            } for q, t in zip(res["qas"], res["telemetry"])]
            rec = {
                "doc_id": did, "pages": n_pg, "prefix_tokens": pe,
                "peak_vram_mb": res["peak_vram_mb"], "mean_rollback_ms": res["mean_rollback_ms"],
                "h0_max_diff": res["h0_max_diff"], "qas": qas,
            }
        finally:
            zoom_fn.close()
            del pages
            cleanup_cuda()
        done_map[did] = rec
        recs.append(rec)
        h = sum(q["hit"] for q in rec["qas"])
        if (idx + 1) % 5 == 0 or idx < 3 or (idx + 1) == len(docs):
            tot_h = sum(q["hit"] for r in recs for q in r["qas"])
            tot_n = sum(len(r["qas"]) for r in recs)
            print(f"  [{tag} {idx+1}/{len(docs)}] {did} ({n_pg}p, tok={rec['prefix_tokens']}) {h}/{len(q_rows)} | cum={tot_h}/{tot_n} ({tot_h/max(1,tot_n)*100:.2f}%) | vram={rec['peak_vram_mb']:.0f}MB", flush=True)
        partial_path.write_text(json.dumps({"docs": list(done_map.values())}, indent=2), encoding="utf-8")
    return recs, _summarize_doc_recs(recs)


def run_latency_and_niah(adapter, fast, lam_ortho: float, tau_ortho: float, kg: int, vg: int, w_info: Dict[str, Any]) -> Dict[str, Any]:
    print("=== Dir 12A: Standalone Latency, CUDA-Graph TPS, Multi-NIAH (128K Doc + 256K Vid) ===", flush=True)
    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    docs = _all_mmlongbench_docs(df)
    rep = next(x for x in docs if "Apple-Catalog" in x[0])
    did, pdf_path, n_pg = rep
    q_rows = df[df["doc_id"] == did].to_dict(orient="records")
    pages = _render_pdf_pages(pdf_path, max_side=896)
    zoom_fn = _CachedPdfZoomRenderer(pdf_path, n_pg)
    dmeta = extract_doc_structural_meta(pdf_path)

    cleanup_cuda()
    reset_peak_vram()
    dummy_msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pages] + [{"type": "text", "text": "Q"}]}]
    prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_img_batch=4)
    pe = adapter.find_visual_prefix_end(prep)
    pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
    del prep, pages
    pref_b = _convert_state_involution_inplace(pref_a, "phase_b_int4", int4_k_group_size=kg, int4_v_group_size=vg)
    _attach_and_seal_guard(adapter, pref_b)
    snap, orig_pos, orig_c3 = _snapshot_anchor_h0(pref_b)
    _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
    rb_list = _measure_warmed_rollback_ms(fast, pref_b, n_warm=5, n_rep=15)

    # Pure SM 12.0 CUDA-Graph T=1 Decode TPS
    sb0 = pref_b.branch_view(keep_guard=False)
    sb0, lg0 = adapter.prefill_text_query_suffix("Summarize this catalog.", sb0, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
    tps_off, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=6, steps=64, guard_on=False, use_branch_delta=True)
    tps_on, _ = fast.bench_decode_loop(int(lg0[0, -1].argmax().item()), sb0, warmup=4, steps=64, guard_on=True, use_branch_delta=True)
    del sb0
    fast.restore_pinned_anchor_if_dirty()

    # Representative Doc latency & H0 verification
    eng = DualGateBranchingEngine(
        adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
        lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
    )
    res_doc = _eval_one_doc_arm_j(adapter, fast, eng, pref_b, pdf_path, n_pg, q_rows[:10], dmeta, bench_tps=False, zoom_fn=zoom_fn)
    h0_audit = _verify_anchor_h0_immutable(pref_b, snap, orig_pos, orig_c3)
    ttft_list = [float(t.get("e1_ms", t.get("total_ms", 0.0))) for t in res_doc["telemetry"]]
    pk_doc_mb = peak_vram_mb()
    zoom_fn.close()
    del snap, pref_b
    cleanup_cuda()

    # Multi-NIAH: doc_2d_128k & video_3d_256k
    niah_out: Dict[str, Any] = {}
    for label, ctx, kind in [("doc_2d_128k", 131072, "doc"), ("video_3d_256k", 262144, "video")]:
        cleanup_cuda()
        reset_peak_vram()
        if kind == "doc":
            pgs, specs = generate_doc_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_doc_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in pgs] + [{"type": "text", "text": "Q"}]}]
            prp = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_img_batch=4)
            del pgs
        else:
            frs, specs = generate_video_multiniah(ctx, k_needles=4, seed=42)
            _, joint_q = build_video_prompts(specs)
            msgs = [{"role": "user", "content": [{"type": "video", "video": frs}, {"type": "text", "text": "Q"}]}]
            prp = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_vid_pairs_batch=4)
            del frs
        pen = adapter.find_visual_prefix_end(prp)
        pa, _ = adapter.prefill_prepared(prp, start_idx=0, end_idx=pen, chunk_size=256)
        del prp
        ekg, evg = (kg, vg) if kind == "doc" else (128, 128)
        pb = _convert_state_involution_inplace(pa, "phase_b_int4", int4_k_group_size=ekg, int4_v_group_size=evg)
        _attach_and_seal_guard(adapter, pb)
        sn, op, oc = _snapshot_anchor_h0(pb)
        fast.pin_anchor_h0(pb)
        _warmup_doc_or_vid_arm(adapter, fast, pb, "avx512_j2_fused")
        rb_n = _measure_warmed_rollback_ms(fast, pb, n_warm=3, n_rep=10)
        fast.reset_to_anchor_h0(sync=False)
        sb = pb.branch_view(keep_guard=False)
        sb, lg = adapter.prefill_text_query_suffix(joint_q, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=True)
        ans, _ = fast.generate_from_logits(lg, sb, max_new_tokens=64, guard_on=False, use_branch_delta=True)
        hits = sum(1 for sp in specs if sp.code in ans)
        del sb
        h0_n = _verify_anchor_h0_immutable(pb, sn, op, oc)
        pk_n_mb = peak_vram_mb()
        niah_out[label] = {
            "prefix_tokens": pen, "hits": hits, "total": len(specs),
            "peak_vram_mb": round(pk_n_mb, 1), "peak_vram_gb": round(pk_n_mb / 1024.0, 2),
            "rollback_ms": round(float(np.mean(rb_n)), 4),
            "h0_max_diff": h0_n["h0_max_diff"], "bit_exact": h0_n["bit_exact"],
            "pred": ans.strip(),
        }
        print(f"  [Multi-NIAH {label}] {hits}/{len(specs)} | vram={pk_n_mb/1024:.2f}GB | rb={np.mean(rb_n):.4f}ms | H0={h0_n['bit_exact']}", flush=True)
        del sn, pb
        cleanup_cuda()

    out = {
        "weight_info": w_info,
        "rep_doc": did,
        "rep_prefix_tokens": pe,
        "decode_tps_guard_off": round(tps_off, 2),
        "decode_tps_guard_on": round(tps_on, 2),
        "mean_e1_ttft_ms": round(float(np.mean(ttft_list)), 1),
        "rep_doc_peak_vram_mb": round(pk_doc_mb, 1),
        "rep_doc_peak_vram_gb": round(pk_doc_mb / 1024.0, 2),
        "warmed_rollback_ms_mean": round(float(np.mean(rb_list)), 4),
        "warmed_rollback_ms_p99": round(float(np.percentile(rb_list, 99)), 4),
        "h0_max_diff": h0_audit["h0_max_diff"],
        "h0_bit_exact": h0_audit["bit_exact"],
        "multi_niah": niah_out,
    }
    _save_json(OUT_DIR / "dir12a_vlm_jpi_latency.json", out)
    print(f"[Dir12A Latency] TPS={tps_off:.2f} (GuardON={tps_on:.2f}) | VRAM={pk_doc_mb/1024:.2f}G | rb={np.mean(rb_list):.4f}ms | H0={h0_audit['bit_exact']}", flush=True)
    return out


def run_videomme(adapter, fast, lam_ortho: float, tau_ortho: float) -> Dict[str, Any]:
    print("=== Dir 12A: Video-MME Long (Exact Dir 10j buckets: 384f/1024f/1900f) ===", flush=True)
    SpatioTemporalC3Archive.set_scan_backend("avx512_j2_fused")
    ref_p = REPO_ROOT / "results" / "dir10j_zero_degrad_qcluster_fused" / "dir10j_videomme.json"
    ref_d = json.loads(ref_p.read_text(encoding="utf-8"))
    ids_384 = [r["videoID"] for r in ref_d["std_384f"]]
    ids_1024 = [r["videoID"] for r in ref_d["dense"]["1024f_135k"]]
    ids_1900 = [r["videoID"] for r in ref_d["dense"]["1900f_250k"]]

    df_v = pd.read_parquet(REPO_ROOT / "data" / "videomme" / "videomme" / "test-00000-of-00001.parquet")
    mp4s = glob.glob(str(REPO_ROOT / "data" / "videomme" / "videos" / "**" / "*.mp4"), recursive=True)
    avail = {os.path.splitext(os.path.basename(p))[0]: Path(p) for p in mp4s}

    res_buckets: Dict[str, Any] = {}
    for tag, vids, nf in [("384f", ids_384, 384), ("1024f", ids_1024, 1024), ("1900f", ids_1900, 1900)]:
        recs = []
        for vi, vid_id in enumerate(vids):
            mp4_p = avail[vid_id]
            q_rows = df_v[df_v["videoID"] == vid_id].to_dict(orient="records")
            frames = _decode_video_uniform_frames(mp4_p, num_frames=nf, size=512)
            cleanup_cuda()
            reset_peak_vram()
            dummy_msgs = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "Q"}]}]
            prep = adapter.prepare_multimodal_inputs(dummy_msgs, add_generation_prompt=True, vit_vid_pairs_batch=4)
            pe = adapter.find_visual_prefix_end(prep)
            pref_a, _ = adapter.prefill_prepared(prep, start_idx=0, end_idx=pe, chunk_size=256)
            pref_b = _convert_state_involution_inplace(pref_a, "phase_b_int4", int4_k_group_size=128, int4_v_group_size=128)
            del prep, frames
            _warmup_doc_or_vid_arm(adapter, fast, pref_b, "avx512_j2_fused")
            eng = DualGateBranchingEngine(
                adapter, fast, lambda_neg=2.0, tau_neg=0.70, arbiter_mode="dir10h",
                lambda_neg_ortho=lam_ortho, ortho_tau_neg=tau_ortho, use_zero_copy=True, threshold_scale=1.0,
            )
            ra = _eval_one_video_arm_h(adapter, fast, eng, pref_b, mp4_p, nf, q_rows, bench_tps=(vi == 0))
            del pref_b, pref_a
            cleanup_cuda()
            recs.append({"videoID": vid_id, "prefix_tokens": pe, **ra})
            print(f"  [VMME {tag} {vi+1}/{len(vids)}] {vid_id} hit={sum(int(bool(q['hit'])) for q in ra['qas'])}/{len(q_rows)} vram={ra['peak_vram_mb']:.0f}MB", flush=True)
        hits = [int(bool(q["hit"])) for r in recs for q in r["qas"]]
        res_buckets[tag] = {
            "n_videos": len(recs),
            "hits": int(sum(hits)),
            "total_qas": len(hits),
            "acc_pct": round(float(np.mean(hits)) * 100.0, 2),
            "max_vram_mb": round(max(r["peak_vram_mb"] for r in recs), 1),
            "max_vram_gb": round(max(r["peak_vram_mb"] for r in recs) / 1024.0, 2),
            "mean_fast_tps": round(float(np.mean([r["decode_tps"] for r in recs if r.get("decode_tps", 0) > 0])), 2) if any(r.get("decode_tps", 0) > 0 for r in recs) else 0.0,
            "h0_max_diff_max": max(float(r["h0_max_diff"]) for r in recs),
            "mean_rollback_ms": round(float(np.mean([r["mean_rollback_ms"] for r in recs])), 4),
            "vids": recs,
        }
    out = {"buckets": res_buckets, "ref_dir10j_j2": ref_d.get("summary", {}).get("j2", {})}
    _save_json(OUT_DIR / "dir12a_vlm_jpi_videomme.json", out)
    return out


def eval_gates_a() -> Dict[str, Any]:
    lat = json.loads((OUT_DIR / "dir12a_vlm_jpi_latency.json").read_text(encoding="utf-8"))
    vid = json.loads((OUT_DIR / "dir12a_vlm_jpi_videomme.json").read_text(encoding="utf-8"))
    doc = json.loads((OUT_DIR / "dir12a_vlm_jpi_mmlongbench.json").read_text(encoding="utf-8"))
    a3 = doc["summary"]["A3_dir12a_jpi"]
    w_gb = float(lat["weight_info"]["total_weight_gb"])
    pk_256k_gb = float(lat["multi_niah"]["video_3d_256k"]["peak_vram_gb"])
    pk_doc_gb = float(a3["peak_vram_max_gb"])
    gates = {
        "Gate_12A_1_weight_and_vram": {
            "weight_gb": w_gb, "weight_pass": (w_gb <= 6.0),
            "vram_256k_gb": pk_256k_gb, "vram_256k_pass": (pk_256k_gb <= 12.0),
            "doc_peak_vram_gb": pk_doc_gb, "doc_vram_pass": (pk_doc_gb <= 12.0),
            "pass": (w_gb <= 6.0 and pk_256k_gb <= 12.0 and pk_doc_gb <= 12.0),
        },
        "Gate_12A_2_mmlongbench_doc": {
            "exact_acc_pct": a3["acc_pct"], "exact_pass": (a3["acc_pct"] >= 46.50),
            "official_score_pct": a3["mean_score_pct"], "score_pass": (a3["mean_score_pct"] >= 49.50),
            "none_acc_pct": a3["none_acc_pct"], "none_pass": (a3["none_acc_pct"] >= 74.50),
            "pass": (a3["acc_pct"] >= 46.50 and a3["mean_score_pct"] >= 49.50 and a3["none_acc_pct"] >= 74.50),
        },
        "Gate_12A_3_videomme_and_multiniah": {
            "vmme_384f": vid["buckets"]["384f"]["acc_pct"],
            "vmme_1024f": vid["buckets"]["1024f"]["acc_pct"],
            "vmme_1900f": vid["buckets"]["1900f"]["acc_pct"],
            "doc_2d_128k": f"{lat['multi_niah']['doc_2d_128k']['hits']}/4",
            "video_3d_256k": f"{lat['multi_niah']['video_3d_256k']['hits']}/4",
            "pass": (
                vid["buckets"]["384f"]["acc_pct"] >= 66.67
                and vid["buckets"]["1024f"]["acc_pct"] >= 66.67
                and vid["buckets"]["1900f"]["acc_pct"] >= 66.67
                and lat["multi_niah"]["doc_2d_128k"]["hits"] == 4
                and lat["multi_niah"]["video_3d_256k"]["hits"] == 4
            ),
        },
        "Gate_12A_4_blackwell_decode_tps": {
            "decode_tps_guard_off": lat["decode_tps_guard_off"],
            "decode_tps_guard_on": lat["decode_tps_guard_on"],
            "pass": (lat["decode_tps_guard_off"] >= 105.0),
        },
        "Gate_12A_5_reversible_rollback": {
            "h0_max_diff": lat["h0_max_diff"],
            "warmed_rollback_ms_mean": lat["warmed_rollback_ms_mean"],
            "pass": (lat["h0_max_diff"] == 0.0 and lat["warmed_rollback_ms_mean"] <= 0.05),
        },
    }
    gates["all_pass"] = all(v["pass"] for k, v in gates.items() if k.startswith("Gate_"))
    _save_json(OUT_DIR / "dir12a_gates.json", gates)
    print("\n=== DIR 12A GATES ===", json.dumps(gates, indent=2), flush=True)
    return gates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="calib,latency,videomme,doc_a3,doc_a2,gates")
    ap.add_argument("--vit-mode", choices=["bf16", "int8", "int8_edge_bf16"], default="int8")
    ap.add_argument("--quant-mode", choices=["gptq", "rtn"], default="gptq")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--k-hot-4096", type=int, default=128)
    ap.add_argument("--k-hot-12288", type=int, default=256)
    ap.add_argument("--max-docs", type=int, default=0)
    args = ap.parse_args()
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    kg, vg = _dir10h_group_sizes()
    lam_ortho, tau_ortho = _load_locked_lambda(DIR10G_OUT)
    df = pd.read_parquet(REPO_ROOT / "data" / "mmlongbench_doc" / "data" / "train-00000-of-00001.parquet")
    docs = _all_mmlongbench_docs(df)
    if args.max_docs > 0:
        docs = docs[: args.max_docs]

    model_path = str(REPO_ROOT / "data" / "Qwen3-VL-8B-Instruct")

    # Need A3 model?
    need_a3 = any(m in modes for m in ("calib", "sanity10", "probe6", "latency", "videomme", "doc_a3"))
    if need_a3:
        model, processor = load_model_and_processor(model_path)
        cfg = make_dir10g_config(involution_mode="phase_a_int8", c3_recall_slots=1536, int4_k_group_size=kg, int4_v_group_size=vg)
        # MUST init adapter BEFORE quantizing (reads BF16 k_proj.weight for exact SVD subspaces!)
        adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
        doc_s, _ = generate_doc_multiniah(4096, 1, 99)
        adapter.calibrate_door1(sample_img=doc_s[0])

        if "calib" in modes and len(modes) == 1:
            collect_dir12a_calib(model, processor)
            return

        if args.quant_mode == "gptq":
            w_info = convert_qwen3_vl_to_a3_gptq(
                model, processor,
                k_hot_4096=args.k_hot_4096, k_hot_12288=args.k_hot_12288,
                quantize_vit_int8=(args.vit_mode != "bf16"),
                keep_vit_edge_bf16=(args.vit_mode == "int8_edge_bf16"),
                rebuild_cache=args.rebuild_cache,
            )
        else:
            calib = collect_dir12a_calib(model, processor)
            w_info = convert_qwen3_vl_to_a3(
                model, calib,
                k_hot_4096=args.k_hot_4096, k_hot_12288=args.k_hot_12288,
                quantize_vit_int8=(args.vit_mode != "bf16"),
                keep_vit_edge_bf16=(args.vit_mode == "int8_edge_bf16"),
            )
        fast, _ = _build_engine_from_quantized(adapter, lam_ortho, tau_ortho)

        if "sanity10" in modes:
            p_tag = f"sanity10_{args.vit_mode}_{args.quant_mode}"
            s_recs, s_sum = _eval_doc_suite(
                adapter, fast, lam_ortho, tau_ortho, kg, vg, docs[:10], df,
                OUT_DIR / f"dir12a_{p_tag}_partial.json", p_tag,
            )
            _save_json(OUT_DIR / f"dir12a_{p_tag}.json", {"weight_info": w_info, "summary": {k: v for k, v in s_sum.items() if k != "per_qa_hits"}, "docs": s_recs})
            print(f"[SANITY10 {args.vit_mode}/{args.quant_mode}] {json.dumps({k: v for k, v in s_sum.items() if k != 'per_qa_hits'}, indent=2)}", flush=True)

        if "probe6" in modes:
            probe_ids = {
                "0b85477387a9d0cc33fca0f4becaa0e5.pdf",
                "12-15-15-ISIS-and-terrorism-release-final.pdf",
                "AMAZON_2017_10K.pdf",
                "COSTCO_2021_10K.pdf",
                "2311.16502v3.pdf",
                "2309.17421v2.pdf",
            }
            p_docs = [x for x in docs if x[0] in probe_ids]
            p_recs, p_sum = _eval_doc_suite(
                adapter, fast, lam_ortho, tau_ortho, kg, vg, p_docs, df,
                OUT_DIR / "dir12a_probe6_partial.json", "probe6_gptq",
            )
            old_p = OUT_DIR / "dir12a_a3_doc_full_old_rtn.json"
            old_map = {d["doc_id"]: d for d in json.loads(old_p.read_text())["docs"]} if old_p.exists() else {}
            e1_p = REPO_ROOT / "eval_sota" / "results" / "stage4_2d_full_1091.json"
            e1_map = {d["doc_id"]: d["threedoor_exact_main"] for d in json.loads(e1_p.read_text())["docs"]} if e1_p.exists() else {}
            comp = []
            tot_e1 = tot_old = tot_new = tot_n = 0
            for r in p_recs:
                did = r["doc_id"]
                hn = sum(q["hit"] for q in r["qas"])
                ho = sum(q["hit"] for q in old_map[did]["qas"]) if did in old_map else -1
                he = sum(q["hit"] for q in e1_map[did]["qas"]) if did in e1_map else -1
                n = len(r["qas"])
                tot_new += hn; tot_old += max(0, ho); tot_e1 += max(0, he); tot_n += n
                comp.append({"doc_id": did, "n": n, "e1_bf16": he, "old_rtn": ho, "new_gptq": hn, "peak_vram_mb": r["peak_vram_mb"]})
                print(f"  [PROBE6] {did[:32]:32s}: E1={he}/{n} | OLD_RTN={ho}/{n} | NEW_GPTQ={hn}/{n} | vram={r['peak_vram_mb']:.0f}MB", flush=True)
            _save_json(OUT_DIR / "dir12a_probe6_gptq.json", {"weight_info": w_info, "summary": {k: v for k, v in p_sum.items() if k != "per_qa_hits"}, "comparison": comp, "totals": {"n": tot_n, "e1_bf16": tot_e1, "old_rtn": tot_old, "new_gptq": tot_new}})
            print(f"=== PROBE6 TOTAL: E1={tot_e1}/{tot_n} | OLD_RTN={tot_old}/{tot_n} | NEW_GPTQ={tot_new}/{tot_n} ===", flush=True)

        if "latency" in modes:
            run_latency_and_niah(adapter, fast, lam_ortho, tau_ortho, kg, vg, w_info)
        if "videomme" in modes:
            run_videomme(adapter, fast, lam_ortho, tau_ortho)
        if "doc_a3" in modes:
            a3_recs, a3_sum = _eval_doc_suite(
                adapter, fast, lam_ortho, tau_ortho, kg, vg, docs, df,
                OUT_DIR / "dir12a_a3_doc_partial.json", "A3_jpi",
            )
            _save_json(OUT_DIR / "dir12a_a3_doc_full.json", {"weight_info": w_info, "summary": a3_sum, "docs": a3_recs})

        del fast, adapter, model, processor
        cleanup_cuda()

    if "doc_a2" in modes:
        model, processor = load_model_and_processor(model_path)
        cfg = make_dir10g_config(involution_mode="phase_a_int8", c3_recall_slots=1536, int4_k_group_size=kg, int4_v_group_size=vg)
        adapter = ThreeDoorQwen3VLAdapter(model, processor, cfg)
        doc_s, _ = generate_doc_multiniah(4096, 1, 99)
        adapter.calibrate_door1(sample_img=doc_s[0])
        w2_info = convert_qwen3_vl_to_a2(model)
        fast, _ = _build_engine_from_quantized(adapter, lam_ortho, tau_ortho)
        a2_recs, a2_sum = _eval_doc_suite(
            adapter, fast, lam_ortho, tau_ortho, kg, vg, docs, df,
            OUT_DIR / "dir12a_a2_doc_partial.json", "A2_unif4",
        )
        _save_json(OUT_DIR / "dir12a_a2_doc_full.json", {"weight_info": w2_info, "summary": a2_sum, "docs": a2_recs})
        del fast, adapter, model, processor
        cleanup_cuda()

    # Merge A0/A1 refs + A2 + A3 into `dir12a_vlm_jpi_mmlongbench.json`
    a3_p = OUT_DIR / "dir12a_a3_doc_full.json"
    a2_p = OUT_DIR / "dir12a_a2_doc_full.json"
    if a3_p.exists() and a2_p.exists():
        a3_d = json.loads(a3_p.read_text(encoding="utf-8"))
        a2_d = json.loads(a2_p.read_text(encoding="utf-8"))
        e2_a2 = json.loads((REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage2_2d" / "arm2a_unif4_breakdown.json").read_text(encoding="utf-8"))
        e1_2d = json.loads((REPO_ROOT / "eval_sota" / "results" / "stage4_2d_full_1091.json").read_text(encoding="utf-8"))
        e2_l = json.loads((REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage2_2d" / "arm2c_2d_latency_and_opt.json").read_text(encoding="utf-8"))
        a0_hits = e1_2d["summary"]["native_bf16"]["per_qa_hits"]
        a1_hits = e1_2d["summary"]["threedoor_exact_main"]["per_qa_hits"]
        a3_hits = a3_d["summary"]["per_qa_hits"]
        a2_hits = a2_d["summary"]["per_qa_hits"]
        paired = {}
        if len(a3_hits) == len(a0_hits):
            paired["A3_vs_A0_native"] = paired_report(a3_hits, a0_hits)
            paired["A3_vs_A1_dir10j"] = paired_report(a3_hits, a1_hits)
        if len(a3_hits) == len(a2_hits):
            paired["A3_vs_A2_unif4"] = paired_report(a3_hits, a2_hits)
        merged = {
            "summary": {
                "A0_native_bf16": e2_a2["overall"]["native_bf16"],
                "A1_dir10j_bf16": e2_a2["overall"]["threedoor_exact_main"],
                "A2_uniform_int4": {k: v for k, v in a2_d["summary"].items() if k != "per_qa_hits"},
                "A3_dir12a_jpi": {k: v for k, v in a3_d["summary"].items() if k != "per_qa_hits"},
            },
            "latency_ref_a0_a1": e2_l["methods"],
            "weight_info": {"A2": a2_d["weight_info"], "A3": a3_d["weight_info"]},
            "paired_mcnemar": paired,
        }
        _save_json(OUT_DIR / "dir12a_vlm_jpi_mmlongbench.json", merged)
        print("[Dir12A] Wrote dir12a_vlm_jpi_mmlongbench.json", flush=True)

    if "gates" in modes:
        eval_gates_a()


if __name__ == "__main__":
    main()
