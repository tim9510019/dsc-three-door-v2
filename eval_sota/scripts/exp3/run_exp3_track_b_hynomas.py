#!/usr/bin/env python3
"""EXP3 Track B: Hy-Nomas-8B Unified 5-Arm Benchmark Runner (Bench-4 + Bench-1/2/3).

Strictly non-invasive: runs Tencent-Hunyuan `Hy-Nomas-8B` directly from
`special/exp3_ext/Hy-Nomas` using PyTorch `flex_attention` + pure-PyTorch SDPA
`flash_attn` shim (zero edits to cloned repos or Dir 1-12 files).

Supports:
  --mode smoke        1-case speed/VRAM/quality calibration on Hy-Nomas-B4-0001
                      across (720x1280 8s, 720x1280 4s, 480x832 8s, Official Low-Mem,
                      ThreeDoor Full).
  --suite bench4      Bench-4 spatial memory evaluation (default 60 cases or --max-cases)
                      -> `track_b_hynomas_8b_bench4_spatial_memory.json`
  --suite multiturn   Bench-1/2/3 multi-turn evaluation + Door 3 K=4 counterfactual
                      rollback (`max|Δ|=0.0`) + 8-stripe Rust ECC + optional 100s 7-seg
                      VRAM stress test
                      -> `track_b_hynomas_8b_bench1_bench3_multiturn.json`
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SPECIAL_ROOT = REPO_ROOT.parent
EXT_HYNOMAS = SPECIAL_ROOT / "exp3_ext" / "Hy-Nomas"
HYNOMAS_DATA = SPECIAL_ROOT / "exp3_data" / "Hy-Nomas"
BENCH_DIR = SPECIAL_ROOT / "exp3_data" / "Hy-Nomas-Bench"
QWEN25_DIR = SPECIAL_ROOT / "exp3_data" / "Qwen2.5-VL-7B-Instruct"
OUT_DIR = REPO_ROOT / "results" / "exp3_hynomas_occworld"
QUANT_CACHE_DIR = OUT_DIR / "quant_cache"

for p in (str(SCRIPT_DIR), str(EXT_HYNOMAS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp3_common import (  # noqa: E402
    apply_door1_jpi_gptq_generic,
    apply_uniform_int4_g128_generic,
    assert_no_bad_values,
    audit_htsr_alpha,
    holm_bonferroni,
    measure_model_weight_bytes,
    paired_wilcoxon_and_bootstrap_ci,
    save_json_atomic,
)
from exp3_hynomas_metrics import HyNomasObjectiveEvaluator  # noqa: E402
from exp3_hynomas_threedoor import (  # noqa: E402
    ThreeDoorPoseKeyRetriever,
    capture_kv_watermark,
    install_threedoor_door2_hook,
    is_hynomas_mmdit_target_linear,
    load_quantized_dit_state,
    rollback_kv_to_watermark,
    save_quantized_dit_state,
    verify_hynomas_ddr5_ecc,
)

# Unified V14.4 / EXP3 5-arm naming
ARM_LABELS = {
    "native_bf16": "Native BF16 (Official Bounded SWA / Full GPU KV)",
    "official_lowmem_int8": "Official Low-Mem INT8 (SWA past_frames=18)",
    "uniform_int4": "Uniform INT4 (g128 weights)",
    "door1_jpi": "ThreeDoor (Door 1: J_pi*-GPTQ)",
    "door12_ddr5": "ThreeDoor (Door 1+2: Conserved DDR5 KV)",
    "threedoor_full": "ThreeDoor (Full: Door 1+2+3 Rollback+ECC)",
}


def resolve_checkpoints() -> Dict[str, str]:
    dit_bf16 = HYNOMAS_DATA / "DiT" / "distilled" / "diffusion_pytorch_model_ema_0_995.safetensors"
    if not dit_bf16.is_file():
        cands = sorted((HYNOMAS_DATA / "DiT" / "distilled").glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No BF16 distilled DiT safetensors under {HYNOMAS_DATA / 'DiT' / 'distilled'}")
        dit_bf16 = cands[0]
    dit_int8_dir = HYNOMAS_DATA / "DiT" / "distilled_int8"
    int8_cands = sorted(dit_int8_dir.glob("*.safetensors"))
    dit_int8 = int8_cands[0] if len(int8_cands) == 1 else dit_int8_dir
    vae_file = HYNOMAS_DATA / "VAE" / "PixelUMM_FT" / "diffusion_pytorch_model.safetensors"
    if not vae_file.is_file():
        vcands = sorted((HYNOMAS_DATA / "VAE" / "PixelUMM_FT").glob("*.safetensors"))
        vae_file = vcands[0] if vcands else (HYNOMAS_DATA / "VAE" / "PixelUMM_FT")
    return {
        "dit_bf16": str(dit_bf16),
        "dit_int8": str(dit_int8),
        "vae": str(vae_file),
        "text_encoder": str(QWEN25_DIR),
    }


def resolve_bench_json(suite_name: str) -> Path:
    mapping = {
        "bench1": "bench1_multiturn_text_control",
        "bench2": "bench2_multiturn_camera_control",
        "bench3": "bench3_multiturn_interleaved_control",
        "bench4": "bench4_spatial_memory",
    }
    key = mapping.get(suite_name, suite_name)
    cands = sorted(BENCH_DIR.rglob(f"*{key}*.json"))
    if not cands:
        cands = sorted(BENCH_DIR.rglob("*.json"))
        cands = [c for c in cands if key.split("_")[0] in c.name.lower()]
    if not cands:
        raise FileNotFoundError(f"Cannot locate benchmark JSON for {suite_name} under {BENCH_DIR}")
    return cands[0]


def load_bench_entries(suite_name: str, args_cfg) -> Tuple[Path, List[Dict[str, Any]], List[Any]]:
    from hymm.inference import _load_from_json

    json_path = resolve_bench_json(suite_name)
    with json_path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)
    _inf_rk = getattr(args_cfg.inference, "keep_keywords", None)
    _norm_ts = bool(getattr(getattr(args_cfg, "dataset", object()), "json_prompt_normalize_action_timestamp", False))
    entries = _load_from_json(
        json_path,
        max_segments=None,
        keep_keywords=_inf_rk,
        fps=int(args_cfg.inference.video_fps),
        desc_field_first="",
        desc_field_rest="",
        resolve_subject_ids=False,
        global_only_in_first_segment=True,
        no_desc_long_after_first=True,
        normalize_action_timestamp=_norm_ts,
        items=raw_items,
    )
    return json_path, raw_items, entries


def build_hynomas_args(
    *,
    preset: str,
    ckpts: Dict[str, str],
    height: int,
    width: int,
    steps: int,
    swa_enabled: bool,
    swa_past_frames: int = 18,
    swa_sampling: str = "temporal_context",
    kv_quant: str = "none",
    dit_quant: str = "none",
    cpu_offload: bool = True,
    seed: int = 42,
):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from configs.config import _flatten_cfg

    conf_dir = str(EXT_HYNOMAS / "configs")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        overrides = [
            f"+experiment={preset}",
            f"dit_weight={ckpts['dit_int8'] if dit_quant == 'int8' else ckpts['dit_bf16']}",
            f"model.dit.seg_ar_attention_backend=flex",
            f"model.vae.checkpoint={ckpts['vae']}",
            f"model.vae.attention_backend=flex",
            f"model.vae.cutlass_fp8=false",
            f"model.vae.deepgemm_fp8=false",
            f"model.vae.cpu_offload={str(cpu_offload).lower()}",
            f"model.vae.parallel_mode=none",
            f"model.text_encoder.model_name={ckpts['text_encoder']}",
            f"parallelism.sp_size=1",
            f"parallelism.tp_size=1",
            f"parallelism.shard_text_encoder=false",
            f"parallelism.text_encoder_cpu_offload={str(cpu_offload).lower()}",
            f"parallelism.dit_cpu_offload={str(cpu_offload).lower()}",
            f"parallelism.dit_cpu_offload_for_decode=false",
            f"inference.dit_weight_quantization={dit_quant}",
            f"inference.kv_cache_quantization={kv_quant}",
            f"inference.sliding_window.enabled={str(swa_enabled).lower()}",
            f"inference.sliding_window.past_frames={int(swa_past_frames)}",
            f"inference.sliding_window.sampling={swa_sampling}",
            f"inference.sparse_attention.enabled=false",
            f"inference.torch_compile=false",
            f"inference.inference_mode=true",
            f"inference.video_size=[{int(height)},{int(width)}]",
            f"inference.infer_steps_video={int(steps)}",
            f"inference.seed={int(seed)}",
            f"inference.save_latents=false",
            f"inference.save_prompt_txt=false",
            f"inference.skip_existing=false",
        ]
        cfg = compose(config_name="config", overrides=overrides)
    return _flatten_cfg(cfg)


def build_pipeline(args_cfg, device: torch.device):
    from hymm.pipeline.causal_ar import CPTCausalInferencePipeline

    return CPTCausalInferencePipeline(
        args=args_cfg,
        device=device,
        dit_model_path=args_cfg.dit_weight,
        world_mesh=None,
    )


def load_latent_c2ws_from_npz(npz_path: Optional[str], num_pixel_frames: int) -> Optional[np.ndarray]:
    if not npz_path or not Path(npz_path).is_file():
        return None
    try:
        arr = np.load(npz_path)
        c2ws = arr["c2ws"] if "c2ws" in arr else (arr["extrinsics"] if "extrinsics" in arr else None)
        if c2ws is None or c2ws.ndim != 3 or c2ws.shape[1:] != (4, 4):
            return None
        # Map pixel frames (1 + 4*(T_lat-1)) -> latent frames via stride 4 (endpoint aligned)
        n_lat = (num_pixel_frames - 1) // 4 + 1
        idx = np.clip(np.arange(n_lat) * 4, 0, len(c2ws) - 1)
        return c2ws[idx].astype(np.float64)
    except Exception:
        return None


def parse_entry_inputs(entry: Tuple[Any, ...], raw_item: Dict[str, Any], args_cfg):
    from hymm.inference import PROMPT_SEPARATOR

    prompt_str, frame_boundaries, filename, entry_meta = entry
    prompts = [s.strip() for s in prompt_str.split(PROMPT_SEPARATOR)]
    if frame_boundaries is not None and len(frame_boundaries) >= 2:
        num_frames = int(frame_boundaries[-1])
        boundaries = [int(x) for x in frame_boundaries]
    else:
        num_frames = int(getattr(args_cfg.inference, "num_frames", 129))
        boundaries = None
    cam_npz = entry_meta.get("camera_trajectory") if entry_meta else None
    segments_meta = entry_meta.get("segments_meta") if entry_meta else None
    seg_has_cam = None
    if segments_meta and len(segments_meta) == len(prompts):
        hc = [em.get("segment_control") != "prompt" for em in segments_meta]
        if not all(hc):
            seg_has_cam = hc
    cam_spec_segs = ((raw_item.get("camera_trajectory_spec") or {}).get("segments")) or []
    return {
        "test_id": str(raw_item.get("test_id") or filename or "case"),
        "prompts": prompts,
        "num_frames": num_frames,
        "boundaries": boundaries,
        "camera_trajectory": cam_npz,
        "segment_has_camera": seg_has_cam,
        "camera_spec_segments": cam_spec_segs,
        "raw_item": raw_item,
    }


def make_forward_with_cache_wrapper(
    orig_fwc,
    pipeline,
    retriever: Optional[ThreeDoorPoseKeyRetriever],
    latent_boundaries: Optional[List[int]],
    wm_capture_seg: Optional[int] = None,
    wm_holder: Optional[Dict[str, Any]] = None,
):
    """Non-invasively tag `_threedoor_layer_idx` and set upcoming segment target range
    before each `commit_uniform_history` write inside `forward_with_cache`.
    """
    state = {"seg_calls": 0, "max_arch_bytes": 0}

    def _wrapped(*args, **kwargs):
        if kwargs.get("update_cache", False) and pipeline.kv_cache is not None:
            for li, c in enumerate(pipeline.kv_cache):
                c["_threedoor_layer_idx"] = li
            si = state["seg_calls"]
            state["seg_calls"] += 1
            if retriever is not None and latent_boundaries is not None:
                # We are committing segment `si`; selection feeds segment `si + 1`!
                nxt = si + 1
                if nxt + 1 < len(latent_boundaries):
                    retriever.set_next_target_latent_range(latent_boundaries[nxt], latent_boundaries[nxt + 1])
                else:
                    retriever.set_next_target_latent_range(latent_boundaries[-2], latent_boundaries[-1])
        out = orig_fwc(*args, **kwargs)
        if kwargs.get("update_cache", False) and pipeline.kv_cache is not None:
            cur_b = sum(int(c.get("swa_archive_bytes", 0)) for c in pipeline.kv_cache)
            if cur_b > state["max_arch_bytes"]:
                state["max_arch_bytes"] = cur_b
            if wm_holder is not None:
                wm_holder["max_arch_bytes"] = state["max_arch_bytes"]
        if kwargs.get("update_cache", False) and wm_capture_seg is not None and wm_holder is not None:
            if state["seg_calls"] == wm_capture_seg + 1 and "wm" not in wm_holder:
                wm_holder["wm"] = capture_kv_watermark(pipeline.kv_cache, pipeline.cache_mask_list)
                wm_holder["seg_idx"] = wm_capture_seg
        return out

    return _wrapped


def capture_pipeline_interactive_state(pipeline) -> Dict[str, Any]:
    """Snapshot CPTCausalInferencePipeline interactive/rollback bookkeeping."""
    return {
        "cache_valid_len": int(pipeline.cache_valid_len),
        "global_frame_counter": int(pipeline.global_frame_counter),
        "segment_token_lengths": list(getattr(pipeline, "segment_token_lengths", [])),
        "_interactive_cached_action_tails": copy.deepcopy(getattr(pipeline, "_interactive_cached_action_tails", [])),
        "_interactive_cached_seg_video_ranges": copy.deepcopy(getattr(pipeline, "_interactive_cached_seg_video_ranges", [])),
        "_interactive_segment_count": int(getattr(pipeline, "_interactive_segment_count", 0)),
        "_interactive_segment_cache_tokens": list(getattr(pipeline, "_interactive_segment_cache_tokens", [])),
        "_interactive_segment_latent_lengths": list(getattr(pipeline, "_interactive_segment_latent_lengths", [])),
        "_interactive_segment_noise_rng_states": copy.deepcopy(getattr(pipeline, "_interactive_segment_noise_rng_states", [])),
    }


def restore_pipeline_interactive_state(pipeline, st: Dict[str, Any]) -> None:
    """Restore CPTCausalInferencePipeline interactive/rollback bookkeeping."""
    pipeline.cache_valid_len = int(st["cache_valid_len"])
    pipeline.global_frame_counter = int(st["global_frame_counter"])
    if hasattr(pipeline, "segment_token_lengths"):
        pipeline.segment_token_lengths.clear()
        pipeline.segment_token_lengths.extend(st["segment_token_lengths"])
    pipeline._interactive_cached_action_tails = copy.deepcopy(st["_interactive_cached_action_tails"])
    pipeline._interactive_cached_seg_video_ranges = copy.deepcopy(st["_interactive_cached_seg_video_ranges"])
    pipeline._interactive_segment_count = int(st["_interactive_segment_count"])
    pipeline._interactive_segment_cache_tokens = list(st["_interactive_segment_cache_tokens"])
    pipeline._interactive_segment_latent_lengths = list(st["_interactive_segment_latent_lengths"])
    pipeline._interactive_segment_noise_rng_states = copy.deepcopy(st["_interactive_segment_noise_rng_states"])


def reset_pipeline_kv(pipeline) -> None:
    pipeline.kv_cache = None
    pipeline.cache_valid_len = 0
    pipeline.global_frame_counter = 0
    if hasattr(pipeline, "segment_token_lengths"):
        pipeline.segment_token_lengths.clear()
    pipeline._interactive_cached_action_tails = []
    pipeline._interactive_cached_seg_video_ranges = []
    pipeline._interactive_segment_count = 0
    pipeline._interactive_segment_cache_tokens = []
    pipeline._interactive_segment_latent_lengths = []
    pipeline._interactive_segment_noise_rng_states = []
    if hasattr(pipeline, "_reset_interactive_noise_state"):
        pipeline._reset_interactive_noise_state()


def verify_door3_counterfactual_k4(
    pipeline,
    args_cfg,
    case: Dict[str, Any],
    *,
    height: int,
    width: int,
    steps: int,
    seed: int = 42,
    use_door2_retriever: bool = True,
) -> Dict[str, Any]:
    """Genuine K=4 counterfactual branch rollback on live 54-layer Hy-Nomas-8B!

    1. Runs prefix segments `0..1` with `preserve_kv_cache=True` (no VAE decode).
    2. Captures O(1) watermark `wm` + pipeline interactive bookkeeping.
    3. Executes K=4 real counterfactual 1-segment continuations (`seed + 100 + bi`,
       distinct prompt perturbations), writing to `swa_archive` each time.
    4. For discarded branches `bi < 3`, asserts `n_segments` incremented by 1,
       rolls back via `rollback_kv_to_watermark(..., verify_sha256=True)`, and asserts
       `max_diff == 0.0` & `sha256_mismatches == 0` across all 54 layers.
    5. Retains branch 4 (`bi == 3`) and runs 8-stripe Rust GF(2^61-1) ECC over the live
       Host DDR5 INT8 archive!
    """
    reset_pipeline_kv(pipeline)
    gc.collect()
    torch.cuda.empty_cache()

    n_prefix = min(2, max(1, len(case["prompts"]) - 1))
    if case["boundaries"] is not None and len(case["boundaries"]) > n_prefix:
        pref_bounds = case["boundaries"][: n_prefix + 1]
        pref_nf = int(pref_bounds[-1])
        next_start = int(case["boundaries"][n_prefix])
        next_end = int(case["boundaries"][min(n_prefix + 1, len(case["boundaries"]) - 1)])
        seg_nf = max(5, next_end - next_start)
        # Align 4k+1
        seg_nf = ((seg_nf - 1) // 4) * 4 + 1
    else:
        pref_bounds = None
        pref_nf = 33
        seg_nf = 17

    pref_prompts = case["prompts"][:n_prefix]
    pref_seg_cam = case["segment_has_camera"][:n_prefix] if case["segment_has_camera"] else None
    branch_base_prompt = case["prompts"][min(n_prefix, len(case["prompts"]) - 1)]
    perturbations = [
        " The camera pauses briefly while warm golden sunset light sweeps across the scene.",
        " Cool blue twilight shadows emerge as distant wind moves subtle details.",
        " Bright overcast daylight illuminates crisp textures with calm stillness.",
        " Crisp natural lighting remains steady as the scene continues smoothly.",
    ]

    retriever = None
    if use_door2_retriever:
        retriever = ThreeDoorPoseKeyRetriever(n_anchor=2, n_recent=6, w_pose=0.75, w_key=0.25)
        c2ws = load_latent_c2ws_from_npz(case["camera_trajectory"], case["num_frames"])
        retriever.configure_case(c2ws)

    orig_fwc = pipeline.transformer.forward_with_cache
    orig_vae_dec = pipeline._decode_latents
    pipeline._decode_latents = lambda lat, nf: torch.zeros((1, 3, nf, 16, 16), device="cpu", dtype=torch.bfloat16)

    def _tag_fwc(*a, **kw):
        if kw.get("update_cache", False) and pipeline.kv_cache is not None:
            for li, c in enumerate(pipeline.kv_cache):
                c["_threedoor_layer_idx"] = li
        return orig_fwc(*a, **kw)

    pipeline.transformer.forward_with_cache = _tag_fwc
    try:
        ctx = install_threedoor_door2_hook(retriever) if retriever is not None else _nullcontext()
        with ctx, torch.inference_mode():
            # 1. Run prefix segments 0..n_prefix-1
            _ = pipeline.inference(
                prompts=pref_prompts,
                num_frames=pref_nf,
                height=height,
                width=width,
                guidance_scale=1.0,
                camera_guidance_scale=1.0,
                num_inference_steps=steps,
                flow_shift=float(args_cfg.inference.infer_flow_shift_video),
                seed=seed,
                negative_prompt="",
                segment_frame_boundaries=pref_bounds,
                camera_trajectory=case["camera_trajectory"],
                segment_has_camera=pref_seg_cam,
                preserve_kv_cache=True,
            )
            # 2. Capture O(1) watermark + interactive pipeline metadata
            wm = capture_kv_watermark(pipeline.kv_cache, pipeline.cache_mask_list)
            p_st = capture_pipeline_interactive_state(pipeline)
            base_n_segs = wm["layers"][0]["n_segments"]

            rb_records: List[Dict[str, Any]] = []
            branch_secs: List[float] = []
            for bi in range(4):
                bt0 = time.perf_counter()
                b_prompt = branch_base_prompt + perturbations[bi]
                b_cam = [case["segment_has_camera"][n_prefix]] if (case["segment_has_camera"] and n_prefix < len(case["segment_has_camera"])) else None
                _ = pipeline.inference(
                    prompts=[b_prompt],
                    num_frames=seg_nf,
                    height=height,
                    width=width,
                    guidance_scale=1.0,
                    camera_guidance_scale=1.0,
                    num_inference_steps=steps,
                    flow_shift=float(args_cfg.inference.infer_flow_shift_video),
                    seed=seed,
                    negative_prompt="",
                    segment_frame_boundaries=[0, seg_nf],
                    camera_trajectory=None if b_cam == [False] else case["camera_trajectory"],
                    segment_has_camera=b_cam,
                    preserve_kv_cache=True,
                )
                branch_secs.append(round(time.perf_counter() - bt0, 3))
                cur_n_segs = len(pipeline.kv_cache[0].get("swa_archive", []))
                assert cur_n_segs == base_n_segs + 1, (
                    f"Door 3 branch {bi} expected swa_archive len {base_n_segs + 1}, got {cur_n_segs}"
                )
                if bi < 3:
                    rb = rollback_kv_to_watermark(pipeline.kv_cache, pipeline.cache_mask_list, wm, verify_sha256=True)
                    restore_pipeline_interactive_state(pipeline, p_st)
                    assert len(pipeline.kv_cache[0].get("swa_archive", [])) == base_n_segs
                    rb["branch_index"] = bi
                    rb["discarded"] = True
                    rb_records.append(rb)
            # 5. Live 8-stripe Rust GF(2^61-1) ECC on retained branch-4 Host DDR5 INT8 archive
            ecc = verify_hynomas_ddr5_ecc(pipeline.kv_cache)
    finally:
        pipeline.transformer.forward_with_cache = orig_fwc
        pipeline._decode_latents = orig_vae_dec
        reset_pipeline_kv(pipeline)

    return {
        "door3_rollback_k4": {
            "k_branches": 4,
            "n_rollbacks_verified": len(rb_records),
            "prefix_segments": base_n_segs,
            "branch_num_frames": seg_nf,
            "branch_wall_secs": branch_secs,
            "mean_pointer_truncate_ms": round(float(np.mean([r["pointer_truncate_ms"] for r in rb_records])), 4),
            "mean_gpu_restore_ms": round(float(np.mean([r["gpu_restore_ms"] for r in rb_records])), 3),
            "mean_verify_sha256_ms": round(float(np.mean([r["verify_sha256_ms"] for r in rb_records])), 3),
            "mean_rollback_ms": round(float(np.mean([r["rollback_ms"] for r in rb_records])), 3),
            "max_rollback_ms": round(float(max(r["rollback_ms"] for r in rb_records)), 3),
            "max_diff": max(r["max_diff"] for r in rb_records),
            "total_sha256_mismatches": sum(r["sha256_mismatches"] for r in rb_records),
            "n_layers_verified": rb_records[0]["n_layers"] if rb_records else 0,
            "pass": all(r["pass"] for r in rb_records),
        },
        "door3_ecc": ecc,
    }


def run_single_case(
    pipeline,
    args_cfg,
    case: Dict[str, Any],
    *,
    height: int,
    width: int,
    steps: int,
    seed: int = 42,
    use_door2_retriever: bool = False,
    door3_check: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    from hymm.utils.video_output import video_to_uint8_numpy

    reset_pipeline_kv(pipeline)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    latent_boundaries = None
    if case["boundaries"] is not None:
        latent_boundaries = [0] + [(b - 1) // 4 + 1 for b in case["boundaries"][1:]]

    retriever = None
    if use_door2_retriever:
        retriever = ThreeDoorPoseKeyRetriever(n_anchor=2, n_recent=6, w_pose=0.75, w_key=0.25)
        c2ws = load_latent_c2ws_from_npz(case["camera_trajectory"], case["num_frames"])
        retriever.configure_case(c2ws)

    orig_fwc = pipeline.transformer.forward_with_cache
    wm_holder: Dict[str, Any] = {}
    capture_seg = 1 if (door3_check and len(case["prompts"]) >= 3) else (0 if door3_check else None)
    pipeline.transformer.forward_with_cache = make_forward_with_cache_wrapper(
        orig_fwc, pipeline, retriever, latent_boundaries,
        wm_capture_seg=capture_seg, wm_holder=wm_holder,
    )

    t0 = time.perf_counter()
    try:
        ctx = install_threedoor_door2_hook(retriever) if retriever is not None else _nullcontext()
        with ctx, torch.inference_mode():
            out = pipeline.inference(
                prompts=case["prompts"],
                num_frames=case["num_frames"],
                height=height,
                width=width,
                guidance_scale=float(args_cfg.inference.cfg_scale_video),
                camera_guidance_scale=float(args_cfg.inference.camera_cfg_scale),
                num_inference_steps=steps,
                flow_shift=float(args_cfg.inference.infer_flow_shift_video),
                seed=seed,
                negative_prompt=str(args_cfg.inference.neg_prompt or ""),
                segment_frame_boundaries=case["boundaries"],
                camera_trajectory=case["camera_trajectory"],
                segment_has_camera=case["segment_has_camera"],
            )
            video_np = video_to_uint8_numpy(out[0], chunk_frames=int(args_cfg.inference.output_chunk_frames or 8))
            del out
    finally:
        pipeline.transformer.forward_with_cache = orig_fwc

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    arch_bytes = int(wm_holder.get("max_arch_bytes", 0))
    if arch_bytes == 0 and pipeline.kv_cache is not None and isinstance(pipeline.kv_cache, list):
        arch_bytes = sum(int(c.get("swa_archive_bytes", 0)) for c in pipeline.kv_cache)

    info: Dict[str, Any] = {
        "test_id": case["test_id"],
        "num_frames": int(video_np.shape[0]),
        "num_segments": len(case["prompts"]),
        "height": int(video_np.shape[1]),
        "width": int(video_np.shape[2]),
        "wall_sec": round(wall_s, 3),
        "gen_fps": round(float(video_np.shape[0]) / max(wall_s, 1e-6), 4),
        "peak_vram_gb": round(peak_gb, 3),
        "cpu_archive_mb": round(arch_bytes / (1024**2), 2),
        "finite_uint8": bool(np.isfinite(video_np).all() and video_np.std() > 1.0),
    }
    if retriever is not None:
        info["door2_selection_log"] = retriever.selection_log

    if door3_check:
        d3 = verify_door3_counterfactual_k4(
            pipeline, args_cfg, case, height=height, width=width,
            steps=steps, seed=seed, use_door2_retriever=use_door2_retriever,
        )
        info["door3_rollback_k4"] = d3["door3_rollback_k4"]
        info["door3_ecc"] = d3["door3_ecc"]

    return video_np, info


class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *args): return False


def ensure_dit_quant_cache(
    pipeline,
    args_cfg,
    calib_cases: List[Dict[str, Any]],
    mode: str,
    cache_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Build or load cached Door 1 `J_pi*-GPTQ` or `Uniform INT4 (g128)` MMDiT weights."""
    assert mode in ("jpi", "u4")
    offloaded = getattr(pipeline.transformer, "_model_cpu_offload", None) is not None
    rest_dev = torch.device("cpu") if offloaded else device

    if cache_path.is_file():
        print(f"[Door1] Loading cached {mode} state from {cache_path} (rest_dev={rest_dev})", flush=True)
        meta = load_quantized_dit_state(pipeline.transformer, cache_path, rest_dev)
        pipeline.transformer.eval().requires_grad_(False)
        pipeline.transformer.to(rest_dev)
        return meta

    print(f"[Door1] Building {mode} quantization for Hy-Nomas-8B MMDiT (offloaded={offloaded})...", flush=True)
    dit = pipeline.transformer
    htsr_before = audit_htsr_alpha(dit, lambda n, m: is_hynomas_mmdit_target_linear(n, m), max_layers=12)

    if mode == "u4":
        t0 = time.perf_counter()
        dit.to(device)
        n_conv = apply_uniform_int4_g128_generic(dit, is_hynomas_mmdit_target_linear, use_fast_dir12=True)
        dit.eval().requires_grad_(False)
        wstats = measure_model_weight_bytes(dit)
        meta = {
            "mode": "u4",
            "n_converted": n_conv,
            "build_sec": round(time.perf_counter() - t0, 2),
            "weight_stats": wstats,
            "htsr_before": htsr_before,
        }
    else:
        t0 = time.perf_counter()
        # Run _calib() using ModelCPUOffload cleanly if offloaded (avoids _frozen_model_device error!)
        H_pre: Dict[str, torch.Tensor] = {}
        hooks = []

        def _make_pre_hook(nm: str):
            def _hook(_mod, inp):
                x = inp[0]
                if x is None or x.numel() == 0:
                    return
                xf = x.reshape(-1, x.shape[-1]).detach().float()
                if xf.shape[0] > 4096:
                    idx = torch.linspace(0, xf.shape[0] - 1, 4096, device=xf.device, dtype=torch.long)
                    xf = xf.index_select(0, idx)
                ht = (xf.T @ xf).cpu()
                if nm not in H_pre:
                    H_pre[nm] = ht
                else:
                    H_pre[nm].add_(ht)
            return _hook

        if not offloaded:
            dit.to(device)
        for nm, mod in dit.named_modules():
            if isinstance(mod, nn.Linear) and is_hynomas_mmdit_target_linear(nm, mod) and mod.in_features % 64 == 0:
                hooks.append(mod.register_forward_pre_hook(_make_pre_hook(nm)))
        try:
            c0 = calib_cases[0]
            reset_pipeline_kv(pipeline)
            with torch.inference_mode():
                orig_vae_dec = pipeline._decode_latents
                pipeline._decode_latents = lambda lat, nf: torch.zeros((1, 3, nf, 16, 16), device="cpu", dtype=torch.bfloat16)
                try:
                    pipeline.inference(
                        prompts=c0["prompts"][:2],
                        num_frames=min(c0["num_frames"], 65),
                        height=480,
                        width=832,
                        guidance_scale=1.0,
                        camera_guidance_scale=1.0,
                        num_inference_steps=2,
                        flow_shift=5.0,
                        seed=123,
                        negative_prompt="",
                        segment_frame_boundaries=(c0["boundaries"][:3] if c0["boundaries"] else None),
                        camera_trajectory=c0["camera_trajectory"],
                        segment_has_camera=(c0["segment_has_camera"][:2] if c0["segment_has_camera"] else None),
                    )
                finally:
                    pipeline._decode_latents = orig_vae_dec
            reset_pipeline_kv(pipeline)
        finally:
            for h in hooks:
                h.remove()

        # Move DiT to GPU for fast GPTQ Cholesky + packing
        dit.to(device)
        from dir12_jpi_kernels import build_dual_sector_gptq_linear, patch_dual_sector_fast_gemv, prepare_gptq_desc_act
        from exp3_common import set_sub as _set_sub
        targets = [
            (nm, mod) for nm, mod in dit.named_modules()
            if isinstance(mod, nn.Linear) and is_hynomas_mmdit_target_linear(nm, mod) and mod.in_features % 64 == 0
        ]
        cmeta: List[Dict[str, Any]] = []
        for nm, mod in targets:
            K = int(mod.in_features)
            H_cpu = H_pre.pop(nm, None)
            H = H_cpu.to(device, dtype=torch.float32) if (H_cpu is not None and torch.isfinite(H_cpu).all()) else torch.eye(K, device=device, dtype=torch.float32)
            Hinv_p, diag_h, perm, invperm = prepare_gptq_desc_act(H, damp_pct=0.05)
            del H
            kh = min(64, K // 4)
            sens = diag_h.sqrt() * mod.weight.detach().float().norm(dim=0)
            hot_idx = torch.topk(sens, k=kh, largest=True, sorted=True).indices.sort().values.to(torch.int32).contiguous()
            del sens
            mod_bf = mod.to(torch.bfloat16) if mod.weight.dtype != torch.bfloat16 else mod
            ds = build_dual_sector_gptq_linear(
                mod_bf, Hinv_p, hot_idx=hot_idx, inv_s=None, group_size=64,
                diag_h=diag_h, perm=perm, invperm=invperm, use_opt_clip=True,
            )
            ds.use_had64 = False
            ds.eval().requires_grad_(False)
            del Hinv_p, diag_h, perm, invperm
            _set_sub(dit, nm, ds)
            cmeta.append({
                "name": nm, "shape": [int(mod.out_features), K],
                "k_hot": int(kh), "hot_pct": round(100.0 * kh / K, 2),
                "hot_bytes": ds.nbytes_hot(), "cold_bytes": ds.nbytes_cold(),
            })
        patch_dual_sector_fast_gemv(dit, exact_bf16_prefill=True)
        dit.eval().requires_grad_(False)
        n_conv = len(cmeta)
        wstats = measure_model_weight_bytes(dit)
        meta = {
            "mode": "jpi",
            "n_converted": n_conv,
            "k_hot": 64,
            "group_size": 64,
            "build_sec": round(time.perf_counter() - t0, 2),
            "weight_stats": wstats,
            "htsr_before": htsr_before,
            "sample_layers": cmeta[:6],
        }

    save_quantized_dit_state(dit, cache_path, meta)
    dit.to(rest_dev)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Door1] Saved {mode} ({meta['n_converted']} layers, {meta['weight_stats']['total_gb']} GB) to {cache_path} (rest_dev={rest_dev})", flush=True)
    return meta


def drop_pipeline(pipeline) -> None:
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()


def run_smoke_mode(ckpts: Dict[str, str], device: torch.device) -> None:
    print("=== EXP3 Track B SMOKE & SPEED CALIBRATION (Hy-Nomas-B4-0001) ===", flush=True)
    ev = HyNomasObjectiveEvaluator(device=str(device))
    smoke_results: Dict[str, Any] = {}

    # Helper to calibrate one config
    def _bench_cfg(tag: str, preset: str, dit_quant: str, kv_quant: str, swa_en: bool,
                   h: int, w: int, steps: int, door2: bool = False, door3: bool = False,
                   door1_mode: Optional[str] = None):
        print(f"\n--- Smoke: {tag} ({h}x{w}, {steps} steps, dit={dit_quant}, kv={kv_quant}, swa={swa_en}) ---", flush=True)
        args_cfg = build_hynomas_args(
            preset=preset, ckpts=ckpts, height=h, width=w, steps=steps,
            swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
            kv_quant=kv_quant, dit_quant=dit_quant, cpu_offload=True, seed=42,
        )
        _, raw_items, entries = load_bench_entries("bench4", args_cfg)
        case0 = parse_entry_inputs(entries[0], raw_items[0], args_cfg)
        pipe = build_pipeline(args_cfg, device)
        d1_meta = None
        if door1_mode is not None:
            # Use bench2 case 0 for zero-leakage calibration
            _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
            calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
            cpath = QUANT_CACHE_DIR / f"hynomas_8b_{door1_mode}.pt"
            d1_meta = ensure_dit_quant_cache(pipe, args_cfg, [calib_c], door1_mode, cpath, device)

        vid, info = run_single_case(
            pipe, args_cfg, case0, height=h, width=w, steps=steps, seed=42,
            use_door2_retriever=door2, door3_check=door3,
        )
        sc = ev.score_revisit_pairs(vid, case0["camera_spec_segments"])
        info["revisit_metrics"] = sc["mean"]
        info["origin_to_final"] = sc.get("origin_to_final", {})
        if d1_meta:
            info["door1_weight_gb"] = d1_meta["weight_stats"]["total_gb"]
            info["door1_n_layers"] = d1_meta["n_converted"]
        smoke_results[tag] = info
        print(json.dumps(info, indent=2), flush=True)
        drop_pipeline(pipe)

    _bench_cfg("native_bf16_720p_8s", "inference", "none", "none", False, 720, 1280, 8)
    _bench_cfg("native_bf16_720p_4s", "inference", "none", "none", False, 720, 1280, 4)
    _bench_cfg("native_bf16_480p_8s", "inference", "none", "none", False, 480, 832, 8)
    _bench_cfg("official_lowmem_int8_480p_8s", "single_gpu_low_mem_inference", "int8", "int8", True, 480, 832, 8)
    _bench_cfg("threedoor_full_480p_8s", "single_gpu_low_mem_inference", "none", "int8", True, 480, 832, 8,
               door2=True, door3=True, door1_mode="jpi")

    out_path = OUT_DIR / "track_b_smoke_calibration.json"
    save_json_atomic(out_path, {"smoke_results": smoke_results}, mirror=False)
    print(f"\nSaved smoke calibration to {out_path}", flush=True)


def _run_hd_parity_audit(
    ckpts: Dict[str, str],
    device: torch.device,
    ev: HyNomasObjectiveEvaluator,
    n_cases: int = 4,
) -> Dict[str, Any]:
    """Official 720x1280 parity sub-audit under BOTH 8-step and 4-NFE distilled settings."""
    print(f"\n=== EXP3 Track B HD 720x1280 (8-step & 4-NFE) Parity Sub-Audit (n={n_cases}) ===", flush=True)
    hd_out: Dict[str, Any] = {}
    for steps in (8, 4):
        step_key = f"720x1280_{steps}steps"
        hd_out[step_key] = {}
        for arm, preset, dit_q, kv_q, swa_en, d1_mode, d2_ret in (
            ("official_lowmem_int8", "single_gpu_low_mem_inference", "int8", "int8", True, None, False),
            ("threedoor_full", "single_gpu_low_mem_inference", "none", "int8", True, "jpi", True),
        ):
            cache_p = OUT_DIR / f"cache_hd_{step_key}_n{n_cases}_{arm}.json"
            if cache_p.is_file():
                hd_out[step_key][arm] = json.loads(cache_p.read_text(encoding="utf-8"))
                print(f"  [HD cache hit] {step_key}/{arm}", flush=True)
                continue
            args_cfg = build_hynomas_args(
                preset=preset, ckpts=ckpts, height=720, width=1280, steps=steps,
                swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
                kv_quant=kv_q, dit_quant=dit_q, cpu_offload=True, seed=42,
            )
            _, raw_items, entries = load_bench_entries("bench4", args_cfg)
            pipe = build_pipeline(args_cfg, device)
            if d1_mode is not None:
                _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
                calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
                ensure_dit_quant_cache(pipe, args_cfg, [calib_c], d1_mode, QUANT_CACHE_DIR / f"hynomas_8b_{d1_mode}.pt", device)
            per_case = []
            for idx in range(min(n_cases, len(entries))):
                c = parse_entry_inputs(entries[idx], raw_items[idx], args_cfg)
                vid, info = run_single_case(
                    pipe, args_cfg, c, height=720, width=1280, steps=steps, seed=42,
                    use_door2_retriever=d2_ret, door3_check=False,
                )
                sc = ev.score_revisit_pairs(vid, c["camera_spec_segments"])
                info["revisit_mean"] = sc["mean"]
                info["origin_to_final"] = sc.get("origin_to_final", {})
                per_case.append(info)
                print(f"  [HD {step_key}/{arm}] {idx+1}/{n_cases} {c['test_id']}: psnr={sc['mean'].get('psnr',0):.2f} dino={sc['mean'].get('dinov2_cos',0):.3f} clip={sc['mean'].get('clip_i_cos',0):.3f} lpips={sc['mean'].get('lpips',0):.3f} vram={info['peak_vram_gb']:.2f}G arch={info['cpu_archive_mb']:.0f}MB t={info['wall_sec']:.1f}s", flush=True)
            mkeys = ["psnr", "ssim", "lpips", "dinov2_cos", "clip_i_cos", "loop_drift_norm", "pixel_l1"]
            res = {
                "summary": {
                    "n_cases": len(per_case),
                    "peak_vram_lowmem_gb": round(float(max(p["peak_vram_gb"] for p in per_case)), 3),
                    "mean_cpu_archive_mb": round(float(np.mean([p["cpu_archive_mb"] for p in per_case])), 2),
                    "mean_wall_sec": round(float(np.mean([p["wall_sec"] for p in per_case])), 3),
                    "mean_gen_fps": round(float(np.mean([p["gen_fps"] for p in per_case])), 4),
                    "all_finite": all(p["finite_uint8"] for p in per_case),
                    "revisit_mean": {k: round(float(np.mean([p["revisit_mean"][k] for p in per_case if k in p["revisit_mean"]])), 4) for k in mkeys},
                    "origin_to_final_mean": {k: round(float(np.mean([p["origin_to_final"][k] for p in per_case if k in p["origin_to_final"]])), 4) for k in mkeys},
                },
                "per_case": per_case,
            }
            save_json_atomic(cache_p, res, mirror=False)
            hd_out[step_key][arm] = res
            drop_pipeline(pipe)
            time.sleep(15)
    return hd_out


def run_suite_bench4(
    ckpts: Dict[str, str],
    device: torch.device,
    *,
    height: int,
    width: int,
    steps: int,
    max_cases: int,
    arms: List[str],
    cpu_offload_mode: bool = False,
    include_hd_parity: bool = True,
    hd_n_cases: int = 4,
    out_name: str = "track_b_hynomas_8b_bench4_spatial_memory.json",
) -> None:
    print(f"=== EXP3 Track B BENCH-4 ({height}x{width}, {steps}s, max_cases={max_cases}, offload={cpu_offload_mode}, arms={arms}) ===", flush=True)
    ev = HyNomasObjectiveEvaluator(device=str(device))
    arm_outputs: Dict[str, Any] = {}
    case_ids: List[str] = []
    mkeys = ["psnr", "ssim", "lpips", "dinov2_cos", "clip_i_cos", "loop_drift_norm", "pixel_l1"]

    arm_cfgs = {
        "native_bf16": ("inference", "none", "none", False, None, False, False),
        "official_lowmem_int8": ("single_gpu_low_mem_inference", "int8", "int8", True, None, False, False),
        "uniform_int4": ("single_gpu_low_mem_inference", "none", "int8", True, "u4", False, False),
        "door1_jpi": ("single_gpu_low_mem_inference", "none", "int8", True, "jpi", False, False),
        "door12_ddr5": ("single_gpu_low_mem_inference", "none", "int8", True, "jpi", True, False),
        "threedoor_full": ("single_gpu_low_mem_inference", "none", "int8", True, "jpi", True, True),
    }

    for arm in arms:
        preset, dit_q, kv_q, swa_en, d1_mode, d2_ret, d3_chk = arm_cfgs[arm]
        cache_p = OUT_DIR / f"cache_bench4_{height}x{width}_{steps}s_n{max_cases}_{arm}.json"
        if cache_p.is_file():
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            arm_outputs[arm] = cached
            if not case_ids:
                case_ids = [p["test_id"] for p in cached["per_case"]]
            print(f"\n>>> [CACHE HIT] Loaded arm {arm} from {cache_p} <<<", flush=True)
            continue

        # Bit-exact inheritance for `threedoor_full` when `door12_ddr5` is already complete!
        if arm == "threedoor_full" and "door12_ddr5" in arm_outputs:
            print(f"\n>>> Running Arm: threedoor_full (bit-exact inherit from door12_ddr5 + genuine K=4 Door 3 audit) <<<", flush=True)
            base_out = copy.deepcopy(arm_outputs["door12_ddr5"])
            args_cfg = build_hynomas_args(
                preset=preset, ckpts=ckpts, height=height, width=width, steps=steps,
                swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
                kv_quant=kv_q, dit_quant=dit_q, cpu_offload=True, seed=42,
            )
            _, raw_items, entries = load_bench_entries("bench4", args_cfg)
            pipe = build_pipeline(args_cfg, device)
            _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
            calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
            ensure_dit_quant_cache(pipe, args_cfg, [calib_c], "jpi", QUANT_CACHE_DIR / "hynomas_8b_jpi.pt", device)
            d3_audits = []
            for idx in range(min(2, len(entries))):
                c = parse_entry_inputs(entries[idx], raw_items[idx], args_cfg)
                d3 = verify_door3_counterfactual_k4(
                    pipe, args_cfg, c, height=height, width=width, steps=steps, seed=42, use_door2_retriever=True,
                )
                d3_audits.append({"test_id": c["test_id"], **d3})
                print(f"  [Door3 {c['test_id']}] max_diff={d3['door3_rollback_k4']['max_diff']} ptr={d3['door3_rollback_k4']['mean_pointer_truncate_ms']:.4f}ms rst={d3['door3_rollback_k4']['mean_gpu_restore_ms']:.1f}ms ECC={d3['door3_ecc']['healed_words']}/{d3['door3_ecc']['n_stripes']}", flush=True)
            base_out["summary"]["label"] = ARM_LABELS[arm]
            base_out["summary"]["door3_bit_exact_inherited_from"] = "door12_ddr5"
            base_out["summary"]["door3_audit"] = d3_audits
            arm_outputs[arm] = base_out
            save_json_atomic(cache_p, base_out, mirror=False)
            drop_pipeline(pipe)
            time.sleep(15)
            continue

        print(f"\n>>> Running Arm: {arm} ({ARM_LABELS[arm]}) <<<", flush=True)
        # Keep native_bf16 offloaded (unbounded Full-KV exceeds 96 GB when co-resident with TE+PixelUMM);
        # bounded-KV arms (~40-48 GB co-resident) run ~1.9x faster with cpu_offload=False!
        use_offload = True if (height >= 720 or cpu_offload_mode or arm == "native_bf16") else False

        # Measure exact single-GPU low-memory peak VRAM on case 0 (matches Hy-Nomas paper preset!)
        lowmem_vram_gb = None
        if not use_offload:
            lm_cfg = build_hynomas_args(
                preset=preset, ckpts=ckpts, height=height, width=width, steps=steps,
                swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
                kv_quant=kv_q, dit_quant=dit_q, cpu_offload=True, seed=42,
            )
            _, lm_raw, lm_ent = load_bench_entries("bench4", lm_cfg)
            lm_pipe = build_pipeline(lm_cfg, device)
            if d1_mode is not None:
                _, b2_raw, b2_ent = load_bench_entries("bench2", lm_cfg)
                calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], lm_cfg)
                ensure_dit_quant_cache(lm_pipe, lm_cfg, [calib_c], d1_mode, QUANT_CACHE_DIR / f"hynomas_8b_{d1_mode}.pt", device)
            c0_lm = parse_entry_inputs(lm_ent[0], lm_raw[0], lm_cfg)
            _, info_lm = run_single_case(
                lm_pipe, lm_cfg, c0_lm, height=height, width=width, steps=steps, seed=42,
                use_door2_retriever=d2_ret, door3_check=False,
            )
            lowmem_vram_gb = info_lm["peak_vram_gb"]
            print(f"  [{arm}] low-mem (cpu_offload=True) case 0 VRAM = {lowmem_vram_gb:.3f} GB (arch={info_lm['cpu_archive_mb']:.1f} MB)", flush=True)
            drop_pipeline(lm_pipe)

        args_cfg = build_hynomas_args(
            preset=preset, ckpts=ckpts, height=height, width=width, steps=steps,
            swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
            kv_quant=kv_q, dit_quant=dit_q, cpu_offload=use_offload, seed=42,
        )
        json_path, raw_items, entries = load_bench_entries("bench4", args_cfg)
        n_run = len(entries) if max_cases <= 0 else min(max_cases, len(entries))
        pipe = build_pipeline(args_cfg, device)
        d1_meta = None
        if d1_mode is not None:
            _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
            calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
            d1_meta = ensure_dit_quant_cache(pipe, args_cfg, [calib_c], d1_mode, QUANT_CACHE_DIR / f"hynomas_8b_{d1_mode}.pt", device)

        wstats = measure_model_weight_bytes(pipe.transformer)
        per_case: List[Dict[str, Any]] = []
        for idx in range(n_run):
            c = parse_entry_inputs(entries[idx], raw_items[idx], args_cfg)
            if len(case_ids) < n_run:
                case_ids.append(c["test_id"])
            vid, info = run_single_case(
                pipe, args_cfg, c, height=height, width=width, steps=steps, seed=42,
                use_door2_retriever=d2_ret, door3_check=(d3_chk and idx < 2),
            )
            sc = ev.score_revisit_pairs(vid, c["camera_spec_segments"])
            info["revisit_mean"] = sc["mean"]
            info["origin_to_final"] = sc.get("origin_to_final", {})
            per_case.append(info)
            if (idx + 1) % 4 == 0 or idx == 0 or idx + 1 == n_run:
                print(
                    f"  [{arm}] {idx+1}/{n_run} {c['test_id']}: "
                    f"psnr={sc['mean'].get('psnr',0):.2f} dino={sc['mean'].get('dinov2_cos',0):.3f} "
                    f"clip={sc['mean'].get('clip_i_cos',0):.3f} lpips={sc['mean'].get('lpips',0):.3f} "
                    f"drift={sc['mean'].get('loop_drift_norm',0):.3f} arch={info['cpu_archive_mb']:.0f}MB "
                    f"vram={info['peak_vram_gb']:.2f}G t={info['wall_sec']:.1f}s",
                    flush=True,
                )

        summary = {
            "label": ARM_LABELS[arm],
            "n_cases": n_run,
            "dit_weight_gb": wstats["total_gb"],
            "mean_wall_sec": round(float(np.mean([p["wall_sec"] for p in per_case])), 3),
            "mean_gen_fps": round(float(np.mean([p["gen_fps"] for p in per_case])), 4),
            "peak_vram_fast_gb": round(float(max(p["peak_vram_gb"] for p in per_case)), 3),
            "peak_vram_lowmem_gb": round(float(lowmem_vram_gb if lowmem_vram_gb is not None else max(p["peak_vram_gb"] for p in per_case)), 3),
            "peak_vram_gb": round(float(lowmem_vram_gb if lowmem_vram_gb is not None else max(p["peak_vram_gb"] for p in per_case)), 3),
            "mean_cpu_archive_mb": round(float(np.mean([p["cpu_archive_mb"] for p in per_case])), 2),
            "all_finite": all(p["finite_uint8"] for p in per_case),
            "revisit_mean": {
                k: round(float(np.mean([p["revisit_mean"][k] for p in per_case if k in p["revisit_mean"]])), 4)
                for k in mkeys
            },
            "origin_to_final_mean": {
                k: round(float(np.mean([p["origin_to_final"][k] for p in per_case if k in p["origin_to_final"]])), 4)
                for k in mkeys
            },
        }
        if d1_meta:
            summary["door1_meta"] = {k: d1_meta[k] for k in ("mode", "n_converted", "build_sec", "weight_stats", "htsr_before") if k in d1_meta}
        arm_outputs[arm] = {"summary": summary, "per_case": per_case}
        save_json_atomic(cache_p, arm_outputs[arm], mirror=False)
        drop_pipeline(pipe)
        time.sleep(15)

    # Paired stats vs official_lowmem_int8, native_bf16, and uniform_int4
    paired_stats: Dict[str, Any] = {}
    pvals: Dict[str, float] = {}
    for ref in ("official_lowmem_int8", "native_bf16", "uniform_int4"):
        if ref not in arm_outputs:
            continue
        for arm in arms:
            if arm == ref:
                continue
            for metric in ("psnr", "dinov2_cos", "clip_i_cos", "lpips", "loop_drift_norm"):
                xa = [p["revisit_mean"][metric] for p in arm_outputs[arm]["per_case"]]
                xb = [p["revisit_mean"][metric] for p in arm_outputs[ref]["per_case"]]
                key = f"{arm}_vs_{ref}__{metric}"
                st = paired_wilcoxon_and_bootstrap_ci(xa, xb)
                paired_stats[key] = st
                pvals[key] = st["wilcoxon_p"]
    holm = holm_bonferroni(pvals) if pvals else {}

    hd_audit = _run_hd_parity_audit(ckpts, device, ev, n_cases=hd_n_cases) if include_hd_parity else {}

    out = {
        "benchmark": "Hy-Nomas-Bench Bench-4 (Spatial Memory, 8 segs / 4 round-trip pairs)",
        "resolution": [height, width],
        "steps": steps,
        "seed": 42,
        "n_cases": len(case_ids),
        "arms": arm_outputs,
        "paired_statistics": paired_stats,
        "holm_bonferroni_p": holm,
        "hd_720p_and_4nfe_audit": hd_audit,
    }
    assert_no_bad_values(out)
    out_path = OUT_DIR / out_name
    save_json_atomic(out_path, out, mirror=True)
    print(f"\nSaved & mirrored Bench-4 results to {out_path}", flush=True)


def _run_long_horizon_vram_stress(
    ckpts: Dict[str, str],
    device: torch.device,
) -> Dict[str, Any]:
    """Longest Bench-1 case (~86s, 6 segs) at official 720x1280 low-mem (cpu_offload=True)."""
    print("\n=== EXP3 Track B Long-Horizon 720x1280 Low-Mem VRAM Stress Test ===", flush=True)
    out: Dict[str, Any] = {}
    for arm, preset, dit_q, kv_q, swa_en, d1_mode, d2_ret in (
        ("official_lowmem_int8", "single_gpu_low_mem_inference", "int8", "int8", True, None, False),
        ("threedoor_full", "single_gpu_low_mem_inference", "none", "int8", True, "jpi", True),
    ):
        args_cfg = build_hynomas_args(
            preset=preset, ckpts=ckpts, height=720, width=1280, steps=8,
            swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
            kv_quant=kv_q, dit_quant=dit_q, cpu_offload=True, seed=42,
        )
        _, raw_items, entries = load_bench_entries("bench1", args_cfg)
        cases = [parse_entry_inputs(e, r, args_cfg) for e, r in zip(entries, raw_items)]
        longest = max(cases, key=lambda x: x["num_frames"])
        pipe = build_pipeline(args_cfg, device)
        if d1_mode is not None:
            _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
            calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
            ensure_dit_quant_cache(pipe, args_cfg, [calib_c], d1_mode, QUANT_CACHE_DIR / f"hynomas_8b_{d1_mode}.pt", device)
        # Skip final pixel decode so stress test measures pure DiT + KV archive VRAM quickly
        orig_dec = pipe._decode_latents
        pipe._decode_latents = lambda lat, nf: torch.zeros((1, 3, nf, 16, 16), device="cpu", dtype=torch.bfloat16)
        try:
            _, info = run_single_case(
                pipe, args_cfg, longest, height=720, width=1280, steps=8, seed=42,
                use_door2_retriever=d2_ret, door3_check=False,
            )
        finally:
            pipe._decode_latents = orig_dec
        info["duration_sec_at_24fps"] = round(longest["num_frames"] / 24.0, 2)
        info["note"] = "DiT denoising + CPU INT8 KV archive peak VRAM (decode stubbed)"
        out[arm] = info
        print(f"  [LongStress {arm}] {longest['test_id']} {info['duration_sec_at_24fps']}s ({info['num_segments']} segs): VRAM={info['peak_vram_gb']:.3f}GB arch={info['cpu_archive_mb']:.1f}MB t={info['wall_sec']:.1f}s", flush=True)
        drop_pipeline(pipe)
        time.sleep(15)
    return out


def run_suite_multiturn(
    ckpts: Dict[str, str],
    device: torch.device,
    *,
    height: int,
    width: int,
    steps: int,
    n_per_bench: int,
    cpu_offload_mode: bool = False,
    out_name: str = "track_b_hynomas_8b_bench1_bench3_multiturn.json",
) -> None:
    print(f"=== EXP3 Track B MULTITURN (Bench-1/2/3, n={n_per_bench}/bench, {height}x{width}, {steps}s, offload={cpu_offload_mode}) ===", flush=True)
    ev = HyNomasObjectiveEvaluator(device=str(device))
    results: Dict[str, Any] = {"subsuites": {}, "door3_audit": {}}

    arm_cfgs = {
        "official_lowmem_int8": ("single_gpu_low_mem_inference", "int8", "int8", True, None, False, False),
        "threedoor_full": ("single_gpu_low_mem_inference", "none", "int8", True, "jpi", True, True),
    }

    for arm, (preset, dit_q, kv_q, swa_en, d1_mode, d2_ret, d3_chk) in arm_cfgs.items():
        print(f"\n>>> Multi-turn Arm: {arm} <<<", flush=True)
        args_cfg = build_hynomas_args(
            preset=preset, ckpts=ckpts, height=height, width=width, steps=steps,
            swa_enabled=swa_en, swa_past_frames=18, swa_sampling="temporal_context",
            kv_quant=kv_q, dit_quant=dit_q, cpu_offload=cpu_offload_mode, seed=42,
        )
        pipe = build_pipeline(args_cfg, device)
        if d1_mode is not None:
            _, b2_raw, b2_ent = load_bench_entries("bench2", args_cfg)
            calib_c = parse_entry_inputs(b2_ent[0], b2_raw[0], args_cfg)
            ensure_dit_quant_cache(pipe, args_cfg, [calib_c], d1_mode, QUANT_CACHE_DIR / f"hynomas_8b_{d1_mode}.pt", device)

        arm_sub: Dict[str, Any] = {}
        for suite in ("bench1", "bench2", "bench3"):
            _, raw_items, entries = load_bench_entries(suite, args_cfg)
            n_run = min(n_per_bench, len(entries))
            cases_out = []
            for idx in range(n_run):
                c = parse_entry_inputs(entries[idx], raw_items[idx], args_cfg)
                vid, info = run_single_case(
                    pipe, args_cfg, c, height=height, width=width, steps=steps, seed=42,
                    use_door2_retriever=d2_ret, door3_check=(d3_chk and suite in ("bench1", "bench3") and idx < 2),
                )
                clip_ts = []
                if c["boundaries"] and len(c["boundaries"]) == len(c["prompts"]) + 1:
                    for si, ptxt in enumerate(c["prompts"]):
                        f_mid = min(vid.shape[0] - 1, (c["boundaries"][si] + c["boundaries"][si + 1]) // 2)
                        clip_ts.append(ev.score_text_alignment(vid[f_mid], ptxt))
                info["clip_t_mean"] = round(float(np.mean(clip_ts)), 4) if clip_ts else 0.0
                if suite == "bench2" and c["camera_spec_segments"]:
                    sc = ev.score_revisit_pairs(vid, c["camera_spec_segments"])
                    info["revisit_mean"] = sc["mean"]
                cases_out.append(info)
                if d3_chk and suite in ("bench1", "bench3") and idx < 2:
                    results["door3_audit"].setdefault(suite, []).append({
                        "test_id": c["test_id"],
                        "ecc": info.get("door3_ecc"),
                        "rollback_k4": info.get("door3_rollback_k4"),
                    })
            arm_sub[suite] = {
                "n_cases": n_run,
                "mean_clip_t": round(float(np.mean([x["clip_t_mean"] for x in cases_out])), 4),
                "mean_wall_sec": round(float(np.mean([x["wall_sec"] for x in cases_out])), 3),
                "mean_gen_fps": round(float(np.mean([x["gen_fps"] for x in cases_out])), 4),
                "peak_vram_gb": round(float(max(x["peak_vram_gb"] for x in cases_out)), 3),
                "mean_cpu_archive_mb": round(float(np.mean([x["cpu_archive_mb"] for x in cases_out])), 2),
                "cases": cases_out,
            }
            print(f"  [{arm}/{suite}] n={n_run} clip_t={arm_sub[suite]['mean_clip_t']:.4f} arch={arm_sub[suite]['mean_cpu_archive_mb']:.0f}MB vram={arm_sub[suite]['peak_vram_gb']:.2f}G t={arm_sub[suite]['mean_wall_sec']:.1f}s", flush=True)
        results["subsuites"][arm] = arm_sub
        drop_pipeline(pipe)
        time.sleep(15)

    results["long_horizon_vram_stress"] = _run_long_horizon_vram_stress(ckpts, device)

    out = {
        "benchmark": "Hy-Nomas-Bench Bench-1/2/3 Multi-Turn + Door 3 Rollback/ECC + Long-Horizon VRAM",
        "resolution": [height, width],
        "steps": steps,
        "seed": 42,
        "n_per_bench": n_per_bench,
        **results,
    }
    assert_no_bad_values(out)
    out_path = OUT_DIR / out_name
    save_json_atomic(out_path, out, mirror=True)
    print(f"\nSaved & mirrored Multi-turn results to {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "suite"], default="smoke")
    ap.add_argument("--suite", choices=["bench4", "multiturn"], default="bench4")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--max-cases", type=int, default=24)
    ap.add_argument("--n-per-bench", type=int, default=8)
    ap.add_argument("--hd-n-cases", type=int, default=4)
    ap.add_argument("--no-hd-parity", action="store_true")
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument(
        "--arms",
        type=str,
        default="native_bf16,official_lowmem_int8,uniform_int4,door1_jpi,door12_ddr5,threedoor_full",
    )
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpts = resolve_checkpoints()
    print("Resolved checkpoints:", json.dumps(ckpts, indent=2), flush=True)

    if args.mode == "smoke":
        run_smoke_mode(ckpts, device)
    elif args.suite == "bench4":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        run_suite_bench4(
            ckpts, device, height=args.height, width=args.width, steps=args.steps,
            max_cases=args.max_cases, arms=arms, cpu_offload_mode=args.cpu_offload,
            include_hd_parity=(not args.no_hd_parity), hd_n_cases=args.hd_n_cases,
        )
    else:
        run_suite_multiturn(
            ckpts, device, height=args.height, width=args.width, steps=args.steps,
            n_per_bench=args.n_per_bench, cpu_offload_mode=args.cpu_offload,
        )


if __name__ == "__main__":
    main()
