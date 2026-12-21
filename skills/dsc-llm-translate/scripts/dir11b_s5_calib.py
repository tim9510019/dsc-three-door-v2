#!/usr/bin/env python3
"""Direction 11b: Zero-Leakage Motion-Derivative Calibration & S5 Model Builder.

Strictly uses 64 DISJOINT UNLABELED TempCompass MP4s (verified `stem not in subset_tempcompass_250.json`).
Measures BOTH standard activation RMS and temporal motion-derivative RMS (`x[t+1] - x[t]` across
adjacent V-JEPA tubelets!) on every Qwen3-8B linear input site (`qkv`, `o`, `gate_up`, `down`),
selects top `K_hot` channels for BF16 `W_+`, and runs fast AWQ scale grid search minimizing
calibrated output MSE.

Caches calibration stats to `results/dir11b_fused_dual_c3/s5_calib_stats.pt` (gitignored by `*.pt`).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fused_dual_sector_kernel import (  # noqa: E402
    FusedDualSectorLinearSM120,
    FusedFP8LinearSM120,
    fuse_s5_qwen3_projections,
    install_fused_eager_hooks,
    pack_int4_asym_split_half,
    unpack_int4_asym_split_half,
)
from jepa_video_loader import (  # noqa: E402
    DEFAULT_BENCH_DIR,
    DEFAULT_OUT_DIR as DIR11_OUT_DIR,
    VIS_TOKEN,
    build_generation_prompt,
    encode_evidence,
    load_video_pyav,
)
from jepa_weight_split_ops import EmbeddingU8  # noqa: E402

DIR11B_OUT_DIR = REPO_ROOT / "results" / "dir11b_fused_dual_c3"
CALIB_CACHE_PATH = DIR11B_OUT_DIR / "s5_calib_stats.pt"


def get_disjoint_unlabeled_clips(n_clips: int = 64, seed: int = 42) -> List[Path]:
    """Select `n_clips` TempCompass MP4s strictly disjoint from `subset_tempcompass_250.json`."""
    sub250 = json.loads((DIR11_OUT_DIR / "subset_tempcompass_250.json").read_text(encoding="utf-8"))
    used_ids = {str(r["video_id"]) for r in sub250}
    all_mp4s = sorted((DEFAULT_BENCH_DIR / "tempcompass" / "videos").rglob("*.mp4"))
    disjoint = [p for p in all_mp4s if p.stem not in used_ids]
    assert len(disjoint) >= n_clips, f"Need {n_clips} disjoint MP4s, found {len(disjoint)}"
    rng = random.Random(seed)
    chosen = rng.sample(disjoint, n_clips)
    # Double-check zero overlap with benchmark videos
    assert all(p.stem not in used_ids for p in chosen)
    return sorted(chosen)


@torch.no_grad()
def collect_s5_calib_stats(
    model: nn.Module,
    tok,
    n_clips: int = 64,
    cache_path: Path = CALIB_CACHE_PATH,
    force: bool = False,
) -> Dict[str, Any]:
    """Stream 64 disjoint unlabeled clips through W0 and record per-site `act_rms`, `motion_rms`,
    and a compact random sample of `512` input vectors per site for fast AWQ scale MSE search.
    """
    if cache_path.exists() and not force:
        d = torch.load(cache_path, weights_only=False)
        print(f"[Calib] Loaded cached stats from {cache_path} ({d['n_clips']} disjoint clips)", flush=True)
        return d

    clips = get_disjoint_unlabeled_clips(n_clips=n_clips, seed=42)
    dev = next(model.parameters()).device
    layers = model.language_model.model.layers
    n_layers = len(layers)

    # Identify visual token slice inside prompt `VIS_TOKEN\nDescribe the motion.`
    gp0 = build_generation_prompt(tok, f"{VIS_TOKEN}\nDescribe the motion and direction in this video.", 1024)
    vis_idx = [i for i, m in enumerate(gp0["vis_mask"]) if m == 1]
    v_start, v_end = vis_idx[0], vis_idx[-1] + 1
    assert v_end - v_start == 1024
    ids_t = torch.tensor([gp0["input_ids"]], device=dev)
    vis_t = torch.tensor([gp0["vis_mask"]], device=dev, dtype=torch.bool)

    site_names = ["qkv", "o", "gu", "down"]
    act_sq: Dict[Tuple[int, str], torch.Tensor] = {}
    mot_sq: Dict[Tuple[int, str], torch.Tensor] = {}
    cnt_a: Dict[Tuple[int, str], int] = {}
    cnt_m: Dict[Tuple[int, str], int] = {}
    samples: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    rng_g = torch.Generator(device="cpu").manual_seed(202612)

    def _record(li: int, site: str, x: torch.Tensor) -> None:
        xf = x[0].detach().float()  # [S, K]
        k_dim = int(xf.shape[-1])
        key = (li, site)
        if key not in act_sq:
            act_sq[key] = torch.zeros((k_dim,), device=dev, dtype=torch.float64)
            mot_sq[key] = torch.zeros((k_dim,), device=dev, dtype=torch.float64)
            cnt_a[key] = 0
            cnt_m[key] = 0
            samples[key] = []
        act_sq[key] += (xf.pow(2).sum(dim=0)).to(torch.float64)
        cnt_a[key] += int(xf.shape[0])
        # Temporal motion derivative across the 16 tubelets (16 x 64 spatial cells)
        if xf.shape[0] >= v_end:
            xv = xf[v_start:v_end].view(16, 64, k_dim)
            dx = xv[1:] - xv[:-1]  # [15, 64, K]
            mot_sq[key] += (dx.pow(2).sum(dim=(0, 1))).to(torch.float64)
            cnt_m[key] += 15 * 64
        # Keep 8 random visual tokens per clip -> 64*8 = 512 calibrated tokens per site!
        idx_s = torch.randint(v_start, min(v_end, int(xf.shape[0])), (8,), generator=rng_g)
        samples[key].append(xf[idx_s.to(dev)].to(torch.bfloat16).cpu())

    handles: List[Any] = []
    for li, layer in enumerate(layers):
        handles.append(layer.self_attn.q_proj.register_forward_pre_hook(lambda m, inp, _li=li: _record(_li, "qkv", inp[0])))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, _li=li: _record(_li, "o", inp[0])))
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, _li=li: _record(_li, "gu", inp[0])))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, inp, _li=li: _record(_li, "down", inp[0])))

    print(f"[Calib] Streaming {len(clips)} disjoint unlabeled TempCompass clips through W0...", flush=True)
    t0 = time.perf_counter()
    for ci, vp in enumerate(clips):
        fr, ts = load_video_pyav(str(vp), num_frames=32, size=384)
        ev = encode_evidence(model, fr, ts)
        emb = model.language_model.get_input_embeddings()(ids_t)
        emb = emb.masked_scatter(vis_t.unsqueeze(-1), ev.to(device=dev, dtype=emb.dtype))
        _ = model.language_model.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids_t), use_cache=False)
        if (ci + 1) % 16 == 0 or (ci + 1) == len(clips):
            print(f"  calib {ci+1}/{len(clips)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()

    stats: Dict[str, Any] = {
        "n_clips": len(clips),
        "clip_stems": [p.stem for p in clips],
        "sites": {},
    }
    for li in range(n_layers):
        for site in site_names:
            key = (li, site)
            ar = (act_sq[key] / max(1, cnt_a[key])).sqrt().float().cpu()
            mr = (mot_sq[key] / max(1, cnt_m[key])).sqrt().float().cpu()
            xs = torch.cat(samples[key], dim=0).contiguous()  # [512, K] bf16 CPU
            stats["sites"][f"{li}:{site}"] = {
                "act_rms": ar,
                "motion_rms": mr,
                "x_samples": xs,
            }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, cache_path)
    print(f"[Calib] Saved {cache_path} ({time.perf_counter()-t0:.1f}s total)", flush=True)
    return stats


@torch.no_grad()
def _search_awq_inv_s(
    w_cat: torch.Tensor,
    act_rms: torch.Tensor,
    x_calib: torch.Tensor,
    hot_idx: torch.Tensor,
    alphas: Sequence[float] = (0.0, 0.25, 0.40, 0.55),
) -> torch.Tensor:
    """Fast GPU grid search for smooth AWQ `inv_s` minimizing calibrated output MSE `||(W - W_hat) X^T||_F`."""
    dev = w_cat.device
    K = int(w_cat.shape[1])
    ar = act_rms.to(dev, dtype=torch.float32).clamp_min(1e-6)
    xf = x_calib.to(dev, dtype=torch.float32)  # [S, K]
    # Subsample rows of large fused matrices (e.g. gate+up 24576) for ultra-fast <0.1s search
    n_rows = int(w_cat.shape[0])
    if n_rows > 4096:
        step = max(1, n_rows // 2048)
        w_sub = w_cat[::step].detach().float()
    else:
        w_sub = w_cat.detach().float()
    y_ref = xf @ w_sub.T  # [S, N_sub]
    hi_l = hot_idx.to(dev, dtype=torch.int64)

    best_err = float("inf")
    best_s = torch.ones((K,), device=dev, dtype=torch.float32)
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones((K,), device=dev, dtype=torch.float32)
        else:
            s = ar.pow(alpha)
            s = s / s.mean().clamp_min(1e-6)
            s = s.clamp(0.15, 6.0)
        ws = w_sub * s.view(1, K)
        if hi_l.numel() > 0:
            w_cold = ws.clone()
            w_cold.index_fill_(1, hi_l, 0.0)
            qw, sc, bi = pack_int4_asym_split_half(w_cold, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
            w_hat.index_copy_(1, hi_l, ws.index_select(1, hi_l))
        else:
            qw, sc, bi = pack_int4_asym_split_half(ws, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
        x_sc = xf / s.view(1, K)
        y_hat = x_sc @ w_hat.T
        err = float((y_hat - y_ref).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_s = s
    return (1.0 / best_s).to(torch.bfloat16).contiguous()


@torch.no_grad()
def convert_model_to_s5(
    model: nn.Module,
    calib_stats: Dict[str, Any],
    mode: str = "motion",  # "static" | "motion"
    k_hot_4096: int = 64,
    k_hot_12288: int = 128,
    convert_vision_fp8: bool = True,
    convert_head_emb: bool = True,
    fuse_qwen_proj: bool = True,
    awq_alphas: Sequence[float] = (0.0, 0.25, 0.40, 0.55),
) -> Dict[str, Any]:
    """Convert W0 Llama-V-JEPA-LM-Qwen3-8B in-place into S5 (FP8 Vision/Head + Dual-Sector Qwen3-8B).

    Keeps tiny Spectral Bridge (13.2M, ~26 MB) in native FP32/BF16!
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device

    def _set_sub(root: nn.Module, dotted: str, new_m: nn.Module) -> None:
        parts = dotted.split(".")
        p = root
        for x in parts[:-1]:
            p = getattr(p, x)
        setattr(p, parts[-1], new_m)

    # 1. Convert V-JEPA 2.1 ViT-g (160 linears) -> FusedFP8LinearSM120 (~0.95 GB!)
    n_ve_fp8 = 0
    if convert_vision_fp8:
        ve_targets = [
            (nm, m) for nm, m in model.vision_encoder.named_modules()
            if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 128
        ]
        for nm, lin in ve_targets:
            _set_sub(model.vision_encoder, nm, FusedFP8LinearSM120(lin).to(dev))
            n_ve_fp8 += 1

    # 2. Convert Qwen3-8B (36L, 252 linears) -> FusedDualSectorLinearSM120
    layers = model.language_model.model.layers
    n_lm_ds = 0
    for li, layer in enumerate(layers):
        attn = layer.self_attn
        mlp = layer.mlp
        site_groups = [
            ("qkv", [attn.q_proj, attn.k_proj, attn.v_proj], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], k_hot_4096),
            ("o", [attn.o_proj], ["self_attn.o_proj"], k_hot_4096),
            ("gu", [mlp.gate_proj, mlp.up_proj], ["mlp.gate_proj", "mlp.up_proj"], k_hot_12288 if mlp.gate_proj.in_features == 12288 else k_hot_4096),
            ("down", [mlp.down_proj], ["mlp.down_proj"], k_hot_12288),
        ]
        for s_name, mods, attr_paths, k_hot in site_groups:
            sd = calib_stats["sites"][f"{li}:{s_name}"]
            ar = sd["act_rms"].to(dev, dtype=torch.float32)
            mr = sd["motion_rms"].to(dev, dtype=torch.float32)
            xc = sd["x_samples"]
            w_cat = torch.cat([m.weight.detach() for m in mods], dim=0)
            w_col_norm = w_cat.float().norm(dim=0)
            if mode == "static":
                sens = ar * w_col_norm
            elif mode == "motion":
                # Balance overall activation energy + temporal tubelet motion-derivative sensitivity!
                sens = (0.5 * ar + 0.5 * mr) * w_col_norm
            else:
                raise ValueError(mode)
            k_h = min(int(k_hot), int(w_cat.shape[1]) // 4)
            if k_h > 0:
                _, top_idx = torch.topk(sens, k=k_h, largest=True, sorted=True)
                hot_idx = top_idx.sort().values.to(torch.int32).contiguous()
            else:
                hot_idx = torch.empty((0,), device=dev, dtype=torch.int32)
            inv_s = _search_awq_inv_s(w_cat, ar, xc, hot_idx, alphas=awq_alphas) if len(awq_alphas) > 1 or awq_alphas[0] != 0.0 else None

            for m_orig, ap in zip(mods, attr_paths):
                ds_mod = FusedDualSectorLinearSM120.from_linear(m_orig, hot_idx=hot_idx, inv_s=inv_s, group_size=64).to(dev)
                _set_sub(layer, ap, ds_mod)
                n_lm_ds += 1

    # 3. Convert lm_head -> FusedFP8LinearSM120 (~0.58 GB) & embed_tokens -> EmbeddingU8 (~0.58 GB)
    n_head_emb = 0
    if convert_head_emb:
        if isinstance(model.language_model.lm_head, nn.Linear):
            model.language_model.lm_head = FusedFP8LinearSM120(model.language_model.lm_head).to(dev)
            n_head_emb += 1
        if isinstance(model.language_model.model.embed_tokens, nn.Embedding):
            model.language_model.model.embed_tokens = EmbeddingU8(model.language_model.model.embed_tokens).to(dev)
            n_head_emb += 1

    # 4. Fuse QKV and GateUp -> 7 -> 4 launches/layer!
    n_fused = 0
    if fuse_qwen_proj:
        n_fused = fuse_s5_qwen3_projections(model)
        install_fused_eager_hooks(model)

    torch.cuda.empty_cache()

    # Exact deduplicated weight byte count (skip _FusedSliceView double count!)
    seen_mods = set()
    conv_bytes = 0
    hot_bytes = 0
    cold_bytes = 0
    for m in model.modules():
        if id(m) in seen_mods:
            continue
        if isinstance(m, (FusedFP8LinearSM120, FusedDualSectorLinearSM120, EmbeddingU8)):
            seen_mods.add(id(m))
            conv_bytes += m.nbytes_weight()
            if isinstance(m, FusedDualSectorLinearSM120):
                hot_bytes += m.nbytes_hot()
                cold_bytes += m.nbytes_cold()
    other_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes = 0
    if hasattr(model, "bridge") and hasattr(model.bridge, "spectral"):
        buf_bytes = sum(b.numel() * b.element_size() for b in model.bridge.spectral.buffers())

    return {
        "mode": mode,
        "k_hot_4096": int(k_hot_4096),
        "k_hot_12288": int(k_hot_12288),
        "n_ve_fp8": n_ve_fp8,
        "n_lm_ds": n_lm_ds,
        "n_head_emb": n_head_emb,
        "n_fused_proj": n_fused,
        "build_s": round(time.perf_counter() - t0, 1),
        "converted_gb": round(conv_bytes / (1024**3), 3),
        "qwen_hot_gb": round(hot_bytes / (1024**3), 3),
        "qwen_cold_gb": round(cold_bytes / (1024**3), 3),
        "other_gb": round((other_bytes + buf_bytes) / (1024**3), 3),
        "total_weight_gb": round((conv_bytes + other_bytes + buf_bytes) / (1024**3), 3),
    }
