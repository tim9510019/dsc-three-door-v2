#!/usr/bin/env python3
"""Direction 11: Exact Pure-PyAV Video Loader, Benchmark Subset Builder & Inference Helpers
for `kkt94/Llama-V-JEPA-LM-Qwen3-8B` (zero dependency on `decord` / zero `.venv` pollution).

Matches `processing_jepa_llm.py` numerically:
  - 32 frames sampled at slot centers t_i = t0 + (i + 0.5) * (t1 - t0) / 32
  - Short side resized to 384 (bicubic, antialias=True) only if min(H, W) != 384
  - Center-cropped to 384x384, ImageNet normalized
  - Returns (video [3, T, 384, 384] float32, frame_times [T] float32 seconds)
"""
from __future__ import annotations

import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIS_TOKEN = "<|jepa_evidence|>"
IGNORE_ID = -100
LETTERS = "ABCDEFGHIJ"
MC_SUFFIX = "Answer with the option's letter from the given choices directly."

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_REPO = "kkt94/Llama-V-JEPA-LM-Qwen3-8B"
DEFAULT_MODEL_DIR = REPO_ROOT / "data" / "Llama-V-JEPA-LM-Qwen3-8B"
DEFAULT_BENCH_DIR = REPO_ROOT / "data" / "dir11_benchmarks"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "dir11_jepa8b_weight_split"


def sample_times(duration: float, num_frames: int) -> np.ndarray:
    """`num_frames` distinct times at slot centers of [0, duration]."""
    return (np.arange(num_frames, dtype=np.float64) + 0.5) * float(duration) / float(num_frames)


def preprocess_frames(frames: torch.Tensor, size: int = 384) -> torch.Tensor:
    """frames [3, T, H, W] in [0, 1] -> short side `size` bicubic+antialias, center crop, ImageNet norm."""
    h, w = int(frames.shape[-2]), int(frames.shape[-1])
    if min(h, w) != size:
        s = float(size) / float(min(h, w))
        new_h, new_w = int(round(h * s)), int(round(w * s))
        frames = (
            F.interpolate(
                frames.transpose(0, 1),
                size=(new_h, new_w),
                mode="bicubic",
                antialias=True,
                align_corners=False,
            )
            .clamp(0.0, 1.0)
            .transpose(0, 1)
        )
        h, w = int(frames.shape[-2]), int(frames.shape[-1])
    x = int(min(max(round(0.5 * w - size / 2.0), 0), w - size))
    y = int(min(max(round(0.5 * h - size / 2.0), 0), h - size))
    frames = frames[:, :, y : y + size, x : x + size]
    mean = torch.tensor(IMAGENET_MEAN, dtype=frames.dtype).view(3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=frames.dtype).view(3, 1, 1, 1)
    return (frames - mean) / std


def _video_meta_pyav(container: av.container.InputContainer) -> Tuple[float, float]:
    """Return (fps, duration_sec) from PyAV container."""
    stream = container.streams.video[0]
    fps = 0.0
    if stream.average_rate is not None and float(stream.average_rate) > 0:
        fps = float(stream.average_rate)
    elif stream.base_rate is not None and float(stream.base_rate) > 0:
        fps = float(stream.base_rate)
    if fps <= 0.0:
        fps = 24.0
    dur = 0.0
    if stream.duration is not None and stream.time_base is not None:
        dur = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        dur = float(container.duration) / float(av.time_base)
    elif stream.frames and stream.frames > 0:
        dur = float(stream.frames) / fps
    return fps, max(dur, 1e-3)


def load_video_pyav(
    path: str | Path,
    num_frames: int = 32,
    size: int = 384,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyAV exact slot-center video loader matching `processing_jepa_llm.py`.

    Returns:
      video: float32 [3, num_frames, size, size] ImageNet-normalized
      frame_times: float32 [num_frames] timestamps in seconds
    """
    p = str(path)
    with av.open(p) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps, dur = _video_meta_pyav(container)
        t0 = max(0.0, float(start_sec or 0.0))
        t1 = min(dur, float(end_sec)) if end_sec is not None else dur
        if t1 <= t0 + 1e-4:
            t0, t1 = 0.0, dur
        target_times = t0 + sample_times(max(t1 - t0, 1e-3), num_frames)

        # Decode only frames inside [t0, t1] for short clips, or seek-per-slot for long videos (> 45 s)
        picked_rgb: List[np.ndarray] = []
        picked_ts: List[float] = []
        span_dur = max(t1 - t0, 1e-3)

        if span_dur <= 45.0 and dur <= 90.0:
            all_frames: List[Tuple[float, np.ndarray]] = []
            if t0 > 1.0:
                seek_pts = int(max(0.0, t0 - 0.5) / float(stream.time_base))
                try:
                    container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                except Exception:
                    pass
            for frame in container.decode(stream):
                ts = float(frame.pts * stream.time_base) if (frame.pts is not None and stream.time_base is not None) else (len(all_frames) / fps)
                if ts < t0 - 1.0:
                    continue
                if ts > t1 + 0.5:
                    break
                all_frames.append((ts, frame.to_ndarray(format="rgb24")))
            if not all_frames:
                container.seek(0)
                for frame in container.decode(stream):
                    ts = float(frame.pts * stream.time_base) if (frame.pts is not None and stream.time_base is not None) else (len(all_frames) / fps)
                    all_frames.append((ts, frame.to_ndarray(format="rgb24")))
                    if len(all_frames) >= 1 and ts > t1 + 1.0:
                        break
            if not all_frames:
                raise RuntimeError(f"Decoded 0 frames from {p}")
            ts_arr = np.asarray([x[0] for x in all_frames], dtype=np.float64)
            for tt in target_times:
                bi = int(np.argmin(np.abs(ts_arr - tt)))
                picked_rgb.append(all_frames[bi][1])
                picked_ts.append(float(ts_arr[bi]))
        else:
            # Fast keyframe-seek per target timestamp for long videos (e.g., Video-MME Long 10–60 min)
            tb = float(stream.time_base) if stream.time_base is not None else (1.0 / 1000.0)
            last_rgb: Optional[np.ndarray] = None
            last_ts = 0.0
            for tt in target_times:
                try:
                    container.seek(int(max(0.0, tt) / tb), stream=stream, backward=True, any_frame=False)
                    best_rgb = None
                    best_ts = tt
                    best_err = 1e9
                    for idx_d, frame in enumerate(container.decode(stream)):
                        ts = float(frame.pts * stream.time_base) if frame.pts is not None else tt
                        err = abs(ts - tt)
                        if err <= best_err:
                            best_err = err
                            best_rgb = frame.to_ndarray(format="rgb24")
                            best_ts = ts
                        if ts >= tt or idx_d >= 96:
                            break
                    if best_rgb is not None:
                        last_rgb = best_rgb
                        last_ts = best_ts
                except Exception:
                    pass
                if last_rgb is None:
                    raise RuntimeError(f"Failed seeking frame at t={tt:.2f}s in {p}")
                picked_rgb.append(last_rgb)
                picked_ts.append(float(last_ts))

    arr = np.stack(picked_rgb, axis=0)  # [T, H, W, 3] uint8
    frames_t = torch.from_numpy(arr).permute(3, 0, 1, 2).float().div_(255.0)  # [3, T, H, W]
    return preprocess_frames(frames_t, size=size), torch.tensor(picked_ts, dtype=torch.float32)


def load_video_multiclip_pyav(
    path: str | Path,
    n_clips: int,
    frames_per_clip: int = 32,
    size: int = 384,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Split a long video into `n_clips` equal chronological segments and load 32 frames each."""
    with av.open(str(path)) as container:
        _, dur = _video_meta_pyav(container)
    seg = dur / float(max(1, n_clips))
    clips: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for ci in range(n_clips):
        t0 = ci * seg
        t1 = (ci + 1) * seg
        clips.append(load_video_pyav(path, num_frames=frames_per_clip, size=size, start_sec=t0, end_sec=t1))
    return clips


# -----------------------------------------------------------------------------
# Model loading & exact chat-template prompt helpers (compatible with transformers 5.5.3)
# -----------------------------------------------------------------------------
def _patch_qwen3_rope_compat(model: Any) -> None:
    """Safeguard transformers 5.5.3 vs 5.10.4 API differences if any."""
    # JepaLlmModel calls self._prepare_rope() which caches inv_freq in bf16/fp32
    if hasattr(model, "_prepare_rope"):
        try:
            model._prepare_rope()
        except Exception:
            pass


def load_jepa8b_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load `kkt94/Llama-V-JEPA-LM-Qwen3-8B` locally on the chosen CUDA device (use CUDA_VISIBLE_DEVICES=1)."""
    p = str(model_dir)
    model = AutoModel.from_pretrained(
        p,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device=device)
    # Double-check spectral stats remain FP32 (as documented in SpectralStats)
    if hasattr(model, "bridge") and hasattr(model.bridge, "spectral"):
        model.bridge.spectral.float()
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tok)
    else:
        model.tokenizer = tok
    _patch_qwen3_rope_compat(model)
    return model, tok


def mc_prompt(question: str, options: Sequence[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\n{opts}\n{MC_SUFFIX}"


def letter_ids(tok, n: int) -> List[int]:
    ids = [tok(LETTERS[i], add_special_tokens=False)["input_ids"] for i in range(n)]
    assert all(len(x) == 1 for x in ids), f"Option letters must be single tokens: {ids}"
    return [int(x[0]) for x in ids]


def build_scoring_example(tok, user_content: str, n_vis: int) -> Dict[str, List[int]]:
    assert user_content.count(VIS_TOKEN) == 1
    msgs = [{"role": "user", "content": user_content}, {"role": "assistant", "content": "A"}]
    before = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    through = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if not through.startswith(before):
        raise ValueError("Chat template is not prefix-stable")
    s, e = len(before), len(through)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pre, post = through.split(VIS_TOKEN)
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    enc = tok(post, add_special_tokens=False, return_offsets_mapping=True)
    shift = len(pre) + len(VIS_TOKEN)
    post_labels = [
        tid if (b > a and s <= a + shift and b + shift <= e) else IGNORE_ID
        for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    return {
        "input_ids": pre_ids + [pad] * n_vis + enc["input_ids"],
        "labels": [IGNORE_ID] * (len(pre_ids) + n_vis) + post_labels,
        "vis_mask": [0] * len(pre_ids) + [1] * n_vis + [0] * len(enc["input_ids"]),
    }


def build_generation_prompt(tok, user_content: str, n_vis: int) -> Dict[str, List[int]]:
    assert user_content.count(VIS_TOKEN) == 1
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    text = tok.apply_chat_template([{"role": "user", "content": user_content}], tokenize=False, add_generation_prompt=True)
    pre, post = text.split(VIS_TOKEN)
    a = tok(pre, add_special_tokens=False)["input_ids"]
    b = tok(post, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": a + [pad] * n_vis + b,
        "vis_mask": [0] * len(a) + [1] * n_vis + [0] * len(b),
    }


@torch.no_grad()
def encode_evidence(model, frames: torch.Tensor, frame_times: torch.Tensor) -> torch.Tensor:
    """Encode pre-loaded [3, T, 384, 384] frames -> bridge evidence [1, 1024, H]."""
    dev = next(model.parameters()).device
    return model.encode_video(frames.unsqueeze(0).to(dev), frame_times.unsqueeze(0).to(dev))


@torch.no_grad()
def extract_vjepa_and_bridge(
    model,
    frames: torch.Tensor,
    frame_times: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Capture both V-JEPA 2.1 raw 4-level pooled latent AND post-bridge evidence tokens (exact match to encode_video)."""
    import sys
    mod = sys.modules[model.__class__.__module__]
    pool_regions = mod.pool_regions
    GRID = mod.GRID
    OBSERVED = mod.OBSERVED

    dev = next(model.parameters()).device
    dt = model.vision_encoder.patch_embed.proj.weight.dtype
    video = frames.unsqueeze(0).to(dev, dt)
    t_sec = frame_times.unsqueeze(0).to(dev)
    b = int(video.shape[0])
    levels = int(model.config.vision_levels)
    z = model.vision_encoder(video, training=True) if levels > 1 else model.vision_encoder(video)
    b, n = z.shape[:2]
    z = z.view(b, n, levels, -1)
    zn = F.layer_norm(z.float(), z.shape[-1:])
    n_tub = int(t_sec.shape[-1]) // 2
    cells = int(model.config.evidence_cells)
    pooled, coords, geom = pool_regions(zn, n_tub, cells, torch.tensor([[0, GRID, 0, GRID]] * b))
    br_lin = model.bridge.inp[str(OBSERVED)][1]
    br_dtype = br_lin.weight.dtype if hasattr(br_lin, "weight") and br_lin.weight is not None else torch.bfloat16
    pooled_bf16 = pooled.to(torch.bfloat16).to(dev, br_dtype)
    sec = t_sec.float().view(b, n_tub, 2).mean(-1).repeat_interleave(cells * cells, dim=1)
    ev = model.bridge(pooled_bf16, coords.to(dev), sec, geom)
    return {
        "vjepa_pooled": pooled.detach().float().cpu(),   # [1, 1024, L*D]
        "bridge_ev": ev.detach().float().cpu(),          # [1, 1024, H]
    }


@torch.no_grad()
def choose_from_evidence(
    model,
    tok,
    ev: torch.Tensor,
    question: str,
    options: Sequence[str],
    return_full_logits: bool = False,
) -> Dict[str, Any]:
    """Run LLM scoring on precomputed evidence [1, N_vis, H] (matches `JepaLlmModel.choose`)."""
    dev = next(model.parameters()).device
    ex = build_scoring_example(tok, f"{VIS_TOKEN}\n{mc_prompt(question, options)}", int(ev.shape[1]))
    ids = torch.tensor([ex["input_ids"]], device=dev)
    lab = torch.tensor([ex["labels"]], device=dev)
    vis = torch.tensor([ex["vis_mask"]], device=dev, dtype=torch.bool)
    emb = model.language_model.get_input_embeddings()(ids)
    emb = emb.masked_scatter(vis.unsqueeze(-1), ev.to(device=dev, dtype=emb.dtype))
    last = model.language_model.model(
        inputs_embeds=emb,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
    ).last_hidden_state
    sel = lab[:, 1:] != IGNORE_ID
    logits = model.language_model.lm_head(last[:, :-1][sel]).float()
    l_ids = letter_ids(tok, len(options))
    scores = logits[0, l_ids]
    pred = int(scores.argmax().item())
    sorted_s, _ = torch.sort(scores, descending=True)
    margin = float((sorted_s[0] - sorted_s[1]).item()) if len(options) >= 2 else float(sorted_s[0].item())
    out: Dict[str, Any] = {
        "pred": pred,
        "letter": LETTERS[pred],
        "scores": [round(float(x), 5) for x in scores.tolist()],
        "margin": round(margin, 5),
    }
    if return_full_logits:
        out["full_logits"] = logits[0].detach().cpu()
    return out


# -----------------------------------------------------------------------------
# Download & Deterministic Subset Builders
# -----------------------------------------------------------------------------
def _extract_zip_if_needed(zip_path: Path, dst_dir: Path) -> None:
    marker = dst_dir / ".extracted_ok"
    if marker.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Extract] {zip_path.name} -> {dst_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_dir)
    marker.write_text("ok\n", encoding="utf-8")


def _parse_tempcompass_mc(question_raw: str, answer_raw: str) -> Tuple[str, List[str], int]:
    """Parse TempCompass multi-choice text into (stem, options[], gold_idx)."""
    lines = [ln.strip() for ln in str(question_raw).strip().splitlines() if ln.strip()]
    stem_lines: List[str] = []
    opts: List[str] = []
    opt_re = re.compile(r"^([A-J])[\.\)]\s*(.*)$")
    for ln in lines:
        m = opt_re.match(ln)
        if m:
            opts.append(m.group(2).strip())
        elif not opts:
            stem_lines.append(ln)
        else:
            opts[-1] = (opts[-1] + " " + ln).strip()
    m_ans = re.match(r"^([A-J])[\.\)\s]?", str(answer_raw).strip())
    gold_letter = m_ans.group(1) if m_ans else "A"
    gold_idx = LETTERS.index(gold_letter) if gold_letter in LETTERS else 0
    return " ".join(stem_lines).strip(), opts, gold_idx


def _index_videos(root: Path) -> Dict[str, str]:
    idx: Dict[str, str] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".avi", ".mov") and p.is_file():
            idx[p.stem] = str(p)
            idx[p.name] = str(p)
    return idx


def download_all_and_build_subsets(
    model_dir: Path = DEFAULT_MODEL_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model snapshot
    print(f"[Download] Model {DEFAULT_MODEL_REPO} -> {model_dir}", flush=True)
    snapshot_download(
        repo_id=DEFAULT_MODEL_REPO,
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
    )

    # 2. TempCompass (399 MB zip + parquet)
    tc_dir = bench_dir / "tempcompass"
    tc_dir.mkdir(parents=True, exist_ok=True)
    tc_pq = hf_hub_download("lmms-lab/TempCompass", "multi-choice/test-00000-of-00001.parquet", repo_type="dataset")
    tc_zip = hf_hub_download("lmms-lab/TempCompass", "tempcompass_videos.zip", repo_type="dataset")
    _extract_zip_if_needed(Path(tc_zip), tc_dir / "videos")
    tc_vid_idx = _index_videos(tc_dir / "videos")
    df_tc = pd.read_parquet(tc_pq)
    rng = random.Random(seed)
    tc_250: List[Dict[str, Any]] = []
    tc_100: List[Dict[str, Any]] = []
    for dim in sorted(df_tc["dim"].unique().tolist()):
        rows = df_tc[df_tc["dim"] == dim].to_dict(orient="records")
        valid = []
        for r in rows:
            vid = str(r["video_id"])
            vp = tc_vid_idx.get(vid) or tc_vid_idx.get(f"{vid}.mp4")
            if vp is None:
                continue
            stem, opts, gidx = _parse_tempcompass_mc(r["question"], r["answer"])
            if len(opts) >= 2 and 0 <= gidx < len(opts):
                valid.append({
                    "video_id": vid,
                    "video_path": vp,
                    "dim": str(dim),
                    "question": stem,
                    "options": opts,
                    "gold_idx": int(gidx),
                    "gold_letter": LETTERS[gidx],
                })
        rng.shuffle(valid)
        tc_250.extend(valid[:50])
        tc_100.extend(valid[:20])

    # 3. Vinoground (602 MB zip + csv)
    vg_dir = bench_dir / "vinoground"
    vg_dir.mkdir(parents=True, exist_ok=True)
    vg_csv = hf_hub_download("HanSolo9682/Vinoground", "vinoground.csv", repo_type="dataset")
    vg_zip = hf_hub_download("HanSolo9682/Vinoground", "vinoground_videos.zip", repo_type="dataset")
    _extract_zip_if_needed(Path(vg_zip), vg_dir / "videos")
    vg_vid_idx = _index_videos(vg_dir / "videos")
    df_vg = pd.read_csv(vg_csv)
    vg_valid: List[Dict[str, Any]] = []
    for r in df_vg.to_dict(orient="records"):
        idx_i = int(r["index"])
        # Vinoground zip names clips either by `{index}_pos.mp4` / `{index}_neg.mp4` or `{pos_vid}.mp4`
        p_vid = (
            vg_vid_idx.get(f"{idx_i}_pos")
            or vg_vid_idx.get(f"{idx_i}_pos.mp4")
            or vg_vid_idx.get(str(r["pos_vid"]))
        )
        n_vid = (
            vg_vid_idx.get(f"{idx_i}_neg")
            or vg_vid_idx.get(f"{idx_i}_neg.mp4")
            or vg_vid_idx.get(str(r["neg_vid"]))
        )
        if p_vid is None or n_vid is None:
            continue
        is_same_file = (os.path.abspath(p_vid) == os.path.abspath(n_vid))
        vg_valid.append({
            "pair_id": idx_i,
            "major": str(r.get("major", "")),
            "minor": "" if pd.isna(r.get("minor")) else str(r.get("minor")),
            "pos_path": p_vid,
            "pos_start": float(r["pos_start"]) if is_same_file else None,
            "pos_end": float(r["pos_end"]) if is_same_file else None,
            "pos_cap": str(r["pos_cap"]).strip(),
            "neg_path": n_vid,
            "neg_start": float(r["neg_start"]) if is_same_file else None,
            "neg_end": float(r["neg_end"]) if is_same_file else None,
            "neg_cap": str(r["neg_cap"]).strip(),
            "same_file_clipped": is_same_file,
        })
    rng.shuffle(vg_valid)
    vg_100 = vg_valid[:100]
    vg_40 = vg_valid[:40]

    # Save deterministic subset manifests
    (out_dir / "subset_tempcompass_250.json").write_text(json.dumps(tc_250, indent=2), encoding="utf-8")
    (out_dir / "subset_tempcompass_100.json").write_text(json.dumps(tc_100, indent=2), encoding="utf-8")
    (out_dir / "subset_vinoground_100p.json").write_text(json.dumps(vg_100, indent=2), encoding="utf-8")
    (out_dir / "subset_vinoground_40p.json").write_text(json.dumps(vg_40, indent=2), encoding="utf-8")

    # Smoke-test PyAV loader on 1 TempCompass and 1 Vinoground clip
    f_tc, t_tc = load_video_pyav(tc_250[0]["video_path"], num_frames=32, size=384)
    f_vg, t_vg = load_video_pyav(vg_100[0]["pos_path"], num_frames=32, size=384, start_sec=vg_100[0]["pos_start"], end_sec=vg_100[0]["pos_end"])
    summary = {
        "model_dir": str(model_dir),
        "tempcompass_250": len(tc_250),
        "tempcompass_100": len(tc_100),
        "tempcompass_dims": sorted({x["dim"] for x in tc_250}),
        "vinoground_100p": len(vg_100),
        "vinoground_40p": len(vg_40),
        "vinoground_valid_total": len(vg_valid),
        "smoke_tc_shape": list(f_tc.shape),
        "smoke_tc_times": [round(float(t_tc[0]), 2), round(float(t_tc[-1]), 2)],
        "smoke_vg_shape": list(f_vg.shape),
        "smoke_vg_times": [round(float(t_vg[0]), 2), round(float(t_vg[-1]), 2)],
    }
    print("[Download & Subsets OK]", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    download_all_and_build_subsets()
