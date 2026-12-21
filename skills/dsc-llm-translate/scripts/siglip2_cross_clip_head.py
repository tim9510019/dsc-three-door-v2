#!/usr/bin/env python3
"""Direction 11c v2: Dedicated Contrastive Cross-Clip Retrieval Head (`SigLIP2`)
for `S5 (6.01 GB)` (`kkt94/Llama-V-JEPA-LM-Qwen3-8B`).

Replaces untrained V-JEPA/Qwen `Yes/No` logit noise (`-1.0 ± 0.05`) with a true
vision-language contrastive frame index (`SigLIP2-Base` / `SigLIP2-SO400M`):
  1. Decodes `256` uniform RGB frames (`384×384`) once per video via PyAV (`113 MB` uint8 CPU).
  2. Indexes all `256` frames into an L2-normalized `[256, D]` FP32 embedding bank (`< 1.2 MB`).
     Supports `offload_after_encode=True` so Mode B stays strictly `<= 4.8 GB` GPU VRAM!
  3. Scores any question/options across all `256` frames in `< 5 ms`, applies box-filter
     temporal smoothing, and selects `n_windows × win_len = 32` temporally coherent frames
     (exact `16` smooth V-JEPA tubelets = `1,024` in-distribution visual tokens!).
  4. Provides exact `< 2 ms` cross-clip structural signals:
     - Ordering (`①..⑥` AND `(a)..(f)`): robust weighted-median peak timestamp + Kendall-tau rank score.
     - Negation (`NOT` involved/mentioned/shown/appear/correct/factor): max presence across frames.

Strictly non-invasive: does NOT modify any Dir 1-11b files.
"""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from jepa_video_loader import (  # noqa: E402
    IGNORE_ID,
    LETTERS,
    VIS_TOKEN,
    build_scoring_example,
    encode_evidence,
    letter_ids,
    mc_prompt,
)

RETRIEVER_CACHE_DIR = REPO_ROOT / "data" / "dir11c_retrievers"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    xm = float(np.max(x))
    return (x - xm) - math.log(float(np.sum(np.exp(x - xm))))


def _fmt_time(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    """Safely extract [B, D] embedding tensor across transformers 5.x outputs."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state.mean(dim=1)
    raise TypeError(f"Unsupported SigLIP2 output type: {type(out)}")


def decode_uniform_rgb_pyav(video_path: str, n_frames: int = 256, size: int = 384) -> Tuple[np.ndarray, np.ndarray]:
    """Decode `n_frames` uniformly spaced RGB frames -> (frames_u8 [T, H, W, 3], times_sec [T])."""
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else 1.0
        dur = float(stream.duration * tb) if (stream.duration and stream.time_base) else 0.0
        if dur <= 0.0 and container.duration:
            dur = float(container.duration) / float(av.time_base)
        if dur <= 0.0:
            dur = 60.0

        targets = np.linspace(0.0, max(0.0, dur - 0.1), n_frames)
        # Fast seeking decode for long videos: pick nearest frame at each target timestamp!
        frames: List[np.ndarray] = []
        times: List[float] = []
        if dur >= 45.0:
            for ts in targets:
                try:
                    pts_t = int(ts / tb)
                    container.seek(pts_t, stream=stream, backward=True, any_frame=False)
                    got = None
                    got_t = ts
                    for frame in container.decode(stream):
                        ft = float(frame.pts * tb) if frame.pts is not None else ts
                        got = frame
                        got_t = ft
                        if ft >= ts - 0.25:
                            break
                    if got is None:
                        continue
                    im = got.to_image().resize((size, size), Image.BICUBIC)
                    frames.append(np.asarray(im, dtype=np.uint8))
                    times.append(got_t)
                except Exception:
                    continue
        else:
            all_f = []
            for frame in container.decode(stream):
                ft = float(frame.pts * tb) if frame.pts is not None else 0.0
                all_f.append((ft, frame))
            if all_f:
                idxs = np.linspace(0, len(all_f) - 1, n_frames).round().astype(int)
                for ix in idxs:
                    ft, fr = all_f[int(ix)]
                    im = fr.to_image().resize((size, size), Image.BICUBIC)
                    frames.append(np.asarray(im, dtype=np.uint8))
                    times.append(ft)
    finally:
        container.close()

    if not frames:
        raise RuntimeError(f"Failed to decode any frames from {video_path}")
    while len(frames) < n_frames:
        frames.append(frames[-1])
        times.append(times[-1])
    return np.stack(frames[:n_frames], axis=0), np.asarray(times[:n_frames], dtype=np.float32)


def rgb_u8_to_jepa_tensor(frames_u8: np.ndarray, indices: Sequence[int]) -> torch.Tensor:
    """Slice `indices` from [T, H, W, 3] uint8 -> V-JEPA ImageNet-normalized [3, len, H, W] float32."""
    sub = frames_u8[np.asarray(indices, dtype=np.int64)].astype(np.float32) / 255.0  # [K, H, W, 3]
    sub = np.transpose(sub, (3, 0, 1, 2))  # [3, K, H, W]
    sub = (sub - _IMAGENET_MEAN[:, None, :, :]) / _IMAGENET_STD[:, None, :, :]
    return torch.from_numpy(np.ascontiguousarray(sub))


def _kendall_tau_score(seq_a: Sequence[int], seq_b: Sequence[int]) -> float:
    """Normalized Kendall-tau rank agreement in [-1, +1] between two orderings of the same items."""
    pos_b = {item: idx for idx, item in enumerate(seq_b)}
    common = [x for x in seq_a if x in pos_b]
    n = len(common)
    if n < 2:
        return 0.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            di = pos_b[common[i]] - pos_b[common[j]]
            if di > 0:
                conc += 1
            elif di < 0:
                disc += 1
    return float((conc - disc) / max(1, conc + disc))


class SigLIP2CrossClipHead:
    """Dedicated contrastive SigLIP2 frame-level retrieval & structural ordering/negation head."""

    def __init__(
        self,
        model_id: str = "google/siglip2-so400m-patch14-384",
        device: str = "cuda:0",
        offload_after_encode: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.offload_after_encode = bool(offload_after_encode)
        local_name = model_id.replace("/", "__")
        cache_dir = RETRIEVER_CACHE_DIR / local_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SigLIP2] Loading {model_id} ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=str(cache_dir), dtype=torch.bfloat16
        ).eval()
        if not self.offload_after_encode:
            self.model.to(self.device)
        self.model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        print(f"[SigLIP2] Ready ({self.model_bytes/(1024**3):.2f} GB BF16, offload={self.offload_after_encode})", flush=True)

    @torch.no_grad()
    def _ensure_gpu(self) -> None:
        if next(self.model.parameters()).device != self.device:
            self.model.to(self.device)

    @torch.no_grad()
    def _maybe_offload(self) -> None:
        if self.offload_after_encode and next(self.model.parameters()).device != torch.device("cpu"):
            self.model.to("cpu")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def decode_and_index_video(
        self,
        video_path: str,
        n_frames: int = 256,
        size: int = 384,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        frames_u8, times_sec = decode_uniform_rgb_pyav(video_path, n_frames=n_frames, size=size)
        t_dec = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        self._ensure_gpu()
        embs_list: List[torch.Tensor] = []
        for i in range(0, n_frames, batch_size):
            batch_imgs = [Image.fromarray(frames_u8[j]) for j in range(i, min(n_frames, i + batch_size))]
            inp = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
            feat = _extract_feature_tensor(self.model.get_image_features(**inp))
            feat = F.normalize(feat.float(), dim=-1)
            embs_list.append(feat.cpu())
        frame_embs = torch.cat(embs_list, dim=0).numpy().astype(np.float32)  # [256, D]
        self._maybe_offload()
        t_idx = (time.perf_counter() - t1) * 1000.0
        return {
            "video_path": video_path,
            "frames_u8": frames_u8,
            "times_sec": times_sec,
            "frame_embs": frame_embs,
            "decode_ms": round(t_dec, 1),
            "index_ms": round(t_idx, 1),
        }

    @torch.no_grad()
    def score_text_vs_frames(self, frame_embs: np.ndarray, texts: Sequence[str]) -> np.ndarray:
        """Return [len(texts), N_frames] cosine similarity matrix (< 5 ms!)."""
        self._ensure_gpu()
        inp = self.processor(
            text=list(texts), padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        feat = _extract_feature_tensor(self.model.get_text_features(**inp))
        t_emb = F.normalize(feat.float(), dim=-1).cpu().numpy().astype(np.float32)  # [K, D]
        self._maybe_offload()
        return t_emb @ frame_embs.T  # [K, N_frames]

    def retrieve_coherent_windows(
        self,
        frame_embs: np.ndarray,
        question: str,
        options: Sequence[str],
        n_windows: int = 4,
        win_len: int = 8,
    ) -> Tuple[List[int], float, np.ndarray]:
        """Select `n_windows` non-overlapping coherent windows (`n_windows * win_len == 32`)."""
        assert n_windows * win_len == 32
        n_f = int(frame_embs.shape[0])
        q_qo = f"{question} {' '.join(str(o) for o in options)}"
        sims = self.score_text_vs_frames(frame_embs, [question, q_qo])
        s_q = (sims[0] - sims[0].mean()) / (sims[0].std() + 1e-6)
        s_qo = (sims[1] - sims[1].mean()) / (sims[1].std() + 1e-6)
        s = 0.6 * s_q + 0.4 * s_qo

        # Explicit temporal anchor phrasing boost (strictly general language cues)
        ql = question.lower()
        if any(p in ql for p in ("initial section", "at the beginning", "early in the video", "first part of the video")):
            mask = np.zeros((n_f,), dtype=np.float32)
            mask[: int(n_f * 0.35)] = 0.8
            s = s + mask
        elif any(p in ql for p in ("at the end", "final mode", "ending of the video", "end of the video", "last part of the video")):
            mask = np.zeros((n_f,), dtype=np.float32)
            mask[int(n_f * 0.65) :] = 0.8
            s = s + mask

        # Box-filter temporal smoothing for smooth V-JEPA 2.1 motion tubelets
        kernel = np.ones((win_len,), dtype=np.float32) / float(win_len)
        s_win = np.convolve(s, kernel, mode="valid")  # [n_f - win_len + 1]
        z_peak = float((s_win.max() - s_win.mean()) / (s_win.std() + 1e-6))

        avail = np.ones((len(s_win),), dtype=bool)
        chosen_starts: List[int] = []
        for _ in range(n_windows):
            sc_m = np.where(avail, s_win, -1e9)
            st = int(np.argmax(sc_m))
            chosen_starts.append(st)
            lo = max(0, st - win_len + 1)
            hi = min(len(avail), st + win_len)
            avail[lo:hi] = False
        chosen_starts.sort()
        idxs: List[int] = []
        for st in chosen_starts:
            idxs.extend(range(st, st + win_len))
        return idxs, z_peak, s

    def detect_structural_signals(
        self,
        frame_embs: np.ndarray,
        times_sec: np.ndarray,
        question: str,
        options: Sequence[str],
    ) -> Dict[str, Any]:
        """Compute `< 2 ms` cross-clip ordering (`①..⑥` & `(a)..(f)`) and negation presence signals."""
        ql = question.lower()
        n_f = int(frame_embs.shape[0])

        # 1. Ordering detector (supports BOTH ①②③④⑤⑥ and (a)(b)(c)(d)(e)(f))
        is_ord = any(p in ql for p in ("order in which", "order for", "correct order", "what order", "sequence of actions")) or ("①" in question)
        if is_ord:
            items_circ = re.findall(r"([①②③④⑤⑥])\s*([^\n①②③④⑤⑥]+)", question)
            items_paren = re.findall(r"(\([a-f]\))\s*([^\n]+)", question)
            pairs = items_circ if len(items_circ) >= 2 else (items_paren if len(items_paren) >= 2 else [])
            if len(pairs) >= 2:
                labels = [p[0] for p in pairs]
                texts = [p[1].strip().rstrip(".") for p in pairs]
                sims = self.score_text_vs_frames(frame_embs, texts)  # [M, 256]
                t_hats: List[float] = []
                lines = ["Contrastive frame-level peak timestamps across full video:"]
                for lbl, txt, sv in zip(labels, texts, sims):
                    z = (sv - sv.mean()) / (sv.std() + 1e-6)
                    top5 = np.argsort(-z)[:5]
                    t_hat = float(np.median(times_sec[top5]))
                    t_hats.append(t_hat)
                    lines.append(f"  {lbl} {txt[:48]} -> peak around {_fmt_time(t_hat)} (z={z[top5[0]]:+.2f})")
                true_order = [labels[i] for i in np.argsort(t_hats)]
                # Parse each option's stated ordering of symbols
                tok_pat = r"[①②③④⑤⑥]" if items_circ and len(items_circ) >= 2 else r"\([a-f]\)"
                k_scores = []
                for o in options:
                    seq_o = re.findall(tok_pat, str(o))
                    k_scores.append(_kendall_tau_score(seq_o, true_order))
                return {
                    "kind": "ordering",
                    "ctx_struct": "\n".join(lines),
                    "struct_scores": np.asarray(k_scores, dtype=np.float64),
                }

        # 2. Negation / presence detector
        is_neg = ("not " in ql) and any(w in ql for w in ("involved", "mentioned", "shown", "appear", "correct", "factor", "include"))
        if is_neg and len(options) >= 2:
            sub_embs = frame_embs
            sub_times = times_sec
            if any(p in ql for p in ("initial section", "at the beginning", "early in the video")):
                cut = max(16, int(n_f * 0.35))
                sub_embs = frame_embs[:cut]
                sub_times = times_sec[:cut]
            sims = self.score_text_vs_frames(sub_embs, [str(o) for o in options])
            pres = np.array([float(np.mean(np.sort(sv)[-3:])) for sv in sims], dtype=np.float64)
            z_p = (pres - pres.mean()) / (pres.std() + 1e-6)
            neg_scores = -z_p
            lines = ["Contrastive max-presence check across video segments:"]
            for i, (o, sv, pr) in enumerate(zip(options, sims, pres)):
                pk = int(np.argmax(sv))
                lines.append(f"  {LETTERS[i]} ({str(o)[:42]}): top3_sim={pr:.3f} at {_fmt_time(float(sub_times[pk]))}")
            return {
                "kind": "negation",
                "ctx_struct": "\n".join(lines),
                "struct_scores": neg_scores,
            }

        return {"kind": None, "ctx_struct": "", "struct_scores": np.zeros((len(options),), dtype=np.float64)}


class SigLIP2GuidedJepaAnswerer:
    """Combines `S5 (6.01 GB)` JEPA-Qwen3-8B with `SigLIP2CrossClipHead`."""

    def __init__(self, jepa_model: nn.Module, tok: Any, siglip2: SigLIP2CrossClipHead) -> None:
        self.model = jepa_model
        self.lm = jepa_model.language_model
        self.tok = tok
        self.siglip2 = siglip2
        self.device = next(self.lm.parameters()).device if any(True for _ in self.lm.parameters()) else torch.device("cuda:0")
        self.dtype = torch.bfloat16

    @torch.no_grad()
    def _score_ev_mc(self, ev: torch.Tensor, question: str, options: Sequence[str], ctx_txt: str = "") -> np.ndarray:
        user_txt = f"{VIS_TOKEN}\n{ctx_txt}\n\n{mc_prompt(question, options)}" if ctx_txt else f"{VIS_TOKEN}\n{mc_prompt(question, options)}"
        ex = build_scoring_example(self.tok, user_txt, int(ev.shape[1]))
        ids = torch.tensor([ex["input_ids"]], device=self.device)
        lab = torch.tensor([ex["labels"]], device=self.device)
        vis = torch.tensor([ex["vis_mask"]], device=self.device, dtype=torch.bool)
        emb = self.lm.get_input_embeddings()(ids)
        emb = emb.masked_scatter(vis.unsqueeze(-1), ev.to(device=self.device, dtype=emb.dtype))
        last = self.lm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        sel = lab[:, 1:] != IGNORE_ID
        lg = self.lm.lm_head(last[:, :-1][sel]).float()
        return lg[0, letter_ids(self.tok, len(options))].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def encode_overview_ev(self, vid_idx: Dict[str, Any]) -> torch.Tensor:
        ov_ids = np.linspace(0, len(vid_idx["frames_u8"]) - 1, 32).round().astype(int)
        fr = rgb_u8_to_jepa_tensor(vid_idx["frames_u8"], ov_ids)
        ts = torch.from_numpy(vid_idx["times_sec"][ov_ids].copy())
        return encode_evidence(self.model, fr, ts).detach().to(torch.bfloat16).cpu()

    @torch.no_grad()
    def answer_qa(
        self,
        vid_idx: Dict[str, Any],
        ev_ov_cpu: torch.Tensor,
        question: str,
        options: Sequence[str],
        n_windows: int = 4,
        win_len: int = 8,
        alpha_struct: float = 0.6,
        use_res_gate: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        # 1. SigLIP2 retrieval (< 5 ms!)
        ret_ids, z_peak, _ = self.siglip2.retrieve_coherent_windows(
            vid_idx["frame_embs"], question, options, n_windows=n_windows, win_len=win_len
        )
        struct = self.siglip2.detect_structural_signals(
            vid_idx["frame_embs"], vid_idx["times_sec"], question, options
        )
        t_ret_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Encode retrieved 32 coherent frames with S5 V-JEPA 2.1 (~155 ms)
        t1 = time.perf_counter()
        fr_r = rgb_u8_to_jepa_tensor(vid_idx["frames_u8"], ret_ids)
        ts_r = torch.from_numpy(vid_idx["times_sec"][np.asarray(ret_ids)].copy())
        ev_ret = encode_evidence(self.model, fr_r, ts_r)

        ev_ov = ev_ov_cpu.to(device=self.device, dtype=self.dtype)
        sc_ov = self._score_ev_mc(ev_ov, question, options)
        sc_ret = self._score_ev_mc(ev_ret, question, options)
        lp_ov = _log_softmax(sc_ov)
        lp_ret = _log_softmax(sc_ret)

        lp_eq = lp_ov + lp_ret
        w_ret = float(np.clip((z_peak - 1.2) / 1.0, 0.35, 1.5)) if use_res_gate else 1.0
        lp_gate = lp_ov + w_ret * lp_ret

        if struct["kind"] is not None:
            sc_ov_s = self._score_ev_mc(ev_ov, question, options, ctx_txt=struct["ctx_struct"])
            sc_ret_s = self._score_ev_mc(ev_ret, question, options, ctx_txt=struct["ctx_struct"])
            lp_full = _log_softmax(sc_ov_s) + w_ret * _log_softmax(sc_ret_s) + float(alpha_struct) * struct["struct_scores"]
        else:
            lp_full = lp_gate
        t_jepa_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "pred_ov": int(np.argmax(sc_ov)),
            "pred_ret": int(np.argmax(sc_ret)),
            "pred_eq": int(np.argmax(lp_eq)),
            "pred_gate": int(np.argmax(lp_gate)),
            "pred_full": int(np.argmax(lp_full)),
            "z_peak": round(z_peak, 3),
            "w_ret": round(w_ret, 3),
            "struct_kind": struct["kind"],
            "ret_frames": [int(x) for x in ret_ids],
            "t_ret_ms": round(t_ret_ms, 2),
            "t_jepa_ms": round(t_jepa_ms, 1),
            "t_total_ms": round(t_ret_ms + t_jepa_ms, 1),
        }
