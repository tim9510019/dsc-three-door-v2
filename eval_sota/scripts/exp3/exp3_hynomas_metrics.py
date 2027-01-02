#!/usr/bin/env python3
"""EXP3 Track B Objective Evaluators for Hy-Nomas-Bench (Bench-1/2/3/4).

Computes exact paired spatial-memory & multi-turn quality metrics:
  - PSNR (dB), SSIM, LPIPS (Alex)
  - DINOv2 (`vit_small_patch14_dinov2.lvd142m`, locally cached!) cosine similarity
  - CLIP-I (`openai/clip-vit-base-patch32`) image-to-image cosine similarity
  - CLIP-T (`openai/clip-vit-base-patch32`) text-to-frame alignment (Bench-1 / Bench-3)
  - Round-trip loop-closure drift: ORB keypoint homography translation/pixel L1 drift
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class HyNomasObjectiveEvaluator:
    def __init__(self, device: str = "cuda:0", load_clip: bool = True, load_lpips: bool = True):
        self.device = torch.device(device)
        # 1. DINOv2 (locally cached in ~/.cache/huggingface/hub)
        import timm
        self.dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).to(self.device).eval()
        self.dino_cfg = timm.data.resolve_model_data_config(self.dino)
        self.dino_tf = timm.data.create_transform(**self.dino_cfg, is_training=False)

        # 2. LPIPS (Alex)
        self.lpips_fn = None
        if load_lpips:
            import lpips
            self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()

        # 3. CLIP-I / CLIP-T
        self.clip_model = None
        self.clip_proc = None
        if load_clip:
            from transformers import CLIPModel, CLIPProcessor
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
            self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        self.orb = cv2.ORB_create(nfeatures=512)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    @torch.no_grad()
    def _dino_emb(self, img_u8: np.ndarray) -> torch.Tensor:
        pil = Image.fromarray(img_u8)
        x = self.dino_tf(pil).unsqueeze(0).to(self.device)
        return F.normalize(self.dino(x).float(), dim=-1)

    @torch.no_grad()
    def _clip_img_emb(self, img_u8: np.ndarray) -> torch.Tensor:
        assert self.clip_model is not None and self.clip_proc is not None
        inp = self.clip_proc(images=Image.fromarray(img_u8), return_tensors="pt").to(self.device)
        feat = self.clip_model.get_image_features(**inp).float()
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def _clip_txt_emb(self, text: str) -> torch.Tensor:
        assert self.clip_model is not None and self.clip_proc is not None
        inp = self.clip_proc(text=[text[:300]], return_tensors="pt", truncation=True, padding=True).to(self.device)
        feat = self.clip_model.get_text_features(**inp).float()
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def score_frame_pair(self, img_a: np.ndarray, img_b: np.ndarray) -> Dict[str, float]:
        """Score pose-matched (anchor_frame, revisit_frame) uint8 HxWx3 RGB pair."""
        a = np.asarray(img_a, dtype=np.uint8)
        b = np.asarray(img_b, dtype=np.uint8)
        psnr = float(peak_signal_noise_ratio(a, b, data_range=255))
        if not math.isfinite(psnr):
            psnr = 50.0
        ssim = float(structural_similarity(a, b, channel_axis=2, data_range=255))
        l1_drift = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255.0)

        out = {
            "psnr": round(psnr, 4),
            "ssim": round(ssim, 4),
            "pixel_l1": round(l1_drift, 4),
        }

        if self.lpips_fn is not None:
            ta = torch.from_numpy(a).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            tb = torch.from_numpy(b).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            # Downsample slightly for fast consistent Alex LPIPS
            if ta.shape[-1] > 512:
                ta = F.interpolate(ta, size=(288, 512), mode="bilinear", align_corners=False)
                tb = F.interpolate(tb, size=(288, 512), mode="bilinear", align_corners=False)
            out["lpips"] = round(float(self.lpips_fn(ta, tb).item()), 4)

        ea = self._dino_emb(a)
        eb = self._dino_emb(b)
        out["dinov2_cos"] = round(float(torch.sum(ea * eb).item()), 4)

        if self.clip_model is not None:
            ca = self._clip_img_emb(a)
            cb = self._clip_img_emb(b)
            out["clip_i_cos"] = round(float(torch.sum(ca * cb).item()), 4)

        # ORB geometric round-trip loop-closure drift (normalized by image diagonal)
        ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
        kpa, desa = self.orb.detectAndCompute(ga, None)
        kpb, desb = self.orb.detectAndCompute(gb, None)
        diag = math.hypot(a.shape[0], a.shape[1])
        if desa is not None and desb is not None and len(kpa) >= 8 and len(kpb) >= 8:
            matches = sorted(self.bf.match(desa, desb), key=lambda m: m.distance)[:64]
            if len(matches) >= 6:
                pts_a = np.float32([kpa[m.queryIdx].pt for m in matches])
                pts_b = np.float32([kpb[m.trainIdx].pt for m in matches])
                disp = np.linalg.norm(pts_b - pts_a, axis=-1)
                out["loop_drift_norm"] = round(float(np.median(disp) / diag), 4)
            else:
                out["loop_drift_norm"] = 0.5
        else:
            out["loop_drift_norm"] = 0.5
        return out

    @torch.no_grad()
    def score_text_alignment(self, img_u8: np.ndarray, prompt_text: str) -> float:
        if self.clip_model is None or not prompt_text.strip():
            return 0.0
        ci = self._clip_img_emb(img_u8)
        ct = self._clip_txt_emb(prompt_text)
        return round(float(torch.sum(ci * ct).item()), 4)

    @torch.no_grad()
    def score_revisit_pairs(
        self, frames_u8: np.ndarray, camera_spec_segments: Sequence[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Score all outbound/inverse round-trip pairs from Bench-4 or Bench-2."""
        T = int(frames_u8.shape[0])
        pair_map: Dict[int, Dict[str, Dict[str, Any]]] = {}
        for seg in camera_spec_segments:
            pid = int(seg.get("pair_index", -1))
            ph = str(seg.get("phase", ""))
            if pid >= 0 and ph in ("outbound", "inverse"):
                pair_map.setdefault(pid, {})[ph] = seg
        pair_scores: List[Dict[str, Any]] = []
        for pid in sorted(pair_map.keys()):
            if "outbound" in pair_map[pid] and "inverse" in pair_map[pid]:
                f_start = max(0, min(int(pair_map[pid]["outbound"]["frame_start"]), T - 1))
                f_end = max(0, min(int(pair_map[pid]["inverse"]["frame_end_exclusive"]) - 1, T - 1))
                sc = self.score_frame_pair(frames_u8[f_start], frames_u8[f_end])
                sc["pair_index"] = pid
                sc["frame_anchor"] = f_start
                sc["frame_revisit"] = f_end
                pair_scores.append(sc)
        if not pair_scores:
            return {"pairs": [], "mean": {}}
        keys = [k for k in pair_scores[0].keys() if k not in ("pair_index", "frame_anchor", "frame_revisit")]
        mean_sc = {k: round(float(np.mean([p[k] for p in pair_scores])), 4) for k in keys}
        # Also track world-origin anchor (frame 0 vs final revisit frame)
        origin_sc = self.score_frame_pair(frames_u8[0], frames_u8[T - 1])
        return {"pairs": pair_scores, "mean": mean_sc, "origin_to_final": origin_sc}
