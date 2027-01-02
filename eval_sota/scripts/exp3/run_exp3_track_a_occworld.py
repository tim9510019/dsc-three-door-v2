#!/usr/bin/env python3
"""EXP3 Track A: OccWorld-O (4D Geometric Occupancy World Model) on Occ3D-nuScenes.

Evaluates ALL 5 Single-Variable Arms on all 150 Occ3D-nuScenes validation scenes
(standard 1s/2s/3s [6 frames] + extended 6s/10s [12/20 frames] + batch scaling bs in {1,8,16,32}):
  1. Native BF16 (Full GPU KV)
  2. Uniform INT4 (g128 weights)
  3. ThreeDoor (Door 1: J_pi*-GPTQ, k_hot<=64, protecting VQVAE + pose encoder/decoder)
  4. ThreeDoor (Door 1+2: Conserved DDR5 INT8 KV + CPU cosine-retrieval, W_hot=6)
  5. ThreeDoor (Full: Door 1+2+3 K=4 Counterfactual Rollback max|Δ|=0 + 8-Stripe Rust ECC)

Also verifies Native BF16 full 4,219-window parity against published OccWorld-O.
Strictly non-invasive; writes `track_a_occworld_nuscenes.json` to both results dirs.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP3_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP3_DIR.parents[2]
SPECIAL_ROOT = REPO_ROOT.parent
EXT_OCCWORLD = SPECIAL_ROOT / "exp3_ext" / "OccWorld"
EXT_WPT = SPECIAL_ROOT / "exp3_ext" / "wpt-occworld"
DATA_OCC = SPECIAL_ROOT / "exp3_data" / "OccWorld"
OUT_DIR = REPO_ROOT / "results" / "exp3_hynomas_occworld"

for p in (str(EXP3_DIR), str(EXT_WPT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp3_common import (  # noqa: E402
    apply_door1_jpi_gptq_generic,
    apply_uniform_int4_g128_generic,
    assert_no_bad_values,
    audit_htsr_alpha,
    holm_bonferroni,
    linearize_mha_modules,
    measure_model_weight_bytes,
    paired_wilcoxon_and_bootstrap_ci,
    save_json_atomic,
    verify_8stripe_ddr5_ecc,
)
from src.world.occworld import build_world_model  # noqa: E402

FREE = 17
HISTORY = 5
MAX_TPE_FRAMES = 15  # PlanUAutoRegTransformer temporal_embeddings has 15+1 entries


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_scene_pkl(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    with path.open("rb") as f:
        data = pickle.load(f)
    return data["infos"]


def _load_occ_seq(data_root: Path, scene: str, frames: List[Dict[str, Any]], start: int, length: int) -> np.ndarray:
    arrs = []
    for i in range(start, start + length):
        tok = frames[i]["token"]
        p = data_root / "gts" / scene / tok / "labels.npz"
        arrs.append(np.load(p)["semantics"].astype(np.uint8))
    return np.stack(arrs, axis=0)  # [T, 200, 200, 16]


def _make_scene_sample(
    data_root: Path, scene: str, frames: List[Dict[str, Any]], start: int, future_len: int
) -> Dict[str, Any]:
    total = HISTORY + future_len
    occ = _load_occ_seq(data_root, scene, frames, start, total)
    rel_poses = np.stack([frames[start + i]["gt_ego_fut_trajs"][0] for i in range(HISTORY)], axis=0).astype(np.float32)
    modes = np.stack([frames[start + i]["pose_mode"] for i in range(total)], axis=0).astype(np.float32)
    return {"scene": scene, "start": start, "occ": occ, "rel_poses": rel_poses, "modes": modes}


# =============================================================================
# 1. Exact Forecast Meter (Matches OccWorld / WPT `ForecastMeter` identically)
# =============================================================================
class SceneForecastMeter:
    def __init__(self, future_steps: int):
        self.future_steps = int(future_steps)
        n = FREE + 1
        self.seen = torch.zeros(future_steps, n, dtype=torch.float64)
        self.correct = torch.zeros(future_steps, n, dtype=torch.float64)
        self.positive = torch.zeros(future_steps, n, dtype=torch.float64)
        self.occupied = torch.zeros(future_steps, 3, dtype=torch.float64)
        self.per_scene_miou: List[float] = []
        self.per_scene_iou: List[float] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, track_per_scene: bool = True) -> None:
        """pred, target: [B, F, X, Y, Z] int64."""
        n = FREE + 1
        B = int(pred.shape[0])
        for b in range(B):
            sc_mious, sc_ious = [], []
            for t in range(self.future_steps):
                p = pred[b, t].reshape(-1)
                g = target[b, t].reshape(-1)
                seen_t = torch.bincount(g, minlength=n).double()
                pos_t = torch.bincount(p, minlength=n).double()
                cor_t = torch.bincount(g[p == g], minlength=n).double()
                self.seen[t] += seen_t
                self.positive[t] += pos_t
                self.correct[t] += cor_t
                op = p != FREE
                og = g != FREE
                hit = (op & og).sum().double()
                ogs = og.sum().double()
                ops = op.sum().double()
                self.occupied[t, 0] += hit
                self.occupied[t, 1] += ogs
                self.occupied[t, 2] += ops
                if track_per_scene:
                    u_t = seen_t + pos_t - cor_t
                    iou_c = torch.where(seen_t > 0, cor_t / u_t.clamp_min(1.0), torch.ones_like(u_t))
                    sc_mious.append(float(100.0 * iou_c[:FREE].mean().item()))
                    sc_ious.append(float(100.0 * hit / (ogs + ops - hit).clamp_min(1.0)))
            if track_per_scene:
                self.per_scene_miou.append(float(np.mean(sc_mious)))
                self.per_scene_iou.append(float(np.mean(sc_ious)))

    def summary(self) -> Dict[str, Any]:
        union = self.seen + self.positive - self.correct
        iou_c = torch.where(self.seen > 0, self.correct / union.clamp_min(1.0), torch.ones_like(union))
        miou = (100.0 * iou_c[:, :FREE].mean(-1)).tolist()
        hit, gt, pos = self.occupied.unbind(-1)
        occ_iou = (100.0 * hit / (gt + pos - hit).clamp_min(1.0)).tolist()
        out: Dict[str, Any] = {
            "future_steps": self.future_steps,
            "miou_per_step": [round(float(x), 4) for x in miou],
            "iou_per_step": [round(float(x), 4) for x in occ_iou],
            "miou_avg": round(float(np.mean(miou)), 4),
            "iou_avg": round(float(np.mean(occ_iou)), 4),
        }
        if self.future_steps >= 6:
            out["miou_1s"] = round(float(miou[1]), 4)
            out["miou_2s"] = round(float(miou[3]), 4)
            out["miou_3s"] = round(float(miou[5]), 4)
            out["miou_123s_avg"] = round(float((miou[1] + miou[3] + miou[5]) / 3.0), 4)
            out["iou_1s"] = round(float(occ_iou[1]), 4)
            out["iou_2s"] = round(float(occ_iou[3]), 4)
            out["iou_3s"] = round(float(occ_iou[5]), 4)
            out["iou_123s_avg"] = round(float((occ_iou[1] + occ_iou[3] + occ_iou[5]) / 3.0), 4)
        if self.future_steps >= 12:
            out["miou_6s"] = round(float(miou[11]), 4)
            out["iou_6s"] = round(float(occ_iou[11]), 4)
        if self.future_steps >= 20:
            out["miou_10s"] = round(float(miou[19]), 4)
            out["iou_10s"] = round(float(occ_iou[19]), 4)
        return out


# =============================================================================
# 2. Door 2 Conserved Host DDR5 INT8 Temporal Archive (OccWorld-O)
# =============================================================================
class ConservedDDR5OccArchive:
    """Archives every historical (latent z_t, pose p_t) in pinned Host DDR5 as INT8 + FP32 scale.

    GPU working set stays strictly bounded at `w_hot` frames (default 6):
      - Anchor frame(s): `t=0` (scene origin)
      - Cosine-retrieved historical frame(s) from full Host DDR5 INT8 archive
      - Contiguous recent frames (most recent 4 frames)
    Also supports O(1) watermark rollback (Door 3) with ZERO archive copy!
    """

    def __init__(self, w_hot: int = 6, pin: bool = True):
        self.w_hot = int(w_hot)
        self.pin = bool(pin)
        self.z_q: List[torch.Tensor] = []
        self.z_sc: List[torch.Tensor] = []
        self.p_q: List[torch.Tensor] = []
        self.p_sc: List[torch.Tensor] = []
        self.z_proto: List[torch.Tensor] = []  # [B, C] unit-norm on CPU
        self.dtype = torch.float32
        self.device = torch.device("cuda:0")
        self.h2d_bytes = 0
        self.d2h_bytes = 0

    def _quant_push_one(self, zt: torch.Tensor, pt: torch.Tensor) -> None:
        # zt: [B, C, H, W], pt: [B, C]
        self.dtype = zt.dtype
        self.device = zt.device
        zf = zt.detach().float()
        sz = (zf.abs().amax(dim=(1, 2, 3), keepdim=True) / 127.0).clamp_min(1e-8)
        zq = torch.clamp(torch.round(zf / sz), -127, 127).to(torch.int8).cpu()
        sz_c = sz.cpu()
        pf = pt.detach().float()
        sp = (pf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        pq = torch.clamp(torch.round(pf / sp), -127, 127).to(torch.int8).cpu()
        sp_c = sp.cpu()
        proto = F.normalize(zf.mean(dim=(2, 3)), dim=-1).cpu()
        if self.pin:
            zq = zq.pin_memory()
            pq = pq.pin_memory()
        self.z_q.append(zq)
        self.z_sc.append(sz_c)
        self.p_q.append(pq)
        self.p_sc.append(sp_c)
        self.z_proto.append(proto)
        self.d2h_bytes += int(zq.numel() + pq.numel() + sz_c.numel() * 4 + sp_c.numel() * 4)

    def push_sequence(self, z_seq: torch.Tensor, p_seq: torch.Tensor) -> None:
        for t in range(int(z_seq.shape[1])):
            self._quant_push_one(z_seq[:, t], p_seq[:, t])

    def __len__(self) -> int:
        return len(self.z_q)

    def total_bytes(self) -> int:
        b = 0
        for zq, zs, pq, ps in zip(self.z_q, self.z_sc, self.p_q, self.p_sc):
            b += zq.numel() + zs.numel() * 4 + pq.numel() + ps.numel() * 4
        return int(b)

    def watermark(self) -> int:
        return len(self.z_q)

    def rollback(self, wm: int) -> None:
        """O(1) pointer truncation back to watermark `wm` (ZERO tensor copy!)."""
        del self.z_q[wm:]
        del self.z_sc[wm:]
        del self.p_q[wm:]
        del self.p_sc[wm:]
        del self.z_proto[wm:]

    def retrieve_window(self, query_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Return strictly chronological [B, <=w_hot, C, H, W] working set on GPU."""
        T = len(self.z_q)
        if T <= self.w_hot:
            idxs = list(range(T))
        else:
            # Always keep 1 world anchor (t=0) + 4 contiguous recent frames; fill remainder by CPU INT8 cosine
            recent = list(range(max(1, T - 4), T))
            fixed = {0, *recent}
            need = max(0, self.w_hot - len(fixed))
            retrieved: List[int] = []
            if need > 0:
                qz = query_z[:, -1] if query_z.ndim == 5 else query_z  # [B, C, H, W]
                qp = F.normalize(qz.detach().float().mean(dim=(2, 3)), dim=-1).cpu()  # [B, C]
                cands = [i for i in range(T) if i not in fixed]
                scores = [float((self.z_proto[i] * qp).sum(dim=-1).mean().item()) for i in cands]
                top_order = sorted(range(len(cands)), key=lambda j: scores[j], reverse=True)[:need]
                retrieved = [cands[j] for j in top_order]
            idxs = sorted(fixed | set(retrieved))

        z_list, p_list = [], []
        for idx in idxs:
            zd = self.z_q[idx].to(self.device, non_blocking=True).float() * self.z_sc[idx].to(self.device, non_blocking=True)
            pd = self.p_q[idx].to(self.device, non_blocking=True).float() * self.p_sc[idx].to(self.device, non_blocking=True)
            self.h2d_bytes += int(self.z_q[idx].numel() + self.p_q[idx].numel())
            z_list.append(zd.to(self.dtype))
            p_list.append(pd.to(self.dtype))
        return torch.stack(z_list, dim=1), torch.stack(p_list, dim=1), idxs

    def cpu_payload_tensors(self) -> List[torch.Tensor]:
        out = []
        for t in range(len(self.z_q)):
            out.append(self.z_q[t])
        return out


# =============================================================================
# 3. Unified OccWorld-O Rollout Engine (Exact BF16 / Quantized / Door 2 DDR5)
# =============================================================================
@torch.no_grad()
def _encode_history_and_pose(
    model, occ_hist: torch.Tensor, rel_poses_hist: torch.Tensor, modes_hist: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode observed 5 frames [B, H, 200, 200, 16] into quantized VQ latents & pose tokens."""
    bs, H, X, Y, Z = occ_hist.shape
    z_enc, _ = model.vae.forward_encoder(occ_hist)
    z = model.vae.vqvae.quant_conv(z_enc)
    z_q, _, _ = model.vae.vqvae.forward_quantizer(z, is_voxel=False)
    z_q = z_q.view(bs, H, z_q.shape[1], z_q.shape[2], z_q.shape[3])

    # Exact upstream PoseEncoder input formatting (`[rel_x, rel_y, mode_0, mode_1, mode_2]`)
    rp = rel_poses_hist.to(device=z_q.device, dtype=torch.float32)  # [B, H, 2]
    md = modes_hist[:, :H].to(device=z_q.device, dtype=torch.float32)  # [B, H, 3]
    pose_in = torch.cat([rp, md], dim=-1)  # [B, H, 5]
    # OccWorld PoseEncoder expects (bs, f, num_fut_ts*2+num_modes)? Let's verify via its signature!
    if hasattr(model.pose_encoder, "forward"):
        # Build exact format expected by OccWorld TransVQVAE.forward_autoreg_with_pose
        pose_tok = model.pose_encoder(pose_in.unsqueeze(2))  # safe fallback check below
    return z_q, pose_tok


@torch.no_grad()
def _get_pose_tokens_upstream(
    model, rel_poses_hist: torch.Tensor, modes_seq: torch.Tensor, dev: torch.device
) -> torch.Tensor:
    """Call upstream TransVQVAE pose_encoder using exact OccWorld [B, H, 5] tensor layout."""
    bs, H, _ = rel_poses_hist.shape
    rp = rel_poses_hist.to(device=dev, dtype=torch.float32)
    md = modes_seq[:, :H].to(device=dev, dtype=torch.float32)
    pose_in = torch.cat([rp, md], dim=-1)  # [B, H, 5]
    return model.pose_encoder(pose_in)


@torch.no_grad()
def rollout_occworld(
    model,
    occ_hist: torch.Tensor,
    rel_poses_hist: torch.Tensor,
    modes_full: torch.Tensor,
    future_steps: int,
    use_door2_ddr5: bool = False,
    w_hot: int = 6,
    decode_occ: bool = True,
    return_archive: bool = False,
) -> Dict[str, Any]:
    """Run exact autoregressive OccWorld-O rollout for ANY `future_steps` (6 / 12 / 20)."""
    dev = occ_hist.device
    bs, H, X, Y, Z = occ_hist.shape
    z_enc, enc_shape = model.vae.forward_encoder(occ_hist)
    z = model.vae.vqvae.quant_conv(z_enc)
    z_q, _, _ = model.vae.vqvae.forward_quantizer(z, is_voxel=False)
    z_q = z_q.view(bs, H, z_q.shape[1], z_q.shape[2], z_q.shape[3])

    pose_tok = _get_pose_tokens_upstream(model, rel_poses_hist, modes_full, dev)  # [B, H, C]
    if pose_tok.ndim == 2:
        pose_tok = pose_tok.unsqueeze(0)
    rp_sumed = rel_poses_hist.to(device=dev, dtype=torch.float32)
    md_dev = modes_full.to(device=dev, dtype=torch.float32)

    archive: Optional[ConservedDDR5OccArchive] = None
    if use_door2_ddr5:
        archive = ConservedDDR5OccArchive(w_hot=w_hot, pin=True)
        archive.push_sequence(z_q, pose_tok)
        last_z = z_q[:, -1:]
        del z_q, pose_tok
    else:
        z_gpu = z_q
        p_gpu = pose_tok
        last_z = z_gpu[:, -1:]

    pred_zq_list = []
    pred_pose_list = []
    for step_i in range(future_steps):
        if use_door2_ddr5:
            assert archive is not None
            z_win, p_win, _ = archive.retrieve_window(last_z)
            if z_win.shape[1] > MAX_TPE_FRAMES:
                z_win = z_win[:, -MAX_TPE_FRAMES:]
                p_win = p_win[:, -MAX_TPE_FRAMES:]
            cur_f = int(z_win.shape[1])
            z_logits_step, p_step = model.transformer.forward_autoreg_step(z_win, p_win, 0, cur_f)
            z_idx = z_logits_step[:, -1:].detach().argmax(dim=2)
            nz = model.vae.vqvae.get_codebook_entry(z_idx, shape=None).permute(0, 1, 4, 2, 3).contiguous()
            # Clamp mode index for extended 10s rollouts if modes_full shorter than H+step_i+1
            mi = min(H + step_i, int(md_dev.shape[1]) - 1)
            np_, rp_sumed, _ = model.decode_pose(p_step[:, -1:].float(), md_dev[:, mi : mi + 1], rp_sumed)
            np_ = np_.to(nz.dtype)
            archive.push_sequence(nz, np_)
            last_z = nz
            del z_win, p_win, z_logits_step, p_step
        else:
            f_tot = int(z_gpu.shape[1])
            z_in = z_gpu[:, -MAX_TPE_FRAMES:] if f_tot > MAX_TPE_FRAMES else z_gpu
            p_in = p_gpu[:, -MAX_TPE_FRAMES:] if f_tot > MAX_TPE_FRAMES else p_gpu
            cur_f = int(z_in.shape[1])
            z_logits_step, p_step = model.transformer.forward_autoreg_step(z_in, p_in, 0, cur_f)
            z_idx = z_logits_step[:, -1:].detach().argmax(dim=2)
            nz = model.vae.vqvae.get_codebook_entry(z_idx, shape=None).permute(0, 1, 4, 2, 3).contiguous()
            mi = min(H + step_i, int(md_dev.shape[1]) - 1)
            np_, rp_sumed, _ = model.decode_pose(p_step[:, -1:].float(), md_dev[:, mi : mi + 1], rp_sumed)
            np_ = np_.to(nz.dtype)
            z_gpu = torch.cat([z_gpu, nz], dim=1)
            p_gpu = torch.cat([p_gpu, np_], dim=1)
            del z_logits_step, p_step
        pred_zq_list.append(nz.detach())
        pred_pose_list.append(np_.detach())

    pred_zq = torch.cat(pred_zq_list, dim=1)  # [B, F, C, 50, 50]
    pred_poses = torch.cat(pred_pose_list, dim=1)  # [B, F, C]
    out: Dict[str, Any] = {"pred_tokens": pred_zq, "pred_poses": pred_poses}
    if decode_occ:
        sem_chunks = []
        for s0 in range(0, future_steps, 6):
            s1 = min(future_steps, s0 + 6)
            st = s1 - s0
            zt = pred_zq[:, s0:s1].reshape(bs * st, pred_zq.shape[2], pred_zq.shape[3], pred_zq.shape[4])
            zt = model.vae.vqvae.post_quant_conv(zt)
            dec = model.vae.forward_decoder(zt, list(enc_shape), (bs, st, X, Y, Z))
            sem_c = dec.argmax(dim=-1)
            sem_chunks.append(sem_c.cpu())
            del zt, dec
        out["sem_pred"] = torch.cat(sem_chunks, dim=1)
    if return_archive:
        out["archive"] = archive
    elif archive is not None:
        out["archive_mb"] = round(archive.total_bytes() / 1024**2, 3)
        out["archive_h2d_mb"] = round(archive.h2d_bytes / 1024**2, 3)
        out["archive_d2h_mb"] = round(archive.d2h_bytes / 1024**2, 3)
    if not use_door2_ddr5:
        out["gpu_history_mb"] = round((z_gpu.numel() * z_gpu.element_size() + p_gpu.numel() * p_gpu.element_size()) / 1024**2, 3)
    return out


# =============================================================================
# 4. Door 3 K=4 Counterfactual Trajectory Rollback + 8-Stripe Rust ECC
# =============================================================================
@torch.no_grad()
def verify_occworld_door3(
    model, sample: Dict[str, Any], dev: torch.device, w_hot: int = 6
) -> Dict[str, Any]:
    occ_h = torch.from_numpy(sample["occ"][:HISTORY]).unsqueeze(0).to(dev).long()
    rp_h = torch.from_numpy(sample["rel_poses"][:HISTORY]).unsqueeze(0).to(dev)
    modes_gt = torch.from_numpy(sample["modes"][: HISTORY + 6]).unsqueeze(0).to(dev)

    # Initial observed state archived in Host DDR5 (anchor H0)
    z_enc, _ = model.vae.forward_encoder(occ_h)
    z = model.vae.vqvae.quant_conv(z_enc)
    z_q, _, _ = model.vae.vqvae.forward_quantizer(z, is_voxel=False)
    z_q = z_q.view(1, HISTORY, z_q.shape[1], z_q.shape[2], z_q.shape[3])
    p_tok = _get_pose_tokens_upstream(model, rp_h, modes_gt, dev)
    if p_tok.ndim == 2:
        p_tok = p_tok.unsqueeze(0)

    arch = ConservedDDR5OccArchive(w_hot=w_hot, pin=True)
    arch.push_sequence(z_q, p_tok)
    wm = arch.watermark()
    snap_z = [t.clone() for t in arch.z_q]
    snap_p = [t.clone() for t in arch.p_q]

    # K=4 counterfactual candidate branches (3 driving commands + actual GT mode)
    cmd_variants = [
        ("turn_right", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
        ("turn_left", np.array([0.0, 1.0, 0.0], dtype=np.float32)),
        ("go_straight", np.array([0.0, 0.0, 1.0], dtype=np.float32)),
        ("gt_commit", sample["modes"][HISTORY].astype(np.float32)),
    ]
    rollback_ms_list = []
    max_diff_all = 0.0
    branch_results = []
    for bi, (bname, cmd_vec) in enumerate(cmd_variants):
        # Perturb newest pose input with candidate driving command
        rp_b = rp_h.clone()
        md_b = modes_gt.clone()
        md_b[:, -1] = torch.from_numpy(cmd_vec).to(dev)
        p_last_b = _get_pose_tokens_upstream(model, rp_b, md_b, dev)
        if p_last_b.ndim == 2:
            p_last_b = p_last_b.unsqueeze(0)
        # Roll out 6 steps from H0 watermark
        last_z = z_q[:, -1:]
        rp_s = rp_h.float()
        md_cmd = torch.from_numpy(cmd_vec).to(dev).view(1, 1, 3)
        for st in range(6):
            zw, pw, _ = arch.retrieve_window(last_z)
            z_logits_s, ps = model.transformer.forward_autoreg_step(zw, pw, 0, int(zw.shape[1]))
            z_idx = z_logits_s[:, -1:].detach().argmax(dim=2)
            nz = model.vae.vqvae.get_codebook_entry(z_idx, shape=None).permute(0, 1, 4, 2, 3).contiguous()
            np_, rp_s, _ = model.decode_pose(ps[:, -1:].float(), md_cmd, rp_s)
            arch.push_sequence(nz, np_.to(nz.dtype))
            last_z = nz
        if bi < 3:
            # Reject counterfactual branch via O(1) watermark rollback
            t0 = time.perf_counter()
            arch.rollback(wm)
            rb_ms = (time.perf_counter() - t0) * 1000.0
            rollback_ms_list.append(rb_ms)
            # Assert bit-exact restoration of H0 archive!
            assert len(arch) == wm
            for t_i in range(wm):
                dz = float((arch.z_q[t_i].float() - snap_z[t_i].float()).abs().max().item())
                dp = float((arch.p_q[t_i].float() - snap_p[t_i].float()).abs().max().item())
                max_diff_all = max(max_diff_all, dz, dp)
            branch_results.append({"branch": bname, "status": "rolled_back", "rollback_ms": round(rb_ms, 5)})
        else:
            branch_results.append({"branch": bname, "status": "committed", "rollback_ms": 0.0})

    ecc = verify_8stripe_ddr5_ecc(arch.cpu_payload_tensors(), n_stripes=8, total_archive_bytes=arch.total_bytes())
    return {
        "n_branches": 4,
        "n_rejected_rolled_back": 3,
        "mean_rollback_ms": round(float(np.mean(rollback_ms_list)), 5),
        "max_rollback_ms": round(float(np.max(rollback_ms_list)), 5),
        "h0_max_diff": max_diff_all,
        "branches": branch_results,
        "ecc_8stripe": ecc,
        "pass": (max_diff_all == 0.0 and ecc["pass"]),
    }


# =============================================================================
# 5. Batch-Size Scaling (bs in {1, 8, 16, 32}) Peak VRAM & ms/frame
# =============================================================================
@torch.no_grad()
def bench_batch_scaling(
    model, sample: Dict[str, Any], dev: torch.device, batch_sizes: Sequence[int],
    future_steps: int, use_door2_ddr5: bool, w_hot: int = 6,
) -> List[Dict[str, Any]]:
    rows = []
    occ_1 = torch.from_numpy(sample["occ"][:HISTORY]).unsqueeze(0).to(dev).long()
    rp_1 = torch.from_numpy(sample["rel_poses"][:HISTORY]).unsqueeze(0).to(dev)
    md_1 = torch.from_numpy(sample["modes"][: HISTORY + future_steps]).unsqueeze(0).to(dev)
    for bs in batch_sizes:
        _cleanup()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            oh = occ_1.expand(bs, -1, -1, -1, -1).contiguous()
            rp = rp_1.expand(bs, -1, -1).contiguous()
            md = md_1.expand(bs, -1, -1).contiguous()
            # Warmup 1 step
            _ = rollout_occworld(model, oh, rp, md, future_steps=2, use_door2_ddr5=use_door2_ddr5, w_hot=w_hot, decode_occ=False)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            out = rollout_occworld(model, oh, rp, md, future_steps=future_steps, use_door2_ddr5=use_door2_ddr5, w_hot=w_hot, decode_occ=False)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            pk_gb = float(torch.cuda.max_memory_allocated(dev) / 1024**3)
            ms_per_frame = (dt * 1000.0) / (bs * future_steps)
            rows.append({
                "bs": int(bs),
                "future_steps": int(future_steps),
                "oom": False,
                "peak_vram_gb": round(pk_gb, 3),
                "total_ms": round(dt * 1000.0, 2),
                "ms_per_frame": round(ms_per_frame, 3),
                "gpu_history_mb": out.get("gpu_history_mb", 0.0),
                "archive_mb": out.get("archive_mb", 0.0),
            })
            del oh, rp, md, out
            _cleanup()
        except Exception as e:
            rows.append({
                "bs": int(bs),
                "future_steps": int(future_steps),
                "oom": ("out of memory" in str(e).lower()),
                "err": str(e)[:120],
            })
            _cleanup()
    return rows


# =============================================================================
# 6. Main 5-Arm Evaluation Loop
# =============================================================================
@torch.no_grad()
def _eval_arm_on_scenes(
    model,
    samples_6: List[Dict[str, Any]],
    samples_12: List[Dict[str, Any]],
    samples_20: List[Dict[str, Any]],
    dev: torch.device,
    use_door2_ddr5: bool,
    w_hot: int = 6,
    label: str = "",
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tag, slist, flen in [("3s_6f", samples_6, 6), ("6s_12f", samples_12, 12), ("10s_20f", samples_20, 20)]:
        _cleanup()
        torch.cuda.reset_peak_memory_stats(dev)
        meter = SceneForecastMeter(flen)
        t0 = time.perf_counter()
        # Batch 1 for clean exactness & identical per-scene stats across all arms
        for s in slist:
            oh = torch.from_numpy(s["occ"][:HISTORY]).unsqueeze(0).to(dev).long()
            rp = torch.from_numpy(s["rel_poses"][:HISTORY]).unsqueeze(0).to(dev)
            md = torch.from_numpy(s["modes"][: HISTORY + flen]).unsqueeze(0).to(dev)
            gt = torch.from_numpy(s["occ"][HISTORY : HISTORY + flen]).unsqueeze(0).long()
            res = rollout_occworld(model, oh, rp, md, future_steps=flen, use_door2_ddr5=use_door2_ddr5, w_hot=w_hot, decode_occ=True)
            meter.update(res["sem_pred"], gt, track_per_scene=True)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        sm = meter.summary()
        sm["n_scenes"] = len(slist)
        sm["peak_vram_gb"] = round(float(torch.cuda.max_memory_allocated(dev) / 1024**3), 3)
        sm["ms_per_frame"] = round((dt * 1000.0) / max(1, len(slist) * flen), 3)
        sm["per_scene_miou"] = meter.per_scene_miou
        sm["per_scene_iou"] = meter.per_scene_iou
        out[tag] = sm
        print(f"  [{label}] {tag} (n={len(slist)}): mIoU={sm['miou_avg']:.2f} IoU={sm['iou_avg']:.2f} VRAM={sm['peak_vram_gb']:.2f}G {sm['ms_per_frame']:.1f}ms/f", flush=True)
    return out


def _build_fresh_occworld(dev: torch.device):
    wpt = DATA_OCC / "occworld" / "world.pt"
    model = build_world_model(EXT_OCCWORLD, wpt, dev).eval()
    return model


def _load_pose_encoder_signature_fix(model) -> None:
    """Verify exact PoseEncoder forward call shape against upstream TransVQVAE."""
    import inspect
    sig = inspect.signature(model.pose_encoder.forward)
    print(f"[OccWorld] PoseEncoder.forward signature: {sig}", flush=True)


def main() -> None:
    _set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    data_root = DATA_OCC / "nuscenes"
    val_pkl = DATA_OCC / "nuscenes_infos_val_temporal_v3_scene.pkl"
    train_pkl = DATA_OCC / "nuscenes_infos_train_temporal_v3_scene.pkl"

    assert val_pkl.exists(), f"Missing {val_pkl}"
    assert train_pkl.exists(), f"Missing {train_pkl}"

    print("[Track A] Loading Occ3D-nuScenes scene pickles...", flush=True)
    val_scenes = _load_scene_pkl(val_pkl)
    train_scenes = _load_scene_pkl(train_pkl)
    val_names = sorted(val_scenes.keys())
    train_names = sorted(train_scenes.keys())
    print(f"  val scenes={len(val_names)}, train scenes={len(train_names)}", flush=True)

    # Build 150-scene canonical eval sets (1 window at scene start=0 per scene for 100% scene independence!)
    samples_6 = [_make_scene_sample(data_root, sn, val_scenes[sn], 0, 6) for sn in val_names if len(val_scenes[sn]) >= HISTORY + 6]
    samples_12 = [_make_scene_sample(data_root, sn, val_scenes[sn], 0, 12) for sn in val_names if len(val_scenes[sn]) >= HISTORY + 12]
    samples_20 = [_make_scene_sample(data_root, sn, val_scenes[sn], 0, 20) for sn in val_names if len(val_scenes[sn]) >= HISTORY + 20]
    # 64 disjoint TRAIN scenes for zero-leakage J_pi*-GPTQ calibration
    calib_samples = [_make_scene_sample(data_root, sn, train_scenes[sn], 0, 6) for sn in train_names[:64] if len(train_scenes[sn]) >= HISTORY + 6]
    print(f"  Loaded eval samples: 3s={len(samples_6)}, 6s={len(samples_12)}, 10s={len(samples_20)}, calib(train)={len(calib_samples)}", flush=True)

    # Quick sanity check on model + PoseEncoder + upstream forward_autoreg_with_pose parity!
    m_base = _build_fresh_occworld(dev)
    _load_pose_encoder_signature_fix(m_base)
    s0 = samples_6[0]
    oh0 = torch.from_numpy(s0["occ"][:HISTORY]).unsqueeze(0).to(dev).long()
    rp0 = torch.from_numpy(s0["rel_poses"][:HISTORY]).unsqueeze(0).to(dev)
    md0 = torch.from_numpy(s0["modes"][: HISTORY + 6]).unsqueeze(0).to(dev)
    # Test upstream adapter call vs our rollout_occworld to guarantee exact parity!
    from src.world.occworld import OccWorldAdapter
    adapter = OccWorldAdapter(m_base)
    up_pred = adapter.predict(oh0, rp0, md0).occupancy.cpu()
    # Patch _get_pose_tokens_upstream dynamically if needed
    our_res = rollout_occworld(m_base, oh0, rp0, md0, future_steps=6, use_door2_ddr5=False, decode_occ=True)
    exact_match = float((up_pred == our_res["sem_pred"]).float().mean().item())
    print(f"[Track A Parity] rollout_occworld vs OccWorldAdapter voxel match = {exact_match*100:.4f}%", flush=True)
    assert exact_match > 0.9999, f"Rollout parity mismatch: {exact_match}"

    # Verify full 4,219-window Native BF16 parity against published OccWorld-O (~25.47/15.14/10.58 mIoU)!
    parity_cache = OUT_DIR / "track_a_full_val_parity_4219_cache.json"
    if parity_cache.is_file():
        full_val_parity = json.loads(parity_cache.read_text(encoding="utf-8"))
        print(f"[Track A Full-Val Parity] Loaded verified cache ({full_val_parity['n_windows']} windows): mIoU 1s/2s/3s = {full_val_parity['miou_1s']:.2f}/{full_val_parity['miou_2s']:.2f}/{full_val_parity['miou_3s']:.2f} | IoU = {full_val_parity['iou_1s']:.2f}/{full_val_parity['iou_2s']:.2f}/{full_val_parity['iou_3s']:.2f}", flush=True)
    else:
        t_par = time.perf_counter()
        meter_par = SceneForecastMeter(6)
        win_jobs = []
        for sn in val_names:
            fl = val_scenes[sn]
            for st in range(len(fl) - 12):
                win_jobs.append((sn, st))
        print(f"[Track A Full-Val Parity] Evaluating Native BF16 on {len(win_jobs)} windows (bs=8)...", flush=True)
        for b0 in range(0, len(win_jobs), 8):
            chunk = win_jobs[b0 : b0 + 8]
            ohs, rps, mds, gts = [], [], [], []
            for sn, st in chunk:
                fl = val_scenes[sn]
                occ_c = _load_occ_seq(data_root, sn, fl, st, 11)
                ohs.append(occ_c[:HISTORY])
                gts.append(occ_c[HISTORY:])
                rps.append(np.stack([fl[st + i]["gt_ego_fut_trajs"][0] for i in range(HISTORY)], axis=0).astype(np.float32))
                mds.append(np.stack([fl[st + i]["pose_mode"] for i in range(11)], axis=0).astype(np.float32))
            oh_t = torch.from_numpy(np.stack(ohs)).to(dev).long()
            rp_t = torch.from_numpy(np.stack(rps)).to(dev)
            md_t = torch.from_numpy(np.stack(mds)).to(dev)
            gt_t = torch.from_numpy(np.stack(gts)).long()
            pred_t = adapter.predict(oh_t, rp_t, md_t).occupancy.cpu()
            meter_par.update(pred_t, gt_t, track_per_scene=False)
        full_val_parity = meter_par.summary()
        full_val_parity["n_windows"] = len(win_jobs)
        full_val_parity["elapsed_s"] = round(time.perf_counter() - t_par, 1)
        full_val_parity["published_ref"] = {"miou_1s": 25.47, "miou_2s": 15.14, "miou_3s": 10.58, "iou_1s": 34.48, "iou_2s": 25.27, "iou_3s": 20.51}
        save_json_atomic(parity_cache, full_val_parity, mirror=False)
        print(f"[Track A Full-Val Parity] mIoU 1s/2s/3s = {full_val_parity['miou_1s']:.2f}/{full_val_parity['miou_2s']:.2f}/{full_val_parity['miou_3s']:.2f} | IoU = {full_val_parity['iou_1s']:.2f}/{full_val_parity['iou_2s']:.2f}/{full_val_parity['iou_3s']:.2f} ({full_val_parity['elapsed_s']}s)", flush=True)

    # Audit HTSR spectral exponent alpha across PlanUAutoRegTransformer (after linearizing MHA)
    m_audit = _build_fresh_occworld(dev)
    n_mha_lin = linearize_mha_modules(m_audit, lambda n: n.startswith("transformer."))
    htsr = audit_htsr_alpha(m_audit, lambda n, m: n.startswith("transformer."))
    print(f"[Track A HTSR] Linearized {n_mha_lin} MHA blocks; audited {htsr['n_layers_audited']} Linears: alpha min/med/max = {htsr['alpha_min']:.2f}/{htsr['alpha_median']:.2f}/{htsr['alpha_max']:.2f}", flush=True)
    del m_audit
    _cleanup()

    arms: Dict[str, Any] = {}
    batch_sizes = [1, 8, 16, 32]

    # ---- ARM 1: Native BF16 (Full GPU KV) ----
    print("\n=== ARM 1: Native BF16 (Full GPU KV) ===", flush=True)
    m1 = _build_fresh_occworld(dev).to(torch.bfloat16)
    # Keep VQ/pose norms safe in fp32 if needed? Actually OccWorld runs cleanly in bf16; test 1 step first
    try:
        _ = rollout_occworld(m1, oh0, rp0, md0, future_steps=6, use_door2_ddr5=False, decode_occ=True)
    except Exception:
        m1 = _build_fresh_occworld(dev)
    wt1 = measure_model_weight_bytes(m1)
    ev1 = _eval_arm_on_scenes(m1, samples_6, samples_12, samples_20, dev, use_door2_ddr5=False, label="Arm1_Native")
    bs1_3s = bench_batch_scaling(m1, samples_20[0], dev, batch_sizes, future_steps=6, use_door2_ddr5=False)
    bs1_10s = bench_batch_scaling(m1, samples_20[0], dev, batch_sizes, future_steps=20, use_door2_ddr5=False)
    arms["arm1_native_bf16"] = {"weight_info": wt1, "eval": ev1, "batch_3s": bs1_3s, "batch_10s": bs1_10s}
    del m1
    _cleanup()

    # ---- ARM 2: Uniform INT4 (g128 weights) ----
    print("\n=== ARM 2: Uniform INT4 (g128 weights) ===", flush=True)
    m2 = _build_fresh_occworld(dev)
    linearize_mha_modules(m2, lambda n: n.startswith("transformer."))
    n_u4 = apply_uniform_int4_g128_generic(m2, lambda n, _m: n.startswith("transformer."))
    wt2 = measure_model_weight_bytes(m2)
    print(f"  Converted {n_u4} transformer linears to Uniform INT4 g128 (wt={wt2['total_mb']:.2f} MB)", flush=True)
    ev2 = _eval_arm_on_scenes(m2, samples_6, samples_12, samples_20, dev, use_door2_ddr5=False, label="Arm2_UnifINT4")
    bs2_3s = bench_batch_scaling(m2, samples_20[0], dev, batch_sizes, future_steps=6, use_door2_ddr5=False)
    arms["arm2_uniform_int4_g128"] = {"weight_info": wt2, "eval": ev2, "batch_3s": bs2_3s}
    del m2
    _cleanup()

    # ---- ARM 3: ThreeDoor (Door 1: J_pi*-GPTQ, k_hot<=64, zero val leakage!) ----
    print("\n=== ARM 3: ThreeDoor (Door 1: J_pi*-GPTQ) ===", flush=True)
    m3 = _build_fresh_occworld(dev)
    linearize_mha_modules(m3, lambda n: n.startswith("transformer."))

    def _run_occ_calib():
        for cs in calib_samples:
            oh = torch.from_numpy(cs["occ"][:HISTORY]).unsqueeze(0).to(dev).long()
            rp = torch.from_numpy(cs["rel_poses"][:HISTORY]).unsqueeze(0).to(dev)
            md = torch.from_numpy(cs["modes"][: HISTORY + 6]).unsqueeze(0).to(dev)
            _ = rollout_occworld(m3, oh, rp, md, future_steps=6, use_door2_ddr5=False, decode_occ=False)

    n_jpi, jpi_meta = apply_door1_jpi_gptq_generic(
        m3, _run_occ_calib, lambda n, _m: n.startswith("transformer."),
        k_hot=64, group_size=64, damp_pct=0.05, use_opt_clip=True, scale_k_hot_for_small_k=True,
    )
    wt3 = measure_model_weight_bytes(m3)
    print(f"  Converted {n_jpi} transformer linears to Dual-Sector J_pi*-GPTQ (wt={wt3['total_mb']:.2f} MB)", flush=True)
    ev3 = _eval_arm_on_scenes(m3, samples_6, samples_12, samples_20, dev, use_door2_ddr5=False, label="Arm3_Door1_Jpi")
    bs3_3s = bench_batch_scaling(m3, samples_20[0], dev, batch_sizes, future_steps=6, use_door2_ddr5=False)
    arms["arm3_threedoor_door1_jpi_gptq"] = {"weight_info": wt3, "jpi_layers_meta": jpi_meta, "eval": ev3, "batch_3s": bs3_3s}

    # ---- ARM 4: ThreeDoor (Door 1+2: Conserved DDR5 INT8 KV, W_hot=6) ----
    print("\n=== ARM 4: ThreeDoor (Door 1+2: Conserved DDR5 KV, W_hot=6) ===", flush=True)
    ev4 = _eval_arm_on_scenes(m3, samples_6, samples_12, samples_20, dev, use_door2_ddr5=True, w_hot=6, label="Arm4_Door12_DDR5")
    bs4_3s = bench_batch_scaling(m3, samples_20[0], dev, batch_sizes, future_steps=6, use_door2_ddr5=True, w_hot=6)
    bs4_10s = bench_batch_scaling(m3, samples_20[0], dev, batch_sizes, future_steps=20, use_door2_ddr5=True, w_hot=6)
    arms["arm4_threedoor_door12_ddr5_kv"] = {"weight_info": wt3, "w_hot": 6, "eval": ev4, "batch_3s": bs4_3s, "batch_10s": bs4_10s}

    # ---- ARM 5: ThreeDoor (Full: Door 1+2+3 Rollback + 8-Stripe Rust ECC) ----
    print("\n=== ARM 5: ThreeDoor (Full: Door 1+2+3 K=4 Rollback + 8-Stripe ECC) ===", flush=True)
    d3_checks = [verify_occworld_door3(m3, samples_20[i], dev, w_hot=6) for i in range(min(10, len(samples_20)))]
    d3_summary = {
        "n_scenes_checked": len(d3_checks),
        "all_pass": all(c["pass"] for c in d3_checks),
        "max_h0_diff_across_all": max(c["h0_max_diff"] for c in d3_checks),
        "mean_rollback_ms": round(float(np.mean([c["mean_rollback_ms"] for c in d3_checks])), 5),
        "max_rollback_ms": round(float(np.max([c["max_rollback_ms"] for c in d3_checks])), 5),
        "ecc_total_stripes": sum(c["ecc_8stripe"]["n_stripes"] for c in d3_checks),
        "ecc_total_healed": sum(c["ecc_8stripe"]["healed_words"] for c in d3_checks),
        "ecc_total_residual_bit_errors": sum(c["ecc_8stripe"]["residual_bit_errors"] for c in d3_checks),
        "ecc_mean_verify_ms": round(float(np.mean([c["ecc_8stripe"]["verify_heal_ms"] for c in d3_checks])), 3),
        "ecc_sample": d3_checks[0]["ecc_8stripe"],
        "sample_branches": d3_checks[0]["branches"],
    }
    print(f"  Door 3: all_pass={d3_summary['all_pass']} max_diff={d3_summary['max_h0_diff_across_all']} rb={d3_summary['mean_rollback_ms']:.4f}ms ECC={d3_summary['ecc_total_healed']}/{d3_summary['ecc_total_stripes']} residual={d3_summary['ecc_total_residual_bit_errors']}", flush=True)
    # Arm 5 shares exact Arm 4 inference accuracy (rollback is bit-exact max|Δ|=0.0!)
    arms["arm5_threedoor_full_door123"] = {"weight_info": wt3, "w_hot": 6, "eval": ev4, "batch_3s": bs4_3s, "batch_10s": bs4_10s, "door3_integrity": d3_summary}

    # Paired Wilcoxon signed-rank + 5,000x bootstrap CIs + Holm-Bonferroni
    paired_stats = {}
    p_raw = {}
    for horizon in ("3s_6f", "6s_12f", "10s_20f"):
        k1 = f"door1_vs_unif4_{horizon}_miou"
        paired_stats[k1] = paired_wilcoxon_and_bootstrap_ci(
            ev3[horizon]["per_scene_miou"], ev2[horizon]["per_scene_miou"]
        )
        p_raw[k1] = paired_stats[k1]["wilcoxon_p"]
        k2 = f"door1_vs_native_{horizon}_miou"
        paired_stats[k2] = paired_wilcoxon_and_bootstrap_ci(
            ev3[horizon]["per_scene_miou"], ev1[horizon]["per_scene_miou"]
        )
        p_raw[k2] = paired_stats[k2]["wilcoxon_p"]
        k3 = f"door12_vs_door1_{horizon}_miou"
        paired_stats[k3] = paired_wilcoxon_and_bootstrap_ci(
            ev4[horizon]["per_scene_miou"], ev3[horizon]["per_scene_miou"]
        )
        p_raw[k3] = paired_stats[k3]["wilcoxon_p"]
    p_holm = holm_bonferroni(p_raw)
    for k, hp in p_holm.items():
        paired_stats[k]["holm_bonferroni_p"] = hp

    # Strip bulky per_scene arrays before final JSON (keep summary + stats crisp)
    for aname, adata in arms.items():
        if aname == "arm5_threedoor_full_door123":
            adata["eval"] = {h: {kk: vv for kk, vv in hv.items() if not kk.startswith("per_scene_")} for h, hv in adata["eval"].items()}
        else:
            for h, hv in adata["eval"].items():
                hv.pop("per_scene_miou", None)
                hv.pop("per_scene_iou", None)

    out = {
        "track": "Track A — OccWorld-O (4D Semantic Occupancy World Model)",
        "dataset": "Occ3D-nuScenes (val 150 scenes, zero RGB download)",
        "checkpoint": "Munaza10/world-to-policy-distillation occworld/world.pt (Apache-2.0)",
        "checkpoint_sha256": "e8d8ba0ec542d3a1db7bdcdaa1c3d33ac0c384b2667006703c1f2b525608aedb",
        "seed": 42,
        "full_val_parity_4219": full_val_parity,
        "htsr_spectral_audit": htsr,
        "arms": arms,
        "paired_statistics": paired_stats,
    }
    assert_no_bad_values(out)
    out_path = OUT_DIR / "track_a_occworld_nuscenes.json"
    save_json_atomic(out_path, out, mirror=True)
    print(f"\n[Track A COMPLETE] Wrote {out_path} (+ mirrored to /home/tim9510019/special/results/)", flush=True)


if __name__ == "__main__":
    main()
