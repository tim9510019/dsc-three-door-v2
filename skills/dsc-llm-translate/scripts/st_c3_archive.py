#!/usr/bin/env python3
"""Unified 1D/2D/3D Spatio-Temporal CPU INT8 Cold Memory Archive (C3) for Dir 10 VLM.

Stores evicted KV entries beyond GPU C2 capacity in chunked INT8 form on host RAM
alongside compact spatio-temporal metadata:
  - pos_seq   (int32) : 1D strict causal token index (-1 = sentinel pad)
  - frame_uid (int32) : monotonic image/video frame index (-1 for text)
  - local_yx  (int16) : (y_id - t_id, x_id - t_id) within frame/image (overflow-safe)
  - modality  (int8)  : 0=text, 1=image, 2=video

Performs GPU-tiled exact dot-product scoring with:
  1. Per-query Z-score + directional specificity salience weighting (zero-training),
     filtering out boilerplate chat-template control tokens via `query_valid_mask`.
  2. Modality-aware 1D (Text) / 2D (Document/Image) / 3D (Video) Spatio-Temporal
     neighborhood span expansion so multi-patch words, tables, and cross-frame cues
     are recalled atomically.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class SpatioTemporalC3Archive:
    """Chunked per-layer INT8 CPU cold memory bank with 1D/2D/3D spatio-temporal recall."""

    def __init__(self, num_kv_heads: int, head_dim: int) -> None:
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.k_i8_chunks: List[torch.Tensor] = []
        self.k_sc_chunks: List[torch.Tensor] = []
        self.v_i8_chunks: List[torch.Tensor] = []
        self.v_sc_chunks: List[torch.Tensor] = []
        self.pos_chunks: List[torch.Tensor] = []
        self.frame_chunks: List[torch.Tensor] = []
        self.yx_chunks: List[torch.Tensor] = []
        self.mod_chunks: List[torch.Tensor] = []
        self.total_tokens: int = 0
        self._unit_centroids_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def shallow_copy(self) -> "SpatioTemporalC3Archive":
        """Share immutable CPU chunk lists across multi-needle query branches (0 MB extra RAM)."""
        cp = SpatioTemporalC3Archive(self.num_kv_heads, self.head_dim)
        cp.k_i8_chunks = list(self.k_i8_chunks)
        cp.k_sc_chunks = list(self.k_sc_chunks)
        cp.v_i8_chunks = list(self.v_i8_chunks)
        cp.v_sc_chunks = list(self.v_sc_chunks)
        cp.pos_chunks = list(self.pos_chunks)
        cp.frame_chunks = list(self.frame_chunks)
        cp.yx_chunks = list(self.yx_chunks)
        cp.mod_chunks = list(self.mod_chunks)
        cp.total_tokens = self.total_tokens
        cp._unit_centroids_cache = self._unit_centroids_cache
        return cp

    @staticmethod
    def _quantize_int8_per_vec(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(xf / sc).clamp(-127, 127).to(torch.int8)
        return q, sc.bfloat16()

    @torch.no_grad()
    def append_evicted(
        self,
        k_gpu: torch.Tensor,
        v_gpu: torch.Tensor,
        pos_gpu: torch.Tensor,
        frame_gpu: Optional[torch.Tensor] = None,
        yx_gpu: Optional[torch.Tensor] = None,
        mod_gpu: Optional[torch.Tensor] = None,
    ) -> None:
        """Append evicted (B, n_kv, n, D) entries as packed INT8 chunks on CPU."""
        if k_gpu is None or k_gpu.shape[2] == 0:
            return
        b, n_kv, n_ev, _ = k_gpu.shape
        k_q, k_sc = self._quantize_int8_per_vec(k_gpu)
        v_q, v_sc = self._quantize_int8_per_vec(v_gpu)
        kv_q = torch.stack([k_q, v_q], dim=0).detach().cpu().contiguous()
        kv_sc = torch.stack([k_sc, v_sc], dim=0).detach().cpu().contiguous()
        pos_cpu = pos_gpu.to(torch.int32).detach().cpu().contiguous()

        if frame_gpu is None:
            frame_cpu = torch.full((b, n_kv, n_ev), -1, dtype=torch.int32)
        else:
            frame_cpu = frame_gpu.to(torch.int32).detach().cpu().contiguous()

        if yx_gpu is None:
            yx_cpu = torch.zeros((b, n_kv, n_ev, 2), dtype=torch.int16)
        else:
            yx_cpu = yx_gpu.to(torch.int16).detach().cpu().contiguous()

        if mod_gpu is None:
            mod_cpu = torch.zeros((b, n_kv, n_ev), dtype=torch.int8)
        else:
            mod_cpu = mod_gpu.to(torch.int8).detach().cpu().contiguous()

        self.k_i8_chunks.append(kv_q[0])
        self.v_i8_chunks.append(kv_q[1])
        self.k_sc_chunks.append(kv_sc[0])
        self.v_sc_chunks.append(kv_sc[1])
        self.pos_chunks.append(pos_cpu)
        self.frame_chunks.append(frame_cpu)
        self.yx_chunks.append(yx_cpu)
        self.mod_chunks.append(mod_cpu)
        self.total_tokens += int(n_ev)
        self._unit_centroids_cache = None

    @staticmethod
    def _compute_unit_ids(all_pos: torch.Tensor, all_frame: torch.Tensor) -> torch.Tensor:
        """Map visual frames -> frame_uid >= 0 and text tokens -> -(1 + pos // 256)."""
        text_units = -(1 + torch.div(all_pos.clamp(min=0), 256, rounding_mode="floor"))
        return torch.where(all_frame >= 0, all_frame, text_units).to(torch.int64)

    @staticmethod
    def _robust_z_per_head(sc: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Query-length-invariant robust normalization per (B, KV head)."""
        b, n_kv, n_tok = sc.shape
        out = sc.clone()
        stride = max(1, n_tok // 32768)
        for bi in range(b):
            for hi in range(n_kv):
                v = sc[bi, hi][~pad_mask[bi, hi]]
                if v.numel() < 8:
                    continue
                vs = v[::stride].float() if stride > 1 else v.float()
                q50 = torch.quantile(vs, 0.50)
                q95 = torch.quantile(vs, 0.95)
                s0 = ((q95 - q50) / 1.64485).clamp(min=0.25)
                out[bi, hi] = (sc[bi, hi].float() - q50) / s0
        return out.masked_fill(pad_mask, -1e9)

    @staticmethod
    def _aggregate_unit_scores(
        z_norm: torch.Tensor,
        all_unit: torch.Tensor,
        invalid_mask: torch.Tensor,
        top_m: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized O(N log N) unit evidence aggregation across KV heads (0 O(U*N) blowup)."""
        device = z_norm.device
        valid_vals = all_unit[~invalid_mask]
        if valid_vals.numel() == 0:
            empty_u = torch.empty((0,), device=device, dtype=torch.int64)
            empty_f = torch.empty((0,), device=device, dtype=torch.float32)
            return empty_u, empty_f, torch.empty((z_norm.shape[0], z_norm.shape[1], 0), device=device, dtype=torch.int32)

        uniq_u = torch.unique(valid_vals, sorted=True)  # (U,)
        num_u = int(uniq_u.numel())
        b, n_kv, n_tok = z_norm.shape

        u_idx = torch.searchsorted(uniq_u, all_unit).clamp(0, num_u - 1)
        u_eff = torch.where(invalid_mask, torch.full_like(u_idx, num_u), u_idx)
        z_clamped = z_norm.float().clamp(-1e4, 1e4)
        z_quant = torch.round((1e4 - z_clamped) * 1e4).to(torch.int64)
        sort_key = (u_eff.to(torch.int64) << 30) + z_quant

        s_order = torch.argsort(sort_key, dim=2)
        s_u = torch.gather(u_eff, 2, s_order)
        s_z = torch.gather(z_norm.float(), 2, s_order)
        s_inv = torch.gather(invalid_mask, 2, s_order)

        is_start = torch.ones_like(s_u, dtype=torch.bool)
        is_start[:, :, 1:] = s_u[:, :, 1:] != s_u[:, :, :-1]
        pos_idx = torch.arange(n_tok, device=device, dtype=torch.int32).view(1, 1, n_tok).expand(b, n_kv, n_tok)
        start_pos, _ = torch.cummax(torch.where(is_start, pos_idx, torch.zeros_like(pos_idx)), dim=2)
        rank_in_u = pos_idx - start_pos

        cnt_hu = torch.zeros((b, n_kv, num_u), device=device, dtype=torch.int32)
        valid_pos = ~s_inv
        if valid_pos.any():
            su_safe = s_u.clamp(0, num_u - 1)
            cnt_hu.scatter_add_(2, su_safe, valid_pos.to(torch.int32))

        top_mask = valid_pos & (rank_in_u < top_m)
        sum_hu = torch.zeros((b, n_kv, num_u), device=device, dtype=torch.float32)
        top_cnt_hu = torch.zeros((b, n_kv, num_u), device=device, dtype=torch.float32)
        if top_mask.any():
            su_safe = s_u.clamp(0, num_u - 1)
            sum_hu.scatter_add_(2, su_safe, torch.where(top_mask, s_z, torch.zeros_like(s_z)))
            top_cnt_hu.scatter_add_(2, su_safe, top_mask.float())

        has_u = top_cnt_hu > 0
        # Filter 1-3 token vision-boundary control fragments from hijacking unit salience
        min_u_cnt = 4 if int(cnt_hu.max().item()) >= 16 else 1
        if min_u_cnt > 1:
            has_u_real = has_u & (cnt_hu >= min_u_cnt)
            if has_u_real.any():
                has_u = has_u_real
        e_hu = sum_hu / top_cnt_hu.clamp(min=1.0)
        mean_u = (e_hu * has_u.float()).sum(dim=1)[0] / has_u.float().sum(dim=1)[0].clamp(min=1.0)
        max_u = e_hu.masked_fill(~has_u, -1e9).amax(dim=1)[0]
        any_h = has_u.any(dim=1)[0]
        e_u = torch.where(any_h, mean_u + 0.5 * max_u, torch.full_like(mean_u, -1e9))

        if num_u >= 4 and any_h.sum().item() >= 4:
            ev = e_u[any_h]
            med = torch.median(ev)
            mad = torch.median((ev - med).abs()) * 1.4826
            sd = ev.std(unbiased=False) * 0.5
            denom = torch.maximum(mad, sd).clamp(min=0.25)
            e_u_z = torch.where(any_h, (e_u - med) / denom, e_u)
        else:
            e_u_z = e_u
        return uniq_u, e_u_z, cnt_hu

    def _score_cold_tokens(
        self,
        q_gpu: torch.Tensor,
        query_salience_mode: str = "zscore_salience",
        query_valid_mask: Optional[torch.Tensor] = None,
        tile_size: int = 4096,
        out_dtype: torch.dtype = torch.bfloat16,
        col_center_beta: float = 0.0,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Compute chronological sorted scores & metadata across CPU INT8 cold archive."""
        device = q_gpu.device
        b, n_heads, t, d = q_gpu.shape
        n_kv = self.num_kv_heads
        n_rep = n_heads // n_kv

        t_probe = min(t, 192)
        q_slice = q_gpu[:, :, -t_probe:, :]
        if query_valid_mask is not None:
            vm = query_valid_mask
            if vm.ndim == 2:
                vm = vm[0]
            vm = vm[-t_probe:].to(device=device, dtype=torch.bool)
            if vm.any():
                q_slice = q_slice[:, :, vm, :]
        t_eff = int(q_slice.shape[2])

        q_probe_5d = q_slice.to(out_dtype).reshape(b, n_kv, n_rep, t_eff, d)
        q_probe = q_probe_5d.reshape(b, n_kv, n_rep * t_eff, d)
        scale = 1.0 / math.sqrt(float(d))

        if query_salience_mode == "zscore_salience" and t_eff >= 4:
            q_unit = F.normalize(q_probe_5d.float(), dim=-1, eps=1e-6)
            q_mean = F.normalize(q_unit.mean(dim=3, keepdim=True), dim=-1, eps=1e-6)
            w_q = (0.5 + 0.5 * (1.0 - (q_unit * q_mean).sum(dim=-1)).clamp(0.0, 2.0)).reshape(
                b, n_kv, n_rep * t_eff, 1
            )
        else:
            w_q = None

        n_chunks = len(self.k_i8_chunks)
        pos_tiles: List[torch.Tensor] = []
        frame_tiles: List[torch.Tensor] = []
        yx_tiles: List[torch.Tensor] = []
        mod_tiles: List[torch.Tensor] = []

        raw_score_tiles: List[torch.Tensor] = []
        sum_s = torch.zeros((b, n_kv, n_rep * t_eff, 1), device=device, dtype=torch.float32)
        sum_s2 = torch.zeros((b, n_kv, n_rep * t_eff, 1), device=device, dtype=torch.float32)
        valid_tot = torch.zeros((b, n_kv, 1, 1), device=device, dtype=torch.float32)

        cur_k_list: List[torch.Tensor] = []
        cur_s_list: List[torch.Tensor] = []
        cur_p_list: List[torch.Tensor] = []
        cur_f_list: List[torch.Tensor] = []
        cur_y_list: List[torch.Tensor] = []
        cur_m_list: List[torch.Tensor] = []
        cur_n = 0

        def _score_tile() -> None:
            if cur_n == 0:
                return
            k_i8_t = torch.cat(cur_k_list, dim=2) if len(cur_k_list) > 1 else cur_k_list[0]
            k_sc_t = torch.cat(cur_s_list, dim=2) if len(cur_s_list) > 1 else cur_s_list[0]
            pos_t = (torch.cat(cur_p_list, dim=2) if len(cur_p_list) > 1 else cur_p_list[0]).to(device=device)
            frm_t = (torch.cat(cur_f_list, dim=2) if len(cur_f_list) > 1 else cur_f_list[0]).to(device=device)
            yx_t = (torch.cat(cur_y_list, dim=2) if len(cur_y_list) > 1 else cur_y_list[0]).to(device=device)
            mod_t = (torch.cat(cur_m_list, dim=2) if len(cur_m_list) > 1 else cur_m_list[0]).to(device=device)

            k_dt = k_i8_t.to(device=device, dtype=out_dtype) * k_sc_t.to(device=device, dtype=out_dtype)
            sc = torch.matmul(q_probe, k_dt.transpose(-2, -1)).float() * scale

            pos_tiles.append(pos_t)
            frame_tiles.append(frm_t)
            yx_tiles.append(yx_t)
            mod_tiles.append(mod_t)

            if query_salience_mode == "zscore_salience":
                val_m = (pos_t >= 0).unsqueeze(2)
                sc_v = sc.masked_fill(~val_m, 0.0)
                sum_s.add_(sc_v.sum(dim=-1, keepdim=True))
                sum_s2.add_((sc_v * sc_v).sum(dim=-1, keepdim=True))
                valid_tot.add_(val_m.float().sum(dim=-1, keepdim=True))
                raw_score_tiles.append(sc.to(out_dtype))
            else:
                raw_score_tiles.append(sc.amax(dim=2))

        for ci in range(n_chunks):
            c_n = int(self.pos_chunks[ci].shape[2])
            if cur_n > 0 and cur_n + c_n > tile_size:
                _score_tile()
                cur_k_list.clear()
                cur_s_list.clear()
                cur_p_list.clear()
                cur_f_list.clear()
                cur_y_list.clear()
                cur_m_list.clear()
                cur_n = 0
            cur_k_list.append(self.k_i8_chunks[ci])
            cur_s_list.append(self.k_sc_chunks[ci])
            cur_p_list.append(self.pos_chunks[ci])
            cur_f_list.append(self.frame_chunks[ci])
            cur_y_list.append(self.yx_chunks[ci])
            cur_m_list.append(self.mod_chunks[ci])
            cur_n += c_n
        _score_tile()

        all_pos = torch.cat(pos_tiles, dim=2) if len(pos_tiles) > 1 else pos_tiles[0]
        all_frame = torch.cat(frame_tiles, dim=2) if len(frame_tiles) > 1 else frame_tiles[0]
        all_yx = torch.cat(yx_tiles, dim=2) if len(yx_tiles) > 1 else yx_tiles[0]
        all_mod = torch.cat(mod_tiles, dim=2) if len(mod_tiles) > 1 else mod_tiles[0]

        if query_salience_mode == "zscore_salience":
            denom = valid_tot.clamp(min=1.0)
            mu = sum_s / denom
            var = (sum_s2 / denom) - (mu * mu)
            std = torch.sqrt(var.clamp(min=1e-6)).clamp(min=1e-3)
            z_tiles: List[torch.Tensor] = []
            for sc_tile, p_tile in zip(raw_score_tiles, pos_tiles):
                z = (sc_tile.float() - mu) / std
                if col_center_beta > 0.0 and t_eff >= 4:
                    z = z - float(col_center_beta) * z.mean(dim=2, keepdim=True)
                elif w_q is not None:
                    z = z * w_q
                pad_m = (p_tile < 0).unsqueeze(2)
                if pad_m.any():
                    z = z.masked_fill(pad_m, -1e4)
                z_tiles.append(z.amax(dim=2))
            all_sc = torch.cat(z_tiles, dim=2) if len(z_tiles) > 1 else z_tiles[0]
            del raw_score_tiles, z_tiles
        else:
            all_sc = torch.cat(raw_score_tiles, dim=2) if len(raw_score_tiles) > 1 else raw_score_tiles[0]
            del raw_score_tiles

        order = torch.argsort(all_pos, dim=2)
        all_sc = torch.gather(all_sc, 2, order)
        all_pos_sorted = torch.gather(all_pos, 2, order)
        all_frame_sorted = torch.gather(all_frame, 2, order)
        all_mod_sorted = torch.gather(all_mod, 2, order)
        all_yx_sorted = torch.gather(all_yx, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))
        pad_mask = all_pos_sorted < 0
        if pad_mask.any():
            all_sc = all_sc.masked_fill(pad_mask, -1e9)
        return all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask

    @staticmethod
    def _build_dup_mask(all_pos_sorted: torch.Tensor, exclude_pos: Optional[torch.Tensor]) -> torch.Tensor:
        if exclude_pos is None or exclude_pos.numel() == 0:
            return torch.zeros_like(all_pos_sorted, dtype=torch.bool)
        ex = exclude_pos.to(device=all_pos_sorted.device, dtype=torch.int32)
        n_cold = all_pos_sorted.shape[2]
        dup_mask = torch.zeros_like(all_pos_sorted, dtype=torch.bool)
        for s in range(0, n_cold, 8192):
            e = min(n_cold, s + 8192)
            dup_mask[:, :, s:e] = (all_pos_sorted[:, :, s:e].unsqueeze(-1) == ex.unsqueeze(-2)).any(dim=-1)
        return dup_mask

    def _gather_from_raw_idx(self, raw_idx: torch.Tensor, device: torch.device, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_chunks = len(self.k_i8_chunks)
        k_i8_all = torch.cat(self.k_i8_chunks, dim=2) if n_chunks > 1 else self.k_i8_chunks[0]
        k_sc_all = torch.cat(self.k_sc_chunks, dim=2) if n_chunks > 1 else self.k_sc_chunks[0]
        v_i8_all = torch.cat(self.v_i8_chunks, dim=2) if n_chunks > 1 else self.v_i8_chunks[0]
        v_sc_all = torch.cat(self.v_sc_chunks, dim=2) if n_chunks > 1 else self.v_sc_chunks[0]
        pos_all = torch.cat(self.pos_chunks, dim=2) if n_chunks > 1 else self.pos_chunks[0]

        idx_d = raw_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        idx_1 = raw_idx.unsqueeze(-1)
        rk = (
            torch.gather(k_i8_all, 2, idx_d).to(device=device, dtype=out_dtype)
            * torch.gather(k_sc_all, 2, idx_1).to(device=device, dtype=out_dtype)
        ).contiguous()
        rv = (
            torch.gather(v_i8_all, 2, idx_d).to(device=device, dtype=out_dtype)
            * torch.gather(v_sc_all, 2, idx_1).to(device=device, dtype=out_dtype)
        ).contiguous()
        rp = torch.gather(pos_all, 2, raw_idx).to(device=device, dtype=torch.int32).contiguous()
        return rk, rv, rp

    @torch.no_grad()
    def get_unit_centroids(self, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (uniq_units_cpu (U,), L2-normalized key centroids (U, n_kv, D) fp16) lazily cached."""
        if self._unit_centroids_cache is not None:
            return self._unit_centroids_cache
        if self.total_tokens == 0 or not self.k_i8_chunks:
            empty_u = torch.empty((0,), dtype=torch.int64)
            empty_c = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=torch.float16)
            return empty_u, empty_c

        dev = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        all_pos = torch.cat(self.pos_chunks, dim=2) if len(self.pos_chunks) > 1 else self.pos_chunks[0]
        all_frm = torch.cat(self.frame_chunks, dim=2) if len(self.frame_chunks) > 1 else self.frame_chunks[0]
        all_unit = self._compute_unit_ids(all_pos[0], all_frm[0])  # (n_kv, N)
        val_m = all_pos[0] >= 0
        uniq_u = torch.unique(all_unit[val_m], sorted=True)
        num_u = int(uniq_u.numel())
        if num_u == 0:
            empty_u = torch.empty((0,), dtype=torch.int64)
            empty_c = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=torch.float16)
            return empty_u, empty_c

        uniq_dev = uniq_u.to(device=dev, dtype=torch.int64)
        cen_acc = torch.zeros((num_u, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float32)

        n_chunks = len(self.k_i8_chunks)
        cur_off = 0
        for ci in range(n_chunks):
            c_n = int(self.pos_chunks[ci].shape[2])
            k_f = (
                self.k_i8_chunks[ci][0].to(device=dev, dtype=torch.float32)
                * self.k_sc_chunks[ci][0].to(device=dev, dtype=torch.float32)
            )
            u_c = all_unit[:, cur_off : cur_off + c_n].to(device=dev)
            vm_c = val_m[:, cur_off : cur_off + c_n].to(device=dev)
            u_idx = torch.searchsorted(uniq_dev, u_c).clamp(0, num_u - 1)
            for hi in range(self.num_kv_heads):
                mh = vm_c[hi]
                if mh.any():
                    cen_acc[:, hi, :].index_add_(0, u_idx[hi, mh], k_f[hi, mh, :])
            cur_off += c_n

        cen_norm = F.normalize(cen_acc, dim=-1, eps=1e-6).to(torch.float16).cpu()
        uniq_cpu = uniq_u.cpu().to(torch.int64)
        self._unit_centroids_cache = (uniq_cpu, cen_norm)
        return uniq_cpu, cen_norm

    def _apply_bipolar_vacuum_and_exclusion(
        self,
        uniq_u: torch.Tensor,
        e_scores: torch.Tensor,
        exclude_units: Optional[Sequence[int]] = None,
        neg_vac_units: Optional[Sequence[int]] = None,
        pos_vac_units: Optional[Sequence[int]] = None,
        lambda_neg: float = 2.0,
        tau_neg: float = 0.70,
        lambda_pos: float = 1.0,
        tau_pos: float = 0.70,
    ) -> torch.Tensor:
        """Apply Module V-B bipolar Vac+/Vac- centroid affinity + hard unit exclusion on unit scores."""
        if uniq_u.numel() == 0:
            return e_scores
        device = e_scores.device
        out = e_scores.float().clone()
        changed = False

        need_vac = (neg_vac_units and len(neg_vac_units) > 0 and lambda_neg > 0.0) or (
            pos_vac_units and len(pos_vac_units) > 0 and lambda_pos > 0.0
        )
        if need_vac:
            cu_cpu, cen_cpu = self.get_unit_centroids(device=device)
            if cu_cpu.numel() > 0:
                cu_d = cu_cpu.to(device=device, dtype=torch.int64)
                cen_d = cen_cpu.to(device=device, dtype=torch.float32)  # (U_all, H, D)
                u_idx = torch.searchsorted(cu_d, uniq_u).clamp(0, cu_d.numel() - 1)
                valid_c = cu_d[u_idx] == uniq_u
                c_sub = cen_d[u_idx]  # (U, H, D)
                n_kv_f = float(max(1, self.num_kv_heads))

                if neg_vac_units and len(neg_vac_units) > 0 and lambda_neg > 0.0:
                    neg_t = torch.tensor([int(x) for x in neg_vac_units], device=device, dtype=torch.int64)
                    n_idx = torch.searchsorted(cu_d, neg_t).clamp(0, cu_d.numel() - 1)
                    n_ok = cu_d[n_idx] == neg_t
                    if n_ok.any():
                        c_neg = cen_d[n_idx[n_ok]]
                        sim_neg = torch.einsum("uhd,mhd->um", c_sub, c_neg).amax(dim=-1) / n_kv_f
                        pen = float(lambda_neg) * F.relu(sim_neg - float(tau_neg)) / max(1e-3, 1.0 - float(tau_neg))
                        out = torch.where(valid_c & (out > -1e8), out - pen, out)
                        changed = True

                if pos_vac_units and len(pos_vac_units) > 0 and lambda_pos > 0.0:
                    pos_t = torch.tensor([int(x) for x in pos_vac_units], device=device, dtype=torch.int64)
                    p_idx = torch.searchsorted(cu_d, pos_t).clamp(0, cu_d.numel() - 1)
                    p_ok = cu_d[p_idx] == pos_t
                    if p_ok.any():
                        c_pos = cen_d[p_idx[p_ok]]
                        sim_pos = torch.einsum("uhd,mhd->um", c_sub, c_pos).amax(dim=-1) / n_kv_f
                        bon = float(lambda_pos) * F.relu(sim_pos - float(tau_pos)) / max(1e-3, 1.0 - float(tau_pos))
                        out = torch.where(valid_c & (out > -1e8), out + bon, out)
                        changed = True

        if exclude_units and len(exclude_units) > 0:
            ex_t = torch.tensor([int(x) for x in exclude_units], device=device, dtype=torch.int64)
            ex_m = (uniq_u.unsqueeze(-1) == ex_t.view(1, -1)).any(dim=-1)
            if ex_m.any():
                out = out.masked_fill(ex_m, -1e9)
        return out

    @torch.no_grad()
    def recall_by_units(
        self,
        target_units: Sequence[int],
        top_k: int = 1536,
        exclude_pos: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """O(1) Door-3 structural direct access fetching tokens belonging to explicit target unit IDs."""
        if self.total_tokens == 0 or not self.k_i8_chunks or not target_units:
            return None, None, None
        dev = device if device is not None else (exclude_pos.device if exclude_pos is not None else torch.device("cpu"))
        uniq_tgt: List[int] = []
        seen_t = set()
        for u in target_units:
            iu = int(u)
            if iu not in seen_t:
                seen_t.add(iu)
                uniq_tgt.append(iu)

        all_pos = torch.cat(self.pos_chunks, dim=2) if len(self.pos_chunks) > 1 else self.pos_chunks[0]
        all_frm = torch.cat(self.frame_chunks, dim=2) if len(self.frame_chunks) > 1 else self.frame_chunks[0]
        all_unit = self._compute_unit_ids(all_pos, all_frm)  # (B, n_kv, N_cold) CPU
        b, n_kv, _ = all_unit.shape

        tgt_t = torch.tensor(uniq_tgt, dtype=torch.int64)
        in_tgt = (all_pos >= 0) & (all_unit.unsqueeze(-1) == tgt_t.view(1, 1, 1, -1)).any(dim=-1)
        if exclude_pos is not None and exclude_pos.numel() > 0:
            ex_cpu = exclude_pos.to(device="cpu", dtype=torch.int32)
        else:
            ex_cpu = None

        per_head_sel: List[List[torch.Tensor]] = [[] for _ in range(b)]
        min_avail = int(top_k)
        for bi in range(b):
            for hi in range(n_kv):
                raw_h = torch.nonzero(in_tgt[bi, hi], as_tuple=False).reshape(-1)
                if raw_h.numel() == 0:
                    per_head_sel[bi].append(raw_h)
                    min_avail = 0
                    continue
                if ex_cpu is not None:
                    p_h = all_pos[bi, hi, raw_h]
                    is_dup = (p_h.unsqueeze(-1) == ex_cpu[bi, hi].unsqueeze(0)).any(dim=-1)
                    raw_h = raw_h[~is_dup]
                # Sort selected indices by true chronological pos_seq
                p_ord = torch.argsort(all_pos[bi, hi, raw_h])
                raw_h = raw_h[p_ord]
                avail_h = int(raw_h.numel())
                if avail_h > int(top_k) and len(uniq_tgt) > 1:
                    u_h = all_unit[bi, hi, raw_h]
                    # Cap tokens evenly across requested target units, preserving unit order
                    counts = [int((u_h == tu).sum().item()) for tu in uniq_tgt]
                    alloc = [0] * len(uniq_tgt)
                    rem = int(top_k)
                    for _ in range(len(uniq_tgt) + 2):
                        active_idx = [ui for ui, c in enumerate(counts) if alloc[ui] < c]
                        if not active_idx or rem <= 0:
                            break
                        share = max(1, rem // len(active_idx))
                        step_used = 0
                        for ui in active_idx:
                            give = min(rem - step_used, share, counts[ui] - alloc[ui])
                            alloc[ui] += give
                            step_used += give
                        rem -= step_used
                    kept_parts: List[torch.Tensor] = []
                    for ui, tu in enumerate(uniq_tgt):
                        if alloc[ui] <= 0:
                            continue
                        sub = raw_h[u_h == tu]
                        if sub.numel() > alloc[ui]:
                            lin = torch.linspace(0, sub.numel() - 1, alloc[ui]).round().to(torch.int64)
                            sub = sub[lin]
                        kept_parts.append(sub)
                    raw_h = torch.cat(kept_parts, dim=0)
                    p_ord2 = torch.argsort(all_pos[bi, hi, raw_h])
                    raw_h = raw_h[p_ord2]
                elif avail_h > int(top_k):
                    lin = torch.linspace(0, avail_h - 1, int(top_k)).round().to(torch.int64)
                    raw_h = raw_h[lin]
                min_avail = min(min_avail, int(raw_h.numel()))
                per_head_sel[bi].append(raw_h)

        k_take = min(int(top_k), min_avail)
        if k_take <= 0:
            return None, None, None

        raw_idx = torch.empty((b, n_kv, k_take), dtype=torch.int64)
        for bi in range(b):
            for hi in range(n_kv):
                raw_idx[bi, hi] = per_head_sel[bi][hi][:k_take]

        if diag_out is not None:
            diag_out["peak_unit_z"] = 10.0
            diag_out["k_eff"] = int(k_take)
            diag_out["sig_units"] = len(uniq_tgt)
            diag_out["demand_tok"] = int(k_take)
            diag_out["top3_units"] = uniq_tgt[:5]
            diag_out["top3_scores"] = [10.0] * min(3, len(uniq_tgt))
            diag_out["forced_units"] = uniq_tgt

        return self._gather_from_raw_idx(raw_idx, dev, out_dtype)

    @torch.no_grad()
    def score_unit_evidence(
        self,
        q_gpu: torch.Tensor,
        query_salience_mode: str = "zscore_salience",
        query_valid_mask: Optional[torch.Tensor] = None,
        exclude_pos: Optional[torch.Tensor] = None,
        tile_size: int = 4096,
        out_dtype: torch.dtype = torch.bfloat16,
        exclude_units: Optional[Sequence[int]] = None,
        neg_vac_units: Optional[Sequence[int]] = None,
        pos_vac_units: Optional[Sequence[int]] = None,
        lambda_neg: float = 2.0,
        tau_neg: float = 0.70,
        lambda_pos: float = 1.0,
        tau_pos: float = 0.70,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Pass-1 semantic probe over CPU INT8 archive returning (uniq_units_cpu, unit_z_scores_cpu)."""
        if self.total_tokens == 0 or not self.k_i8_chunks:
            return None, None
        all_sc, _, all_pos_s, all_frame_s, _, _, pad_mask = self._score_cold_tokens(
            q_gpu,
            query_salience_mode=query_salience_mode,
            query_valid_mask=query_valid_mask,
            tile_size=tile_size,
            out_dtype=out_dtype,
            col_center_beta=0.80,
        )
        dup_mask = self._build_dup_mask(all_pos_s, exclude_pos)
        all_unit = self._compute_unit_ids(all_pos_s, all_frame_s)
        inv_mask = pad_mask | dup_mask
        if exclude_units:
            ex_t = torch.tensor([int(x) for x in exclude_units], device=all_unit.device, dtype=torch.int64)
            inv_mask = inv_mask | (all_unit.unsqueeze(-1) == ex_t.view(1, 1, 1, -1)).any(dim=-1)
        z_norm = self._robust_z_per_head(all_sc, inv_mask)
        uniq_u, e_u_z, _ = self._aggregate_unit_scores(z_norm, all_unit, inv_mask, top_m=8)
        if uniq_u.numel() == 0:
            return None, None
        e_u_z = self._apply_bipolar_vacuum_and_exclusion(
            uniq_u, e_u_z, exclude_units, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
        )
        return uniq_u.cpu(), e_u_z.cpu()

    @torch.no_grad()
    def recall_topk(
        self,
        q_gpu: torch.Tensor,
        top_k: int = 512,
        span_mode: str = "2d_3d_st",
        query_salience_mode: str = "zscore_salience",
        query_valid_mask: Optional[torch.Tensor] = None,
        exclude_pos: Optional[torch.Tensor] = None,
        tile_size: int = 4096,
        out_dtype: torch.dtype = torch.bfloat16,
        global_unit_prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        prior_weight: float = 0.0,
        unit_temp: float = 1.0,
        unit_z_floor: float = 1.2,
        shared_ratio: float = 0.75,
        conf_gate_low: float = 1.8,
        conf_gate_high: float = 3.2,
        adaptive_budget: bool = False,
        min_slots: int = 1536,
        demand_z_thresh: float = 1.5,
        demand_max_units: int = 6,
        exclude_units: Optional[Sequence[int]] = None,
        neg_vac_units: Optional[Sequence[int]] = None,
        pos_vac_units: Optional[Sequence[int]] = None,
        lambda_neg: float = 2.0,
        tau_neg: float = 0.70,
        lambda_pos: float = 1.0,
        tau_pos: float = 0.70,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """GPU-tiled query scoring over CPU INT8 cold chunks with 1D/2D/3D or unified structural expansion."""
        if self.total_tokens == 0 or not self.k_i8_chunks:
            return None, None, None

        beta_col = 0.80 if span_mode == "unified_structural" else 0.0
        all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask = (
            self._score_cold_tokens(
                q_gpu,
                query_salience_mode=query_salience_mode,
                query_valid_mask=query_valid_mask,
                tile_size=tile_size,
                out_dtype=out_dtype,
                col_center_beta=beta_col,
            )
        )
        dup_mask = self._build_dup_mask(all_pos_sorted, exclude_pos)

        if span_mode == "unified_structural":
            return self._recall_unified_structural(
                all_sc=all_sc,
                order=order,
                all_pos=all_pos_sorted,
                all_frame=all_frame_sorted,
                all_yx=all_yx_sorted,
                all_mod=all_mod_sorted,
                pad_mask=pad_mask,
                dup_mask=dup_mask,
                top_k=top_k,
                out_dtype=out_dtype,
                global_unit_prior=global_unit_prior,
                prior_weight=prior_weight,
                unit_temp=unit_temp,
                unit_z_floor=unit_z_floor,
                shared_ratio=shared_ratio,
                conf_gate_low=conf_gate_low,
                conf_gate_high=conf_gate_high,
                adaptive_budget=adaptive_budget,
                min_slots=min_slots,
                demand_z_thresh=demand_z_thresh,
                demand_max_units=demand_max_units,
                exclude_units=exclude_units,
                neg_vac_units=neg_vac_units,
                pos_vac_units=pos_vac_units,
                lambda_neg=lambda_neg,
                tau_neg=tau_neg,
                lambda_pos=lambda_pos,
                tau_pos=tau_pos,
                diag_out=diag_out,
            )

        # Legacy Dir 10 / 10b modes ("none" | "1d" | "2d_3d_st")
        if span_mode == "1d":
            span_left, span_right = 16, 4
            k_win = span_left + span_right + 1
            padded = F.pad(all_sc.masked_fill(pad_mask, -1e4), (span_left, span_right), value=-1e4)
            all_sc_exp = F.max_pool1d(padded, kernel_size=k_win, stride=1)[..., : all_sc.shape[2]]
        elif span_mode == "2d_3d_st":
            all_sc_exp = self._expand_spatiotemporal_span(
                all_sc=all_sc,
                all_pos=all_pos_sorted,
                all_frame=all_frame_sorted,
                all_yx=all_yx_sorted,
                all_mod=all_mod_sorted,
                top_k=top_k,
            )
        else:
            all_sc_exp = all_sc

        inv_mask = pad_mask | dup_mask
        if inv_mask.any():
            all_sc_exp = all_sc_exp.masked_fill(inv_mask, -1e9)

        valid_cnt = int((all_sc_exp > -1e8).float().sum(dim=-1).min().item())
        k_take = min(int(top_k), valid_cnt)
        if k_take <= 0:
            return None, None, None

        _, top_idx_sorted = torch.topk(all_sc_exp, k=k_take, dim=2)
        raw_idx = torch.gather(order, 2, top_idx_sorted).cpu()
        return self._gather_from_raw_idx(raw_idx, q_gpu.device, out_dtype)

    def _recall_unified_structural(
        self,
        all_sc: torch.Tensor,
        order: torch.Tensor,
        all_pos: torch.Tensor,
        all_frame: torch.Tensor,
        all_yx: torch.Tensor,
        all_mod: torch.Tensor,
        pad_mask: torch.Tensor,
        dup_mask: torch.Tensor,
        top_k: int,
        out_dtype: torch.dtype,
        global_unit_prior: Optional[Tuple[torch.Tensor, torch.Tensor]],
        prior_weight: float,
        unit_temp: float,
        unit_z_floor: float,
        shared_ratio: float,
        conf_gate_low: float,
        conf_gate_high: float,
        adaptive_budget: bool,
        min_slots: int,
        demand_z_thresh: float,
        demand_max_units: int,
        exclude_units: Optional[Sequence[int]],
        neg_vac_units: Optional[Sequence[int]],
        pos_vac_units: Optional[Sequence[int]],
        lambda_neg: float,
        tau_neg: float,
        lambda_pos: float,
        tau_pos: float,
        diag_out: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Modality-agnostic entropy-adaptive unit water-filling + axis/cross local expansion + conf gate."""
        device = all_sc.device
        b, n_kv, n_cold = all_sc.shape
        all_unit = self._compute_unit_ids(all_pos, all_frame)
        inv_mask = pad_mask | dup_mask
        if exclude_units:
            ex_t = torch.tensor([int(x) for x in exclude_units], device=device, dtype=torch.int64)
            inv_mask = inv_mask | (all_unit.unsqueeze(-1) == ex_t.view(1, 1, 1, -1)).any(dim=-1)
        valid_cnt = int((~inv_mask).float().sum(dim=-1).min().item())
        if valid_cnt <= 0 or top_k <= 0:
            return None, None, None

        z_norm = self._robust_z_per_head(all_sc, inv_mask)
        uniq_u, e_local_z, cnt_hu = self._aggregate_unit_scores(z_norm, all_unit, inv_mask, top_m=8)
        num_u = int(uniq_u.numel())
        if num_u == 0:
            return None, None, None

        if global_unit_prior is not None and prior_weight > 0.0:
            gu, gs = global_unit_prior
            if gu is not None and gu.numel() > 0:
                gu_d = gu.to(device=device, dtype=torch.int64)
                gs_d = gs.to(device=device, dtype=torch.float32)
                idx_g = torch.searchsorted(gu_d, uniq_u).clamp(0, gu_d.numel() - 1)
                match_g = gu_d[idx_g] == uniq_u
                g_aligned = torch.where(match_g, gs_d[idx_g], torch.zeros_like(e_local_z))
                e_fused = (1.0 - float(prior_weight)) * e_local_z + float(prior_weight) * g_aligned
                if num_u >= 4:
                    ev = e_fused[e_fused > -1e8]
                    if ev.numel() >= 4:
                        med = torch.median(ev)
                        mad = torch.median((ev - med).abs()) * 1.4826
                        sd = ev.std(unbiased=False) * 0.5
                        e_fused = (e_fused - med) / torch.maximum(mad, sd).clamp(min=0.25)
            else:
                e_fused = e_local_z
        else:
            e_fused = e_local_z

        e_fused = self._apply_bipolar_vacuum_and_exclusion(
            uniq_u, e_fused, exclude_units, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
        )

        # Candidate units above floor (fallback to top-8 if empty)
        cand_mask = e_fused >= float(unit_z_floor)
        if int(cand_mask.sum().item()) == 0:
            _, fb_idx = torch.topk(e_fused, k=min(8, num_u))
        else:
            cand_indices = torch.nonzero(cand_mask, as_tuple=False).reshape(-1)
            if cand_indices.numel() > 32:
                _, top32 = torch.topk(e_fused[cand_indices], k=32)
                fb_idx = cand_indices[top32]
            else:
                fb_idx = cand_indices

        cap_u = cnt_hu.amin(dim=1)[0]  # (U,) guaranteed available across every KV head
        cand_cap = cap_u[fb_idx]
        pos_cap = cand_cap > 0
        fb_idx = fb_idx[pos_cap]
        cand_cap = cand_cap[pos_cap]

        peak_unit_z = float(e_fused.max().item())
        if adaptive_budget:
            sig_mask = e_fused >= float(demand_z_thresh)
            sig_idx = torch.nonzero(sig_mask, as_tuple=False).reshape(-1)
            if sig_idx.numel() > 0:
                sig_idx = sig_idx[cap_u[sig_idx] > 0]
            if sig_idx.numel() > int(demand_max_units):
                _, top_sig = torch.topk(e_fused[sig_idx], k=int(demand_max_units))
                sig_idx = sig_idx[top_sig]
            elif sig_idx.numel() == 0 and fb_idx.numel() > 0:
                k_fb = min(4, int(fb_idx.numel()))
                _, top_fb = torch.topk(e_fused[fb_idx], k=k_fb)
                sig_idx = fb_idx[top_fb]
            n_sig_units = int(sig_idx.numel())
            demand_shared = int(cap_u[sig_idx].sum().item()) if n_sig_units > 0 else 0
            demand_total = int(round(demand_shared / max(0.25, float(shared_ratio))))
            k_floor = min(int(min_slots), int(top_k))
            k_target = max(k_floor, min(int(top_k), demand_total))
        else:
            n_sig_units = int(((e_fused >= float(demand_z_thresh)) & (cap_u > 0)).sum().item())
            demand_total = int(top_k)
            k_target = int(top_k)

        if num_u >= 4 and conf_gate_high > conf_gate_low:
            ramp = max(0.0, min(1.0, (peak_unit_z - float(conf_gate_low)) / float(conf_gate_high - conf_gate_low)))
            k_eff = min(int(round(k_target * ramp)), valid_cnt)
        else:
            k_eff = min(k_target, valid_cnt)

        if diag_out is not None:
            top3_vals, top3_idx = torch.topk(e_fused, k=min(3, num_u))
            diag_out["peak_unit_z"] = round(peak_unit_z, 3)
            diag_out["k_eff"] = int(k_eff)
            diag_out["sig_units"] = int(n_sig_units)
            diag_out["demand_tok"] = int(demand_total)
            diag_out["top3_units"] = [int(uniq_u[i].item()) for i in top3_idx]
            diag_out["top3_scores"] = [round(float(v.item()), 2) for v in top3_vals]

        if k_eff < 32:
            return None, None, None

        k_shared = min(int(round(k_eff * float(shared_ratio))), k_eff)

        sel_mask = torch.zeros_like(z_norm, dtype=torch.bool)
        intra_pri = z_norm.clone()

        if fb_idx.numel() > 0 and k_shared > 0:
            cand_sc = e_fused[fb_idx]
            probs = F.softmax(cand_sc / max(0.1, float(unit_temp)), dim=0)
            alloc = torch.zeros_like(cand_cap, dtype=torch.int64)
            rem = int(k_shared)
            active = torch.ones_like(cand_cap, dtype=torch.bool)
            for _ in range(16):
                if rem <= 0 or not active.any():
                    break
                p_act = probs * active.float()
                p_sum = float(p_act.sum().item())
                if p_sum <= 1e-12:
                    break
                p_act = p_act / p_sum
                add = torch.round(p_act * float(rem)).to(torch.int64)
                room = cand_cap.to(torch.int64) - alloc
                # If rounding gives 0 on active items while rem > 0, assign 1 to highest-prob items with room
                if int(add.sum().item()) == 0 and rem > 0:
                    _, ord_p = torch.sort(p_act, descending=True)
                    for idx_i in ord_p[: min(rem, ord_p.numel())]:
                        if room[idx_i] > 0:
                            add[idx_i] = 1
                step_add = torch.minimum(add, room)
                used = int(step_add.sum().item())
                if used == 0:
                    break
                alloc += step_add
                rem -= used
                active = alloc < cand_cap.to(torch.int64)

            budget_per_u = torch.zeros((num_u,), device=device, dtype=torch.int64)
            budget_per_u[fb_idx] = alloc
            u_idx_all = torch.searchsorted(uniq_u, all_unit).clamp(0, num_u - 1)
            tok_budget = torch.where(inv_mask, torch.zeros_like(u_idx_all), budget_per_u[u_idx_all])

            # Partial units get universal Cross/Axis + Local expansion
            partial_u = fb_idx[(alloc > 0) & (alloc < cand_cap.to(torch.int64))]
            if partial_u.numel() > 0:
                in_partial = ((u_idx_all.unsqueeze(-1) == partial_u.view(1, 1, 1, -1)).any(dim=-1)) & (~inv_mask)
                # Keep memory bounded: extract union mask across partial units & expand top seeds per unit
                u_part_scores = z_norm.masked_fill(~in_partial, -1e9)
                # Pick top m_s=6 seeds per partial unit via vectorized sort in partial-unit subspace
                n_seeds = min(int(partial_u.numel()) * 6, 96)
                _, seed_idx = torch.topk(u_part_scores, k=n_seeds, dim=2)
                seed_sc = torch.gather(u_part_scores, 2, seed_idx)
                seed_u = torch.gather(u_idx_all, 2, seed_idx)
                seed_yx = torch.gather(all_yx, 2, seed_idx.unsqueeze(-1).expand(-1, -1, -1, 2))
                seed_pos = torch.gather(all_pos, 2, seed_idx)
                seed_mod = torch.gather(all_mod, 2, seed_idx)
                seed_val = seed_sc > -1e8

                # Compare seeds against candidate partial-unit positions only (compact gather -> O(B*H*M_part*N_seeds))
                for bi in range(b):
                    for hi in range(n_kv):
                        cand_pos_i = torch.nonzero(in_partial[bi, hi], as_tuple=False).squeeze(-1)
                        if cand_pos_i.numel() == 0:
                            continue
                        sv = seed_val[bi, hi]
                        if not sv.any():
                            continue
                        s_sc = seed_sc[bi, hi, sv].unsqueeze(-1)
                        s_u = seed_u[bi, hi, sv].unsqueeze(-1)
                        s_y = seed_yx[bi, hi, sv, 0].unsqueeze(-1)
                        s_x = seed_yx[bi, hi, sv, 1].unsqueeze(-1)
                        s_p = seed_pos[bi, hi, sv].unsqueeze(-1)
                        s_m = seed_mod[bi, hi, sv].unsqueeze(-1)

                        t_u = u_idx_all[bi, hi, cand_pos_i].unsqueeze(0)
                        t_y = all_yx[bi, hi, cand_pos_i, 0].unsqueeze(0)
                        t_x = all_yx[bi, hi, cand_pos_i, 1].unsqueeze(0)
                        t_p = all_pos[bi, hi, cand_pos_i].unsqueeze(0)
                        t_m = all_mod[bi, hi, cand_pos_i].unsqueeze(0)

                        same_u = s_u == t_u
                        is_vis = (s_m > 0) & (t_m > 0) & same_u
                        dy = (t_y - s_y).abs()
                        dx = (t_x - s_x).abs()

                        m_row = is_vis & (dy <= 1)
                        m_col = is_vis & (dx <= 1)
                        m_loc = is_vis & (dy <= 1) & (dx <= 2)
                        m_txt = (s_m == 0) & (t_m == 0) & same_u & (t_p >= s_p - 4) & (t_p <= s_p + 16)

                        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
                        sc_row = torch.where(m_row, s_sc - 0.03 - 0.008 * dx.float(), neg_inf)
                        sc_col = torch.where(m_col, s_sc - 0.03 - 0.008 * dy.float(), neg_inf)
                        sc_loc = torch.where(m_loc, s_sc - 0.02, neg_inf)
                        sc_txt = torch.where(m_txt, s_sc - 0.02, neg_inf)

                        boost = torch.maximum(torch.maximum(sc_row, sc_col), torch.maximum(sc_loc, sc_txt)).amax(dim=0)
                        intra_pri[bi, hi, cand_pos_i] = torch.maximum(intra_pri[bi, hi, cand_pos_i], boost)

            # Vectorized exact intra-unit top-alloc[u] selection per head
            p_clamped = intra_pri.clamp(-1e4, 1e4)
            p_quant = torch.round((1e4 - p_clamped) * 1e4).to(torch.int64)
            u_eff2 = torch.where(inv_mask, torch.full_like(u_idx_all, num_u), u_idx_all)
            ord2 = torch.argsort((u_eff2.to(torch.int64) << 30) + p_quant, dim=2)
            s_u2 = torch.gather(u_eff2, 2, ord2)
            s_inv2 = torch.gather(inv_mask, 2, ord2)
            s_bud2 = torch.gather(tok_budget, 2, ord2)
            is_st2 = torch.ones_like(s_u2, dtype=torch.bool)
            is_st2[:, :, 1:] = s_u2[:, :, 1:] != s_u2[:, :, :-1]
            pidx2 = torch.arange(n_cold, device=device, dtype=torch.int64).view(1, 1, n_cold).expand(b, n_kv, n_cold)
            sp2, _ = torch.cummax(torch.where(is_st2, pidx2, torch.zeros_like(pidx2)), dim=2)
            rank2 = pidx2 - sp2
            s_sel2 = (~s_inv2) & (rank2 < s_bud2)
            sel_mask.scatter_(2, ord2, s_sel2)

        # Remaining private budget uses z_norm + light local span expansion
        priv_pri = self._expand_spatiotemporal_span(
            all_sc=z_norm,
            all_pos=all_pos,
            all_frame=all_frame,
            all_yx=all_yx,
            all_mod=all_mod,
            top_k=k_eff,
        )
        final_pri = torch.where(sel_mask, 1e6 + intra_pri.clamp(-1e4, 1e4), priv_pri.clamp(-1e4, 1e4))
        final_pri = final_pri.masked_fill(inv_mask, -1e9)

        _, top_idx_sorted = torch.topk(final_pri, k=k_eff, dim=2)
        raw_idx = torch.gather(order, 2, top_idx_sorted).cpu()
        return self._gather_from_raw_idx(raw_idx, device, out_dtype)

    @staticmethod
    def _expand_spatiotemporal_span(
        all_sc: torch.Tensor,
        all_pos: torch.Tensor,
        all_frame: torch.Tensor,
        all_yx: torch.Tensor,
        all_mod: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        """Propagate top seed anchor scores over 1D (text), 2D (image), or 3D (video) neighborhoods."""
        n_cold = int(all_sc.shape[2])
        if n_cold == 0:
            return all_sc

        m_seeds = min(max(int(top_k) // 6, 32), 64, n_cold)
        seed_sc, seed_idx = torch.topk(all_sc, k=m_seeds, dim=2)  # (B, n_kv, M)
        seed_pos = torch.gather(all_pos, 2, seed_idx)             # (B, n_kv, M)
        seed_frm = torch.gather(all_frame, 2, seed_idx)           # (B, n_kv, M)
        seed_mod = torch.gather(all_mod, 2, seed_idx)             # (B, n_kv, M)
        seed_yx = torch.gather(all_yx, 2, seed_idx.unsqueeze(-1).expand(-1, -1, -1, 2))

        seed_valid = (seed_sc > -1e8) & (seed_pos >= 0)
        if not seed_valid.any():
            return all_sc

        s_sc = seed_sc.unsqueeze(-1)              # (B, n_kv, M, 1)
        s_pos = seed_pos.unsqueeze(-1)
        s_frm = seed_frm.unsqueeze(-1)
        s_mod = seed_mod.unsqueeze(-1)
        s_y = seed_yx[..., 0].unsqueeze(-1)
        s_x = seed_yx[..., 1].unsqueeze(-1)
        s_val = seed_valid.unsqueeze(-1)

        is_text_seed = s_val & (s_mod == 0)
        is_img_seed = s_val & (s_mod == 1)
        is_vid_seed = s_val & (s_mod == 2)

        all_y = all_yx[..., 0]
        all_x = all_yx[..., 1]

        out_sc = all_sc.clone()
        chunk = 8192
        for st_i in range(0, n_cold, chunk):
            ed_i = min(n_cold, st_i + chunk)
            t_pos = all_pos[:, :, st_i:ed_i].unsqueeze(2)    # (B, n_kv, 1, C)
            t_frm = all_frame[:, :, st_i:ed_i].unsqueeze(2)
            t_mod = all_mod[:, :, st_i:ed_i].unsqueeze(2)
            t_y = all_y[:, :, st_i:ed_i].unsqueeze(2)
            t_x = all_x[:, :, st_i:ed_i].unsqueeze(2)

            prop = torch.full((all_sc.shape[0], all_sc.shape[1], ed_i - st_i), -1e9, device=all_sc.device, dtype=all_sc.dtype)

            # 1D text causal neighborhood [-4, +16]
            if is_text_seed.any():
                m_txt = is_text_seed & (t_mod == 0) & (t_pos >= s_pos - 4) & (t_pos <= s_pos + 16)
                cand_txt = (s_sc - 0.02).masked_fill(~m_txt, -1e9).amax(dim=2)
                prop = torch.maximum(prop, cand_txt)

            # 2D image/document horizontal-biased text-line rectangle (3x7 patches)
            if is_img_seed.any():
                m_img = (
                    is_img_seed
                    & (t_mod == 1)
                    & (t_frm == s_frm)
                    & ((t_y - s_y).abs() <= 1)
                    & ((t_x - s_x).abs() <= 3)
                )
                cand_img = (s_sc - 0.02).masked_fill(~m_img, -1e9).amax(dim=2)
                prop = torch.maximum(prop, cand_img)

            # 3D video spatio-temporal cube: same frame 3x5 (margin 0.02), adjacent frame +/-1 3x5 (margin 0.15)
            if is_vid_seed.any():
                df = (t_frm - s_frm).abs()
                spatial_ok = is_vid_seed & (t_mod == 2) & ((t_y - s_y).abs() <= 1) & ((t_x - s_x).abs() <= 2)
                m_same = spatial_ok & (df == 0)
                m_adj = spatial_ok & (df == 1)
                cand_same = (s_sc - 0.02).masked_fill(~m_same, -1e9).amax(dim=2)
                cand_adj = (s_sc - 0.15).masked_fill(~m_adj, -1e9).amax(dim=2)
                prop = torch.maximum(prop, torch.maximum(cand_same, cand_adj))

            out_sc[:, :, st_i:ed_i] = torch.maximum(out_sc[:, :, st_i:ed_i], prop)

        return out_sc
