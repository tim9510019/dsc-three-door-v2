#!/usr/bin/env python3
"""CPU-Offloaded INT8 Cold Memory Archive (C3) with GPU-Tiled Exact Recall.

Stores evicted KV entries beyond GPU C2 capacity in chronological INT8 chunks on
host RAM (~66 KB/token across 32 layers) and performs exact GPU-tiled dot-product
recall with chronological neighbor span expansion on demand.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class C3ColdArchive:
    """Chunked per-layer INT8 CPU cold memory bank for evicted KV tokens."""

    def __init__(self, num_kv_heads: int, head_dim: int) -> None:
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.k_i8_chunks: List[torch.Tensor] = []
        self.k_sc_chunks: List[torch.Tensor] = []
        self.v_i8_chunks: List[torch.Tensor] = []
        self.v_sc_chunks: List[torch.Tensor] = []
        self.pos_chunks: List[torch.Tensor] = []
        self.total_tokens: int = 0

    def shallow_copy(self) -> "C3ColdArchive":
        """Share immutable CPU chunk lists across multi-needle query branches (0 MB extra RAM)."""
        cp = C3ColdArchive(self.num_kv_heads, self.head_dim)
        cp.k_i8_chunks = list(self.k_i8_chunks)
        cp.k_sc_chunks = list(self.k_sc_chunks)
        cp.v_i8_chunks = list(self.v_i8_chunks)
        cp.v_sc_chunks = list(self.v_sc_chunks)
        cp.pos_chunks = list(self.pos_chunks)
        cp.total_tokens = self.total_tokens
        return cp

    @staticmethod
    def _quantize_int8_per_vec(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(xf / sc).clamp(-127, 127).to(torch.int8)
        return q, sc.half()

    @torch.no_grad()
    def append_evicted(
        self,
        k_gpu: torch.Tensor,
        v_gpu: torch.Tensor,
        pos_gpu: torch.Tensor,
    ) -> None:
        """Append evicted (B, n_kv, n, D) entries as packed INT8 chunks on CPU (sorted on recall)."""
        if k_gpu is None or k_gpu.shape[2] == 0:
            return
        n_ev = int(k_gpu.shape[2])
        k_q, k_sc = self._quantize_int8_per_vec(k_gpu)
        v_q, v_sc = self._quantize_int8_per_vec(v_gpu)
        kv_q = torch.stack([k_q, v_q], dim=0).detach().cpu().contiguous()
        kv_sc = torch.stack([k_sc, v_sc], dim=0).detach().cpu().contiguous()
        pos_cpu = pos_gpu.to(torch.int32).detach().cpu().contiguous()

        self.k_i8_chunks.append(kv_q[0])
        self.v_i8_chunks.append(kv_q[1])
        self.k_sc_chunks.append(kv_sc[0])
        self.v_sc_chunks.append(kv_sc[1])
        self.pos_chunks.append(pos_cpu)
        self.total_tokens += n_ev

    @torch.no_grad()
    def recall_topk(
        self,
        q_gpu: torch.Tensor,
        top_k: int = 256,
        span_left: int = 16,
        span_right: int = 4,
        exclude_pos: Optional[torch.Tensor] = None,
        tile_size: int = 4096,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """GPU-tiled exact query scoring over CPU INT8 cold chunks with span neighbor expansion."""
        if self.total_tokens == 0 or not self.k_i8_chunks:
            return None, None, None

        device = q_gpu.device
        b, n_heads, t, d = q_gpu.shape
        n_kv = self.num_kv_heads
        n_rep = n_heads // n_kv
        t_probe = min(t, 48)
        q_probe = q_gpu[:, :, -t_probe:, :].half().reshape(b, n_kv, n_rep * t_probe, d)
        scale = 1.0 / math.sqrt(float(d))

        score_tiles: List[torch.Tensor] = []
        pos_tiles: List[torch.Tensor] = []

        n_chunks = len(self.k_i8_chunks)
        cur_k_list: List[torch.Tensor] = []
        cur_s_list: List[torch.Tensor] = []
        cur_p_list: List[torch.Tensor] = []
        cur_n = 0

        def _score_tile() -> None:
            if cur_n == 0:
                return
            k_i8_t = torch.cat(cur_k_list, dim=2) if len(cur_k_list) > 1 else cur_k_list[0]
            k_sc_t = torch.cat(cur_s_list, dim=2) if len(cur_s_list) > 1 else cur_s_list[0]
            pos_t = torch.cat(cur_p_list, dim=2) if len(cur_p_list) > 1 else cur_p_list[0]

            k_f16 = k_i8_t.to(device=device).half() * k_sc_t.to(device=device, dtype=torch.float16)
            sc = torch.matmul(q_probe, k_f16.transpose(-2, -1)).float() * scale
            sc_max = sc.amax(dim=2)  # (B, n_kv, cur_n)
            score_tiles.append(sc_max)
            pos_tiles.append(pos_t.to(device=device))

        for ci in range(n_chunks):
            c_n = int(self.pos_chunks[ci].shape[2])
            if cur_n > 0 and cur_n + c_n > tile_size:
                _score_tile()
                cur_k_list.clear()
                cur_s_list.clear()
                cur_p_list.clear()
                cur_n = 0
            cur_k_list.append(self.k_i8_chunks[ci])
            cur_s_list.append(self.k_sc_chunks[ci])
            cur_p_list.append(self.pos_chunks[ci])
            cur_n += c_n
        _score_tile()

        all_sc = torch.cat(score_tiles, dim=2) if len(score_tiles) > 1 else score_tiles[0]
        all_pos = torch.cat(pos_tiles, dim=2) if len(pos_tiles) > 1 else pos_tiles[0]

        order = torch.argsort(all_pos, dim=2)
        all_sc = torch.gather(all_sc, 2, order)
        all_pos_sorted = torch.gather(all_pos, 2, order)
        pad_mask = all_pos_sorted < 0
        if pad_mask.any():
            all_sc = all_sc.masked_fill(pad_mask, -1e4)

        if span_left > 0 or span_right > 0:
            # A key match peak at p pulls [p - span_right, p + span_left] (causal right neighbor!)
            k_win = span_left + span_right + 1
            padded = F.pad(all_sc, (span_left, span_right), value=-1e4)
            # In chronological order: index i receives max from [i - span_left, i + span_right]
            # Wait: to let peak at p boost p + delta (delta in [1..span_left]), index i=p+delta needs max over [i-span_left..i+span_right]
            # Standard F.max_pool1d with pad (span_left, span_right) at output i covers [i - span_left, i + span_right]!
            #Wait: if p < i <= p + span_left, then p is in [i - span_left, i]! So (span_left, span_right) pad pulls forward into i!
            all_sc_exp = F.max_pool1d(padded, kernel_size=k_win, stride=1)[..., : all_sc.shape[2]]
        else:
            all_sc_exp = all_sc
        if pad_mask.any():
            all_sc_exp = all_sc_exp.masked_fill(pad_mask, -1e9)

        if exclude_pos is not None and exclude_pos.numel() > 0:
            # Mask out positions already residing in GPU C2 so C3 ∩ C2 = empty
            ex = exclude_pos.to(device=device, dtype=torch.int32)
            # Chunked comparison to avoid large 4D broadcast if N_cold is huge
            n_cold = all_pos_sorted.shape[2]
            dup_mask = torch.zeros_like(all_sc_exp, dtype=torch.bool)
            for s in range(0, n_cold, 8192):
                e = min(n_cold, s + 8192)
                dup_mask[:, :, s:e] = (all_pos_sorted[:, :, s:e].unsqueeze(-1) == ex.unsqueeze(-2)).any(dim=-1)
            all_sc_exp = all_sc_exp.masked_fill(dup_mask, -1e9)

        valid_cnt = int((all_sc_exp > -1e8).float().sum(dim=-1).min().item())
        k_take = min(int(top_k), valid_cnt)
        if k_take <= 0:
            return None, None, None

        _, top_idx_sorted = torch.topk(all_sc_exp, k=k_take, dim=2)
        if order is not None:
            raw_idx = torch.gather(order, 2, top_idx_sorted).cpu()
        else:
            raw_idx = top_idx_sorted.cpu()

        k_i8_all = torch.cat(self.k_i8_chunks, dim=2) if n_chunks > 1 else self.k_i8_chunks[0]
        k_sc_all = torch.cat(self.k_sc_chunks, dim=2) if n_chunks > 1 else self.k_sc_chunks[0]
        v_i8_all = torch.cat(self.v_i8_chunks, dim=2) if n_chunks > 1 else self.v_i8_chunks[0]
        v_sc_all = torch.cat(self.v_sc_chunks, dim=2) if n_chunks > 1 else self.v_sc_chunks[0]
        pos_all = torch.cat(self.pos_chunks, dim=2) if n_chunks > 1 else self.pos_chunks[0]

        idx_d = raw_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_1 = raw_idx.unsqueeze(-1)

        rk = (torch.gather(k_i8_all, 2, idx_d).to(device=device).half() * torch.gather(k_sc_all, 2, idx_1).to(device=device, dtype=torch.float16)).contiguous()
        rv = (torch.gather(v_i8_all, 2, idx_d).to(device=device).half() * torch.gather(v_sc_all, 2, idx_1).to(device=device, dtype=torch.float16)).contiguous()
        rp = torch.gather(pos_all, 2, raw_idx).to(device=device, dtype=torch.int32).contiguous()
        return rk, rv, rp
