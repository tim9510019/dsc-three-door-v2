#!/usr/bin/env python3
"""Unified 1D/2D/3D Spatio-Temporal CPU INT8/Involution Cold Memory Archive (C3).

Supports:
  - Baseline `involution_mode="off"`: per-vector INT8 + BF16 scale chunks on host RAM
    with zero-copy chunk-indexed gather (eliminating 36x full-archive torch.cat).
    Module I Involution (`involution_mode="phase_a_int8" | "phase_b_int4"`):
    Sorts each coalesced 16K slab by `pos` (raster order) and pairs adjacent
    tokens (X0, X1) with J^2 = I into common-mode skeleton X_+ = 0.5*(X0 + X1)
    and detail X_- = 0.5*(X0 - X1) in True Structure-of-Arrays (SoA) chunk lists
    (`kp, vp, km, vm` separated so C3 key scanning never transfers V).
      * C3 scanning runs the multiplier-free J-Linear Bilinear Identity on GPU:
        sp = Q @ K_+^T, sm = Q @ K_-^T, [sc0, sc1] = [sp + sm, sp - sm]
        at exact single-token resolution with -29% to -34% Host KV & PCIe bytes.
      * Selected top-K tokens decode via single-token J^2 = I gather (X_+ ± X_-).
  - Module V-B Bipolar Vacuum Repulsion (Vac_- / Vac_+) + Door 3 O(1) structural recall.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import c3_avx512_bridge as c3_bridge
except Exception:
    c3_bridge = None  # type: ignore[assignment]


def _chunked_gather_multi(chunk_lists: List[List[torch.Tensor]], raw_idx: torch.Tensor) -> List[torch.Tensor]:
    """Gather (B, n_kv, K, ...) across multiple aligned CPU chunk lists in a single pass."""
    raw_idx_cpu = raw_idx.to(device="cpu", dtype=torch.int64)
    n_c = len(chunk_lists[0])
    b, n_kv, k = raw_idx_cpu.shape
    outs = [torch.empty((b, n_kv, k) + cl[0].shape[3:], dtype=cl[0].dtype) for cl in chunk_lists]
    if k == 0:
        return outs
    if n_c == 1:
        for cl, out in zip(chunk_lists, outs):
            c0 = cl[0]
            idx_e = raw_idx_cpu
            while idx_e.ndim < c0.ndim:
                idx_e = idx_e.unsqueeze(-1)
            idx_e = idx_e.expand((-1, -1, -1) + c0.shape[3:])
            torch.gather(c0, 2, idx_e, out=out)
        return outs

    sizes = [int(c.shape[2]) for c in chunk_lists[0]]
    sz_t = torch.tensor(sizes, dtype=torch.int64)
    cum_ends = torch.cumsum(sz_t, dim=0)
    cum_starts = cum_ends - sz_t
    cid = torch.searchsorted(cum_ends, raw_idx_cpu, right=True).clamp(0, n_c - 1)
    loc = raw_idx_cpu - cum_starts[cid]

    for bi in range(b):
        for hi in range(n_kv):
            c_h = cid[bi, hi]
            l_h = loc[bi, hi]
            ord_h = torch.argsort(c_h)
            c_s = c_h[ord_h]
            l_s = l_h[ord_h]
            uniq_c, counts = torch.unique_consecutive(c_s, return_counts=True)
            off = 0
            for ci_val, cnt_val in zip(uniq_c.tolist(), counts.tolist()):
                dst = ord_h[off : off + cnt_val]
                src = l_s[off : off + cnt_val]
                off += cnt_val
                for cl, out in zip(chunk_lists, outs):
                    out[bi, hi, dst] = cl[ci_val][bi, hi].index_select(0, src)
    return outs


class SpatioTemporalC3Archive:
    """Chunked per-layer INT8/Involution CPU cold memory bank with 1D/2D/3D spatio-temporal recall."""

    SLAB_SIZE: int = 16384
    SCAN_BACKEND: str = "gpu_legacy"  # "gpu_legacy" | "avx512_exact" | "avx512_ann" | "avx512_j1_bf16" | "avx512_j2_fused" | "avx512_j3_qcluster"
    FALLBACK_COUNT: int = 0
    J2_DISPATCH_COUNT: int = 0
    J3_DISPATCH_COUNT: int = 0
    T_EFF_LOG: List[int] = []
    LAST_J3_STAGE_MS: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    LAST_POST_MS: float = 0.0
    ANN_CFG: Dict[str, Any] = {
        "keep_ratio": 0.20,
        "min_units": 16,
        "bg_stride": 8,
        "prior_top": 16,
        "q_terms": 1,
        "i1_q_terms": 2,
    }
    J1_CFG: Dict[str, Any] = {
        "mimic_bf16_spsm": True,
    }
    J3_CFG: Dict[str, Any] = {
        "r_thresh": 256,
        "video_only": True,
        "min_tokens": 65536,
        "k_q": 32,
        "top_m": 8192,
        "alpha": 1.0,
        "bg_sample": 1024,
        "n_outliers": 4,
    }

    @classmethod
    def set_scan_backend(cls, name: str) -> None:
        if name not in (
            "gpu_legacy",
            "avx512_exact",
            "avx512_ann",
            "avx512_j1_bf16",
            "avx512_j2_fused",
            "avx512_j3_qcluster",
        ):
            raise ValueError(f"Unsupported scan_backend: {name}")
        cls.SCAN_BACKEND = str(name)

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        involution_mode: str = "off",
        int4_k_group_size: int = 128,
        int4_v_group_size: int = 128,
    ) -> None:
        if involution_mode not in ("off", "phase_a_int8", "phase_b_int4"):
            raise ValueError(f"Unsupported involution_mode: {involution_mode}")
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.involution_mode = str(involution_mode)
        self.int4_k_group_size = int(int4_k_group_size)
        self.int4_v_group_size = int(int4_v_group_size)
        for gs_name, gs_val in (("int4_k_group_size", self.int4_k_group_size), ("int4_v_group_size", self.int4_v_group_size)):
            if self.head_dim > 0 and (gs_val <= 0 or (self.head_dim % gs_val) != 0 or (gs_val % 2) != 0):
                raise ValueError(f"{gs_name}={gs_val} must evenly divide head_dim={self.head_dim} and be even")

        # Unified staging buffers (quantized to INT8 first, coalesced & compressed at SLAB_SIZE)
        self._stg_k_i8: List[torch.Tensor] = []
        self._stg_k_sc: List[torch.Tensor] = []
        self._stg_v_i8: List[torch.Tensor] = []
        self._stg_v_sc: List[torch.Tensor] = []
        self._stg_pos: List[torch.Tensor] = []
        self._stg_frame: List[torch.Tensor] = []
        self._stg_yx: List[torch.Tensor] = []
        self._stg_mod: List[torch.Tensor] = []

        # Standard single-token INT8 finalized slabs (`involution_mode == "off"`)
        self.k_i8_chunks: List[torch.Tensor] = []
        self.k_sc_chunks: List[torch.Tensor] = []
        self.v_i8_chunks: List[torch.Tensor] = []
        self.v_sc_chunks: List[torch.Tensor] = []
        self.pos_chunks: List[torch.Tensor] = []
        self.frame_chunks: List[torch.Tensor] = []
        self.yx_chunks: List[torch.Tensor] = []
        self.mod_chunks: List[torch.Tensor] = []

        # Module I Involution True-SoA finalized slabs (`involution_mode != "off"`)
        self.kp_i8_chunks: List[torch.Tensor] = []
        self.kp_sc_chunks: List[torch.Tensor] = []
        self.vp_i8_chunks: List[torch.Tensor] = []
        self.vp_sc_chunks: List[torch.Tensor] = []
        self.km_chunks: List[torch.Tensor] = []
        self.km_sc_chunks: List[torch.Tensor] = []
        self.vm_chunks: List[torch.Tensor] = []
        self.vm_sc_chunks: List[torch.Tensor] = []
        self.pos_pair_chunks: List[torch.Tensor] = []
        self.frame_pair_chunks: List[torch.Tensor] = []
        self.yx_pair_chunks: List[torch.Tensor] = []
        self.mod_pair_chunks: List[torch.Tensor] = []

        self._stg_items: int = 0
        self.total_tokens: int = 0
        self.total_pairs: int = 0
        self._unit_centroids_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._scan_index: Optional[Dict[str, Any]] = None
        self._ann_force_units: Optional[Sequence[int]] = None
        self._fast_post: bool = False
        self._active_int4_kg: Optional[int] = None
        self._active_int4_vg: Optional[int] = None
        self._cached_excl_pos_key: Optional[Tuple[int, Tuple[int, ...], int]] = None
        self._cached_excl_pos_cpu: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _compress_slab_involution(
        self,
        k_i8: torch.Tensor,
        k_sc: torch.Tensor,
        v_i8: torch.Tensor,
        v_sc: torch.Tensor,
        pos: torch.Tensor,
        frm: torch.Tensor,
        yx: torch.Tensor,
        mod: torch.Tensor,
    ) -> None:
        """Sort a coalesced slab by pos (spatial/raster order), pair adjacent tokens, and store J^2=I X_+/X_-."""
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        pos_d = pos.to(device=dev)
        sort_key = torch.where(pos_d >= 0, pos_d.to(torch.int64), torch.full_like(pos_d, 10**12, dtype=torch.int64))
        ord_p = torch.argsort(sort_key, dim=2)
        d = int(k_i8.shape[-1])
        ord_d = ord_p.unsqueeze(-1).expand(-1, -1, -1, d)
        ord_1 = ord_p.unsqueeze(-1)

        pos_s = torch.gather(pos_d, 2, ord_p)
        col_any_valid = (pos_s >= 0).any(dim=0).any(dim=0)
        if not col_any_valid.any():
            return
        n_cur = int(col_any_valid.nonzero(as_tuple=False)[-1].item()) + 1

        pos_s = pos_s[:, :, :n_cur]
        frm_s = torch.gather(frm.to(device=dev), 2, ord_p)[:, :, :n_cur]
        yx_s = torch.gather(yx.to(device=dev), 2, ord_p.unsqueeze(-1).expand(-1, -1, -1, 2))[:, :, :n_cur, :]
        mod_s = torch.gather(mod.to(device=dev), 2, ord_p)[:, :, :n_cur]

        k_i8_s = torch.gather(k_i8.to(device=dev), 2, ord_d)[:, :, :n_cur, :]
        k_sc_s = torch.gather(k_sc.to(device=dev), 2, ord_1)[:, :, :n_cur, :]
        v_i8_s = torch.gather(v_i8.to(device=dev), 2, ord_d)[:, :, :n_cur, :]
        v_sc_s = torch.gather(v_sc.to(device=dev), 2, ord_1)[:, :, :n_cur, :]

        k_dev = k_i8_s.to(dtype=torch.float32) * k_sc_s.to(dtype=torch.float32)
        v_dev = v_i8_s.to(dtype=torch.float32) * v_sc_s.to(dtype=torch.float32)

        if (n_cur % 2) == 1:
            k_dev = F.pad(k_dev, (0, 0, 0, 1))
            v_dev = F.pad(v_dev, (0, 0, 0, 1))
            pos_s = F.pad(pos_s, (0, 1), value=-1)
            frm_s = F.pad(frm_s, (0, 1), value=-1)
            yx_s = F.pad(yx_s, (0, 0, 0, 1), value=0)
            mod_s = F.pad(mod_s, (0, 1), value=0)

        n_pairs = k_dev.shape[2] // 2
        k0, k1 = k_dev[:, :, 0::2, :], k_dev[:, :, 1::2, :]
        v0, v1 = v_dev[:, :, 0::2, :], v_dev[:, :, 1::2, :]
        p0, p1 = pos_s[:, :, 0::2], pos_s[:, :, 1::2]
        f0, f1 = frm_s[:, :, 0::2], frm_s[:, :, 1::2]
        y0, y1 = yx_s[:, :, 0::2, :], yx_s[:, :, 1::2, :]
        m0, m1 = mod_s[:, :, 0::2], mod_s[:, :, 1::2]

        one_valid = (p0 >= 0) & (p1 < 0)
        kp = torch.where(one_valid.unsqueeze(-1), k0, 0.5 * (k0 + k1))
        km = torch.where(one_valid.unsqueeze(-1), torch.zeros_like(k0), 0.5 * (k0 - k1))
        vp = torch.where(one_valid.unsqueeze(-1), v0, 0.5 * (v0 + v1))
        vm = torch.where(one_valid.unsqueeze(-1), torch.zeros_like(v0), 0.5 * (v0 - v1))

        kp_q, kp_sc = self._quantize_int8_per_vec(kp)
        vp_q, vp_sc = self._quantize_int8_per_vec(vp)
        if self.involution_mode == "phase_a_int8":
            km_q, km_sc = self._quantize_int8_per_vec(km)
            vm_q, vm_sc = self._quantize_int8_per_vec(vm)
        else:
            if self._active_int4_kg is None:
                is_video_slab = bool((mod_s == 2).any().item())
                self._active_int4_kg = 128 if is_video_slab else self.int4_k_group_size
                self._active_int4_vg = 128 if is_video_slab else self.int4_v_group_size
            km_q, km_sc = self._quantize_int4_packed(km, group_size=self._active_int4_kg)
            vm_q, vm_sc = self._quantize_int4_packed(vm, group_size=self._active_int4_vg)

        self.kp_i8_chunks.append(kp_q.detach().cpu().contiguous())
        self.kp_sc_chunks.append(kp_sc.detach().cpu().contiguous())
        self.vp_i8_chunks.append(vp_q.detach().cpu().contiguous())
        self.vp_sc_chunks.append(vp_sc.detach().cpu().contiguous())
        self.km_chunks.append(km_q.detach().cpu().contiguous())
        self.km_sc_chunks.append(km_sc.detach().cpu().contiguous())
        self.vm_chunks.append(vm_q.detach().cpu().contiguous())
        self.vm_sc_chunks.append(vm_sc.detach().cpu().contiguous())
        self.pos_pair_chunks.append(torch.stack([p0, p1], dim=-1).detach().cpu().contiguous())
        self.frame_pair_chunks.append(torch.stack([f0, f1], dim=-1).detach().cpu().contiguous())
        self.yx_pair_chunks.append(torch.stack([y0, y1], dim=-2).detach().cpu().contiguous())
        self.mod_pair_chunks.append(torch.stack([m0, m1], dim=-1).detach().cpu().contiguous())
        self.total_pairs += int(n_pairs)
        self._scan_index = None

    def _flush_staging(self) -> None:
        """Coalesce staged 256-token chunks into contiguous SLAB_SIZE slabs (with pos-sorted involution if enabled)."""
        if self._stg_items == 0:
            return

        def _finalize(stg: List[torch.Tensor]) -> torch.Tensor:
            if len(stg) > 1:
                res = torch.cat(stg, dim=2).contiguous()
            else:
                t0 = stg[0]
                res = t0.clone() if t0._base is not None else t0.contiguous()
            stg.clear()
            return res

        k_i8 = _finalize(self._stg_k_i8)
        k_sc = _finalize(self._stg_k_sc)
        v_i8 = _finalize(self._stg_v_i8)
        v_sc = _finalize(self._stg_v_sc)
        pos = _finalize(self._stg_pos)
        frm = _finalize(self._stg_frame)
        yx = _finalize(self._stg_yx)
        mod = _finalize(self._stg_mod)
        self._stg_items = 0

        if self.involution_mode == "off":
            self.k_i8_chunks.append(k_i8)
            self.k_sc_chunks.append(k_sc)
            self.v_i8_chunks.append(v_i8)
            self.v_sc_chunks.append(v_sc)
            self.pos_chunks.append(pos)
            self.frame_chunks.append(frm)
            self.yx_chunks.append(yx)
            self.mod_chunks.append(mod)
        else:
            self._compress_slab_involution(k_i8, k_sc, v_i8, v_sc, pos, frm, yx, mod)

    def shallow_copy(self) -> "SpatioTemporalC3Archive":
        """Share immutable CPU slab lists across multi-needle query branches (0 MB extra RAM)."""
        self._flush_staging()
        cp = SpatioTemporalC3Archive(
            self.num_kv_heads,
            self.head_dim,
            involution_mode=self.involution_mode,
            int4_k_group_size=self.int4_k_group_size,
            int4_v_group_size=self.int4_v_group_size,
        )
        cp.k_i8_chunks = list(self.k_i8_chunks)
        cp.k_sc_chunks = list(self.k_sc_chunks)
        cp.v_i8_chunks = list(self.v_i8_chunks)
        cp.v_sc_chunks = list(self.v_sc_chunks)
        cp.pos_chunks = list(self.pos_chunks)
        cp.frame_chunks = list(self.frame_chunks)
        cp.yx_chunks = list(self.yx_chunks)
        cp.mod_chunks = list(self.mod_chunks)

        cp.kp_i8_chunks = list(self.kp_i8_chunks)
        cp.kp_sc_chunks = list(self.kp_sc_chunks)
        cp.vp_i8_chunks = list(self.vp_i8_chunks)
        cp.vp_sc_chunks = list(self.vp_sc_chunks)
        cp.km_chunks = list(self.km_chunks)
        cp.km_sc_chunks = list(self.km_sc_chunks)
        cp.vm_chunks = list(self.vm_chunks)
        cp.vm_sc_chunks = list(self.vm_sc_chunks)
        cp.pos_pair_chunks = list(self.pos_pair_chunks)
        cp.frame_pair_chunks = list(self.frame_pair_chunks)
        cp.yx_pair_chunks = list(self.yx_pair_chunks)
        cp.mod_pair_chunks = list(self.mod_pair_chunks)

        cp.total_tokens = self.total_tokens
        cp.total_pairs = self.total_pairs
        cp._unit_centroids_cache = self._unit_centroids_cache
        cp._scan_index = self._scan_index
        cp._active_int4_kg = self._active_int4_kg
        cp._active_int4_vg = self._active_int4_vg
        return cp

    @staticmethod
    def _quantize_int8_per_vec(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(xf / sc).clamp(-127, 127).to(torch.int8)
        return q, sc.bfloat16()

    @staticmethod
    def _quantize_int4_packed(x: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize last dim to symmetric INT4 [-7..7] per-group (packed two nibbles per uint8)."""
        xf = x.float()
        d = int(xf.shape[-1])
        g = max(2, min(int(group_size), d))
        if (d % g) != 0:
            raise ValueError(f"group_size={g} must divide last dim {d}")
        n_g = d // g
        xf_g = xf.reshape(xf.shape[:-1] + (n_g, g))
        sc = xf_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q = torch.round(xf_g / sc).clamp(-7, 7).to(torch.int16).reshape(xf.shape)
        u4 = (q + 8).to(torch.uint8)
        packed = ((u4[..., 0::2] & 0x0F) << 4) | (u4[..., 1::2] & 0x0F)
        return packed.contiguous(), sc.squeeze(-1).bfloat16().contiguous()

    @staticmethod
    def _unpack_int4(packed: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Unpack uint8 nibble pairs back to centered float/bf16 per-group scaled values."""
        hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        lo = (packed & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack([hi, lo], dim=-1).reshape(packed.shape[:-1] + (packed.shape[-1] * 2,))
        sc_d = scale.to(dtype=out_dtype)
        n_g = int(sc_d.shape[-1])
        if n_g == 1:
            return unpacked.to(dtype=out_dtype) * sc_d
        d = int(unpacked.shape[-1])
        return (unpacked.to(dtype=out_dtype).reshape(unpacked.shape[:-1] + (n_g, d // n_g)) * sc_d.unsqueeze(-1)).reshape(
            unpacked.shape
        )

    def _has_data(self) -> bool:
        return self.total_tokens > 0

    def memory_bytes(self) -> Dict[str, int]:
        """Exact host RAM footprint broken into X_+ common KV, X_- detail KV, and metadata."""
        self._flush_staging()

        def _nbytes(lst: List[torch.Tensor]) -> int:
            return sum(int(t.numel()) * int(t.element_size()) for t in lst)

        if self.involution_mode == "off":
            c_bytes = _nbytes(self.k_i8_chunks) + _nbytes(self.k_sc_chunks) + _nbytes(self.v_i8_chunks) + _nbytes(self.v_sc_chunks)
            d_bytes = 0
            m_bytes = _nbytes(self.pos_chunks) + _nbytes(self.frame_chunks) + _nbytes(self.yx_chunks) + _nbytes(self.mod_chunks)
        else:
            c_bytes = _nbytes(self.kp_i8_chunks) + _nbytes(self.kp_sc_chunks) + _nbytes(self.vp_i8_chunks) + _nbytes(self.vp_sc_chunks)
            d_bytes = _nbytes(self.km_chunks) + _nbytes(self.km_sc_chunks) + _nbytes(self.vm_chunks) + _nbytes(self.vm_sc_chunks)
            m_bytes = _nbytes(self.pos_pair_chunks) + _nbytes(self.frame_pair_chunks) + _nbytes(self.yx_pair_chunks) + _nbytes(self.mod_pair_chunks)
        tot_kv = c_bytes + d_bytes
        return {
            "common_kv_bytes": c_bytes,
            "diff_kv_bytes": d_bytes,
            "total_kv_bytes": tot_kv,
            "meta_bytes": m_bytes,
            "total_bytes": tot_kv + m_bytes,
        }

    @torch.no_grad()
    def clone_with_involution_mode(
        self,
        target_mode: str,
        int4_k_group_size: Optional[int] = None,
        int4_v_group_size: Optional[int] = None,
    ) -> "SpatioTemporalC3Archive":
        """Convert archive between modes on CPU for shared-prefix multi-arm evaluation."""
        self._flush_staging()
        eff_kg = self.int4_k_group_size if int4_k_group_size is None else int(int4_k_group_size)
        eff_vg = self.int4_v_group_size if int4_v_group_size is None else int(int4_v_group_size)
        if (
            target_mode == self.involution_mode
            and eff_kg == self.int4_k_group_size
            and eff_vg == self.int4_v_group_size
        ):
            return self.shallow_copy()
        if target_mode not in ("off", "phase_a_int8", "phase_b_int4"):
            raise ValueError(f"Unsupported target_mode: {target_mode}")

        out = SpatioTemporalC3Archive(
            self.num_kv_heads,
            self.head_dim,
            involution_mode=target_mode,
            int4_k_group_size=eff_kg,
            int4_v_group_size=eff_vg,
        )
        if self.involution_mode == "phase_a_int8" and target_mode == "phase_b_int4":
            out.kp_i8_chunks = list(self.kp_i8_chunks)
            out.kp_sc_chunks = list(self.kp_sc_chunks)
            out.vp_i8_chunks = list(self.vp_i8_chunks)
            out.vp_sc_chunks = list(self.vp_sc_chunks)
            out.pos_pair_chunks = list(self.pos_pair_chunks)
            out.frame_pair_chunks = list(self.frame_pair_chunks)
            out.yx_pair_chunks = list(self.yx_pair_chunks)
            out.mod_pair_chunks = list(self.mod_pair_chunks)
            out.total_tokens = self.total_tokens
            out.total_pairs = self.total_pairs
            out._unit_centroids_cache = self._unit_centroids_cache
            out._scan_index = None

            has_vid = any(bool((mp == 2).any()) for mp in self.mod_pair_chunks)
            slab_kg = 128 if has_vid else eff_kg
            slab_vg = 128 if has_vid else eff_vg
            out._active_int4_kg = slab_kg
            out._active_int4_vg = slab_vg

            dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            for km_i8, km_sc, vm_i8, vm_sc in zip(self.km_chunks, self.km_sc_chunks, self.vm_chunks, self.vm_sc_chunks):
                km_f = km_i8.to(device=dev).float() * km_sc.to(device=dev).float()
                vm_f = vm_i8.to(device=dev).float() * vm_sc.to(device=dev).float()
                km4, kms4 = self._quantize_int4_packed(km_f, group_size=slab_kg)
                vm4, vms4 = self._quantize_int4_packed(vm_f, group_size=slab_vg)
                out.km_chunks.append(km4.detach().cpu().contiguous())
                out.km_sc_chunks.append(kms4.detach().cpu().contiguous())
                out.vm_chunks.append(vm4.detach().cpu().contiguous())
                out.vm_sc_chunks.append(vms4.detach().cpu().contiguous())
            return out

        if self.involution_mode == "off" and target_mode in ("phase_a_int8", "phase_b_int4"):
            for ki8, ksc, vi8, vsc, pos, frm, yx, mod in zip(
                self.k_i8_chunks, self.k_sc_chunks, self.v_i8_chunks, self.v_sc_chunks,
                self.pos_chunks, self.frame_chunks, self.yx_chunks, self.mod_chunks
            ):
                out._compress_slab_involution(ki8, ksc, vi8, vsc, pos, frm, yx, mod)
            out.total_tokens = self.total_tokens
            return out

        raise NotImplementedError(f"Conversion {self.involution_mode} -> {target_mode} not implemented")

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
        """Append evicted (B, n_kv, n, D) entries as standard INT8 or Involution SoA chunks on CPU."""
        if k_gpu is None or k_gpu.shape[2] == 0:
            return
        b, n_kv, n_ev, d = k_gpu.shape
        pos_cpu = pos_gpu.to(torch.int32).detach().cpu().contiguous()
        if pos_cpu.ndim == 1:
            pos_cpu = pos_cpu.view(1, 1, n_ev).expand(b, n_kv, n_ev).contiguous()
        frame_cpu = (
            torch.full((b, n_kv, n_ev), -1, dtype=torch.int32)
            if frame_gpu is None
            else frame_gpu.to(torch.int32).detach().cpu().contiguous()
        )
        yx_cpu = (
            torch.zeros((b, n_kv, n_ev, 2), dtype=torch.int16)
            if yx_gpu is None
            else yx_gpu.to(torch.int16).detach().cpu().contiguous()
        )
        mod_cpu = (
            torch.zeros((b, n_kv, n_ev), dtype=torch.int8)
            if mod_gpu is None
            else mod_gpu.to(torch.int8).detach().cpu().contiguous()
        )

        k_q, k_sc = self._quantize_int8_per_vec(k_gpu)
        v_q, v_sc = self._quantize_int8_per_vec(v_gpu)
        kv_q = torch.stack([k_q, v_q], dim=0).detach().cpu().contiguous()
        kv_sc = torch.stack([k_sc, v_sc], dim=0).detach().cpu().contiguous()
        self._stg_k_i8.append(kv_q[0])
        self._stg_v_i8.append(kv_q[1])
        self._stg_k_sc.append(kv_sc[0])
        self._stg_v_sc.append(kv_sc[1])
        self._stg_pos.append(pos_cpu)
        self._stg_frame.append(frame_cpu)
        self._stg_yx.append(yx_cpu)
        self._stg_mod.append(mod_cpu)
        self._stg_items += int(n_ev)
        self.total_tokens += int(n_ev)
        if self._stg_items >= self.SLAB_SIZE:
            self._flush_staging()
        self._unit_centroids_cache = None
        self._scan_index = None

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
        q_levels = torch.tensor([0.50, 0.95], device=sc.device, dtype=torch.float32)
        for bi in range(b):
            for hi in range(n_kv):
                v = sc[bi, hi][~pad_mask[bi, hi]]
                if v.numel() < 8:
                    continue
                vs = v[::stride].float() if stride > 1 else v.float()
                q_vals = torch.quantile(vs, q_levels)
                q50, q95 = q_vals[0], q_vals[1]
                s0 = ((q95 - q50) / 1.64485).clamp(min=0.25)
                out[bi, hi] = (sc[bi, hi].float() - q50) / s0
        return out.masked_fill(pad_mask, -1e9)

    @staticmethod
    def _robust_z_per_head_fast(sc: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Bit-identical vectorized robust normalization per (B, KV head)."""
        n_tok = sc.shape[2]
        stride = max(1, n_tok // 32768)
        valid = ~pad_mask
        v_cnt = valid.sum(dim=-1, keepdim=True)
        idx_v = torch.cumsum(valid.to(torch.int64), dim=-1) - 1
        keep = valid & ((idx_v % stride) == 0)
        vals = torch.where(keep, sc.float(), float("nan"))
        q_levels = torch.tensor([0.50, 0.95], device=sc.device, dtype=torch.float32)
        q_b = torch.nanquantile(vals, q_levels, dim=-1)
        q50 = q_b[0].unsqueeze(-1)
        q95 = q_b[1].unsqueeze(-1)
        s0 = ((q95 - q50) / 1.64485).clamp(min=0.25)
        out_z = (sc.float() - q50) / s0
        skip = v_cnt < 8
        out = torch.where(skip, sc.float(), out_z).to(dtype=sc.dtype)
        return out.masked_fill(pad_mask, -1e9)

    def _get_sorted_excl_pos_cpu(self, exclude_pos: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Cache sorted CPU int32 copy of exclude_pos (c2_pos) keyed by pointer+shape+first/last."""
        if exclude_pos is None or exclude_pos.numel() == 0:
            return None
        ex = exclude_pos
        if ex.ndim == 1:
            ex = ex.view(1, 1, -1).expand(1, self.num_kv_heads, -1)
        elif ex.shape[1] == 1 and self.num_kv_heads > 1:
            ex = ex.expand(1, self.num_kv_heads, -1)
        key = (int(exclude_pos.data_ptr()), tuple(int(s) for s in exclude_pos.shape), int(ex.shape[-1]))
        if self._cached_excl_pos_key == key and self._cached_excl_pos_cpu is not None:
            return self._cached_excl_pos_cpu
        ex_cpu = ex[0].to(device="cpu", dtype=torch.int32).contiguous()
        ex_s, _ = torch.sort(ex_cpu, dim=-1)
        self._cached_excl_pos_key = key
        self._cached_excl_pos_cpu = ex_s.contiguous()
        return self._cached_excl_pos_cpu

    def _compute_pre_moments_cpu(
        self, q_probe_cpu: torch.Tensor, scale: float, idx_obj: Dict[str, Any]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if "mom_S" not in idx_obj:
            return None, None
        q64 = q_probe_cpu.double()
        denom_n = idx_obj["mom_N"].clamp(min=1.0).unsqueeze(-1)
        mu64 = (scale * torch.bmm(q64, idx_obj["mom_S"].unsqueeze(-1)).squeeze(-1)) / denom_n
        mq64 = torch.bmm(q64, idx_obj["mom_M"])
        e2_64 = ((scale * scale) * (mq64 * q64).sum(dim=-1)) / denom_n
        var64 = (e2_64 - mu64 * mu64).clamp(min=1e-6)
        std32 = torch.sqrt(var64).float().clamp(min=1e-3)
        return mu64.float().contiguous(), (1.0 / std32).contiguous()

    def _ensure_scan_index(self, need_ann_centroids: Optional[bool] = None) -> Dict[str, Any]:
        """Build or return cached moments, L2 key norms, unit spans, and (optionally) I2 tile centroids."""
        self._flush_staging()
        if need_ann_centroids is None:
            need_ann_centroids = (self.SCAN_BACKEND == "avx512_ann")
        key = (len(self.kp_i8_chunks), int(self.total_pairs))
        if self._scan_index is not None and self._scan_index.get("key") == key:
            if (not need_ann_centroids) or self._scan_index.get("has_ann_centroids", False):
                return self._scan_index

        t0 = time.perf_counter()
        is_inv = self.involution_mode != "off"
        if (not is_inv) or (not self._has_data()) or c3_bridge is None or (not c3_bridge.AVAILABLE) or self.head_dim != 128:
            idx = {"key": key, "too_many_units": True, "has_ann_centroids": False, "is_contiguous": False, "index_build_ms": 0.0, "index_bytes": 0}
            self._scan_index = idx
            return idx

        # Reuse already-computed core index if only ANN centroids need to be appended
        if self._scan_index is not None and self._scan_index.get("key") == key and "mom_S" in self._scan_index:
            idx = dict(self._scan_index)
        else:
            # Exact 1st/2nd key moments (built from BF16-dequantized kp_b/km_b for exact H1_bf16 parity!)
            # plus key-mean-centered BF16 upper-rounded L2 norms ||k_t - mu_K||_2 * 1.005 in k_norm_pair [n_kv, P_tot, 2].
            dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            mom_S = torch.zeros((self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float64)
            mom_M = torch.zeros((self.num_kv_heads, self.head_dim, self.head_dim), device=dev, dtype=torch.float64)
            mom_N = torch.zeros((self.num_kv_heads,), device=dev, dtype=torch.float64)
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            is_video = False
            for ci in range(len(self.kp_i8_chunks)):
                if (not is_video) and bool((self.mod_pair_chunks[ci] == 2).any()):
                    is_video = True
                kp_b = self.kp_i8_chunks[ci][0].to(dev).bfloat16() * self.kp_sc_chunks[ci][0].to(dev).bfloat16()
                if self.involution_mode == "phase_a_int8":
                    km_b = self.km_chunks[ci][0].to(dev).bfloat16() * self.km_sc_chunks[ci][0].to(dev).bfloat16()
                else:
                    km_b = self._unpack_int4(
                        self.km_chunks[ci][0].to(dev),
                        self.km_sc_chunks[ci][0].to(dev),
                        torch.bfloat16,
                    )
                pos_c = self.pos_pair_chunks[ci][0].to(dev)
                m0 = pos_c[..., 0] >= 0
                m1 = pos_c[..., 1] >= 0
                kp_f = kp_b.float()
                km_f = km_b.float()
                t0_f = kp_f + km_f
                t1_f = kp_f - km_f

                t0_k = torch.where(m0.unsqueeze(-1), t0_f.double(), z0)
                t1_k = torch.where(m1.unsqueeze(-1), t1_f.double(), z0)
                mom_N += m0.sum(dim=-1).double() + m1.sum(dim=-1).double()
                mom_S += t0_k.sum(dim=1) + t1_k.sum(dim=1)
                mom_M += torch.bmm(t0_k.transpose(1, 2), t0_k) + torch.bmm(t1_k.transpose(1, 2), t1_k)

            mu_k_dev = (mom_S / mom_N.clamp(min=1.0).unsqueeze(-1)).float()
            kn_parts: List[torch.Tensor] = []
            mu_k_b = mu_k_dev.unsqueeze(1)
            for ci in range(len(self.kp_i8_chunks)):
                kp_b = self.kp_i8_chunks[ci][0].to(dev).bfloat16() * self.kp_sc_chunks[ci][0].to(dev).bfloat16()
                if self.involution_mode == "phase_a_int8":
                    km_b = self.km_chunks[ci][0].to(dev).bfloat16() * self.km_sc_chunks[ci][0].to(dev).bfloat16()
                else:
                    km_b = self._unpack_int4(
                        self.km_chunks[ci][0].to(dev),
                        self.km_sc_chunks[ci][0].to(dev),
                        torch.bfloat16,
                    )
                kp_f = kp_b.float()
                km_f = km_b.float()
                kn0 = torch.linalg.vector_norm((kp_f + km_f) - mu_k_b, dim=-1) * 1.005
                kn1 = torch.linalg.vector_norm((kp_f - km_f) - mu_k_b, dim=-1) * 1.005
                kn_parts.append(torch.stack([kn0, kn1], dim=-1).bfloat16().cpu())

            mom_S_cpu = mom_S.cpu().contiguous()
            mom_M_cpu = mom_M.cpu().contiguous()
            mom_N_cpu = mom_N.cpu().contiguous()
            mu_k_cpu = mu_k_dev.cpu().contiguous()
            k_norm_pair = (torch.cat(kn_parts, dim=1) if len(kn_parts) > 1 else kn_parts[0]).contiguous()
            del mom_S, mom_M, mom_N, mu_k_dev, kn_parts

            # Precompute sorted_to_raw + contiguous unit spans on CPU (zero duplicated metadata arrays!)
            spans = c3_bridge.build_unit_spans(
                self.pos_pair_chunks,
                self.frame_pair_chunks,
                self.num_kv_heads,
                max_units=32768,
            )
            mom_bytes = (
                mom_S_cpu.numel() * mom_S_cpu.element_size()
                + mom_M_cpu.numel() * mom_M_cpu.element_size()
                + mom_N_cpu.numel() * mom_N_cpu.element_size()
                + mu_k_cpu.numel() * mu_k_cpu.element_size()
            )
            span_bytes = (
                k_norm_pair.numel() * k_norm_pair.element_size()
                + spans["sorted_to_raw"].numel() * spans["sorted_to_raw"].element_size()
                + spans["uniq_u"].numel() * spans["uniq_u"].element_size()
                + spans["span_start"].numel() * spans["span_start"].element_size()
                + spans["span_end"].numel() * spans["span_end"].element_size()
            )
            num_u = int(spans["num_u"])
            idx = {
                "key": key,
                "too_many_units": bool(num_u == 0 or num_u >= 32767),
                "has_ann_centroids": False,
                "is_video": bool(is_video),
                "mom_S": mom_S_cpu,
                "mom_M": mom_M_cpu,
                "mom_N": mom_N_cpu,
                "mu_k": mu_k_cpu,
                "k_norm_pair": k_norm_pair,
                "sorted_to_raw": spans["sorted_to_raw"],
                "uniq_u": spans["uniq_u"],
                "num_u": num_u,
                "span_start": spans["span_start"],
                "span_end": spans["span_end"],
                "is_contiguous": bool(spans["is_contiguous"]),
                "chunk_np": spans["chunk_np"],
                "ptr_cache": c3_bridge.build_ptr_cache(
                    self.kp_i8_chunks, self.kp_sc_chunks,
                    self.vp_i8_chunks, self.vp_sc_chunks,
                    self.km_chunks, self.km_sc_chunks,
                    self.vm_chunks, self.vm_sc_chunks,
                    self.pos_pair_chunks, self.frame_pair_chunks,
                    self.yx_pair_chunks, self.mod_pair_chunks,
                ),
                "index_build_ms": (time.perf_counter() - t0) * 1000.0,
                "index_bytes": int(mom_bytes + span_bytes),
            }

        if need_ann_centroids and (not idx.get("has_ann_centroids", False)) and (not idx.get("too_many_units", False)):
            t_c0 = time.perf_counter()
            cen_i8, cen_sc, cen_valid, _ = c3_bridge.compute_centroids(
                self.kp_i8_chunks,
                self.kp_sc_chunks,
                self.pos_pair_chunks,
                self.num_kv_heads,
                self.head_dim,
                compute_kp_sum=False,
            )
            all_pos = torch.cat(self.pos_pair_chunks, dim=2) if len(self.pos_pair_chunks) > 1 else self.pos_pair_chunks[0]
            all_frm = torch.cat(self.frame_pair_chunks, dim=2) if len(self.frame_pair_chunks) > 1 else self.frame_pair_chunks[0]
            pos0 = all_pos[0]
            frm0 = all_frm[0]
            u_ids = self._compute_unit_ids(pos0, frm0)
            val_m = pos0 >= 0
            uniq_u = torch.unique(u_ids[val_m], sorted=True)
            num_u = int(uniq_u.numel())
            u_idx = torch.searchsorted(uniq_u, u_ids).clamp(0, num_u - 1)
            pair_unit = torch.where(val_m, u_idx, torch.full_like(u_idx, -1)).to(torch.int16).contiguous()

            lo_parts: List[torch.Tensor] = []
            hi_parts: List[torch.Tensor] = []
            p_off = 0
            for c in self.kp_i8_chunks:
                n_p_c = int(c.shape[2])
                t_c = (n_p_c + 15) // 16
                pu_c = pair_unit[:, p_off : p_off + n_p_c, :]
                p_off += n_p_c
                if (n_p_c % 16) != 0:
                    pu_c = F.pad(pu_c, (0, 0, 0, t_c * 16 - n_p_c), value=-1)
                pu_t = pu_c.reshape(self.num_kv_heads, t_c, 32)
                vm_t = pu_t >= 0
                has_v = vm_t.any(dim=-1)
                first_i = vm_t.to(torch.int64).argmax(dim=-1)
                last_i = 31 - torch.flip(vm_t, dims=[-1]).to(torch.int64).argmax(dim=-1)
                u_lo = torch.where(has_v, torch.gather(pu_t, 2, first_i.unsqueeze(-1)).squeeze(-1), torch.full_like(first_i, -1, dtype=torch.int16))
                u_hi = torch.where(has_v, torch.gather(pu_t, 2, last_i.unsqueeze(-1)).squeeze(-1), torch.full_like(last_i, -1, dtype=torch.int16))
                lo_parts.append(u_lo)
                hi_parts.append(u_hi)
            tile_u_lo = torch.cat(lo_parts, dim=1).contiguous() if len(lo_parts) > 1 else lo_parts[0].contiguous()
            tile_u_hi = torch.cat(hi_parts, dim=1).contiguous() if len(hi_parts) > 1 else hi_parts[0].contiguous()
            ann_bytes = (
                cen_i8.numel() * cen_i8.element_size()
                + cen_sc.numel() * cen_sc.element_size()
                + cen_valid.numel() * cen_valid.element_size()
                + pair_unit.numel() * pair_unit.element_size()
                + tile_u_lo.numel() * tile_u_lo.element_size()
                + tile_u_hi.numel() * tile_u_hi.element_size()
            )
            idx["cen_i8"] = cen_i8
            idx["cen_sc"] = cen_sc
            idx["cen_valid"] = cen_valid
            idx["pair_unit"] = pair_unit
            idx["tile_u_lo"] = tile_u_lo
            idx["tile_u_hi"] = tile_u_hi
            idx["has_ann_centroids"] = True
            idx["index_build_ms"] = float(idx.get("index_build_ms", 0.0)) + (time.perf_counter() - t_c0) * 1000.0
            idx["index_bytes"] = int(idx.get("index_bytes", 0)) + int(ann_bytes)

        self._scan_index = idx
        return idx

    def warm_scan_index(self) -> Dict[str, Any]:
        """Prebuild CPU scan index outside timed sections."""
        self._flush_staging()
        if self.involution_mode == "off" or not self._has_data() or self.num_kv_heads <= 0 or self.head_dim != 128:
            return {"index_build_ms": 0.0, "index_bytes": 0}
        idx = self._ensure_scan_index()
        return {"index_build_ms": float(idx.get("index_build_ms", 0.0)), "index_bytes": int(idx.get("index_bytes", 0))}

    @staticmethod
    def _aggregate_unit_scores(
        z_norm: torch.Tensor,
        all_unit: torch.Tensor,
        invalid_mask: torch.Tensor,
        top_m: int = 8,
        min_u_cnt: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized O(N log N) unit evidence aggregation with soft tiny-fragment attenuation."""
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
        # Soft-attenuate tiny 1-3 token vision-boundary fragments instead of shifting global MAD pool
        eff_min_cnt = min_u_cnt if int(cnt_hu.max().item()) >= (min_u_cnt * 4) else 1
        if eff_min_cnt > 1:
            denom_hu = torch.where(
                cnt_hu < eff_min_cnt, torch.full_like(top_cnt_hu, float(top_m)), top_cnt_hu.clamp(min=1.0)
            )
        else:
            denom_hu = top_cnt_hu.clamp(min=1.0)
        e_hu = sum_hu / denom_hu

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
        query_agg_mode: str = "amax",
        compute_cov_scores: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        """Compute exact single-token chronological scores & metadata via GPU J-linear bilinear identity sp +/- sm."""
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
        SpatioTemporalC3Archive.T_EFF_LOG.append(t_eff)

        q_probe_5d = q_slice.to(out_dtype).reshape(b, n_kv, n_rep, t_eff, d)
        scale = 1.0 / math.sqrt(float(d))
        if query_salience_mode == "zscore_salience" and t_eff >= 4:
            q_unit = F.normalize(q_probe_5d.float(), dim=-1, eps=1e-6)
            q_mean = F.normalize(q_unit.mean(dim=3, keepdim=True), dim=-1, eps=1e-6)
            w_q = (0.5 + 0.5 * (1.0 - (q_unit * q_mean).sum(dim=-1)).clamp(0.0, 2.0)).reshape(
                b, n_kv, n_rep * t_eff, 1
            )
        else:
            w_q = None
        # Keep q_probe unscaled to match exact FP32 score scale bit-for-bit
        q_probe = q_probe_5d.reshape(b, n_kv, n_rep * t_eff, d)

        self._flush_staging()
        is_inv = self.involution_mode != "off"

        backend = self.SCAN_BACKEND
        if backend != "gpu_legacy" and is_inv:
            bridge_ok = (
                c3_bridge is not None
                and c3_bridge.AVAILABLE
                and b == 1
                and d == 128
            )
            if not bridge_ok:
                SpatioTemporalC3Archive.FALLBACK_COUNT += 1
            else:
                q_probe_cpu = q_probe[0].float().cpu().contiguous()
                w_q_cpu = w_q[0, :, :, 0].float().cpu().contiguous() if w_q is not None else None
                km_mode = 0 if self.involution_mode == "phase_a_int8" else 1
                km_group = 128 if km_mode == 0 else int(self._active_int4_kg or self.int4_k_group_size)
                do_zscore = query_salience_mode == "zscore_salience"
                want_cov = bool(compute_cov_scores and t_eff >= 6 and do_zscore)

                use_ann = backend == "avx512_ann"
                idx_obj = self._ensure_scan_index(need_ann_centroids=use_ann)
                if use_ann and idx_obj.get("too_many_units", False):
                    SpatioTemporalC3Archive.FALLBACK_COUNT += 1
                    use_ann = False

                pre_mu, pre_istd = (
                    self._compute_pre_moments_cpu(q_probe_cpu, scale, idx_obj)
                    if do_zscore
                    else (None, None)
                )

                if backend in ("avx512_j1_bf16", "avx512_j2_fused", "avx512_j3_qcluster"):
                    q_bf16_cpu = q_probe[0].to(torch.bfloat16).cpu().contiguous()
                    mimic_spsm = bool(self.J1_CFG.get("mimic_bf16_spsm", True))
                    r_cnt = n_rep * t_eff
                    n_tok_tot = int(self.total_pairs) * 2
                    is_vid = bool(idx_obj.get("is_video", False))
                    use_j3 = (
                        (backend == "avx512_j3_qcluster")
                        and do_zscore
                        and (r_cnt > int(self.J3_CFG.get("r_thresh", 256)))
                        and (n_tok_tot >= int(self.J3_CFG.get("min_tokens", 65536)))
                        and ((not bool(self.J3_CFG.get("video_only", True))) or is_vid)
                    )
                    if use_j3:
                        out_sc_cpu, out_cov_cpu, _, stg_ms = c3_bridge.score_qcluster_bf16(
                            self.kp_i8_chunks,
                            self.kp_sc_chunks,
                            self.km_chunks,
                            self.km_sc_chunks,
                            self.pos_pair_chunks,
                            n_kv,
                            d,
                            km_mode,
                            km_group,
                            idx_obj["k_norm_pair"],
                            q_bf16_cpu,
                            n_rep,
                            t_eff,
                            do_zscore=do_zscore,
                            col_center_beta=float(col_center_beta),
                            w_q=w_q_cpu,
                            query_agg_mode=query_agg_mode,
                            want_cov=want_cov,
                            mimic_bf16_spsm=mimic_spsm,
                            pre_mu=pre_mu,
                            pre_istd=pre_istd,
                            k_q=int(self.J3_CFG.get("k_q", 32)),
                            top_m=int(self.J3_CFG.get("top_m", 8192)),
                            alpha=float(self.J3_CFG.get("alpha", 1.0)),
                            mu_k=idx_obj.get("mu_k"),
                            bg_sample=int(self.J3_CFG.get("bg_sample", 1024)),
                            n_outliers=int(self.J3_CFG.get("n_outliers", 4)),
                            ptr_cache=idx_obj.get("ptr_cache"),
                        )
                        SpatioTemporalC3Archive.J3_DISPATCH_COUNT += 1
                        SpatioTemporalC3Archive.LAST_J3_STAGE_MS = stg_ms
                        sl_sc, sl_cov = None, None
                        out_sc_pin = out_sc_cpu
                        out_cov_pin = out_cov_cpu
                    else:
                        out_sc_pin, sl_sc, out_cov_pin, sl_cov = c3_bridge.score_exact_bf16(
                            self.kp_i8_chunks,
                            self.kp_sc_chunks,
                            self.km_chunks,
                            self.km_sc_chunks,
                            self.pos_pair_chunks,
                            n_kv,
                            d,
                            km_mode,
                            km_group,
                            q_bf16_cpu,
                            n_rep,
                            t_eff,
                            do_zscore=do_zscore,
                            col_center_beta=float(col_center_beta),
                            w_q=w_q_cpu,
                            query_agg_mode=query_agg_mode,
                            want_cov=want_cov,
                            mimic_bf16_spsm=mimic_spsm,
                            pre_mu=None,
                            pre_istd=None,
                            use_cpu_scratch=False,
                            ptr_cache=idx_obj.get("ptr_cache"),
                        )
                        SpatioTemporalC3Archive.J2_DISPATCH_COUNT += 1
                    meta = c3_bridge.concat_meta(
                        self.pos_pair_chunks,
                        self.frame_pair_chunks,
                        self.yx_pair_chunks,
                        self.mod_pair_chunks,
                        n_kv,
                    )
                    if sl_sc is not None:
                        all_sc = c3_bridge.PINNED_POOL.to_gpu("exact_sc", out_sc_pin, sl_sc, device)
                    else:
                        all_sc = out_sc_pin.to(device=device, non_blocking=False)
                    if out_cov_pin is not None:
                        cov_score_out = (
                            c3_bridge.PINNED_POOL.to_gpu("exact_cov", out_cov_pin, sl_cov, device)
                            if sl_cov is not None
                            else out_cov_pin.to(device=device, non_blocking=False)
                        )
                    else:
                        cov_score_out = None
                    all_pos = c3_bridge.PINNED_POOL.to_gpu("meta_pos", meta["pos"], meta["slot_pos"], device)
                    all_frame = c3_bridge.PINNED_POOL.to_gpu("meta_frm", meta["frm"], meta["slot_frm"], device)
                    all_yx = c3_bridge.PINNED_POOL.to_gpu("meta_yx", meta["yx"], meta["slot_yx"], device)
                    all_mod = c3_bridge.PINNED_POOL.to_gpu("meta_mod", meta["mod"], meta["slot_mod"], device)

                    order = torch.argsort(all_pos, dim=2)
                    all_sc = torch.gather(all_sc, 2, order)
                    if cov_score_out is not None:
                        cov_score_out = torch.gather(cov_score_out, 2, order)
                    all_pos_sorted = torch.gather(all_pos, 2, order)
                    all_frame_sorted = torch.gather(all_frame, 2, order)
                    all_mod_sorted = torch.gather(all_mod, 2, order)
                    all_yx_sorted = torch.gather(all_yx, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))
                    pad_mask = all_pos_sorted < 0
                    if pad_mask.any():
                        all_sc = all_sc.masked_fill(pad_mask, -1e9)
                        if cov_score_out is not None:
                            cov_score_out = cov_score_out.masked_fill(pad_mask, -1e9)
                    return all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask, cov_score_out

                if use_ann:
                    q_terms = int(self.ANN_CFG.get("q_terms", 1))
                    q_pack = c3_bridge.quantize_q(q_probe_cpu, terms=q_terms)
                    tile_sc = c3_bridge.coarse_tile_scores(
                        idx_obj["cen_i8"],
                        idx_obj["cen_sc"],
                        idx_obj["cen_valid"],
                        q_pack,
                        t_eff,
                        col_center_beta=float(col_center_beta),
                        w_q=w_q_cpu,
                    )
                    num_u = int(idx_obj["num_u"])
                    u_sc_h = torch.full((n_kv, num_u), -1e9, dtype=torch.float32)
                    for u_end in (idx_obj["tile_u_lo"], idx_obj["tile_u_hi"]):
                        m_u = u_end >= 0
                        if m_u.any():
                            u_safe = u_end.to(torch.int64).clamp(0, num_u - 1)
                            vals_u = torch.where(m_u, tile_sc, torch.full_like(tile_sc, -1e9))
                            u_sc_h.scatter_reduce_(1, u_safe, vals_u, reduce="amax", include_self=True)
                    has_h = u_sc_h > -1e8
                    cnt_h = has_h.float().sum(dim=0)
                    mean_u = torch.where(has_h, u_sc_h, torch.zeros_like(u_sc_h)).sum(dim=0) / cnt_h.clamp(min=1.0)
                    max_u = u_sc_h.amax(dim=0)
                    any_h = has_h.any(dim=0)
                    e_u = torch.where(any_h, mean_u + 0.5 * max_u, torch.full_like(mean_u, -1e9))

                    eff_kr = max(float(self.ANN_CFG.get("keep_ratio", 0.20)), 0.40) if num_u <= 256 else float(self.ANN_CFG.get("keep_ratio", 0.20))
                    eff_mu = max(int(self.ANN_CFG.get("min_units", 16)), 48) if num_u <= 256 else int(self.ANN_CFG.get("min_units", 16))
                    eff_bs = min(int(self.ANN_CFG.get("bg_stride", 8)), 4) if num_u <= 256 else int(self.ANN_CFG.get("bg_stride", 8))

                    k_cand = min(
                        num_u,
                        max(eff_mu, math.ceil(eff_kr * num_u)),
                    )
                    _, top_c = torch.topk(e_u, k=k_cand)
                    unit_cand = torch.zeros((num_u,), dtype=torch.uint8)
                    unit_cand[top_c] = 1
                    if self._ann_force_units:
                        uniq_u = idx_obj["uniq_u"]
                        f_t = torch.tensor([int(x) for x in self._ann_force_units], dtype=torch.int64)
                        f_idx = torch.searchsorted(uniq_u, f_t).clamp(0, num_u - 1)
                        f_ok = uniq_u[f_idx] == f_t
                        if f_ok.any():
                            unit_cand[f_idx[f_ok]] = 1

                    ann_res = c3_bridge.score_ann(
                        self.kp_i8_chunks,
                        self.kp_sc_chunks,
                        self.km_chunks,
                        self.km_sc_chunks,
                        self.pos_pair_chunks,
                        self.frame_pair_chunks,
                        self.yx_pair_chunks,
                        self.mod_pair_chunks,
                        n_kv,
                        d,
                        km_mode,
                        km_group,
                        idx_obj["pair_unit"],
                        unit_cand,
                        eff_bs,
                        q_pack,
                        n_rep,
                        t_eff,
                        do_zscore=do_zscore,
                        col_center_beta=float(col_center_beta),
                        w_q=w_q_cpu,
                        query_agg_mode=query_agg_mode,
                        want_cov=want_cov,
                        mimic_bf16=True,
                        pre_mu=pre_mu,
                        pre_istd=pre_istd,
                    )
                    out_cnt = ann_res["out_cnt"]
                    max_cnt = int(out_cnt.max().item())
                    out_sc_c = ann_res["out_sc"]
                    out_cov_c = ann_res["out_cov"]
                    out_raw_c = ann_res["out_raw_tok"]
                    out_pos_c = ann_res["out_pos"]
                    out_frm_c = ann_res["out_frm"]
                    out_yx_c = ann_res["out_yx"]
                    out_mod_c = ann_res["out_mod"]
                    for hi in range(n_kv):
                        ch = int(out_cnt[hi].item())
                        if ch < max_cnt:
                            out_sc_c[hi, ch:max_cnt] = -1e4
                            out_pos_c[hi, ch:max_cnt] = -1
                            out_frm_c[hi, ch:max_cnt] = -1
                            out_yx_c[hi, ch:max_cnt, :] = 0
                            out_mod_c[hi, ch:max_cnt] = 0
                            out_raw_c[hi, ch:max_cnt] = 0
                            if out_cov_c is not None:
                                out_cov_c[hi, ch:max_cnt] = -1e4

                    all_sc_c = c3_bridge.PINNED_POOL.to_gpu("ann_sc", out_sc_c[:, :max_cnt], ann_res["slot_sc"], device).unsqueeze(0)
                    all_pos_c = c3_bridge.PINNED_POOL.to_gpu("ann_pos", out_pos_c[:, :max_cnt], ann_res["slot_pos"], device).unsqueeze(0)
                    all_frame_c = c3_bridge.PINNED_POOL.to_gpu("ann_frm", out_frm_c[:, :max_cnt], ann_res["slot_frm"], device).unsqueeze(0)
                    all_yx_c = c3_bridge.PINNED_POOL.to_gpu("ann_yx", out_yx_c[:, :max_cnt, :], ann_res["slot_yx"], device).unsqueeze(0)
                    all_mod_c = c3_bridge.PINNED_POOL.to_gpu("ann_mod", out_mod_c[:, :max_cnt], ann_res["slot_mod"], device).unsqueeze(0)
                    raw_tok_gpu = c3_bridge.PINNED_POOL.to_gpu("ann_raw", out_raw_c[:, :max_cnt], ann_res["slot_raw"], device).unsqueeze(0)
                    cov_c = (
                        c3_bridge.PINNED_POOL.to_gpu("ann_cov", out_cov_c[:, :max_cnt], ann_res["slot_cov"], device).unsqueeze(0)
                        if out_cov_c is not None
                        else None
                    )
                    pos_ord = torch.argsort(all_pos_c, dim=2)
                    order = torch.gather(raw_tok_gpu, 2, pos_ord)
                    all_sc = torch.gather(all_sc_c, 2, pos_ord)
                    cov_score_out = torch.gather(cov_c, 2, pos_ord) if cov_c is not None else None
                    all_pos_sorted = torch.gather(all_pos_c, 2, pos_ord)
                    all_frame_sorted = torch.gather(all_frame_c, 2, pos_ord)
                    all_mod_sorted = torch.gather(all_mod_c, 2, pos_ord)
                    all_yx_sorted = torch.gather(all_yx_c, 2, pos_ord.unsqueeze(-1).expand(-1, -1, -1, 2))
                    pad_mask = all_pos_sorted < 0
                    if pad_mask.any():
                        all_sc = all_sc.masked_fill(pad_mask, -1e9)
                        if cov_score_out is not None:
                            cov_score_out = cov_score_out.masked_fill(pad_mask, -1e9)
                    return all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask, cov_score_out

                # Arm I1 (Exact AVX-512 VNNI)
                i1_terms = int(self.ANN_CFG.get("i1_q_terms", 1))
                q_pack = c3_bridge.quantize_q(q_probe_cpu, terms=i1_terms)
                out_sc_pin, sl_sc, out_cov_pin, sl_cov = c3_bridge.score_exact(
                    self.kp_i8_chunks,
                    self.kp_sc_chunks,
                    self.km_chunks,
                    self.km_sc_chunks,
                    self.pos_pair_chunks,
                    n_kv,
                    d,
                    km_mode,
                    km_group,
                    q_pack,
                    n_rep,
                    t_eff,
                    do_zscore=do_zscore,
                    col_center_beta=float(col_center_beta),
                    w_q=w_q_cpu,
                    query_agg_mode=query_agg_mode,
                    want_cov=want_cov,
                    mimic_bf16=True,
                    pre_mu=pre_mu,
                    pre_istd=pre_istd,
                )
                meta = c3_bridge.concat_meta(
                    self.pos_pair_chunks,
                    self.frame_pair_chunks,
                    self.yx_pair_chunks,
                    self.mod_pair_chunks,
                    n_kv,
                )
                all_sc = c3_bridge.PINNED_POOL.to_gpu("exact_sc", out_sc_pin, sl_sc, device)
                cov_score_out = (
                    c3_bridge.PINNED_POOL.to_gpu("exact_cov", out_cov_pin, sl_cov, device)
                    if out_cov_pin is not None
                    else None
                )
                all_pos = c3_bridge.PINNED_POOL.to_gpu("meta_pos", meta["pos"], meta["slot_pos"], device)
                all_frame = c3_bridge.PINNED_POOL.to_gpu("meta_frm", meta["frm"], meta["slot_frm"], device)
                all_yx = c3_bridge.PINNED_POOL.to_gpu("meta_yx", meta["yx"], meta["slot_yx"], device)
                all_mod = c3_bridge.PINNED_POOL.to_gpu("meta_mod", meta["mod"], meta["slot_mod"], device)

                order = torch.argsort(all_pos, dim=2)
                all_sc = torch.gather(all_sc, 2, order)
                if cov_score_out is not None:
                    cov_score_out = torch.gather(cov_score_out, 2, order)
                all_pos_sorted = torch.gather(all_pos, 2, order)
                all_frame_sorted = torch.gather(all_frame, 2, order)
                all_mod_sorted = torch.gather(all_mod, 2, order)
                all_yx_sorted = torch.gather(all_yx, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))
                pad_mask = all_pos_sorted < 0
                if pad_mask.any():
                    all_sc = all_sc.masked_fill(pad_mask, -1e9)
                    if cov_score_out is not None:
                        cov_score_out = cov_score_out.masked_fill(pad_mask, -1e9)
                return all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask, cov_score_out

        k_chunks = self.kp_i8_chunks if is_inv else self.k_i8_chunks
        s_chunks = self.kp_sc_chunks if is_inv else self.k_sc_chunks
        p_chunks = self.pos_pair_chunks if is_inv else self.pos_chunks
        f_chunks = self.frame_pair_chunks if is_inv else self.frame_chunks
        y_chunks = self.yx_pair_chunks if is_inv else self.yx_chunks
        m_chunks = self.mod_pair_chunks if is_inv else self.mod_chunks

        n_chunks = len(k_chunks)
        pos_tiles: List[torch.Tensor] = []
        frame_tiles: List[torch.Tensor] = []
        yx_tiles: List[torch.Tensor] = []
        mod_tiles: List[torch.Tensor] = []
        has_pads: List[bool] = []

        raw_score_tiles: List[torch.Tensor] = []
        sum_s = torch.zeros((b, n_kv, n_rep * t_eff, 1), device=device, dtype=torch.float64)
        sum_s2 = torch.zeros((b, n_kv, n_rep * t_eff, 1), device=device, dtype=torch.float64)
        valid_tot = torch.zeros((b, n_kv, 1, 1), device=device, dtype=torch.float64)

        for ci in range(n_chunks):
            hp = bool((p_chunks[ci] < 0).any())
            has_pads.append(hp)
            pos_raw = p_chunks[ci].to(device=device, non_blocking=True)
            frm_raw = f_chunks[ci].to(device=device, non_blocking=True)
            yx_raw = y_chunks[ci].to(device=device, non_blocking=True)
            mod_raw = m_chunks[ci].to(device=device, non_blocking=True)

            if is_inv:
                n_p = int(pos_raw.shape[2])
                pos_t = pos_raw.reshape(b, n_kv, 2 * n_p)
                frm_t = frm_raw.reshape(b, n_kv, 2 * n_p)
                yx_t = yx_raw.reshape(b, n_kv, 2 * n_p, 2)
                mod_t = mod_raw.reshape(b, n_kv, 2 * n_p)

                kp = k_chunks[ci].to(device=device, non_blocking=True).to(dtype=out_dtype) * s_chunks[ci].to(
                    device=device, non_blocking=True
                ).to(dtype=out_dtype)
                km_q = self.km_chunks[ci].to(device=device, non_blocking=True)
                km_sc = self.km_sc_chunks[ci].to(device=device, non_blocking=True).to(dtype=out_dtype)
                km = (
                    km_q.to(dtype=out_dtype) * km_sc
                    if self.involution_mode == "phase_a_int8"
                    else self._unpack_int4(km_q, km_sc, out_dtype=out_dtype)
                )
                sp = torch.matmul(q_probe, kp.transpose(-2, -1))
                sm = torch.matmul(q_probe, km.transpose(-2, -1))
                if query_salience_mode == "zscore_salience":
                    sc_tile = torch.empty((b, n_kv, n_rep * t_eff, 2 * n_p), device=device, dtype=out_dtype)
                    sub_p = 2048
                    for p0 in range(0, n_p, sub_p):
                        p1 = min(n_p, p0 + sub_p)
                        sp_c = sp[..., p0:p1]
                        sm_c = sm[..., p0:p1]
                        sc_f = (
                            torch.stack([sp_c + sm_c, sp_c - sm_c], dim=-1)
                            .reshape(b, n_kv, n_rep * t_eff, 2 * (p1 - p0))
                            .float()
                            .mul_(scale)
                        )
                        sc_tile[..., 2 * p0 : 2 * p1] = sc_f.to(out_dtype)
                        if hp:
                            vm = (pos_t[..., 2 * p0 : 2 * p1] >= 0).unsqueeze(2)
                            sc_v = sc_f.masked_fill(~vm, 0.0)
                            valid_tot.add_(vm.sum(dim=-1, keepdim=True, dtype=torch.float32).double())
                        else:
                            sc_v = sc_f
                            valid_tot.add_(float(2 * (p1 - p0)))
                        sum_s.add_(sc_v.sum(dim=-1, keepdim=True).double())
                        sum_s2.add_(sc_v.square_().sum(dim=-1, keepdim=True).double())
                    raw_score_tiles.append(sc_tile)
                else:
                    sc_f = torch.stack([sp + sm, sp - sm], dim=-1).reshape(b, n_kv, n_rep * t_eff, 2 * n_p).float().mul_(scale)
                    raw_score_tiles.append(sc_f.amax(dim=2))
            else:
                pos_t = pos_raw
                frm_t = frm_raw
                yx_t = yx_raw
                mod_t = mod_raw

                # Transfer 1-byte INT8 over PCIe first, then cast on GPU
                k_dt = k_chunks[ci].to(device=device, non_blocking=True).to(dtype=out_dtype) * s_chunks[ci].to(
                    device=device, non_blocking=True
                ).to(dtype=out_dtype)
                sc_raw = torch.matmul(q_probe, k_dt.transpose(-2, -1))
                if query_salience_mode == "zscore_salience":
                    nt_c = int(sc_raw.shape[-1])
                    sc_tile = torch.empty_like(sc_raw)
                    sub_w0 = 4096
                    for s0 in range(0, nt_c, sub_w0):
                        s1 = min(nt_c, s0 + sub_w0)
                        sc_c = sc_raw[..., s0:s1].float().mul_(scale)
                        sc_tile[..., s0:s1] = sc_c.to(out_dtype)
                        if hp:
                            vm = (pos_t[..., s0:s1] >= 0).unsqueeze(2)
                            sc_v = sc_c.masked_fill(~vm, 0.0)
                            valid_tot.add_(vm.sum(dim=-1, keepdim=True, dtype=torch.float32).double())
                        else:
                            sc_v = sc_c
                            valid_tot.add_(float(s1 - s0))
                        sum_s.add_(sc_v.sum(dim=-1, keepdim=True).double())
                        sum_s2.add_(sc_v.square_().sum(dim=-1, keepdim=True).double())
                    raw_score_tiles.append(sc_tile)
                else:
                    raw_score_tiles.append(sc_raw.float().mul_(scale).amax(dim=2))

            pos_tiles.append(pos_t)
            frame_tiles.append(frm_t)
            yx_tiles.append(yx_t)
            mod_tiles.append(mod_t)

        all_pos = torch.cat(pos_tiles, dim=2) if len(pos_tiles) > 1 else pos_tiles[0]
        all_frame = torch.cat(frame_tiles, dim=2) if len(frame_tiles) > 1 else frame_tiles[0]
        all_yx = torch.cat(yx_tiles, dim=2) if len(yx_tiles) > 1 else yx_tiles[0]
        all_mod = torch.cat(mod_tiles, dim=2) if len(mod_tiles) > 1 else mod_tiles[0]

        cov_score_out: Optional[torch.Tensor] = None
        if query_salience_mode == "zscore_salience":
            denom = valid_tot.clamp(min=1.0)
            mu64 = sum_s / denom
            var64 = (sum_s2 / denom) - (mu64 * mu64)
            mu = mu64.float()
            std = torch.sqrt(var64.clamp(min=1e-6)).clamp(min=1e-3).float()
            z_tiles: List[torch.Tensor] = []
            cov_tiles: List[torch.Tensor] = []
            k_cov = min(3, t_eff)
            want_cov = bool(compute_cov_scores and t_eff >= 6)
            need_tok = bool(query_agg_mode == "multi_token" or want_cov)
            sub_w = 4096
            for sc_tile, p_tile, hp in zip(raw_score_tiles, pos_tiles, has_pads):
                nt = int(sc_tile.shape[-1])
                out_t = torch.empty((b, n_kv, nt), device=device, dtype=torch.float32)
                cov_t = torch.empty((b, n_kv, nt), device=device, dtype=torch.float32) if want_cov else None
                for s0 in range(0, nt, sub_w):
                    s1 = min(nt, s0 + sub_w)
                    z = sc_tile[..., s0:s1].float()
                    z.sub_(mu).div_(std)
                    if col_center_beta > 0.0 and t_eff >= 4:
                        z.sub_(z.mean(dim=2, keepdim=True).mul_(float(col_center_beta)))
                    elif w_q is not None:
                        z.mul_(w_q)
                    if hp:
                        z.masked_fill_((p_tile[..., s0:s1] < 0).unsqueeze(2), -1e4)
                    if need_tok:
                        z_tok = z.reshape(b, n_kv, n_rep, t_eff, s1 - s0).amax(dim=2)
                        z_max1 = z_tok.amax(dim=2)
                        z_cov = z_tok.topk(k=k_cov, dim=2).values.mean(dim=2) if k_cov > 1 else z_max1
                        if query_agg_mode == "multi_token":
                            out_t[..., s0:s1] = 0.45 * z_max1 + 0.55 * z_cov
                        else:
                            out_t[..., s0:s1] = z_max1
                        if cov_t is not None:
                            cov_t[..., s0:s1] = z_cov
                    else:
                        out_t[..., s0:s1] = z.amax(dim=2)
                z_tiles.append(out_t)
                if cov_t is not None:
                    cov_tiles.append(cov_t)
            all_sc = torch.cat(z_tiles, dim=2) if len(z_tiles) > 1 else z_tiles[0]
            if cov_tiles:
                cov_score_out = torch.cat(cov_tiles, dim=2) if len(cov_tiles) > 1 else cov_tiles[0]
            del raw_score_tiles, z_tiles, cov_tiles
        else:
            all_sc = torch.cat(raw_score_tiles, dim=2) if len(raw_score_tiles) > 1 else raw_score_tiles[0]
            del raw_score_tiles

        order = torch.argsort(all_pos, dim=2)
        all_sc = torch.gather(all_sc, 2, order)
        if cov_score_out is not None:
            cov_score_out = torch.gather(cov_score_out, 2, order)
        all_pos_sorted = torch.gather(all_pos, 2, order)
        all_frame_sorted = torch.gather(all_frame, 2, order)
        all_mod_sorted = torch.gather(all_mod, 2, order)
        all_yx_sorted = torch.gather(all_yx, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))
        pad_mask = all_pos_sorted < 0
        if any(has_pads):
            all_sc = all_sc.masked_fill(pad_mask, -1e9)
            if cov_score_out is not None:
                cov_score_out = cov_score_out.masked_fill(pad_mask, -1e9)
        return all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask, cov_score_out

    @staticmethod
    def _build_dup_mask(
        all_pos_sorted: torch.Tensor,
        exclude_pos: Optional[torch.Tensor],
        all_pos1_sorted: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if exclude_pos is None or exclude_pos.numel() == 0:
            return torch.zeros_like(all_pos_sorted, dtype=torch.bool)
        ex = exclude_pos.to(device=all_pos_sorted.device, dtype=torch.int32)
        if ex.ndim == 1:
            ex = ex.view(1, 1, -1).expand(all_pos_sorted.shape[0], all_pos_sorted.shape[1], -1)
        elif ex.shape[1] == 1 and all_pos_sorted.shape[1] > 1:
            ex = ex.expand(all_pos_sorted.shape[0], all_pos_sorted.shape[1], -1)
        ex_s, _ = torch.sort(ex, dim=-1)
        ex_max = ex_s.shape[-1] - 1
        idx0 = torch.searchsorted(ex_s, all_pos_sorted).clamp(0, ex_max)
        dup_mask = torch.gather(ex_s, 2, idx0) == all_pos_sorted
        if all_pos1_sorted is not None:
            idx1 = torch.searchsorted(ex_s, all_pos1_sorted).clamp(0, ex_max)
            dup_mask = dup_mask | (torch.gather(ex_s, 2, idx1) == all_pos1_sorted)
        return dup_mask

    def _gather_from_raw_idx(
        self, raw_idx: torch.Tensor, device: torch.device, out_dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy chunk-indexed multi-gather (standard INT8) or exact J^2=I pair restoration (P2)."""
        self._flush_staging()
        if self.involution_mode == "off":
            k_i8, k_sc, v_i8, v_sc, rp_cpu = _chunked_gather_multi(
                [self.k_i8_chunks, self.k_sc_chunks, self.v_i8_chunks, self.v_sc_chunks, self.pos_chunks],
                raw_idx,
            )
            rk = (k_i8.to(device=device).to(dtype=out_dtype) * k_sc.to(device=device).to(dtype=out_dtype)).contiguous()
            rv = (v_i8.to(device=device).to(dtype=out_dtype) * v_sc.to(device=device).to(dtype=out_dtype)).contiguous()
            rp = rp_cpu.to(device=device, dtype=torch.int32).contiguous()
            return rk, rv, rp

        # Single-token J^2 = I restoration: X = X_+ + (-1)^parity * X_-
        if (
            self.SCAN_BACKEND != "gpu_legacy"
            and c3_bridge is not None
            and c3_bridge.AVAILABLE
            and int(raw_idx.shape[0]) == 1
            and self.head_dim == 128
            and out_dtype == torch.bfloat16
        ):
            km_mode = 0 if self.involution_mode == "phase_a_int8" else 1
            km_group = 128 if km_mode == 0 else int(self._active_int4_kg or self.int4_k_group_size)
            vm_group = 128 if km_mode == 0 else int(self._active_int4_vg or self.int4_v_group_size)
            pc = None
            if self._scan_index is not None and self._scan_index.get("key") == (len(self.kp_i8_chunks), int(self.total_pairs)):
                pc = self._scan_index.get("ptr_cache")
            return c3_bridge.gather_bf16(
                self.kp_i8_chunks,
                self.kp_sc_chunks,
                self.vp_i8_chunks,
                self.vp_sc_chunks,
                self.km_chunks,
                self.km_sc_chunks,
                self.vm_chunks,
                self.vm_sc_chunks,
                self.pos_pair_chunks,
                self.num_kv_heads,
                self.head_dim,
                km_mode,
                km_group,
                vm_group,
                raw_idx,
                device,
                ptr_cache=pc,
            )

        pair_idx = torch.div(raw_idx, 2, rounding_mode="floor")
        parity = (raw_idx & 1).to(device=device)
        kp_i8, kp_sc, vp_i8, vp_sc, km_q, km_sc, vm_q, vm_sc, rp_pair = _chunked_gather_multi(
            [
                self.kp_i8_chunks,
                self.kp_sc_chunks,
                self.vp_i8_chunks,
                self.vp_sc_chunks,
                self.km_chunks,
                self.km_sc_chunks,
                self.vm_chunks,
                self.vm_sc_chunks,
                self.pos_pair_chunks,
            ],
            pair_idx,
        )
        kp = kp_i8.to(device=device).to(dtype=out_dtype) * kp_sc.to(device=device).to(dtype=out_dtype)
        vp = vp_i8.to(device=device).to(dtype=out_dtype) * vp_sc.to(device=device).to(dtype=out_dtype)
        km_q_d = km_q.to(device=device)
        km_sc_d = km_sc.to(device=device).to(dtype=out_dtype)
        vm_q_d = vm_q.to(device=device)
        vm_sc_d = vm_sc.to(device=device).to(dtype=out_dtype)

        if self.involution_mode == "phase_a_int8":
            km = km_q_d.to(dtype=out_dtype) * km_sc_d
            vm = vm_q_d.to(dtype=out_dtype) * vm_sc_d
        else:
            km = self._unpack_int4(km_q_d, km_sc_d, out_dtype=out_dtype)
            vm = self._unpack_int4(vm_q_d, vm_sc_d, out_dtype=out_dtype)

        sign = torch.where(
            parity == 0,
            torch.ones_like(parity, dtype=out_dtype),
            -torch.ones_like(parity, dtype=out_dtype),
        ).unsqueeze(-1)
        rk = (kp + sign * km).contiguous()
        rv = (vp + sign * vm).contiguous()
        rp_d = rp_pair.to(device=device, dtype=torch.int32)
        rp = torch.where(parity == 0, rp_d[..., 0], rp_d[..., 1]).contiguous()
        return rk, rv, rp

    @torch.no_grad()
    def get_unit_centroids(self, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (uniq_units_cpu (U,), L2-normalized key centroids (U, n_kv, D) fp16) lazily cached."""
        self._flush_staging()
        if self._unit_centroids_cache is not None:
            return self._unit_centroids_cache
        if not self._has_data():
            empty_u = torch.empty((0,), dtype=torch.int64)
            empty_c = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=torch.float16)
            return empty_u, empty_c

        dev = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        is_inv = self.involution_mode != "off"
        k_chunks = self.kp_i8_chunks if is_inv else self.k_i8_chunks
        s_chunks = self.kp_sc_chunks if is_inv else self.k_sc_chunks
        p_chunks = self.pos_pair_chunks if is_inv else self.pos_chunks
        f_chunks = self.frame_pair_chunks if is_inv else self.frame_chunks

        all_pos = torch.cat(p_chunks, dim=2) if len(p_chunks) > 1 else p_chunks[0]
        all_frm = torch.cat(f_chunks, dim=2) if len(f_chunks) > 1 else f_chunks[0]
        if is_inv:
            all_pos = all_pos[..., 0]
            all_frm = all_frm[..., 0]
        all_unit = self._compute_unit_ids(all_pos[0], all_frm[0])
        val_m = all_pos[0] >= 0
        uniq_u = torch.unique(all_unit[val_m], sorted=True)
        num_u = int(uniq_u.numel())
        if num_u == 0:
            empty_u = torch.empty((0,), dtype=torch.int64)
            empty_c = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=torch.float16)
            return empty_u, empty_c

        uniq_dev = uniq_u.to(device=dev, dtype=torch.int64)
        cen_acc = torch.zeros((num_u, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float32)

        cur_off = 0
        for ci in range(len(k_chunks)):
            c_n = int(p_chunks[ci].shape[2])
            k_f = k_chunks[ci][0].to(device=dev).to(dtype=torch.float32) * s_chunks[ci][0].to(device=dev).to(dtype=torch.float32)
            u_c = all_unit[:, cur_off : cur_off + c_n].to(device=dev).contiguous()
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

    @torch.no_grad()
    def unit_pair_cosine(self, u1: int, u2: int, device: Optional[torch.device] = None) -> Optional[float]:
        """Return mean per-head L2-normalized centroid cosine similarity between two unit IDs."""
        cu_cpu, cen_cpu = self.get_unit_centroids(device=device)
        if cu_cpu.numel() == 0:
            return None
        tgt = torch.tensor([int(u1), int(u2)], dtype=torch.int64)
        idx = torch.searchsorted(cu_cpu, tgt).clamp(0, cu_cpu.numel() - 1)
        if not bool((cu_cpu[idx] == tgt).all().item()):
            return None
        c1 = cen_cpu[int(idx[0].item())].float()
        c2 = cen_cpu[int(idx[1].item())].float()
        return round(float((c1 * c2).sum(dim=-1).mean().item()), 4)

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
        normalize_tau_denom: bool = True,
    ) -> torch.Tensor:
        """Apply Module V-B bipolar Vac+/Vac- centroid affinity + hard unit exclusion on unit scores."""
        if uniq_u.numel() == 0:
            return e_scores
        device = e_scores.device
        out = e_scores.float().clone()

        need_vac = (neg_vac_units and len(neg_vac_units) > 0 and lambda_neg > 0.0) or (
            pos_vac_units and len(pos_vac_units) > 0 and lambda_pos > 0.0
        )
        if need_vac:
            cu_cpu, cen_cpu = self.get_unit_centroids(device=device)
            if cu_cpu.numel() > 0:
                cu_d = cu_cpu.to(device=device, dtype=torch.int64)
                cen_d = cen_cpu.to(device=device, dtype=torch.float32)
                u_idx = torch.searchsorted(cu_d, uniq_u).clamp(0, cu_d.numel() - 1)
                valid_c = cu_d[u_idx] == uniq_u
                c_sub = cen_d[u_idx]
                n_kv_f = float(max(1, self.num_kv_heads))

                if neg_vac_units and len(neg_vac_units) > 0 and lambda_neg > 0.0:
                    neg_t = torch.tensor([int(x) for x in neg_vac_units], device=device, dtype=torch.int64)
                    n_idx = torch.searchsorted(cu_d, neg_t).clamp(0, cu_d.numel() - 1)
                    n_ok = cu_d[n_idx] == neg_t
                    if n_ok.any():
                        c_neg = cen_d[n_idx[n_ok]]
                        sim_neg = torch.einsum("uhd,mhd->um", c_sub, c_neg).amax(dim=-1) / n_kv_f
                        if float(tau_neg) < 0.0:
                            ok_vals = sim_neg[valid_c & (out > -1e8)]
                            eff_tau_neg = float(torch.median(ok_vals).item()) if ok_vals.numel() > 0 else 0.0
                        else:
                            eff_tau_neg = float(tau_neg)
                        denom_neg = max(1e-3, 1.0 - eff_tau_neg) if normalize_tau_denom else 1.0
                        pen = float(lambda_neg) * F.relu(sim_neg - eff_tau_neg) / denom_neg
                        out = torch.where(valid_c & (out > -1e8), out - pen, out)

                if pos_vac_units and len(pos_vac_units) > 0 and lambda_pos > 0.0:
                    pos_t = torch.tensor([int(x) for x in pos_vac_units], device=device, dtype=torch.int64)
                    p_idx = torch.searchsorted(cu_d, pos_t).clamp(0, cu_d.numel() - 1)
                    p_ok = cu_d[p_idx] == pos_t
                    if p_ok.any():
                        c_pos = cen_d[p_idx[p_ok]]
                        sim_pos = torch.einsum("uhd,mhd->um", c_sub, c_pos).amax(dim=-1) / n_kv_f
                        eff_tau_pos = float(tau_pos)
                        denom_pos = max(1e-3, 1.0 - eff_tau_pos) if normalize_tau_denom else 1.0
                        bon = float(lambda_pos) * F.relu(sim_pos - eff_tau_pos) / denom_pos
                        out = torch.where(valid_c & (out > -1e8), out + bon, out)

        if exclude_units and len(exclude_units) > 0:
            ex_t = torch.tensor([int(x) for x in exclude_units], device=device, dtype=torch.int64)
            ex_m = (uniq_u.unsqueeze(-1) == ex_t.view(1, -1)).any(dim=-1)
            if ex_m.any():
                out = out.masked_fill(ex_m, -1e9)
        return out

    def _apply_ortho_dual_vacuum(
        self,
        uniq_u: torch.Tensor,
        e_scores: torch.Tensor,
        exclude_units: Optional[Sequence[int]],
        trap_neg_units: Optional[Sequence[int]],
        locked_units: Sequence[int],
        lambda_neg_ortho: float,
        ortho_tau_neg: float,
    ) -> torch.Tensor:
        """Suppress traps at tau=0.70 while repelling only near-duplicate continuations of u_1 (tau=0.82)."""
        lock_s = {int(x) for x in locked_units}
        trap_only = [int(x) for x in (trap_neg_units or []) if int(x) not in lock_s]
        e_out = self._apply_bipolar_vacuum_and_exclusion(
            uniq_u,
            e_scores,
            exclude_units=exclude_units,
            neg_vac_units=trap_only if trap_only else None,
            pos_vac_units=None,
            lambda_neg=2.0,
            tau_neg=0.70,
            lambda_pos=0.0,
            normalize_tau_denom=True,
        )
        return self._apply_bipolar_vacuum_and_exclusion(
            uniq_u,
            e_out,
            exclude_units=None,
            neg_vac_units=list(locked_units),
            pos_vac_units=None,
            lambda_neg=lambda_neg_ortho,
            tau_neg=ortho_tau_neg,
            lambda_pos=0.0,
            normalize_tau_denom=False,
        )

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
        self._flush_staging()
        if not self._has_data() or not target_units:
            return None, None, None
        dev = device if device is not None else (exclude_pos.device if exclude_pos is not None else torch.device("cpu"))
        uniq_tgt: List[int] = []
        seen_t = set()
        for u in target_units:
            iu = int(u)
            if iu not in seen_t:
                seen_t.add(iu)
                uniq_tgt.append(iu)

        is_inv = self.involution_mode != "off"
        p_chunks = self.pos_pair_chunks if is_inv else self.pos_chunks
        f_chunks = self.frame_pair_chunks if is_inv else self.frame_chunks
        eff_k = int(top_k)

        all_pos = torch.cat(p_chunks, dim=2) if len(p_chunks) > 1 else p_chunks[0]
        all_frm = torch.cat(f_chunks, dim=2) if len(f_chunks) > 1 else f_chunks[0]
        if is_inv:
            pos0 = all_pos.reshape(all_pos.shape[0], all_pos.shape[1], -1)
            frm0 = all_frm.reshape(all_frm.shape[0], all_frm.shape[1], -1)
            all_unit = self._compute_unit_ids(pos0, frm0)
            val_pos = pos0 >= 0
        else:
            pos0 = all_pos
            all_unit = self._compute_unit_ids(pos0, all_frm)
            val_pos = pos0 >= 0

        b, n_kv, _ = all_unit.shape
        tgt_t = torch.tensor(uniq_tgt, dtype=torch.int64)
        in_tgt = val_pos & (all_unit.unsqueeze(-1) == tgt_t.view(1, 1, 1, -1)).any(dim=-1)
        ex_cpu = exclude_pos.to(device="cpu", dtype=torch.int32) if (exclude_pos is not None and exclude_pos.numel() > 0) else None

        per_head_sel: List[List[torch.Tensor]] = [[] for _ in range(b)]
        min_avail = eff_k
        for bi in range(b):
            for hi in range(n_kv):
                raw_h = torch.nonzero(in_tgt[bi, hi], as_tuple=False).reshape(-1)
                if raw_h.numel() == 0:
                    per_head_sel[bi].append(raw_h)
                    min_avail = 0
                    continue
                if ex_cpu is not None:
                    p_h0 = pos0[bi, hi, raw_h]
                    is_dup = (p_h0.unsqueeze(-1) == ex_cpu[bi, hi].unsqueeze(0)).any(dim=-1)
                    raw_h = raw_h[~is_dup]
                p_ord = torch.argsort(pos0[bi, hi, raw_h])
                raw_h = raw_h[p_ord]
                avail_h = int(raw_h.numel())
                if avail_h > eff_k and len(uniq_tgt) > 1:
                    u_h = all_unit[bi, hi, raw_h]
                    counts = [int((u_h == tu).sum().item()) for tu in uniq_tgt]
                    alloc = [0] * len(uniq_tgt)
                    rem = eff_k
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
                    p_ord2 = torch.argsort(pos0[bi, hi, raw_h])
                    raw_h = raw_h[p_ord2]
                elif avail_h > eff_k:
                    lin = torch.linspace(0, avail_h - 1, eff_k).round().to(torch.int64)
                    raw_h = raw_h[lin]
                min_avail = min(min_avail, int(raw_h.numel()))
                per_head_sel[bi].append(raw_h)

        k_take = min(eff_k, min_avail)
        if k_take <= 0:
            return None, None, None

        raw_idx = torch.empty((b, n_kv, k_take), dtype=torch.int64)
        for bi in range(b):
            for hi in range(n_kv):
                raw_idx[bi, hi] = per_head_sel[bi][hi][:k_take]

        tok_cnt = int(k_take)
        if diag_out is not None:
            diag_out["peak_unit_z"] = 10.0
            diag_out["k_eff"] = tok_cnt
            diag_out["sig_units"] = len(uniq_tgt)
            diag_out["demand_tok"] = tok_cnt
            diag_out["top3_units"] = uniq_tgt[:5]
            diag_out["top3_scores"] = [10.0] * min(3, len(uniq_tgt))
            diag_out["forced_units"] = uniq_tgt

        return self._gather_from_raw_idx(raw_idx, dev, out_dtype)

    @staticmethod
    def _waterfill_unit_budgets(cand_scores: torch.Tensor, cand_cap: torch.Tensor, budget: int, unit_temp: float) -> torch.Tensor:
        """Allocate integer slot budgets across candidate units proportional to softmax scores."""
        alloc = torch.zeros_like(cand_cap, dtype=torch.int64)
        if cand_scores.numel() == 0 or budget <= 0:
            return alloc
        probs = F.softmax(cand_scores / max(0.1, float(unit_temp)), dim=0)
        rem = int(budget)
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
        return alloc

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
        locked_units: Optional[Sequence[int]] = None,
        ortho_split: bool = False,
        ortho_tau_neg: float = 0.0,
        query_agg_mode: str = "amax",
        compute_monopoly: bool = False,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Pass-1 semantic probe over CPU archive returning (uniq_units_cpu, unit_z_scores_cpu)."""
        if not self._has_data():
            return None, None
        force_u: List[int] = []
        if locked_units:
            force_u.extend(int(x) for x in locked_units)
        if pos_vac_units:
            force_u.extend(int(x) for x in pos_vac_units)
        self._ann_force_units = force_u if force_u else None
        self._fast_post = bool(self.SCAN_BACKEND != "gpu_legacy")
        try:
            return self._score_unit_evidence_impl(
                q_gpu=q_gpu,
                query_salience_mode=query_salience_mode,
                query_valid_mask=query_valid_mask,
                exclude_pos=exclude_pos,
                tile_size=tile_size,
                out_dtype=out_dtype,
                exclude_units=exclude_units,
                neg_vac_units=neg_vac_units,
                pos_vac_units=pos_vac_units,
                lambda_neg=lambda_neg,
                tau_neg=tau_neg,
                lambda_pos=lambda_pos,
                tau_pos=tau_pos,
                locked_units=locked_units,
                ortho_split=ortho_split,
                ortho_tau_neg=ortho_tau_neg,
                query_agg_mode=query_agg_mode,
                compute_monopoly=compute_monopoly,
                diag_out=diag_out,
            )
        finally:
            self._ann_force_units = None
            self._fast_post = False

    def _prepare_j10_cpu_scores(
        self,
        q_gpu: torch.Tensor,
        query_salience_mode: str,
        query_valid_mask: Optional[torch.Tensor],
        col_center_beta: float,
        query_agg_mode: str,
        compute_cov_scores: bool,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any], int]]:
        """Run J2 (exact BF16) or J3 (qcluster + L3 exact BF16) wholly on CPU scratch buffers."""
        backend = self.SCAN_BACKEND
        if backend not in ("avx512_j2_fused", "avx512_j3_qcluster") or self.involution_mode == "off":
            return None
        if c3_bridge is None or (not c3_bridge.AVAILABLE) or int(q_gpu.shape[0]) != 1 or int(q_gpu.shape[3]) != 128:
            return None
        self._flush_staging()
        idx_obj = self._ensure_scan_index(need_ann_centroids=False)
        if not idx_obj.get("is_contiguous", False) or idx_obj.get("too_many_units", True):
            return None

        device = q_gpu.device
        b, n_heads, t, d = q_gpu.shape
        n_kv = self.num_kv_heads
        n_rep = n_heads // n_kv

        t_probe = min(t, 192)
        q_slice = q_gpu[:, :, -t_probe:, :]
        if query_valid_mask is not None:
            vm = query_valid_mask[0] if query_valid_mask.ndim == 2 else query_valid_mask
            vm = vm[-t_probe:].to(device=device, dtype=torch.bool)
            if vm.any():
                q_slice = q_slice[:, :, vm, :]
        t_eff = int(q_slice.shape[2])
        SpatioTemporalC3Archive.T_EFF_LOG.append(t_eff)

        q_probe_5d = q_slice.to(torch.bfloat16).reshape(b, n_kv, n_rep, t_eff, d)
        scale = 1.0 / math.sqrt(float(d))
        do_zscore = query_salience_mode == "zscore_salience"
        use_col_center = (float(col_center_beta) > 0.0) and (t_eff >= 4)
        if do_zscore and t_eff >= 4 and (not use_col_center):
            q_unit = F.normalize(q_probe_5d.float(), dim=-1, eps=1e-6)
            q_mean = F.normalize(q_unit.mean(dim=3, keepdim=True), dim=-1, eps=1e-6)
            w_q_cpu = (
                (0.5 + 0.5 * (1.0 - (q_unit * q_mean).sum(dim=-1)).clamp(0.0, 2.0))
                .reshape(n_kv, n_rep * t_eff)
                .float()
                .cpu()
                .contiguous()
            )
        else:
            w_q_cpu = None

        q_bf16_cpu = q_probe_5d.reshape(n_kv, n_rep * t_eff, d).cpu().contiguous()
        km_mode = 0 if self.involution_mode == "phase_a_int8" else 1
        km_group = 128 if km_mode == 0 else int(self._active_int4_kg or self.int4_k_group_size)
        want_cov = bool(compute_cov_scores and t_eff >= 6 and do_zscore)
        mimic_spsm = bool(self.J1_CFG.get("mimic_bf16_spsm", True))

        r_cnt = n_rep * t_eff
        n_tok_tot = int(idx_obj["sorted_to_raw"].shape[1])
        is_vid = bool(idx_obj.get("is_video", False))
        use_j3 = (
            (backend == "avx512_j3_qcluster")
            and do_zscore
            and (r_cnt > int(self.J3_CFG.get("r_thresh", 256)))
            and (n_tok_tot >= int(self.J3_CFG.get("min_tokens", 65536)))
            and ((not bool(self.J3_CFG.get("video_only", True))) or is_vid)
        )

        if use_j3:
            q_f32_cpu = q_bf16_cpu.float()
            pre_mu, pre_istd = self._compute_pre_moments_cpu(q_f32_cpu, scale, idx_obj)
            out_sc_cpu, out_cov_cpu, _, stg_ms = c3_bridge.score_qcluster_bf16(
                self.kp_i8_chunks,
                self.kp_sc_chunks,
                self.km_chunks,
                self.km_sc_chunks,
                self.pos_pair_chunks,
                n_kv,
                d,
                km_mode,
                km_group,
                idx_obj["k_norm_pair"],
                q_bf16_cpu,
                n_rep,
                t_eff,
                do_zscore=do_zscore,
                col_center_beta=float(col_center_beta),
                w_q=w_q_cpu,
                query_agg_mode=query_agg_mode,
                want_cov=want_cov,
                mimic_bf16_spsm=mimic_spsm,
                pre_mu=pre_mu,
                pre_istd=pre_istd,
                k_q=int(self.J3_CFG.get("k_q", 32)),
                top_m=int(self.J3_CFG.get("top_m", 8192)),
                alpha=float(self.J3_CFG.get("alpha", 1.0)),
                mu_k=idx_obj.get("mu_k"),
                bg_sample=int(self.J3_CFG.get("bg_sample", 1024)),
                n_outliers=int(self.J3_CFG.get("n_outliers", 4)),
                ptr_cache=idx_obj.get("ptr_cache"),
            )
            SpatioTemporalC3Archive.J3_DISPATCH_COUNT += 1
            SpatioTemporalC3Archive.LAST_J3_STAGE_MS = stg_ms
        else:
            out_sc_cpu, _, out_cov_cpu, _ = c3_bridge.score_exact_bf16(
                self.kp_i8_chunks,
                self.kp_sc_chunks,
                self.km_chunks,
                self.km_sc_chunks,
                self.pos_pair_chunks,
                n_kv,
                d,
                km_mode,
                km_group,
                q_bf16_cpu,
                n_rep,
                t_eff,
                do_zscore=do_zscore,
                col_center_beta=float(col_center_beta),
                w_q=w_q_cpu,
                query_agg_mode=query_agg_mode,
                want_cov=want_cov,
                mimic_bf16_spsm=mimic_spsm,
                pre_mu=None,
                pre_istd=None,
                use_cpu_scratch=True,
                ptr_cache=idx_obj.get("ptr_cache"),
            )
            SpatioTemporalC3Archive.J2_DISPATCH_COUNT += 1
        return out_sc_cpu, out_cov_cpu, idx_obj, t_eff

    def _build_excl_u_bitmap(self, uniq_u: torch.Tensor, eff_excl: Optional[Sequence[int]]) -> Optional[torch.Tensor]:
        if not eff_excl:
            return None
        num_u = int(uniq_u.numel())
        bm = torch.zeros((num_u,), dtype=torch.uint8)
        ex_t = torch.tensor([int(x) for x in eff_excl], dtype=torch.int64)
        idx_e = torch.searchsorted(uniq_u, ex_t).clamp(0, num_u - 1)
        ok_e = uniq_u[idx_e] == ex_t
        if ok_e.any():
            bm[idx_e[ok_e]] = 1
        return bm

    def _score_unit_evidence_impl(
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
        locked_units: Optional[Sequence[int]] = None,
        ortho_split: bool = False,
        ortho_tau_neg: float = 0.0,
        query_agg_mode: str = "amax",
        compute_monopoly: bool = False,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        want_monopoly = bool(compute_monopoly and (diag_out is not None))
        j10 = self._prepare_j10_cpu_scores(
            q_gpu, query_salience_mode, query_valid_mask, col_center_beta=0.80,
            query_agg_mode=query_agg_mode, compute_cov_scores=want_monopoly,
        )
        if j10 is not None:
            sc_cpu, cov_cpu, idx_obj, _ = j10
            t_post0 = time.perf_counter()
            eff_excl = exclude_units
            if exclude_units and ortho_split and locked_units:
                lock_s = {int(x) for x in locked_units}
                eff_excl = [int(x) for x in exclude_units if int(x) not in lock_s]
            uniq_u = idx_obj["uniq_u"]
            num_u = int(uniq_u.numel())
            tok_tot = int(idx_obj["sorted_to_raw"].shape[1])
            ex_pos_cpu = self._get_sorted_excl_pos_cpu(exclude_pos)
            ex_u_bm = self._build_excl_u_bitmap(uniq_u, eff_excl)
            agg = c3_bridge.fused_aggregate_units(
                sc_cpu, cov_cpu, idx_obj["sorted_to_raw"],
                self.pos_pair_chunks, idx_obj["chunk_np"],
                self.num_kv_heads, tok_tot, num_u,
                idx_obj["span_start"], idx_obj["span_end"],
                excl_pos_sorted=ex_pos_cpu, excl_u_bitmap=ex_u_bm,
                top_m=8, min_u_cnt=4,
                need_z_norm_out=False,
                ptr_cache=idx_obj.get("ptr_cache"),
            )
            active_m = agg["cnt_hu"].sum(dim=0) > 0
            if not bool(active_m.any()):
                SpatioTemporalC3Archive.LAST_POST_MS = (time.perf_counter() - t_post0) * 1000.0
                return None, None
            uniq_u = uniq_u[active_m]
            e_u_z = agg["e_local_z"][active_m]
            num_u = int(uniq_u.numel())
            if want_monopoly and agg["e_cov_z"] is not None and num_u >= 4:
                e_cov_act = agg["e_cov_z"][active_m]
                top1_idx = int(torch.argmax(e_u_z).item())
                m_ratio = float(e_cov_act[top1_idx].item()) / max(0.5, float(e_u_z[top1_idx].item()))
                diag_out["top1_monopoly_ratio"] = round(m_ratio, 4)

            if ortho_split and locked_units:
                e_u_z = self._apply_ortho_dual_vacuum(
                    uniq_u, e_u_z, exclude_units=eff_excl, trap_neg_units=neg_vac_units,
                    locked_units=locked_units, lambda_neg_ortho=lambda_neg, ortho_tau_neg=ortho_tau_neg,
                )
                lock_t = torch.tensor([int(x) for x in locked_units], dtype=torch.int64)
                lock_m = (uniq_u.unsqueeze(-1) == lock_t.view(1, -1)).any(dim=-1)
                non_lock_scores = e_u_z.masked_fill(lock_m, -1e9)
                _, o_idx = torch.topk(non_lock_scores, k=min(3, num_u))
                if diag_out is not None:
                    diag_out["ortho_units"] = [int(uniq_u[i].item()) for i in o_idx if float(non_lock_scores[i].item()) > -1e8]
            else:
                e_u_z = self._apply_bipolar_vacuum_and_exclusion(
                    uniq_u, e_u_z, eff_excl, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
                )
            SpatioTemporalC3Archive.LAST_POST_MS = (time.perf_counter() - t_post0) * 1000.0
            return uniq_u.clone(), e_u_z

        all_sc, _, all_pos_s, all_frame_s, _, _, pad_mask, all_cov_s = self._score_cold_tokens(
            q_gpu,
            query_salience_mode=query_salience_mode,
            query_valid_mask=query_valid_mask,
            tile_size=tile_size,
            out_dtype=out_dtype,
            col_center_beta=0.80,
            query_agg_mode=query_agg_mode,
            compute_cov_scores=want_monopoly,
        )
        dup_mask = self._build_dup_mask(all_pos_s, exclude_pos, None)
        all_unit = self._compute_unit_ids(all_pos_s, all_frame_s)
        inv_mask = pad_mask | dup_mask
        eff_excl = exclude_units
        if exclude_units and ortho_split and locked_units:
            lock_s = {int(x) for x in locked_units}
            eff_excl = [int(x) for x in exclude_units if int(x) not in lock_s]
        if eff_excl:
            ex_t = torch.tensor([int(x) for x in eff_excl], device=all_unit.device, dtype=torch.int64)
            inv_mask = inv_mask | (all_unit.unsqueeze(-1) == ex_t.view(1, 1, 1, -1)).any(dim=-1)
        z_norm = self._robust_z_per_head_fast(all_sc, inv_mask) if self._fast_post else self._robust_z_per_head(all_sc, inv_mask)
        uniq_u, e_u_z, _ = self._aggregate_unit_scores(z_norm, all_unit, inv_mask, top_m=8, min_u_cnt=4)
        if uniq_u.numel() == 0:
            return None, None

        if want_monopoly and all_cov_s is not None and uniq_u.numel() >= 4:
            z_cov_norm = self._robust_z_per_head_fast(all_cov_s, inv_mask) if self._fast_post else self._robust_z_per_head(all_cov_s, inv_mask)
            uniq_cov, e_cov_z, _ = self._aggregate_unit_scores(z_cov_norm, all_unit, inv_mask, top_m=8, min_u_cnt=4)
            if uniq_cov.numel() == uniq_u.numel():
                top1_idx = int(torch.argmax(e_u_z).item())
                m_ratio = float(e_cov_z[top1_idx].item()) / max(0.5, float(e_u_z[top1_idx].item()))
                diag_out["top1_monopoly_ratio"] = round(m_ratio, 4)

        if ortho_split and locked_units:
            e_u_z = self._apply_ortho_dual_vacuum(
                uniq_u,
                e_u_z,
                exclude_units=eff_excl,
                trap_neg_units=neg_vac_units,
                locked_units=locked_units,
                lambda_neg_ortho=lambda_neg,
                ortho_tau_neg=ortho_tau_neg,
            )
            # Keep locked_units scores cleanly ranked on top after computing S_ortho for non-locked units
            lock_t = torch.tensor([int(x) for x in locked_units], device=uniq_u.device, dtype=torch.int64)
            lock_m = (uniq_u.unsqueeze(-1) == lock_t.view(1, -1)).any(dim=-1)
            non_lock_scores = e_u_z.masked_fill(lock_m, -1e9)
            _, o_idx = torch.topk(non_lock_scores, k=min(3, int(uniq_u.numel())))
            if diag_out is not None:
                diag_out["ortho_units"] = [int(uniq_u[i].item()) for i in o_idx if float(non_lock_scores[i].item()) > -1e8]
        else:
            e_u_z = self._apply_bipolar_vacuum_and_exclusion(
                uniq_u, e_u_z, eff_excl, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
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
        locked_units: Optional[Sequence[int]] = None,
        locked_budget_ratio: float = 0.50,
        ortho_split: bool = False,
        ortho_tau_neg: float = 0.0,
        query_agg_mode: str = "amax",
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """GPU-tiled query scoring over CPU cold chunks with 1D/2D/3D or unified structural expansion."""
        if not self._has_data():
            return None, None
        force_u: List[int] = []
        if locked_units:
            force_u.extend(int(x) for x in locked_units)
        if pos_vac_units:
            force_u.extend(int(x) for x in pos_vac_units)
        if global_unit_prior is not None:
            gu, gs = global_unit_prior
            if gu is not None and gu.numel() > 0:
                pt = min(int(self.ANN_CFG.get("prior_top", 16)), int(gu.numel()))
                _, p_idx = torch.topk(gs.float(), k=pt)
                force_u.extend(int(x) for x in gu[p_idx].tolist())
        self._ann_force_units = force_u if force_u else None
        self._fast_post = bool(self.SCAN_BACKEND != "gpu_legacy")
        try:
            return self._recall_topk_impl(
                q_gpu=q_gpu,
                top_k=top_k,
                span_mode=span_mode,
                query_salience_mode=query_salience_mode,
                query_valid_mask=query_valid_mask,
                exclude_pos=exclude_pos,
                tile_size=tile_size,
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
                locked_units=locked_units,
                locked_budget_ratio=locked_budget_ratio,
                ortho_split=ortho_split,
                ortho_tau_neg=ortho_tau_neg,
                query_agg_mode=query_agg_mode,
                diag_out=diag_out,
            )
        finally:
            self._ann_force_units = None
            self._fast_post = False

    def _recall_topk_impl(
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
        locked_units: Optional[Sequence[int]] = None,
        locked_budget_ratio: float = 0.50,
        ortho_split: bool = False,
        ortho_tau_neg: float = 0.0,
        query_agg_mode: str = "amax",
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        beta_col = 0.80 if span_mode == "unified_structural" else 0.0
        j10 = self._prepare_j10_cpu_scores(
            q_gpu, query_salience_mode, query_valid_mask, col_center_beta=beta_col,
            query_agg_mode=query_agg_mode, compute_cov_scores=False,
        )
        if j10 is not None:
            sc_cpu, _, idx_obj, _ = j10
            t_post0 = time.perf_counter()
            uniq_u = idx_obj["uniq_u"]
            num_u = int(uniq_u.numel())
            tok_tot = int(idx_obj["sorted_to_raw"].shape[1])
            ex_pos_cpu = self._get_sorted_excl_pos_cpu(exclude_pos)

            if span_mode == "2d_3d_st":
                eff_k = int(top_k)
                valid_cnt = max(0, tok_tot)
                k_take = min(eff_k, valid_cnt)
                if k_take <= 0:
                    return None, None, None
                raw_idx = c3_bridge.fused_expand_2d3d_topk(
                    sc_cpu, idx_obj["sorted_to_raw"],
                    self.pos_pair_chunks, self.frame_pair_chunks,
                    self.yx_pair_chunks, self.mod_pair_chunks,
                    idx_obj["chunk_np"], self.num_kv_heads, tok_tot,
                    uniq_u, idx_obj["span_start"], idx_obj["span_end"],
                    ex_pos_cpu, k_take,
                )
                SpatioTemporalC3Archive.LAST_POST_MS = (time.perf_counter() - t_post0) * 1000.0
                return self._gather_from_raw_idx(raw_idx, q_gpu.device, out_dtype)

            if span_mode == "unified_structural":
                top_k_items = max(1, int(top_k))
                min_slots_items = max(1, int(min_slots))
                eff_excl = exclude_units
                use_ortho = bool(ortho_split and locked_units and len(locked_units) > 0)
                if exclude_units and use_ortho:
                    lock_s = {int(x) for x in locked_units}
                    eff_excl = [int(x) for x in exclude_units if int(x) not in lock_s]
                ex_u_bm = self._build_excl_u_bitmap(uniq_u, eff_excl)
                agg = c3_bridge.fused_aggregate_units(
                    sc_cpu, None, idx_obj["sorted_to_raw"],
                    self.pos_pair_chunks, idx_obj["chunk_np"],
                    self.num_kv_heads, tok_tot, num_u,
                    idx_obj["span_start"], idx_obj["span_end"],
                    excl_pos_sorted=ex_pos_cpu, excl_u_bitmap=ex_u_bm,
                    top_m=8, min_u_cnt=4,
                    need_z_norm_out=True,
                    ptr_cache=idx_obj.get("ptr_cache"),
                )
                valid_cnt = int(agg["valid_cnt"])
                if valid_cnt <= 0 or top_k_items <= 0 or num_u == 0:
                    return None, None, None
                e_local_z = agg["e_local_z"]
                cnt_hu = agg["cnt_hu"]

                active_u_mask = e_local_z > -1e8
                active_u_cnt = int(active_u_mask.sum().item())
                if global_unit_prior is not None and prior_weight > 0.0:
                    gu, gs = global_unit_prior
                    if gu is not None and gu.numel() > 0:
                        gu_c = gu.to(device="cpu", dtype=torch.int64)
                        gs_c = gs.to(device="cpu", dtype=torch.float32)
                        idx_g = torch.searchsorted(gu_c, uniq_u).clamp(0, gu_c.numel() - 1)
                        match_g = gu_c[idx_g] == uniq_u
                        g_aligned = torch.where(match_g, gs_c[idx_g], torch.zeros_like(e_local_z))
                        e_fused = (1.0 - float(prior_weight)) * e_local_z + float(prior_weight) * g_aligned
                        if active_u_cnt >= 4:
                            ev = e_fused[active_u_mask]
                            if ev.numel() >= 4:
                                med = torch.median(ev)
                                mad = torch.median((ev - med).abs()) * 1.4826
                                sd = ev.std(unbiased=False) * 0.5
                                e_fused = (e_fused - med) / torch.maximum(mad, sd).clamp(min=0.25)
                        e_fused = torch.where(active_u_mask, e_fused, torch.full_like(e_fused, -1e9))
                    else:
                        e_fused = e_local_z
                else:
                    e_fused = e_local_z

                cap_u = cnt_hu.amin(dim=0)
                if use_ortho:
                    lock_t = torch.tensor([int(x) for x in locked_units], dtype=torch.int64)
                    locked_mask = (uniq_u.unsqueeze(-1) == lock_t.view(1, -1)).any(dim=-1) & (cap_u > 0)
                    if not locked_mask.any():
                        use_ortho = False

                if use_ortho:
                    e_ortho = self._apply_ortho_dual_vacuum(
                        uniq_u, e_fused, exclude_units=eff_excl, trap_neg_units=neg_vac_units,
                        locked_units=locked_units, lambda_neg_ortho=lambda_neg, ortho_tau_neg=ortho_tau_neg,
                    )
                    e_ortho_avail = e_ortho.masked_fill(locked_mask | (cap_u <= 0), -1e9)
                    neg_cand_mask = e_ortho_avail >= float(unit_z_floor)
                    if int(neg_cand_mask.sum().item()) == 0:
                        _, neg_fb_idx = torch.topk(e_ortho_avail, k=min(8, num_u))
                    else:
                        nc_idx = torch.nonzero(neg_cand_mask, as_tuple=False).reshape(-1)
                        if nc_idx.numel() > 32:
                            _, top32 = torch.topk(e_ortho_avail[nc_idx], k=32)
                            neg_fb_idx = nc_idx[top32]
                        else:
                            neg_fb_idx = nc_idx
                    neg_fb_idx = neg_fb_idx[(cap_u[neg_fb_idx] > 0) & (e_ortho_avail[neg_fb_idx] > -1e8)]
                    lock_idx = torch.nonzero(locked_mask, as_tuple=False).reshape(-1)
                    k_eff = min(top_k_items, valid_cnt)
                    if diag_out is not None:
                        o_vals, o_top = torch.topk(e_ortho_avail, k=min(3, num_u))
                        diag_out["peak_unit_z"] = round(float(e_ortho_avail.max().item()), 3)
                        diag_out["k_eff"] = int(k_eff)
                        diag_out["sig_units"] = int(((e_ortho_avail >= float(demand_z_thresh)) & (cap_u > 0)).sum().item())
                        diag_out["demand_tok"] = int(k_eff)
                        diag_out["locked_units"] = [int(x) for x in locked_units]
                        diag_out["ortho_units"] = [int(uniq_u[i].item()) for i, v in zip(o_top, o_vals) if float(v.item()) > -1e8]
                        diag_out["top3_units"] = [int(locked_units[0])] + diag_out["ortho_units"][:2]
                        diag_out["top3_scores"] = [round(float(v.item()), 2) for v in o_vals]
                    if k_eff < 32:
                        return None, None, None
                    lock_cap = cap_u[lock_idx].to(torch.int64)
                    k_pos = min(int(round(float(k_eff) * float(locked_budget_ratio))), int(lock_cap.sum().item()))
                    k_neg = max(0, k_eff - k_pos)
                    alloc_pos = self._waterfill_unit_budgets(e_fused[lock_idx], lock_cap, k_pos, unit_temp)
                    alloc_neg = (
                        self._waterfill_unit_budgets(e_ortho_avail[neg_fb_idx], cap_u[neg_fb_idx].to(torch.int64), k_neg, unit_temp)
                        if (k_neg > 0 and neg_fb_idx.numel() > 0)
                        else torch.empty((0,), dtype=torch.int64)
                    )
                    fb_idx = torch.cat([lock_idx, neg_fb_idx], dim=0)
                    cand_cap = torch.cat([lock_cap, cap_u[neg_fb_idx].to(torch.int64)], dim=0) if neg_fb_idx.numel() > 0 else lock_cap
                    alloc = torch.cat([alloc_pos, alloc_neg], dim=0) if neg_fb_idx.numel() > 0 else alloc_pos
                    k_shared = int(alloc.sum().item())
                else:
                    e_fused = self._apply_bipolar_vacuum_and_exclusion(
                        uniq_u, e_fused, eff_excl, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
                    )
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
                    cand_cap = cap_u[fb_idx]
                    pos_cap = cand_cap > 0
                    fb_idx = fb_idx[pos_cap]
                    cand_cap = cand_cap[pos_cap]
                    peak_unit_z = float(e_fused.max().item())
                    if adaptive_budget:
                        sig_idx = torch.nonzero(e_fused >= float(demand_z_thresh), as_tuple=False).reshape(-1)
                        if sig_idx.numel() > 0:
                            sig_idx = sig_idx[cap_u[sig_idx] > 0]
                        if sig_idx.numel() > int(demand_max_units):
                            _, top_sig = torch.topk(e_fused[sig_idx], k=int(demand_max_units))
                            sig_idx = sig_idx[top_sig]
                        elif sig_idx.numel() == 0 and fb_idx.numel() > 0:
                            _, top_fb = torch.topk(e_fused[fb_idx], k=min(4, int(fb_idx.numel())))
                            sig_idx = fb_idx[top_fb]
                        n_sig_units = int(sig_idx.numel())
                        demand_shared = int(cap_u[sig_idx].sum().item()) if n_sig_units > 0 else 0
                        demand_items = int(round(demand_shared / max(0.25, float(shared_ratio))))
                        k_floor = min(min_slots_items, top_k_items)
                        k_target = max(k_floor, min(top_k_items, demand_items))
                    else:
                        n_sig_units = int(((e_fused >= float(demand_z_thresh)) & (cap_u > 0)).sum().item())
                        demand_items = top_k_items
                        k_target = top_k_items
                    if active_u_cnt >= 4 and conf_gate_high > conf_gate_low:
                        ramp = max(0.0, min(1.0, (peak_unit_z - float(conf_gate_low)) / float(conf_gate_high - conf_gate_low)))
                        k_eff = min(int(round(k_target * ramp)), valid_cnt)
                    else:
                        k_eff = min(k_target, valid_cnt)
                    if diag_out is not None:
                        top3_vals, top3_idx = torch.topk(e_fused, k=min(3, num_u))
                        diag_out["peak_unit_z"] = round(peak_unit_z, 3)
                        diag_out["k_eff"] = int(k_eff)
                        diag_out["sig_units"] = int(n_sig_units)
                        diag_out["demand_tok"] = int(demand_items)
                        diag_out["top3_units"] = [int(uniq_u[i].item()) for i in top3_idx]
                        diag_out["top3_scores"] = [round(float(v.item()), 2) for v in top3_vals]
                    if k_eff < 32:
                        return None, None, None
                    k_shared = min(int(round(k_eff * float(shared_ratio))), k_eff)
                    alloc = self._waterfill_unit_budgets(e_fused[fb_idx], cand_cap, k_shared, unit_temp) if (fb_idx.numel() > 0 and k_shared > 0) else torch.empty((0,), dtype=torch.int64)

                budget_per_u = torch.zeros((num_u,), dtype=torch.int32)
                partial_u_flag = torch.zeros((num_u,), dtype=torch.uint8)
                if fb_idx.numel() > 0 and alloc.numel() > 0:
                    budget_per_u[fb_idx] = alloc.to(torch.int32)
                    part_mask = (alloc > 0) & (alloc < cand_cap.to(torch.int64))
                    if part_mask.any():
                        partial_u_flag[fb_idx[part_mask]] = 1

                raw_idx = c3_bridge.fused_select_and_expand(
                    agg["z_norm"], agg["inv_mask"], idx_obj["sorted_to_raw"],
                    self.pos_pair_chunks, self.frame_pair_chunks,
                    self.yx_pair_chunks, self.mod_pair_chunks,
                    idx_obj["chunk_np"], self.num_kv_heads, tok_tot,
                    uniq_u, idx_obj["span_start"], idx_obj["span_end"],
                    cnt_hu, budget_per_u, partial_u_flag,
                    int(k_shared), int(k_eff),
                    ptr_cache=idx_obj.get("ptr_cache"),
                )
                SpatioTemporalC3Archive.LAST_POST_MS = (time.perf_counter() - t_post0) * 1000.0
                return self._gather_from_raw_idx(raw_idx, q_gpu.device, out_dtype)

        all_sc, order, all_pos_sorted, all_frame_sorted, all_yx_sorted, all_mod_sorted, pad_mask, _ = (
            self._score_cold_tokens(
                q_gpu,
                query_salience_mode=query_salience_mode,
                query_valid_mask=query_valid_mask,
                tile_size=tile_size,
                out_dtype=out_dtype,
                col_center_beta=beta_col,
                query_agg_mode=query_agg_mode,
                compute_cov_scores=False,
            )
        )
        dup_mask = self._build_dup_mask(all_pos_sorted, exclude_pos, None)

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
                locked_units=locked_units,
                locked_budget_ratio=locked_budget_ratio,
                ortho_split=ortho_split,
                ortho_tau_neg=ortho_tau_neg,
                diag_out=diag_out,
            )

        eff_k = int(top_k)
        if span_mode == "1d":
            span_left, span_right = 16, 4
            k_win = span_left + span_right + 1
            padded = F.pad(all_sc.masked_fill(pad_mask, -1e4), (span_left, span_right), value=-1e4)
            all_sc_exp = F.max_pool1d(padded, kernel_size=k_win, stride=1)[..., : all_sc.shape[2]]
        elif span_mode == "2d_3d_st":
            expand_fn = self._expand_spatiotemporal_span_fast if self._fast_post else self._expand_spatiotemporal_span
            all_sc_exp = expand_fn(
                all_sc=all_sc,
                all_pos=all_pos_sorted,
                all_frame=all_frame_sorted,
                all_yx=all_yx_sorted,
                all_mod=all_mod_sorted,
                top_k=eff_k,
            )
        else:
            all_sc_exp = all_sc

        inv_mask = pad_mask | dup_mask
        if inv_mask.any():
            all_sc_exp = all_sc_exp.masked_fill(inv_mask, -1e9)

        valid_cnt = int((all_sc_exp > -1e8).float().sum(dim=-1).min().item())
        k_take = min(eff_k, valid_cnt)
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
        locked_units: Optional[Sequence[int]] = None,
        locked_budget_ratio: float = 0.50,
        ortho_split: bool = False,
        ortho_tau_neg: float = 0.0,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Modality-agnostic entropy-adaptive unit water-filling + axis/cross local expansion + conf gate."""
        device = all_sc.device
        b, n_kv, n_cold = all_sc.shape
        item_mult = 1
        top_k_items = max(1, int(top_k))
        min_slots_items = max(1, int(min_slots))

        eff_excl = exclude_units
        use_ortho = bool(ortho_split and locked_units and len(locked_units) > 0)
        if exclude_units and use_ortho:
            lock_s = {int(x) for x in locked_units}
            eff_excl = [int(x) for x in exclude_units if int(x) not in lock_s]

        all_unit = self._compute_unit_ids(all_pos, all_frame)
        inv_mask = pad_mask | dup_mask
        if eff_excl:
            ex_t = torch.tensor([int(x) for x in eff_excl], device=device, dtype=torch.int64)
            inv_mask = inv_mask | (all_unit.unsqueeze(-1) == ex_t.view(1, 1, 1, -1)).any(dim=-1)
        valid_cnt = int((~inv_mask).float().sum(dim=-1).min().item())
        if valid_cnt <= 0 or top_k_items <= 0:
            return None, None, None

        z_norm = self._robust_z_per_head_fast(all_sc, inv_mask) if self._fast_post else self._robust_z_per_head(all_sc, inv_mask)
        uniq_u, e_local_z, cnt_hu = self._aggregate_unit_scores(z_norm, all_unit, inv_mask, top_m=8, min_u_cnt=4)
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

        cap_u = cnt_hu.amin(dim=1)[0]
        if use_ortho:
            lock_t = torch.tensor([int(x) for x in locked_units], device=device, dtype=torch.int64)
            locked_mask = (uniq_u.unsqueeze(-1) == lock_t.view(1, -1)).any(dim=-1) & (cap_u > 0)
            if not locked_mask.any():
                use_ortho = False

        if use_ortho:
            e_ortho = self._apply_ortho_dual_vacuum(
                uniq_u,
                e_fused,
                exclude_units=eff_excl,
                trap_neg_units=neg_vac_units,
                locked_units=locked_units,
                lambda_neg_ortho=lambda_neg,
                ortho_tau_neg=ortho_tau_neg,
            )
            e_ortho_avail = e_ortho.masked_fill(locked_mask | (cap_u <= 0), -1e9)
            neg_cand_mask = (e_ortho_avail >= float(unit_z_floor))
            if int(neg_cand_mask.sum().item()) == 0:
                _, neg_fb_idx = torch.topk(e_ortho_avail, k=min(8, num_u))
            else:
                nc_idx = torch.nonzero(neg_cand_mask, as_tuple=False).reshape(-1)
                if nc_idx.numel() > 32:
                    _, top32 = torch.topk(e_ortho_avail[nc_idx], k=32)
                    neg_fb_idx = nc_idx[top32]
                else:
                    neg_fb_idx = nc_idx
            neg_fb_idx = neg_fb_idx[(cap_u[neg_fb_idx] > 0) & (e_ortho_avail[neg_fb_idx] > -1e8)]
            lock_idx = torch.nonzero(locked_mask, as_tuple=False).reshape(-1)
            k_eff = min(top_k_items, valid_cnt)

            if diag_out is not None:
                o_vals, o_top = torch.topk(e_ortho_avail, k=min(3, num_u))
                diag_out["peak_unit_z"] = round(float(e_ortho_avail.max().item()), 3)
                diag_out["k_eff"] = int(k_eff * item_mult)
                diag_out["sig_units"] = int(((e_ortho_avail >= float(demand_z_thresh)) & (cap_u > 0)).sum().item())
                diag_out["demand_tok"] = int(k_eff * item_mult)
                diag_out["locked_units"] = [int(x) for x in locked_units]
                diag_out["ortho_units"] = [int(uniq_u[i].item()) for i, v in zip(o_top, o_vals) if float(v.item()) > -1e8]
                diag_out["top3_units"] = [int(locked_units[0])] + diag_out["ortho_units"][:2]
                diag_out["top3_scores"] = [round(float(v.item()), 2) for v in o_vals]

            if k_eff < max(1, 32 // item_mult):
                return None, None, None

            lock_cap = cap_u[lock_idx].to(torch.int64)
            k_pos_target = int(round(float(k_eff) * float(locked_budget_ratio)))
            k_pos = min(k_pos_target, int(lock_cap.sum().item()))
            k_neg = max(0, k_eff - k_pos)
            alloc_pos = self._waterfill_unit_budgets(e_fused[lock_idx], lock_cap, k_pos, unit_temp)
            alloc_neg = (
                self._waterfill_unit_budgets(e_ortho_avail[neg_fb_idx], cap_u[neg_fb_idx].to(torch.int64), k_neg, unit_temp)
                if (k_neg > 0 and neg_fb_idx.numel() > 0)
                else torch.empty((0,), device=device, dtype=torch.int64)
            )
            fb_idx = torch.cat([lock_idx, neg_fb_idx], dim=0)
            cand_cap = torch.cat([lock_cap, cap_u[neg_fb_idx].to(torch.int64)], dim=0) if neg_fb_idx.numel() > 0 else lock_cap
            alloc_override = torch.cat([alloc_pos, alloc_neg], dim=0) if neg_fb_idx.numel() > 0 else alloc_pos
            k_shared = int(alloc_override.sum().item())
        else:
            alloc_override = None
            e_fused = self._apply_bipolar_vacuum_and_exclusion(
                uniq_u, e_fused, eff_excl, neg_vac_units, pos_vac_units, lambda_neg, tau_neg, lambda_pos, tau_pos
            )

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
                demand_items = int(round(demand_shared / max(0.25, float(shared_ratio))))
                k_floor = min(min_slots_items, top_k_items)
                k_target = max(k_floor, min(top_k_items, demand_items))
            else:
                n_sig_units = int(((e_fused >= float(demand_z_thresh)) & (cap_u > 0)).sum().item())
                demand_items = top_k_items
                k_target = top_k_items

            if num_u >= 4 and conf_gate_high > conf_gate_low:
                ramp = max(0.0, min(1.0, (peak_unit_z - float(conf_gate_low)) / float(conf_gate_high - conf_gate_low)))
                k_eff = min(int(round(k_target * ramp)), valid_cnt)
            else:
                k_eff = min(k_target, valid_cnt)

            if diag_out is not None:
                top3_vals, top3_idx = torch.topk(e_fused, k=min(3, num_u))
                diag_out["peak_unit_z"] = round(peak_unit_z, 3)
                diag_out["k_eff"] = int(k_eff * item_mult)
                diag_out["sig_units"] = int(n_sig_units)
                diag_out["demand_tok"] = int(demand_items * item_mult)
                diag_out["top3_units"] = [int(uniq_u[i].item()) for i in top3_idx]
                diag_out["top3_scores"] = [round(float(v.item()), 2) for v in top3_vals]

            if k_eff < max(1, 32 // item_mult):
                return None, None, None

            k_shared = min(int(round(k_eff * float(shared_ratio))), k_eff)

        sel_mask = torch.zeros_like(z_norm, dtype=torch.bool)
        intra_pri = z_norm.clone()

        if fb_idx.numel() > 0 and k_shared > 0:
            if alloc_override is not None:
                alloc = alloc_override
            else:
                alloc = self._waterfill_unit_budgets(e_fused[fb_idx], cand_cap, k_shared, unit_temp)

            budget_per_u = torch.zeros((num_u,), device=device, dtype=torch.int64)
            budget_per_u[fb_idx] = alloc
            u_idx_all = torch.searchsorted(uniq_u, all_unit).clamp(0, num_u - 1)
            tok_budget = torch.where(inv_mask, torch.zeros_like(u_idx_all), budget_per_u[u_idx_all])

            partial_u = fb_idx[(alloc > 0) & (alloc < cand_cap.to(torch.int64))]
            if partial_u.numel() > 0:
                in_partial = ((u_idx_all.unsqueeze(-1) == partial_u.view(1, 1, 1, -1)).any(dim=-1)) & (~inv_mask)
                u_part_scores = z_norm.masked_fill(~in_partial, -1e9)
                n_seeds = min(int(partial_u.numel()) * 6, 96)
                _, seed_idx = torch.topk(u_part_scores, k=n_seeds, dim=2)
                seed_sc = torch.gather(u_part_scores, 2, seed_idx)
                seed_u = torch.gather(u_idx_all, 2, seed_idx)
                seed_yx = torch.gather(all_yx, 2, seed_idx.unsqueeze(-1).expand(-1, -1, -1, 2))
                seed_pos = torch.gather(all_pos, 2, seed_idx)
                seed_mod = torch.gather(all_mod, 2, seed_idx)
                seed_val = seed_sc > -1e8

                if self._fast_post and b == 1:
                    any_cand = in_partial[0].any(dim=0)
                    cand_cols = torch.nonzero(any_cand, as_tuple=False).squeeze(-1)
                    if cand_cols.numel() > 0 and seed_val[0].any():
                        s_sc = seed_sc[0].unsqueeze(-1)
                        s_u = seed_u[0].unsqueeze(-1)
                        s_y = seed_yx[0, :, :, 0].unsqueeze(-1)
                        s_x = seed_yx[0, :, :, 1].unsqueeze(-1)
                        s_p = seed_pos[0].unsqueeze(-1)
                        s_m = seed_mod[0].unsqueeze(-1)
                        s_v = seed_val[0].unsqueeze(-1)
                        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
                        blk = 4096
                        n_c_tot = int(cand_cols.numel())
                        for c0 in range(0, n_c_tot, blk):
                            cols = cand_cols[c0 : min(n_c_tot, c0 + blk)]
                            t_in = in_partial[0, :, cols]
                            vp = s_v & t_in.unsqueeze(1)
                            if not vp.any():
                                continue
                            t_u = u_idx_all[0, :, cols].unsqueeze(1)
                            t_y = all_yx[0, :, cols, 0].unsqueeze(1)
                            t_x = all_yx[0, :, cols, 1].unsqueeze(1)
                            t_p = all_pos[0, :, cols].unsqueeze(1)
                            t_m = all_mod[0, :, cols].unsqueeze(1)

                            same_u = vp & (s_u == t_u)
                            is_vis = (s_m > 0) & (t_m > 0) & same_u
                            dy = (t_y - s_y).abs()
                            dx = (t_x - s_x).abs()

                            m_row = is_vis & (dy <= 1)
                            m_col = is_vis & (dx <= 1)
                            m_loc = is_vis & (dy <= 1) & (dx <= 2)
                            m_txt = (s_m == 0) & (t_m == 0) & same_u & (t_p >= s_p - 4) & (t_p <= s_p + 16)

                            sc_row = torch.where(m_row, s_sc - 0.03 - 0.008 * dx.float(), neg_inf)
                            sc_col = torch.where(m_col, s_sc - 0.03 - 0.008 * dy.float(), neg_inf)
                            sc_loc = torch.where(m_loc, s_sc - 0.02, neg_inf)
                            sc_txt = torch.where(m_txt, s_sc - 0.02, neg_inf)
                            boost = torch.maximum(torch.maximum(sc_row, sc_col), torch.maximum(sc_loc, sc_txt)).amax(dim=1)
                            boost = boost.masked_fill(~t_in, -1e30)
                            intra_pri[0, :, cols] = torch.maximum(intra_pri[0, :, cols], boost)
                else:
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

        expand_fn = self._expand_spatiotemporal_span_fast if self._fast_post else self._expand_spatiotemporal_span
        priv_pri = expand_fn(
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
        seed_sc, seed_idx = torch.topk(all_sc, k=m_seeds, dim=2)
        seed_pos = torch.gather(all_pos, 2, seed_idx)
        seed_frm = torch.gather(all_frame, 2, seed_idx)
        seed_mod = torch.gather(all_mod, 2, seed_idx)
        seed_yx = torch.gather(all_yx, 2, seed_idx.unsqueeze(-1).expand(-1, -1, -1, 2))

        seed_valid = (seed_sc > -1e8) & (seed_pos >= 0)
        if not seed_valid.any():
            return all_sc

        s_sc = seed_sc.unsqueeze(-1)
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
            t_pos = all_pos[:, :, st_i:ed_i].unsqueeze(2)
            t_frm = all_frame[:, :, st_i:ed_i].unsqueeze(2)
            t_mod = all_mod[:, :, st_i:ed_i].unsqueeze(2)
            t_y = all_y[:, :, st_i:ed_i].unsqueeze(2)
            t_x = all_x[:, :, st_i:ed_i].unsqueeze(2)

            prop = torch.full((all_sc.shape[0], all_sc.shape[1], ed_i - st_i), -1e9, device=all_sc.device, dtype=all_sc.dtype)

            if is_text_seed.any():
                m_txt = is_text_seed & (t_mod == 0) & (t_pos >= s_pos - 4) & (t_pos <= s_pos + 16)
                cand_txt = (s_sc - 0.02).masked_fill(~m_txt, -1e9).amax(dim=2)
                prop = torch.maximum(prop, cand_txt)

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

    @staticmethod
    def _expand_spatiotemporal_span_fast(
        all_sc: torch.Tensor,
        all_pos: torch.Tensor,
        all_frame: torch.Tensor,
        all_yx: torch.Tensor,
        all_mod: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        """Bit-identical candidate-column filtered 1D/2D/3D seed propagation."""
        n_cold = int(all_sc.shape[2])
        if n_cold == 0:
            return all_sc

        m_seeds = min(max(int(top_k) // 6, 32), 64, n_cold)
        seed_sc, seed_idx = torch.topk(all_sc, k=m_seeds, dim=2)
        seed_pos = torch.gather(all_pos, 2, seed_idx)
        seed_frm = torch.gather(all_frame, 2, seed_idx)
        seed_mod = torch.gather(all_mod, 2, seed_idx)
        seed_yx = torch.gather(all_yx, 2, seed_idx.unsqueeze(-1).expand(-1, -1, -1, 2))

        seed_valid = (seed_sc > -1e8) & (seed_pos >= 0)
        if not seed_valid.any():
            return all_sc

        s_sc = seed_sc.unsqueeze(-1)
        s_pos = seed_pos.unsqueeze(-1)
        s_frm = seed_frm.unsqueeze(-1)
        s_mod = seed_mod.unsqueeze(-1)
        s_y = seed_yx[..., 0].unsqueeze(-1)
        s_x = seed_yx[..., 1].unsqueeze(-1)
        s_val = seed_valid.unsqueeze(-1)

        is_text_seed = s_val & (s_mod == 0)
        is_img_seed = s_val & (s_mod == 1)
        is_vid_seed = s_val & (s_mod == 2)

        has_txt = bool(is_text_seed.any().item())
        has_img = bool(is_img_seed.any().item())
        has_vid = bool(is_vid_seed.any().item())

        hit_mask = torch.zeros((all_sc.shape[0], all_sc.shape[1], n_cold), device=all_sc.device, dtype=torch.bool)
        if has_img or has_vid:
            f_parts: List[torch.Tensor] = []
            if has_img:
                f_parts.append(seed_frm[is_img_seed.squeeze(-1)].to(torch.int64))
            if has_vid:
                vf = seed_frm[is_vid_seed.squeeze(-1)].to(torch.int64)
                f_parts.extend([vf - 1, vf, vf + 1])
            tf_s = torch.unique(torch.cat(f_parts), sorted=True)
            if tf_s.numel() > 0:
                af64 = all_frame.to(torch.int64)
                idx_f = torch.searchsorted(tf_s, af64).clamp(0, tf_s.numel() - 1)
                hit_mask = hit_mask | ((all_mod > 0) & (tf_s[idx_f] == af64))
        if has_txt:
            tp_s = torch.unique(seed_pos[is_text_seed.squeeze(-1)].to(torch.int64), sorted=True)
            if tp_s.numel() > 0:
                ap64 = all_pos.to(torch.int64)
                idx_p = torch.searchsorted(tp_s, ap64 - 16).clamp(0, tp_s.numel() - 1)
                hit_p = tp_s[idx_p]
                hit_mask = hit_mask | ((all_mod == 0) & (hit_p >= ap64 - 16) & (hit_p <= ap64 + 4))

        cand_cols = torch.nonzero(hit_mask.any(dim=0).any(dim=0), as_tuple=False).squeeze(-1)
        out_sc = all_sc.clone()
        n_cand = int(cand_cols.numel())
        if n_cand == 0:
            return out_sc

        all_y = all_yx[..., 0]
        all_x = all_yx[..., 1]
        chunk = 8192
        for st_i in range(0, n_cand, chunk):
            cols = cand_cols[st_i : min(n_cand, st_i + chunk)]
            t_pos = all_pos[:, :, cols].unsqueeze(2)
            t_frm = all_frame[:, :, cols].unsqueeze(2)
            t_mod = all_mod[:, :, cols].unsqueeze(2)
            t_y = all_y[:, :, cols].unsqueeze(2)
            t_x = all_x[:, :, cols].unsqueeze(2)

            prop = torch.full((all_sc.shape[0], all_sc.shape[1], cols.numel()), -1e9, device=all_sc.device, dtype=all_sc.dtype)

            if has_txt:
                m_txt = is_text_seed & (t_mod == 0) & (t_pos >= s_pos - 4) & (t_pos <= s_pos + 16)
                cand_txt = (s_sc - 0.02).masked_fill(~m_txt, -1e9).amax(dim=2)
                prop = torch.maximum(prop, cand_txt)

            if has_img:
                m_img = (
                    is_img_seed
                    & (t_mod == 1)
                    & (t_frm == s_frm)
                    & ((t_y - s_y).abs() <= 1)
                    & ((t_x - s_x).abs() <= 3)
                )
                cand_img = (s_sc - 0.02).masked_fill(~m_img, -1e9).amax(dim=2)
                prop = torch.maximum(prop, cand_img)

            if has_vid:
                df = (t_frm - s_frm).abs()
                spatial_ok = is_vid_seed & (t_mod == 2) & ((t_y - s_y).abs() <= 1) & ((t_x - s_x).abs() <= 2)
                m_same = spatial_ok & (df == 0)
                m_adj = spatial_ok & (df == 1)
                cand_same = (s_sc - 0.02).masked_fill(~m_same, -1e9).amax(dim=2)
                cand_adj = (s_sc - 0.15).masked_fill(~m_adj, -1e9).amax(dim=2)
                prop = torch.maximum(prop, torch.maximum(cand_same, cand_adj))

            out_sc[:, :, cols] = torch.maximum(out_sc[:, :, cols], prop)

        return out_sc
