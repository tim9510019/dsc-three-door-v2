#!/usr/bin/env python3
"""Direction 10: Zero-Training Three-Door V2 Adapter for Qwen3-VL-8B (Native BF16).

Non-invasively wraps `Qwen3VLForConditionalGeneration` (zero weight duplication):
  - Preserves native Qwen3VLVisionModel, DeepStack multi-layer injection, QK-Norm,
    Interleaved 3D M-RoPE, and FFN (with optional J-parity hyperbolic SwiGLU check).
  - Door 1 (P -> C1): Module XI Cayley T-duality anomaly quarantine at Layer 0 entry
    and immediately after DeepStack injections (Layers 0, 1, 2).
  - Door 2 (P -> C2 -> C3): Two-stage Elastic GPU C2 (`c2_exact_cap=8192` lossless
    Phase A -> `c2_slots=4096` Adaptive Dual-Vacuum SSB Phase B) with:
      * Modality-Split Z-score normalization (Text vs Vision stats isolated)
      * QK-Norm-aware directional key novelty + value + balanced holographic syndrome
      * 2D spatial neighborhood smoothing for visual tokens / 1D causal pool for text
      * Exact 100% per-KV-head conserved eviction into SpatioTemporalC3Archive
  - Door 3 (C2 U C3_recall -> P): Exact Online-Softmax delta readout inside o_proj.
  - Rust Guard: Lossless BF16 (u16x3 -> 48-bit u64) 8-Stripe Rolling-ECC &
    snapshot-free multi-turn branching rollback over GF(2^61 - 1).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rust_holographic_guard import RustC2PageGuard
from st_c3_archive import SpatioTemporalC3Archive


def vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024.0 * 1024.0)


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def j_parity_hyperbolic_silu(u: torch.Tensor) -> torch.Tensor:
    """Exact algebraic J-parity decomposition: SiLU(u) === 0.5*u + 0.5*u*tanh(0.5*u)."""
    uf = u.float()
    return (0.5 * uf + 0.5 * uf * torch.tanh(0.5 * uf)).to(u.dtype)


@dataclass
class ThreeDoorVLMConfig:
    window_size: int = 256
    sink_size: int = 4
    c2_exact_cap: int = 8192
    c2_slots: int = 4096

    door2_mode: str = "v2_st_elastic"  # "v2_st_elastic"
    door2_modality_split: bool = True
    door2_per_head_weight: float = 0.50
    door2_imp_weight: float = 1.0
    door2_holo_weight: float = 0.35
    door2_val_protect: bool = True
    door2_adaptive_ssb: bool = True
    door2_spatial_pool_2d: bool = True
    door2_ssb_vis_ratio: float = 0.50
    door2_strict_dedup_thresh: float = 0.80
    door2_strict_dedup_penalty: float = 4.0
    door2_holo_dedup_thresh: float = 0.92
    door2_holo_dedup_penalty: float = 3.0
    c2_span_k: int = 16
    door2_stratified_ratio: float = 0.0

    enable_c3_archive: bool = True
    c3_recall_slots: int = 512
    c3_span_mode: str = "2d_3d_st"           # "none" | "1d" | "2d_3d_st" | "unified_structural"
    c3_query_salience_mode: str = "zscore_salience"  # "none" | "zscore_salience"
    c3_recall_max_chunk: int = 256
    c3_tile_size: int = 4096
    c3_two_pass_routing: bool = False
    c3_probe_layers: Tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32)
    c3_prior_weight_shallow: float = 0.65
    c3_prior_weight_mid: float = 0.50
    c3_prior_weight_deep: float = 0.35
    c3_unit_temp: float = 1.0
    c3_unit_z_floor: float = 1.2
    c3_shared_ratio: float = 0.75
    c3_conf_gate_low: float = 1.8
    c3_conf_gate_high: float = 3.2
    c3_adaptive_budget: bool = False
    c3_min_slots: int = 1536
    c3_demand_z_thresh: float = 1.5
    c3_demand_max_units: int = 6
    c3_involution_mode: str = "off"  # "off" | "phase_a_int8" | "phase_b_int4"
    c3_int4_k_group_size: int = 128
    c3_int4_v_group_size: int = 128

    door1_mode: str = "cayley_xi"  # "cayley_xi" | "clamp"
    door1_sigma_mult: float = 100.0
    verify_j_parity_swiglu: bool = False

    enable_rust_guard: bool = False
    guard_rolling_stripes: int = 8
    guard_verify_stride: int = 16
    guard_words_per_page: int = 16  # 48 BF16 elements per stripe per (layer, head)


class BF16RollingC2Guard:
    """Lossless BF16 (uint16x3 -> 48-bit u64) 8-Stripe Rolling-ECC Rust Guard over GF(2^61-1)."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int = 8,
        words_per_page: int = 16,
        rolling_stripes: int = 8,
        verify_stride: int = 16,
        seed: int = 0x9E3779B97F4A7C15,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.words_per_page = int(words_per_page)
        self.rolling_stripes = min(int(rolling_stripes), self.num_kv_heads)
        self.verify_stride = max(1, int(verify_stride))
        self.fp16_per_page = 3 * self.words_per_page

        self.guards = [
            RustC2PageGuard(num_layers=self.num_layers, words_per_page=self.words_per_page, seed=seed + si * 97)
            for si in range(self.rolling_stripes)
        ]
        self.anchor_pos: Optional[torch.Tensor] = None
        self.sealed = False
        self.stats: Dict[str, Any] = {
            "seal_calls": 0,
            "verify_calls": 0,
            "healed_words_total": 0,
            "rollbacks": 0,
            "last_verify_us": 0.0,
        }

    @staticmethod
    def _extract_all_anchor_pages(
        layer_states: List[Dict[str, Any]],
        rolling_stripes: int,
        n_anchors: int,
        fp16_per_page: int,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Extract [rolling_stripes, num_layers, fp16_per_page] uint16 in ONE batched GPU->CPU copy."""
        num_l = len(layer_states)
        gpu_slices: List[torch.Tensor] = []
        meta: List[Tuple[int, int]] = []
        dev = None
        for li, st in enumerate(layer_states):
            c2_k = st.get("c2_k")
            if c2_k is None or c2_k.shape[2] == 0:
                meta.append((0, 0))
                gpu_slices.append(torch.empty(0))
                continue
            dev = c2_k.device
            take = min(n_anchors, int(c2_k.shape[2]))
            # (rolling_stripes, take * D) -> slice [:fp16_per_page]
            s_flat = c2_k[0, :rolling_stripes, :take, :].reshape(rolling_stripes, -1)[:, :fp16_per_page]
            n_el = int(s_flat.shape[1])
            if n_el < fp16_per_page:
                pad = torch.zeros((rolling_stripes, fp16_per_page - n_el), device=dev, dtype=torch.uint16)
                s_u16 = torch.cat([s_flat.contiguous().view(torch.uint16), pad], dim=1)
            else:
                s_u16 = s_flat.contiguous().view(torch.uint16)
            gpu_slices.append(s_u16)
            meta.append((take, n_el))

        if dev is None:
            return np.zeros((rolling_stripes, num_l, fp16_per_page), dtype=np.uint16), meta

        for li in range(num_l):
            if gpu_slices[li].numel() == 0:
                gpu_slices[li] = torch.zeros((rolling_stripes, fp16_per_page), device=dev, dtype=torch.uint16)
        # Single batched GPU->CPU transfer: (num_l, rolling_stripes, fp16_per_page) -> (rolling_stripes, num_l, fp16_per_page)
        batched = torch.stack(gpu_slices, dim=0).permute(1, 0, 2).contiguous().cpu().numpy()
        return batched, meta

    def seal(self, layer_states: List[Dict[str, Any]]) -> None:
        n_anchors = max(1, (self.fp16_per_page + 127) // 128)
        batched_u16, _ = self._extract_all_anchor_pages(
            layer_states, self.rolling_stripes, n_anchors, self.fp16_per_page
        )
        for si in range(self.rolling_stripes):
            self.guards[si].seal_u16_pages(batched_u16[si])
        if layer_states and layer_states[0].get("c2_pos") is not None:
            self.anchor_pos = layer_states[0]["c2_pos"][:, :, :n_anchors].clone()
        for st in layer_states:
            st["c2_anchor_dirty"] = False
        self.sealed = True
        self.stats["seal_calls"] += 1

    def verify_and_heal_all_stripes(self, layer_states: List[Dict[str, Any]]) -> int:
        if not self.sealed:
            return 0
        import time
        t0 = time.perf_counter()
        n_anchors = max(1, (self.fp16_per_page + 127) // 128)
        batched_u16, meta = self._extract_all_anchor_pages(
            layer_states, self.rolling_stripes, n_anchors, self.fp16_per_page
        )
        healed_total = 0
        for si in range(self.rolling_stripes):
            rc, healed_u16, _ = self.guards[si].verify_and_heal_u16_pages(batched_u16[si])
            self.stats["verify_calls"] += 1
            if rc > 0:
                healed_total += int(rc)
                self.stats["healed_words_total"] += int(rc)
                for li, st in enumerate(layer_states):
                    take, n_el = meta[li]
                    c2_k = st.get("c2_k")
                    if c2_k is not None and n_el > 0:
                        dev = c2_k.device
                        dt = c2_k.dtype
                        restored = torch.from_numpy(healed_u16[li, :n_el].copy()).to(device=dev).view(dt)
                        c2_k[0, si, :take, :].reshape(-1)[:n_el].copy_(restored)
                        vac_vis = st.get("c2_vac_vis")
                        if vac_vis is not None and vac_vis["k"].shape[2] >= take:
                            vac_vis["k"][0, si, :take, :].reshape(-1)[:n_el].copy_(restored)
                        c2_k_eff = st.get("c2_k_eff")
                        if c2_k_eff is not None and c2_k_eff.shape[2] >= take:
                            c2_k_eff[0, si, :take, :].reshape(-1)[:n_el].copy_(restored)
        self.stats["last_verify_us"] = (time.perf_counter() - t0) * 1e6
        return healed_total

    def step_verify_strided(self, layer_states: List[Dict[str, Any]], step_idx: int) -> int:
        if not self.sealed:
            return 0
        if any(st.get("c2_anchor_dirty", False) for st in layer_states):
            self.seal(layer_states)
            return 0
        if (step_idx % self.verify_stride) != 0:
            return 0
        return self.verify_and_heal_all_stripes(layer_states)

    def verify_all(self, layer_states: List[Dict[str, Any]]) -> bool:
        """Return True iff guard is sealed and all 8 stripes x 36 layers pass with 0 healed words."""
        if not self.sealed:
            return False
        return self.verify_and_heal_all_stripes(layer_states) == 0

    def record_turn_delta(self, branch_tag: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        h_val = abs(hash((branch_tag, seq_len)))
        da = np.array([(h_val + i * 131) & ((1 << 40) - 1) for i in range(8)], dtype=np.uint64)
        db = np.array([(h_val ^ (i * 997)) & ((1 << 40) - 1) for i in range(8)], dtype=np.uint64)
        self.guards[0].turn_kernel.execute_step(da, db)
        return da, db

    def rollback_turn_delta(self, da: np.ndarray, db: np.ndarray) -> None:
        self.guards[0].turn_kernel.self_rollback_step(da, db)
        self.stats["rollbacks"] += 1


class ThreeDoorVLMState:
    """Complete streaming state across all 36 Qwen3-VL decoder layers."""

    def __init__(
        self,
        num_layers: int,
        layer_states: List[Dict[str, Any]],
        pos_cursor: int = 0,
        rope_delta: Optional[torch.Tensor] = None,
        guard: Optional[BF16RollingC2Guard] = None,
        is_branch_view: bool = False,
        anchor_ref: Optional["ThreeDoorVLMState"] = None,
        anchor_pos_cursor: Optional[int] = None,
    ) -> None:
        self.num_layers = num_layers
        self.layer_states = layer_states
        self.pos_cursor = int(pos_cursor)
        self.rope_delta = rope_delta
        self.guard = guard
        self.is_branch_view = bool(is_branch_view)
        self.anchor_ref = anchor_ref
        self.anchor_pos_cursor = int(pos_cursor if anchor_pos_cursor is None else anchor_pos_cursor)
        self.last_routing_stats: Optional[Dict[str, Any]] = None

    @staticmethod
    def _clone_obj(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return v.clone()
        if isinstance(v, SpatioTemporalC3Archive):
            return v.shallow_copy()
        if isinstance(v, dict):
            return {dk: ThreeDoorVLMState._clone_obj(dv) for dk, dv in v.items()}
        if isinstance(v, list):
            return [ThreeDoorVLMState._clone_obj(x) for x in v]
        return v

    def shallow_copy(self, keep_guard: bool = False) -> "ThreeDoorVLMState":
        """Recursively clone GPU P/C2 state tensors while sharing immutable C3 CPU chunks.

        Note: `keep_guard=False` by default so ephemeral query/evaluation branches do
        not re-seal or mutate the parent checkpoint's Rust ECC guard.
        """
        copied: List[Dict[str, Any]] = [
            {k: self._clone_obj(v) for k, v in st.items()} for st in self.layer_states
        ]
        rd = self.rope_delta.clone() if self.rope_delta is not None else None
        st_cp = ThreeDoorVLMState(
            num_layers=self.num_layers,
            layer_states=copied,
            pos_cursor=self.pos_cursor,
            rope_delta=rd,
            guard=(self.guard if keep_guard else None),
        )
        st_cp.last_routing_stats = dict(self.last_routing_stats) if self.last_routing_stats is not None else None
        return st_cp

    def branch_view(self, keep_guard: bool = False) -> "ThreeDoorVLMState":
        """Create a zero-copy read-only view sharing all parent H0 P/C2/C3 tensors."""
        root = self.anchor_ref if (self.is_branch_view and self.anchor_ref is not None) else self
        views: List[Dict[str, Any]] = []
        for st in self.layer_states:
            d = dict(st)
            d["branch_k"] = st.get("branch_k") if self.is_branch_view else None
            d["branch_v"] = st.get("branch_v") if self.is_branch_view else None
            d["branch_kp"] = st.get("branch_kp") if self.is_branch_view else None
            d["branch_pos"] = st.get("branch_pos") if self.is_branch_view else None
            d["c2_recall_k"] = None
            d["c2_recall_v"] = None
            d["c2_recall_pos"] = None
            d["c2_k_eff"] = None
            d["c2_v_eff"] = None
            d["c2_pos_eff"] = None
            views.append(d)
        st_view = ThreeDoorVLMState(
            num_layers=self.num_layers,
            layer_states=views,
            pos_cursor=self.pos_cursor,
            rope_delta=self.rope_delta,
            guard=(self.guard if keep_guard else None),
            is_branch_view=True,
            anchor_ref=root,
            anchor_pos_cursor=root.pos_cursor,
        )
        st_view.last_routing_stats = None
        return st_view


class ThreeDoorQwen3VLAdapter:
    """Zero-training Three-Door V2 adapter wrapping a live Qwen3VLForConditionalGeneration."""

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        tcfg: Optional[ThreeDoorVLMConfig] = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tcfg = tcfg or ThreeDoorVLMConfig()
        self.text_cfg = model.config.text_config
        self.num_layers = int(self.text_cfg.num_hidden_layers)
        self.hidden_size = int(self.text_cfg.hidden_size)
        self.num_heads = int(self.text_cfg.num_attention_heads)
        self.num_kv_heads = int(self.text_cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.text_cfg, "head_dim", self.hidden_size // self.num_heads))
        self.n_rep = self.num_heads // self.num_kv_heads
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.door1_median_norm = 1.0
        self.door1_activations = 0
        self.last_recall_stats: Dict[str, Any] = {}

        self.m_write_k: List[torch.Tensor] = []
        self.holo_H: List[torch.Tensor] = []
        self._init_offline_subspaces()

    @torch.no_grad()
    def _init_offline_subspaces(self) -> None:
        """Compute zero-training per-KV-head top-85% SVD write subspace + balanced holo H."""
        self.m_write_k.clear()
        self.holo_H.clear()
        layers = self.model.model.language_model.layers
        for li in range(self.num_layers):
            attn = layers[li].self_attn
            w_k = attn.k_proj.weight.detach().float().view(self.num_kv_heads, self.head_dim, self.hidden_size)
            k_norm_w = attn.k_norm.weight.detach().float().view(1, self.head_dim, 1)
            w_k_eff = w_k * k_norm_w  # (n_kv, D, hidden)

            mk_heads = []
            for hi in range(self.num_kv_heads):
                u, s, _ = torch.linalg.svd(w_k_eff[hi], full_matrices=False)
                energy = torch.cumsum(s * s, dim=0) / (s * s).sum().clamp(min=1e-12)
                rank = int((energy < 0.85).sum().item()) + 1
                rank = max(16, min(self.head_dim, rank))
                u_r = u[:, :rank]
                mk_heads.append(u_r @ u_r.T)
            mk = torch.stack(mk_heads, dim=0).to(device=self.device, dtype=torch.float32)  # (n_kv, D, D)
            self.m_write_k.append(mk)

            gen = torch.Generator(device="cpu").manual_seed(10007 + li * 31)
            h_raw = torch.randn(2 * self.head_dim, 64, generator=gen, dtype=torch.float32)
            q_orth, _ = torch.linalg.qr(h_raw, mode="reduced")
            self.holo_H.append(q_orth.to(device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def calibrate_door1(self, sample_text_ids: Optional[torch.Tensor] = None, sample_img: Optional[Any] = None) -> float:
        """Calibrate Door 1 median token norm conservatively over clean text + visual embeddings."""
        norms: List[float] = []
        if sample_text_ids is None:
            sample_text_ids = torch.arange(100, 356, device=self.device, dtype=torch.long).unsqueeze(0)
        emb_t = self.model.get_input_embeddings()(sample_text_ids.to(self.device)).float()
        norms.append(float(emb_t.norm(dim=-1).median().item()))
        if sample_img is not None:
            msgs = [{"role": "user", "content": [{"type": "image", "image": sample_img}, {"type": "text", "text": "Hi"}]}]
            inp = self.processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
            )
            pv = inp["pixel_values"].to(device=self.device, dtype=self.model.model.visual.dtype)
            g = inp["image_grid_thw"].to(device=self.device)
            v_out = self.model.model.visual(pv, grid_thw=g, return_dict=True)
            v_emb = v_out.pooler_output.float()
            norms.append(float(v_emb.norm(dim=-1).median().item()))
            for ds in v_out.deepstack_features:
                norms.append(float((v_emb + ds.float()).norm(dim=-1).median().item()))
        self.door1_median_norm = max(1e-4, max(norms))
        return self.door1_median_norm

    def _door1_anomaly_quarantine(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Door 1 (P -> C1): Module XI Cayley T-duality containment (>= 100x clean median)."""
        r0 = max(1e-4, float(self.door1_median_norm))
        thresh = r0 * float(self.tcfg.door1_sigma_mult)
        x32 = x.float()
        m = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        norms = m * (x32 / m).norm(dim=-1, keepdim=True).clamp(min=1e-8)
        over = norms > thresh
        n_trig = int(over.sum().item())
        if n_trig == 0:
            return x, 0
        if self.tcfg.door1_mode == "cayley_xi":
            u = (thresh / norms).clamp(min=0.0, max=1.0)
            cayley_sin = (2.0 * u) / (1.0 + u * u)
            r_target = r0 * (1.0 + cayley_sin)
            scale = torch.where(over, r_target / norms, torch.ones_like(norms))
        else:
            scale = torch.where(over, thresh / norms, torch.ones_like(norms))
        self.door1_activations += n_trig
        return (x32 * scale).to(x.dtype), n_trig

    @staticmethod
    def _init_layer_state() -> Dict[str, Any]:
        return {
            "k_win": None, "kp_win": None, "v_win": None, "pos_win": None,
            "frm_win": None, "yx_win": None, "mod_win": None, "imp_win": None,
            "k_sink": None, "v_sink": None, "pos_sink": None,
            "c2_k": None, "c2_v": None, "c2_sc": None, "c2_sc_m": None, "c2_pos": None,
            "c2_frm": None, "c2_yx": None, "c2_mod": None,
            "c2_ku_i8": None, "c2_syn_i8": None,
            "c2_ku_chunks": None, "c2_syn_chunks": None,
            "c2_vac_vis": None, "c2_vac_holo": None, "c2_vac_skel": None,
            "c2_exact_mode": True,
            "mod_stats": {"txt": {}, "vis": {}},
            "imp_mean": None, "imp_var": None,
            "raw_tail": None, "holo_raw_tail": None,
            "redundancy_ema": None,
            "c3_archive": None,
            "c2_recall_k": None, "c2_recall_v": None, "c2_recall_pos": None,
            "c2_k_eff": None, "c2_v_eff": None, "c2_pos_eff": None,
        }

    def init_state(self, with_guard: Optional[bool] = None) -> ThreeDoorVLMState:
        use_g = self.tcfg.enable_rust_guard if with_guard is None else bool(with_guard)
        guard = (
            BF16RollingC2Guard(
                num_layers=self.num_layers,
                num_kv_heads=self.num_kv_heads,
                words_per_page=self.tcfg.guard_words_per_page,
                rolling_stripes=self.tcfg.guard_rolling_stripes,
                verify_stride=self.tcfg.guard_verify_stride,
            )
            if use_g
            else None
        )
        return ThreeDoorVLMState(
            num_layers=self.num_layers,
            layer_states=[self._init_layer_state() for _ in range(self.num_layers)],
            pos_cursor=0,
            rope_delta=None,
            guard=guard,
        )

    @staticmethod
    def _causal_span_pool(
        cur: torch.Tensor, prev_tail: Optional[torch.Tensor], span_k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_ev = cur.shape[-1]
        cat = torch.cat([prev_tail, cur], dim=-1) if prev_tail is not None else cur
        pad_len = span_k - 1
        span_max = F.max_pool1d(F.pad(cat, (pad_len, 0), value=-1e4), kernel_size=span_k, stride=1)[..., -n_ev:]
        pos_cur = F.relu(cat)
        span_sum = F.avg_pool1d(F.pad(pos_cur, (pad_len, 0), value=0.0), kernel_size=span_k, stride=1)[..., -n_ev:]
        out = 0.25 * cur + 0.50 * span_max + 2.0 * span_sum
        next_tail = cat[..., -(span_k - 1):].detach() if cat.shape[-1] >= (span_k - 1) else cat.detach()
        return out, next_tail

    @staticmethod
    def _spatial_2d_pool_within_chunk(
        raw_head: torch.Tensor,
        frm_ev: torch.Tensor,
        yx_ev: torch.Tensor,
        mod_ev: torch.Tensor,
    ) -> torch.Tensor:
        """2D spatial score propagation across adjacent patches within same frame_uid."""
        vis_mask = mod_ev > 0
        if int(vis_mask.sum().item()) <= 1:
            return raw_head
        v_idx = torch.nonzero(vis_mask, as_tuple=False).squeeze(-1)
        m = int(v_idx.numel())
        f_v = frm_ev[v_idx]
        y_v = yx_ev[v_idx, 0]
        x_v = yx_ev[v_idx, 1]
        adj = (
            (f_v.unsqueeze(1) == f_v.unsqueeze(0))
            & ((y_v.unsqueeze(1) - y_v.unsqueeze(0)).abs() <= 1)
            & ((x_v.unsqueeze(1) - x_v.unsqueeze(0)).abs() <= 1)
        )  # (m, m)
        sc_v = raw_head[:, :, v_idx]  # (B, n_kv, m)
        nbr_max = sc_v.unsqueeze(-2).expand(-1, -1, m, -1).masked_fill(~adj.view(1, 1, m, m), -1e4).amax(dim=-1)
        out = raw_head.clone()
        out[:, :, v_idx] = 0.50 * sc_v + 0.50 * nbr_max
        return out

    @staticmethod
    def _update_mod_zscore(
        mstat: Dict[str, torch.Tensor],
        k_unit_sub: torch.Tensor,
        v_sub: torch.Tensor,
        syn_sub: torch.Tensor,
        valid_stat_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute modality-isolated directional key + value + holo Z-scores and dsyn."""
        has_v = bool(valid_stat_mask.any().item())
        ks = k_unit_sub[:, :, valid_stat_mask, :] if has_v else k_unit_sub
        vs = v_sub[:, :, valid_stat_mask, :] if has_v else v_sub
        ss = syn_sub[:, :, valid_stat_mask, :] if has_v else syn_sub

        if "k_ema" not in mstat:
            mstat["k_ema"] = F.normalize(ks.mean(dim=2, keepdim=True), dim=-1, eps=1e-6).detach()
            mstat["v_ema"] = vs.mean(dim=2, keepdim=True).detach()
            mstat["h_ema"] = ss.mean(dim=2, keepdim=True).detach()
        else:
            mstat["k_ema"] = F.normalize(
                0.95 * mstat["k_ema"] + 0.05 * ks.mean(dim=2, keepdim=True), dim=-1, eps=1e-6
            ).detach()
            mstat["v_ema"] = (0.95 * mstat["v_ema"] + 0.05 * vs.mean(dim=2, keepdim=True)).detach()
            mstat["h_ema"] = (0.95 * mstat["h_ema"] + 0.05 * ss.mean(dim=2, keepdim=True)).detach()

        k_nov = (k_unit_sub - mstat["k_ema"]).norm(dim=-1)
        v_nov = (v_sub - mstat["v_ema"]).norm(dim=-1)
        dsyn = syn_sub - mstat["h_ema"]
        syn_nov = dsyn.norm(dim=-1)

        kns = k_nov[:, :, valid_stat_mask] if has_v else k_nov
        vns = v_nov[:, :, valid_stat_mask] if has_v else v_nov
        sns = syn_nov[:, :, valid_stat_mask] if has_v else syn_nov
        if "kn_m" not in mstat:
            mstat["kn_m"] = kns.mean(dim=-1, keepdim=True).detach()
            mstat["kn_v"] = kns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            mstat["vn_m"] = vns.mean(dim=-1, keepdim=True).detach()
            mstat["vn_v"] = vns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            mstat["sn_m"] = sns.mean(dim=-1, keepdim=True).detach()
            mstat["sn_v"] = sns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
        elif kns.shape[2] >= 16:
            mstat["kn_m"] = (0.9 * mstat["kn_m"] + 0.1 * kns.mean(dim=-1, keepdim=True)).detach()
            mstat["kn_v"] = (0.9 * mstat["kn_v"] + 0.1 * kns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            mstat["vn_m"] = (0.9 * mstat["vn_m"] + 0.1 * vns.mean(dim=-1, keepdim=True)).detach()
            mstat["vn_v"] = (0.9 * mstat["vn_v"] + 0.1 * vns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            mstat["sn_m"] = (0.9 * mstat["sn_m"] + 0.1 * sns.mean(dim=-1, keepdim=True)).detach()
            mstat["sn_v"] = (0.9 * mstat["sn_v"] + 0.1 * sns.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()

        kz = (k_nov - mstat["kn_m"]) / torch.sqrt(mstat["kn_v"] + 1e-5)
        vz = (v_nov - mstat["vn_m"]) / torch.sqrt(mstat["vn_v"] + 1e-5)
        sz = (syn_nov - mstat["sn_m"]) / torch.sqrt(mstat["sn_v"] + 1e-5)
        return kz, vz, sz, dsyn

    @staticmethod
    def _merge_ssb_vacuum_st(
        vac: Optional[Dict[str, torch.Tensor]],
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        new_sc: torch.Tensor,
        new_ku_i8: torch.Tensor,
        new_syn_i8: torch.Tensor,
        new_pos: torch.Tensor,
        new_frm: torch.Tensor,
        new_yx: torch.Tensor,
        new_mod: torch.Tensor,
        cap: int,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        n_old = 0 if vac is None else int(vac["k"].shape[2])
        if vac is None:
            ck, cv, csc, cku, csyn, cpos, cfrm, cyx, cmod = (
                new_k, new_v, new_sc, new_ku_i8, new_syn_i8, new_pos, new_frm, new_yx, new_mod
            )
        else:
            ck = torch.cat([vac["k"], new_k], dim=2)
            cv = torch.cat([vac["v"], new_v], dim=2)
            csc = torch.cat([vac["sc"], new_sc], dim=2)
            cku = torch.cat([vac["ku_i8"], new_ku_i8], dim=2)
            csyn = torch.cat([vac["syn_i8"], new_syn_i8], dim=2)
            cpos = torch.cat([vac["pos"], new_pos], dim=2)
            cfrm = torch.cat([vac["frm"], new_frm], dim=2)
            cyx = torch.cat([vac["yx"], new_yx], dim=2)
            cmod = torch.cat([vac["mod"], new_mod], dim=2)

        n_tot = int(csc.shape[2])
        k_keep = min(cap, n_tot)
        sorted_sc, sorted_idx = torch.sort(csc, dim=2, descending=True)
        top_sc = sorted_sc[:, :, :k_keep]
        top_idx = sorted_idx[:, :, :k_keep]
        d = ck.shape[-1]
        hd = csyn.shape[-1]
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_h = top_idx.unsqueeze(-1).expand(-1, -1, -1, hd)
        idx_2 = top_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
        kept = {
            "k": torch.gather(ck, 2, idx_d).detach(),
            "v": torch.gather(cv, 2, idx_d).detach(),
            "sc": top_sc.detach(),
            "ku_i8": torch.gather(cku, 2, idx_d).detach(),
            "syn_i8": torch.gather(csyn, 2, idx_h).detach(),
            "pos": torch.gather(cpos, 2, top_idx).detach(),
            "frm": torch.gather(cfrm, 2, top_idx).detach(),
            "yx": torch.gather(cyx, 2, idx_2).detach(),
            "mod": torch.gather(cmod, 2, top_idx).detach(),
        }
        if n_tot <= k_keep:
            return kept, None

        ev_idx = sorted_idx[:, :, k_keep:]
        ev_idx_d = ev_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        ev_idx_2 = ev_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
        evicted = {
            "k": torch.gather(ck, 2, ev_idx_d).detach(),
            "v": torch.gather(cv, 2, ev_idx_d).detach(),
            "pos": torch.gather(cpos, 2, ev_idx).detach(),
            "frm": torch.gather(cfrm, 2, ev_idx).detach(),
            "yx": torch.gather(cyx, 2, ev_idx_2).detach(),
            "mod": torch.gather(cmod, 2, ev_idx).detach(),
            "sc": sorted_sc[:, :, k_keep:].detach(),
            "from_old": (ev_idx < n_old).detach(),
        }
        return kept, evicted

    @staticmethod
    def _update_stratified_skeleton_st(
        old_skel: Optional[Dict[str, torch.Tensor]],
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        new_sc: torch.Tensor,
        new_ku_i8: torch.Tensor,
        new_syn_i8: torch.Tensor,
        new_pos: torch.Tensor,
        new_frm: torch.Tensor,
        new_yx: torch.Tensor,
        new_mod: torch.Tensor,
        s_skel: int,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        """Maintain `s_skel` uniformly distributed per-unit skeleton anchors (0% starvation across units)."""
        n_old = 0 if old_skel is None else int(old_skel["k"].shape[2])
        if old_skel is None:
            ck, cv, csc, cku, csyn, cpos, cfrm, cyx, cmod = (
                new_k, new_v, new_sc, new_ku_i8, new_syn_i8, new_pos, new_frm, new_yx, new_mod
            )
        else:
            ck = torch.cat([old_skel["k"], new_k], dim=2)
            cv = torch.cat([old_skel["v"], new_v], dim=2)
            csc = torch.cat([old_skel["sc"], new_sc], dim=2)
            cku = torch.cat([old_skel["ku_i8"], new_ku_i8], dim=2)
            csyn = torch.cat([old_skel["syn_i8"], new_syn_i8], dim=2)
            cpos = torch.cat([old_skel["pos"], new_pos], dim=2)
            cfrm = torch.cat([old_skel["frm"], new_frm], dim=2)
            cyx = torch.cat([old_skel["yx"], new_yx], dim=2)
            cmod = torch.cat([old_skel["mod"], new_mod], dim=2)

        b, n_kv, n_tot, d = ck.shape
        hd = csyn.shape[-1]
        k_keep = min(int(s_skel), n_tot)
        unit_id = SpatioTemporalC3Archive._compute_unit_ids(cpos, cfrm)

        sc_clamped = csc.float().clamp(-1e4, 1e4)
        key_u = (unit_id << 30) + torch.round((1e4 - sc_clamped) * 1e4).to(torch.int64)
        ord_u = torch.argsort(key_u, dim=2)
        s_unit = torch.gather(unit_id, 2, ord_u)
        s_sc = torch.gather(sc_clamped, 2, ord_u)

        is_start = torch.ones_like(s_unit, dtype=torch.bool)
        is_start[:, :, 1:] = s_unit[:, :, 1:] != s_unit[:, :, :-1]
        p_idx = torch.arange(n_tot, device=ck.device, dtype=torch.int64).view(1, 1, n_tot).expand(b, n_kv, n_tot)
        sp, _ = torch.cummax(torch.where(is_start, p_idx, torch.zeros_like(p_idx)), dim=2)
        rank_in_u = p_idx - sp

        # When unique units exceed s_skel, select 1 anchor uniformly per temporal bin so the entire timeline stays indexed
        u_min = s_unit.amin(dim=2, keepdim=True)
        u_max = s_unit.amax(dim=2, keepdim=True)
        span_u = (u_max - u_min).clamp(min=1)
        bin_id = torch.div((s_unit - u_min) * max(1, k_keep - 1), span_u, rounding_mode="floor").clamp(0, max(0, k_keep - 1))

        rank0_mask = rank_in_u == 0
        key_bin = (torch.where(rank0_mask, bin_id, torch.full_like(bin_id, k_keep) + rank_in_u) << 30) + torch.round(
            (1e4 - s_sc) * 1e4
        ).to(torch.int64)
        ord_bin = torch.argsort(key_bin, dim=2)
        s_bin = torch.gather(bin_id, 2, ord_bin)
        s_r0 = torch.gather(rank0_mask, 2, ord_bin)
        is_bin_win = torch.zeros_like(s_bin, dtype=torch.bool)
        is_bin_win[:, :, 0] = s_r0[:, :, 0]
        is_bin_win[:, :, 1:] = s_r0[:, :, 1:] & (s_bin[:, :, 1:] != s_bin[:, :, :-1])

        s_pri_sorted = torch.where(
            torch.gather(rank0_mask, 2, ord_bin),
            torch.where(is_bin_win, 1e5 + torch.gather(s_sc, 2, ord_bin), 1e4 + torch.gather(s_sc, 2, ord_bin)),
            torch.gather(s_sc, 2, ord_bin) - torch.gather(rank_in_u, 2, ord_bin).float() * 1e3,
        )
        orig_ord = torch.gather(ord_u, 2, ord_bin)
        skel_pri = torch.empty_like(s_pri_sorted)
        skel_pri.scatter_(2, orig_ord, s_pri_sorted)

        _, sort_idx = torch.sort(skel_pri, dim=2, descending=True)
        top_idx = sort_idx[:, :, :k_keep]
        idx_d = top_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_h = top_idx.unsqueeze(-1).expand(-1, -1, -1, hd)
        idx_2 = top_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
        kept = {
            "k": torch.gather(ck, 2, idx_d).detach(),
            "v": torch.gather(cv, 2, idx_d).detach(),
            "sc": torch.gather(csc, 2, top_idx).detach(),
            "ku_i8": torch.gather(cku, 2, idx_d).detach(),
            "syn_i8": torch.gather(csyn, 2, idx_h).detach(),
            "pos": torch.gather(cpos, 2, top_idx).detach(),
            "frm": torch.gather(cfrm, 2, top_idx).detach(),
            "yx": torch.gather(cyx, 2, idx_2).detach(),
            "mod": torch.gather(cmod, 2, top_idx).detach(),
        }
        if n_tot <= k_keep or n_old == 0:
            return kept, None

        ev_idx = sort_idx[:, :, k_keep:]
        from_old = ev_idx < n_old
        if not from_old.any():
            return kept, None
        ev_d = ev_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        ev_2 = ev_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
        evicted_old = {
            "k": torch.gather(ck, 2, ev_d).detach(),
            "v": torch.gather(cv, 2, ev_d).detach(),
            "pos": torch.gather(cpos, 2, ev_idx).masked_fill(~from_old, -1).detach(),
            "frm": torch.gather(cfrm, 2, ev_idx).detach(),
            "yx": torch.gather(cyx, 2, ev_2).detach(),
            "mod": torch.gather(cmod, 2, ev_idx).detach(),
            "valid": from_old.detach(),
        }
        return kept, evicted_old

    def _door2_evict_v2_st_elastic(
        self,
        layer_idx: int,
        k_evict: torch.Tensor,
        kp_evict: torch.Tensor,
        v_evict: torch.Tensor,
        pos_evict: torch.Tensor,
        frm_evict: torch.Tensor,
        yx_evict: torch.Tensor,
        mod_evict: torch.Tensor,
        st: Dict[str, Any],
        imp_evict: Optional[torch.Tensor] = None,
    ) -> None:
        sink_n = self.tcfg.sink_size
        if sink_n > 0:
            keep_ev = pos_evict >= sink_n
            if not keep_ev.any():
                return
            if not keep_ev.all():
                k_evict = k_evict[:, :, keep_ev, :]
                kp_evict = kp_evict[:, :, keep_ev, :]
                v_evict = v_evict[:, :, keep_ev, :]
                pos_evict = pos_evict[keep_ev]
                frm_evict = frm_evict[keep_ev]
                yx_evict = yx_evict[keep_ev]
                mod_evict = mod_evict[keep_ev]
                if imp_evict is not None:
                    imp_evict = imp_evict[:, :, keep_ev]

        b, n_kv, n_ev, d = kp_evict.shape
        if n_ev == 0:
            return

        # Per-KV-head top-85% SVD subspace projection of QK-normalized pre-RoPE K
        k_svd = torch.einsum("bknd,kdc->bknc", kp_evict.float(), self.m_write_k[layer_idx])
        k_unit = F.normalize(k_svd, dim=-1, eps=1e-6)
        v_f = v_evict.float()
        v_unit = F.normalize(v_f, dim=-1, eps=1e-6)
        ku_half = k_unit.half()
        ku_i8 = torch.round(k_unit * 127.0).clamp(-127, 127).to(torch.int8)

        psi_bal = torch.cat([k_unit, v_unit], dim=-1)
        syn = torch.matmul(psi_bal, self.holo_H[layer_idx])  # (B, n_kv, n_ev, 64)

        # Modality-Split vs Unified Z-Score Novelty
        non_bos = pos_evict > 0
        if self.tcfg.door2_modality_split:
            is_vis = mod_evict > 0
            is_txt = ~is_vis
            k_z = torch.zeros((b, n_kv, n_ev), device=k_evict.device, dtype=torch.float32)
            v_z = torch.zeros_like(k_z)
            syn_z = torch.zeros_like(k_z)
            dsyn = torch.empty_like(syn)

            if is_txt.any():
                idx_t = torch.nonzero(is_txt, as_tuple=False).squeeze(-1)
                nb_t = non_bos[idx_t]
                kz_t, vz_t, sz_t, ds_t = self._update_mod_zscore(
                    st["mod_stats"]["txt"], k_unit[:, :, idx_t, :], v_f[:, :, idx_t, :], syn[:, :, idx_t, :], nb_t
                )
                k_z[:, :, idx_t] = kz_t
                v_z[:, :, idx_t] = vz_t
                syn_z[:, :, idx_t] = sz_t
                dsyn[:, :, idx_t, :] = ds_t
            if is_vis.any():
                idx_v = torch.nonzero(is_vis, as_tuple=False).squeeze(-1)
                nb_v = torch.ones_like(idx_v, dtype=torch.bool)
                kz_v, vz_v, sz_v, ds_v = self._update_mod_zscore(
                    st["mod_stats"]["vis"], k_unit[:, :, idx_v, :], v_f[:, :, idx_v, :], syn[:, :, idx_v, :], nb_v
                )
                k_z[:, :, idx_v] = kz_v
                v_z[:, :, idx_v] = vz_v
                syn_z[:, :, idx_v] = sz_v
                dsyn[:, :, idx_v, :] = ds_v
        else:
            k_z, v_z, syn_z, dsyn = self._update_mod_zscore(
                st["mod_stats"]["txt"], k_unit, v_f, syn, non_bos
            )

        syn_u = F.normalize(dsyn, dim=-1, eps=1e-6).half()
        syn_i8 = torch.round(syn_u.float() * 127.0).clamp(-127, 127).to(torch.int8)

        raw_head = k_z + v_z + self.tcfg.door2_holo_weight * syn_z
        w_ph = float(self.tcfg.door2_per_head_weight)
        base_head = (1.0 - w_ph) * raw_head.mean(dim=1, keepdim=True) + w_ph * raw_head

        if self.tcfg.door2_imp_weight > 0.0 and imp_evict is not None:
            log_imp = torch.log1p(imp_evict.float().clamp(min=0.0))
            if st["imp_mean"] is None:
                st["imp_mean"] = log_imp.mean(dim=-1, keepdim=True).detach()
                st["imp_var"] = log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4).detach()
            elif log_imp.shape[2] >= 16:
                st["imp_mean"] = (0.9 * st["imp_mean"] + 0.1 * log_imp.mean(dim=-1, keepdim=True)).detach()
                st["imp_var"] = (0.9 * st["imp_var"] + 0.1 * log_imp.var(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-4)).detach()
            imp_z = (log_imp - st["imp_mean"]) / torch.sqrt(st["imp_var"] + 1e-5)
        else:
            imp_z = torch.zeros_like(k_z)

        pos_ev_mat = pos_evict.to(torch.int32).view(1, 1, n_ev).expand(b, n_kv, n_ev)
        frm_ev_mat = frm_evict.to(torch.int32).view(1, 1, n_ev).expand(b, n_kv, n_ev)
        yx_ev_mat = yx_evict.to(torch.int16).view(1, 1, n_ev, 2).expand(b, n_kv, n_ev, 2)
        mod_ev_mat = mod_evict.to(torch.int8).view(1, 1, n_ev).expand(b, n_kv, n_ev)

        if n_ev >= 64:
            st["c2_recall_k"] = None
            st["c2_recall_v"] = None
            st["c2_recall_pos"] = None
            st["c2_k_eff"] = None
            st["c2_v_eff"] = None
            st["c2_pos_eff"] = None

        exact_cap = int(self.tcfg.c2_exact_cap)
        cur_n = 0 if st["c2_k"] is None else int(st["c2_k"].shape[2])

        # Phase A: Exact No-Eviction Mode (<= c2_exact_cap)
        if st.get("c2_exact_mode", True) and (cur_n + n_ev <= exact_cap):
            raw_p_full = base_head + self.tcfg.door2_imp_weight * imp_z
            if self.tcfg.door2_spatial_pool_2d:
                raw_p_full = self._spatial_2d_pool_within_chunk(raw_p_full, frm_evict, yx_evict, mod_evict)
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k)
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_p_full, st["holo_raw_tail"], self.tcfg.c2_span_k)

            kv_u8 = torch.cat([ku_i8, syn_i8], dim=-1).detach().cpu()
            ku_cpu, syn_cpu = kv_u8[..., :d], kv_u8[..., d:]
            if st["c2_k"] is None:
                st["c2_k"] = k_evict.detach()
                st["c2_v"] = v_evict.detach()
                st["c2_sc"] = sc_p.detach()
                st["c2_sc_m"] = sc_m.detach()
                st["c2_pos"] = pos_ev_mat.detach()
                st["c2_frm"] = frm_ev_mat.detach()
                st["c2_yx"] = yx_ev_mat.detach()
                st["c2_mod"] = mod_ev_mat.detach()
                st["c2_ku_chunks"] = [ku_cpu]
                st["c2_syn_chunks"] = [syn_cpu]
            else:
                st["c2_k"] = torch.cat([st["c2_k"], k_evict], dim=2).detach()
                st["c2_v"] = torch.cat([st["c2_v"], v_evict], dim=2).detach()
                st["c2_sc"] = torch.cat([st["c2_sc"], sc_p], dim=2).detach()
                st["c2_sc_m"] = torch.cat([st["c2_sc_m"], sc_m], dim=2).detach()
                st["c2_pos"] = torch.cat([st["c2_pos"], pos_ev_mat], dim=2).detach()
                st["c2_frm"] = torch.cat([st["c2_frm"], frm_ev_mat], dim=2).detach()
                st["c2_yx"] = torch.cat([st["c2_yx"], yx_ev_mat], dim=2).detach()
                st["c2_mod"] = torch.cat([st["c2_mod"], mod_ev_mat], dim=2).detach()
                st["c2_ku_chunks"] = st["c2_ku_chunks"] + [ku_cpu]
                st["c2_syn_chunks"] = st["c2_syn_chunks"] + [syn_cpu]
            return

        if self.tcfg.enable_c3_archive and st["c3_archive"] is None:
            st["c3_archive"] = SpatioTemporalC3Archive(
                self.num_kv_heads,
                d,
                involution_mode=self.tcfg.c3_involution_mode,
                int4_k_group_size=self.tcfg.c3_int4_k_group_size,
                int4_v_group_size=self.tcfg.c3_int4_v_group_size,
            )

        # Transition Phase A -> Phase B (O(1) Dual-Vacuum SSB + SpatioTemporal C3)
        if st.get("c2_exact_mode", True):
            raw_p_full = base_head + self.tcfg.door2_imp_weight * imp_z
            if self.tcfg.door2_spatial_pool_2d:
                raw_p_full = self._spatial_2d_pool_within_chunk(raw_p_full, frm_evict, yx_evict, mod_evict)
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k)
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_p_full, st["holo_raw_tail"], self.tcfg.c2_span_k)

            all_k = torch.cat([st["c2_k"], k_evict], dim=2) if st["c2_k"] is not None else k_evict
            all_v = torch.cat([st["c2_v"], v_evict], dim=2) if st["c2_v"] is not None else v_evict
            all_scp = torch.cat([st["c2_sc"], sc_p], dim=2) if st["c2_sc"] is not None else sc_p
            all_scm = torch.cat([st["c2_sc_m"], sc_m], dim=2) if st["c2_sc_m"] is not None else sc_m
            all_pos = torch.cat([st["c2_pos"], pos_ev_mat], dim=2) if st["c2_pos"] is not None else pos_ev_mat
            all_frm = torch.cat([st["c2_frm"], frm_ev_mat], dim=2) if st["c2_frm"] is not None else frm_ev_mat
            all_yx = torch.cat([st["c2_yx"], yx_ev_mat], dim=2) if st["c2_yx"] is not None else yx_ev_mat
            all_mod = torch.cat([st["c2_mod"], mod_ev_mat], dim=2) if st["c2_mod"] is not None else mod_ev_mat

            ku_chunks = st.get("c2_ku_chunks") or []
            syn_chunks = st.get("c2_syn_chunks") or []
            all_ku = torch.cat(ku_chunks + [ku_i8.detach().cpu()], dim=2)
            all_syn = torch.cat(syn_chunks + [syn_i8.detach().cpu()], dim=2)

            for rk in ("c2_k", "c2_v", "c2_sc", "c2_sc_m", "c2_pos", "c2_frm", "c2_yx", "c2_mod", "c2_ku_chunks", "c2_syn_chunks"):
                st[rk] = None

            strat_ratio = float(self.tcfg.door2_stratified_ratio)
            s_skel = max(1, int(round(self.tcfg.c2_slots * strat_ratio))) if strat_ratio > 0.0 else 0
            rem_cap = max(2, self.tcfg.c2_slots - s_skel)
            s_vis = max(1, int(round(rem_cap * float(self.tcfg.door2_ssb_vis_ratio))))
            s_holo = max(1, rem_cap - s_vis)

            if s_skel > 0:
                vac_skel, _ = self._update_stratified_skeleton_st(
                    None, all_k, all_v, all_scp, all_ku.to(k_evict.device), all_syn.to(k_evict.device),
                    all_pos, all_frm, all_yx, all_mod, s_skel=s_skel
                )
                in_skel = (all_pos.unsqueeze(-1) == vac_skel["pos"].unsqueeze(-2)).any(dim=-1)
                all_scp = all_scp.masked_fill(in_skel, -1e9)
                all_scm = all_scm.masked_fill(in_skel, -1e9)
            else:
                vac_skel = None

            _, sort_p = torch.sort(all_scp, dim=2, descending=True)
            vis_idx = sort_p[:, :, :s_vis]
            rem_idx = sort_p[:, :, s_vis:]

            idx_vd = vis_idx.unsqueeze(-1).expand(-1, -1, -1, d)
            idx_v2 = vis_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
            idx_vd_cpu = vis_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, d)
            idx_vh_cpu = vis_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, all_syn.shape[-1])
            vac_vis = {
                "k": torch.gather(all_k, 2, idx_vd).detach(),
                "v": torch.gather(all_v, 2, idx_vd).detach(),
                "sc": torch.gather(all_scp, 2, vis_idx).detach(),
                "ku_i8": torch.gather(all_ku, 2, idx_vd_cpu).to(device=k_evict.device).detach(),
                "syn_i8": torch.gather(all_syn, 2, idx_vh_cpu).to(device=k_evict.device).detach(),
                "pos": torch.gather(all_pos, 2, vis_idx).detach(),
                "frm": torch.gather(all_frm, 2, vis_idx).detach(),
                "yx": torch.gather(all_yx, 2, idx_v2).detach(),
                "mod": torch.gather(all_mod, 2, vis_idx).detach(),
            }

            if rem_idx.shape[2] > 0:
                rem_scm = torch.gather(all_scm, 2, rem_idx)
                _, sort_m = torch.sort(rem_scm, dim=2, descending=True)
                valid_rem = torch.gather(all_scm, 2, torch.gather(rem_idx, 2, sort_m)) > -1e8
                max_valid_rem = int(valid_rem.float().sum(dim=-1).min().item())
                keep_m = min(s_holo, sort_m.shape[2], max_valid_rem)
                holo_idx = torch.gather(rem_idx, 2, sort_m[:, :, :keep_m])
                idx_hd = holo_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                idx_h2 = holo_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
                idx_hd_cpu = holo_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, d)
                idx_hh_cpu = holo_idx.cpu().unsqueeze(-1).expand(-1, -1, -1, all_syn.shape[-1])
                vac_holo = {
                    "k": torch.gather(all_k, 2, idx_hd).detach(),
                    "v": torch.gather(all_v, 2, idx_hd).detach(),
                    "sc": torch.gather(all_scm, 2, holo_idx).detach(),
                    "ku_i8": torch.gather(all_ku, 2, idx_hd_cpu).to(device=k_evict.device).detach(),
                    "syn_i8": torch.gather(all_syn, 2, idx_hh_cpu).to(device=k_evict.device).detach(),
                    "pos": torch.gather(all_pos, 2, holo_idx).detach(),
                    "frm": torch.gather(all_frm, 2, holo_idx).detach(),
                    "yx": torch.gather(all_yx, 2, idx_h2).detach(),
                    "mod": torch.gather(all_mod, 2, holo_idx).detach(),
                }
                if sort_m.shape[2] > keep_m and st["c3_archive"] is not None:
                    cold_raw = torch.gather(rem_idx, 2, sort_m[:, :, keep_m:])
                    cold_scm = torch.gather(all_scm, 2, cold_raw)
                    is_cold = cold_scm > -1e8
                    max_cold = int(is_cold.sum(dim=-1).max().item())
                    if max_cold > 0:
                        _, c_ord = torch.sort(is_cold.to(torch.int8), dim=2, descending=True)
                        cold_idx = torch.gather(cold_raw, 2, c_ord[:, :, :max_cold])
                        cold_mask = torch.gather(is_cold, 2, c_ord[:, :, :max_cold])
                        idx_cd = cold_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        idx_c2 = cold_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
                        st["c3_archive"].append_evicted(
                            torch.gather(all_k, 2, idx_cd),
                            torch.gather(all_v, 2, idx_cd),
                            torch.gather(all_pos, 2, cold_idx).masked_fill(~cold_mask, -1),
                            torch.gather(all_frm, 2, cold_idx),
                            torch.gather(all_yx, 2, idx_c2),
                            torch.gather(all_mod, 2, cold_idx),
                        )
            else:
                vac_holo = None

            del all_k, all_v, all_scp, all_scm, all_ku, all_syn, all_pos, all_frm, all_yx, all_mod
            st["c2_exact_mode"] = False
        else:
            # Phase B: Steady-State Adaptive SSB Dual-Vacuum + Stratified Skeleton + Value-Protected Dedup + ST C3
            vac_vis = st["c2_vac_vis"]
            vac_holo = st["c2_vac_holo"]
            vac_skel = st.get("c2_vac_skel")

            raw_p = base_head
            if vac_vis is not None:
                v_ku = vac_vis["ku_i8"].half() * (1.0 / 127.0)
                sim_p = torch.matmul(ku_half, v_ku.transpose(-2, -1)).float().amax(dim=-1).mean(dim=1, keepdim=True)
                if st["redundancy_ema"] is None or n_ev >= 128:
                    sim_mean = float(sim_p.mean().item())
                    st["redundancy_ema"] = sim_mean if st["redundancy_ema"] is None else (0.9 * st["redundancy_ema"] + 0.1 * sim_mean)
                pen_p = F.relu(sim_p - self.tcfg.door2_strict_dedup_thresh) * self.tcfg.door2_strict_dedup_penalty
                if self.tcfg.door2_val_protect:
                    protect = 1.0 - 0.55 * torch.sigmoid(syn_z.mean(dim=1, keepdim=True) - 1.0)
                    pen_p = pen_p * protect
                raw_p = raw_p - pen_p
            raw_p_full = raw_p + self.tcfg.door2_imp_weight * imp_z
            if self.tcfg.door2_spatial_pool_2d:
                raw_p_full = self._spatial_2d_pool_within_chunk(raw_p_full, frm_evict, yx_evict, mod_evict)
            sc_p, st["raw_tail"] = self._causal_span_pool(raw_p_full, st["raw_tail"], self.tcfg.c2_span_k)

            max_sim_m = torch.zeros(b, 1, n_ev, device=kp_evict.device, dtype=torch.float32)
            if vac_holo is not None:
                h_ku = vac_holo["ku_i8"].half() * (1.0 / 127.0)
                h_syn = vac_holo["syn_i8"].half() * (1.0 / 127.0)
                sim_mk = torch.matmul(ku_half, h_ku.transpose(-2, -1)).float()
                sim_ms = torch.matmul(syn_u, h_syn.transpose(-2, -1)).float()
                sim_prev = (0.5 * sim_mk + 0.5 * sim_ms).amax(dim=-1).mean(dim=1, keepdim=True)
                max_sim_m = torch.maximum(max_sim_m, sim_prev)
            if n_ev > 1:
                tril = torch.ones((n_ev, n_ev), device=kp_evict.device, dtype=torch.bool).tril(diagonal=-1).view(1, 1, n_ev, n_ev)
                ss = (0.5 * torch.matmul(ku_half, ku_half.transpose(-2, -1)).float() + 0.5 * torch.matmul(syn_u, syn_u.transpose(-2, -1)).float()).masked_fill(~tril, -1e4)
                max_sim_m = torch.maximum(max_sim_m, ss.amax(dim=-1).mean(dim=1, keepdim=True))
            dup_pen_m = F.relu(max_sim_m - self.tcfg.door2_holo_dedup_thresh) * self.tcfg.door2_holo_dedup_penalty
            raw_m = base_head - dup_pen_m
            raw_m_full = raw_m + self.tcfg.door2_imp_weight * imp_z
            if self.tcfg.door2_spatial_pool_2d:
                raw_m_full = self._spatial_2d_pool_within_chunk(raw_m_full, frm_evict, yx_evict, mod_evict)
            sc_m, st["holo_raw_tail"] = self._causal_span_pool(raw_m_full, st["holo_raw_tail"], self.tcfg.c2_span_k)

            strat_ratio = float(self.tcfg.door2_stratified_ratio)
            s_skel = max(1, int(round(self.tcfg.c2_slots * strat_ratio))) if strat_ratio > 0.0 else 0
            rem_cap = max(2, self.tcfg.c2_slots - s_skel)

            if self.tcfg.door2_adaptive_ssb and st["redundancy_ema"] is not None:
                t_adapt = max(0.0, min(1.0, (st["redundancy_ema"] - 0.60) / 0.25))
                vis_ratio = 0.40 + 0.20 * t_adapt
            else:
                vis_ratio = float(self.tcfg.door2_ssb_vis_ratio)
            s_vis = max(1, int(round(rem_cap * vis_ratio)))
            s_holo = max(1, rem_cap - s_vis)

            ev_skel = None
            if s_skel > 0:
                vac_skel, ev_skel = self._update_stratified_skeleton_st(
                    vac_skel, k_evict, v_evict, sc_p, ku_i8, syn_i8, pos_ev_mat, frm_ev_mat, yx_ev_mat, mod_ev_mat, s_skel=s_skel
                )
                in_skel = (pos_ev_mat.unsqueeze(-1) == vac_skel["pos"].unsqueeze(-2)).any(dim=-1)
                sc_p_for_vis = sc_p.masked_fill(in_skel, -1e9)
            else:
                vac_skel = None
                sc_p_for_vis = sc_p

            prev_vis_n = 0 if vac_vis is None else int(vac_vis["k"].shape[2])
            max_val_vis = int((sc_p_for_vis > -1e8).float().sum(dim=-1).min().item())
            eff_s_vis = min(s_vis, prev_vis_n + max_val_vis)
            vac_vis, ev_vis = self._merge_ssb_vacuum_st(
                vac_vis, k_evict, v_evict, sc_p_for_vis, ku_i8, syn_i8, pos_ev_mat, frm_ev_mat, yx_ev_mat, mod_ev_mat, eff_s_vis
            )

            in_vis = (pos_ev_mat.unsqueeze(-1) == vac_vis["pos"].unsqueeze(-2)).any(dim=-1)
            excl_holo = in_vis | in_skel if s_skel > 0 else in_vis
            sc_m_disj = sc_m.masked_fill(excl_holo, -1e9)
            prev_holo_n = 0 if vac_holo is None else int(vac_holo["k"].shape[2])
            max_val_holo = int((sc_m_disj > -1e8).float().sum(dim=-1).min().item())
            eff_s_holo = min(s_holo, prev_holo_n + max_val_holo)
            vac_holo, ev_holo = self._merge_ssb_vacuum_st(
                vac_holo, k_evict, v_evict, sc_m_disj, ku_i8, syn_i8, pos_ev_mat, frm_ev_mat, yx_ev_mat, mod_ev_mat, eff_s_holo
            )

            if st["c3_archive"] is not None:
                ev_ks, ev_vs, ev_ps, ev_fs, ev_ys, ev_ms = [], [], [], [], [], []
                if ev_skel is not None:
                    is_sk = ev_skel["valid"]
                    max_sk = int(is_sk.sum(dim=-1).max().item())
                    if max_sk > 0:
                        _, p_idx = torch.sort(is_sk.to(torch.int8), dim=2, descending=True)
                        p_idx = p_idx[:, :, :max_sk]
                        p_idx_d = p_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        p_idx_2 = p_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
                        m_sk = torch.gather(is_sk, 2, p_idx)
                        ev_ks.append(torch.gather(ev_skel["k"], 2, p_idx_d))
                        ev_vs.append(torch.gather(ev_skel["v"], 2, p_idx_d))
                        ev_ps.append(torch.gather(ev_skel["pos"], 2, p_idx).masked_fill(~m_sk, -1))
                        ev_fs.append(torch.gather(ev_skel["frm"], 2, p_idx))
                        ev_ys.append(torch.gather(ev_skel["yx"], 2, p_idx_2))
                        ev_ms.append(torch.gather(ev_skel["mod"], 2, p_idx))
                if ev_vis is not None:
                    is_old = ev_vis["from_old"]
                    max_old = int(is_old.sum(dim=-1).max().item())
                    if max_old > 0:
                        _, p_idx = torch.sort(is_old.to(torch.int8), dim=2, descending=True)
                        p_idx = p_idx[:, :, :max_old]
                        p_idx_d = p_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        p_idx_2 = p_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
                        m_old = torch.gather(is_old, 2, p_idx)
                        ev_ks.append(torch.gather(ev_vis["k"], 2, p_idx_d))
                        ev_vs.append(torch.gather(ev_vis["v"], 2, p_idx_d))
                        ev_ps.append(torch.gather(ev_vis["pos"], 2, p_idx).masked_fill(~m_old, -1))
                        ev_fs.append(torch.gather(ev_vis["frm"], 2, p_idx))
                        ev_ys.append(torch.gather(ev_vis["yx"], 2, p_idx_2))
                        ev_ms.append(torch.gather(ev_vis["mod"], 2, p_idx))
                if ev_holo is not None:
                    is_val = ev_holo["sc"] > -1e8
                    max_val = int(is_val.sum(dim=-1).max().item())
                    if max_val > 0:
                        _, p_idx = torch.sort(is_val.to(torch.int8), dim=2, descending=True)
                        p_idx = p_idx[:, :, :max_val]
                        p_idx_d = p_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                        p_idx_2 = p_idx.unsqueeze(-1).expand(-1, -1, -1, 2)
                        m_val = torch.gather(is_val, 2, p_idx)
                        ev_ks.append(torch.gather(ev_holo["k"], 2, p_idx_d))
                        ev_vs.append(torch.gather(ev_holo["v"], 2, p_idx_d))
                        ev_ps.append(torch.gather(ev_holo["pos"], 2, p_idx).masked_fill(~m_val, -1))
                        ev_fs.append(torch.gather(ev_holo["frm"], 2, p_idx))
                        ev_ys.append(torch.gather(ev_holo["yx"], 2, p_idx_2))
                        ev_ms.append(torch.gather(ev_holo["mod"], 2, p_idx))
                if ev_ks:
                    st["c3_archive"].append_evicted(
                        torch.cat(ev_ks, dim=2) if len(ev_ks) > 1 else ev_ks[0],
                        torch.cat(ev_vs, dim=2) if len(ev_vs) > 1 else ev_vs[0],
                        torch.cat(ev_ps, dim=2) if len(ev_ps) > 1 else ev_ps[0],
                        torch.cat(ev_fs, dim=2) if len(ev_fs) > 1 else ev_fs[0],
                        torch.cat(ev_ys, dim=2) if len(ev_ys) > 1 else ev_ys[0],
                        torch.cat(ev_ms, dim=2) if len(ev_ms) > 1 else ev_ms[0],
                    )

        prev_top_pos = st["c2_pos"][:, :, :1].clone() if (st.get("c2_pos") is not None and st["c2_pos"].shape[2] >= 1) else None
        sectors = [vac_vis]
        if vac_holo is not None:
            sectors.append(vac_holo)
        if vac_skel is not None:
            sectors.append(vac_skel)
        if len(sectors) == 1:
            for kk in ("k", "v", "sc", "ku_i8", "syn_i8", "pos", "frm", "yx", "mod"):
                st[f"c2_{kk}"] = sectors[0][kk]
        else:
            lens = [sec["k"].shape[2] for sec in sectors]
            for kk in ("k", "v", "sc", "ku_i8", "syn_i8", "pos", "frm", "yx", "mod"):
                cat_t = torch.cat([sec[kk] for sec in sectors], dim=2)
                st[f"c2_{kk}"] = cat_t
                off = 0
                for sec, ln in zip(sectors, lens):
                    sec[kk] = cat_t[:, :, off : off + ln]
                    off += ln

        st["c2_vac_vis"] = vac_vis
        st["c2_vac_holo"] = vac_holo
        st["c2_vac_skel"] = vac_skel
        if st.get("c2_recall_k") is not None and st.get("c2_k") is not None:
            st["c2_k_eff"] = torch.cat([st["c2_k"], st["c2_recall_k"]], dim=2)
            st["c2_v_eff"] = torch.cat([st["c2_v"], st["c2_recall_v"]], dim=2)
            st["c2_pos_eff"] = torch.cat([st["c2_pos"], st["c2_recall_pos"]], dim=2)
        new_top_pos = st["c2_pos"][:, :, :1] if (st.get("c2_pos") is not None and st["c2_pos"].shape[2] >= 1) else None
        if prev_top_pos is None or new_top_pos is None or (not torch.equal(prev_top_pos, new_top_pos)):
            st["c2_anchor_dirty"] = True

    def _door3_readout(
        self,
        q: torch.Tensor,
        attn_loc: torch.Tensor,
        lse_loc: torch.Tensor,
        st: Dict[str, Any],
        pos_cur: torch.Tensor,
        return_unit_mass: bool = False,
        query_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        c2_eff = st.get("c2_k_eff")
        c2_base = st.get("c2_k")
        rk = st.get("c2_recall_k")
        c2_k = c2_eff if c2_eff is not None else c2_base
        if c2_k is None and rk is None:
            z = torch.zeros(q.shape[0], q.shape[2], self.num_heads * self.head_dim, device=q.device, dtype=q.dtype)
            return z, None

        b, _, t, d = q.shape
        q_gqa = q.reshape(b, self.num_kv_heads, self.n_rep * t, d)
        q_lim = (pos_cur.to(torch.int32) - self.tcfg.window_size).view(1, 1, t, 1) if t > 1 else None
        scale_c2 = 1.0 / math.sqrt(d)

        def _attn_segment(sk: torch.Tensor, sv: torch.Tensor, sp: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sc = torch.matmul(q_gqa, sk.transpose(-2, -1)).float().reshape(b, self.num_heads, t, -1) * scale_c2
            if q_lim is not None and sp is not None:
                cp = (
                    sp
                    if self.n_rep == 1
                    else sp[:, :, None, :].expand(b, self.num_kv_heads, self.n_rep, -1).reshape(b, self.num_heads, -1)
                ).unsqueeze(2)
                sc = sc.masked_fill(cp > q_lim, -1e9)
            lse_s = torch.logsumexp(sc, dim=-1, keepdim=True)
            w_s = F.softmax(sc, dim=-1).to(sv.dtype)
            o_s = torch.matmul(w_s.reshape(b, self.num_kv_heads, self.n_rep * t, -1), sv).reshape(b, self.num_heads, t, d)
            return o_s, lse_s, w_s

        unit_mass: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if c2_eff is None and rk is not None and c2_base is not None:
            o_1, lse_1, _ = _attn_segment(c2_base, st["c2_v"], st.get("c2_pos"))
            o_2, lse_2, _ = _attn_segment(rk, st["c2_recall_v"], st.get("c2_recall_pos"))
            m_12 = torch.maximum(lse_1, lse_2)
            lse_c2 = m_12 + torch.log(torch.exp(lse_1 - m_12) + torch.exp(lse_2 - m_12))
            alpha_2 = torch.sigmoid(lse_2 - lse_1)
            attn_c2_f = o_1.float() + alpha_2 * (o_2.float() - o_1.float())
        else:
            if c2_eff is not None:
                c2_v = st["c2_v_eff"]
                c2_pos = st.get("c2_pos_eff")
            elif c2_base is not None:
                c2_v = st["c2_v"]
                c2_pos = st.get("c2_pos")
            else:
                c2_k = rk
                c2_v = st["c2_recall_v"]
                c2_pos = st.get("c2_recall_pos")
            attn_c2, lse_c2, w_c2 = _attn_segment(c2_k, c2_v, c2_pos)
            attn_c2_f = attn_c2.float()
            if return_unit_mass and c2_pos is not None and st.get("c2_frm") is not None and c2_pos.shape[2] == st["c2_frm"].shape[2]:
                w_f = w_c2.float()
                if query_valid_mask is not None and int(query_valid_mask.numel()) == t:
                    vm = query_valid_mask.to(device=w_f.device, dtype=torch.bool).view(1, 1, t, 1)
                    w_f = w_f * vm.float()
                w_hk = w_f.reshape(b, self.num_kv_heads, self.n_rep, t, -1).mean(dim=2).sum(dim=2)[0]
                u_c2 = SpatioTemporalC3Archive._compute_unit_ids(c2_pos[0], st["c2_frm"][0])
                val_m = c2_pos[0] >= max(1, int(self.tcfg.sink_size))
                if val_m.any():
                    u_val = u_c2[val_m]
                    w_val = w_hk[val_m]
                    uniq_u = torch.unique(u_val, sorted=True)
                    u_idx = torch.searchsorted(uniq_u, u_val)
                    mass_u = torch.zeros((uniq_u.numel(),), device=w_f.device, dtype=torch.float32)
                    mass_u.scatter_add_(0, u_idx, w_val)
                    unit_mass = (uniq_u.cpu(), mass_u.cpu())

        delta_d3 = torch.sigmoid(lse_c2 - lse_loc.float()) * (attn_c2_f - attn_loc.float())
        out_d3 = delta_d3.transpose(1, 2).contiguous().view(b, t, self.num_heads * d).to(q.dtype)
        return out_d3, unit_mass

    @torch.no_grad()
    def _layer_forward_three_door(
        self,
        layer_idx: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_cur: torch.Tensor,
        frm_cur: torch.Tensor,
        yx_cur: torch.Tensor,
        mod_cur: torch.Tensor,
        st: Dict[str, Any],
        trigger_c3_recall: bool = False,
        query_valid_mask: Optional[torch.Tensor] = None,
        pass1_probe: bool = False,
        global_unit_prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        routing_collect: Optional[Dict[str, Any]] = None,
        routing_overrides: Optional[Dict[str, Any]] = None,
        branch_readonly_c2: bool = False,
    ) -> torch.Tensor:
        layer = self.model.model.language_model.layers[layer_idx]
        attn = layer.self_attn
        b, t, h = x.shape
        win = self.tcfg.window_size
        sink_n = self.tcfg.sink_size

        normed = layer.input_layernorm(x)
        hidden_shape = (b, t, -1, self.head_dim)
        q_pre = attn.q_norm(attn.q_proj(normed).view(hidden_shape)).transpose(1, 2)
        k_pre = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

        # Persistent BOS sinks (pos < sink_size) pinned in Visible Sector P (read-only in branch views)
        if (not branch_readonly_c2) and sink_n > 0 and (st["pos_sink"] is None or st["pos_sink"].shape[0] < sink_n):
            cur_s_mask = pos_cur < sink_n
            if cur_s_mask.any():
                ks_new = k[:, :, cur_s_mask, :].detach()
                vs_new = v[:, :, cur_s_mask, :].detach()
                ps_new = pos_cur[cur_s_mask].detach()
                if st["k_sink"] is None:
                    st["k_sink"], st["v_sink"], st["pos_sink"] = ks_new, vs_new, ps_new
                else:
                    st["k_sink"] = torch.cat([st["k_sink"], ks_new], dim=2)[:, :, :sink_n, :]
                    st["v_sink"] = torch.cat([st["v_sink"], vs_new], dim=2)[:, :, :sink_n, :]
                    st["pos_sink"] = torch.cat([st["pos_sink"], ps_new], dim=0)[:sink_n]

        use_imp = (self.tcfg.door2_imp_weight > 0.0) and (not branch_readonly_c2)
        if branch_readonly_c2:
            ks_parts: List[torch.Tensor] = []
            vs_parts: List[torch.Tensor] = []
            ps_parts: List[torch.Tensor] = []
            if st["k_win"] is not None and st["k_win"].numel() > 0:
                ks_parts.append(st["k_win"])
                vs_parts.append(st["v_win"])
                ps_parts.append(st["pos_win"])
            if st.get("branch_k") is not None and st["branch_k"].numel() > 0:
                ks_parts.append(st["branch_k"])
                vs_parts.append(st["branch_v"])
                ps_parts.append(st["branch_pos"])
            ks_parts.append(k)
            vs_parts.append(v)
            ps_parts.append(pos_cur)
            k_att = torch.cat(ks_parts, dim=2) if len(ks_parts) > 1 else k
            v_att = torch.cat(vs_parts, dim=2) if len(vs_parts) > 1 else v
            pos_att = torch.cat(ps_parts, dim=0) if len(ps_parts) > 1 else pos_cur
            s_loc_off = 0
        else:
            if st["k_win"] is not None and st["k_win"].numel() > 0:
                k_buf = torch.cat([st["k_win"], k], dim=2)
                kp_buf = torch.cat([st["kp_win"], k_pre], dim=2)
                v_buf = torch.cat([st["v_win"], v], dim=2)
                pos_buf = torch.cat([st["pos_win"], pos_cur], dim=0)
                frm_buf = torch.cat([st["frm_win"], frm_cur], dim=0)
                yx_buf = torch.cat([st["yx_win"], yx_cur], dim=0)
                mod_buf = torch.cat([st["mod_win"], mod_cur], dim=0)
                if use_imp:
                    imp_cur = torch.zeros(b, self.num_kv_heads, t, device=x.device, dtype=torch.float32)
                    imp_buf = torch.cat([st["imp_win"], imp_cur], dim=2)
                else:
                    imp_buf = None
            else:
                k_buf, kp_buf, v_buf = k, k_pre, v
                pos_buf, frm_buf, yx_buf, mod_buf = pos_cur, frm_cur, yx_cur, mod_cur
                imp_buf = torch.zeros(b, self.num_kv_heads, k_buf.shape[2], device=x.device, dtype=torch.float32) if use_imp else None

            t_buf = int(k_buf.shape[2])
            s_loc_off = max(0, t_buf - win - t + 1) if t_buf > win else 0
            k_att = k_buf[:, :, s_loc_off:, :]
            v_att = v_buf[:, :, s_loc_off:, :]
            pos_att = pos_buf[s_loc_off:]

        n_miss = 0
        if sink_n > 0 and st["pos_sink"] is not None:
            miss_mask = st["pos_sink"] < pos_att[0]
            if miss_mask.any():
                n_miss = int(miss_mask.sum().item())
                k_att = torch.cat([st["k_sink"][:, :, miss_mask, :], k_att], dim=2)
                v_att = torch.cat([st["v_sink"][:, :, miss_mask, :], v_att], dim=2)
                pos_att = torch.cat([st["pos_sink"][miss_mask], pos_att], dim=0)

        t_kv = int(k_att.shape[2])
        scale = 1.0 / math.sqrt(self.head_dim)
        q_gqa = q.reshape(b, self.num_kv_heads, self.n_rep * t, self.head_dim)
        s_loc = (
            torch.matmul(q_gqa, k_att.transpose(-2, -1)).float().reshape(b, self.num_heads, t, t_kv)
            * scale
        )
        if t > 1:
            q_idx = pos_cur.unsqueeze(1)
            k_idx = pos_att.unsqueeze(0)
            if sink_n > 0:
                local_mask = (k_idx <= q_idx) & ((q_idx - k_idx < win) | (k_idx < sink_n))
            else:
                local_mask = (k_idx <= q_idx) & (q_idx - k_idx < win)
            s_loc = s_loc.masked_fill(~local_mask.unsqueeze(0).unsqueeze(0), -1e9)

        lse_loc = torch.logsumexp(s_loc, dim=-1, keepdim=True)
        w_loc = F.softmax(s_loc, dim=-1).to(v_att.dtype)
        attn_loc = torch.matmul(
            w_loc.reshape(b, self.num_kv_heads, self.n_rep * t, t_kv), v_att
        ).reshape(b, self.num_heads, t, self.head_dim)

        if branch_readonly_c2:
            if st.get("branch_k") is not None:
                st["branch_k"] = torch.cat([st["branch_k"], k.detach()], dim=2)
                st["branch_v"] = torch.cat([st["branch_v"], v.detach()], dim=2)
                st["branch_kp"] = torch.cat([st["branch_kp"], k_pre.detach()], dim=2)
                st["branch_pos"] = torch.cat([st["branch_pos"], pos_cur.detach()], dim=0)
            else:
                st["branch_k"] = k.detach()
                st["branch_v"] = v.detach()
                st["branch_kp"] = k_pre.detach()
                st["branch_pos"] = pos_cur.detach()
        else:
            # Door 2 eviction strictly BEFORE current-chunk importance accumulation
            n_ev = max(0, t_buf - win)
            if n_ev > 0:
                self._door2_evict_v2_st_elastic(
                    layer_idx,
                    k_buf[:, :, :n_ev, :],
                    kp_buf[:, :, :n_ev, :],
                    v_buf[:, :, :n_ev, :],
                    pos_buf[:n_ev],
                    frm_buf[:n_ev],
                    yx_buf[:n_ev],
                    mod_buf[:n_ev],
                    st,
                    imp_evict=imp_buf[:, :, :n_ev] if imp_buf is not None else None,
                )
                st["k_win"] = k_buf[:, :, n_ev:, :].detach()
                st["kp_win"] = kp_buf[:, :, n_ev:, :].detach()
                st["v_win"] = v_buf[:, :, n_ev:, :].detach()
                st["pos_win"] = pos_buf[n_ev:].detach()
                st["frm_win"] = frm_buf[n_ev:].detach()
                st["yx_win"] = yx_buf[n_ev:].detach()
                st["mod_win"] = mod_buf[n_ev:].detach()
                imp_rem = imp_buf[:, :, n_ev:].detach() if imp_buf is not None else None
            else:
                st["k_win"] = k_buf.detach()
                st["kp_win"] = kp_buf.detach()
                st["v_win"] = v_buf.detach()
                st["pos_win"] = pos_buf.detach()
                st["frm_win"] = frm_buf.detach()
                st["yx_win"] = yx_buf.detach()
                st["mod_win"] = mod_buf.detach()
                imp_rem = imp_buf.detach() if imp_buf is not None else None

            if use_imp and imp_rem is not None:
                w_recv = (
                    w_loc.float()
                    .reshape(b, self.num_kv_heads, self.n_rep, t, t_kv)
                    .mean(dim=2)
                    .sum(dim=2)
                )
                if n_miss > 0:
                    w_recv = w_recv[:, :, n_miss:]
                rem_skip = n_ev - s_loc_off
                imp_rem = imp_rem + w_recv[:, :, rem_skip:]
            st["imp_win"] = imp_rem.detach() if imp_rem is not None else None

        # Pass 1 Semantic Routing Probe OR Pass 2 Unified/Legacy C3 Recall
        if (
            pass1_probe
            and self.tcfg.enable_c3_archive
            and st.get("c3_archive") is not None
            and st["c3_archive"].total_tokens > 0
            and layer_idx in self.tcfg.c3_probe_layers
            and routing_collect is not None
        ):
            ov = routing_overrides or {}
            t_c3 = time.perf_counter()
            p1_diag: Dict[str, Any] = {}
            u_p, s_p = st["c3_archive"].score_unit_evidence(
                q,
                query_salience_mode=self.tcfg.c3_query_salience_mode,
                query_valid_mask=query_valid_mask,
                exclude_pos=st.get("c2_pos"),
                tile_size=self.tcfg.c3_tile_size,
                out_dtype=self.dtype,
                exclude_units=ov.get("exclude_units"),
                neg_vac_units=ov.get("neg_vac_units"),
                pos_vac_units=ov.get("pos_vac_units"),
                lambda_neg=float(ov.get("lambda_neg", 2.0)),
                tau_neg=float(ov.get("tau_neg", 0.70)),
                lambda_pos=float(ov.get("lambda_pos", 1.0)),
                tau_pos=float(ov.get("tau_pos", 0.70)),
                locked_units=ov.get("locked_units"),
                ortho_split=bool(ov.get("ortho_split", False)),
                ortho_tau_neg=float(ov.get("ortho_tau_neg", 0.0)),
                query_agg_mode=str(ov.get("query_agg_mode", "amax")),
                diag_out=p1_diag,
            )
            routing_collect["c3_p1_ms"] = routing_collect.get("c3_p1_ms", 0.0) + (time.perf_counter() - t_c3) * 1000.0
            if u_p is not None and s_p is not None:
                routing_collect.setdefault("c3_probes", []).append((u_p, s_p))
                routing_collect.setdefault("c3_probes_by_layer", []).append((int(layer_idx), u_p, s_p))
            if "top1_monopoly_ratio" in p1_diag:
                routing_collect.setdefault("monopoly_ratios", []).append(p1_diag["top1_monopoly_ratio"])
            if p1_diag.get("ortho_units"):
                routing_collect.setdefault("ortho_units_p1", []).extend(p1_diag["ortho_units"])
        elif (
            (not pass1_probe)
            and self.tcfg.enable_c3_archive
            and st.get("c3_archive") is not None
            and st["c3_archive"].total_tokens > 0
            and trigger_c3_recall
            and 1 < t <= self.tcfg.c3_recall_max_chunk
            and st.get("c2_k") is not None
        ):
            ov = routing_overrides or {}
            diag_layer: Dict[str, Any] = {}
            force_u = ov.get("force_units")
            t_c3 = time.perf_counter()
            if force_u:
                rk, rv, rp = st["c3_archive"].recall_by_units(
                    force_u,
                    top_k=int(ov.get("force_top_k", ov.get("top_k_override", self.tcfg.c3_recall_slots))),
                    exclude_pos=st.get("c2_pos"),
                    device=q.device,
                    out_dtype=self.dtype,
                    diag_out=diag_layer,
                )
            else:
                if layer_idx < 12:
                    w_prior = float(self.tcfg.c3_prior_weight_shallow)
                elif layer_idx < 26:
                    w_prior = float(self.tcfg.c3_prior_weight_mid)
                else:
                    w_prior = float(self.tcfg.c3_prior_weight_deep)
                rk, rv, rp = st["c3_archive"].recall_topk(
                    q,
                    top_k=int(ov.get("top_k_override", self.tcfg.c3_recall_slots)),
                    span_mode=self.tcfg.c3_span_mode,
                    query_salience_mode=self.tcfg.c3_query_salience_mode,
                    query_valid_mask=query_valid_mask,
                    exclude_pos=st.get("c2_pos"),
                    tile_size=self.tcfg.c3_tile_size,
                    out_dtype=self.dtype,
                    global_unit_prior=global_unit_prior,
                    prior_weight=w_prior,
                    unit_temp=self.tcfg.c3_unit_temp,
                    unit_z_floor=self.tcfg.c3_unit_z_floor,
                    shared_ratio=self.tcfg.c3_shared_ratio,
                    conf_gate_low=self.tcfg.c3_conf_gate_low,
                    conf_gate_high=self.tcfg.c3_conf_gate_high,
                    adaptive_budget=bool(ov.get("adaptive_budget", self.tcfg.c3_adaptive_budget)),
                    min_slots=int(ov.get("min_slots", self.tcfg.c3_min_slots)),
                    demand_z_thresh=self.tcfg.c3_demand_z_thresh,
                    demand_max_units=self.tcfg.c3_demand_max_units,
                    exclude_units=ov.get("exclude_units"),
                    neg_vac_units=ov.get("neg_vac_units"),
                    pos_vac_units=ov.get("pos_vac_units"),
                    lambda_neg=float(ov.get("lambda_neg", 2.0)),
                    tau_neg=float(ov.get("tau_neg", 0.70)),
                    lambda_pos=float(ov.get("lambda_pos", 1.0)),
                    tau_pos=float(ov.get("tau_pos", 0.70)),
                    locked_units=ov.get("locked_units"),
                    locked_budget_ratio=float(ov.get("locked_budget_ratio", 0.50)),
                    ortho_split=bool(ov.get("ortho_split", False)),
                    ortho_tau_neg=float(ov.get("ortho_tau_neg", 0.0)),
                    query_agg_mode=str(ov.get("query_agg_mode", "amax")),
                    diag_out=diag_layer,
                )
            if routing_collect is not None:
                routing_collect["c3_p2_ms"] = routing_collect.get("c3_p2_ms", 0.0) + (time.perf_counter() - t_c3) * 1000.0
                if diag_layer:
                    routing_collect.setdefault("layer_diags", []).append(diag_layer)
            st["c2_recall_k"], st["c2_recall_v"], st["c2_recall_pos"] = rk, rv, rp
            if (not branch_readonly_c2) and rk is not None:
                st["c2_k_eff"] = torch.cat([st["c2_k"], rk], dim=2)
                st["c2_v_eff"] = torch.cat([st["c2_v"], rv], dim=2)
                st["c2_pos_eff"] = torch.cat([st["c2_pos"], rp], dim=2)
            else:
                st["c2_k_eff"] = st["c2_v_eff"] = st["c2_pos_eff"] = None

        # Door 3 Online-Softmax Readout + o_proj (raw C2 unit_mass disabled to avoid sink/recency bias)
        want_mass = False
        d3_out, _ = self._door3_readout(
            q, attn_loc, lse_loc, st, pos_cur=pos_cur, return_unit_mass=want_mass, query_valid_mask=query_valid_mask
        )
        attn_flat = attn_loc.transpose(1, 2).contiguous().view(b, t, h)
        x = x + attn.o_proj((attn_flat.float() + d3_out.float()).to(self.dtype))

        # FFN (native BF16 SwiGLU or exact J-parity hyperbolic SwiGLU check)
        mlp_in = layer.post_attention_layernorm(x)
        if self.tcfg.verify_j_parity_swiglu:
            g_out = j_parity_hyperbolic_silu(layer.mlp.gate_proj(mlp_in))
            x = x + layer.mlp.down_proj(g_out * layer.mlp.up_proj(mlp_in))
        else:
            x = x + layer.mlp(mlp_in)
        return x

    @staticmethod
    def _fuse_pass1_unit_prior(routing_collect: Dict[str, Any]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Combine Double-Centered cross-layer C3 unit probes purely (free of uncentered C2 sink bias)."""
        probes = routing_collect.get("c3_probes", [])
        if not probes:
            return None

        u_parts = [u for u, _ in probes if u.numel() > 0]
        if not u_parts:
            return None
        uniq_all = torch.unique(torch.cat(u_parts), sorted=True)
        num_u = int(uniq_all.numel())

        sum_p = torch.zeros((num_u,), dtype=torch.float32)
        cnt_p = torch.zeros((num_u,), dtype=torch.float32)
        for u_p, s_p in probes:
            if u_p.numel() == 0:
                continue
            idx = torch.searchsorted(uniq_all, u_p)
            sum_p.scatter_add_(0, idx, s_p.float())
            cnt_p.scatter_add_(0, idx, torch.ones_like(s_p, dtype=torch.float32))
        m_c3 = cnt_p > 0
        if not m_c3.any():
            return None
        fused = torch.where(m_c3, sum_p / cnt_p.clamp(min=1.0), torch.zeros_like(sum_p))

        valid_m = m_c3 & (fused > -1e8)
        if int(valid_m.sum().item()) >= 4:
            fv = fused[valid_m]
            med = torch.median(fv)
            mad = torch.median((fv - med).abs()) * 1.4826
            sd = fv.std(unbiased=False) * 0.5
            denom = torch.maximum(mad, sd).clamp(min=0.25)
            fused = torch.where(valid_m, (fused - med) / denom, torch.full_like(fused, -1e9))
        return uniq_all, fused

    @torch.no_grad()
    def _run_query_chunk_with_routing(
        self,
        state: ThreeDoorVLMState,
        x_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_cur: torch.Tensor,
        frm_cur: torch.Tensor,
        yx_cur: torch.Tensor,
        mod_cur: torch.Tensor,
        q_valid: Optional[torch.Tensor],
        ds_full: Optional[List[torch.Tensor]] = None,
        vis_cursor: int = 0,
        vm_c_gpu: Optional[torch.Tensor] = None,
        n_vis_c: int = 0,
        routing_overrides: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Execute Pass-1 top-down consensus routing + Pass-2 recall over one query chunk."""
        has_c3 = any(
            st.get("c3_archive") is not None and st["c3_archive"].total_tokens > 0 for st in state.layer_states
        )
        ov = routing_overrides or {}
        force_u = ov.get("force_units")
        global_prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        routing_collect: Dict[str, Any] = {}
        t_p1_ms = 0.0

        pre_prior = ov.get("precomputed_global_prior")
        pre_p1_collect = ov.get("precomputed_p1_collect")
        if pre_prior is not None:
            global_prior = pre_prior
            if pre_p1_collect:
                t_p1_ms = float(pre_p1_collect.get("t_p1_ms", 0.0))
                routing_collect["c3_p1_ms"] = float(pre_p1_collect.get("c3_p1_ms", 0.0))
                routing_collect["monopoly_ratios"] = list(pre_p1_collect.get("monopoly_ratios", []))
                routing_collect["ortho_units_p1"] = list(pre_p1_collect.get("ortho_units_p1", []))
        elif self.tcfg.c3_two_pass_routing and has_c3 and not force_u:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            state_p1 = state.branch_view(keep_guard=False) if state.is_branch_view else state.shallow_copy(keep_guard=False)
            xp1, _ = self._door1_anomaly_quarantine(x_in)
            max_probe_l = max(self.tcfg.c3_probe_layers) if self.tcfg.c3_probe_layers else (self.num_layers - 1)
            for li in range(self.num_layers):
                xp1 = self._layer_forward_three_door(
                    li,
                    xp1,
                    cos,
                    sin,
                    pos_cur,
                    frm_cur,
                    yx_cur,
                    mod_cur,
                    state_p1.layer_states[li],
                    trigger_c3_recall=False,
                    query_valid_mask=q_valid,
                    pass1_probe=True,
                    routing_collect=routing_collect,
                    routing_overrides=routing_overrides,
                    branch_readonly_c2=state_p1.is_branch_view,
                )
                if ds_full is not None and li < len(ds_full) and n_vis_c > 0 and vm_c_gpu is not None:
                    ds_slice = ds_full[li][vis_cursor : vis_cursor + n_vis_c].to(device=self.device, dtype=xp1.dtype)
                    xp1 = xp1.clone()
                    xp1[0, vm_c_gpu, :] = xp1[0, vm_c_gpu, :] + ds_slice
                    xp1, _ = self._door1_anomaly_quarantine(xp1)
                if li >= max_probe_l:
                    break
            del state_p1, xp1
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            t_p1_ms = (time.perf_counter() - t0) * 1000.0
            global_prior = self._fuse_pass1_unit_prior(routing_collect)
            if ov.get("return_pass1_only", False):
                routing_collect["t_p1_ms"] = t_p1_ms
                routing_collect["global_prior"] = global_prior
                ov["_pass1_result"] = routing_collect
                return x_in

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        x, _ = self._door1_anomaly_quarantine(x_in)
        for li in range(self.num_layers):
            x = self._layer_forward_three_door(
                li,
                x,
                cos,
                sin,
                pos_cur,
                frm_cur,
                yx_cur,
                mod_cur,
                state.layer_states[li],
                trigger_c3_recall=True,
                query_valid_mask=q_valid,
                pass1_probe=False,
                global_unit_prior=global_prior,
                routing_collect=routing_collect,
                routing_overrides=routing_overrides,
                branch_readonly_c2=state.is_branch_view,
            )
            if ds_full is not None and li < len(ds_full) and n_vis_c > 0 and vm_c_gpu is not None:
                ds_slice = ds_full[li][vis_cursor : vis_cursor + n_vis_c].to(device=self.device, dtype=x.dtype)
                x = x.clone()
                x[0, vm_c_gpu, :] = x[0, vm_c_gpu, :] + ds_slice
                x, _ = self._door1_anomaly_quarantine(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        t_p2_ms = (time.perf_counter() - t1) * 1000.0

        diags = routing_collect.get("layer_diags", [])
        top3_u: List[int] = []
        top_vis_u: List[int] = []
        top_vis_z: List[float] = []
        top_vis_z_gap: float = 0.0
        if global_prior is not None and global_prior[0].numel() > 0:
            gu, gs = global_prior
            _, ti = torch.topk(gs, k=min(5, gs.numel()))
            top3_u = [int(gu[i].item()) for i in ti]
            vis_m = gu >= 0
            if vis_m.any():
                gu_v, gs_v = gu[vis_m], gs[vis_m]
                tv_vals, tvi = torch.topk(gs_v, k=min(5, gs_v.numel()))
                top_vis_u = [int(gu_v[i].item()) for i in tvi]
                top_vis_z = [round(float(v.item()), 3) for v in tv_vals]
                top_vis_z_gap = (
                    round(float(tv_vals[0].item() - tv_vals[1].item()), 3)
                    if tv_vals.numel() >= 2
                    else (round(float(tv_vals[0].item()), 3) if tv_vals.numel() == 1 else 0.0)
                )
        elif diags:
            top3_u = diags[len(diags) // 2].get("top3_units", [])
            top_vis_u = [int(u) for u in top3_u if int(u) >= 0]

        c3_p1_ms = float(routing_collect.get("c3_p1_ms", 0.0))
        c3_p2_ms = float(routing_collect.get("c3_p2_ms", 0.0))
        mid_d = diags[len(diags) // 2] if diags else {}
        monopoly_ratios = routing_collect.get("monopoly_ratios", [])
        mono_med = round(float(np.median(monopoly_ratios)), 4) if monopoly_ratios else 1.0
        eff_peak_z = (
            round(float(ov["override_peak_unit_z"]), 3)
            if ov.get("override_peak_unit_z") is not None
            else round(float(max((d.get("peak_unit_z", 0.0) for d in diags), default=0.0)), 3)
        )
        eff_ortho_u = (
            [int(x) for x in ov["ortho_units_override"]]
            if ov.get("ortho_units_override")
            else mid_d.get("ortho_units", [])
        )
        eff_locked_u = (
            mid_d.get("locked_units", [])
            if mid_d.get("locked_units")
            else ([int(x) for x in ov["locked_units"]] if ov.get("locked_units") else [])
        )
        state.last_routing_stats = {
            "pass1_ms": round(t_p1_ms, 2),
            "pass2_ms": round(t_p2_ms, 2),
            "c3_p1_ms": round(c3_p1_ms, 2),
            "c3_p2_ms": round(c3_p2_ms, 2),
            "c3_scan_ms": round(c3_p1_ms + c3_p2_ms, 2),
            "peak_unit_z": eff_peak_z,
            "mean_unit_z": round(float(np.mean([d.get("peak_unit_z", 0.0) for d in diags])) if diags else 0.0, 3),
            "mean_k_eff": round(float(np.mean([d.get("k_eff", 0) for d in diags])) if diags else 0.0, 1),
            "mean_sig_units": round(float(np.mean([d.get("sig_units", 0) for d in diags])) if diags else 0.0, 2),
            "mean_demand_tok": round(float(np.mean([d.get("demand_tok", 0) for d in diags])) if diags else 0.0, 1),
            "top_units": top3_u,
            "top_vis_units": top_vis_u,
            "top_vis_z": top_vis_z,
            "top_vis_z_gap": top_vis_z_gap,
            "ortho_units": eff_ortho_u,
            "locked_units": eff_locked_u,
            "top1_monopoly_ratio": mono_med,
        }
        return x

    @torch.no_grad()
    def compute_unit_ortho_overlap(self, state: ThreeDoorVLMState, u1: int, u2: int) -> Optional[float]:
        """Compute mean per-layer L2-normalized centroid cosine similarity between units (u1, u2)."""
        sims: List[float] = []
        for li in self.tcfg.c3_probe_layers:
            if 0 <= li < len(state.layer_states):
                ar = state.layer_states[li].get("c3_archive")
                if ar is not None:
                    s = ar.unit_pair_cosine(int(u1), int(u2), device=self.device)
                    if s is not None:
                        sims.append(float(s))
        return round(float(np.mean(sims)), 4) if sims else None

    @torch.no_grad()
    def select_ortho_partner_from_pass1(
        self,
        state: ThreeDoorVLMState,
        p1_res: Dict[str, Any],
        u_1: int,
        lambda_neg_ortho: float = 0.35,
        ortho_tau_neg: float = 0.82,
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], List[int], float]:
        """Select orthogonal second-peak unit from existing Pass-1 probes with zero extra archive scan."""
        peak_z_clean = 0.0
        gp = p1_res.get("global_prior")
        if gp is not None and gp[0].numel() > 0:
            vis_m = gp[0] >= 0
            if vis_m.any():
                peak_z_clean = float(gp[1][vis_m].max().item())

        ortho_probes: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for li, u_p, s_p in p1_res.get("c3_probes_by_layer", []):
            if not (0 <= int(li) < len(state.layer_states)) or u_p.numel() == 0:
                continue
            ar = state.layer_states[int(li)].get("c3_archive")
            if ar is None:
                continue
            s_adj = ar._apply_bipolar_vacuum_and_exclusion(
                u_p.to(self.device),
                s_p.to(self.device),
                exclude_units=None,
                neg_vac_units=[int(u_1)],
                pos_vac_units=None,
                lambda_neg=float(lambda_neg_ortho),
                tau_neg=float(ortho_tau_neg),
                lambda_pos=0.0,
                normalize_tau_denom=False,
            ).cpu()
            ortho_probes.append((u_p, s_adj))

        fused_ortho = self._fuse_pass1_unit_prior({"c3_probes": ortho_probes}) if ortho_probes else gp
        ortho_vis_units: List[int] = []
        if fused_ortho is not None and fused_ortho[0].numel() > 0:
            gu, gs = fused_ortho
            mask = (gu >= 0) & (gu != int(u_1)) & (gs > -1e8)
            if mask.any():
                gu_m, gs_m = gu[mask], gs[mask]
                _, top_idx = torch.topk(gs_m, k=min(3, int(gu_m.numel())))
                ortho_vis_units = [int(gu_m[i].item()) for i in top_idx]
        return fused_ortho, ortho_vis_units, peak_z_clean

    @torch.no_grad()
    def generate_residual_hint(self, fast, raw_query: str, hop1_pred: str = "", max_new_tokens: int = 16) -> str:
        """Zero-training residual keyword synthesizer for cross-page / multi-evidence C3 Pass-1 probing."""
        st_h = self.init_state(with_guard=False)
        extra = f" Partial note: {hop1_pred[:80]}." if hop1_pred else ""
        prompt = (
            f"<|im_start|>user\nList 4 to 6 short document section titles, table headers, or accounting line items "
            f"needed to find the answer to: {raw_query}{extra}\nOutput only comma-separated keywords."
        )
        st_h, lg_h = self.prefill_text_query_suffix(prompt, st_h, chunk_size=256, trigger_c3_recall=False, return_last_logits=True)
        if fast is not None:
            hint, _ = fast.generate_from_logits(lg_h, st_h, max_new_tokens=max_new_tokens, guard_on=False)
            if hasattr(fast, "restore_pinned_anchor_if_dirty"):
                fast.restore_pinned_anchor_if_dirty()
        else:
            hint, _ = self.generate_from_logits(lg_h, st_h, max_new_tokens=max_new_tokens)
        del st_h
        return hint.strip()

    @torch.no_grad()
    def prepare_multimodal_inputs(
        self,
        messages: List[Dict[str, Any]],
        add_generation_prompt: bool = True,
        vit_img_batch: int = 8,
        vit_vid_pairs_batch: int = 16,
    ) -> Dict[str, Any]:
        """Run processor once on CPU + stream ViT in bounded micro-batches so GPU VRAM stays < 5 GB."""
        inp = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = inp["input_ids"]  # (1, T) CPU
        mm_types = inp["mm_token_type_ids"]  # (1, T) CPU
        attn_mask = inp.get("attention_mask")
        img_grid = inp.get("image_grid_thw")
        vid_grid = inp.get("video_grid_thw")

        pos_3d, rope_deltas = self.model.model.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=mm_types,
            image_grid_thw=img_grid,
            video_grid_thw=vid_grid,
            attention_mask=attn_mask,
        )
        seq_len = int(input_ids.shape[1])
        seq_pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(1, 1, seq_len)
        pos_4d = torch.cat([seq_pos, pos_3d], dim=0)  # (4, 1, T) CPU

        # Build frame_uid & local_yx & modality metadata on CPU
        mm0 = mm_types[0].to(torch.int8)
        frame_uid = torch.full((seq_len,), -1, dtype=torch.int32)
        mm_list = mm0.tolist()
        cur_fid = -1
        in_vis = False
        for i, m in enumerate(mm_list):
            if m > 0:
                if not in_vis:
                    cur_fid += 1
                    in_vis = True
                frame_uid[i] = cur_fid
            else:
                in_vis = False
        local_y = (pos_3d[1, 0] - pos_3d[0, 0]).to(torch.int16)
        local_x = (pos_3d[2, 0] - pos_3d[0, 0]).to(torch.int16)
        local_yx = torch.stack([local_y, local_x], dim=-1)  # (T, 2) int16

        # Extract visual + deepstack embeddings in bounded ViT micro-batches -> CPU
        vis_dtype = self.model.model.visual.dtype
        image_embeds_cpu = None
        ds_image_cpu: Optional[List[torch.Tensor]] = None
        if "pixel_values" in inp and inp["pixel_values"] is not None and img_grid is not None:
            pv = inp["pixel_values"]
            img_chunks_emb: List[torch.Tensor] = []
            ds_chunks: List[List[torch.Tensor]] = [[] for _ in range(len(self.model.model.visual.deepstack_visual_indexes))]
            pv_off = 0
            n_imgs = int(img_grid.shape[0])
            for s in range(0, n_imgs, vit_img_batch):
                e = min(n_imgs, s + vit_img_batch)
                g_c = img_grid[s:e]
                n_patches = int((g_c[:, 0] * g_c[:, 1] * g_c[:, 2]).sum().item())
                pv_c = pv[pv_off : pv_off + n_patches].to(device=self.device, dtype=vis_dtype)
                pv_off += n_patches
                v_out = self.model.model.visual(pv_c, grid_thw=g_c.to(self.device), return_dict=True)
                img_chunks_emb.append(v_out.pooler_output.detach().cpu())
                for di, df in enumerate(v_out.deepstack_features):
                    ds_chunks[di].append(df.detach().cpu())
                del pv_c, v_out
            image_embeds_cpu = torch.cat(img_chunks_emb, dim=0)
            ds_image_cpu = [torch.cat(ch, dim=0) for ch in ds_chunks]

        video_embeds_cpu = None
        ds_video_cpu: Optional[List[torch.Tensor]] = None
        if "pixel_values_videos" in inp and inp["pixel_values_videos"] is not None and vid_grid is not None:
            pvv = inp["pixel_values_videos"]
            vid_chunks_emb: List[torch.Tensor] = []
            ds_vchunks: List[List[torch.Tensor]] = [[] for _ in range(len(self.model.model.visual.deepstack_visual_indexes))]
            pv_off = 0
            for row in vid_grid:
                t_tot, h_p, w_p = int(row[0].item()), int(row[1].item()), int(row[2].item())
                for ts in range(0, t_tot, vit_vid_pairs_batch):
                    te = min(t_tot, ts + vit_vid_pairs_batch)
                    c_t = te - ts
                    n_patches = c_t * h_p * w_p
                    pv_c = pvv[pv_off : pv_off + n_patches].to(device=self.device, dtype=vis_dtype)
                    pv_off += n_patches
                    g_c = torch.tensor([[c_t, h_p, w_p]], device=self.device, dtype=vid_grid.dtype)
                    v_out = self.model.model.visual(pv_c, grid_thw=g_c, return_dict=True)
                    vid_chunks_emb.append(v_out.pooler_output.detach().cpu())
                    for di, df in enumerate(v_out.deepstack_features):
                        ds_vchunks[di].append(df.detach().cpu())
                    del pv_c, v_out
            video_embeds_cpu = torch.cat(vid_chunks_emb, dim=0)
            ds_video_cpu = [torch.cat(ch, dim=0) for ch in ds_vchunks]

        # Build unified inputs_embeds + visual_pos_masks + deepstack_visual_embeds on CPU
        inputs_embeds_cpu = self.model.get_input_embeddings()(input_ids.to(self.device)).detach().cpu()
        img_mask = (input_ids == self.model.config.image_token_id)
        vid_mask = (input_ids == self.model.config.video_token_id)

        if image_embeds_cpu is not None:
            inputs_embeds_cpu[img_mask] = image_embeds_cpu.to(inputs_embeds_cpu.dtype)
        if video_embeds_cpu is not None:
            inputs_embeds_cpu[vid_mask] = video_embeds_cpu.to(inputs_embeds_cpu.dtype)

        visual_pos_masks_cpu = img_mask | vid_mask  # (1, T)
        deepstack_cpu: Optional[List[torch.Tensor]] = None
        if ds_image_cpu is not None and ds_video_cpu is not None:
            im_j = img_mask[visual_pos_masks_cpu]
            vm_j = vid_mask[visual_pos_masks_cpu]
            n_vis_tot = int(visual_pos_masks_cpu.sum().item())
            deepstack_cpu = []
            for ds_i, ds_v in zip(ds_image_cpu, ds_video_cpu):
                joint = torch.zeros((n_vis_tot, ds_i.shape[-1]), dtype=inputs_embeds_cpu.dtype)
                joint[im_j] = ds_i.to(joint.dtype)
                joint[vm_j] = ds_v.to(joint.dtype)
                deepstack_cpu.append(joint)
        elif ds_image_cpu is not None:
            deepstack_cpu = [d.to(inputs_embeds_cpu.dtype) for d in ds_image_cpu]
        elif ds_video_cpu is not None:
            deepstack_cpu = [d.to(inputs_embeds_cpu.dtype) for d in ds_video_cpu]

        return {
            "input_ids": input_ids,
            "inputs_embeds": inputs_embeds_cpu,
            "pos_4d": pos_4d,
            "rope_deltas": rope_deltas,
            "frame_uid": frame_uid,
            "local_yx": local_yx,
            "modality": mm0,
            "visual_pos_masks": visual_pos_masks_cpu,
            "deepstack_visual_embeds": deepstack_cpu,
        }

    def build_query_valid_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Mask out chat-template suffix boilerplate (<|im_end|>, <|im_start|>, assistant, newline) from C3 probe."""
        ids = token_ids.view(-1).tolist()
        n = len(ids)
        valid = [tid < 151643 for tid in ids]
        # Mask trailing assistant header if present (e.g. <|im_end|>\n<|im_start|>assistant\n)
        for i in range(max(0, n - 8), n):
            if ids[i] == 151645:  # <|im_end|>
                for j in range(i, n):
                    valid[j] = False
                break
        if not any(valid):
            valid = [True] * n
        return torch.tensor(valid, dtype=torch.bool)

    @torch.no_grad()
    def prefill_prepared(
        self,
        prep: Dict[str, Any],
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        state: Optional[ThreeDoorVLMState] = None,
        chunk_size: int = 256,
        trigger_c3_recall: bool = False,
        return_last_logits: bool = False,
        spike_pos: Optional[int] = None,
        spike_positions: Optional[Sequence[int]] = None,
        spike_scale: float = 0.0,
    ) -> Tuple[ThreeDoorVLMState, Optional[torch.Tensor]]:
        """Stream prepared embeddings [start_idx:end_idx] through all 36 Three-Door layers."""
        if state is None:
            state = self.init_state()
        total_t = int(prep["input_ids"].shape[1])
        end_i = total_t if end_idx is None else min(total_t, int(end_idx))
        if start_idx >= end_i:
            return state, None

        vis_mask_full = prep["visual_pos_masks"][0]  # (T,)
        vis_cursor = int(vis_mask_full[:start_idx].sum().item())
        ds_full = prep["deepstack_visual_embeds"]
        ids_full = prep["input_ids"][0]
        embeds_full = prep["inputs_embeds"]
        pos4d_full = prep["pos_4d"]
        frm_full = prep["frame_uid"]
        yx_full = prep["local_yx"]
        mod_full = prep["modality"]

        sp_set = set(int(p) for p in spike_positions) if spike_positions is not None else set()
        if spike_pos is not None:
            sp_set.add(int(spike_pos))

        last_hidden: Optional[torch.Tensor] = None
        for cs in range(start_idx, end_i, chunk_size):
            ce = min(end_i, cs + chunk_size)
            x = embeds_full[:, cs:ce, :].to(device=self.device, dtype=self.dtype)
            if sp_set and spike_scale > 0.0:
                hit_ps = [p - cs for p in sp_set if cs <= p < ce]
                if hit_ps:
                    delta = torch.ones((1, 1, x.shape[-1]), device=self.device, dtype=torch.float32)
                    delta = (delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)) * (self.door1_median_norm * spike_scale)
                    x = x.clone()
                    for rp in hit_ps:
                        x[:, rp : rp + 1, :] = x[:, rp : rp + 1, :] + delta.to(x.dtype)

            pos4 = pos4d_full[:, :, cs:ce].to(device=self.device)
            pos_cur = pos4[0, 0]
            cos, sin = self.model.model.language_model.rotary_emb(x, pos4[1:])

            frm_cur = frm_full[cs:ce].to(device=self.device)
            yx_cur = yx_full[cs:ce].to(device=self.device)
            mod_cur = mod_full[cs:ce].to(device=self.device)

            vm_c = vis_mask_full[cs:ce]
            n_vis_c = int(vm_c.sum().item())
            vm_c_gpu = vm_c.to(device=self.device)

            q_valid = None
            is_query_tail = bool(trigger_c3_recall and (ce == end_i) and (ce - cs <= self.tcfg.c3_recall_max_chunk))
            if is_query_tail:
                q_valid = self.build_query_valid_mask(ids_full[cs:ce]).to(device=self.device)

            if is_query_tail and self.tcfg.c3_two_pass_routing:
                x = self._run_query_chunk_with_routing(
                    state,
                    x,
                    cos,
                    sin,
                    pos_cur,
                    frm_cur,
                    yx_cur,
                    mod_cur,
                    q_valid,
                    ds_full=ds_full,
                    vis_cursor=vis_cursor,
                    vm_c_gpu=vm_c_gpu,
                    n_vis_c=n_vis_c,
                )
            else:
                x, _ = self._door1_anomaly_quarantine(x)
                for li in range(self.num_layers):
                    x = self._layer_forward_three_door(
                        li,
                        x,
                        cos,
                        sin,
                        pos_cur,
                        frm_cur,
                        yx_cur,
                        mod_cur,
                        state.layer_states[li],
                        trigger_c3_recall=trigger_c3_recall and (ce == end_i),
                        query_valid_mask=q_valid,
                        branch_readonly_c2=state.is_branch_view,
                    )
                    if ds_full is not None and li < len(ds_full) and n_vis_c > 0:
                        ds_slice = ds_full[li][vis_cursor : vis_cursor + n_vis_c].to(device=self.device, dtype=x.dtype)
                        x = x.clone()
                        x[0, vm_c_gpu, :] = x[0, vm_c_gpu, :] + ds_slice
                        x, _ = self._door1_anomaly_quarantine(x)

            vis_cursor += n_vis_c
            state.pos_cursor = int(pos_cur[-1].item()) + 1
            last_hidden = x

        state.rope_delta = prep["rope_deltas"].to(device=self.device)
        if state.guard is not None and not state.guard.sealed and state.layer_states[0].get("c2_k") is not None:
            state.guard.seal(state.layer_states)

        if return_last_logits and last_hidden is not None:
            normed_end = self.model.model.language_model.norm(last_hidden[:, -1:, :])
            logits = self.model.lm_head(normed_end).float()
            return state, logits
        return state, None

    @torch.no_grad()
    def step_t1(self, token_id: int, state: ThreeDoorVLMState, decode_step_idx: int = 0) -> torch.Tensor:
        """Single-token autoregressive decode step maintaining O(1) VRAM + strided Rust Guard."""
        tok_t = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        x = self.model.get_input_embeddings()(tok_t)
        p_seq = state.pos_cursor
        pos_cur = torch.tensor([p_seq], device=self.device, dtype=torch.long)
        rd = int(state.rope_delta.view(-1)[0].item()) if state.rope_delta is not None else 0
        pos_3d = torch.full((3, 1, 1), p_seq + rd, device=self.device, dtype=torch.long)
        cos, sin = self.model.model.language_model.rotary_emb(x, pos_3d)

        frm_cur = torch.tensor([-1], device=self.device, dtype=torch.int32)
        yx_cur = torch.zeros((1, 2), device=self.device, dtype=torch.int16)
        mod_cur = torch.zeros((1,), device=self.device, dtype=torch.int8)

        x, _ = self._door1_anomaly_quarantine(x)
        for li in range(self.num_layers):
            x = self._layer_forward_three_door(
                li,
                x,
                cos,
                sin,
                pos_cur,
                frm_cur,
                yx_cur,
                mod_cur,
                state.layer_states[li],
                trigger_c3_recall=False,
                branch_readonly_c2=state.is_branch_view,
            )
        state.pos_cursor = p_seq + 1
        if state.guard is not None:
            state.guard.step_verify_strided(state.layer_states, decode_step_idx)

        normed = self.model.model.language_model.norm(x[:, -1:, :])
        return self.model.lm_head(normed).float()

    @torch.no_grad()
    def generate_from_logits(
        self,
        first_logits: torch.Tensor,
        state: ThreeDoorVLMState,
        max_new_tokens: int = 24,
    ) -> Tuple[str, List[int]]:
        eos_ids = {int(self.text_cfg.eos_token_id), 151645, 151643}
        cur_tok = int(first_logits[0, -1].argmax(dim=-1).item())
        out_ids: List[int] = []
        for s_idx in range(max_new_tokens):
            if cur_tok in eos_ids:
                break
            out_ids.append(cur_tok)
            logits = self.step_t1(cur_tok, state, decode_step_idx=s_idx)
            cur_tok = int(logits[0, -1].argmax(dim=-1).item())
        txt = self.processor.tokenizer.decode(out_ids, skip_special_tokens=True)
        return txt, out_ids

    @staticmethod
    def find_visual_prefix_end(prep: Dict[str, Any]) -> int:
        """Return token index immediately after the last <|vision_end|> (151653) token."""
        ids = prep["input_ids"][0]
        ve = torch.nonzero(ids == 151653, as_tuple=False).squeeze(-1)
        if ve.numel() > 0:
            return int(ve[-1].item()) + 1
        vis_m = torch.nonzero(prep["visual_pos_masks"][0], as_tuple=False).squeeze(-1)
        if vis_m.numel() > 0:
            return int(vis_m[-1].item()) + 1
        return 0

    @torch.no_grad()
    def prefill_text_query_suffix(
        self,
        query_text: str,
        state: ThreeDoorVLMState,
        chunk_size: int = 256,
        trigger_c3_recall: bool = True,
        return_last_logits: bool = True,
        routing_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ThreeDoorVLMState, Optional[torch.Tensor]]:
        """Prefill a text question + assistant header onto a branched visual prefix state."""
        ov = routing_overrides or {}
        if trigger_c3_recall and self.tcfg.c3_two_pass_routing and ov.get("c3_probe_query_text") and not ov.get("force_units"):
            probe_ov = dict(ov)
            probe_q = str(probe_ov.pop("c3_probe_query_text"))
            probe_ov["return_pass1_only"] = True
            probe_state = state.branch_view(keep_guard=False) if state.is_branch_view else state.shallow_copy(keep_guard=False)
            self.prefill_text_query_suffix(
                probe_q,
                probe_state,
                chunk_size=chunk_size,
                trigger_c3_recall=True,
                return_last_logits=False,
                routing_overrides=probe_ov,
            )
            del probe_state
            p1_res = probe_ov.get("_pass1_result")
            if p1_res is not None:
                ov_eff = dict(ov)
                ov_eff["precomputed_global_prior"] = p1_res.get("global_prior")
                ov_eff["precomputed_p1_collect"] = p1_res
                routing_overrides = ov_eff

        suffix_str = f"{query_text}<|im_end|>\n<|im_start|>assistant\n"
        q_ids = self.processor.tokenizer(
            suffix_str, add_special_tokens=False, return_tensors="pt"
        )["input_ids"]  # (1, Q) CPU
        q_len = int(q_ids.shape[1])
        p0 = state.pos_cursor
        rd = int(state.rope_delta.view(-1)[0].item()) if state.rope_delta is not None else 0

        pos_seq = torch.arange(p0, p0 + q_len, dtype=torch.long)
        pos_3d = (pos_seq + rd).view(1, 1, q_len).expand(3, 1, q_len)
        embeds = self.model.get_input_embeddings()(q_ids.to(self.device))

        frm_full = torch.full((q_len,), -1, device=self.device, dtype=torch.int32)
        yx_full = torch.zeros((q_len, 2), device=self.device, dtype=torch.int16)
        mod_full = torch.zeros((q_len,), device=self.device, dtype=torch.int8)

        last_hidden: Optional[torch.Tensor] = None
        for cs in range(0, q_len, chunk_size):
            ce = min(q_len, cs + chunk_size)
            x = embeds[:, cs:ce, :]
            pos_cur = pos_seq[cs:ce].to(device=self.device)
            p3_c = pos_3d[:, :, cs:ce].to(device=self.device)
            cos, sin = self.model.model.language_model.rotary_emb(x, p3_c)

            q_valid = None
            is_query_tail = bool(trigger_c3_recall and (ce == q_len) and (ce - cs <= self.tcfg.c3_recall_max_chunk))
            if is_query_tail:
                q_valid = self.build_query_valid_mask(q_ids[0, cs:ce]).to(device=self.device)

            if is_query_tail and self.tcfg.c3_two_pass_routing:
                x = self._run_query_chunk_with_routing(
                    state,
                    x,
                    cos,
                    sin,
                    pos_cur,
                    frm_full[cs:ce],
                    yx_full[cs:ce],
                    mod_full[cs:ce],
                    q_valid,
                    routing_overrides=routing_overrides,
                )
            else:
                x, _ = self._door1_anomaly_quarantine(x)
                for li in range(self.num_layers):
                    x = self._layer_forward_three_door(
                        li,
                        x,
                        cos,
                        sin,
                        pos_cur,
                        frm_full[cs:ce],
                        yx_full[cs:ce],
                        mod_full[cs:ce],
                        state.layer_states[li],
                        trigger_c3_recall=trigger_c3_recall and (ce == q_len),
                        query_valid_mask=q_valid,
                        routing_overrides=routing_overrides,
                        branch_readonly_c2=state.is_branch_view,
                    )
            state.pos_cursor = int(pos_cur[-1].item()) + 1
            last_hidden = x

        if return_last_logits and last_hidden is not None:
            normed_end = self.model.model.language_model.norm(last_hidden[:, -1:, :])
            logits = self.model.lm_head(normed_end).float()
            return state, logits
        return state, None
