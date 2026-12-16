#!/usr/bin/env python3
"""Blackwell SM 12.0 CUDA-Graph + Triton Fused T=1 Decode Session for Three-Door Qwen3-VL-8B (BF16).

Combines:
  1. Zero-copy in-place QKV and Gate+Up weight fusion (`fuse_qwen3_vl_weights_inplace`)
  2. Static pre-allocated P + C2_eff GPU buffers with 1-element scalar pointers
  3. Single-CUDA-Graph capture across all 36 layers + lm_head + argmax
  4. Amortized 64-token Door 2 flush & optional 8-Stripe BF16 Rust ECC verification
"""

from __future__ import annotations

import math
import time
import weakref
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from sm120_triton_ops import (
    triton_advance_state_t1,
    triton_qknorm_mrope_scatter_t1,
    triton_residual_add_rmsnorm_bf16,
    triton_rmsnorm_door1_bf16,
    triton_swiglu_bf16,
    triton_three_door_flash_decode_t1,
)
from three_door_qwen3_vl import ThreeDoorQwen3VLAdapter, ThreeDoorVLMState


def fuse_qwen3_vl_weights_inplace(model: torch.nn.Module) -> None:
    """Zero-copy fuse [q, k, v] and [gate, up] projections per layer while preserving nn.Linear."""
    layers = model.model.language_model.layers
    for layer in layers:
        if hasattr(layer, "_w_qkv_t"):
            continue
        attn = layer.self_attn
        mlp = layer.mlp

        q_w = attn.q_proj.weight.data
        k_w = attn.k_proj.weight.data
        v_w = attn.v_proj.weight.data
        w_qkv = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
        attn.q_proj.weight.data = w_qkv[: q_w.shape[0]]
        attn.k_proj.weight.data = w_qkv[q_w.shape[0] : q_w.shape[0] + k_w.shape[0]]
        attn.v_proj.weight.data = w_qkv[q_w.shape[0] + k_w.shape[0] :]
        layer._w_qkv_t = w_qkv.t()
        layer._w_o_t = attn.o_proj.weight.data.t()

        g_w = mlp.gate_proj.weight.data
        u_w = mlp.up_proj.weight.data
        w_gu = torch.cat([g_w, u_w], dim=0).contiguous()
        mlp.gate_proj.weight.data = w_gu[: g_w.shape[0]]
        mlp.up_proj.weight.data = w_gu[g_w.shape[0] :]
        layer._w_gu_t = w_gu.t()
        layer._w_down_t = mlp.down_proj.weight.data.t()

    if not hasattr(model, "_lm_head_t"):
        model._lm_head_t = model.lm_head.weight.data.t()
    torch.cuda.empty_cache()


class ThreeDoorBlackwellFastSession:
    """Single-CUDA-Graph 36-layer T=1 decode engine for Qwen3-VL-8B Three-Door V2 (BF16)."""

    def __init__(
        self,
        adapter: ThreeDoorQwen3VLAdapter,
        max_c2_eff: Optional[int] = None,
        flush_slack: int = 380,
        p_splits: int = 2,
        c2_splits: int = 16,
        block_n: int = 64,
    ) -> None:
        self.adapter = adapter
        self.model = adapter.model
        self.tcfg = adapter.tcfg
        self.device = adapter.device
        self.dtype = adapter.dtype

        fuse_qwen3_vl_weights_inplace(self.model)

        self.num_layers = adapter.num_layers
        self.hidden_size = adapter.hidden_size
        self.num_heads = adapter.num_heads
        self.num_kv_heads = adapter.num_kv_heads
        self.head_dim = adapter.head_dim
        self.inter_size = int(adapter.text_cfg.intermediate_size)
        self.vocab_size = int(adapter.text_cfg.vocab_size)
        self.rms_eps = float(adapter.text_cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.sink_size = int(self.tcfg.sink_size)
        self.window_size = int(self.tcfg.window_size)
        self.flush_slack = int(flush_slack)
        self.max_p_slots = self.sink_size + self.window_size + self.flush_slack  # e.g. 324
        if max_c2_eff is None:
            max_c2_eff = max(int(self.tcfg.c2_exact_cap), int(self.tcfg.c2_slots) + int(self.tcfg.c3_recall_slots)) + 256
        self.max_c2_eff = int(max_c2_eff)
        self.p_splits = int(p_splits)
        self.c2_splits = int(c2_splits)
        self.block_n = int(block_n)

        # Static per-layer KV buffers on GPU (single contiguous 5D tensor each -> zero fragmentation)
        self.p_k_buf = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.max_p_slots, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.p_v_buf = torch.zeros_like(self.p_k_buf)
        self.p_kp_buf = torch.zeros_like(self.p_k_buf)
        self.c2_k_buf = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.max_c2_eff, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.c2_v_buf = torch.zeros_like(self.c2_k_buf)

        # Shared activation scratch buffers
        self.x_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.norm_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.qkv_buf = torch.empty(
            (1, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim), device=self.device, dtype=self.dtype
        )
        self.q_buf = torch.empty((self.num_heads, self.head_dim), device=self.device, dtype=self.dtype)
        self.attn_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.o_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.gu_buf = torch.empty((1, 2 * self.inter_size), device=self.device, dtype=self.dtype)
        self.swiglu_buf = torch.empty((1, self.inter_size), device=self.device, dtype=self.dtype)
        self.mlp_out_buf = torch.empty((1, self.hidden_size), device=self.device, dtype=self.dtype)
        self.logits_buf = torch.empty((1, self.vocab_size), device=self.device, dtype=self.dtype)

        self.mid_o_buf = torch.empty(
            (self.num_kv_heads, self.p_splits + self.c2_splits, adapter.n_rep, self.head_dim),
            device=self.device,
            dtype=torch.float32,
        )
        self.mid_lse_buf = torch.empty(
            (self.num_kv_heads, self.p_splits + self.c2_splits, adapter.n_rep),
            device=self.device,
            dtype=torch.float32,
        )

        # 1-element GPU scalar pointers (graph-safe dynamic length / position tracking)
        self.tok_id_buf = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.pos_seq_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.pos_rope_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.p_len_buf = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.c2_lens_buf = torch.zeros((self.num_layers, 1), device=self.device, dtype=torch.int32)

        self.inv_freq_half = self.model.model.language_model.rotary_emb.inv_freq.detach().to(
            device=self.device, dtype=torch.float32
        ).contiguous()

        self._active_state: Optional[ThreeDoorVLMState] = None
        self._p_len_host: int = 0
        self._c2_lens_host: List[int] = [0] * self.num_layers
        self._pos_seq_host: int = 0
        self._decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_j_parity: Optional[bool] = None
        self._captured_door1: Optional[bool] = None

        # Dir 10h zero-copy pointer-reset anchor state (always weakref so parent frees cleanly)
        self._pinned_anchor_id: Optional[int] = None
        self._pinned_anchor_wref: Optional[weakref.ReferenceType] = None
        self._base_p_len: int = 0
        self._base_c2_lens: List[int] = [0] * self.num_layers
        self._base_c2_lens_buf = torch.zeros((self.num_layers, 1), device=self.device, dtype=torch.int32)
        self._base_pos_seq: int = 0
        self._base_rope_delta: int = 0
        self._p_anchor_dirty: bool = False
        self._c2_anchor_dirty: bool = False

    def _run_graph_body(self) -> None:
        lm = self.model.model.language_model
        embed_w = self.model.get_input_embeddings().weight
        layers = lm.layers
        r0 = max(1e-4, float(self.adapter.door1_median_norm))
        thresh = r0 * float(self.tcfg.door1_sigma_mult)
        use_j = bool(self.tcfg.verify_j_parity_swiglu)

        torch.index_select(embed_w, 0, self.tok_id_buf, out=self.x_buf)

        # Layer 0 entry applies Module XI Cayley Door 1 inside fused RMSNorm
        for li in range(self.num_layers):
            layer = layers[li]
            attn = layer.self_attn
            if li == 0:
                triton_rmsnorm_door1_bf16(
                    self.x_buf,
                    layer.input_layernorm.weight,
                    self.norm_buf,
                    eps=self.rms_eps,
                    r0=r0,
                    thresh=thresh,
                    door1_enabled=True,
                )
            else:
                triton_rmsnorm_door1_bf16(
                    self.x_buf,
                    layer.input_layernorm.weight,
                    self.norm_buf,
                    eps=self.rms_eps,
                    door1_enabled=False,
                )

            torch.mm(self.norm_buf, layer._w_qkv_t, out=self.qkv_buf)

            triton_qknorm_mrope_scatter_t1(
                self.qkv_buf[0],
                attn.q_norm.weight,
                attn.k_norm.weight,
                self.inv_freq_half,
                self.pos_rope_buf,
                self.p_len_buf,
                self.q_buf,
                self.p_k_buf[li],
                self.p_v_buf[li],
                self.p_kp_buf[li],
                eps=self.rms_eps,
            )

            triton_three_door_flash_decode_t1(
                self.q_buf,
                self.p_k_buf[li],
                self.p_v_buf[li],
                self.p_len_buf,
                self.c2_k_buf[li],
                self.c2_v_buf[li],
                self.c2_lens_buf[li],
                self.mid_o_buf,
                self.mid_lse_buf,
                self.attn_out_buf[0],
                scale=self.scale,
                p_splits=self.p_splits,
                c2_splits=self.c2_splits,
                block_n=self.block_n,
            )

            torch.mm(self.attn_out_buf, layer._w_o_t, out=self.o_buf)
            triton_residual_add_rmsnorm_bf16(
                self.x_buf,
                self.o_buf,
                layer.post_attention_layernorm.weight,
                self.norm_buf,
                eps=self.rms_eps,
            )

            torch.mm(self.norm_buf, layer._w_gu_t, out=self.gu_buf)
            triton_swiglu_bf16(self.gu_buf[0], self.swiglu_buf[0], inter_size=self.inter_size, use_j_parity=use_j)
            torch.mm(self.swiglu_buf, layer._w_down_t, out=self.mlp_out_buf)
            self.x_buf.add_(self.mlp_out_buf)

        triton_rmsnorm_door1_bf16(
            self.x_buf, lm.norm.weight, self.norm_buf, eps=self.rms_eps, door1_enabled=False
        )
        torch.mm(self.norm_buf, self.model._lm_head_t, out=self.logits_buf)
        torch.argmax(self.logits_buf, dim=-1, out=self.tok_id_buf)
        triton_advance_state_t1(self.pos_seq_buf, self.pos_rope_buf, self.p_len_buf)

    @torch.no_grad()
    def ensure_graph_captured(self) -> None:
        use_j = bool(self.tcfg.verify_j_parity_swiglu)
        if self._decode_graph is not None and self._captured_j_parity == use_j:
            return
        # Save active scalars during warmup capture
        saved_tok = int(self.tok_id_buf.item())
        saved_ps = int(self.pos_seq_buf.item())
        saved_pr = int(self.pos_rope_buf.item())
        saved_pl = int(self.p_len_buf.item())
        saved_cl = self.c2_lens_buf.clone()

        self.tok_id_buf.fill_(0)
        self.pos_seq_buf.fill_(0)
        self.pos_rope_buf.fill_(0)
        self.p_len_buf.fill_(min(16, self.max_p_slots - 8))
        self.c2_lens_buf.fill_(min(64, self.max_c2_eff))

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._run_graph_body()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_graph_body()
        torch.cuda.synchronize(self.device)

        self._decode_graph = g
        self._captured_j_parity = use_j

        # Restore scalars
        self.tok_id_buf.fill_(saved_tok)
        self.pos_seq_buf.fill_(saved_ps)
        self.pos_rope_buf.fill_(saved_pr)
        self.p_len_buf.fill_(saved_pl)
        self.c2_lens_buf.copy_(saved_cl)

    def has_pinned_anchor(self) -> bool:
        return (
            self._pinned_anchor_id is not None
            and self._pinned_anchor_wref is not None
            and self._pinned_anchor_wref() is not None
        )

    def is_anchor_pinned(self, pref_st: ThreeDoorVLMState) -> bool:
        return (
            self._pinned_anchor_id == id(pref_st)
            and self._pinned_anchor_wref is not None
            and self._pinned_anchor_wref() is pref_st
            and not self._p_anchor_dirty
            and not self._c2_anchor_dirty
        )

    @torch.no_grad()
    def pin_anchor_h0(self, pref_st: ThreeDoorVLMState, only_p: bool = False) -> None:
        """Copy parent H0 (P + C2 base) once per document/video so branches reset pointers in O(1)."""
        self.ensure_graph_captured()
        p_len = 0
        c2_lens_list: List[int] = []
        sink_n = self.sink_size

        for li in range(self.num_layers):
            st = pref_st.layer_states[li]
            k_win = st["k_win"]
            v_win = st["v_win"]
            kp_win = st["kp_win"]
            pos_win = st["pos_win"]

            if k_win is None or k_win.shape[2] == 0:
                n_p = 0
            else:
                n_win = int(k_win.shape[2])
                if sink_n > 0 and st.get("pos_sink") is not None:
                    miss_mask = st["pos_sink"] < pos_win[0]
                    n_miss = int(miss_mask.sum().item())
                else:
                    miss_mask = None
                    n_miss = 0
                n_p = n_miss + n_win
                if n_miss > 0:
                    self.p_k_buf[li, :, :n_miss, :].copy_(st["k_sink"][0, :, miss_mask, :])
                    self.p_v_buf[li, :, :n_miss, :].copy_(st["v_sink"][0, :, miss_mask, :])
                self.p_k_buf[li, :, n_miss:n_p, :].copy_(k_win[0])
                self.p_v_buf[li, :, n_miss:n_p, :].copy_(v_win[0])
                self.p_kp_buf[li, :, n_miss:n_p, :].copy_(kp_win[0])

            if li == 0:
                p_len = n_p

            if not only_p:
                c2_k = st.get("c2_k")
                c2_v = st.get("c2_v")
                if c2_k is not None and c2_k.shape[2] > 0:
                    n_c2 = min(int(c2_k.shape[2]), self.max_c2_eff)
                    self.c2_k_buf[li, :, :n_c2, :].copy_(c2_k[0, :, :n_c2, :])
                    self.c2_v_buf[li, :, :n_c2, :].copy_(c2_v[0, :, :n_c2, :])
                else:
                    n_c2 = 0
                c2_lens_list.append(n_c2)

        rd = int(pref_st.rope_delta.view(-1)[0].item()) if pref_st.rope_delta is not None else 0
        self._pinned_anchor_id = id(pref_st)
        self._pinned_anchor_wref = weakref.ref(pref_st)
        self._base_p_len = p_len
        self._base_pos_seq = int(pref_st.pos_cursor)
        self._base_rope_delta = rd
        self._p_anchor_dirty = False
        self._p_len_host = p_len
        self._pos_seq_host = self._base_pos_seq
        self.pos_seq_buf.fill_(self._base_pos_seq)
        self.pos_rope_buf.fill_(self._base_pos_seq + rd)
        self.p_len_buf.fill_(p_len)

        if not only_p:
            self._base_c2_lens = c2_lens_list
            self._base_c2_lens_buf.copy_(torch.tensor(c2_lens_list, device=self.device, dtype=torch.int32).view(-1, 1))
            self._c2_anchor_dirty = False
            self._c2_lens_host = list(c2_lens_list)
            self.c2_lens_buf.copy_(self._base_c2_lens_buf)

        self._active_state = pref_st

    @torch.no_grad()
    def restore_pinned_anchor_if_dirty(self) -> None:
        if not (self._p_anchor_dirty or self._c2_anchor_dirty):
            return
        if self._pinned_anchor_wref is None:
            return
        anchor = self._pinned_anchor_wref()
        if anchor is None:
            self._pinned_anchor_id = None
            return
        if self._c2_anchor_dirty:
            self.pin_anchor_h0(anchor, only_p=False)
        elif self._p_anchor_dirty:
            self.pin_anchor_h0(anchor, only_p=True)

    @torch.no_grad()
    def reset_to_anchor_h0(self, sync: bool = False) -> float:
        """O(1) zero-copy pointer rewind back to pinned anchor H0 (< 0.05 ms)."""
        if self._p_anchor_dirty or self._c2_anchor_dirty:
            self.restore_pinned_anchor_if_dirty()
        t0 = time.perf_counter()
        self._p_len_host = self._base_p_len
        self.p_len_buf.fill_(self._base_p_len)
        self._c2_lens_host = list(self._base_c2_lens)
        self.c2_lens_buf.copy_(self._base_c2_lens_buf)
        self._pos_seq_host = self._base_pos_seq
        self.pos_seq_buf.fill_(self._base_pos_seq)
        self.pos_rope_buf.fill_(self._base_pos_seq + self._base_rope_delta)
        if sync:
            torch.cuda.synchronize(self.device)
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def load_branch_delta(self, sb: ThreeDoorVLMState) -> None:
        """Load ONLY short query branch tail + C2_recall onto static buffers without touching H0 [0..base]."""
        anchor = getattr(sb, "anchor_ref", None)
        if (not getattr(sb, "is_branch_view", False)) or anchor is None or self._base_p_len < (self.sink_size + self.window_size):
            self.load_from_state(sb)
            return
        if self._pinned_anchor_id != id(anchor) or self._pinned_anchor_wref is None or self._pinned_anchor_wref() is not anchor:
            self.pin_anchor_h0(anchor, only_p=False)
        elif self._p_anchor_dirty or self._c2_anchor_dirty:
            self.restore_pinned_anchor_if_dirty()

        bk0 = sb.layer_states[0].get("branch_k")
        n_q = int(bk0.shape[2]) if bk0 is not None else 0
        base_p = self._base_p_len
        if base_p + n_q >= self.max_p_slots - 2:
            self.load_from_state(sb)
            return

        self.ensure_graph_captured()
        c2_lens_list: List[int] = []
        for li in range(self.num_layers):
            st = sb.layer_states[li]
            if n_q > 0 and st.get("branch_k") is not None:
                bk = st["branch_k"]
                bv = st["branch_v"]
                bkp = st["branch_kp"]
                self.p_k_buf[li, :, base_p : base_p + n_q, :].copy_(bk[0, :, :n_q, :])
                self.p_v_buf[li, :, base_p : base_p + n_q, :].copy_(bv[0, :, :n_q, :])
                if bkp is not None:
                    self.p_kp_buf[li, :, base_p : base_p + n_q, :].copy_(bkp[0, :, :n_q, :])

            n_c2_b = self._base_c2_lens[li]
            rk = st.get("c2_recall_k")
            rv = st.get("c2_recall_v")
            if rk is not None and rk.shape[2] > 0:
                n_rec = min(int(rk.shape[2]), max(0, self.max_c2_eff - n_c2_b))
                if n_rec > 0:
                    self.c2_k_buf[li, :, n_c2_b : n_c2_b + n_rec, :].copy_(rk[0, :, :n_rec, :])
                    self.c2_v_buf[li, :, n_c2_b : n_c2_b + n_rec, :].copy_(rv[0, :, :n_rec, :])
            else:
                n_rec = 0
            c2_lens_list.append(n_c2_b + n_rec)

        rd = int(sb.rope_delta.view(-1)[0].item()) if sb.rope_delta is not None else self._base_rope_delta
        self._active_state = sb
        self._p_len_host = base_p + n_q
        self._c2_lens_host = c2_lens_list
        self._pos_seq_host = int(sb.pos_cursor)

        self.pos_seq_buf.fill_(self._pos_seq_host)
        self.pos_rope_buf.fill_(self._pos_seq_host + rd)
        self.p_len_buf.fill_(self._p_len_host)
        self.c2_lens_buf.copy_(torch.tensor(c2_lens_list, device=self.device, dtype=torch.int32).view(-1, 1))

    @torch.no_grad()
    def load_from_state(self, state: ThreeDoorVLMState) -> None:
        """Load prefilled P + C2_eff state into static GPU buffers (< 1 ms, zero graph re-capture)."""
        self.ensure_graph_captured()
        self._active_state = state
        p_len = 0
        c2_lens_list: List[int] = []
        sink_n = self.sink_size
        is_bv = bool(getattr(state, "is_branch_view", False))

        for li in range(self.num_layers):
            st = state.layer_states[li]
            k_win = st["k_win"]
            v_win = st["v_win"]
            kp_win = st["kp_win"]
            pos_win = st["pos_win"]
            bk = st.get("branch_k") if is_bv else None

            if (k_win is None or k_win.shape[2] == 0) and (bk is None or bk.shape[2] == 0):
                n_p = 0
            else:
                n_win = int(k_win.shape[2]) if (k_win is not None and k_win.shape[2] > 0) else 0
                n_bk = int(bk.shape[2]) if (bk is not None and bk.shape[2] > 0) else 0
                first_pos = pos_win[0] if n_win > 0 else st["branch_pos"][0]
                if sink_n > 0 and st.get("pos_sink") is not None:
                    miss_mask = st["pos_sink"] < first_pos
                    n_miss = int(miss_mask.sum().item())
                else:
                    miss_mask = None
                    n_miss = 0
                n_p = n_miss + n_win + n_bk
                if n_miss > 0:
                    self.p_k_buf[li, :, :n_miss, :].copy_(st["k_sink"][0, :, miss_mask, :])
                    self.p_v_buf[li, :, :n_miss, :].copy_(st["v_sink"][0, :, miss_mask, :])
                if n_win > 0:
                    self.p_k_buf[li, :, n_miss : n_miss + n_win, :].copy_(k_win[0])
                    self.p_v_buf[li, :, n_miss : n_miss + n_win, :].copy_(v_win[0])
                    self.p_kp_buf[li, :, n_miss : n_miss + n_win, :].copy_(kp_win[0])
                if n_bk > 0:
                    p_off = n_miss + n_win
                    self.p_k_buf[li, :, p_off : p_off + n_bk, :].copy_(bk[0])
                    self.p_v_buf[li, :, p_off : p_off + n_bk, :].copy_(st["branch_v"][0])
                    if st.get("branch_kp") is not None:
                        self.p_kp_buf[li, :, p_off : p_off + n_bk, :].copy_(st["branch_kp"][0])

            c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st.get("c2_k")
            c2_v = st.get("c2_v_eff") if st.get("c2_v_eff") is not None else st.get("c2_v")
            rk = st.get("c2_recall_k") if st.get("c2_k_eff") is None else None
            rv = st.get("c2_recall_v") if st.get("c2_k_eff") is None else None
            n_c2_base = 0
            if c2_k is not None and c2_k.shape[2] > 0:
                n_c2_base = min(int(c2_k.shape[2]), self.max_c2_eff)
                self.c2_k_buf[li, :, :n_c2_base, :].copy_(c2_k[0, :, :n_c2_base, :])
                self.c2_v_buf[li, :, :n_c2_base, :].copy_(c2_v[0, :, :n_c2_base, :])
            n_rec = 0
            if rk is not None and rk.shape[2] > 0:
                n_rec = min(int(rk.shape[2]), max(0, self.max_c2_eff - n_c2_base))
                if n_rec > 0:
                    self.c2_k_buf[li, :, n_c2_base : n_c2_base + n_rec, :].copy_(rk[0, :, :n_rec, :])
                    self.c2_v_buf[li, :, n_c2_base : n_c2_base + n_rec, :].copy_(rv[0, :, :n_rec, :])
            n_c2 = n_c2_base + n_rec
            c2_lens_list.append(n_c2)

            if li == 0:
                p_len = n_p

        if self._pinned_anchor_id is not None and (id(state) != self._pinned_anchor_id or is_bv):
            self._p_anchor_dirty = True
            if any(n > 0 for n in c2_lens_list):
                self._c2_anchor_dirty = True

        rd = int(state.rope_delta.view(-1)[0].item()) if state.rope_delta is not None else 0
        self._p_len_host = p_len
        self._c2_lens_host = c2_lens_list
        self._pos_seq_host = int(state.pos_cursor)

        self.pos_seq_buf.fill_(self._pos_seq_host)
        self.pos_rope_buf.fill_(self._pos_seq_host + rd)
        self.p_len_buf.fill_(p_len)
        self.c2_lens_buf.copy_(torch.tensor(c2_lens_list, device=self.device, dtype=torch.int32).view(-1, 1))

    def _flush_door2_64(self) -> None:
        """Amortized flush of oldest 64 non-sink tokens from P into Door 2 -> C2 -> C3."""
        st_state = self._active_state
        if st_state is None:
            return
        keep_base = self.sink_size
        n_flush = self._p_len_host - (self.sink_size + self.window_size)
        if n_flush <= 0:
            return

        if getattr(st_state, "is_branch_view", False):
            # Branch-view safety guard: never mutate shared C2/C3 parent archive during extreme decode overflow
            self._p_anchor_dirty = True
            rem_len = self._p_len_host - (keep_base + n_flush)
            for li in range(self.num_layers):
                self.p_k_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                    self.p_k_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
                )
                self.p_v_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                    self.p_v_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
                )
                self.p_kp_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                    self.p_kp_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
                )
            self._p_len_host = keep_base + rem_len
            self.p_len_buf.fill_(self._p_len_host)
            return

        if self._pinned_anchor_id is not None:
            self._p_anchor_dirty = True
            self._c2_anchor_dirty = True

        # Oldest non-sink tokens at [keep_base : keep_base + n_flush]
        # Remaining window at [keep_base + n_flush : self._p_len_host] has length window_size
        start_pos = self._pos_seq_host - (self._p_len_host - keep_base)
        pos_ev = torch.arange(start_pos, start_pos + n_flush, device=self.device, dtype=torch.long)
        frm_ev = torch.full((n_flush,), -1, device=self.device, dtype=torch.int32)
        yx_ev = torch.zeros((n_flush, 2), device=self.device, dtype=torch.int16)
        mod_ev = torch.zeros((n_flush,), device=self.device, dtype=torch.int8)

        new_c2_lens: List[int] = []
        for li in range(self.num_layers):
            st = st_state.layer_states[li]
            k_ev = self.p_k_buf[li, :, keep_base : keep_base + n_flush, :].unsqueeze(0)
            kp_ev = self.p_kp_buf[li, :, keep_base : keep_base + n_flush, :].unsqueeze(0)
            v_ev = self.p_v_buf[li, :, keep_base : keep_base + n_flush, :].unsqueeze(0)
            self.adapter._door2_evict_v2_st_elastic(
                li, k_ev, kp_ev, v_ev, pos_ev, frm_ev, yx_ev, mod_ev, st, imp_evict=None
            )
            # Compact remaining window down to [keep_base : keep_base + window_size]
            rem_len = self._p_len_host - (keep_base + n_flush)
            self.p_k_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                self.p_k_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
            )
            self.p_v_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                self.p_v_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
            )
            self.p_kp_buf[li, :, keep_base : keep_base + rem_len, :].copy_(
                self.p_kp_buf[li, :, keep_base + n_flush : self._p_len_host, :].clone()
            )

            c2_k = st.get("c2_k_eff") if st.get("c2_k_eff") is not None else st.get("c2_k")
            c2_v = st.get("c2_v_eff") if st.get("c2_v_eff") is not None else st.get("c2_v")
            if c2_k is not None:
                n_c2 = min(int(c2_k.shape[2]), self.max_c2_eff)
                self.c2_k_buf[li, :, :n_c2, :].copy_(c2_k[0, :, :n_c2, :])
                self.c2_v_buf[li, :, :n_c2, :].copy_(c2_v[0, :, :n_c2, :])
                new_c2_lens.append(n_c2)
            else:
                new_c2_lens.append(0)

        self._p_len_host = keep_base + (self._p_len_host - (keep_base + n_flush))
        self._c2_lens_host = new_c2_lens
        self.p_len_buf.fill_(self._p_len_host)
        self.c2_lens_buf.copy_(torch.tensor(new_c2_lens, device=self.device, dtype=torch.int32).view(-1, 1))
        if st_state.guard is not None and st_state.guard.sealed:
            if any(st.get("c2_anchor_dirty", False) for st in st_state.layer_states):
                st_state.guard.seal(st_state.layer_states)

    def _verify_rust_guard_static(self) -> None:
        st_state = self._active_state
        if st_state is None or st_state.guard is None or not st_state.guard.sealed:
            return
        guard = st_state.guard
        # Single batched GPU -> CPU copy (36, 8, 48) uint16 = 27.6 KB
        pages_u16 = (
            self.c2_k_buf[:, : guard.rolling_stripes, 0, : guard.fp16_per_page]
            .permute(1, 0, 2)
            .contiguous()
            .view(torch.uint16)
            .cpu()
            .numpy()
        )
        t0 = time.perf_counter()
        healed_total = 0
        for si in range(guard.rolling_stripes):
            rc, healed_u16, _ = guard.guards[si].verify_and_heal_u16_pages(pages_u16[si])
            guard.stats["verify_calls"] += 1
            if rc > 0:
                healed_total += int(rc)
                guard.stats["healed_words_total"] += int(rc)
                restored = torch.from_numpy(healed_u16.copy()).to(device=self.device).view(self.dtype)
                self.c2_k_buf[:, si, 0, : guard.fp16_per_page].copy_(restored)
        guard.stats["last_verify_us"] = (time.perf_counter() - t0) * 1e6

    @torch.no_grad()
    def step_t1(self, token_id: int, decode_step_idx: int = 0) -> int:
        """Replay captured 36-layer CUDA Graph and return next argmax token id."""
        self.tok_id_buf.fill_(int(token_id))
        self._decode_graph.replay()
        self._p_len_host += 1
        self._pos_seq_host += 1

        if self._p_len_host >= self.max_p_slots:
            self._flush_door2_64()
        elif (
            self._active_state is not None
            and self._active_state.guard is not None
            and (decode_step_idx % self._active_state.guard.verify_stride) == 0
        ):
            self._verify_rust_guard_static()

        return int(self.tok_id_buf.item())

    @torch.no_grad()
    def step_t1_with_logits(self, token_id: int, decode_step_idx: int = 0) -> torch.Tensor:
        """Same as step_t1, returning float32 (1, 1, vocab) logits for parity verification."""
        self.step_t1(token_id, decode_step_idx=decode_step_idx)
        return self.logits_buf.float().unsqueeze(1).clone()

    @torch.no_grad()
    def generate_from_logits(
        self,
        first_logits: torch.Tensor,
        state: ThreeDoorVLMState,
        max_new_tokens: int = 24,
        guard_on: Optional[bool] = None,
        return_stats: bool = False,
        use_branch_delta: bool = False,
    ) -> Any:
        """High-speed CUDA-Graph generation starting from prefill last logits."""
        if use_branch_delta and getattr(state, "is_branch_view", False):
            self.load_branch_delta(state)
        else:
            self.load_from_state(state)
        eos_ids = {int(self.adapter.text_cfg.eos_token_id), 151645, 151643}
        last_lg = first_logits[0, -1].float()
        cur_tok = int(last_lg.argmax(dim=-1).item())
        out_ids: List[int] = []
        tok_lps: List[float] = []
        first_prob = 1.0
        first_margin = 0.0
        first_log_odds = 0.0
        if return_stats and cur_tok not in eos_ids:
            lse0 = torch.logsumexp(last_lg, dim=-1)
            top2_lg = torch.topk(last_lg, k=min(2, int(last_lg.numel()))).values
            lp0 = float((top2_lg[0] - lse0).item())
            first_prob = math.exp(lp0)
            if top2_lg.numel() >= 2:
                first_margin = first_prob - math.exp(float((top2_lg[1] - lse0).item()))
                first_log_odds = float((top2_lg[0] - top2_lg[1]).item())
            else:
                first_margin = first_prob
                first_log_odds = 20.0
            tok_lps.append(lp0)

        use_guard = (state.guard is not None) if guard_on is None else (bool(guard_on) and state.guard is not None)

        for s_idx in range(max_new_tokens):
            if cur_tok in eos_ids:
                break
            out_ids.append(cur_tok)
            if s_idx == 0:
                self.tok_id_buf.fill_(cur_tok)
            self._decode_graph.replay()
            self._p_len_host += 1
            self._pos_seq_host += 1

            if self._p_len_host >= self.max_p_slots - 1:
                self._flush_door2_64()
            elif use_guard and (s_idx % state.guard.verify_stride) == 0:
                self._verify_rust_guard_static()

            cur_tok = int(self.tok_id_buf.item())
            if return_stats and cur_tok not in eos_ids and (s_idx + 1) < max_new_tokens:
                lg_step = self.logits_buf[0].float()
                lp_s = float((lg_step[cur_tok] - torch.logsumexp(lg_step, dim=-1)).item())
                tok_lps.append(lp_s)

        state.pos_cursor = self._pos_seq_host
        txt = self.adapter.processor.tokenizer.decode(out_ids, skip_special_tokens=True)
        if not return_stats:
            return txt, out_ids
        stats = {
            "first_prob": round(float(first_prob), 4),
            "first_margin": round(float(first_margin), 4),
            "first_log_odds": round(float(first_log_odds), 4),
            "mean_logprob": round(float(sum(tok_lps) / max(1, len(tok_lps))) if tok_lps else -5.0, 4),
            "min_logprob": round(float(min(tok_lps)) if tok_lps else -5.0, 4),
            "n_tokens": len(out_ids),
        }
        return txt, out_ids, stats

    @torch.no_grad()
    def bench_decode_loop(
        self,
        seed_tok: int,
        state: ThreeDoorVLMState,
        warmup: int = 8,
        steps: int = 64,
        guard_on: bool = False,
        use_branch_delta: bool = False,
    ) -> Tuple[float, float]:
        """Measure pure steady-state Decode TPS (tok/s) and ms/tok."""
        if use_branch_delta and getattr(state, "is_branch_view", False):
            self.load_branch_delta(state)
        else:
            self.load_from_state(state)
        self.tok_id_buf.fill_(int(seed_tok))
        for w_i in range(warmup):
            self._decode_graph.replay()
            self._p_len_host += 1
            self._pos_seq_host += 1
            if self._p_len_host >= self.max_p_slots - 1:
                self._flush_door2_64()
            elif guard_on and state.guard is not None and (w_i % state.guard.verify_stride) == 0:
                self._verify_rust_guard_static()
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for s_i in range(steps):
            self._decode_graph.replay()
            self._p_len_host += 1
            self._pos_seq_host += 1
            if self._p_len_host >= self.max_p_slots - 1:
                self._flush_door2_64()
            elif guard_on and state.guard is not None and (s_i % state.guard.verify_stride) == 0:
                self._verify_rust_guard_static()
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        ms_tok = (dt / steps) * 1000.0
        tps = steps / dt
        return tps, ms_tok
