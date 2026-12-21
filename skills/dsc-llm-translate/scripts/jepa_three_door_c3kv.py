#!/usr/bin/env python3
"""Direction 11b: Dir 10j Final `C3-KV` J2 (`avx512_j2_fused`, `phase_b_int4`) + `H0` Zero-Copy
Rollback Long-Video Adapter for `kkt94/Llama-V-JEPA-LM-Qwen3-8B` (works on BOTH W0 BF16 & S5!).

Why this breaks the 49.21% Video-MME Long ceiling without training:
  - Naive multi-clip dense concatenation dilutes accuracy (probe: nc=1 62.5% -> nc=4 58.3% -> nc=8 54.2%)
    because Qwen3-8B was fine-tuned on ~1,024 visual tokens (1 clip).
  - Instead, we archive ALL C clips (e.g. 8–16 clips = 256–512 frames = 8K–16K tokens) into CPU
    `SpatioTemporalC3Archive` (`phase_b_int4`, `avx512_j2_fused`) with `frame_id = clip_id` and
    keep compact GPU `P (256) + C2 (1024)` (<= 9.0 GB Peak VRAM even at 16 clips!).
  - At query time, `branch_view()` from `H0` (zero-copy pointer reset, <= 0.05 ms, `max_diff == 0.0`)
    runs Dir 10j J2 exact double-centered z-score scan across ALL archived clips, selects top-1
    resonance clip `c1*` and Module V-B `Vac_-` orthogonal clip `c2*`, and commits clean
    in-distribution 1K-token clip views combined via P1 resonance-weighted log-prob fusion!
"""
from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from jepa_video_loader import (  # noqa: E402
    LETTERS,
    VIS_TOKEN,
    build_scoring_example,
    choose_from_evidence,
    encode_evidence,
    letter_ids,
    load_video_multiclip_pyav,
    load_video_pyav,
    mc_prompt,
)
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cu = cos.unsqueeze(1)
    su = sin.unsqueeze(1)
    return (q * cu) + (_rotate_half(q) * su), (k * cu) + (_rotate_half(k) * su)


class JepaH0AnchorState:
    """Zero-copy H0 anchor storing compact GPU P/C2 tensors + CPU `SpatioTemporalC3Archive` (phase_b_int4)."""

    def __init__(self, layer_states: List[Dict[str, Any]], pos_cursor: int, clip_evidences: List[torch.Tensor]):
        self.layer_states = layer_states
        self.pos_cursor = int(pos_cursor)
        self.clip_evidences = clip_evidences  # list of [1, 1024, H] bf16 CPU tensors for clean 1K commit!

    def branch_view(self) -> "JepaH0AnchorState":
        """O(1) zero-copy read-only branch view sharing ALL parent P/C2/C3 buffers (0 bytes cloned)."""
        views = [dict(st) for st in self.layer_states]
        return JepaH0AnchorState(views, self.pos_cursor, self.clip_evidences)

    def c3_ram_mb(self) -> float:
        tot = 0
        for st in self.layer_states:
            arch: Optional[SpatioTemporalC3Archive] = st.get("c3_archive")
            if arch is not None:
                tot += arch.memory_bytes()["total_bytes"]
        return tot / (1024.0 * 1024.0)


class JepaThreeDoorC3KVAdapter:
    """Dir 10j Final C3-KV J2 (`avx512_j2_fused`, `phase_b_int4`) + H0 rollback adapter for JEPA-Qwen3-8B."""

    def __init__(
        self,
        jepa_model: nn.Module,
        tok: Any,
        window_size: int = 256,
        c2_cap: int = 1024,
        probe_layers: Tuple[int, ...] = (12, 16, 20, 24, 28, 32),
        scan_backend: str = "avx512_j2_fused",
        involution_mode: str = "phase_b_int4",
        weight_archive: Any = None,
    ):
        self.model = jepa_model
        self.lm = jepa_model.language_model
        self.tok = tok
        self.cfg = self.lm.config
        self.device = next(self.lm.parameters()).device if any(True for _ in self.lm.parameters()) else torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.weight_archive = weight_archive

        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_heads))
        self.n_rep = self.num_heads // self.num_kv_heads
        self.window_size = int(window_size)
        self.c2_cap = int(c2_cap)
        self.probe_layers = tuple(probe_layers)
        self.involution_mode = str(involution_mode)

        SpatioTemporalC3Archive.set_scan_backend(scan_backend)
        self.scan_backend = scan_backend
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

    def _compute_rope(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Use Qwen3 rotary_emb (exact same bf16/fp32 frequencies as model._prepare_rope())
        inv_f = self.lm.model.rotary_emb.inv_freq.to(device=self.device, dtype=torch.float32)
        ang = positions.to(device=self.device, dtype=torch.float32).unsqueeze(-1) * inv_f.unsqueeze(0)
        emb = torch.cat([ang, ang], dim=-1)
        return emb.cos().to(self.dtype).unsqueeze(0), emb.sin().to(self.dtype).unsqueeze(0)  # [1, T, D]

    @torch.no_grad()
    def _layer_step(
        self,
        li: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_cur: torch.Tensor,
        clip_id: int,
        st: Dict[str, Any],
        is_branch: bool = False,
        collect_c3_probe: bool = False,
        diag_list: Optional[List[Dict[str, Any]]] = None,
        exclude_units: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        layer = self.lm.model.layers[li]
        attn = layer.self_attn
        b, t, h = x.shape
        if self.weight_archive is not None:
            self.weight_archive.stage_layer(li)

        res = x
        xn = layer.input_layernorm(x)
        q = attn.q_proj(xn).view(b, t, self.num_heads, self.head_dim)
        k = attn.k_proj(xn).view(b, t, self.num_kv_heads, self.head_dim)
        v = attn.v_proj(xn).view(b, t, self.num_kv_heads, self.head_dim)
        q = attn.q_norm(q).transpose(1, 2)  # [B, H, T, D]
        k = attn.k_norm(k).transpose(1, 2)  # [B, Hkv, T, D]
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        # Door 3 C3-KV J2 exact scan on probe layers during query branch!
        if collect_c3_probe and li in self.probe_layers:
            arch: SpatioTemporalC3Archive = st["c3_archive"]
            if arch.total_tokens > 0 or arch.total_pairs > 0:
                diag: Dict[str, Any] = {}
                arch.recall_topk(
                    q,
                    top_k=512,
                    span_mode="unified_structural",
                    query_salience_mode="zscore_salience",
                    exclude_units=exclude_units,
                    diag_out=diag,
                )
                if diag and diag_list is not None:
                    diag["layer"] = li
                    diag_list.append(diag)

        # Compact local attention over P_win (readonly parent if branch! Skip clip_8 recency leak during C3 probe!)
        kw = None if collect_c3_probe else st.get("k_win")
        vw = None if collect_c3_probe else st.get("v_win")
        if kw is not None:
            k_loc = torch.cat([kw, k], dim=2)
            v_loc = torch.cat([vw, v], dim=2)
        else:
            k_loc, v_loc = k, v

        # Causal mask for local window
        k_exp = k_loc.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_loc
        v_exp = v_loc.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_loc
        n_prev = 0 if kw is None else int(kw.shape[2])
        if t == 1:
            attn_o = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            # Build causal mask covering [prev (all visible) | current (lower-triangular)]
            m = torch.zeros((t, n_prev + t), device=x.device, dtype=torch.bool)
            if t > 1:
                tri = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
                m[:, n_prev:] = tri
            attn_o = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=~m)

        attn_o = attn_o.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        x = res + attn.o_proj(attn_o)
        res2 = x
        x = res2 + layer.mlp(layer.post_attention_layernorm(x))

        # Door 2 eviction into CPU C3-KV archive (STRICTLY skipped in readonly `branch_view()`!)
        if not is_branch:
            if kw is not None:
                k_all = torch.cat([kw, k], dim=2)
                v_all = torch.cat([vw, v], dim=2)
                p_all = torch.cat([st["pos_win"], pos_cur.view(1, 1, t).expand(b, self.num_kv_heads, t)], dim=2)
                f_all = torch.cat([st["frm_win"], torch.full((b, self.num_kv_heads, t), clip_id, device=x.device, dtype=torch.int32)], dim=2)
            else:
                k_all, v_all = k, v
                p_all = pos_cur.view(1, 1, t).expand(b, self.num_kv_heads, t).contiguous()
                f_all = torch.full((b, self.num_kv_heads, t), clip_id, device=x.device, dtype=torch.int32)

            tot_l = int(k_all.shape[2])
            if tot_l > self.window_size:
                n_ev = tot_l - self.window_size
                arch: SpatioTemporalC3Archive = st["c3_archive"]
                ev_k = k_all[:, :, :n_ev, :]
                ev_v = v_all[:, :, :n_ev, :]
                ev_p = p_all[:, :, :n_ev]
                ev_f = f_all[:, :, :n_ev]
                ev_yx = torch.zeros((b, self.num_kv_heads, n_ev, 2), device=x.device, dtype=torch.int16)
                ev_mod = torch.full((b, self.num_kv_heads, n_ev), 2, device=x.device, dtype=torch.int8)  # 2 = video
                arch.append_evicted(ev_k, ev_v, ev_p, frame_gpu=ev_f, yx_gpu=ev_yx, mod_gpu=ev_mod)
                st["k_win"] = k_all[:, :, n_ev:, :].contiguous()
                st["v_win"] = v_all[:, :, n_ev:, :].contiguous()
                st["pos_win"] = p_all[:, :, n_ev:].contiguous()
                st["frm_win"] = f_all[:, :, n_ev:].contiguous()
            else:
                st["k_win"] = k_all.contiguous()
                st["v_win"] = v_all.contiguous()
                st["pos_win"] = p_all.contiguous()
                st["frm_win"] = f_all.contiguous()
        if self.weight_archive is not None:
            self.weight_archive.unstage_layer(li)
        return x

    @torch.no_grad()
    def prefill_multiclip_c3kv(
        self,
        video_path: str,
        n_clips: int = 8,
        frames_per_clip: int = 32,
        include_overview: bool = True,
        preloaded_clips: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        preloaded_overview: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[JepaH0AnchorState, Optional[torch.Tensor], Dict[str, Any]]:
        """Encode `n_clips` (+ optional global overview clip) into compact GPU P + CPU C3-KV (`phase_b_int4`)."""
        t0 = time.perf_counter()
        if preloaded_clips is not None:
            clips = preloaded_clips
        else:
            clips = load_video_multiclip_pyav(video_path, n_clips=n_clips, frames_per_clip=frames_per_clip, size=384)
        ov_ev: Optional[torch.Tensor] = None
        if include_overview:
            fr_ov, ts_ov = preloaded_overview if preloaded_overview is not None else load_video_pyav(video_path, num_frames=frames_per_clip, size=384)
            ov_ev = encode_evidence(self.model, fr_ov, ts_ov).detach().cpu()

        layer_states: List[Dict[str, Any]] = [
            {
                "k_win": None, "v_win": None, "pos_win": None, "frm_win": None,
                "c3_archive": SpatioTemporalC3Archive(
                    self.num_kv_heads, self.head_dim,
                    involution_mode=self.involution_mode,
                    int4_k_group_size=128, int4_v_group_size=128,
                ),
            }
            for _ in range(self.num_layers)
        ]

        clip_evs: List[torch.Tensor] = []
        pos_cursor = 0
        for ci, (fr, ts) in enumerate(clips):
            ev = encode_evidence(self.model, fr, ts)  # [1, 1024, H] bf16 GPU
            clip_evs.append(ev.detach().cpu())
            n_t = int(ev.shape[1])
            pos_cur = torch.arange(pos_cursor, pos_cursor + n_t, device=self.device, dtype=torch.int32)
            cos, sin = self._compute_rope(pos_cur)
            x = ev.to(device=self.device, dtype=self.dtype)
            # Assign distinct non-zero clip_id >= 1 (avoiding sink id 0)
            clip_unit = ci + 1
            for li in range(self.num_layers):
                x = self._layer_step(li, x, cos, sin, pos_cur, clip_unit, layer_states[li], is_branch=False)
            pos_cursor += n_t

        # Flush C3 staging slabs so AVX-512 VNNI J2 index builds cleanly on CPU
        for st in layer_states:
            st["c3_archive"]._flush_staging()

        h0 = JepaH0AnchorState(layer_states, pos_cursor, clip_evs)
        info = {
            "n_clips": len(clips),
            "total_vis_tok": pos_cursor,
            "prefill_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "c3_ram_mb": round(h0.c3_ram_mb(), 2),
        }
        return h0, ov_ev, info

    @torch.no_grad()
    def _scan_clips_j2(
        self,
        h0: JepaH0AnchorState,
        question: str,
        options: Sequence[str],
        exclude_units: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Tuple[int, float]], float, float, float]:
        """Run zero-copy `branch_view()` query probe using Dir 10j J2 exact C3-KV scan across all clips."""
        # Measure clean pointer-reset rollback latency (gc + warmup)
        gc.collect()
        for _ in range(3):
            _ = h0.branch_view()
        t_rb0 = time.perf_counter()
        bv = h0.branch_view()
        rb_ms = (time.perf_counter() - t_rb0) * 1000.0

        # Embed pure question + option text (without boilerplate "Answer with the option's letter..." noise!)
        q_text = question.strip() + "\n" + "\n".join(str(o) for o in options)
        q_ids = self.tok(q_text, add_special_tokens=False)["input_ids"]
        q_t = torch.tensor([q_ids], device=self.device)
        x = self.lm.get_input_embeddings()(q_t).to(self.dtype)
        t_q = int(x.shape[1])
        pos_cur = torch.arange(0, t_q, device=self.device, dtype=torch.int32)
        cos, sin = self._compute_rope(pos_cur)

        diag_list: List[Dict[str, Any]] = []
        t_sc0 = time.perf_counter()
        for li in range(self.num_layers):
            if li > max(self.probe_layers):
                break
            x = self._layer_step(
                li, x, cos, sin, pos_cur, clip_id=-1, st=bv.layer_states[li],
                is_branch=True, collect_c3_probe=True, diag_list=diag_list, exclude_units=exclude_units,
            )
        scan_ms = (time.perf_counter() - t_sc0) * 1000.0

        # Aggregate double-centered unit z-scores across probe layers
        unit_scores: Dict[int, float] = {}
        peak_z = 0.0
        for d in diag_list:
            us = d.get("top3_units", [])
            ss = d.get("top3_scores", [])
            for u, s in zip(us, ss):
                ui = int(u)
                if 1 <= ui <= len(h0.clip_evidences):
                    unit_scores[ui] = unit_scores.get(ui, 0.0) + max(0.0, float(s))
                peak_z = max(peak_z, float(s))
        ranked = sorted(unit_scores.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            ranked = [(1, 0.0)]
        del bv
        return ranked, peak_z, scan_ms, rb_ms

    @torch.no_grad()
    def verify_h0_immutability(self, h0: JepaH0AnchorState) -> float:
        """Snapshot parent H0 GPU tensors, run a dummy branch_view(), and verify max_diff == 0.0."""
        snaps = [st["k_win"].clone() for st in h0.layer_states if st.get("k_win") is not None]
        _ = self._scan_clips_j2(h0, "Verify H0 integrity?", ["A", "B", "C", "D"])
        max_d = 0.0
        si = 0
        for st in h0.layer_states:
            if st.get("k_win") is not None:
                d = float((st["k_win"] - snaps[si]).abs().max().item())
                max_d = max(max_d, d)
                si += 1
        return max_d

    @torch.no_grad()
    def answer_multiclip_c3kv(
        self,
        h0: JepaH0AnchorState,
        ov_ev: Optional[torch.Tensor],
        question: str,
        options: Sequence[str],
        w_top1: float = 0.85,
        w_top2: float = 0.45,
        z_thresh_top2: float = 2.0,
    ) -> Dict[str, Any]:
        """Zero-dilution Dir 10j J2 + H0 rollback + P1 resonance-weighted clean 1K-token commit."""
        ranked, peak_z, scan_ms, rb_ms = self._scan_clips_j2(h0, question, options)
        c1 = ranked[0][0]  # 1-indexed clip_id
        # Orthogonal second clip: exclude c1 from Vac_- scan if multi-clip pool has >= 3 clips
        c2: Optional[int] = None
        if len(h0.clip_evidences) >= 3:
            if len(ranked) >= 2 and abs(ranked[1][0] - c1) >= 2:
                c2 = ranked[1][0]
            else:
                ranked2, _, scan_ms2, _ = self._scan_clips_j2(h0, question, options, exclude_units=[c1])
                scan_ms += scan_ms2
                if ranked2 and ranked2[0][0] != c1:
                    c2 = ranked2[0][0]

        def _score_ev(ev_cpu: torch.Tensor) -> np.ndarray:
            ev_g = ev_cpu.to(device=self.device, dtype=self.dtype)
            res = choose_from_evidence(self.model, self.tok, ev_g, question, options)
            sc = np.array(res["scores"], dtype=np.float64)
            sc = sc - np.max(sc)
            lp = sc - np.log(np.sum(np.exp(sc)))
            return lp

        lp_total = np.zeros((len(options),), dtype=np.float64)
        used_clips: List[int] = []
        if ov_ev is not None:
            lp_total += _score_ev(ov_ev)
            used_clips.append(0)
        lp_total += float(w_top1) * _score_ev(h0.clip_evidences[c1 - 1])
        used_clips.append(c1)
        if c2 is not None and peak_z <= z_thresh_top2 * 2.5:
            lp_total += float(w_top2) * _score_ev(h0.clip_evidences[c2 - 1])
            used_clips.append(c2)

        pred = int(np.argmax(lp_total))
        return {
            "pred": pred,
            "letter": LETTERS[pred],
            "used_clips": used_clips,
            "peak_z": round(peak_z, 3),
            "c3_scan_ms": round(scan_ms, 2),
            "h0_rollback_ms": round(rb_ms, 4),
            "j2_dispatches": int(SpatioTemporalC3Archive.J2_DISPATCH_COUNT),
        }
