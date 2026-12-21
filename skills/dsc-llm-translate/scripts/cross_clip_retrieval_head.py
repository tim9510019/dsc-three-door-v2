#!/usr/bin/env python3
"""Direction 11c: Zero-Training Hierarchical Cross-Clip Retrieval Head for `S5 (6.01 GB)`
(`kkt94/Llama-V-JEPA-LM-Qwen3-8B` + `JepaBlackwellFastDecodeEngine` + Dir 10j `C3-KV` J2).

Combines:
  1. Stage 1: Native `Yes/No` Cross-Clip Retrieval Head (`R_yn(c) = logit("Yes") - logit("No")`)
     across all 16 uniform 32-frame clips (`512` frames = `16,384` visual tokens archived in CPU RAM)
     — with optional aligned `C3-KV` J2 (`avx512_j2_fused`, `phase_b_int4`) coarse shortlist `16 -> 8`.
  2. Stage 2: Query-Guided Focused Visual Evidence Extraction on Top-4 retrieved clips using
     `S5` single-CUDA-Graph `90.4 tok/s` decode + Structural Ordering (`①②③④`) & Negation (`NOT`)
     cross-clip timestamp/presence probes.
  3. Stage 3: Exact in-distribution `1,024`-token Stitched Super-Clip (`4 x 256 = 1,024` tok)
     + Zero-Parameter 3-View Log-Prob Fusion (`ev_st4 + ev_ov + ev_c1`).

Strictly non-invasive: does NOT modify any Dir 1-11b files.
"""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fused_dual_sector_kernel import JepaBlackwellFastDecodeEngine  # noqa: E402
from jepa_three_door_c3kv import JepaH0AnchorState, JepaThreeDoorC3KVAdapter  # noqa: E402
from jepa_video_loader import (  # noqa: E402
    IGNORE_ID,
    LETTERS,
    VIS_TOKEN,
    build_generation_prompt,
    build_scoring_example,
    encode_evidence,
    letter_ids,
    load_video_multiclip_pyav,
    load_video_pyav,
    mc_prompt,
)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    xm = float(np.max(x))
    return (x - xm) - math.log(float(np.sum(np.exp(x - xm))))


def _fmt_time(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


class CrossClipEvidenceRetriever:
    """Zero-training hierarchical cross-clip retrieval head for `Llama-V-JEPA-LM-Qwen3-8B`."""

    def __init__(
        self,
        model: nn.Module,
        tok: Any,
        enable_cuda_graph: bool = True,
        max_p_slots: int = 1344,
        enable_c3_coarse: bool = False,
        weight_archive: Any = None,
    ) -> None:
        self.model = model
        self.lm = model.language_model
        self.tok = tok
        self.device = next(self.lm.parameters()).device if any(True for _ in self.lm.parameters()) else torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.weight_archive = weight_archive

        self.yes_id = int(tok("Yes", add_special_tokens=False)["input_ids"][0])
        self.no_id = int(tok("No", add_special_tokens=False)["input_ids"][0])
        vocab = tok.get_vocab()
        self.stop_ids = {int(tok.eos_token_id)}
        for t in ("<|eot_id|>", "<|im_end|>"):
            if t in vocab:
                self.stop_ids.add(int(tok.convert_tokens_to_ids(t)))

        self.max_p_slots = int(max_p_slots)
        self.engine: Optional[JepaBlackwellFastDecodeEngine] = None
        if enable_cuda_graph and weight_archive is None:
            self.engine = JepaBlackwellFastDecodeEngine(model, max_p_slots=max_p_slots, max_c2_eff=64)
            self.engine.ensure_graph_captured()

        self.c3_adapter: Optional[JepaThreeDoorC3KVAdapter] = None
        if enable_c3_coarse:
            self.c3_adapter = JepaThreeDoorC3KVAdapter(
                model, tok, window_size=256, c2_cap=1024,
                probe_layers=(12, 16, 20, 24, 28, 32),
                scan_backend="avx512_j2_fused",
                involution_mode="phase_b_int4",
                weight_archive=weight_archive,
            )

    @torch.no_grad()
    def encode_video_pool(
        self,
        video_path: str,
        n_clips: int = 16,
        frames_per_clip: int = 32,
        build_c3_archive: bool = False,
    ) -> Dict[str, Any]:
        """Encode 1 overview + `n_clips` uniform 32f clips; store ALL evidence on CPU RAM (flat GPU VRAM!)."""
        t0 = time.perf_counter()
        fr_o, ts_o = load_video_pyav(video_path, num_frames=frames_per_clip, size=384)
        ev_ov = encode_evidence(self.model, fr_o, ts_o).detach().to(torch.bfloat16).cpu()
        clips = load_video_multiclip_pyav(video_path, n_clips=n_clips, frames_per_clip=frames_per_clip, size=384)
        evs_cpu: List[torch.Tensor] = []
        t_spans: List[Tuple[float, float]] = []
        for f, ts in clips:
            ev = encode_evidence(self.model, f, ts).detach().to(torch.bfloat16).cpu()
            evs_cpu.append(ev)
            t_spans.append((float(ts[0].item()), float(ts[-1].item())))

        h0: Optional[JepaH0AnchorState] = None
        c3_info: Optional[Dict[str, Any]] = None
        if build_c3_archive and self.c3_adapter is not None:
            # Build aligned in-distribution positions [4, 1028) per clip inside CPU C3-KV J2 archive
            from st_c3_archive import SpatioTemporalC3Archive
            layer_states = [
                {
                    "k_win": None, "v_win": None, "pos_win": None, "frm_win": None,
                    "c3_archive": SpatioTemporalC3Archive(
                        self.c3_adapter.num_kv_heads, self.c3_adapter.head_dim,
                        involution_mode="phase_b_int4", int4_k_group_size=128, int4_v_group_size=128,
                    ),
                }
                for _ in range(self.c3_adapter.num_layers)
            ]
            t_c3 = time.perf_counter()
            for ci, ev_c in enumerate(evs_cpu):
                n_t = int(ev_c.shape[1])
                pos_cur = torch.arange(4, 4 + n_t, device=self.device, dtype=torch.int32)
                cos, sin = self.c3_adapter._compute_rope(pos_cur)
                x = ev_c.to(device=self.device, dtype=self.dtype)
                for li in range(self.c3_adapter.num_layers):
                    x = self.c3_adapter._layer_step(li, x, cos, sin, pos_cur, ci + 1, layer_states[li], is_branch=False)
            for st in layer_states:
                st["c3_archive"]._flush_staging()
            h0 = JepaH0AnchorState(layer_states, 4 + 1024, evs_cpu)
            c3_info = {
                "build_ms": round((time.perf_counter() - t_c3) * 1000.0, 1),
                "c3_ram_mb": round(h0.c3_ram_mb(), 2),
            }

        return {
            "video_path": video_path,
            "n_clips": len(evs_cpu),
            "ev_ov": ev_ov,
            "evs_cpu": evs_cpu,
            "t_spans": t_spans,
            "h0": h0,
            "c3_info": c3_info,
            "encode_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    @torch.no_grad()
    def score_yesno_head(self, ev_cpu: torch.Tensor, query_txt: str) -> float:
        prompt = f"{VIS_TOKEN}\n{query_txt}\nDoes this video clip directly show or depict this? Answer Yes or No directly."
        ex = build_scoring_example(self.tok, prompt, int(ev_cpu.shape[1]))
        ids = torch.tensor([ex["input_ids"]], device=self.device)
        lab = torch.tensor([ex["labels"]], device=self.device)
        vis = torch.tensor([ex["vis_mask"]], device=self.device, dtype=torch.bool)
        emb = self.lm.get_input_embeddings()(ids)
        emb = emb.masked_scatter(vis.unsqueeze(-1), ev_cpu.to(device=self.device, dtype=emb.dtype))
        last = self.lm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        sel = lab[:, 1:] != IGNORE_ID
        lg = self.lm.lm_head(last[:, :-1][sel]).float()[0]
        return float((lg[self.yes_id] - lg[self.no_id]).item())

    @torch.no_grad()
    def extract_query_guided_note(self, ev_cpu: torch.Tensor, question: str, max_tok: int = 48) -> str:
        qg_prompt = (
            f'Focus ONLY on this question: "{question}". '
            'State concrete visual facts, objects, actions, numbers, or on-screen text visible in this clip '
            'relevant to the question in 1-2 short sentences (say "Unrelated" if not shown).'
        )
        gp = build_generation_prompt(self.tok, f"{VIS_TOKEN}\n{qg_prompt}", int(ev_cpu.shape[1]))
        ids = torch.tensor([gp["input_ids"]], device=self.device)
        vis = torch.tensor([gp["vis_mask"]], device=self.device, dtype=torch.bool)
        emb = self.lm.get_input_embeddings()(ids)
        emb = emb.masked_scatter(vis.unsqueeze(-1), ev_cpu.to(device=self.device, dtype=emb.dtype))
        out = self.lm(inputs_embeds=emb, use_cache=True)
        nxt = int(out.logits[0, -1].argmax().item())
        if nxt in self.stop_ids:
            return ""
        gen = [nxt]
        p_len = int(ids.shape[1])
        if self.engine is not None and (p_len + max_tok) < (self.max_p_slots - 4):
            self.engine.load_kv_from_past(out.past_key_values, nxt)
            for _ in range(max_tok - 1):
                self.engine._graph.replay()
                tid = int(self.engine.tok_id_buf.item())
                if tid in self.stop_ids:
                    break
                gen.append(tid)
        else:
            kv = out.past_key_values
            cur = nxt
            for _ in range(max_tok - 1):
                o = self.lm(input_ids=torch.tensor([[cur]], device=self.device), past_key_values=kv, use_cache=True)
                kv = o.past_key_values
                cur = int(o.logits[0, -1].argmax().item())
                if cur in self.stop_ids:
                    break
                gen.append(cur)
        return self.tok.decode(gen, skip_special_tokens=True).strip()

    @torch.no_grad()
    def build_structural_probe(
        self,
        evs_cpu: List[torch.Tensor],
        t_spans: List[Tuple[float, float]],
        question: str,
        options: Sequence[str],
    ) -> Tuple[str, Optional[str]]:
        ql = question.lower()
        if ("order in which" in ql) or ("①" in question):
            items = re.findall(r"[①②③④⑤⑥][^\n①②③④⑤⑥]+", question)
            if items:
                lines = ["Detected peak appearance timestamps across the video:"]
                for it in items:
                    it_s = np.array([self.score_yesno_head(ev, f"Event: {it.strip()}") for ev in evs_cpu])
                    pk = int(np.argmax(it_s))
                    lines.append(
                        f"  {it.strip()} -> peaks at [{_fmt_time(t_spans[pk][0])}-{_fmt_time(t_spans[pk][1])}] (score={it_s[pk]:+.1f})"
                    )
                return "\n" + "\n".join(lines), "ordering"
        elif ("not " in ql) and any(w in ql for w in ("involved", "mentioned", "shown", "appear", "correct")):
            lines = ["Visual presence check per choice across all segments:"]
            for oi, otxt in enumerate(options):
                os_c = np.array([self.score_yesno_head(ev, f"Does the clip show or mention: {otxt}") for ev in evs_cpu])
                pk = int(np.argmax(os_c))
                lines.append(
                    f"  Choice {LETTERS[oi]} ({str(otxt)[:40]}): max_score={os_c[pk]:+.1f} at [{_fmt_time(t_spans[pk][0])}-{_fmt_time(t_spans[pk][1])}]"
                )
            return "\n" + "\n".join(lines), "negation"
        return "", None

    @torch.no_grad()
    def choose_with_context(
        self, ev_cpu: torch.Tensor, ctx_txt: str, question: str, options: Sequence[str]
    ) -> Tuple[int, np.ndarray]:
        if ctx_txt:
            user_txt = f"{VIS_TOKEN}\n{ctx_txt}\n\n{mc_prompt(question, options)}"
        else:
            user_txt = f"{VIS_TOKEN}\n{mc_prompt(question, options)}"
        ex = build_scoring_example(self.tok, user_txt, int(ev_cpu.shape[1]))
        ids = torch.tensor([ex["input_ids"]], device=self.device)
        lab = torch.tensor([ex["labels"]], device=self.device)
        vis = torch.tensor([ex["vis_mask"]], device=self.device, dtype=torch.bool)
        emb = self.lm.get_input_embeddings()(ids)
        emb = emb.masked_scatter(vis.unsqueeze(-1), ev_cpu.to(device=self.device, dtype=emb.dtype))
        last = self.lm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        sel = lab[:, 1:] != IGNORE_ID
        lg = self.lm.lm_head(last[:, :-1][sel]).float()
        sc = lg[0, letter_ids(self.tok, len(options))].cpu().numpy().astype(np.float64)
        return int(np.argmax(sc)), sc

    @torch.no_grad()
    def answer_qa(
        self,
        pool: Dict[str, Any],
        question: str,
        options: Sequence[str],
        gold_idx: Optional[int] = None,
        top_k: int = 4,
        use_c3_coarse_k: Optional[int] = None,
        compute_oracle: bool = False,
    ) -> Dict[str, Any]:
        ev_ov = pool["ev_ov"]
        evs_cpu: List[torch.Tensor] = pool["evs_cpu"]
        t_spans: List[Tuple[float, float]] = pool["t_spans"]
        n_c = len(evs_cpu)
        opts_txt = " ".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))
        q_yn = f"Question: {question}\nChoices: {opts_txt}"

        # Overview raw baseline (C1)
        p_ov_raw, _ = self.choose_with_context(ev_ov, "", question, options)

        # ---- Stage 1: Cross-Clip Retrieval (`Yes/No` head, optionally pre-filtered by aligned C3-KV J2!) ----
        t1_0 = time.perf_counter()
        c3_scan_ms = 0.0
        h0_rb_ms = 0.0
        if use_c3_coarse_k is not None and pool.get("h0") is not None and self.c3_adapter is not None:
            ranked_c3, _, c3_scan_ms, h0_rb_ms = self.c3_adapter._scan_clips_j2(pool["h0"], question, options)
            cand_set = [int(u) - 1 for u, _ in ranked_c3[:use_c3_coarse_k] if 1 <= int(u) <= n_c]
            # Pad deterministically if probe layers yielded < use_c3_coarse_k unique units
            if len(cand_set) < min(use_c3_coarse_k, n_c):
                step = max(1, n_c // max(1, use_c3_coarse_k))
                for ci in range(0, n_c, step):
                    if ci not in cand_set and len(cand_set) < use_c3_coarse_k:
                        cand_set.append(ci)
            cand_idx = sorted(set(cand_set))
        else:
            cand_idx = list(range(n_c))

        yns = np.full((n_c,), -1e9, dtype=np.float64)
        for ci in cand_idx:
            yns[ci] = self.score_yesno_head(evs_cpu[ci], q_yn)
        t_stage1_ms = (time.perf_counter() - t1_0) * 1000.0

        # Optional per-clip oracle / R@1 / R@4 audit (does NOT influence predictions!)
        oracle_ok = None
        r1_hit = None
        r4_hit = None
        solvable_clips = None
        if compute_oracle and gold_idx is not None:
            clip_ok = [p_ov_raw == gold_idx]
            for ci in range(n_c):
                pc, _ = self.choose_with_context(evs_cpu[ci], "", question, options)
                clip_ok.append(pc == gold_idx)
            oracle_ok = bool(any(clip_ok))
            solvable_clips = bool(any(clip_ok[1:]))
            if solvable_clips:
                ord_all = list(np.argsort(-yns))
                r1_hit = bool(clip_ok[1 + int(ord_all[0])])
                r4_hit = bool(any(clip_ok[1 + int(i)] for i in ord_all[:top_k]))

        top4 = sorted(list(int(x) for x in np.argsort(-yns)[: min(top_k, len(cand_idx))]))
        c_best = int(np.argmax(yns))

        # ---- Stage 2: Query-Guided Visual Notes on Top-4 + Structural Ordering/Negation Probe ----
        t2_0 = time.perf_counter()
        notes = []
        for ci in top4:
            note = self.extract_query_guided_note(evs_cpu[ci], question, max_tok=48)
            notes.append(f"Segment [{_fmt_time(t_spans[ci][0])}-{_fmt_time(t_spans[ci][1])}] (relevance={yns[ci]:+.1f}): {note}")
        struct_extra, struct_kind = self.build_structural_probe(evs_cpu, t_spans, question, options)
        ctx_qg = "Retrieved high-relevance segment observations:\n" + "\n".join(notes) + struct_extra
        t_stage2_ms = (time.perf_counter() - t2_0) * 1000.0

        # ---- Stage 3: Stitched 1,024-token In-Distribution Super-Clip + 3-View Zero-Parameter Fusion ----
        t3_0 = time.perf_counter()
        # Exact 1,024 tokens: 4 clips x 4 tubelets x 64 cells = 1,024 (or fallback stride if top_k!=4)
        stride_t = max(1, len(top4))
        ev_st4 = torch.cat([evs_cpu[ci][:, ::stride_t, :] for ci in top4], dim=1)[:, :1024, :]
        p_st4, sc_st4 = self.choose_with_context(ev_st4, ctx_qg, question, options)
        p_ovc, sc_ovc = self.choose_with_context(ev_ov, ctx_qg, question, options)
        p_c1, sc_c1 = self.choose_with_context(evs_cpu[c_best], ctx_qg, question, options)
        lp_fuse = _log_softmax(sc_st4) + _log_softmax(sc_ovc) + _log_softmax(sc_c1)
        p_fuse = int(np.argmax(lp_fuse))
        t_stage3_ms = (time.perf_counter() - t3_0) * 1000.0

        return {
            "pred_ov": int(p_ov_raw),
            "pred_st4": int(p_st4),
            "pred_ovc": int(p_ovc),
            "pred_c1c": int(p_c1),
            "pred_fuse": int(p_fuse),
            "top4_clips": top4,
            "best_clip": c_best,
            "top4_yn": [round(float(yns[i]), 3) for i in top4],
            "struct_kind": struct_kind,
            "oracle_16c": oracle_ok,
            "solvable_by_clips": solvable_clips,
            "r_at_1": r1_hit,
            "r_at_4": r4_hit,
            "t_stage1_ms": round(t_stage1_ms, 1),
            "t_stage2_ms": round(t_stage2_ms, 1),
            "t_stage3_ms": round(t_stage3_ms, 1),
            "t_total_ms": round(t_stage1_ms + t_stage2_ms + t_stage3_ms, 1),
            "c3_scan_ms": round(c3_scan_ms, 2),
            "h0_rollback_ms": round(h0_rb_ms, 4),
        }
