#!/usr/bin/env python3
"""Direction 10e/10f/10g: Zero-Training Dual-Gate Branching Memory Engine.

Orchestrates all native primitives without modifying pre-trained weights:
  1. Door 3 Structural Dual-Index (`recall_by_units`) + Ghost-Unit suppression +
     Contiguous multi-page extension (`E1`) + TOC/Front/Boilerplate Trap Detection (`G1`).
  2. Module XII Branching Rollback to post-prefill anchor H_0 + Module V-B
     Bipolar Vacuum Repulsion (`Vac_-`) & Orthogonal Dual-Vacuum Stitching (`Vac_+ / Vac_-`, `G2`).
  3. Door 1 Exact Phase-A On-Demand High-Resolution Visual Zoom-in (`E3` + `G3` dual-page compact Zoom).
  4. P1 Energy-Conserving Self-Phase-Locking Arbiter (`p1_lock`, `dir10g_g1/g2/g3`).
"""

from __future__ import annotations

import inspect
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pypdfium2 as pdfium
import torch

from sm120_fast_decode import ThreeDoorBlackwellFastSession
from three_door_qwen3_vl import ThreeDoorQwen3VLAdapter


_ABSTAIN_PHRASES = (
    "not answerable",
    "cannot be answered",
    "unanswerable",
    "not mentioned",
    "no information",
)
_FINE_VIS_RE = re.compile(
    r"(?i)(?:[%$]|\b(?:how many|how much|percentage|percent|proportion|amount|number of|what time|what color|colour|exact|cost|price|figure|chart|url|web address|phone|name of|millions?|thousands?|billions?|total|value|rate)\b)"
)
_TRAP_EXEMPT_RE = re.compile(
    r"(?i)(?:\b(?:table of contents|contents page|map index|subsidiaries|subsidiary|exhibit\s*\d+|trademark|cover page|first page|title page|published|author|publication date)\b|\bwhich page\b.*\brefers to\b)"
)
_MULTI_EVIDENCE_RE = re.compile(
    r"(?i)(?:\b(?:ratio|turnover|margin|return on|roa|roe|dpo|ebitda|conversion cycle|growth rate|percentage change|percent difference|percentage difference|difference between|compare|compared|comparison|average of|sum of|total of|combined|maps to|correspond to|respectively)\b|\bboth\b|\band the\b)"
)
_CALC_QUERY_RE = re.compile(
    r"(?i)\b(?:ratio|turnover|margin|return on|roa|roe|dpo|ebitda|conversion cycle|growth rate|percentage change|percent(?:age)? difference|difference between|average|sum of|total of|combined)\b"
)
_OFFSET_WORD_MAP = {"one": 1, "two": 2, "three": 3, "four": 4, "1": 1, "2": 2, "3": 3, "4": 4}


def _norm_consensus(s: str) -> str:
    return re.sub(r"[\s\$,%\"'`]+", "", str(s or "").strip().lower()).strip(".")


def _continuous_conf_energy(gs: Dict[str, Any]) -> float:
    """Smooth P1 joint log-energy combining full-sequence logprob and token-1 certainty."""
    lp = float(gs.get("mean_logprob", -5.0))
    fp = max(float(gs.get("first_prob", 1e-6)), 1e-6)
    return lp + 0.5 * math.log(fp)


def is_calculation_query(raw_query: str) -> bool:
    """Return True if query asks for multi-number financial/arithmetic calculation."""
    clean_q = strip_format_examples(raw_query).replace("_", " ")
    return bool(_CALC_QUERY_RE.search(clean_q))


def _build_concise_calc_prompt(raw_query: str) -> str:
    return (
        f"Question: {raw_query}\n"
        f"Be very concise (<= 4 lines): write only the exact numbers read from the page(s), "
        f"one arithmetic formula with result, then 'Final Answer: <short answer>' "
        f"(or 'Final Answer: Not answerable' if required values are not shown)."
    )


def _extract_final_calc_answer(txt: str) -> str:
    s = str(txt or "").strip()
    m = re.findall(r"(?i)final\s*answer\s*[:=]\s*([^\n]+)", s)
    if m:
        ans = m[-1].strip().strip("*").strip().rstrip(".")
        return ans if ans else s
    if "=" in s:
        m2 = re.findall(r"=\s*([\$]?-?\d[\d,\.]*%?)", s)
        if m2:
            return m2[-1].strip()
    return s


def is_abstain_pred(pred: str) -> bool:
    """Return True if prediction represents abstention / unanswerable."""
    p = str(pred or "").strip().lower()
    if not p:
        return True
    return any(ph in p for ph in _ABSTAIN_PHRASES)


def is_multi_evidence_query(raw_query: str) -> bool:
    """Return True if query likely requires cross-page evidence fusion or multi-table math."""
    clean_q = strip_format_examples(raw_query).replace("_", " ")
    return bool(_MULTI_EVIDENCE_RE.search(clean_q))


def extract_doc_structural_meta(pdf_path: str | Path) -> Dict[str, Any]:
    """Build lightweight Prefill structural metadata (TOC/cover/boilerplate) with zero label leakage."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    n_pg = len(pdf)
    front_limit = min(n_pg, max(6, int(n_pg * 0.10) + 2))
    toc_units: List[int] = []
    front_cover_units: List[int] = []
    boilerplate_units: List[int] = []
    page_num_counts: List[int] = []
    boil_re = re.compile(
        r"(?is)^\s*(?:table of contents\s+)?(?:exhibit\s+\d+(?:\.\d+)?|list of (?:significant |major )?subsidiaries|"
        r"major subsidiaries of the registrant|summary of trademarks|power of attorney|signatures\b)"
    )

    for i in range(n_pg):
        page = pdf[i]
        tp = page.get_textpage()
        txt = (tp.get_text_range() or "").strip()
        tp.close()
        page.close()
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        page_num_counts.append(len(re.findall(r"(?:\$\s*)?\d[\d,]*\.\d+|(?:\$\s*)?\d[\d,]{2,}|-?\d+(?:\.\d+)?%", txt)))

        if i < front_limit:
            tl = txt.lower()
            has_toc_hdr = bool(re.search(r"\b(table\s+of\s+contents|contents|index\s+to\s+financial)\b", tl[:800]))
            dotted = sum(1 for ln in lines if re.search(r"\.{4,}\s*\d+", ln))
            end_num = sum(1 for ln in lines if re.search(r"(\s{2,}|\.{2,}|[\t])\d{1,3}$", ln) or re.fullmatch(r"\d{1,3}", ln))
            item_lns = sum(
                1 for ln in lines if re.match(r"^(item\s+\d+[a-z]?\.?|part\s+[ivx]+|chapter\s+\d+|section\s+\d+|\d+\.\d+\s+[A-Z])", ln, re.I)
            )
            end_ratio = end_num / max(1, len(lines))
            is_toc = (
                (has_toc_hdr and (dotted >= 2 or item_lns >= 3 or end_num >= 6))
                or dotted >= 4
                or (item_lns >= 5 and end_num >= 4)
                or (len(lines) >= 12 and end_ratio >= 0.35 and end_num >= 8)
            )
            if is_toc:
                toc_units.append(i)

        if i == 0 and n_pg >= 40:
            num_tok_lines = sum(1 for ln in lines if len(re.findall(r"\$?\d[\d,\.]+%?", ln)) >= 3)
            if len(lines) <= 65 and num_tok_lines < 10 and (0 not in toc_units):
                front_cover_units.append(0)

        if n_pg >= 40 and boil_re.search(txt[:600]):
            boilerplate_units.append(i)

    pdf.close()
    return {
        "n_pages": n_pg,
        "toc_units": toc_units,
        "front_cover_units": front_cover_units,
        "boilerplate_units": boilerplate_units,
        "page_num_counts": page_num_counts,
        "doc_p90_nums": round(float(np.percentile(page_num_counts, 90)) if page_num_counts else 0.0, 2),
        "front_zone_limit": max(4, int(n_pg * 0.05)),
    }


def strip_format_examples(query_text: str) -> str:
    """Strip formatting instructions and example citations so regex only sees true query anchors."""
    return re.sub(
        r"(?is)(?:your answer should be formatted|format(?:ted)? as|please write the answer|please list[^.]*format|for example|e\.g\.).*$",
        "",
        str(query_text or ""),
    ).strip()


def parse_structural_unit_anchors(query_text: str, total_visual_units: int) -> Dict[str, Any]:
    """Parse explicit structural unit anchors (Page/Slide/Range/Ordinal) into 0-based unit IDs."""
    clean_q = strip_format_examples(query_text)
    n_u = max(0, int(total_visual_units))

    range_units: List[int] = []
    for m in re.finditer(r"(?i)\b(?:pages?|slides?|frames?)\s*(\d+)\s*(?:[-–—]|to)\s*(\d+)\b", clean_q):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= b <= n_u and (b - a + 1) <= 10:
            for k in range(a - 1, b):
                if k not in range_units:
                    range_units.append(k)

    single_units: List[int] = []
    is_slide_ref = False
    # Strip already-matched ranges so their endpoints are not re-parsed as singles
    no_range_q = re.sub(r"(?i)\b(?:pages?|slides?|frames?)\s*\d+\s*(?:[-–—]|to)\s*\d+\b", " ", clean_q)
    for m in re.finditer(r"(?i)\b(page|slide|frame)\s*#?\s*(\d+)\b", no_range_q):
        kind = m.group(1).lower()
        k = int(m.group(2))
        if 1 <= k <= n_u and (k - 1) not in single_units and len(single_units) < 4:
            single_units.append(k - 1)
            if kind == "slide":
                is_slide_ref = True

    # Generic relative offset anchors e.g. "Slide 27 and the slide two positions after it"
    for m in re.finditer(
        r"(?i)\b(page|slide|frame)\s*#?\s*(\d+)\s+and\s+the\s+(?:page|slide|frame)\s+"
        r"(one|two|three|four|1|2|3|4)\s+(?:positions?|pages?|slides?|frames?)\s+(after|before)\s+it\b",
        no_range_q,
    ):
        kind = m.group(1).lower()
        k = int(m.group(2))
        off = _OFFSET_WORD_MAP[m.group(3).lower()]
        k2 = (k + off) if m.group(4).lower() == "after" else (k - off)
        for u1b in (k, k2):
            if 1 <= u1b <= n_u and (u1b - 1) not in single_units and len(single_units) < 4:
                single_units.append(u1b - 1)
                if kind == "slide":
                    is_slide_ref = True

    ordinal_units: List[int] = []
    if n_u > 0:
        if re.search(r"(?i)\b(?:last|final)\s+(?:page|slide|frame)\b", clean_q):
            ordinal_units.append(n_u - 1)
        if re.search(r"(?i)\b(?:first|cover)\s+(?:page|slide|frame)\b", clean_q):
            if 0 not in ordinal_units:
                ordinal_units.append(0)

    is_exhaustive_list = bool(
        re.search(r"(?i)\b(?:all the pages|all pages|every page|which pages|list of pages|tell me all the pages)\b", clean_q)
    )

    return {
        "range_units": range_units,
        "single_units": single_units,
        "ordinal_units": ordinal_units,
        "is_slide_ref": is_slide_ref,
        "is_exhaustive_list": is_exhaustive_list,
    }


def extract_mentioned_pages(pred: str, total_visual_units: int) -> List[int]:
    """Extract 0-based unit IDs from 1-based page numbers mentioned in a prediction."""
    n_u = max(0, int(total_visual_units))
    out: List[int] = []
    seen = set()
    for m in re.finditer(r"(?i)\bpage\s*(\d+)\b", str(pred or "")):
        p = int(m.group(1))
        if 1 <= p <= n_u and (p - 1) not in seen:
            seen.add(p - 1)
            out.append(p - 1)
    return out


def _pick_vis_units(routing_stats: Dict[str, Any], limit: int = 3) -> List[int]:
    """Return top visual units (u >= 0) from routing telemetry."""
    tv = routing_stats.get("top_vis_units")
    if tv is not None:
        return [int(u) for u in tv if int(u) >= 0][:limit]
    return [int(u) for u in routing_stats.get("top_units", []) if int(u) >= 0][:limit]


@torch.no_grad()
def zoom_in_phase_a_answer(
    adapter: ThreeDoorQwen3VLAdapter,
    fast: ThreeDoorBlackwellFastSession,
    zoom_images: Sequence[Any],
    zoom_labels: Sequence[str],
    query_text: str,
    max_new_tokens: int = 48,
) -> Tuple[str, Dict[str, Any], float]:
    """Run clean Phase-A exact lossless forward over 1-2 high-res zoomed units."""
    t0 = time.perf_counter()
    content: List[Dict[str, Any]] = []
    for im, lbl in zip(zoom_images, zoom_labels):
        content.append({"type": "text", "text": f"[{lbl}] "})
        content.append({"type": "image", "image": im})
    content.append({"type": "text", "text": f"\nInspect the high-resolution view(s) carefully.\n{query_text}"})
    msgs = [{"role": "user", "content": content}]

    prep = adapter.prepare_multimodal_inputs(msgs, add_generation_prompt=True, vit_img_batch=len(zoom_images))
    st_z = adapter.init_state(with_guard=False)
    st_z, lg_z = adapter.prefill_prepared(
        prep, state=st_z, chunk_size=256, trigger_c3_recall=False, return_last_logits=True
    )
    pred_z, _, stats_z = fast.generate_from_logits(
        lg_z, st_z, max_new_tokens=max_new_tokens, guard_on=False, return_stats=True
    )
    if hasattr(fast, "restore_pinned_anchor_if_dirty"):
        fast.restore_pinned_anchor_if_dirty()
    stats_z["zoom_tokens"] = int(prep["input_ids"].shape[1])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    del st_z, prep
    return pred_z.strip(), stats_z, round(dt_ms, 2)


class DualGateBranchingEngine:
    """Zero-Training Dual-Gate Branching Memory orchestrator (progressive E1/E2/E3)."""

    def __init__(
        self,
        adapter: ThreeDoorQwen3VLAdapter,
        fast: ThreeDoorBlackwellFastSession,
        lambda_neg: float = 2.0,
        tau_neg: float = 0.70,
        arbiter_mode: str = "dir10e",
        lambda_neg_ortho: float = 0.50,
        ortho_tau_neg: float = 0.82,
        ortho_commit_mode: str = "pass2_shared_p1",
        use_zero_copy: bool = False,
        threshold_scale: float = 1.0,
    ) -> None:
        if arbiter_mode not in ("dir10e", "p1_lock", "dir10g_g1", "dir10g_g2", "dir10g_g3", "dir10h"):
            raise ValueError(f"Unsupported arbiter_mode: {arbiter_mode}")
        if ortho_commit_mode not in ("o1_direct", "pass2_shared_p1"):
            raise ValueError(f"Unsupported ortho_commit_mode: {ortho_commit_mode}")
        self.adapter = adapter
        self.fast = fast
        self.lambda_neg = float(lambda_neg)
        self.tau_neg = float(tau_neg)
        self.arbiter_mode = str(arbiter_mode)
        self.lambda_neg_ortho = float(lambda_neg_ortho)
        self.ortho_tau_neg = float(ortho_tau_neg)
        self.ortho_commit_mode = str(ortho_commit_mode)
        self.use_zero_copy = bool(use_zero_copy)
        self.threshold_scale = float(threshold_scale)
        self.zero_copy_branch_count = 0
        self.fallback_count = 0

    def _probe_clean_unit(
        self,
        pref_st,
        probe_query: str,
        exclude_units: Sequence[int],
        neg_vac_units: Sequence[int],
        query_agg_mode: str = "multi_token",
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Lightweight Pass-1 probe (no Pass-2, no decode) returning clean top visual units and Pass-1 bundle."""
        ov = {
            "return_pass1_only": True,
            "exclude_units": list(exclude_units),
            "neg_vac_units": list(neg_vac_units),
            "lambda_neg": self.lambda_neg,
            "tau_neg": self.tau_neg,
            "query_agg_mode": str(query_agg_mode),
        }
        sb = pref_st.branch_view(keep_guard=False) if self.use_zero_copy else pref_st.shallow_copy(keep_guard=False)
        self.adapter.prefill_text_query_suffix(
            probe_query, sb, chunk_size=256, trigger_c3_recall=True, return_last_logits=False, routing_overrides=ov
        )
        del sb
        p1_res = ov.get("_pass1_result") or {}
        gp = p1_res.get("global_prior")
        if gp is None or gp[0].numel() == 0:
            return [], p1_res
        gu, gs = gp
        vis_m = gu >= 0
        if not vis_m.any():
            return [], p1_res
        gu_v, gs_v = gu[vis_m], gs[vis_m]
        _, ti = torch.topk(gs_v, k=min(3, int(gu_v.numel())))
        return [int(gu_v[i].item()) for i in ti], p1_res

    @staticmethod
    def _call_render_zoom(render_zoom_fn, zoom_units: List[int], max_side: int):
        try:
            sig = inspect.signature(render_zoom_fn)
            if "max_side" in sig.parameters:
                return render_zoom_fn(zoom_units, max_side=max_side)
        except Exception:
            pass
        return render_zoom_fn(zoom_units)

    def _run_branch(
        self,
        pref_st,
        query_text: str,
        max_new_tokens: int,
        routing_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any], float]:
        if self.use_zero_copy:
            q_len_est = len(self.adapter.processor.tokenizer.encode(query_text, add_special_tokens=False)) + 16
            if (q_len_est + int(max_new_tokens)) <= (self.fast.flush_slack - 4):
                if not self.fast.is_anchor_pinned(pref_st):
                    if self.fast.has_pinned_anchor() and self.fast._pinned_anchor_id == id(pref_st):
                        self.fast.restore_pinned_anchor_if_dirty()
                    else:
                        self.fast.pin_anchor_h0(pref_st)
                t0 = time.perf_counter()
                self.fast.reset_to_anchor_h0(sync=False)
                sb = pref_st.branch_view(keep_guard=False)
                torch.cuda.synchronize(self.fast.device)
                t_rb = (time.perf_counter() - t0) * 1000.0
                sb, lg = self.adapter.prefill_text_query_suffix(
                    query_text,
                    sb,
                    chunk_size=256,
                    trigger_c3_recall=True,
                    return_last_logits=True,
                    routing_overrides=routing_overrides,
                )
                rs = sb.last_routing_stats or {}
                pred, _, gen_st = self.fast.generate_from_logits(
                    lg, sb, max_new_tokens=max_new_tokens, guard_on=False, return_stats=True, use_branch_delta=True
                )
                del sb
                self.zero_copy_branch_count += 1
                return pred.strip(), rs, gen_st, round(t_rb, 3)
            self.fallback_count += 1

        t0 = time.perf_counter()
        sb = pref_st.shallow_copy(keep_guard=False)
        t_rb = (time.perf_counter() - t0) * 1000.0
        sb, lg = self.adapter.prefill_text_query_suffix(
            query_text,
            sb,
            chunk_size=256,
            trigger_c3_recall=True,
            return_last_logits=True,
            routing_overrides=routing_overrides,
        )
        rs = sb.last_routing_stats or {}
        pred, _, gen_st = self.fast.generate_from_logits(
            lg, sb, max_new_tokens=max_new_tokens, guard_on=False, return_stats=True
        )
        if self.use_zero_copy and hasattr(self.fast, "restore_pinned_anchor_if_dirty"):
            self.fast.restore_pinned_anchor_if_dirty()
        del sb
        return pred.strip(), rs, gen_st, round(t_rb, 3)

    @torch.no_grad()
    def answer_progressive(
        self,
        pref_st,
        query_text: str,
        raw_query: str,
        total_visual_units: int,
        render_zoom_fn: Optional[Callable[[List[int]], Tuple[List[Any], List[str]]]] = None,
        max_new_tokens: int = 48,
        is_mc: bool = False,
        doc_struct_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute shared E1 -> E2 -> E3 progression with strict fast/slow gating."""
        t_total0 = time.perf_counter()
        if self.use_zero_copy and not self.fast.is_anchor_pinned(pref_st):
            if self.fast.has_pinned_anchor() and self.fast._pinned_anchor_id == id(pref_st):
                self.fast.restore_pinned_anchor_if_dirty()
            else:
                self.fast.pin_anchor_h0(pref_st)
        anchors = parse_structural_unit_anchors(raw_query, total_visual_units)
        explicit_single = (anchors["single_units"] + [u for u in anchors["ordinal_units"] if u not in anchors["single_units"]])[:2]
        explicit_range = anchors["range_units"]
        is_explicit_small = 1 <= len(explicit_single) <= 2 and not explicit_range
        used_direct_anchor = False

        # ------------------------------------------------------------------
        # Stage E1: Structural Dual-Index + Ghost-Fix + Contiguous Extension
        # ------------------------------------------------------------------
        b1_ov: Optional[Dict[str, Any]] = None
        if explicit_range:
            b1_ov = {"force_units": explicit_range, "force_top_k": min(4096, max(1536, len(explicit_range) * 700))}
            used_direct_anchor = True
        elif explicit_single:
            b1_ov = {"force_units": explicit_single, "force_top_k": 2048}
            used_direct_anchor = True

        pred1, rs1, gs1, rb1_ms = self._run_branch(pref_st, query_text, max_new_tokens, b1_ov)
        e1_pred, e1_rs, e1_gs = pred1, rs1, gs1
        rollback_ms_list: List[float] = [rb1_ms]
        n_hops = 1
        e1_extended = False

        # Contiguous Vac_+ boundary extension for exhaustive page-list questions (e.g. Macbook_air)
        if (not is_mc) and anchors["is_exhaustive_list"]:
            ext_units: List[int] = []
            mentioned = extract_mentioned_pages(pred1, total_visual_units)
            if len(mentioned) >= 2:
                lo_u = max(0, min(mentioned))
                hi_u = min(total_visual_units - 1, max(mentioned) + 2)
                ext_units = list(range(lo_u, min(total_visual_units, lo_u + 7, hi_u + 1)))
            elif len(_pick_vis_units(rs1, limit=5)) >= 2:
                vis_u = sorted(_pick_vis_units(rs1, limit=5))
                if vis_u[-1] - vis_u[0] <= 8:
                    lo_u = vis_u[0]
                    hi_u = min(total_visual_units - 1, vis_u[-1] + 2)
                    ext_units = list(range(lo_u, min(total_visual_units, lo_u + 7, hi_u + 1)))
            if ext_units:
                pred_ext, rs_ext, gs_ext, rb_ext = self._run_branch(
                    pref_st, query_text, max_new_tokens, {"force_units": ext_units, "force_top_k": 4096}
                )
                rollback_ms_list.append(rb_ext)
                n_hops += 1
                if not is_abstain_pred(pred_ext):
                    e1_pred, e1_rs, e1_gs = pred_ext, rs_ext, gs_ext
                    e1_extended = True

        # ------------------------------------------------------------------
        # Stage E2: Module XII Rollback + Vac_- Bipolar / Ortho Branching + Arbiter
        # ------------------------------------------------------------------
        e2_pred, e2_rs, e2_gs = e1_pred, e1_rs, e1_gs
        b2_ran = False
        b2_committed = False
        b2_pred = ""
        b2_rs: Dict[str, Any] = {}
        b2_gs: Dict[str, Any] = {}
        b2_mode = "none"
        hit_trap = False
        b2_skip_saved_ms = 0.0
        b2_ortho_overlap: Optional[float] = None
        b2_locked_units: List[int] = []
        b2_ortho_units: List[int] = []
        ortho_zoom_pair: List[int] = []
        case_b_repulse_u2: List[int] = []
        p1_true_none_locked = False
        double_none_locked = False
        p1_consensus_locked = False
        is_dir10g = self.arbiter_mode.startswith("dir10g_") or self.arbiter_mode == "dir10h"
        is_g2 = self.arbiter_mode in ("dir10g_g2", "dir10g_g3", "dir10h")
        is_g3 = self.arbiter_mode in ("dir10g_g3", "dir10h")
        is_10h = self.arbiter_mode == "dir10h"
        s = float(self.threshold_scale)

        if not is_dir10g:
            if self.arbiter_mode == "p1_lock" and (not is_mc) and is_abstain_pred(e1_pred) and (not used_direct_anchor):
                fp1_abs = float(e1_gs.get("first_prob", 0.0))
                lp1_abs = float(e1_gs.get("mean_logprob", -5.0))
                pz1_abs = float(e1_rs.get("peak_unit_z", 0.0))
                if (fp1_abs >= 0.85 and lp1_abs >= -0.06) or (pz1_abs < 3.0):
                    p1_true_none_locked = True

            if not is_mc:
                slide_uncertain = used_direct_anchor and anchors["is_slide_ref"] and (float(e1_gs.get("mean_logprob", 0.0)) < -0.35)
                low_sig_uncertain = (not used_direct_anchor) and (float(e1_rs.get("peak_unit_z", 0.0)) < 2.6) and (float(e1_gs.get("mean_logprob", 0.0)) < -0.30)
                need_b2 = (not p1_true_none_locked) and (is_abstain_pred(e1_pred) or slide_uncertain or low_sig_uncertain)
            else:
                mc_fp_thresh = 0.45 if self.arbiter_mode == "p1_lock" else 0.55
                need_b2 = float(e1_gs.get("first_prob", 1.0)) < mc_fp_thresh

            if need_b2 and (not e1_extended):
                excl_u = list(explicit_single) if used_direct_anchor else _pick_vis_units(e1_rs, limit=3)
                b2_ov = {
                    "exclude_units": excl_u,
                    "neg_vac_units": excl_u,
                    "lambda_neg": self.lambda_neg,
                    "tau_neg": self.tau_neg,
                }
                b2_pred, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, query_text, max_new_tokens, b2_ov)
                rollback_ms_list.append(rb2_ms)
                b2_ran = True
                b2_mode = "legacy"
                n_hops += 1

                if not is_mc:
                    pz2 = float(b2_rs.get("peak_unit_z", 0.0))
                    lp2 = float(b2_gs.get("mean_logprob", -5.0))
                    fp2 = float(b2_gs.get("first_prob", 0.0))
                    lp1 = float(e1_gs.get("mean_logprob", -5.0))
                    if is_abstain_pred(e1_pred):
                        fp_ok = True if self.arbiter_mode != "p1_lock" else (fp2 >= 0.70)
                        if (not is_abstain_pred(b2_pred)) and pz2 >= 3.0 and lp2 >= -0.35 and fp_ok:
                            e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                            b2_committed = True
                    else:
                        if (not is_abstain_pred(b2_pred)) and (lp2 > lp1 + 0.08):
                            e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                            b2_committed = True
                else:
                    fp1 = float(e1_gs.get("first_prob", 0.0))
                    fp2 = float(b2_gs.get("first_prob", 0.0))
                    pz1 = float(e1_rs.get("peak_unit_z", 0.0))
                    pz2 = float(b2_rs.get("peak_unit_z", 0.0))
                    if fp2 > fp1 + 0.15 and pz2 >= pz1 * 0.85:
                        e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                        b2_committed = True

                if (
                    self.arbiter_mode == "p1_lock"
                    and (not is_abstain_pred(e1_pred))
                    and (not is_abstain_pred(b2_pred))
                    and _norm_consensus(e1_pred) == _norm_consensus(b2_pred)
                    and _norm_consensus(e1_pred) != ""
                ):
                    p1_consensus_locked = True
        elif is_mc:
            # Video / Multi-Choice: preserve exact P1 Fast-Path (>= 96%) and zero-regression accuracy
            fp1 = float(e1_gs.get("first_prob", 1.0))
            pz1 = float(e1_rs.get("peak_unit_z", 0.0))
            if is_10h:
                e_mc_trig = math.log(max(fp1, 1e-6)) + 1.6 * pz1
                if (not e1_extended) and fp1 < 0.78 and e_mc_trig < (3.65 * s):
                    b2_ov = {"top_k_override": 3072, "min_slots": 3072}
                    b2_pred, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, query_text, max_new_tokens, b2_ov)
                    rollback_ms_list.append(rb2_ms)
                    b2_ran = True
                    b2_mode = "mc_temporal_expand"
                    n_hops += 1
                    fp2 = max(float(b2_gs.get("first_prob", 1e-6)), 1e-6)
                    log_gain = math.log(fp2 / max(fp1, 1e-6))
                    if log_gain > (0.12 * s) and math.log(fp2) >= (-0.43 * s):
                        e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                        b2_committed = True
                    if (
                        (not is_abstain_pred(e1_pred))
                        and (not is_abstain_pred(b2_pred))
                        and _norm_consensus(e1_pred) == _norm_consensus(b2_pred)
                        and _norm_consensus(e1_pred) != ""
                    ):
                        p1_consensus_locked = True
            elif (not is_10h) and fp1 < 0.45 and (not e1_extended):
                excl_u = list(explicit_single) if used_direct_anchor else _pick_vis_units(e1_rs, limit=3)
                b2_ov = {
                    "exclude_units": excl_u,
                    "neg_vac_units": excl_u,
                    "lambda_neg": self.lambda_neg,
                    "tau_neg": self.tau_neg,
                }
                b2_pred, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, query_text, max_new_tokens, b2_ov)
                rollback_ms_list.append(rb2_ms)
                b2_ran = True
                b2_mode = "mc_bipolar"
                n_hops += 1
                fp2 = float(b2_gs.get("first_prob", 0.0))
                pz2 = float(b2_rs.get("peak_unit_z", 0.0))
                if fp2 > fp1 + 0.15 and pz2 >= pz1 * 0.85:
                    e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                    b2_committed = True
                if (
                    (not is_abstain_pred(e1_pred))
                    and (not is_abstain_pred(b2_pred))
                    and _norm_consensus(e1_pred) == _norm_consensus(b2_pred)
                    and _norm_consensus(e1_pred) != ""
                ):
                    p1_consensus_locked = True
        else:
            # Dir 10g G1/G2/G3 Document Arbiter
            vis1 = _pick_vis_units(e1_rs, limit=5)
            pz1 = float(e1_rs.get("peak_unit_z", 0.0))
            fp1 = float(e1_gs.get("first_prob", 0.0))
            lp1 = float(e1_gs.get("mean_logprob", -5.0))
            exempt_q = bool(_TRAP_EXEMPT_RE.search(raw_query))
            struct = doc_struct_meta or {}
            toc_set = set(struct.get("toc_units", [])) if not exempt_q else set()
            boil_set = set(struct.get("boilerplate_units", [])) if not exempt_q else set()
            cov_set = set(struct.get("front_cover_units", [])) if not exempt_q else set()
            trap_set = toc_set | boil_set | cov_set
            front_lim = int(struct.get("front_zone_limit", max(4, total_visual_units // 20)))
            p_nums = struct.get("page_num_counts", [])
            doc_p90_nums = float(struct.get("doc_p90_nums", 0.0))
            is_multi_q = is_multi_evidence_query(raw_query)

            hit_toc = (not used_direct_anchor) and len(vis1) > 0 and (vis1[0] in toc_set)
            front_prose_trap = (
                is_g2
                and (not used_direct_anchor)
                and (not exempt_q)
                and (total_visual_units >= 60)
                and len(vis1) > 0
                and (0 < vis1[0] < front_lim)
                and (doc_p90_nums >= 35.0)
                and (0 <= vis1[0] < len(p_nums))
                and (p_nums[vis1[0]] <= 0.35 * doc_p90_nums)
                and (is_multi_q or bool(_FINE_VIS_RE.search(raw_query)))
            )
            g2_trap = (
                is_g2
                and (not used_direct_anchor)
                and len(vis1) > 0
                and (
                    (vis1[0] in (toc_set | boil_set))
                    or ((vis1[0] in cov_set) and (not is_abstain_pred(e1_pred)))
                    or front_prose_trap
                )
            )
            # In G1, only treat TOC pages as hard traps so None guard stays 100% intact (20/24).
            hit_trap = g2_trap if is_g2 else hit_toc

            g0_true_none = is_abstain_pred(e1_pred) and (not used_direct_anchor) and ((fp1 >= 0.85 and lp1 >= -0.06) or (pz1 < 3.0))
            g0_need_b2 = (not e1_extended) and (not g0_true_none) and (
                is_abstain_pred(e1_pred)
                or (used_direct_anchor and anchors["is_slide_ref"] and lp1 < -0.35)
                or ((not used_direct_anchor) and pz1 < 2.6 and lp1 < -0.30)
            )
            e1_scan_est_ms = float(e1_rs.get("pass1_ms", 0.0)) + float(e1_rs.get("pass2_ms", 0.0))

            if (not hit_trap) and (not used_direct_anchor) and is_abstain_pred(e1_pred):
                if is_10h:
                    if (pz1 < 3.0 * s) or (_continuous_conf_energy(e1_gs) >= -0.080 * s):
                        p1_true_none_locked = True
                else:
                    if (fp1 >= 0.85 and lp1 >= -0.06) or (pz1 < 3.0):
                        p1_true_none_locked = True

            want_ortho = bool(is_g2 and (not used_direct_anchor) and (not e1_extended) and g2_trap)
            want_repulse = bool(
                (not used_direct_anchor)
                and (not e1_extended)
                and (not p1_true_none_locked)
                and (
                    hit_trap
                    or (is_abstain_pred(e1_pred) and pz1 < 3.5)
                    or ((not is_abstain_pred(e1_pred)) and pz1 < 2.6 and lp1 < -0.30 and ((not is_10h) or float(e1_gs.get("first_log_odds", 0.0)) < (1.5 * s)))
                )
            )

            if not (want_ortho or want_repulse):
                if (
                    (not used_direct_anchor)
                    and (not e1_extended)
                    and (not p1_true_none_locked)
                    and is_abstain_pred(e1_pred)
                    and (3.5 <= pz1 < 6.5)
                ):
                    rep_cands, _ = self._probe_clean_unit(
                        pref_st, query_text, vis1[:3], vis1[:3], query_agg_mode="amax"
                    )
                    if rep_cands:
                        case_b_repulse_u2 = [int(rep_cands[0])]
                    if g0_need_b2:
                        b2_skip_saved_ms = round(float(e1_rs.get("pass2_ms", 0.0)), 2)
                elif g0_need_b2:
                    b2_skip_saved_ms = round(e1_scan_est_ms, 2)
            else:
                toc_refs = extract_mentioned_pages(e1_pred, total_visual_units)[:3] if hit_toc else []
                trap_excl = sorted(trap_set | set(vis1[:3] if hit_trap else vis1[:1]))

                if toc_refs and (not want_ortho):
                    b2_ov = {"force_units": toc_refs, "force_top_k": min(2048, max(1536, len(toc_refs) * 1024))}
                    b2_mode = "g1_toc_anchor"
                    b2_pred, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, query_text, max_new_tokens, b2_ov)
                    rollback_ms_list.append(rb2_ms)
                    b2_ran = True
                    n_hops += 1
                    b2_top = _pick_vis_units(b2_rs, limit=1) or toc_refs[:1]
                    if vis1 and b2_top:
                        b2_ortho_overlap = self.adapter.compute_unit_ortho_overlap(pref_st, vis1[0], b2_top[0])
                elif want_ortho:
                    hint = self.adapter.generate_residual_hint(
                        self.fast, raw_query, "", max_new_tokens=16
                    )
                    probe_q = f"{raw_query} Section/Table hints: {hint}" if hint else raw_query
                    clean_cands, p1_res = self._probe_clean_unit(
                        pref_st, probe_q, trap_excl, trap_excl[:4], query_agg_mode="multi_token"
                    )
                    rem_vis = [u for u in vis1 if u not in trap_excl]
                    if toc_refs:
                        u_1 = toc_refs[0]
                    else:
                        u_1 = clean_cands[0] if clean_cands else (rem_vis[0] if rem_vis else vis1[0])
                    fused_ortho_prior, ortho_cands, clean_pz = self.adapter.select_ortho_partner_from_pass1(
                        pref_st, p1_res, u_1, self.lambda_neg_ortho, self.ortho_tau_neg
                    )
                    u_2 = ortho_cands[0] if ortho_cands else (
                        clean_cands[1] if len(clean_cands) > 1 and clean_cands[1] != u_1 else None
                    )
                    is_calc_q = is_calculation_query(raw_query)
                    if self.ortho_commit_mode == "o1_direct" and u_2 is not None:
                        b2_ov = {
                            "force_units": [int(u_1), int(u_2)],
                            "force_top_k": 1536,
                            "override_peak_unit_z": clean_pz,
                            "locked_units": [int(u_1)],
                            "ortho_units_override": [int(x) for x in ortho_cands[:3]] or [int(u_2)],
                        }
                    else:
                        ortho_excl = [u for u in trap_excl if u != u_1] if g2_trap else []
                        b2_ov = {
                            "locked_units": [int(u_1)],
                            "locked_budget_ratio": 0.50,
                            "ortho_split": True,
                            "ortho_tau_neg": self.ortho_tau_neg,
                            "exclude_units": ortho_excl if ortho_excl else None,
                            "neg_vac_units": ortho_excl if ortho_excl else None,
                            "lambda_neg": self.lambda_neg_ortho,
                            "query_agg_mode": "multi_token",
                            "precomputed_global_prior": p1_res.get("global_prior"),
                            "precomputed_p1_collect": p1_res,
                            "top_k_override": 1536,
                        }
                    b2_mode = "g2_ortho_dual_vacuum"
                    b2_q = _build_concise_calc_prompt(raw_query) if is_calc_q else query_text
                    b2_tok = max(max_new_tokens, 160) if is_calc_q else max_new_tokens
                    b2_pred_raw, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, b2_q, b2_tok, b2_ov)
                    b2_pred = _extract_final_calc_answer(b2_pred_raw) if is_calc_q else b2_pred_raw
                    rollback_ms_list.append(rb2_ms)
                    b2_ran = True
                    n_hops += 1
                    b2_locked_units = [int(u_1)]
                    b2_ortho_units = [int(u) for u in b2_rs.get("ortho_units", [])]
                    if not b2_ortho_units:
                        b2_ortho_units = [int(u) for u in _pick_vis_units(b2_rs, limit=3) if int(u) != int(u_1)][:2]
                    if b2_ortho_units:
                        u_2_eff = b2_ortho_units[0]
                        b2_ortho_overlap = self.adapter.compute_unit_ortho_overlap(pref_st, u_1, u_2_eff)
                        ortho_zoom_pair = [int(u_1), int(u_2_eff)]
                    else:
                        ortho_zoom_pair = [int(u_1)]
                else:
                    # G1 Stop-the-Bleeding repulse (matching G0 amax query scoring when not hitting TOC)
                    excl_u = sorted(set(vis1[:3]) | (toc_set if hit_toc else set()))
                    b2_ov = {
                        "exclude_units": excl_u,
                        "neg_vac_units": excl_u[:4],
                        "lambda_neg": self.lambda_neg,
                        "tau_neg": self.tau_neg,
                        "query_agg_mode": "multi_token" if hit_toc else "amax",
                    }
                    b2_mode = "g1_repulse"
                    b2_pred, b2_rs, b2_gs, rb2_ms = self._run_branch(pref_st, query_text, max_new_tokens, b2_ov)
                    rollback_ms_list.append(rb2_ms)
                    b2_ran = True
                    n_hops += 1
                    b2_top = _pick_vis_units(b2_rs, limit=1)
                    if vis1 and b2_top:
                        b2_ortho_overlap = self.adapter.compute_unit_ortho_overlap(pref_st, vis1[0], b2_top[0])

                pz2 = float(b2_rs.get("peak_unit_z", 0.0))
                lp2 = float(b2_gs.get("mean_logprob", -5.0))
                fp2 = float(b2_gs.get("first_prob", 0.0))
                is_calc_b2 = (b2_mode == "g2_ortho_dual_vacuum") and is_calculation_query(raw_query)

                if is_abstain_pred(e1_pred) and is_abstain_pred(b2_pred):
                    if b2_mode == "g2_ortho_dual_vacuum":
                        if is_g3:
                            if (pz2 < 2.0) and (not g2_trap):
                                double_none_locked = True
                        elif (not (pz1 >= 3.5 and not g2_trap)) and (not (pz2 >= 3.5 and not g2_trap)):
                            double_none_locked = True
                    else:
                        if max(pz1, pz2) < 3.5:
                            double_none_locked = True

                if not double_none_locked:
                    if b2_mode == "g2_ortho_dual_vacuum":
                        if is_abstain_pred(e1_pred):
                            ok_conf = (lp2 >= -0.45) if is_calc_b2 else (pz2 >= 1.8 and lp2 >= -0.45 and fp2 >= 0.65)
                            if (not is_abstain_pred(b2_pred)) and ok_conf:
                                e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                                b2_committed = True
                        elif g2_trap:
                            if (not is_abstain_pred(b2_pred)) and lp2 >= -0.55:
                                e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                                b2_committed = True
                        else:
                            if (not is_abstain_pred(b2_pred)) and (lp2 >= lp1 - 0.10 or (fp2 >= 0.70 and fp1 < 0.75) or (is_calc_b2 and lp2 >= -0.35)):
                                e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                                b2_committed = True
                    elif is_abstain_pred(e1_pred):
                        if (not is_abstain_pred(b2_pred)) and pz2 >= 3.0 and lp2 >= -0.35 and fp2 >= 0.70:
                            e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                            b2_committed = True
                    elif hit_trap:
                        if (not is_abstain_pred(b2_pred)) and pz2 >= 2.8 and lp2 >= -0.35:
                            e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                            b2_committed = True
                    else:
                        if (not is_abstain_pred(b2_pred)) and (lp2 > lp1 + 0.08):
                            e2_pred, e2_rs, e2_gs = b2_pred, b2_rs, b2_gs
                            b2_committed = True

                if (
                    (not hit_trap)
                    and (not is_abstain_pred(e1_pred))
                    and (not is_abstain_pred(b2_pred))
                    and _norm_consensus(e1_pred) == _norm_consensus(b2_pred)
                    and _norm_consensus(e1_pred) != ""
                ):
                    p1_consensus_locked = True

        # ------------------------------------------------------------------
        # Stage E3: Door 1 On-Demand High-Res Phase-A Visual Zoom-in
        # ------------------------------------------------------------------
        e3_pred, e3_rs, e3_gs = e2_pred, e2_rs, e2_gs
        zoom_ran = False
        zoom_committed = False
        hysteresis_escalated = False
        zoom_ms = 0.0
        zoom_units: List[int] = []
        zoom_pred = ""
        zoom_gs: Dict[str, Any] = {}

        if (
            render_zoom_fn is not None
            and (not anchors["is_exhaustive_list"])
            and (not p1_true_none_locked)
            and (not double_none_locked)
            and (not p1_consensus_locked)
        ):
            if not is_mc:
                pz_best = max(float(e1_rs.get("peak_unit_z", 0.0)), float(b2_rs.get("peak_unit_z", 0.0)))
                case_a = is_explicit_small
                case_b = is_abstain_pred(e2_pred) and (pz_best >= (3.0 * s if is_10h else 3.5))
                case_c = (not is_abstain_pred(e2_pred)) and (
                    float(e2_gs.get("mean_logprob", 0.0)) < -0.22 or float(e2_gs.get("first_prob", 1.0)) < 0.72
                )
                e2_lp_d = float(e2_gs.get("mean_logprob", 0.0))
                if is_10h:
                    e_fine = e2_lp_d - 0.08 * max(0.0, pz_best - 3.0 * s)
                    case_d = (
                        (pz_best >= 3.0 * s)
                        and (e2_lp_d < -0.10 * s)
                        and (e_fine < -0.15 * s)
                        and (not is_abstain_pred(e2_pred))
                        and bool(_FINE_VIS_RE.search(raw_query))
                    )
                else:
                    case_d = (
                        (self.arbiter_mode == "p1_lock" and pz_best >= 5.0 and e2_lp_d < -0.05)
                        and (not is_abstain_pred(e2_pred))
                        and bool(_FINE_VIS_RE.search(raw_query))
                    )
                b2_settled_clean = (
                    is_dir10g
                    and (b2_mode == "g2_ortho_dual_vacuum")
                    and b2_committed
                    and (not is_abstain_pred(e2_pred))
                    and float(e2_gs.get("mean_logprob", -5.0)) >= -0.22
                )
                if b2_settled_clean:
                    case_a = case_b = case_c = case_d = case_ortho = False
                    need_zoom = False
                else:
                    case_ortho = (
                        is_g2
                        and len(ortho_zoom_pair) >= 1
                        and (
                            (is_g3 and (is_abstain_pred(e2_pred) or float(e2_gs.get("mean_logprob", -5.0)) < -0.22))
                            or ((not is_abstain_pred(e2_pred)) and (float(e2_gs.get("mean_logprob", 0.0)) < -0.08 or bool(_FINE_VIS_RE.search(raw_query))))
                        )
                    )
                    need_zoom = case_a or case_b or case_c or case_d or case_ortho
            else:
                case_a = case_b = case_c = case_d = case_ortho = False
                mc_zoom_thresh = 0.45 if (self.arbiter_mode == "p1_lock" or is_dir10g) else 0.55
                need_zoom = float(e2_gs.get("first_prob", 1.0)) < mc_zoom_thresh

            if need_zoom:
                if not is_mc and case_a:
                    zoom_units = list(explicit_single)
                elif not is_mc and is_dir10g and len(ortho_zoom_pair) >= 1 and (case_ortho or g2_trap):
                    if is_g3 and float(b2_rs.get("peak_unit_z", 0.0)) < 2.2:
                        zoom_units = list(ortho_zoom_pair[:1])
                    else:
                        zoom_units = list(ortho_zoom_pair[:2])
                elif not is_mc and is_dir10g and hit_trap and b2_ran:
                    zoom_units = _pick_vis_units(b2_rs, limit=2)
                elif not is_mc and case_b:
                    dom_ok = (not is_10h) or (float(e1_rs.get("top_vis_z_gap", 0.0)) >= 1.2 * s)
                    pz_single_thr = (5.5 * s) if is_10h else 6.5
                    if is_dir10g and (not b2_ran) and (float(e1_rs.get("peak_unit_z", 0.0)) >= pz_single_thr) and dom_ok:
                        zoom_units = _pick_vis_units(e1_rs, limit=1)
                    else:
                        u1 = _pick_vis_units(e1_rs, limit=1)
                        u2 = _pick_vis_units(b2_rs, limit=1) if b2_ran else list(case_b_repulse_u2)
                        zoom_units = []
                        for u in u1 + u2 + _pick_vis_units(e1_rs, limit=2):
                            if u not in zoom_units and len(zoom_units) < 2:
                                zoom_units.append(u)
                else:
                    src_rs = (
                        b2_rs
                        if (b2_ran and (hit_trap or float(b2_rs.get("peak_unit_z", 0.0)) > float(e1_rs.get("peak_unit_z", 0.0))))
                        else e1_rs
                    )
                    zoom_units = _pick_vis_units(src_rs, limit=2)

                if zoom_units:
                    zoom_max_side = 1568 if len(zoom_units) <= 1 else 1288
                    z_imgs, z_lbls = self._call_render_zoom(render_zoom_fn, zoom_units, max_side=zoom_max_side)
                    if z_imgs:
                        use_calc_zoom = (not is_mc) and is_g3 and (not case_a) and is_calculation_query(raw_query) and (case_ortho or g2_trap or case_b)
                        z_q = _build_concise_calc_prompt(raw_query) if use_calc_zoom else query_text
                        z_tok = max(max_new_tokens, 160) if use_calc_zoom else max_new_tokens
                        zoom_pred_raw, zoom_gs, zoom_ms = zoom_in_phase_a_answer(
                            self.adapter, self.fast, z_imgs, z_lbls, z_q, max_new_tokens=z_tok
                        )
                        is_calc_z = use_calc_zoom or (is_dir10g and ("=" in zoom_pred_raw) and is_calculation_query(raw_query))
                        zoom_pred = _extract_final_calc_answer(zoom_pred_raw) if is_calc_z else zoom_pred_raw
                        zoom_ran = True
                        n_hops += 1

                        if not is_mc:
                            z_lp = float(zoom_gs.get("mean_logprob", -5.0))
                            z_fp = float(zoom_gs.get("first_prob", 0.0))
                            e2_lp = float(e2_gs.get("mean_logprob", -5.0))
                            cot_eq_ok = ("=" in zoom_pred_raw) and (z_lp >= -0.20)
                            if case_a:
                                if is_abstain_pred(e2_pred) and (not is_abstain_pred(zoom_pred)) and (self.arbiter_mode == "p1_lock" or is_dir10g) and (not cot_eq_ok) and (z_fp < 0.70 or z_lp < -0.35):
                                    pass
                                elif not anchors["is_slide_ref"]:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                                elif (not is_abstain_pred(zoom_pred)) or is_abstain_pred(e2_pred):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_ortho or (is_dir10g and hit_trap):
                                weak_override = is_abstain_pred(e2_pred) and ((z_lp < -0.40) if is_calc_z else (z_fp < 0.70 or z_lp < -0.35))
                                if (not is_abstain_pred(zoom_pred)) and (not weak_override) and (
                                    is_abstain_pred(e2_pred) or hit_trap or (z_lp >= e2_lp - 0.05) or is_calc_z
                                ):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_b:
                                if is_10h:
                                    if (not is_abstain_pred(zoom_pred)) and (_continuous_conf_energy(zoom_gs) >= -0.38 * s):
                                        e3_pred, e3_gs = zoom_pred, zoom_gs
                                        zoom_committed = True
                                    elif (
                                        (not zoom_committed)
                                        and (len(zoom_units) == 1)
                                        and (not is_abstain_pred(zoom_pred))
                                        and (_continuous_conf_energy(zoom_gs) >= -0.75 * s)
                                    ):
                                        rep_cands = list(case_b_repulse_u2)
                                        if not rep_cands:
                                            rep_cands, _ = self._probe_clean_unit(
                                                pref_st, query_text, vis1[:3], vis1[:3], query_agg_mode="amax"
                                            )
                                        esc_units: List[int] = []
                                        for u in zoom_units + rep_cands + _pick_vis_units(e1_rs, limit=3):
                                            if u not in esc_units and len(esc_units) < 2:
                                                esc_units.append(u)
                                        if len(esc_units) >= 2:
                                            z2_imgs, z2_lbls = self._call_render_zoom(render_zoom_fn, esc_units, max_side=1288)
                                            if z2_imgs:
                                                z2_raw, z2_gs, z2_ms = zoom_in_phase_a_answer(
                                                    self.adapter, self.fast, z2_imgs, z2_lbls, z_q, max_new_tokens=z_tok
                                                )
                                                is_calc_z2 = use_calc_zoom or ("=" in z2_raw and is_calculation_query(raw_query))
                                                z2_pred = _extract_final_calc_answer(z2_raw) if is_calc_z2 else z2_raw
                                                zoom_ms = round(float(zoom_ms) + float(z2_ms), 2)
                                                zoom_units = esc_units
                                                zoom_pred = z2_pred
                                                zoom_gs = z2_gs
                                                hysteresis_escalated = True
                                                n_hops += 1
                                                if (not is_abstain_pred(z2_pred)) and (_continuous_conf_energy(z2_gs) >= -0.38 * s):
                                                    e3_pred, e3_gs = z2_pred, z2_gs
                                                    zoom_committed = True
                                else:
                                    fp_req = 0.70 if (self.arbiter_mode == "p1_lock" or is_dir10g) else 0.0
                                    if (not is_abstain_pred(zoom_pred)) and z_lp >= -0.35 and z_fp >= fp_req:
                                        e3_pred, e3_gs = zoom_pred, zoom_gs
                                        zoom_committed = True
                            elif case_c:
                                if (not is_abstain_pred(zoom_pred)) and (z_lp > e2_lp):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_d:
                                if is_10h:
                                    if (not is_abstain_pred(zoom_pred)) and (z_lp > e2_lp) and (_continuous_conf_energy(zoom_gs) >= -0.30 * s):
                                        e3_pred, e3_gs = zoom_pred, zoom_gs
                                        zoom_committed = True
                                else:
                                    if (not is_abstain_pred(zoom_pred)) and (z_lp > e2_lp) and (z_fp >= 0.75):
                                        e3_pred, e3_gs = zoom_pred, zoom_gs
                                        zoom_committed = True
                        else:
                            if self.arbiter_mode == "p1_lock" or is_dir10g:
                                best_prev_fp = max(float(e1_gs.get("first_prob", 0.0)), float(b2_gs.get("first_prob", 0.0)) if b2_ran else 0.0)
                                if float(zoom_gs.get("first_prob", 0.0)) > best_prev_fp + 0.15:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            else:
                                if float(zoom_gs.get("first_prob", 0.0)) > float(e2_gs.get("first_prob", 0.0)) + 0.12:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True

        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
        if p1_true_none_locked or double_none_locked:
            path_tag = "fast_true_none_lock"
        elif p1_consensus_locked:
            path_tag = "slow_b2_consensus"
        elif not zoom_ran and not b2_ran and not e1_extended:
            path_tag = "fast_anchor" if used_direct_anchor else "fast_semantic"
        elif zoom_ran:
            path_tag = "slow_zoom"
        elif b2_ran:
            if b2_mode == "g2_ortho_dual_vacuum":
                path_tag = "slow_ortho"
            elif b2_mode == "mc_temporal_expand":
                path_tag = "slow_temporal_expand"
            else:
                path_tag = "slow_bipolar"
        else:
            path_tag = "slow_contiguous"

        return {
            "e1": {"pred": e1_pred, "routing": e1_rs, "gen_stats": e1_gs},
            "e2": {"pred": e2_pred, "routing": e2_rs, "gen_stats": e2_gs},
            "e3": {"pred": e3_pred, "routing": e3_rs, "gen_stats": e3_gs},
            "telemetry": {
                "path": path_tag,
                "n_hops": n_hops,
                "used_direct_anchor": used_direct_anchor,
                "e1_extended": e1_extended,
                "e1_pred": e1_pred,
                "hit_trap": hit_trap,
                "b2_mode": b2_mode,
                "b2_ran": b2_ran,
                "b2_committed": b2_committed,
                "b2_pred": b2_pred,
                "b2_skip_saved_ms": b2_skip_saved_ms,
                "b2_ortho_overlap": b2_ortho_overlap,
                "b2_locked_units": b2_locked_units,
                "b2_ortho_units": b2_ortho_units,
                "zoom_ran": zoom_ran,
                "zoom_committed": zoom_committed,
                "hysteresis_escalated": hysteresis_escalated,
                "zoom_pred": zoom_pred,
                "zoom_units": zoom_units,
                "zoom_ms": zoom_ms,
                "zoom_tokens": zoom_gs.get("zoom_tokens", 0),
                "rollback_ms_list": rollback_ms_list,
                "mean_rollback_ms": round(sum(rollback_ms_list) / max(1, len(rollback_ms_list)), 3),
                "total_ms": total_ms,
            },
        }
