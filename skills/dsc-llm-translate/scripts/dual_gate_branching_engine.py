#!/usr/bin/env python3
"""Direction 10e: Zero-Training Dual-Gate Branching Memory Engine.

Orchestrates all 5 native primitives without modifying pre-trained weights:
  1. Door 3 Structural Dual-Index (`recall_by_units`) + Ghost-Unit suppression +
     Contiguous multi-page extension (`E1`).
  2. Module XII Branching Rollback to post-prefill anchor H_0 + Module V-B
     Bipolar Vacuum Repulsion (`Vac_-`) & Confidence Arbiter (`E2`).
  3. Door 1 Exact Phase-A On-Demand High-Resolution Visual Zoom-in (`E3`).
  4. Fast/Slow Confidence Gate so high-confidence queries exit in 1 hop.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    r"(?i)(?:%|\b(?:how many|percentage|percent|amount|number of|what time|what color|colour|exact|cost|price|figure|chart|url|web address|phone|name of)\b)"
)


def _norm_consensus(s: str) -> str:
    return re.sub(r"[\s\$,%\"'`]+", "", str(s or "").strip().lower()).strip(".")


def is_abstain_pred(pred: str) -> bool:
    """Return True if prediction represents abstention / unanswerable."""
    p = str(pred or "").strip().lower()
    if not p:
        return True
    return any(ph in p for ph in _ABSTAIN_PHRASES)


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
    ) -> None:
        if arbiter_mode not in ("dir10e", "p1_lock"):
            raise ValueError(f"Unsupported arbiter_mode: {arbiter_mode}")
        self.adapter = adapter
        self.fast = fast
        self.lambda_neg = float(lambda_neg)
        self.tau_neg = float(tau_neg)
        self.arbiter_mode = str(arbiter_mode)

    def _run_branch(
        self,
        pref_st,
        query_text: str,
        max_new_tokens: int,
        routing_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any], float]:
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
    ) -> Dict[str, Any]:
        """Execute shared E1 -> E2 -> E3 progression with strict fast/slow gating."""
        t_total0 = time.perf_counter()
        anchors = parse_structural_unit_anchors(raw_query, total_visual_units)
        explicit_single = (anchors["single_units"] + [u for u in anchors["ordinal_units"] if u not in anchors["single_units"]])[:2]
        explicit_range = anchors["range_units"]
        is_explicit_small = len(explicit_single) in (1, 2) and not explicit_range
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
        # Stage E2: Module XII Rollback + Vac_- Bipolar Branching + Arbiter
        # ------------------------------------------------------------------
        e2_pred, e2_rs, e2_gs = e1_pred, e1_rs, e1_gs
        b2_ran = False
        b2_committed = False
        b2_pred = ""
        b2_rs: Dict[str, Any] = {}
        b2_gs: Dict[str, Any] = {}
        p1_true_none_locked = False
        p1_consensus_locked = False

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

        # ------------------------------------------------------------------
        # Stage E3: Door 1 On-Demand High-Res Phase-A Visual Zoom-in
        # ------------------------------------------------------------------
        e3_pred, e3_rs, e3_gs = e2_pred, e2_rs, e2_gs
        zoom_ran = False
        zoom_committed = False
        zoom_ms = 0.0
        zoom_units: List[int] = []
        zoom_pred = ""
        zoom_gs: Dict[str, Any] = {}

        if (
            render_zoom_fn is not None
            and (not anchors["is_exhaustive_list"])
            and (not p1_true_none_locked)
            and (not p1_consensus_locked)
        ):
            if not is_mc:
                pz_best = max(float(e1_rs.get("peak_unit_z", 0.0)), float(b2_rs.get("peak_unit_z", 0.0)))
                case_a = is_explicit_small
                case_b = is_abstain_pred(e2_pred) and (pz_best >= 3.5)
                case_c = (not is_abstain_pred(e2_pred)) and (
                    float(e2_gs.get("mean_logprob", 0.0)) < -0.22 or float(e2_gs.get("first_prob", 1.0)) < 0.72
                )
                case_d = (
                    self.arbiter_mode == "p1_lock"
                    and (not is_abstain_pred(e2_pred))
                    and (pz_best >= 5.0)
                    and (float(e2_gs.get("mean_logprob", 0.0)) < -0.05)
                    and bool(_FINE_VIS_RE.search(raw_query))
                )
                need_zoom = case_a or case_b or case_c or case_d
            else:
                case_a = case_b = case_c = case_d = False
                mc_zoom_thresh = 0.45 if self.arbiter_mode == "p1_lock" else 0.55
                need_zoom = float(e2_gs.get("first_prob", 1.0)) < mc_zoom_thresh

            if need_zoom:
                if not is_mc and case_a:
                    zoom_units = list(explicit_single)
                elif not is_mc and case_b:
                    u1 = _pick_vis_units(e1_rs, limit=1)
                    u2 = _pick_vis_units(b2_rs, limit=1) if b2_ran else []
                    zoom_units = []
                    for u in u1 + u2 + _pick_vis_units(e1_rs, limit=2):
                        if u not in zoom_units and len(zoom_units) < 2:
                            zoom_units.append(u)
                else:
                    src_rs = b2_rs if (b2_ran and float(b2_rs.get("peak_unit_z", 0.0)) > float(e1_rs.get("peak_unit_z", 0.0))) else e1_rs
                    zoom_units = _pick_vis_units(src_rs, limit=2)

                if zoom_units:
                    z_imgs, z_lbls = render_zoom_fn(zoom_units)
                    if z_imgs:
                        zoom_pred, zoom_gs, zoom_ms = zoom_in_phase_a_answer(
                            self.adapter, self.fast, z_imgs, z_lbls, query_text, max_new_tokens=max_new_tokens
                        )
                        zoom_ran = True
                        n_hops += 1

                        if not is_mc:
                            z_lp = float(zoom_gs.get("mean_logprob", -5.0))
                            z_fp = float(zoom_gs.get("first_prob", 0.0))
                            e2_lp = float(e2_gs.get("mean_logprob", -5.0))
                            if case_a:
                                if is_abstain_pred(e2_pred) and (not is_abstain_pred(zoom_pred)) and self.arbiter_mode == "p1_lock" and (z_fp < 0.70 or z_lp < -0.35):
                                    pass  # Rule 2 energy-conserving commit lock blocks weak non-abstain override
                                elif not anchors["is_slide_ref"]:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                                elif (not is_abstain_pred(zoom_pred)) or is_abstain_pred(e2_pred):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_b:
                                fp_req = 0.70 if self.arbiter_mode == "p1_lock" else 0.0
                                if (not is_abstain_pred(zoom_pred)) and z_lp >= -0.35 and z_fp >= fp_req:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_c:
                                if (not is_abstain_pred(zoom_pred)) and (z_lp > e2_lp):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            elif case_d:
                                if (not is_abstain_pred(zoom_pred)) and (z_lp > e2_lp) and (z_fp >= 0.75):
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                        else:
                            if self.arbiter_mode == "p1_lock":
                                best_prev_fp = max(float(e1_gs.get("first_prob", 0.0)), float(b2_gs.get("first_prob", 0.0)) if b2_ran else 0.0)
                                if float(zoom_gs.get("first_prob", 0.0)) > best_prev_fp + 0.15:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True
                            else:
                                if float(zoom_gs.get("first_prob", 0.0)) > float(e2_gs.get("first_prob", 0.0)) + 0.12:
                                    e3_pred, e3_gs = zoom_pred, zoom_gs
                                    zoom_committed = True

        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
        if p1_true_none_locked:
            path_tag = "fast_true_none_lock"
        elif p1_consensus_locked:
            path_tag = "slow_b2_consensus"
        elif not zoom_ran and not b2_ran and not e1_extended:
            path_tag = "fast_anchor" if used_direct_anchor else "fast_semantic"
        elif zoom_ran:
            path_tag = "slow_zoom"
        elif b2_ran:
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
                "b2_ran": b2_ran,
                "b2_committed": b2_committed,
                "b2_pred": b2_pred,
                "zoom_ran": zoom_ran,
                "zoom_committed": zoom_committed,
                "zoom_pred": zoom_pred,
                "zoom_units": zoom_units,
                "zoom_ms": zoom_ms,
                "zoom_tokens": zoom_gs.get("zoom_tokens", 0),
                "rollback_ms_list": rollback_ms_list,
                "mean_rollback_ms": round(sum(rollback_ms_list) / max(1, len(rollback_ms_list)), 3),
                "total_ms": total_ms,
            },
        }
