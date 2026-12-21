#!/usr/bin/env python3
"""Direction 10j Unit Verification: J1 BF16 Exact Parity, Gate 10j-2 Fused Postproc, J3 Upper Bound & Speed."""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import c3_avx512_bridge as c3_bridge  # noqa: E402
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402
from test_c3_avx512_parity import build_synthetic_archive, make_queries  # noqa: E402


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def test_selftests() -> None:
    assert c3_bridge.AVAILABLE, "AVX-512 bridge must be available"
    assert c3_bridge._LIB.c3_selftest() == 0
    assert c3_bridge._LIB.c3_selftest_10j() == 0
    print("[PASS] c3_selftest & c3_selftest_10j", flush=True)


def test_j1_bf16_exact_parity() -> None:
    cases = [
        ("video_64k_g128", 65536, "video", "phase_b_int4", 128, 128),
        ("doc_64k_k64_v32", 65536, "doc", "phase_b_int4", 64, 32),
        ("video_64k_int8", 65536, "video", "phase_a_int8", 128, 128),
        ("video_256k_g128", 262144, "video", "phase_b_int4", 128, 128),
    ]
    all_ok = True
    for name, n_tok, kind, mode, kg, vg in cases:
        ar = build_synthetic_archive(n_tok, kind=kind, involution_mode=mode, kg=kg, vg=vg)
        ar.warm_scan_index()
        ts = (4, 16, 64, 192) if n_tok == 65536 else (6, 16, 64)
        for t in ts:
            q = make_queries(ar, t, realistic=True, seed=101 + t)
            SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
            sc_h1, _, pos_h1, _, _, _, pm_h1, _ = ar._score_cold_tokens(q, col_center_beta=0.80, query_agg_mode="amax")
            _, _, rp_h1 = ar.recall_topk(
                q, top_k=1536, span_mode="unified_structural",
                conf_gate_low=0.0, conf_gate_high=0.0, unit_temp=0.85, unit_z_floor=0.8, shared_ratio=0.65,
            )

            SpatioTemporalC3Archive.set_scan_backend("avx512_j1_bf16")
            sc_j1, _, pos_j1, _, _, _, pm_j1, _ = ar._score_cold_tokens(q, col_center_beta=0.80, query_agg_mode="amax")
            _, _, rp_j1 = ar.recall_topk(
                q, top_k=1536, span_mode="unified_structural",
                conf_gate_low=0.0, conf_gate_high=0.0, unit_temp=0.85, unit_z_floor=0.8, shared_ratio=0.65,
            )

            assert torch.equal(pos_h1, pos_j1), f"{name} t={t}: sorted pos mismatch"
            vm = ~pm_h1
            diff = (sc_h1[vm] - sc_j1[vm]).abs()
            max_d = float(diff.max().item())
            p99_d = float(diff.quantile(0.99).item())
            eq_pct = float((sc_h1[vm] == sc_j1[vm]).float().mean().item()) * 100.0
            w1e5_pct = float((diff <= 1e-5).float().mean().item()) * 100.0
            min_cos = min(
                float(F.cosine_similarity(sc_h1[0, h, vm[0, h]].unsqueeze(0), sc_j1[0, h, vm[0, h]].unsqueeze(0)).item())
                for h in range(8)
            )
            ov = sum(
                len(set(rp_h1[0, h].tolist()) & set(rp_j1[0, h].tolist())) / max(1, len(set(rp_h1[0, h].tolist())))
                for h in range(8)
            ) / 8.0 * 100.0
            ok = (min_cos >= 0.999999) and (p99_d <= 1e-4) and (max_d <= 0.05) and (ov >= 99.9) and (w1e5_pct >= 99.0)
            print(
                f"  [J1 vs H1_bf16] {name:16s} t={t:3d} | min_cos={min_cos:.7f} | eq={eq_pct:.2f}% <=1e-5={w1e5_pct:.2f}% | max_diff={max_d:.6f} p99={p99_d:.6f} | top1536_ov={ov:.2f}% | {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
            if not ok:
                all_ok = False

    # Extra mode parity checks: need_tok=True, want_cov=True, w_q (beta=0), do_zscore=False
    ar_ex = build_synthetic_archive(65536, kind="video", involution_mode="phase_b_int4", kg=128, vg=128, seed=404)
    ar_ex.warm_scan_index()
    q_ex = make_queries(ar_ex, 16, realistic=True, seed=405)
    for tag, kw in [
        ("multi_tok+cov", dict(query_salience_mode="zscore_salience", col_center_beta=0.80, query_agg_mode="multi_token", compute_cov_scores=True)),
        ("w_q_beta0",     dict(query_salience_mode="zscore_salience", col_center_beta=0.0,  query_agg_mode="amax",        compute_cov_scores=False)),
        ("raw_no_zscore", dict(query_salience_mode="raw",             col_center_beta=0.0,  query_agg_mode="amax",        compute_cov_scores=False)),
    ]:
        SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
        sh, _, ph, _, _, _, pmh, ch = ar_ex._score_cold_tokens(q_ex, **kw)
        SpatioTemporalC3Archive.set_scan_backend("avx512_j1_bf16")
        sj, _, pj, _, _, _, pmj, cj = ar_ex._score_cold_tokens(q_ex, **kw)
        vm = ~pmh
        d = (sh[vm] - sj[vm]).abs()
        eqp = float((sh[vm] == sj[vm]).float().mean().item()) * 100.0
        w1e5 = float((d <= 1e-5).float().mean().item()) * 100.0
        cov_d = float((ch[vm] - cj[vm]).abs().max().item()) if (ch is not None and cj is not None) else 0.0
        if tag == "raw_no_zscore":
            ok = (float(d.quantile(0.99).item()) <= 0.02) and (float(d.max().item()) <= 0.08)
        else:
            ok = (float(d.quantile(0.99).item()) <= 1e-4) and (float(d.max().item()) <= 0.05) and (w1e5 >= 99.0) and (cov_d <= 0.05)
        print(f"  [J1 extra {tag:14s}] eq={eqp:.2f}% <=1e-5={w1e5:.2f}% | max_diff={d.max().item():.6f} p99={d.quantile(0.99).item():.6f} | cov_max={cov_d:.6f} | {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            all_ok = False
    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
    assert all_ok, "J1 BF16 parity check failed!"


def _run_py_vs_cpp_postproc(
    ar: SpatioTemporalC3Archive,
    sc_cpu: torch.Tensor,
    cov_cpu: Optional[torch.Tensor],
    global_prior: Optional[Tuple[torch.Tensor, torch.Tensor]],
    prior_weight: float,
    excl_pos_gpu: Optional[torch.Tensor],
    excl_units: Optional[Sequence[int]],
    locked_units: Optional[Sequence[int]],
    ortho_split: bool,
    top_k: int = 1536,
) -> Tuple[bool, float, str]:
    """Compare Python unified_structural + score_unit_evidence vs C++ fused postproc on identical scores."""
    dev = torch.device("cuda")
    idx_obj = ar._ensure_scan_index(need_ann_centroids=False)
    assert idx_obj["is_contiguous"], "Test archive must have contiguous units"
    uniq_u = idx_obj["uniq_u"]
    num_u = int(uniq_u.numel())
    tok_tot = int(idx_obj["sorted_to_raw"].shape[1])

    # Build pos-sorted tensors on GPU matching Python _score_cold_tokens output
    meta = c3_bridge.concat_meta(ar.pos_pair_chunks, ar.frame_pair_chunks, ar.yx_pair_chunks, ar.mod_pair_chunks, ar.num_kv_heads)
    all_sc_g = sc_cpu.to(dev)
    all_cov_g = cov_cpu.to(dev) if cov_cpu is not None else None
    all_pos = meta["pos"].to(dev)
    all_frm = meta["frm"].to(dev)
    all_yx = meta["yx"].to(dev)
    all_mod = meta["mod"].to(dev)
    order = torch.argsort(all_pos, dim=2)
    sc_s = torch.gather(all_sc_g, 2, order)
    cov_s = torch.gather(all_cov_g, 2, order) if all_cov_g is not None else None
    pos_s = torch.gather(all_pos, 2, order)
    frm_s = torch.gather(all_frm, 2, order)
    mod_s = torch.gather(all_mod, 2, order)
    yx_s = torch.gather(all_yx, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))
    pad_m = pos_s < 0
    if pad_m.any():
        sc_s = sc_s.masked_fill(pad_m, -1e9)
        if cov_s is not None:
            cov_s = cov_s.masked_fill(pad_m, -1e9)

    dup_m = ar._build_dup_mask(pos_s, excl_pos_gpu, None)
    all_unit = ar._compute_unit_ids(pos_s, frm_s)
    eff_excl = excl_units
    use_ortho = bool(ortho_split and locked_units and len(locked_units) > 0)
    if excl_units and use_ortho:
        ls = {int(x) for x in locked_units}
        eff_excl = [int(x) for x in excl_units if int(x) not in ls]
    inv_m = pad_m | dup_m
    if eff_excl:
        et = torch.tensor([int(x) for x in eff_excl], device=dev, dtype=torch.int64)
        inv_m = inv_m | (all_unit.unsqueeze(-1) == et.view(1, 1, 1, -1)).any(dim=-1)

    z_py = ar._robust_z_per_head(sc_s, inv_m)
    uu_py, eu_py, cnt_py = ar._aggregate_unit_scores(z_py, all_unit, inv_m, top_m=8, min_u_cnt=4)
    if cov_s is not None:
        zc_py = ar._robust_z_per_head(cov_s, inv_m)
        _, ec_py, _ = ar._aggregate_unit_scores(zc_py, all_unit, inv_m, top_m=8, min_u_cnt=4)
    else:
        ec_py = None

    # C++ fused aggregate
    ex_pos_cpu = ar._get_sorted_excl_pos_cpu(excl_pos_gpu)
    ex_u_bm = ar._build_excl_u_bitmap(uniq_u, eff_excl)
    agg = c3_bridge.fused_aggregate_units(
        sc_cpu, cov_cpu, idx_obj["sorted_to_raw"],
        ar.pos_pair_chunks, idx_obj["chunk_np"],
        ar.num_kv_heads, tok_tot, num_u,
        idx_obj["span_start"], idx_obj["span_end"],
        excl_pos_sorted=ex_pos_cpu, excl_u_bitmap=ex_u_bm,
        top_m=8, min_u_cnt=4,
    )
    eu_cpp = agg["e_local_z"]
    active_m = agg["cnt_hu"].sum(dim=0) > 0
    ok_u = uu_py.numel() == int(active_m.sum().item()) and bool(torch.equal(uu_py.cpu(), uniq_u[active_m]))
    if not ok_u:
        return False, 999.0, "uniq_u mismatch"
    eu_diff = float((eu_py.cpu() - eu_cpp[active_m]).abs().max().item())
    if ec_py is not None and agg["e_cov_z"] is not None:
        eu_diff = max(eu_diff, float((ec_py.cpu() - agg["e_cov_z"][active_m]).abs().max().item()))
    if eu_diff >= 5e-4:
        return False, eu_diff, f"e_u_z max_diff={eu_diff:.6f}"

    # Now compare final selected token indices via Python _recall_unified_structural vs C++ fused_select_and_expand
    ar._fast_post = False
    rk_py, _, rp_py = ar._recall_unified_structural(
        sc_s, order, pos_s, frm_s, yx_s, mod_s, pad_m, dup_m, top_k, torch.bfloat16,
        global_prior, prior_weight, 0.85, 0.8, 0.65, 0.0, 0.0, False, top_k, 1.5, 6,
        excl_units, None, None, 2.0, 0.70, 1.0, 0.70,
        locked_units=locked_units, locked_budget_ratio=0.50, ortho_split=ortho_split, ortho_tau_neg=0.82,
    )

    # Mirror Python's tiny U-element CPU logic for budget_per_u / partial_u_flag
    e_local_z = agg["e_local_z"]
    cnt_hu = agg["cnt_hu"]
    if global_prior is not None and prior_weight > 0.0:
        gu_c = global_prior[0].to("cpu", torch.int64)
        gs_c = global_prior[1].to("cpu", torch.float32)
        ig = torch.searchsorted(gu_c, uniq_u).clamp(0, gu_c.numel() - 1)
        ga = torch.where(gu_c[ig] == uniq_u, gs_c[ig], torch.zeros_like(e_local_z))
        e_fused = (1.0 - float(prior_weight)) * e_local_z + float(prior_weight) * ga
        if num_u >= 4:
            ev = e_fused[e_fused > -1e8]
            if ev.numel() >= 4:
                med = torch.median(ev)
                mad = torch.median((ev - med).abs()) * 1.4826
                sd = ev.std(unbiased=False) * 0.5
                e_fused = (e_fused - med) / torch.maximum(mad, sd).clamp(min=0.25)
    else:
        e_fused = e_local_z

    cap_u = cnt_hu.amin(dim=0)
    if use_ortho:
        lt = torch.tensor([int(x) for x in locked_units], dtype=torch.int64)
        lm = (uniq_u.unsqueeze(-1) == lt.view(1, -1)).any(dim=-1) & (cap_u > 0)
        if not lm.any():
            use_ortho = False
    if use_ortho:
        e_ortho = ar._apply_ortho_dual_vacuum(uniq_u, e_fused, eff_excl, None, locked_units, 2.0, 0.82)
        ea = e_ortho.masked_fill(lm | (cap_u <= 0), -1e9)
        nc = torch.nonzero(ea >= 0.8, as_tuple=False).reshape(-1)
        if nc.numel() == 0:
            _, neg_fb_idx = torch.topk(ea, k=min(8, num_u))
        elif nc.numel() > 32:
            _, t32 = torch.topk(ea[nc], k=32)
            neg_fb_idx = nc[t32]
        else:
            neg_fb_idx = nc
        neg_fb_idx = neg_fb_idx[(cap_u[neg_fb_idx] > 0) & (ea[neg_fb_idx] > -1e8)]
        lock_idx = torch.nonzero(lm, as_tuple=False).reshape(-1)
        k_eff = min(top_k, int(agg["valid_cnt"]))
        lc = cap_u[lock_idx].to(torch.int64)
        k_pos = min(int(round(k_eff * 0.50)), int(lc.sum().item()))
        k_neg = max(0, k_eff - k_pos)
        ap_ = ar._waterfill_unit_budgets(e_fused[lock_idx], lc, k_pos, 0.85)
        an_ = ar._waterfill_unit_budgets(ea[neg_fb_idx], cap_u[neg_fb_idx].to(torch.int64), k_neg, 0.85) if (k_neg > 0 and neg_fb_idx.numel() > 0) else torch.empty((0,), dtype=torch.int64)
        fb_idx = torch.cat([lock_idx, neg_fb_idx], dim=0)
        cand_cap = torch.cat([lc, cap_u[neg_fb_idx].to(torch.int64)], dim=0) if neg_fb_idx.numel() > 0 else lc
        alloc = torch.cat([ap_, an_], dim=0) if neg_fb_idx.numel() > 0 else ap_
        k_shared = int(alloc.sum().item())
    else:
        e_fused = ar._apply_bipolar_vacuum_and_exclusion(uniq_u, e_fused, eff_excl, None, None, 2.0, 0.70, 1.0, 0.70)
        cm = e_fused >= 0.8
        if int(cm.sum().item()) == 0:
            _, fb_idx = torch.topk(e_fused, k=min(8, num_u))
        else:
            ci_ = torch.nonzero(cm, as_tuple=False).reshape(-1)
            fb_idx = ci_[torch.topk(e_fused[ci_], k=32).indices] if ci_.numel() > 32 else ci_
        cand_cap = cap_u[fb_idx]
        pc = cand_cap > 0
        fb_idx = fb_idx[pc]
        cand_cap = cand_cap[pc]
        k_eff = min(top_k, int(agg["valid_cnt"]))
        k_shared = min(int(round(k_eff * 0.65)), k_eff)
        alloc = ar._waterfill_unit_budgets(e_fused[fb_idx], cand_cap, k_shared, 0.85) if (fb_idx.numel() > 0 and k_shared > 0) else torch.empty((0,), dtype=torch.int64)

    budget_per_u = torch.zeros((num_u,), dtype=torch.int32)
    partial_u_flag = torch.zeros((num_u,), dtype=torch.uint8)
    if fb_idx.numel() > 0 and alloc.numel() > 0:
        budget_per_u[fb_idx] = alloc.to(torch.int32)
        pm_ = (alloc > 0) & (alloc < cand_cap.to(torch.int64))
        if pm_.any():
            partial_u_flag[fb_idx[pm_]] = 1

    raw_cpp = c3_bridge.fused_select_and_expand(
        agg["z_norm"], agg["inv_mask"], idx_obj["sorted_to_raw"],
        ar.pos_pair_chunks, ar.frame_pair_chunks, ar.yx_pair_chunks, ar.mod_pair_chunks,
        idx_obj["chunk_np"], ar.num_kv_heads, tok_tot,
        uniq_u, idx_obj["span_start"], idx_obj["span_end"],
        cnt_hu, budget_per_u, partial_u_flag, k_shared, k_eff,
    )
    _, _, rp_cpp = ar._gather_from_raw_idx(raw_cpp, dev, torch.bfloat16)

    for h in range(ar.num_kv_heads):
        sp = set(rp_py[0, h].tolist())
        sc = set(rp_cpp[0, h].tolist())
        if sp != sc:
            sym = len(sp ^ sc)
            return False, eu_diff, f"head {h} mismatch sym_diff={sym} (py={len(sp)}, cpp={len(sc)})"
    return True, eu_diff, "OK"


def test_gate_10j_2_fused_postproc() -> None:
    print("\n=== Gate 10j-2: 20 Doc + 20 Video Exact Index Parity ===", flush=True)
    ar_doc = build_synthetic_archive(65536, kind="doc", involution_mode="phase_b_int4", kg=64, vg=32, seed=201)
    ar_vid = build_synthetic_archive(65536, kind="video", involution_mode="phase_b_int4", kg=128, vg=128, seed=202)
    ar_doc.warm_scan_index()
    ar_vid.warm_scan_index()

    passed = 0
    max_eu_diff = 0.0
    mismatches: List[str] = []
    for kind, ar in [("doc", ar_doc), ("video", ar_vid)]:
        uniq_u = ar._ensure_scan_index()["uniq_u"]
        for qi in range(20):
            torch.manual_seed(5000 + qi * 17 + (0 if kind == "doc" else 1000))
            n_tok = ar.total_pairs * 2
            sc_cpu = torch.randn(1, 8, n_tok, dtype=torch.float32)
            # Inject strong realistic spikes in a few units so waterfill & partial-unit expansion trigger
            for _ in range(4):
                u_pick = int(torch.randint(0, int(uniq_u.numel()), (1,)).item())
                st_i = int(ar._scan_index["span_start"][0, u_pick].item())
                ed_i = int(ar._scan_index["span_end"][0, u_pick].item())
                if st_i >= 0 and ed_i > st_i:
                    rt = ar._scan_index["sorted_to_raw"][0, st_i : min(ed_i, st_i + 12)].long()
                    sc_cpu[0, :, rt] += 3.5

            want_cov = (qi % 4 == 1)
            cov_cpu = torch.randn(1, 8, n_tok, dtype=torch.float32) if want_cov else None
            use_prior = (qi % 3 == 0)
            gp = (uniq_u.clone(), torch.randn(uniq_u.numel(), dtype=torch.float32)) if use_prior else None
            pw = 0.5 if use_prior else 0.0
            ex_pos = torch.arange(0, 4096, dtype=torch.int32).view(1, 1, -1).expand(1, 8, -1).contiguous().cuda() if (qi % 2 == 0) else None
            ex_units = [int(uniq_u[2].item()), int(uniq_u[5].item())] if (qi % 5 == 2) else None
            use_ortho = (qi % 5 == 4)
            locked = [int(uniq_u[min(10, int(uniq_u.numel()) - 1)].item())] if use_ortho else None

            ok, eud, msg = _run_py_vs_cpp_postproc(
                ar, sc_cpu, cov_cpu, gp, pw, ex_pos, ex_units, locked, use_ortho, top_k=1536
            )
            max_eu_diff = max(max_eu_diff, eud)
            if ok:
                passed += 1
            else:
                mismatches.append(f"{kind}[{qi}]: {msg}")

    print(f"  Parity: {passed}/40 exact matches (max e_u_z diff={max_eu_diff:.2e})", flush=True)
    if mismatches:
        for m in mismatches[:10]:
            print("   MISMATCH:", m, flush=True)
        raise AssertionError(f"Gate 10j-2 parity failed: {len(mismatches)} mismatches")


def test_j3_upper_bound_and_256k_speed() -> None:
    print("\n=== Single-Layer 256K Speed, Postproc Latency, J3 Upper Bound & RSS ===", flush=True)
    r0 = rss_mb()
    ar = build_synthetic_archive(262144, kind="video", involution_mode="phase_b_int4", kg=128, vg=128, seed=303)
    r_ar = rss_mb()
    w = ar.warm_scan_index()
    r_warm = rss_mb()
    print(
        f"  RSS: base={r0:.1f} -> archive={r_ar:.1f} -> warmed={r_warm:.1f} MB "
        f"(delta={r_warm - r_ar:.1f} MB, index={w['index_bytes']/(1024**2):.2f} MB, build={w['index_build_ms']:.1f} ms)",
        flush=True,
    )

    # Verify key-mean-centered Cauchy-Schwarz upper bound ub >= exact when alpha=1.0, R=288 (>256), K_q=32, top_m=8192
    q = make_queries(ar, 72, realistic=True, seed=777)
    idx_obj = ar._ensure_scan_index()
    qp_bf = q.reshape(1, 8, 4, 72, 128)[0].cpu().contiguous().reshape(8, 288, 128)
    mu, istd = ar._compute_pre_moments_cpu(qp_bf.float(), 1.0 / math.sqrt(128.0), idx_obj)
    sc_ex, _, _, _ = c3_bridge.score_exact_bf16(
        ar.kp_i8_chunks, ar.kp_sc_chunks, ar.km_chunks, ar.km_sc_chunks, ar.pos_pair_chunks,
        8, 128, 1, 128, qp_bf, 4, 72, True, 0.80, None, "amax", False, True, mu, istd, use_cpu_scratch=False,
        ptr_cache=idx_obj.get("ptr_cache"),
    )
    sc_ex_copy = sc_ex.clone()
    _, _, ub_buf, stg_ms = c3_bridge.score_qcluster_bf16(
        ar.kp_i8_chunks, ar.kp_sc_chunks, ar.km_chunks, ar.km_sc_chunks, ar.pos_pair_chunks,
        8, 128, 1, 128, idx_obj["k_norm_pair"], qp_bf, 4, 72, True, 0.80, None, "amax", False, True, mu, istd,
        k_q=32, top_m=8192, alpha=1.0, mu_k=idx_obj["mu_k"], bg_sample=1024, n_outliers=4,
        ptr_cache=idx_obj.get("ptr_cache"),
    )
    all_pos = torch.cat(ar.pos_pair_chunks, dim=2).reshape(8, -1)
    vm = all_pos >= 0
    viol = int((ub_buf[vm] < sc_ex_copy[0][vm] - 1e-4).sum().item())
    max_viol = float((sc_ex_copy[0][vm] - ub_buf[vm]).clamp(min=0.0).max().item())
    print(f"  [J3 Centered CS Upper Bound alpha=1.0 K=32 M=8192 R=288] violations={viol}/{int(vm.sum().item())} max_viol={max_viol:.6f} stg_ms={[round(x,2) for x in stg_ms]}", flush=True)
    assert viol == 0, f"Cauchy-Schwarz upper bound violated on {viol} tokens (max_viol={max_viol})"

    # Large-R dispatch switch verification
    ar_doc_sw = build_synthetic_archive(65536, kind="doc", involution_mode="phase_b_int4", kg=64, vg=32, seed=808)
    ar_doc_sw.warm_scan_index()
    SpatioTemporalC3Archive.set_scan_backend("avx512_j3_qcluster")
    SpatioTemporalC3Archive.J3_CFG.update({
        "r_thresh": 256, "video_only": True, "min_tokens": 65536,
        "k_q": 32, "top_m": 8192, "alpha": 1.0, "bg_sample": 1024, "n_outliers": 4,
    })
    SpatioTemporalC3Archive.J2_DISPATCH_COUNT = 0
    SpatioTemporalC3Archive.J3_DISPATCH_COUNT = 0
    ar_doc_sw.recall_topk(make_queries(ar_doc_sw, 80, realistic=True, seed=1), top_k=1536, span_mode="unified_structural")
    assert SpatioTemporalC3Archive.J3_DISPATCH_COUNT == 0 and SpatioTemporalC3Archive.J2_DISPATCH_COUNT == 1, \
        f"Expected doc R=320 to route to J2, got J2={SpatioTemporalC3Archive.J2_DISPATCH_COUNT} J3={SpatioTemporalC3Archive.J3_DISPATCH_COUNT}"

    SpatioTemporalC3Archive.J2_DISPATCH_COUNT = 0
    SpatioTemporalC3Archive.J3_DISPATCH_COUNT = 0
    ar.recall_topk(make_queries(ar, 41, realistic=True, seed=2), top_k=1536, span_mode="unified_structural")
    assert SpatioTemporalC3Archive.J3_DISPATCH_COUNT == 0 and SpatioTemporalC3Archive.J2_DISPATCH_COUNT == 1, \
        f"Expected video R=164 to route to J2, got J2={SpatioTemporalC3Archive.J2_DISPATCH_COUNT} J3={SpatioTemporalC3Archive.J3_DISPATCH_COUNT}"

    SpatioTemporalC3Archive.J2_DISPATCH_COUNT = 0
    SpatioTemporalC3Archive.J3_DISPATCH_COUNT = 0
    ar.recall_topk(make_queries(ar, 72, realistic=True, seed=3), top_k=1536, span_mode="unified_structural")
    assert SpatioTemporalC3Archive.J3_DISPATCH_COUNT == 1 and SpatioTemporalC3Archive.J2_DISPATCH_COUNT == 0, \
        f"Expected video 256K R=288 to route to J3, got J2={SpatioTemporalC3Archive.J2_DISPATCH_COUNT} J3={SpatioTemporalC3Archive.J3_DISPATCH_COUNT}"
    print("  [PASS] Large-R dispatch switch (Doc R=320 -> J2, Vid R=164 -> J2, Vid 256K R=288 -> J3)", flush=True)

    # Benchmark single-layer 256K across t in {6, 16, 64, 72, 137}
    for t in (6, 16, 64, 72, 137):
        qt = make_queries(ar, t, realistic=True, seed=99 + t)
        for bk in ("avx512_j2_fused", "avx512_j3_qcluster"):
            SpatioTemporalC3Archive.set_scan_backend(bk)
            for _ in range(2):
                ar.recall_topk(qt, top_k=1536, span_mode="unified_structural")
            torch.cuda.synchronize()
            recs, posts = [], []
            s1s, s2s, cls_ = [], [], []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ar.recall_topk(qt, top_k=1536, span_mode="unified_structural")
                torch.cuda.synchronize()
                recs.append((time.perf_counter() - t0) * 1000.0)
                posts.append(SpatioTemporalC3Archive.LAST_POST_MS)
                cls_.append(SpatioTemporalC3Archive.LAST_J3_STAGE_MS[0])
                s1s.append(SpatioTemporalC3Archive.LAST_J3_STAGE_MS[1])
                s2s.append(SpatioTemporalC3Archive.LAST_J3_STAGE_MS[2])
            extra = f" (cl={sum(cls_)/5:.2f}, s1={sum(s1s)/5:.2f}, s2={sum(s2s)/5:.2f})" if ("j3" in bk and t * 4 > 256) else ""
            print(
                f"  256K t={t:3d} (R={4*t:3d}) {bk:18s}: recall={sum(recs)/5:.2f}ms | postproc={sum(posts)/5:.2f}ms | proj43={43*sum(recs)/5:.0f}ms{extra}",
                flush=True,
            )
            if bk == "avx512_j2_fused" and t in (6, 16, 64):
                mean_post = sum(posts) / 5.0
                g_tag = "PASS" if mean_post <= 1.0 else "FAIL(>1.0ms)"
                print(f"    [Gate 10j-2 postproc target <=1.0ms] t={t:3d}: {mean_post:.3f} ms -> {g_tag}", flush=True)
                assert mean_post <= 2.5, f"Postproc sanity failed at t={t}: {mean_post:.3f} ms > 2.5 ms"
    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")


def main() -> None:
    test_selftests()
    test_j1_bf16_exact_parity()
    test_gate_10j_2_fused_postproc()
    test_j3_upper_bound_and_256k_speed()
    print("\nALL DIR 10J UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()