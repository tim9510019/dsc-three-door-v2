#!/usr/bin/env python3
"""Day 1 Parity, Bit-Exactness, and Single-Layer Timing Tests for Dir 10i AVX-512 VNNI + ANN."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import psutil
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import c3_avx512_bridge as c3_bridge  # noqa: E402
from st_c3_archive import SpatioTemporalC3Archive  # noqa: E402


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def build_synthetic_archive(
    n_tok: int,
    kind: str = "video",
    involution_mode: str = "phase_b_int4",
    kg: int = 128,
    vg: int = 128,
    seed: int = 123,
) -> SpatioTemporalC3Archive:
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    n_kv = 8
    d = 128
    ar = SpatioTemporalC3Archive(
        n_kv, d, involution_mode=involution_mode, int4_k_group_size=kg, int4_v_group_size=vg
    )
    if kind == "video":
        fpf = 128
        for s in range(0, n_tok, 256):
            cur = min(256, n_tok - s)
            k = torch.randn(1, n_kv, cur, d, device=dev, dtype=torch.bfloat16)
            v = torch.randn(1, n_kv, cur, d, device=dev, dtype=torch.bfloat16)
            pos = torch.arange(s, s + cur, device=dev, dtype=torch.int32).view(1, 1, -1).expand(1, n_kv, cur).contiguous()
            frm = (pos // fpf).int()
            yx = torch.stack([(pos % fpf) // 16, (pos % 16)], dim=-1).short()
            mod = torch.full_like(pos, 2, dtype=torch.int8)
            ar.append_evicted(k, v, pos, frm, yx, mod)
    else:
        # Doc archive mixing mod=0 text tokens and mod=1 image pages (512 tok/page)
        tpp = 512
        for s in range(0, n_tok, 256):
            cur = min(256, n_tok - s)
            k = torch.randn(1, n_kv, cur, d, device=dev, dtype=torch.bfloat16)
            v = torch.randn(1, n_kv, cur, d, device=dev, dtype=torch.bfloat16)
            pos = torch.arange(s, s + cur, device=dev, dtype=torch.int32).view(1, 1, -1).expand(1, n_kv, cur).contiguous()
            is_txt = ((pos // 2048) % 5) == 0
            frm = torch.where(is_txt, torch.full_like(pos, -1), (pos // tpp).int())
            yx = torch.stack([((pos % tpp) // 32), (pos % 32)], dim=-1).short()
            mod = torch.where(is_txt, torch.zeros_like(pos, dtype=torch.int8), torch.ones_like(pos, dtype=torch.int8))
            ar.append_evicted(k, v, pos, frm, yx, mod)
    ar._flush_staging()
    return ar


def make_queries(ar: SpatioTemporalC3Archive, t: int, realistic: bool = True, seed: int = 7) -> torch.Tensor:
    torch.manual_seed(seed + t)
    dev = torch.device("cuda")
    n_kv = 8
    n_rep = 4
    d = 128
    if not realistic:
        return torch.randn(1, n_kv * n_rep, t, d, device=dev, dtype=torch.bfloat16)

    # Plant strong realistic needle matches drawn from multiple units/chunks + small noise
    n_c = len(ar.kp_i8_chunks)
    q = torch.randn(1, n_kv, n_rep, t, d, device=dev, dtype=torch.bfloat16) * 0.4
    for ti in range(min(t, 4)):
        ci = (ti * max(1, n_c // 4)) % n_c
        np_c = int(ar.kp_i8_chunks[ci].shape[2])
        pi = min(np_c - 1, 100 + ti * 73)
        kp_v = ar.kp_i8_chunks[ci][0, :, pi, :].to(dev).float() * ar.kp_sc_chunks[ci][0, :, pi, :].to(dev).float()
        if ar.involution_mode == "phase_a_int8":
            km_v = ar.km_chunks[ci][0, :, pi, :].to(dev).float() * ar.km_sc_chunks[ci][0, :, pi, :].to(dev).float()
        else:
            km_v = ar._unpack_int4(ar.km_chunks[ci][0, :, pi, :].to(dev), ar.km_sc_chunks[ci][0, :, pi, :].to(dev), torch.float32)
        k_tok = (kp_v + km_v).to(torch.bfloat16)  # [n_kv, D]
        for rep in range(n_rep):
            q[0, :, rep, ti, :] = k_tok + torch.randn_like(k_tok) * 0.08
    return q.reshape(1, n_kv * n_rep, t, d).contiguous()


def test_selftest_and_gather() -> None:
    assert c3_bridge.AVAILABLE, "AVX-512 bridge must be available"
    assert c3_bridge._LIB.c3_selftest() == 0, "C++ selftest failed"
    print("[PASS] c3_selftest (VNNI vs scalar int32 exact)", flush=True)

    dev = torch.device("cuda")
    configs = [
        ("video_64k_g128", 65536, "video", "phase_b_int4", 128, 128),
        ("doc_64k_k64_v32", 65536, "doc", "phase_b_int4", 64, 32),
        ("video_odd_int8", 32803, "video", "phase_a_int8", 128, 128),
    ]
    for name, n_tok, kind, mode, kg, vg in configs:
        ar = build_synthetic_archive(n_tok, kind=kind, involution_mode=mode, kg=kg, vg=vg)
        torch.manual_seed(42)
        raw_idx = torch.randint(0, ar.total_pairs * 2, (1, 8, 1536), dtype=torch.int64)
        SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
        rk_l, rv_l, rp_l = ar._gather_from_raw_idx(raw_idx, dev, torch.bfloat16)
        SpatioTemporalC3Archive.set_scan_backend("avx512_exact")
        rk_c, rv_c, rp_c = ar._gather_from_raw_idx(raw_idx, dev, torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.equal(rk_l, rk_c), f"{name}: rk gather mismatch"
        assert torch.equal(rv_l, rv_c), f"{name}: rv gather mismatch"
        assert torch.equal(rp_l, rp_c), f"{name}: rp gather mismatch"
        print(f"[PASS] gather torch.equal for {name}", flush=True)


def test_fast_postprocessing() -> None:
    torch.manual_seed(99)
    dev = torch.device("cuda")
    n_tok = 65536
    sc = torch.randn(1, 8, n_tok, device=dev, dtype=torch.float32)
    pad = torch.rand(1, 8, n_tok, device=dev) < 0.03
    z_l = SpatioTemporalC3Archive._robust_z_per_head(sc, pad)
    z_f = SpatioTemporalC3Archive._robust_z_per_head_fast(sc, pad)
    assert torch.equal(z_l, z_f), f"robust_z mismatch max={(z_l - z_f).abs().max().item()}"

    # Test _expand_spatiotemporal_span_fast across mixed modalities (0=text, 1=img, 2=vid)
    pos = torch.arange(n_tok, device=dev, dtype=torch.int32).view(1, 1, -1).expand(1, 8, n_tok).clone()
    frm = (pos // 128).int()
    mod = torch.randint(0, 3, (1, 8, n_tok), device=dev, dtype=torch.int8)
    frm = torch.where(mod == 0, torch.full_like(frm, -1), frm)
    yx = torch.stack([(pos % 128) // 16, pos % 16], dim=-1).short()
    e_l = SpatioTemporalC3Archive._expand_spatiotemporal_span(z_l, pos, frm, yx, mod, top_k=1536)
    e_f = SpatioTemporalC3Archive._expand_spatiotemporal_span_fast(z_l, pos, frm, yx, mod, top_k=1536)
    assert torch.equal(e_l, e_f), f"expand_span mismatch max={(e_l - e_f).abs().max().item()}"

    # Test _recall_unified_structural partial-seed vectorized path vs legacy on fixed scores
    ar = build_synthetic_archive(65536, kind="doc", involution_mode="phase_b_int4", kg=64, vg=32)
    q = make_queries(ar, 16, realistic=True)
    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
    all_sc, order, ap, af, ayx, amod, pm, _ = ar._score_cold_tokens(q, col_center_beta=0.80)
    dup = ar._build_dup_mask(ap, None, None)
    ar._fast_post = False
    rk_l, rv_l, rp_l = ar._recall_unified_structural(
        all_sc, order, ap, af, ayx, amod, pm, dup, 1536, torch.bfloat16,
        None, 0.0, 0.85, 0.8, 0.65, 0.0, 0.0, False, 1536, 1.5, 6,
        None, None, None, 2.0, 0.70, 1.0, 0.70,
    )
    ar._fast_post = True
    rk_f, rv_f, rp_f = ar._recall_unified_structural(
        all_sc, order, ap, af, ayx, amod, pm, dup, 1536, torch.bfloat16,
        None, 0.0, 0.85, 0.8, 0.65, 0.0, 0.0, False, 1536, 1.5, 6,
        None, None, None, 2.0, 0.70, 1.0, 0.70,
    )
    ar._fast_post = False
    assert torch.equal(rp_l, rp_f), "unified_structural fast_post rp mismatch"
    assert torch.equal(rk_l, rk_f), "unified_structural fast_post rk mismatch"
    assert torch.equal(rv_l, rv_f), "unified_structural fast_post rv mismatch"
    print("[PASS] all 3 fast postprocessing functions torch.equal to legacy", flush=True)


def test_moments_accuracy() -> None:
    for name, n_tok, kind, mode, kg, vg in [
        ("video_64k_g128", 65536, "video", "phase_b_int4", 128, 128),
        ("doc_64k_k64_v32", 65536, "doc", "phase_b_int4", 64, 32),
        ("video_256k_g128", 262144, "video", "phase_b_int4", 128, 128),
    ]:
        ar = build_synthetic_archive(n_tok, kind=kind, involution_mode=mode, kg=kg, vg=vg)
        idx = ar._ensure_scan_index()
        q = make_queries(ar, 16, realistic=True, seed=55)
        qp = q.reshape(1, 8, 4, 16, 128)[0].float().cpu().contiguous().reshape(8, 64, 128)
        scale = 1.0 / (128.0 ** 0.5)
        q64 = qp.double()
        denom_n = idx["mom_N"].clamp(min=1.0).unsqueeze(-1)
        mu64 = (scale * torch.bmm(q64, idx["mom_S"].unsqueeze(-1)).squeeze(-1)) / denom_n
        mq64 = torch.bmm(q64, idx["mom_M"])
        e2_64 = ((scale * scale) * (mq64 * q64).sum(dim=-1)) / denom_n
        var64 = (e2_64 - mu64 * mu64).clamp(min=1e-6)
        std_mom = torch.sqrt(var64).float().clamp(min=1e-3)
        mu_mom = mu64.float()

        # Compare against exact legacy Pass 1 statistics (bf16 matmul -> fp64 accum)
        dev = torch.device("cuda")
        sums = torch.zeros((8, 64), device=dev, dtype=torch.float64)
        sums2 = torch.zeros((8, 64), device=dev, dtype=torch.float64)
        ntot = torch.zeros((8, 1), device=dev, dtype=torch.float64)
        qd = qp.to(dev).bfloat16()
        for ci in range(len(ar.kp_i8_chunks)):
            kp = ar.kp_i8_chunks[ci][0].to(dev).bfloat16() * ar.kp_sc_chunks[ci][0].to(dev).bfloat16()
            if ar.involution_mode == "phase_a_int8":
                km = ar.km_chunks[ci][0].to(dev).bfloat16() * ar.km_sc_chunks[ci][0].to(dev).bfloat16()
            else:
                km = ar._unpack_int4(ar.km_chunks[ci][0].to(dev), ar.km_sc_chunks[ci][0].to(dev), torch.bfloat16)
            sp = torch.matmul(qd, kp.transpose(-2, -1))
            sm = torch.matmul(qd, km.transpose(-2, -1))
            sc_f = torch.stack([sp + sm, sp - sm], dim=-1).reshape(8, 64, -1).float() * scale
            pm = ar.pos_pair_chunks[ci][0].to(dev).reshape(8, 1, -1) >= 0
            sv = sc_f.masked_fill(~pm, 0.0)
            ntot += pm.sum(dim=-1).double()
            sums += sv.sum(dim=-1).double()
            sums2 += (sv * sv).sum(dim=-1).double()
        mu_leg = (sums / ntot).float().cpu()
        std_leg = torch.sqrt(((sums2 / ntot) - (sums / ntot) ** 2).clamp(min=1e-6)).float().clamp(min=1e-3).cpu()
        mu_rel = float(((mu_mom - mu_leg).abs() / std_leg).max().item())
        std_rel = float(((std_mom - std_leg).abs() / std_leg).max().item())
        assert mu_rel < 1e-3 and std_rel < 1e-3, f"{name}: mu_rel={mu_rel}, std_rel={std_rel}"
        print(f"[PASS] moments accuracy {name}: mu_rel_std={mu_rel:.6f}, std_rel={std_rel:.6f}", flush=True)


def run_i1_parity_suite() -> bool:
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
        ts = (4, 16, 64, 192) if n_tok == 65536 else (16, 64)
        for t in ts:
            for realistic in (False, True):
                q = make_queries(ar, t, realistic=realistic, seed=10 + t)
                SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")
                sc_l, _, pos_l, _, _, _, pm_l, _ = ar._score_cold_tokens(q, col_center_beta=0.80, query_agg_mode="amax")
                _, _, rp_b16 = ar.recall_topk(
                    q, top_k=1536, span_mode="2d_3d_st",
                    conf_gate_low=0.0, conf_gate_high=0.0,
                )
                _, _, rp_f32 = ar.recall_topk(
                    q, top_k=1536, span_mode="2d_3d_st", out_dtype=torch.float32,
                    conf_gate_low=0.0, conf_gate_high=0.0,
                )
                _, _, rp_uni_b16 = ar.recall_topk(
                    q, top_k=1536, span_mode="unified_structural",
                    conf_gate_low=0.0, conf_gate_high=0.0, unit_temp=0.85, unit_z_floor=0.8, shared_ratio=0.65,
                )
                u_l, s_l = ar.score_unit_evidence(q, query_agg_mode="multi_token", compute_monopoly=True, diag_out={})

                SpatioTemporalC3Archive.set_scan_backend("avx512_exact")
                sc_i1, _, pos_i1, _, _, _, pm_i1, _ = ar._score_cold_tokens(q, col_center_beta=0.80, query_agg_mode="amax")
                _, _, rp_i1 = ar.recall_topk(
                    q, top_k=1536, span_mode="2d_3d_st",
                    conf_gate_low=0.0, conf_gate_high=0.0,
                )
                _, _, rp_uni_i1 = ar.recall_topk(
                    q, top_k=1536, span_mode="unified_structural",
                    conf_gate_low=0.0, conf_gate_high=0.0, unit_temp=0.85, unit_z_floor=0.8, shared_ratio=0.65,
                )
                u_i1, s_i1 = ar.score_unit_evidence(q, query_agg_mode="multi_token", compute_monopoly=True, diag_out={})

                assert torch.equal(pos_l, pos_i1), f"{name} t={t}: sorted pos mismatch"
                vm = ~pm_l
                min_cos = 1.0
                for hi in range(8):
                    m = vm[0, hi]
                    c = float(torch.nn.functional.cosine_similarity(sc_l[0, hi, m].unsqueeze(0), sc_i1[0, hi, m].unsqueeze(0)).item())
                    min_cos = min(min_cos, c)

                def _ov_stats(rp_a, rp_b):
                    if rp_a is None and rp_b is None:
                        return None, None
                    if rp_a is None or rp_b is None:
                        return 0.0, 0.0
                    ovs = []
                    for hi in range(8):
                        sa = set(rp_a[0, hi].tolist())
                        sb = set(rp_b[0, hi].tolist())
                        ovs.append(len(sa & sb) / max(1, len(sb)))
                    return sum(ovs) / len(ovs), min(ovs)

                ov_b16_f32, min_b16_f32 = _ov_stats(rp_b16, rp_f32)
                ov_i1_f32, min_i1_f32 = _ov_stats(rp_i1, rp_f32)
                ov_uni, _ = _ov_stats(rp_uni_i1, rp_uni_b16)

                if (u_l is None) or (u_i1 is None):
                    u_ov = 1.0 if (u_l is None and u_i1 is None) else 0.0
                else:
                    top_u_l = set(u_l[torch.topk(s_l, k=min(8, u_l.numel())).indices].tolist())
                    top_u_i1 = set(u_i1[torch.topk(s_i1, k=min(8, u_i1.numel())).indices].tolist())
                    u_ov = len(top_u_l & top_u_i1) / max(1, len(top_u_l))

                if ov_b16_f32 is None or ov_i1_f32 is None:
                    ov_ok = (ov_b16_f32 is None and ov_i1_f32 is None)
                    ov_str = "both_None"
                else:
                    ov_ok = ov_i1_f32 >= (ov_b16_f32 - 0.01)
                    ov_str = f"I1_vs_f32={ov_i1_f32*100:.2f}% (bf16_vs_f32={ov_b16_f32*100:.2f}%)"

                ok = (min_cos >= 0.999) and ov_ok
                tag = "real" if realistic else "rand"
                print(
                    f"  [I1 parity] {name} t={t:3d} {tag} | min_cos={min_cos:.6f} | {ov_str} | uni_ov={(ov_uni or 0.0)*100:.1f}% | top8_u_ov={u_ov*100:.1f}% | {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
                if not ok:
                    all_ok = False
    return all_ok


def bench_256k_and_rss() -> None:
    print("\n=== Single-Layer 256K Video Timing & RSS Audit ===", flush=True)
    r0 = rss_mb()
    ar = build_synthetic_archive(262144, kind="video", involution_mode="phase_b_int4", kg=128, vg=128)
    r_built = rss_mb()
    w_info = ar.warm_scan_index()
    r_warm = rss_mb()
    print(
        f"RSS: before={r0:.1f} MB -> archive={r_built:.1f} MB -> warmed={r_warm:.1f} MB "
        f"(delta={r_warm - r_built:.2f} MB, index={w_info['index_bytes']/(1024**2):.2f} MB, build={w_info['index_build_ms']:.2f} ms)",
        flush=True,
    )

    for t in (4, 16, 64, 192):
        q = make_queries(ar, t, realistic=True, seed=99)
        row_res: Dict[str, Tuple[float, float, float]] = {}
        for bk in ("gpu_legacy", "avx512_exact", "avx512_ann"):
            SpatioTemporalC3Archive.set_scan_backend(bk)
            for _ in range(2):
                ar._score_cold_tokens(q, col_center_beta=0.80)
                ar.recall_topk(q, top_k=1536, span_mode="unified_structural")
                ar.score_unit_evidence(q, query_agg_mode="multi_token", compute_monopoly=True, diag_out={})
            torch.cuda.synchronize()
            sc_ms, rec_ms, p1_ms = [], [], []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ar._score_cold_tokens(q, col_center_beta=0.80)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                ar.recall_topk(q, top_k=1536, span_mode="unified_structural")
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                ar.score_unit_evidence(q, query_agg_mode="multi_token", compute_monopoly=True, diag_out={})
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                sc_ms.append((t1 - t0) * 1000.0)
                rec_ms.append((t2 - t1) * 1000.0)
                p1_ms.append((t3 - t2) * 1000.0)
            row_res[bk] = (sum(sc_ms) / len(sc_ms), sum(rec_ms) / len(rec_ms), sum(p1_ms) / len(p1_ms))

        # Rough 43-call projection (7 x score_unit_evidence + 36 x recall_topk)
        print(
            f"  t={t:3d} | legacy: scan={row_res['gpu_legacy'][0]:.2f}ms rec={row_res['gpu_legacy'][1]:.2f}ms p1={row_res['gpu_legacy'][2]:.2f}ms "
            f"(proj43={7*row_res['gpu_legacy'][2] + 36*row_res['gpu_legacy'][1]:.0f}ms) | "
            f"I1: scan={row_res['avx512_exact'][0]:.2f}ms rec={row_res['avx512_exact'][1]:.2f}ms p1={row_res['avx512_exact'][2]:.2f}ms "
            f"(proj43={7*row_res['avx512_exact'][2] + 36*row_res['avx512_exact'][1]:.0f}ms) | "
            f"I2: scan={row_res['avx512_ann'][0]:.2f}ms rec={row_res['avx512_ann'][1]:.2f}ms p1={row_res['avx512_ann'][2]:.2f}ms "
            f"(proj43={7*row_res['avx512_ann'][2] + 36*row_res['avx512_ann'][1]:.0f}ms)",
            flush=True,
        )
    SpatioTemporalC3Archive.set_scan_backend("gpu_legacy")


def main() -> None:
    test_selftest_and_gather()
    test_fast_postprocessing()
    test_moments_accuracy()

    SpatioTemporalC3Archive.ANN_CFG["i1_q_terms"] = 2
    ok = run_i1_parity_suite()
    assert ok, "I1 parity failed!"
    print("[PASS] I1 parity passed with i1_q_terms=2", flush=True)

    bench_256k_and_rss()


if __name__ == "__main__":
    main()
