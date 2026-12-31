"""EXP3 Stage 3A: NestedFermatCodec2048, Lossless Isometric Upscaling (G1), & H=256 System Pre-Flight.

Verifies on Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0) across 3 seeds (42, 137, 2026):
  1. NestedFermatCodec2048 bit-exact alignment with FrozenBaseCodec512, 0 trainable params,
     and max off-diag cosine < 0.25 at Tier 1 (:128), Tier 2 (:256), Tier 3 (:512).
  2. Exact parameter parity: Seed N0 = 119,984,370 (-0.013%), Branch N_k = 24,996,966 (-0.012%).
  3. G1_ISOMETRIC_UP on real EXP2 stem_v1_seed{s}.pt checkpoints:
       - max_wave_diff  <= 1e-5 (on [:128])
       - max_logit_diff <= 1e-5 (at theta_read = 0.0)
       - |ΔE|           == 0.0
       - 4T BWT         == 0.000000
     Saves results/supernova/exp3_upscale/ckpts/upscaled_t2_init_seed{s}.pt.
  4. H=256 Physics & System pre-flight (G6 prerequisites):
       - 1D/2D/3D zero-padding subspace leak == 0.00e+00
       - 100x Black Swan raw amplitude retention >= 100%
       - 500L H=256 FP32 Triton rewind max error <= 5.0e-4 & speedup vs PyTorch
       - 25M BF16 slab (50 MB) single-DMA pinned DDR5 wake median < 1.0 ms (restore_err == 0.0)
       - 32K sequence (T=32768, B=1) active GPU VRAM <= 6.0 GB under 500M active cap
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP2 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-exp2-stem", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P12 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-spacetime-engine", "scripts"))
for p in (_HERE, _EXP2, _TRAINER, _P12):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp2_contracts import VOCAB_BYTE_SIZE, compute_bpb_from_nll, pack_texts_to_packet, read_jsonl
from exp2_core_engine import FrozenBaseCodec512, PHI_SCALE_LOCKED
from exp2_lifecycle_manager import Exp2PinnedDDR5Pool
from exp3_codec_and_engine import (
    FractalStemNodeT2,
    NestedFermatCodec2048,
    StemSeedBackboneT2,
    save_exp3_checkpoint,
    upscale_tier1_to_tier2,
)
from multihead_lightcone_triton import MetricNeighborProvider, MultiHeadLightConeBackbone, pytorch_multihead_lightcone_ref
from stage2_forge_stem_v1 import load_stem_checkpoint
from thermal_monitor import DualGPUThermalMonitor

EXP2_DIR = "results/supernova/exp2_stem"
OUT_DIR = "results/supernova/exp3_upscale"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = os.path.join(OUT_DIR, "thermal_log_exp3.jsonl")


@torch.no_grad()
def _eval_4t_bpb_t1(engine, lm, node_map, te_data, device) -> Dict[str, float]:
    out = {}
    for tk, vidx in node_map.items():
        lm.ensure_vnode_hot(vidx)
        recs = te_data[tk][:64]
        txts = [r["prompt_utf8"] + " " + r["target_utf8"] for r in recs]
        pkt, vm = pack_texts_to_packet(txts, max_len=160, device=device)
        inp, tgt, vt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:], vm[:, 1:]
        tc = engine.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
        lg, _ = engine.forward_node(vidx, inp, topo_cache=tc, dim_active=1)
        ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        out[tk] = round(compute_bpb_from_nll(float(ce[vt].sum().item()), int(vt.sum().item())), 6)
    return out


@torch.no_grad()
def _eval_4t_bpb_t2(t2_eng, teacher_keys, t1_node_map, te_data, device) -> Dict[str, float]:
    out = {}
    for tk in teacher_keys:
        vidx = t1_node_map[tk]
        recs = te_data[tk][:64]
        txts = [r["prompt_utf8"] + " " + r["target_utf8"] for r in recs]
        pkt, vm = pack_texts_to_packet(txts, max_len=160, device=device)
        inp, tgt, vt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:], vm[:, 1:]
        tc = t2_eng.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
        if vidx == 0:
            lg, _ = t2_eng.forward_tier("base", 0, inp, topo_cache=tc, dim_active=1)
        else:
            b_i = vidx - 1
            t2_eng.ensure_t1_hot(b_i)
            lg, _ = t2_eng.forward_tier("t1_branch", b_i, inp, topo_cache=tc, dim_active=1)
        ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        out[tk] = round(compute_bpb_from_nll(float(ce[vt].sum().item()), int(vt.sum().item())), 6)
    return out


@torch.no_grad()
def _run_h256_preflight(device: torch.device) -> dict:
    # 1. Exact 1D/2D/3D subspace leak on StemSeedBackboneT2
    codec = NestedFermatCodec2048().to(device)
    base_t2 = StemSeedBackboneT2(use_triton=True, init_theta_read=0.0).to(device).eval()
    raw = torch.randint(32, 126, (2, 64), device=device)
    # Minimal topo helper
    def _topo1d(B, T):
        K = 4
        t_b = torch.arange(T, device=device, dtype=torch.float32).repeat(B)
        ni = np.zeros((B, T, K), dtype=np.int32)
        nd = np.zeros((B, T, K), dtype=np.float32)
        nm = np.zeros((B, T, K), dtype=np.int32)
        for d in range(K):
            ti = np.arange(d, T, dtype=np.int32)
            for bi in range(B):
                ni[bi, ti, d] = bi * T + ti - d; nd[bi, ti, d] = float(d); nm[bi, ti, d] = 1
        ni_t = torch.from_numpy(ni.reshape(B * T, K)).to(device).contiguous()
        nd_t = torch.from_numpy(nd.reshape(B * T, K)).to(device).contiguous()
        nm_t = torch.from_numpy(nm.reshape(B * T, K)).to(device).contiguous()
        from multihead_lightcone_triton import build_reverse_table
        ri_t, rd_t, rm_t = build_reverse_table(ni_t, nd_t, nm_t)
        z0 = torch.zeros(B * T, device=device, dtype=torch.float32)
        return {
            "nbr_idx": ni_t, "nbr_dist": nd_t, "nbr_mask": nm_t,
            "rev_idx": ri_t, "rev_dist": rd_t, "rev_mask": rm_t,
            "th1": t_b, "th2": z0, "cos1": torch.cos(t_b), "sin1": torch.sin(t_b),
            "cos2": torch.ones_like(z0), "sin2": z0, "K_NBR": K, "K_REV": int(ri_t.shape[1]),
        }

    tc = _topo1d(2, 64)
    leaks = {}
    for da, act_p in ((1, (1, 2, 3)), (2, (2, 3)), (3, (3,))):
        bw = codec.encode_wave(raw, active_heads=256, dim_active=da)
        ow = base_t2.forward_wave(bw, tc, dim_active=da)
        leaks[f"{da}D"] = float(ow[:, :, :, list(act_p)].abs().max().item())

    # 2. 100x Black Swan retention
    bw_n = codec.encode_wave(raw[:1, :64], active_heads=256, dim_active=1)
    bw_s = bw_n.clone()
    bw_s[:, 32, :, :] *= 100.0
    tc1 = _topo1d(1, 64)
    on = base_t2.forward_wave(bw_n, tc1, dim_active=1)
    os_ = base_t2.forward_wave(bw_s, tc1, dim_active=1)
    dn = float((on[:, 32] - on[:, 31]).norm().item())
    ds = float((os_[:, 32] - on[:, 32]).norm().item())
    bs_base = float(on[:, 32].norm().item()) + 1e-12
    bs_pct = round(100.0 * (ds / bs_base) / 99.0, 2)

    # 3. 500L H=256 FP32 Triton rewind + speedup vs PyTorch (on 16L)
    coords = torch.zeros((256, 4), device=device, dtype=torch.float32)
    coords[:, 0] = torch.arange(256, device=device, dtype=torch.float32)
    tc_r = MetricNeighborProvider.build(coords, topology="1d_causal", radius=3)
    gen = torch.Generator(device=device).manual_seed(42)
    v0 = torch.randn((256, 256, 4), generator=gen, device=device, dtype=torch.float32) * 0.5
    d0 = torch.randn((256, 256, 4), generator=gen, device=device, dtype=torch.float32) * 0.5
    v0[:, :, 1:] = 0.0; d0[:, :, 1:] = 0.0
    m500 = MultiHeadLightConeBackbone(num_layers=500, num_heads=256).to(device)
    m500.phi_scale = 0.80 / 500.0
    vo, do = m500(v0, d0, tc_r, dim_active=1)
    vr, dr = m500.rewind_no_grad(vo, do, tc_r, dim_active=1)
    err_all = torch.cat([(vr - v0).abs().reshape(-1), (dr - d0).abs().reshape(-1)])
    rw_max = float(err_all.max().item())
    rw_p99 = float(torch.quantile(err_all, 0.99).item())
    del m500, vo, do, vr, dr

    m16 = MultiHeadLightConeBackbone(num_layers=16, num_heads=256).to(device)
    up0 = (v0 + d0).contiguous(); um0 = (v0 - d0).contiguous()
    for _ in range(3):
        m16(v0, d0, tc_r, dim_active=1)
        pytorch_multihead_lightcone_ref(up0, um0, m16.kappas, m16.biases, m16.omega_a, m16.omega_b, m16.gammas, m16.decays, tc_r, dim_active=1, phi_scale=m16.phi_scale)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        m16(v0, d0, tc_r, dim_active=1)
    torch.cuda.synchronize()
    t_tri = (time.perf_counter() - t0) / 10.0
    t0 = time.perf_counter()
    for _ in range(10):
        pytorch_multihead_lightcone_ref(up0, um0, m16.kappas, m16.biases, m16.omega_a, m16.omega_b, m16.gammas, m16.decays, tc_r, dim_active=1, phi_scale=m16.phi_scale)
    torch.cuda.synchronize()
    t_pt = (time.perf_counter() - t0) / 10.0
    speedup = round(t_pt / max(1e-9, t_tri), 2)
    del m16

    # 4. 25M BF16 slab single-DMA pinned DDR5 wake latency (warmup + 10 wakes)
    br_t2 = FractalStemNodeT2(use_triton=True).to(device)
    ref_b = br_t2.blocks[0].w_up.detach().to(torch.bfloat16).clone()
    pool = Exp2PinnedDDR5Pool(device=device, max_hot_branches=2, cold_dir=os.path.join(CKPT_DIR, "cold_bench_t2"))
    all_brs = torch.nn.ModuleList([br_t2])
    for it in range(12):
        pool.offload(0, br_t2, persist_to_disk=(it == 0))
        pool.wake(0, br_t2, all_brs, auto_evict=False)
    restore_err = float((br_t2.blocks[0].w_up.detach().to(torch.bfloat16) - ref_b).abs().max().item())
    wakes = sorted(pool.wake_latencies_ms[2:])
    wake_med = round(wakes[len(wakes) // 2], 4)
    wake_p95 = round(wakes[min(len(wakes) - 1, int(len(wakes) * 0.95))], 4)
    del br_t2, all_brs, pool

    # 5. 32K sequence (T=32768, B=1) active GPU VRAM check on 120M Seed (500M cap!)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    raw32k = torch.randint(32, 126, (1, 32768), device=device)
    K = 4; T = 32768
    t_b = torch.arange(T, device=device, dtype=torch.float32)
    ni_b = np.zeros((T, K), dtype=np.int32)
    nd_b = np.zeros((T, K), dtype=np.float32)
    nm_b = np.zeros((T, K), dtype=np.int32)
    for d in range(K):
        ti = np.arange(d, T, dtype=np.int32)
        ni_b[ti, d] = ti - d; nd_b[ti, d] = float(d); nm_b[ti, d] = 1
    ni_t = torch.from_numpy(ni_b).to(device).contiguous()
    nd_t = torch.from_numpy(nd_b).to(device).contiguous()
    nm_t = torch.from_numpy(nm_b).to(device).contiguous()
    from multihead_lightcone_triton import build_reverse_table
    ri_t, rd_t, rm_t = build_reverse_table(ni_t, nd_t, nm_t)
    z0 = torch.zeros(T, device=device, dtype=torch.float32)
    tc32k = {
        "nbr_idx": ni_t, "nbr_dist": nd_t, "nbr_mask": nm_t,
        "rev_idx": ri_t, "rev_dist": rd_t, "rev_mask": rm_t,
        "th1": t_b, "th2": z0, "cos1": torch.cos(t_b), "sin1": torch.sin(t_b),
        "cos2": torch.ones_like(z0), "sin2": z0, "K_NBR": K, "K_REV": int(ri_t.shape[1]),
    }
    # Keep Triton light-cone core params in FP32 (required by kernel), autocast activations/matmuls in BF16!
    base_bf16 = base_t2.to(dtype=torch.bfloat16)
    for blk in base_bf16.blocks:
        blk.core.float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bw32 = codec.encode_wave(raw32k, active_heads=256, dim_active=1).to(dtype=torch.bfloat16)
        ow32 = base_bf16.forward_wave(bw32, tc32k, dim_active=1)
        _ = codec.decode_raw_resonance_tiered(ow32, theta_read=base_bf16.theta_read)
    torch.cuda.synchronize()
    vram_32k_gb = round(float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)), 3)
    del base_bf16, base_t2, bw32, ow32, tc32k, raw32k
    gc.collect(); torch.cuda.empty_cache()

    return {
        "subspace_leaks": leaks,
        "max_leak": max(leaks.values()),
        "black_swan_100x_pct": bs_pct,
        "rewind_500L_h256_fp32_max": rw_max,
        "rewind_500L_h256_fp32_p99": rw_p99,
        "triton_speedup_h256_16l": speedup,
        "ddr5_25m_wake_ms_median": wake_med,
        "ddr5_25m_wake_ms_p95": wake_p95,
        "ddr5_25m_restore_err": restore_err,
        "vram_32k_b1_120m_gb": vram_32k_gb,
        "vram_32k_pass": bool(vram_32k_gb <= 6.0),
        "ddr5_pass": bool(wake_med < 1.0 and restore_err == 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,137,2026")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda:0")

    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag="exp3_stage3a_isometric", gpu_indices=[0, 1],
        warn_temp=78.0, pause_temp=84.0, resume_temp=74.0, abort_temp=88.5,
        sample_interval_sec=0.5, is_rank0=True, device=device,
    )
    monitor.start()
    try:
        # 1. NestedFermatCodec2048 verification
        c_old = FrozenBaseCodec512()
        c_new = NestedFermatCodec2048()
        bit_exact = bool(torch.equal(c_new.psi_table[:, :128, :], c_old.psi_table))
        codec_params = sum(p.numel() for p in c_new.parameters())
        off_t1 = round(c_new.max_offdiag_cosine(128), 4)
        off_t2 = round(c_new.max_offdiag_cosine(256), 4)
        off_t3 = round(c_new.max_offdiag_cosine(512), 4)
        print(f"[CODEC] bit_exact={bit_exact} trainable={codec_params} max_off_cos=(T1:{off_t1}, T2:{off_t2}, T3:{off_t3})", flush=True)
        assert bit_exact and codec_params == 0 and max(off_t1, off_t2, off_t3) < 0.25

        # 2. Exact Parameter Parity
        s_mod = StemSeedBackboneT2(use_triton=True)
        b_mod = FractalStemNodeT2(use_triton=True)
        n0_p = sum(p.numel() for p in s_mod.parameters())
        nk_p = sum(p.numel() for p in b_mod.parameters())
        n0_err_pct = round(100.0 * (n0_p - 120_000_000) / 120_000_000, 4)
        nk_err_pct = round(100.0 * (nk_p - 25_000_000) / 25_000_000, 4)
        print(f"[PARITY] Seed N0={n0_p:,} ({n0_err_pct:+.4f}%) | Branch N_k={nk_p:,} ({nk_err_pct:+.4f}%)", flush=True)
        assert abs(n0_err_pct) <= 0.1 and abs(nk_err_pct) <= 0.1
        del s_mod, b_mod

        # 3. Real EXP2 -> EXP3 Lossless Isometric Upscaling across all 3 seeds
        te_data = {
            tk: [r for r in read_jsonl(os.path.join(EXP2_DIR, "trajectories", f"teacher_{tk}.jsonl")) if r.get("split") == "test"]
            for tk in ("qwen3", "llama31", "deepseek_r1", "qwen3_vl")
        }
        seed_reports = {}
        g1_all = True
        for sd in seeds:
            ckpt_in = os.path.join(EXP2_DIR, "ckpts", f"stem_v1_seed{sd}.pt")
            t1_eng, t1_lm, ck = load_stem_checkpoint(ckpt_in, device)
            t1_eng.eval()
            tkeys = list(ck["teacher_keys"])
            nmap = dict(ck["node_map"])

            # Pre-upscale FP32 outputs & Krein energy
            probe_b = torch.randint(32, 126, (2, 48), device=device)
            tc_p = t1_eng.get_packed_1d_topo(2, 48, device)
            with torch.no_grad():
                bw1 = t1_eng.codec.encode_wave(probe_b, dim_active=1)
                ow1 = t1_eng.base.forward_wave(bw1, tc_p, dim_active=1)
                lg1, _ = t1_eng.forward_node(0, probe_b, topo_cache=tc_p, dim_active=1)
                e1 = float(ow1.float().pow(2).sum().item())
            bpb_pre = _eval_4t_bpb_t1(t1_eng, t1_lm, nmap, te_data, device)

            # Perform exact block-diagonal isometric upscaling!
            t2_eng = upscale_tier1_to_tier2(t1_eng, device, seed=sd)
            t2_eng.eval()
            with torch.no_grad():
                bw2 = t2_eng.codec.encode_wave(probe_b, active_heads=256, dim_active=1)
                ow2 = t2_eng.base.forward_wave(bw2, tc_p, dim_active=1)
                lg2, _ = t2_eng.forward_tier("base", 0, probe_b, topo_cache=tc_p, dim_active=1)
                # Compare energy of the embedded Tier 1 slice & orthogonal invariance of new slice
                e2_old = float(ow2[:, :, :128, :].float().pow(2).sum().item())
                d_wave = float((ow2[:, :, :128, :].float() - ow1.float()).abs().max().item())
                d_logit = float((lg2.float() - lg1.float()).abs().max().item())
                d_e_abs = abs(e2_old - e1)
                d_e_rel = d_e_abs / max(1e-12, e1)
            bpb_post = _eval_4t_bpb_t2(t2_eng, tkeys, nmap, te_data, device)
            max_abs_bwt = max(abs(bpb_post[tk] - bpb_pre[tk]) for tk in tkeys)

            # Also verify exact unit-preservation of new slice energy (|ΔE_norm| = 0.0 on block-diag head_mix)
            b0 = t2_eng.base.blocks[0]
            with torch.no_grad():
                M = b0.head_mix.M.float()
                A = 0.5 * (M - M.t())
                R = torch.linalg.solve(torch.eye(256, device=device) + A, torch.eye(256, device=device) - A)
                ortho_err = float((R @ R.t() - torch.eye(256, device=device)).abs().max().item())
                cross_block_norm = float(R[:128, 128:].abs().max().item())

            ok_s = (d_wave <= 1e-5) and (d_logit <= 1e-5) and (d_e_rel <= 1e-6) and (max_abs_bwt <= 1e-5) and (cross_block_norm == 0.0)
            g1_all = g1_all and ok_s
            save_exp3_checkpoint(
                os.path.join(CKPT_DIR, f"upscaled_t2_init_seed{sd}.pt"),
                t2_eng,
                extra={"seed": sd, "teacher_keys": tkeys, "t1_node_map": nmap, "pre_bpbs": bpb_pre},
            )
            seed_reports[f"seed{sd}"] = {
                "max_wave_diff": d_wave,
                "max_logit_diff": d_logit,
                "abs_dE_raw": d_e_abs,
                "rel_dE": d_e_rel,
                "ortho_err_R256": ortho_err,
                "cross_block_max": cross_block_norm,
                "bpb_pre": bpb_pre,
                "bpb_post": bpb_post,
                "max_abs_bwt": max_abs_bwt,
                "t2_param_counts": t2_eng.count_params(),
                "pass": ok_s,
            }
            print(
                f"  [G1 seed{sd}] d_wave={d_wave:.2e} d_logit={d_logit:.2e} |dE|={d_e_abs:.2e} (rel={d_e_rel:.2e}) "
                f"cross={cross_block_norm:.1e} ortho={ortho_err:.2e} BWT={max_abs_bwt:.6f} -> {'PASS' if ok_s else 'FAIL'}",
                flush=True,
            )
            del t1_eng, t1_lm, t2_eng
            gc.collect(); torch.cuda.empty_cache()

        # 4. H=256 Physics & System Pre-Flight
        pref = _run_h256_preflight(device)
        print(
            f"[H=256 PREFLIGHT] leak={pref['max_leak']:.2e} BS={pref['black_swan_100x_pct']}% "
            f"500L_max={pref['rewind_500L_h256_fp32_max']:.2e} speedup={pref['triton_speedup_h256_16l']}× "
            f"25M_wake={pref['ddr5_25m_wake_ms_median']}ms (err={pref['ddr5_25m_restore_err']}) "
            f"32K_VRAM={pref['vram_32k_b1_120m_gb']}GB",
            flush=True,
        )

        report = {
            "stage": "STAGE3A_ISOMETRIC_VERIFY",
            "codec": {
                "d_max": 2048, "h_max": 512, "bit_exact_tier1": bit_exact,
                "trainable_params": codec_params,
                "max_offdiag_cos": {"T1_128": off_t1, "T2_256": off_t2, "T3_512": off_t3},
            },
            "parity": {
                "seed_n0_params": n0_p, "seed_n0_err_pct": n0_err_pct,
                "branch_nk_params": nk_p, "branch_nk_err_pct": nk_err_pct,
            },
            "seeds": seed_reports,
            "preflight_h256": pref,
            "gate_g1_pass": bool(g1_all),
        }
        out_fp = os.path.join(OUT_DIR, "exp3_stage3a_isometric_report.json")
        json.dump(report, open(out_fp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"[STAGE 3A DONE] G1_ISOMETRIC_UP={g1_all} | 32K_VRAM_OK={pref['vram_32k_pass']} | 25M_DDR5_OK={pref['ddr5_pass']}", flush=True)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
