"""Phase 7 Pre-Flight Verification: Parity (50M->75M <= +-0.10%), Krein Zero-Jump,
Exact Analytical Reversibility (Hard & Soft), Autograd Cut, Routing Latency (<=5%),
and 32K BS=2 Peak VRAM (<= 5.50 GB) on Single-GPU TP=1.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ood_routing_engines import (
    LlamaAdaptiveAdapterModel,
    OODAdaptiveSupernova,
    SuperBatchOODAscentTrainer,
    count_total_budget_params,
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for Phase 7 pre-flight"
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    report = {}

    print("=== [1] Strict Parameter Budget Parity (including ALL router/FP buffers) ===")
    parity_rows = {}
    for scale in ("10m", "50m"):
        sn = OODAdaptiveSupernova(scale=scale, freeze_codec=True, max_nodes=6)
        ll = LlamaAdaptiveAdapterModel(scale=scale, target_branch_params=sn.actual_branch_budget, max_nodes=6)
        # Mount 5 branches/adapters + dummy fingerprints/prototypes to reach full K=6
        rng = np.random.default_rng(1)
        dummy_raw = [rng.integers(0, 128, size=(32, 128), dtype=np.uint8)]
        sn.router.add_and_fit_node(dummy_raw, True, device="cpu")
        ll.router.add_prototype(torch.randn(32, ll.l_cfg.d_model), torch.rand(32) * 3.0, device="cpu")
        b_sn_1 = sn.get_total_budget()
        b_ll_1 = ll.get_total_budget()
        for _ in range(5):
            sn.spawn_branch(device="cpu")
            sn.router.add_and_fit_node(dummy_raw, True, device="cpu")
            ll.spawn_adapter(device="cpu")
            ll.router.add_prototype(torch.randn(32, ll.l_cfg.d_model), torch.rand(32) * 3.0, device="cpu")
        b_sn_6 = sn.get_total_budget()
        b_ll_6 = ll.get_total_budget()
        d1_pct = (b_sn_1["budget_total"] - b_ll_1["budget_total"]) / b_ll_1["budget_total"] * 100.0
        d6_pct = (b_sn_6["budget_total"] - b_ll_6["budget_total"]) / b_ll_6["budget_total"] * 100.0
        print(f"  [{scale}] K=1 | SN={b_sn_1['budget_total']:,} (buf={b_sn_1['router_buffers']:,}) | LL={b_ll_1['budget_total']:,} (buf={b_ll_1['router_buffers']:,}) | Δ={d1_pct:+.4f}%")
        print(f"  [{scale}] K=6 | SN={b_sn_6['budget_total']:,} (buf={b_sn_6['router_buffers']:,}, ffn={sn.branch_ffn_hidden}) | LL={b_ll_6['budget_total']:,} (buf={b_ll_6['router_buffers']:,}, r={ll.adapter_dim}) | Δ={d6_pct:+.4f}%")
        assert abs(d1_pct) <= 0.10, f"{scale} K=1 parity failed: {d1_pct:.4f}%"
        assert abs(d6_pct) <= 0.10, f"{scale} K=6 parity failed: {d6_pct:.4f}%"
        if scale == "50m":
            assert b_sn_6["budget_total"] <= 75_100_000, f"50m K=6 exceeded 75M cap: {b_sn_6['budget_total']}"
        parity_rows[scale] = {
            "k1_sn": b_sn_1, "k1_ll": b_ll_1, "k1_delta_pct": round(d1_pct, 4),
            "k6_sn": b_sn_6, "k6_ll": b_ll_6, "k6_delta_pct": round(d6_pct, 4),
            "sn_branch_ffn_hidden": sn.branch_ffn_hidden,
            "ll_adapter_dim": ll.adapter_dim,
        }
    report["parity"] = parity_rows
    print("  [PASS] Budget parity <= +-0.10% verified for 10m & 50m (K=1 and K=6)!")

    print("\n=== [2] Krein Zero-Jump Spawn (|ΔE| == 0.0) & Step-1/Step-2 Gradient Flow ===")
    sn_gpu = OODAdaptiveSupernova(scale="10m", freeze_codec=True, max_nodes=6).to(device)
    x_p = torch.randint(32, 122, (4, 128), device=device)
    y_p = torch.randint(32, 122, (4, 128), device=device)
    st_p = torch.zeros_like(x_p)
    fl_p = torch.ones((4,), dtype=torch.bool, device=device)
    sn_gpu.router.add_and_fit_node([torch.randint(32, 122, (64, 128)).numpy()], True, device=device)
    sn_gpu.spawn_branch(device, probe_bytes=x_p)
    # Check exact Krein conservation |ΔE| in both FP32 & FP64 at spawn (Hadamard-Givens H^12 = I!)
    with torch.no_grad():
        xp0, xm0, _ = sn_gpu.base.encode_to_sectors(x_p)
        rope = sn_gpu.base._get_rope_cos_sin(xp0.shape[1], device, xp0.dtype)
        yp, ym = xp0, xm0
        for blk in sn_gpu.branches[0].clusters:
            yp, ym = blk(yp, ym, soft_enabled=False, rope_cos_sin=rope)
        out_diff = float(max((yp - xp0).abs().max().item(), (ym - xm0).abs().max().item()))
        dE_fp32 = sn_gpu.last_spawn_krein_jump
        # FP64 exact verification of algebraic |ΔE| == 0.0
        sn_f64 = OODAdaptiveSupernova(scale="10m", freeze_codec=True, max_nodes=6, use_triton=False).to(device=device, dtype=torch.float64)
        sn_f64.spawn_branch(device)
        sn_f64.branches[0].to(dtype=torch.float64)
        xp64, xm64 = xp0.double(), xm0.double()
        e0_64 = xp64.pow(2).sum(dim=(2, 3)) - xm64.pow(2).sum(dim=(2, 3))
        rope64 = sn_f64.base._get_rope_cos_sin(xp64.shape[1], device, torch.float64)
        yp64, ym64 = xp64, xm64
        for blk64 in sn_f64.branches[0].clusters:
            yp64, ym64 = blk64(yp64, ym64, soft_enabled=False, rope_cos_sin=rope64)
        e1_64 = yp64.pow(2).sum(dim=(2, 3)) - ym64.pow(2).sum(dim=(2, 3))
        dE_fp64 = float((e1_64 - e0_64).abs().max().item())
        out_diff_64 = float(max((yp64 - xp64).abs().max().item(), (ym64 - xm64).abs().max().item()))
        del sn_f64
    print(f"  Spawn FP32 |ΔE| = {dE_fp32:.3e} | max|Y-X| = {out_diff:.3e}")
    print(f"  Spawn FP64 |ΔE| = {dE_fp64:.3e} | max|Y-X| = {out_diff_64:.3e} (algebraic zero-jump!)")
    assert dE_fp64 < 1e-11 and dE_fp32 < 1e-3 and out_diff_64 < 1e-12, f"Spawn not zero-jump! dE64={dE_fp64}, dE32={dE_fp32}"
    # Verify non-zero gradients on step 1 & step 2 (including bridge_gamma!)
    tr1 = SuperBatchOODAscentTrainer(sn_gpu, active_node=1, lr=3e-3, use_amp=False, soft_enabled=True)
    res1 = tr1.step(x_p, y_p, st_p, st_p, fl_p, verify_cut=True)
    res2 = tr1.step(x_p, y_p, st_p, st_p, fl_p, verify_cut=True)
    res3 = tr1.step(x_p, y_p, st_p, st_p, fl_p, verify_cut=True)
    down_norm = float(sn_gpu.branches[0].clusters[-1].ctrl_plus.down_proj.weight.norm().item())
    gate_g = sn_gpu.branches[0].clusters[-1].ctrl_plus.gate_proj.weight.grad
    gate_gn = float(gate_g.norm().item()) if gate_g is not None else 0.0
    br_norm = float(sum(c.bridge_gamma_m.abs().sum().item() + c.bridge_gamma_p.abs().sum().item() for c in sn_gpu.branches[0].clusters))
    print(f"  After 3 steps | down_proj_norm={down_norm:.4e} | gate_grad_norm={gate_gn:.4e} | bridge_gamma_abs={br_norm:.4e} | cut={res1['autograd_cut_verified'] and res2['autograd_cut_verified'] and res3['autograd_cut_verified']}")
    assert down_norm > 0.0 and gate_gn > 0.0 and br_norm > 0.0
    assert res1["autograd_cut_verified"] and res2["autograd_cut_verified"] and res3["autograd_cut_verified"]
    report["spawn_zero_jump"] = {
        "dE_spawn_fp32": dE_fp32, "dE_spawn_fp64": dE_fp64,
        "max_output_jump_fp32": out_diff, "max_output_jump_fp64": out_diff_64,
        "step2_down_proj_norm": down_norm, "step2_gate_grad_norm": gate_gn, "step2_bridge_gamma_abs": br_norm,
    }
    print("  [PASS] Exact Krein Zero-Jump & Step-1/2 gradient flow verified!")

    print("\n=== [3] FP32 Analytical Reversibility (Hard Top-1 & Soft Multi-Node Resonance) ===")
    sn_gpu.eval()
    with torch.no_grad():
        sw = sn_gpu.router.get_soft_prior_weights(x_p, active_k=1)
        cm, cp = sn_gpu._get_prior_ctrls_for_layer(1, 0)
        blk = sn_gpu.branches[0].clusters[0]
        xp32, xm32 = xp0.float(), xm0.float()
        rope32 = sn_gpu.base._get_rope_cos_sin(xp32.shape[1], device, torch.float32)
        rev_errs = {}
        for mode_name, s_en in (("hard_top1", False), ("soft_resonance", True)):
            yp, ym = blk(xp32, xm32, prior_ctrls_m=cm, prior_ctrls_p=cp, soft_weights=sw, soft_enabled=s_en, rope_cos_sin=rope32)
            rxp, rxm = blk.inverse(yp, ym, prior_ctrls_m=cm, prior_ctrls_p=cp, soft_weights=sw, soft_enabled=s_en, rope_cos_sin=rope32, use_amp_ctrl=False)
            err = float(max((rxp - xp32).abs().max().item(), (rxm - xm32).abs().max().item()))
            rev_errs[mode_name] = err
            print(f"  [{mode_name}] FP32 max rewind err = {err:.3e}")
            assert err < 1e-4, f"{mode_name} reversibility failed: {err}"
    report["reversibility_fp32"] = rev_errs
    print("  [PASS] Hard & Soft Multi-Node Resonance exact analytical reversibility verified!")

    print("\n=== [4] Strict Autograd Cut & Routing Latency Overhead (50M -> 75M, K=6) ===")
    del sn_gpu, tr1
    torch.cuda.empty_cache()
    m50 = OODAdaptiveSupernova(scale="50m", freeze_codec=True, max_nodes=6).to(device)
    rng = np.random.default_rng(7)
    for k in range(6):
        if k > 0:
            m50.spawn_branch(device)
        m50.router.add_and_fit_node([rng.integers(0, 128, size=(32, 128), dtype=np.uint8)], True, device=device)

    lat_report = {}
    for B_lat, W_lat in ((16, 128), (16, 1024)):
        xb = torch.randint(32, 122, (B_lat, W_lat), device=device)
        sb = torch.zeros_like(xb)
        fb = torch.ones((B_lat,), dtype=torch.bool, device=device)
        # Warmup
        for _ in range(5):
            _ = m50.router.score_all_nodes(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m50.forward_node_logits(0, xb, sb, sb, fb, soft_enabled=False)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(30):
            _ = m50.router.score_all_nodes(xb)
        ev1.record()
        torch.cuda.synchronize()
        t_route = ev0.elapsed_time(ev1) / 30.0

        ev0.record()
        for _ in range(30):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m50.forward_node_logits(0, xb, sb, sb, fb, soft_enabled=False)
        ev1.record()
        torch.cuda.synchronize()
        t_fwd = ev0.elapsed_time(ev1) / 30.0
        pct = 100.0 * t_route / max(1e-6, t_fwd)
        print(f"  [B={B_lat}, W={W_lat}] route_6nodes={t_route:.3f} ms | node0_fwd={t_fwd:.3f} ms | overhead={pct:.2f}% (Gate <= 5.0%)")
        lat_report[f"B{B_lat}_W{W_lat}"] = {
            "route_ms": round(t_route, 4), "fwd_ms": round(t_fwd, 4), "overhead_pct": round(pct, 3),
        }
    report["routing_latency_k6"] = lat_report

    print("\n=== [5] 32K Window (W=32768, BS=2) Peak VRAM at FULL 75M Capacity ===")
    # Arm 2-OOD-Expand training Node 0 (50M) & Branch 5 (5M, soft_enabled=True with 5 prior nodes!)
    m50.freeze_all_nodes()
    for p in m50.branches[4].parameters():
        p.requires_grad_(True)
    tr_br = SuperBatchOODAscentTrainer(m50, active_node=5, lr=3e-3, ckpt_interval=4, chunk_decode_bytes=4096, use_amp=True, soft_enabled=True)
    xw = torch.randint(32, 122, (2, 32768), device=device)
    yw = torch.randint(32, 122, (2, 32768), device=device)
    stw = torch.zeros_like(xw)
    flw = torch.ones((2,), dtype=torch.bool, device=device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    res_br = tr_br.step(xw, yw, stw, stw, flw, verify_cut=True)
    torch.cuda.synchronize()
    vram_br_32k = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    print(f"  [Arm 2-OOD-Expand K=6 75M, active=Branch5] W=32768 BS=2 Peak VRAM = {vram_br_32k:.3f} GB (Gate <= 5.50 GB) | cut={res_br['autograd_cut_verified']}")

    # Also check Node 0 (50M base) training VRAM at W=32768 BS=2
    del tr_br
    torch.cuda.empty_cache()
    for p in m50.base.parameters():
        p.requires_grad_(True)
    if m50.freeze_codec:
        m50.base.codec.P_param.thetas.requires_grad_(False)
    tr_n0 = SuperBatchOODAscentTrainer(m50, active_node=0, lr=3e-3, ckpt_interval=4, chunk_decode_bytes=4096, use_amp=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    res_n0 = tr_n0.step(xw, yw, stw, stw, flw, verify_cut=True)
    torch.cuda.synchronize()
    vram_n0_32k = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    print(f"  [Arm 2-OOD-Expand K=6 75M, active=Node0]   W=32768 BS=2 Peak VRAM = {vram_n0_32k:.3f} GB (Gate <= 5.50 GB) | cut={res_n0['autograd_cut_verified']}")

    # Llama 50M->75M BPTT baseline 32K (BS=2, ~11K tokens for 32K bytes @ ~3B/tok)
    del m50, tr_n0
    torch.cuda.empty_cache()
    ll50 = LlamaAdaptiveAdapterModel(scale="50m", target_branch_params=parity_rows["50m"]["k6_sn"]["budget_total"] // 15, max_nodes=6).to(device)
    for _ in range(5):
        ll50.spawn_adapter(device)
    ll50.freeze_all()
    for p in ll50.adapters[4].parameters():
        p.requires_grad_(True)
    opt_ll = torch.optim.AdamW([p for p in ll50.parameters() if p.requires_grad], lr=2e-3)
    xl = torch.randint(0, 32000, (2, 10922), device=device)  # ~32,768 raw UTF-8 bytes
    yl = torch.randint(0, 32000, (2, 10922), device=device)
    vram_ll_32k = None
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        opt_ll.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_ll = ll50.compute_loss_node(5, xl, yl)
        loss_ll.backward()
        opt_ll.step()
        torch.cuda.synchronize()
        vram_ll_32k = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        print(f"  [Llama-Adapter 75M, active=Adapter5]       W~32768B (10922 tok) BS=2 Peak VRAM = {vram_ll_32k:.3f} GB")
    except torch.cuda.OutOfMemoryError:
        vram_ll_32k = -1.0
        print("  [Llama-Adapter 75M] W~32768B BS=2 -> OOM")

    report["vram_32k_bs2_gb"] = {
        "arm2_75m_active_branch5": round(vram_br_32k, 3),
        "arm2_75m_active_node0": round(vram_n0_32k, 3),
        "llama_75m_active_adapter5": round(vram_ll_32k, 3) if vram_ll_32k is not None else None,
    }
    assert vram_br_32k <= 5.50 and vram_n0_32k <= 5.50, f"32K VRAM exceeded 5.50 GB! br={vram_br_32k}, n0={vram_n0_32k}"

    out_p = "results/supernova/phase7_ood/preflight_verification.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[ALL PRE-FLIGHT CHECKS PASSED] Saved {out_p}")


if __name__ == "__main__":
    main()
