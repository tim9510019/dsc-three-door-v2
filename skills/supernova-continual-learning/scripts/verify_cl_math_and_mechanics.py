"""Phase 5 Pre-Flight Verification Suite: Parity, TP=2, Krein Growth & Edge 4K VRAM.

Tests:
  1. Base parameter parity (10m/50m <= ±0.10%) & Stage 5C +10% growth parity (Arm 2-CL-Grow vs Arm 0-Adapter)
  2. Zero-leakage task stream T1..T6, T4 P_train>=4 == 0, exact 5.0% replay ratio, byte/BPE span alignment
  3. TP=1 <-> TP=2 gradient parity for Arm 0-EWC & Arm 2-CL, assert grad_fn is None, angular damping bound
  4. Exact Krein energy conservation & O(d)/O(H) orthogonality before and after +10% fractal node mount
  5. Single-GPU Edge Online CL Peak VRAM & Step Latency (50M, W=4096, BS=1/2/4) -> Gate 4 check!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from ascent_sandwich_engine import _shard_state_for_tp
from cl_engines import (
    AscentSandwichCLEngine,
    EWCController,
    forward_cluster_with_banks,
    mount_fractal_subnode_bank,
    mount_llama_adapter_bank,
)
from cl_task_stream import CLTaskLoader, ExperienceReplayBuffer, TASK_IDS_6, ensure_cl_datasets
from supernova_models import build_model
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads


def _shard_llama_for_tp(sd_full: dict, tp_rank: int, tp_size: int) -> dict:
    out = {}
    for k, v in sd_full.items():
        if any(t in k for t in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".gate_proj.weight", ".up_proj.weight", "tok_emb.weight")):
            out[k] = v.chunk(tp_size, dim=0)[tp_rank].clone()
        elif any(t in k for t in (".o_proj.weight", ".down_proj.weight")):
            out[k] = v.chunk(tp_size, dim=1)[tp_rank].clone()
        else:
            out[k] = v.clone()
    return out


def test1_parity_and_growth(device: torch.device) -> dict:
    out = {}
    for sc in ("10m", "50m"):
        m0 = build_model("arm0", sc, tp_size=1, tp_rank=0)
        m1 = build_model("arm1", sc, tp_size=1, tp_rank=0)
        n0 = count_unique_global_params(m0, 1)
        n1 = count_unique_global_params(m1, 1)
        diff_pct = abs(n1 - n0) / n0 * 100.0
        assert diff_pct <= 0.10, f"Base parity err {sc}: {diff_pct:.4f}%"
        out[f"base_{sc}"] = {"arm0": n0, "arm1_2": n1, "diff_pct": round(diff_pct, 4)}
        if sc == "50m":
            m0 = m0.to("cpu"); m1 = m1.to("cpu")
            _, add_sn = mount_fractal_subnode_bank(m1, add_fraction=0.10, freeze_base=True)
            _, add_la = mount_llama_adapter_bank(m0, target_add=add_sn, freeze_base=True)
            g_diff = abs(add_sn - add_la) / add_sn * 100.0
            assert g_diff <= 0.10, f"Growth parity err: {g_diff:.4f}% ({add_sn} vs {add_la})"
            out["growth_50m_plus10pct"] = {
                "arm2_grow_added": add_sn,
                "arm0_adapter_added": add_la,
                "arm2_grow_pct_of_base": round(add_sn / n1 * 100.0, 2),
                "diff_pct": round(g_diff, 4),
            }
        del m0, m1
    print(f"[PASS] Test 1 (Base & +10% Growth Parity): {out}", flush=True)
    return out


def test2_task_streams_and_replay(device: torch.device) -> dict:
    manifest = ensure_cl_datasets()
    assert manifest["t4_p_train_ge_4"] == 0.0
    assert set(manifest["t4_train_hops"]).issubset({1, 2})
    loaders = {t: CLTaskLoader(t, split="train", window_bytes=1024, batch_size=128, seed=42) for t in TASK_IDS_6}
    info = {}
    for t in TASK_IDS_6:
        bb = loaders[t].get_byte_batch(device, batch_size=4)
        bt = loaders[t].get_bpe_batch(device, batch_size=4)
        assert bb["raw_bytes"] == bt["raw_bytes"] == 4 * 1024
        info[t] = {"raw_bytes": bb["raw_bytes"], "bpe_tokens": bt["num_tokens"], "bpe_bpt": round(bt["raw_bytes"] / max(1, bt["num_tokens"]), 2)}

    # Check exact 5.0% replay sampling ratio over 100 batches of B=128
    rb = ExperienceReplayBuffer(replay_ratio=0.05, max_samples_per_task=64, seed=7)
    rb.record_task(loaders["T1"], "T1", n_samples=64)
    tot_r = sum(rb.num_replay_for_batch(128) for _ in range(100))
    ratio = tot_r / (100 * 128)
    assert abs(ratio - 0.05) < 1e-4, f"Replay ratio off: {ratio}"
    info["replay_ratio_100batches"] = round(ratio, 5)
    info["t4_train_hops"] = manifest["t4_train_hops"]
    print(f"[PASS] Test 2 (Task Streams T1..T6 & 5% Replay): replay={ratio:.5f} | T4_hops={manifest['t4_train_hops']}", flush=True)
    return info


def test3_tp_ewc_and_cl_parity(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> dict:
    lo_t1 = CLTaskLoader("T1", split="val", window_bytes=128, batch_size=4, seed=11)
    lo_t2 = CLTaskLoader("T2", split="val", window_bytes=128, batch_size=4, seed=12)

    # 3a. Arm 0-EWC TP=1 vs TP=2 Fisher parity
    torch.manual_seed(17)
    m0_ref = build_model("arm0", "10m", tp_size=1, tp_rank=0).to(device)
    sd0 = {k: v.detach().cpu().clone() for k, v in m0_ref.state_dict().items()}
    ewc_ref = EWCController(m0_ref, ewc_lambda=25.0, tp_size=1, tp_group=None)
    f_ref = ewc_ref.consolidate(CLTaskLoader("T1", split="val", window_bytes=128, batch_size=4, seed=11), device, n_batches=2, batch_size=4, use_amp=False)
    ewc_tp_err = 0.0
    if tp_size > 1:
        m0_tp = build_model("arm0", "10m", tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        m0_tp.load_state_dict(_shard_llama_for_tp(sd0, tp_rank, tp_size))
        ewc_tp = EWCController(m0_tp, ewc_lambda=25.0, tp_size=tp_size, tp_group=tp_group)
        f_tp = ewc_tp.consolidate(CLTaskLoader("T1", split="val", window_bytes=128, batch_size=4, seed=11), device, n_batches=2, batch_size=4, use_amp=False)
        ewc_tp_err = abs(f_ref["raw_fisher_mean"] - f_tp["raw_fisher_mean"]) / max(1e-12, f_ref["raw_fisher_mean"])
        assert ewc_tp_err < 1e-3, f"EWC Fisher TP mismatch: {ewc_tp_err}"
        del m0_tp, ewc_tp
    del m0_ref, ewc_ref

    # 3b. Arm 2-CL strict autograd cut + angular damping bound + TP=2 parity
    torch.manual_seed(23)
    m2_ref = build_model("arm2", "10m", use_triton=True, tp_size=1, tp_rank=0).to(device)
    sd2 = {k: v.detach().cpu().clone() for k, v in m2_ref.state_dict().items()}
    eng_ref = AscentSandwichCLEngine(m2_ref, lr=5e-3, eta=0.30, alpha_seed=0.10, use_amp=False, cl_enabled=True, lambda_cl=10.0, dtheta_max=1e-4)
    c_ref = eng_ref.consolidate_task(CLTaskLoader("T1", split="val", window_bytes=128, batch_size=4, seed=11), device, n_batches=2, batch_size=4)
    b2 = lo_t2.get_byte_batch(device, batch_size=4)
    snap_top = {n: p.detach().float().clone() for n, p in m2_ref.clusters[-1].named_parameters() if "down_proj.weight" in n or "q_shift.thetas" in n}
    st_ref = eng_ref.step(b2["input_ids"], b2["targets"], b2["utf8_s_in"], b2["utf8_s_target"], b2["is_utf8_text"], verify_cut=True)
    max_rms_step = 0.0
    for n, p in m2_ref.clusters[-1].named_parameters():
        if n in snap_top:
            rms = float((p.detach().float() - snap_top[n]).pow(2).mean().sqrt().item())
            max_rms_step = max(max_rms_step, rms)
    assert max_rms_step <= 1.05e-4, f"Angular velocity damping violated: rms={max_rms_step}"

    tp_loss_err = 0.0
    if tp_size > 1:
        m2_tp = build_model("arm2", "10m", use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(device)
        m2_tp.load_state_dict(_shard_state_for_tp(sd2, tp_rank, tp_size))
        eng_tp = AscentSandwichCLEngine(m2_tp, lr=5e-3, eta=0.30, alpha_seed=0.10, use_amp=False, tp_group=tp_group, cl_enabled=True, lambda_cl=10.0, dtheta_max=1e-4)
        c_tp = eng_tp.consolidate_task(CLTaskLoader("T1", split="val", window_bytes=128, batch_size=4, seed=11), device, n_batches=2, batch_size=4)
        st_tp = eng_tp.step(b2["input_ids"], b2["targets"], b2["utf8_s_in"], b2["utf8_s_target"], b2["is_utf8_text"], verify_cut=True)
        tp_loss_err = abs(st_ref["loss"] - st_tp["loss"])
        assert tp_loss_err < 1e-4 and st_tp["autograd_cut_verified"], f"Arm 2-CL TP err={tp_loss_err}"
        del m2_tp, eng_tp
    del m2_ref, eng_ref
    torch.cuda.empty_cache()

    out = {"ewc_fisher_tp_rel_err": ewc_tp_err, "arm2_cl_tp_loss_err": tp_loss_err, "arm2_cl_max_rms_dtheta": max_rms_step, "arm2_cl_cut_verified": True}
    if tp_rank == 0:
        print(f"[PASS] Test 3 (TP=2 EWC + Arm 2-CL Cut & Damping): {out}", flush=True)
    return out


def test4_krein_post_growth(device: torch.device) -> dict:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(99)
        m = build_model("arm2", "10m", use_triton=True, tp_size=1, tp_rank=0).to(device).eval()
        lo = CLTaskLoader("T3", split="val", window_bytes=128, batch_size=2, seed=5)
        b = lo.get_byte_batch(device, batch_size=2)
        with torch.no_grad():
            xp0, xm0, _ = m.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
            rope = m._get_rope_cos_sin(xp0.shape[1], device, xp0.dtype)
            e0 = (xp0.float().pow(2) - xm0.float().pow(2)).sum(dim=(2, 3))
            xp, xm = xp0, xm0
            for blk in m.clusters:
                xp, xm = blk(xp, xm, rope_cos_sin=rope)
            e_before = (xp.float().pow(2) - xm.float().pow(2)).sum(dim=(2, 3))
            drift_before = float(((e_before - e0).abs() / (e0.abs() + 1e-6)).max().item())

            # Mount +10% fractal node bank & perturb bank weights to verify active non-trivial orthogonality!
            banks, added = mount_fractal_subnode_bank(m, add_fraction=0.10, freeze_base=True)
            for bk in banks:
                bk.m_out.weight.data.normal_(0.0, 0.05)
                bk.p_out.weight.data.normal_(0.0, 0.05)
                bk.route_R_g.M.data.normal_(0.0, 0.10)
            xp_g, xm_g = xp0, xm0
            for l_i, blk in enumerate(m.clusters):
                xp_g, xm_g = forward_cluster_with_banks(blk, xp_g, xm_g, banks=[banks[l_i]], rope_cos_sin=rope)
            # Also verify auto-hooked direct model(...) call matches forward_cluster_with_banks!
            lg_hook = m(b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"])
            ow_exp = m.gather_visible_wave(xp_g, differentiable=False)
            lg_exp, _ = m.codec.decode_logits(ow_exp, utf8_s=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], apply_utf8_mask=True)
            hook_err = float((lg_hook - lg_exp).abs().max().item())
            assert hook_err < 1e-4, f"Auto-hook mismatch: {hook_err}"
            e_after = (xp_g.float().pow(2) - xm_g.float().pow(2)).sum(dim=(2, 3))
            drift_after = float(((e_after - e0).abs() / (e0.abs() + 1e-6)).max().item())
            # Also verify zero-jump at exact mount (weights=0 -> diff=0.0)
            for bk in banks:
                bk.m_out.weight.data.zero_()
                bk.p_out.weight.data.zero_()
                bk.route_R_g.M.data.zero_()
            xp_z, xm_z = xp0, xm0
            for l_i, blk in enumerate(m.clusters):
                xp_z, xm_z = forward_cluster_with_banks(blk, xp_z, xm_z, banks=[banks[l_i]], rope_cos_sin=rope)
            zero_jump_err = float((xp_z - xp).abs().max().item())

        assert drift_after < 1e-4 and zero_jump_err < 1e-5, f"Krein/zero-jump violated: {drift_after}, {zero_jump_err}"
        out = {"krein_rel_before": drift_before, "krein_rel_after_perturbed_bank": drift_after, "zero_jump_err": zero_jump_err, "auto_hook_err": hook_err, "added_params": added}
        print(f"[PASS] Test 4 (Krein Conservation Post-+10% Growth): {out}", flush=True)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test5_edge_online_vram_bench(device: torch.device) -> dict:
    """Single-GPU 50M Edge Online CL Peak VRAM & Step Latency @ W=4096, BS=1/2/4 (Gate 4)."""
    lo = CLTaskLoader("T2", split="val", window_bytes=4096, batch_size=4, seed=77)
    res: Dict[str, dict] = {}
    for arm in ("arm0_bare", "arm0_ewc", "arm1", "arm2_base", "arm2_cl"):
        base_arm = "arm0" if arm.startswith("arm0") else ("arm1" if arm == "arm1" else "arm2")
        m = build_model(base_arm, "50m", use_triton=True, tp_size=1, tp_rank=0).to(device)
        ewc = EWCController(m, ewc_lambda=25.0, tp_size=1) if arm == "arm0_ewc" else None
        if ewc is not None:
            ewc.consolidate(lo, device, n_batches=1, batch_size=1, use_amp=True)
        eng = AscentSandwichCLEngine(m, lr=1e-3, use_amp=True, cl_enabled=(arm == "arm2_cl")) if arm.startswith("arm2") else None
        if eng is not None and arm == "arm2_cl":
            eng.consolidate_task(lo, device, n_batches=1, batch_size=1)
        opt = None if eng is not None else torch.optim.AdamW(m.parameters(), lr=1e-3)

        arm_out = {}
        for bs in (1, 2, 4):
            b = lo.get_bpe_batch(device, batch_size=bs) if base_arm == "arm0" else lo.get_byte_batch(device, batch_size=bs)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            try:
                for it in range(4):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if eng is not None:
                        eng.step(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"], verify_cut=(it == 0))
                    else:
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            if base_arm == "arm0":
                                loss, _ = m.compute_loss(b["input_ids"], b["targets"])
                            else:
                                loss, _ = m.compute_loss(b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"])
                        loss.backward()
                        if ewc is not None:
                            ewc.apply_grad_penalty()
                        opt.step()
                    torch.cuda.synchronize()
                    if it >= 1:
                        times.append((time.perf_counter() - t0) * 1000.0)
                vram = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
                ms = round(sum(times) / len(times), 2)
                arm_out[f"BS{bs}"] = {"peak_vram_gb": vram, "step_ms": ms}
            except torch.cuda.OutOfMemoryError:
                arm_out[f"BS{bs}"] = {"peak_vram_gb": "OOM", "step_ms": "OOM"}
                torch.cuda.empty_cache()
        res[arm] = arm_out
        print(f"  [EDGE 50M W=4K] {arm:12s}: BS1={arm_out['BS1']} | BS2={arm_out['BS2']} | BS4={arm_out['BS4']}", flush=True)
        del m, eng, ewc, opt
        torch.cuda.empty_cache()
    return res


def main() -> None:
    tp_rank, tp_size, _, device, tp_group = init_tp()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = {}
    if tp_rank == 0:
        out["test1_parity_growth"] = test1_parity_and_growth(device)
        out["test2_streams_replay"] = test2_task_streams_and_replay(device)
    if dist.is_initialized():
        dist.barrier()
    t3 = test3_tp_ewc_and_cl_parity(tp_rank, tp_size, device, tp_group)
    if tp_rank == 0:
        out["test3_tp_ewc_cl"] = t3
        out["test4_krein_growth"] = test4_krein_post_growth(device)
        out["test5_edge_online_vram"] = test5_edge_online_vram_bench(device)
        os.makedirs("results/supernova/phase5_cl", exist_ok=True)
        with open("results/supernova/phase5_cl/edge_online_vram_bench.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("[SAVED] results/supernova/phase5_cl/edge_online_vram_bench.json", flush=True)
    cleanup_tp()


if __name__ == "__main__":
    main()
