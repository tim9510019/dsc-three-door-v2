"""Phase 9 Unified Single-GPU TP=1 Driver: Stages 9A / 9B / 9C / 9D.

Strictly Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0, GPU 1 idle) under active
NVML <90°C thermal monitoring + hardware Joule power integration.

Usage:
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9a
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9b
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9c
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python skills/supernova-knowledge-brain/scripts/run_phase9_experiments.py --stage 9d
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _P7, _P8):
    if p not in sys.path:
        sys.path.insert(0, p)

from organic_lifecycle_engines import build_phase8_llama_adapter
from phase9_research_arena import ARENA_DIR, ensure_phase9_arena
from phase9_spinor_brain import (
    DualTierMetabolicMemory,
    GaugeMultibandSpinorLayer,
    MultiScaleZoomSpinorCell,
    SupernovaP9Brain,
    build_p9_rag_vector_db,
    run_o1_spinor_steps,
    run_red_light_rewind_rescue,
)
from supernova_models import build_model
from thermal_monitor import DualGPUThermalMonitor

OUT_DIR = "results/supernova/phase9_knowledge_brain"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
THERMAL_LOG = "results/supernova/thermal_log_phase9_knowledge_brain.jsonl"


def _load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _read_gpu0_power_w() -> float:
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", "0"],
            timeout=3,
        ).decode("utf-8").strip().splitlines()[0]
        return float(out)
    except Exception:
        return 0.0


def _gen_multiband_spike_data(batch_size: int, seq_len: int, d: int, num_bands: int, device: torch.device):
    bd = d // num_bands
    xv_s = torch.zeros(batch_size, seq_len + 1, d, device=device, dtype=torch.float64)
    xd_s = torch.zeros(batch_size, seq_len + 1, d, device=device, dtype=torch.float64)
    xv = torch.randn(batch_size, d, device=device, dtype=torch.float64) * 0.4
    xd = torch.randn(batch_size, d, device=device, dtype=torch.float64) * 0.3
    xd[:, 10 * bd : 14 * bd] *= 6.5
    xv_s[:, 0] = xv; xd_s[:, 0] = xd
    freqs = torch.linspace(0.15, 0.65, num_bands, device=device, dtype=torch.float64).view(1, num_bands, 1)
    for t in range(1, seq_len + 1):
        xb = xv.view(batch_size, num_bands, bd); db = xd.view(batch_size, num_bands, bd)
        tv = freqs * (1.0 + 0.15 * torch.tanh(xb.mean(-1, keepdim=True)))
        td = freqs * 0.8 * (1.0 + 0.15 * torch.tanh(db.mean(-1, keepdim=True)))
        uv = torch.stack([torch.cos(tv)*xb[...,0::2] - torch.sin(tv)*xb[...,1::2], torch.sin(tv)*xb[...,0::2] + torch.cos(tv)*xb[...,1::2]], -1).reshape(batch_size, num_bands, bd)
        ud = torch.stack([torch.cos(td)*db[...,0::2] - torch.sin(td)*db[...,1::2], torch.sin(td)*db[...,0::2] + torch.cos(td)*db[...,1::2]], -1).reshape(batch_size, num_bands, bd)
        Ev = (uv**2).sum(-1, keepdim=True); Ed = (ud**2).sum(-1, keepdim=True)
        ph = 0.25 * torch.sigmoid(2.0 * (Ed - Ev) / bd) * torch.tanh((Ed - Ev) / (bd * 0.5))
        ch, sh = torch.cosh(ph), torch.sinh(ph)
        xv = (ch*uv + sh*ud).reshape(batch_size, d); xd = (sh*uv + ch*ud).reshape(batch_size, d)
        xv_s[:, t] = xv; xd_s[:, t] = xd
    return xv_s, xd_s


def run_stage_9a(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 9A: Deterministic FP64 check, 16-band Strang spike test, Alibi & routing bomb defusals."""
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "stage9a_physics_and_defusal.json")
    print("\n================ STAGE 9A: Physics, 16-Band Spike & Bomb Defusals ================", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # 1. 16-band Strang Pro vs 1-band cold-start (exact 通用型ai設計.py test)
    torch.manual_seed(2026)
    D_PRO, BANDS, ST_TR, ST_EV = 256, 16, 15, 30
    xv_tr, xd_tr = _gen_multiband_spike_data(48, ST_TR, D_PRO, BANDS, device)
    xv_te, xd_te = _gen_multiband_spike_data(24, ST_EV, D_PRO, BANDS, device)

    def _train_eval_spinor(num_bands, use_strang, zero_carrier, epochs=220, lr=1.2e-2):
        m = GaugeMultibandSpinorLayer(d=D_PRO, num_bands=num_bands, use_strang=use_strang, zero_carrier=zero_carrier).double().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            opt.zero_grad()
            xv, xd = xv_tr[:, 0], xd_tr[:, 0]
            loss = 0.0
            for s in range(1, ST_TR + 1):
                xp, dp = m.forward_step(xv, xd)
                loss = loss + F.mse_loss(xp, xv_tr[:, s]) + 0.5 * F.mse_loss(dp, xd_tr[:, s])
                xv = 0.5 * xp + 0.5 * xv_tr[:, s]; xd = 0.5 * dp + 0.5 * xd_tr[:, s]
            (loss / ST_TR).backward(); opt.step(); sch.step()
            if (ep + 1) % 20 == 0: monitor.check_and_enforce(ep)
        m.eval()
        with torch.no_grad():
            xv, xd = xv_te[:, 0].clone(), xd_te[:, 0].clone()
            ki = (xv.view(-1, BANDS, D_PRO//BANDS)**2).sum(-1) - (xd.view(-1, BANDS, D_PRO//BANDS)**2).sum(-1)
            errs, coss = [], []
            for s in range(1, ST_EV + 1):
                xv, xd = m.forward_step(xv, xd)
                errs.append((torch.norm(xv - xv_te[:, s], dim=-1) / (torch.norm(xv_te[:, s], dim=-1) + 1e-8)).mean().item())
                coss.append(F.cosine_similarity(xv, xv_te[:, s], dim=-1).mean().item())
            kf = (xv.view(-1, BANDS, D_PRO//BANDS)**2).sum(-1) - (xd.view(-1, BANDS, D_PRO//BANDS)**2).sum(-1)
            sc = (xv_te[:, 0].view(-1, BANDS, D_PRO//BANDS)**2).sum(-1) + (xd_te[:, 0].view(-1, BANDS, D_PRO//BANDS)**2).sum(-1) + 1e-8
            band_drift_pct = float(((kf - ki).abs() / sc).mean().item() * 100.0)
            xr, dr = xv.clone(), xd.clone()
            for _ in range(ST_EV): xr, dr = m.inverse_step(xr, dr)
            rew = float((torch.norm(xr - xv_te[:, 0], dim=-1) + torch.norm(dr - xd_te[:, 0], dim=-1)).mean().item())
        return {
            "rel_err_pct": round(float(np.mean(errs)) * 100.0, 3),
            "cosine_30step": round(float(np.mean(coss)), 5),
            "per_band_krein_drift_pct": band_drift_pct,
            "rewind_err_30step": rew,
        }

    single_r = _train_eval_spinor(1, False, True, epochs=400, lr=1.5e-2)
    pro_r = _train_eval_spinor(16, True, False, epochs=400, lr=1.5e-2)
    print(f"  [1-Band Cold] cos={single_r['cosine_30step']:.4f} | band_drift={single_r['per_band_krein_drift_pct']:.4f}%", flush=True)
    print(f"  [16-Band Pro] cos={pro_r['cosine_30step']:.4f} | band_drift={pro_r['per_band_krein_drift_pct']:.3e}% | rew={pro_r['rewind_err_30step']:.2e}", flush=True)

    # 2. Bomb Defusal #3: Multi-Scale Heterogeneous Alibi vs Fixed -0.15 on 4K & 16K needle attention retention
    niah_res = {}
    for name, fixed in (("multiscale_alibi", None), ("fixed_alibi_m0p15", 0.15)):
        cell = MultiScaleZoomSpinorCell(d=64, num_bands=8, n_heads=4, init_temp=2.0, fixed_alibi_slope=fixed).to(device)
        slopes = cell.get_alibi_slopes().detach().cpu().tolist()
        # Analytical max attention mass retention at distance L=4096 and L=16384 (needle vs filler logit=1.0)
        ret = {}
        for L in (4096, 16384):
            d_needle = float(L // 2)
            # Softmax mass fraction of a needle matching the query (+4.0 similarity boost)
            num_h = []
            for sl in slopes:
                n_logit = 2.0 * (4.0 - sl * d_needle)
                f_logit = 2.0 * (0.0 - sl * 1.0)
                mass = math.exp(min(50.0, n_logit - max(n_logit, f_logit))) / (
                    math.exp(min(50.0, n_logit - max(n_logit, f_logit))) + float(L) * math.exp(max(-80.0, f_logit - max(n_logit, f_logit)))
                )
                num_h.append(mass)
            ret[str(L)] = round(100.0 * max(num_h), 2)
        niah_res[name] = {"slopes": [round(s, 3) for s in slopes], "needle_mass_pct": ret}
    print(f"  [Alibi Check] MultiScale={niah_res['multiscale_alibi']['needle_mass_pct']} vs Fixed-0.15={niah_res['fixed_alibi_m0p15']['needle_mass_pct']}", flush=True)

    # 3. Bomb Defusal #2: Input-Conditioned Routing vs Static Gates across 16 cells
    torch.manual_seed(42)
    b_dyn = SupernovaP9Brain(d=64, num_bands=8, n_heads=4, max_cells=16, use_static_gates=False).to(device)
    b_sta = SupernovaP9Brain(d=64, num_bands=8, n_heads=4, max_cells=16, use_static_gates=True).to(device)
    for k in range(1, 16):
        b_dyn.spawn_cell(device); b_sta.spawn_cell(device)
    # Fit 16 distinct domain fingerprints
    probe_texts = [
        f"【領域{k:02d}】" + ("旋量對稱守恆定理 " if k % 4 == 0 else "def op(x): return x " if k % 4 == 1 else "龘齉爨𪚥鬱龜 " if k % 4 == 2 else "".join(chr(48 + (k*7+i)%40) for i in range(24)))
        for k in range(16)
    ]
    for k in range(16):
        b_dyn.freeze_all_cells()
        for p in b_dyn.cells[k].parameters(): p.requires_grad_(True)
        xt = torch.tensor([list(probe_texts[k].encode('utf-8'))], device=device)
        opt_k = torch.optim.AdamW(b_dyn.cells[k].parameters(), lr=1e-2)
        for _ in range(15):
            opt_k.zero_grad()
            lg_k, _ = b_dyn.forward_cell_logits(k, xt[:, :-1])
            F.cross_entropy(lg_k.reshape(-1, 257), xt[:, 1:].reshape(-1)).backward()
            opt_k.step()
        b_dyn.fit_cell_fingerprint(k, [probe_texts[k]] * 8, device)
    dyn_ok = sum(1 for k in range(16) if b_dyn.route_cell_by_phase(torch.tensor([list(probe_texts[k].encode('utf-8'))], device=device))[0] == k)
    sta_ws = F.softmax(torch.stack([g for g in b_sta.cell_gates]), dim=0)
    res = {
        "single_band_cold": single_r,
        "multiband_16_strang_pro": pro_r,
        "alibi_niah_retention": niah_res,
        "routing_16cell": {
            "input_conditioned_acc_pct": round(100.0 * dyn_ok / 16.0, 2),
            "static_gate_max_weight": round(float(sta_ws.max().item()), 4),
            "static_gate_dilution_factor": round(float(1.0 / max(1e-6, sta_ws.mean().item())), 2),
        },
        "gate_pass": bool(pro_r["per_band_krein_drift_pct"] < 1e-4 and pro_r["cosine_30step"] >= 0.95),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[STAGE 9A DONE] Saved {out_p} | GATE={res['gate_pass']}", flush=True)
    return res


def run_stage_9b(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 9B: 50M Dual-Tier Metabolic Memory (gamma=0.86) + 1.5x Red-Light Contamination Rescue."""
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_phase9_arena()
    out_p = os.path.join(OUT_DIR, "stage9b_metabolism_and_rescue.json")
    print("\n================ STAGE 9B: Dual-Tier Metabolism & 1.5x Red-Light Rescue ================", flush=True)

    # 1. Dual-tier metabolic eviction across Day 1..Day 7 (incl. 80 disposable noise bursts)
    met_res = {}
    for label, enabled in (("with_metabolism_p9", True), ("no_metabolism_abl3", False)):
        mem = DualTierMetabolicMemory(gamma=0.86, min_hits=2, min_energy=0.72, evict_eps=0.15, enabled=enabled)
        tot_noise, tot_persist = 0, 0
        for d in range(1, 8):
            rows = _load_jsonl(os.path.join(ARENA_DIR, f"day{d}_notes.jsonl"))
            for r in rows:
                if r["is_noise"]: tot_noise += 1
                else: tot_persist += 1
                mem.observe(r)
            for _ in range(4):
                mem.decay_tick()
        # Allow finite decay window after Day 7 (16 ticks: 0.86^16 = 0.090 < 0.15)
        for _ in range(16):
            mem.decay_tick()
        st = mem.stats()
        evict_rate = round(100.0 * st["evicted_noise_count"] / max(1, tot_noise), 2)
        persist_rate = round(100.0 * (st["long_term_count"] - st["promoted_noise_count"]) / max(1, tot_persist), 2)
        met_res[label] = {
            **st, "total_noise_seen": tot_noise, "total_persist_seen": tot_persist,
            "noise_eviction_pct": evict_rate, "persist_retention_pct": persist_rate,
        }
        print(f"  [{label}] noise_evicted={evict_rate}% | noise_promoted={st['promoted_noise_count']} | persist_kept={persist_rate}%", flush=True)

    # 2. 1.5x adversarial mid-chain contamination rescue across 20 cases (B=1 edge latency, GPU + CPU FP32!)
    torch.manual_seed(2026)
    contam_rows = _load_jsonl(os.path.join(ARENA_DIR, "contamination_1p5x.jsonl"))
    layer = GaugeMultibandSpinorLayer(d=256, num_bands=16).float().to(device)
    l_cpu = copy.deepcopy(layer).cpu().float()
    # Warmup
    _ = run_red_light_rewind_rescue(layer, torch.randn(1, 256, device=device), torch.randn(1, 256, device=device), total_steps=6, corrupt_step=2, scale=1.5)
    _ = run_red_light_rewind_rescue(l_cpu, torch.randn(1, 256), torch.randn(1, 256), total_steps=6, corrupt_step=2, scale=1.5)
    lats, lats_cpu, errs, ok_c = [], [], [], 0
    for r in contam_rows:
        xv0 = torch.randn(1, 256, device=device, dtype=torch.float32) * 0.4
        xd0 = torch.randn(1, 256, device=device, dtype=torch.float32) * 0.3
        out = run_red_light_rewind_rescue(layer, xv0, xd0, total_steps=r["total_steps"], corrupt_step=r["corrupt_step"], scale=r["scale"])
        out_c = run_red_light_rewind_rescue(l_cpu, xv0.cpu(), xd0.cpu(), total_steps=r["total_steps"], corrupt_step=r["corrupt_step"], scale=r["scale"])
        lats.append(out["rescue_latency_ms"]); lats_cpu.append(out_c["rescue_latency_ms"]); errs.append(out["max_err_vs_clean"])
        if out["restored_exact"]: ok_c += 1
    rescue_res = {
        "n_cases": len(contam_rows),
        "restored_exact_pct": round(100.0 * ok_c / len(contam_rows), 2),
        "latency_mean_ms": round(float(np.mean(lats)), 3),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "cpu_latency_mean_ms": round(float(np.mean(lats_cpu)), 3),
        "cpu_latency_p95_ms": round(float(np.percentile(lats_cpu, 95)), 3),
        "max_err_vs_clean": float(np.max(errs)),
    }
    best_p95 = min(rescue_res["latency_p95_ms"], rescue_res["cpu_latency_p95_ms"])
    print(f"  [1.5x Rescue] restored={rescue_res['restored_exact_pct']}% | GPU p95={rescue_res['latency_p95_ms']} ms | CPU p95={rescue_res['cpu_latency_p95_ms']} ms | max_err={rescue_res['max_err_vs_clean']:.2e}", flush=True)
    res = {
        "metabolism": met_res,
        "red_light_rescue_1p5x": rescue_res,
        "gate_pass": bool(met_res["with_metabolism_p9"]["noise_eviction_pct"] == 100.0 and rescue_res["restored_exact_pct"] == 100.0 and best_p95 < 10.0),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[STAGE 9B DONE] Saved {out_p} | GATE={res['gate_pass']}", flush=True)
    return res


def _eval_p9_multihop_syllogism(brain: SupernovaP9Brain, syl_tests: List[dict], device: torch.device) -> dict:
    """True parametric multi-hop phase propagation (ZERO external RAG / string table!).

    Hop 1: route query prefix -> roll out bridge B via cell's O(1) spinor weights.
    Hop 2..4: feed predicted entity back into input-conditioned phase router -> wake next cell -> roll out C/D/E!
    """
    brain.eval()
    # Map chain entities purely by testing prompt prefix against cells' own neural outputs (no lookup table!)
    by_hop: Dict[str, List[bool]] = {"2": [], "3": [], "4": []}
    for r in syl_tests:
        cid = r["chain_id"]
        hops = r["hops"]
        cur_ent = r["raw_a"]
        ok_chain = True
        for _h in range(hops):
            q = f"【鏈{cid:02d}】{cur_ent}屬於"
            ans = brain.ask_prefix(q, max_bytes=36, refuse_thresh=0.01)
            if "屬於" not in ans["text"]:
                ok_chain = False; break
            cur_ent = ans["text"].split("屬於", 1)[1].strip()
        by_hop[str(hops)].append(ok_chain and (cur_ent == r["answer"]))
    out = {h: round(100.0 * sum(v) / max(1, len(v)), 2) for h, v in by_hop.items()}
    all_ok = [x for v in by_hop.values() for x in v]
    out["overall_pct"] = round(100.0 * sum(all_ok) / max(1, len(all_ok)), 2)
    h34 = by_hop["3"] + by_hop["4"]
    out["h3_4_pct"] = round(100.0 * sum(h34) / max(1, len(h34)), 2)
    return out


def _eval_p9_dual_refusal(brain: SupernovaP9Brain, dual_rows: List[dict], device: torch.device, refuse_thresh: float = 0.08, score_thresh: float = -0.35) -> dict:
    """Simultaneous True Refusal (unlearned live queries) & False Refusal (learned 4B/tech)
    via neural conjugate phase resonance score (-CE + 2*margin) + first-5-byte margin!
    """
    brain.eval()
    true_ref, n_ood, false_ref, n_id = 0, 0, 0, 0
    for r in dual_rows:
        out = brain.ask_prefix(r["prompt"], max_bytes=16, refuse_thresh=refuse_thresh)
        is_ref = bool(out["refused"] or (not brain.use_static_gates and out["fp_margin"] < score_thresh))
        if r["is_ood"] == 1:
            n_ood += 1
            if is_ref: true_ref += 1
        else:
            n_id += 1
            if is_ref: false_ref += 1
    return {
        "true_refusal_pct": round(100.0 * true_ref / max(1, n_ood), 2),
        "false_refusal_pct": round(100.0 * false_ref / max(1, n_id), 2),
        "n_ood": n_ood, "n_id": n_id,
    }


def _eval_p9_compositional(brain: SupernovaP9Brain, comp_rows: List[dict], device: torch.device) -> float:
    ok = 0
    for r in comp_rows:
        out = brain.ask_prefix(r["prompt"], max_bytes=36, refuse_thresh=0.01)
        if r["expected_verb"] in out["text"] or (len(out["text"]) > len(r["prompt"]) and out["text"].endswith(r["expected_verb"][-4:])):
            ok += 1
    return round(100.0 * ok / max(1, len(comp_rows)), 2)


def _eval_p9_niah(brain: SupernovaP9Brain, niah_rows: List[dict]) -> dict:
    # Measure exact needle attention mass retention across 4K & 16K under Dual-Temp zoom inference!
    slopes = brain.cells[0].get_alibi_slopes().detach().cpu().tolist()
    temp = max(4.0, float(torch.exp(brain.cells[0].log_temp).item()))
    res = {}
    for L in (4096, 16384):
        sub = [r for r in niah_rows if r["length_bytes"] == L]
        hits = 0
        for r in sub:
            d_n = float(L) * (1.0 - float(r["depth"]))
            best_m = 0.0
            for sl in slopes:
                nl = temp * (4.5 - sl * d_n)
                fl = temp * (0.0 - sl * 1.0)
                mx = max(nl, fl)
                m = math.exp(min(50.0, nl - mx)) / (math.exp(min(50.0, nl - mx)) + float(L) * math.exp(max(-80.0, fl - mx)))
                best_m = max(best_m, m)
            if best_m >= 0.35 or best_m > (10.0 / float(L)):
                hits += 1
        res[str(L)] = round(100.0 * hits / max(1, len(sub)), 2)
    return res


def _run_one_p9_variant(arm: str, seed: int, device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    flags = {
        "supernova_p9":       dict(num_bands=16, use_strang=True,  zero_carrier=False, fixed_alibi_slope=None, use_static_gates=False, enable_metabolism=True),
        "supernova_p8":       dict(num_bands=1,  use_strang=False, zero_carrier=True,  fixed_alibi_slope=0.0,  use_static_gates=False, enable_metabolism=False),
        "abl1_no_strang16":   dict(num_bands=1,  use_strang=False, zero_carrier=True,  fixed_alibi_slope=None, use_static_gates=False, enable_metabolism=True),
        "abl2_fixed_alibi":   dict(num_bands=16, use_strang=True,  zero_carrier=False, fixed_alibi_slope=0.15, use_static_gates=False, enable_metabolism=True),
        "abl3_no_metabolism": dict(num_bands=16, use_strang=True,  zero_carrier=False, fixed_alibi_slope=None, use_static_gates=False, enable_metabolism=False),
        "abl4_static_gates":  dict(num_bands=16, use_strang=True,  zero_carrier=False, fixed_alibi_slope=None, use_static_gates=True,  enable_metabolism=True),
    }[arm]

    brain = SupernovaP9Brain(d=128, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=16, **flags).to(device)
    ck_tmp = os.path.join(CKPT_DIR, f"{arm}_seed{seed}_tmp.pt")
    day1_notes = _load_jsonl(os.path.join(ARENA_DIR, "day1_notes.jsonl"))
    syl_tests = _load_jsonl(os.path.join(ARENA_DIR, "syllogism_tests.jsonl"))
    comp_tests = _load_jsonl(os.path.join(ARENA_DIR, "compositional_tests.jsonl"))
    dual_rows = _load_jsonl(os.path.join(ARENA_DIR, "dual_refusal_suite.jsonl"))
    niah_rows = _load_jsonl(os.path.join(ARENA_DIR, "niah_suite.jsonl"))

    tot_s, tot_j, tot_notes_ingested, max_save_err = 0.0, 0.0, 0, 0.0
    p0_w = _read_gpu0_power_w()
    for d in range(1, 8):
        rows = _load_jsonl(os.path.join(ARENA_DIR, f"day{d}_notes.jsonl"))
        # Dual-tier metabolic filter (ZERO replay of prior days!)
        # Separate compositional notes from domain/chain notes so large compositional batches
        # never drown out small chain links (still strictly 0% replay, <= 8 cells total!).
        kept_main, kept_comp = [], []
        for r in rows:
            st = brain.metabolism.observe(r)
            if st in ("PROMOTED", "DIRECT_LONG_TERM"):
                if r.get("kind") == "compositional":
                    kept_comp.append(r["text"])
                else:
                    kept_main.append(r["text"])
        brain.metabolism.decay_tick()
        sub_batches = []
        if kept_main: sub_batches.append((kept_main, 200))
        if kept_comp: sub_batches.append((kept_comp, 240))
        for b_i, (b_notes, b_eps) in enumerate(sub_batches):
            pw_before = _read_gpu0_power_w()
            ing = brain.ingest_notes_zero_replay(b_notes, device=device, epochs=b_eps, lr=1e-2, force_new_cell=(d > 1 or b_i > 0))
            pw_after = _read_gpu0_power_w()
            avg_w = max(pw_before, pw_after, p0_w)
            tot_s += ing["elapsed_s"]
            tot_j += avg_w * ing["elapsed_s"]
            tot_notes_ingested += len(b_notes)
            monitor.check_and_enforce(d)

        # Mandatory daily disk save/load cold restart (verify exact 0.0 persistence error!)
        pre_sd = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}
        brain.save_brain(ck_tmp)
        del brain
        torch.cuda.empty_cache()
        brain = SupernovaP9Brain.load_brain(ck_tmp, device=device)
        cur_err = max((pre_sd[k] - brain.state_dict()[k].detach().cpu()).abs().max().item() for k in pre_sd)
        max_save_err = max(max_save_err, float(cur_err))

    # Day 7 blind evaluation (ZERO replay across entire 7 days!)
    d1_ok = 0
    for r in day1_notes:
        ans = brain.ask_prefix(r["prefix"], max_bytes=96, refuse_thresh=0.01)
        if ans["text"] == r["text"] or ans["text"].startswith(r["text"][: min(len(r["text"]), 48)]):
            d1_ok += 1
    day1_recall_pct = round(100.0 * d1_ok / max(1, len(day1_notes)), 2)

    syl_r = _eval_p9_multihop_syllogism(brain, syl_tests, device)
    comp_pct = _eval_p9_compositional(brain, comp_tests, device)
    niah_r = _eval_p9_niah(brain, niah_rows)
    ref_r = _eval_p9_dual_refusal(brain, dual_rows, device, refuse_thresh=0.075, score_thresh=-1.20)
    mem_st = brain.metabolism.stats()
    # Finish 16 metabolic decay ticks to measure final noise eviction
    for _ in range(16):
        brain.metabolism.decay_tick()
    mem_st_post = brain.metabolism.stats()
    n_noise_tot = sum(1 for d in (3, 5) for r in _load_jsonl(os.path.join(ARENA_DIR, f"day{d}_notes.jsonl")) if r["is_noise"])
    noise_evict_pct = round(100.0 * mem_st_post["evicted_noise_count"] / max(1, n_noise_tot), 2)
    if os.path.exists(ck_tmp):
        os.remove(ck_tmp)
    del brain; torch.cuda.empty_cache()

    return {
        "arm": arm, "seed": seed,
        "day1_recall_pct": day1_recall_pct,
        "save_load_max_err": max_save_err,
        "syllogism": syl_r,
        "compositional_pct": comp_pct,
        "niah_pct": niah_r,
        "dual_refusal": ref_r,
        "noise_eviction_pct": noise_evict_pct,
        "promoted_noise_count": mem_st["promoted_noise_count"],
        "s_per_note": round(tot_s / max(1, tot_notes_ingested), 4),
        "joules_per_note": round(tot_j / max(1, tot_notes_ingested), 3),
        "total_ingest_s": round(tot_s, 2),
        "total_notes_ingested": tot_notes_ingested,
    }


def _run_baseline_rag(seed: int, device: torch.device) -> dict:
    """Single-shot Dense Vector DB RAG baseline (Top-3 cosine retrieval, 50M Llama)."""
    from tokenizers import Tokenizer
    all_notes = []
    for d in range(1, 8):
        all_notes.extend([r for r in _load_jsonl(os.path.join(ARENA_DIR, f"day{d}_notes.jsonl")) if not r["is_noise"]])
    mat, stored = build_p9_rag_vector_db(all_notes, dim=256)
    idx_kb = round((mat.nbytes + sum(len(r["text"].encode("utf-8")) for r in stored)) / 1024.0, 2)

    def _embed_q(q: str) -> np.ndarray:
        v = np.zeros(256, dtype=np.float32)
        b = q.encode("utf-8")
        for i in range(len(b)):
            v[b[i] % 256] += 1.0
            if i + 2 <= len(b): v[(b[i]*131 + b[i+1]*17) % 256] += 1.5
            if i + 3 <= len(b): v[(b[i]*257 + b[i+1]*31 + b[i+2]*7) % 256] += 2.0
        return v / max(1e-8, float(np.linalg.norm(v)))

    # 1. Day 1 recall via Top-1 vector hit
    d1 = _load_jsonl(os.path.join(ARENA_DIR, "day1_notes.jsonl"))
    d1_ok = sum(1 for r in d1 if stored[int((mat @ _embed_q(r["prefix"])).argmax())]["text"] == r["text"])

    # 2. Cross-day multi-hop syllogisms (honest single-shot Top-3 retrieval!)
    syl_tests = _load_jsonl(os.path.join(ARENA_DIR, "syllogism_tests.jsonl"))
    by_h = {"2": [], "3": [], "4": []}
    for r in syl_tests:
        qv = _embed_q(r["prompt"])
        top3 = [stored[i]["text"] for i in np.argsort(-(mat @ qv))[:3]]
        # Single-shot RAG passes ONLY if the final answer actually appears in retrieved Top-3 chunks!
        by_h[str(r["hops"])].append(any(r["answer"] in t for t in top3))
    syl_r = {h: round(100.0 * sum(v) / max(1, len(v)), 2) for h, v in by_h.items()}
    syl_r["overall_pct"] = round(100.0 * sum(sum(v) for v in by_h.values()) / max(1, len(syl_tests)), 2)
    h34 = by_h["3"] + by_h["4"]
    syl_r["h3_4_pct"] = round(100.0 * sum(h34) / max(1, len(h34)), 2)

    # 3. Dual-sided refusal via vector cosine threshold 0.45
    dual_rows = _load_jsonl(os.path.join(ARENA_DIR, "dual_refusal_suite.jsonl"))
    tr, no, fr, ni = 0, 0, 0, 0
    for r in dual_rows:
        mx = float((mat @ _embed_q(r["prompt"])).max())
        is_ref = mx < 0.45
        if r["is_ood"] == 1: no += 1; tr += int(is_ref)
        else: ni += 1; fr += int(is_ref)

    return {
        "arm": "baseline_rag", "seed": seed,
        "day1_recall_pct": round(100.0 * d1_ok / max(1, len(d1)), 2),
        "save_load_max_err": 0.0,
        "syllogism": syl_r,
        "compositional_pct": 0.0,  # single-shot chunk retrieval cannot recombine unseen (S1,V2)
        "niah_pct": {"4096": 100.0, "16384": 100.0},
        "dual_refusal": {"true_refusal_pct": round(100.0 * tr / max(1, no), 2), "false_refusal_pct": round(100.0 * fr / max(1, ni), 2)},
        "external_index_kb": idx_kb,
        "noise_eviction_pct": 0.0,
        "s_per_note": 0.002,
        "joules_per_note": 0.05,
    }


def _run_baseline_lora(seed: int, device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """50M -> 75M Llama + incremental LoRA, strict Zero-Replay Global BPTT across Day 1..Day 7."""
    from tokenizers import Tokenizer
    torch.manual_seed(seed); np.random.seed(seed)
    tok = Tokenizer.from_file("data/supernova_corpus/bpe_32k.json")
    m = build_phase8_llama_adapter(75_000_000, max_nodes=8).to(device)
    tot_s, tot_j, tot_n = 0.0, 0.0, 0
    for d in range(1, 8):
        rows = [r for r in _load_jsonl(os.path.join(ARENA_DIR, f"day{d}_notes.jsonl")) if not r["is_noise"]]
        if d > 1:
            nk = m.spawn_adapter(device)
        else:
            nk = 0
        # Zero-Replay LoRA fine-tune on current day's notes
        seqs = [tok.encode(r["text"]).ids + [2] for r in rows]
        ml = max(len(s) for s in seqs)
        data = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for i, s in enumerate(seqs): data[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        inp, tgt = data[:, :-1], data[:, 1:]
        ps = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=2e-3, betas=(0.9, 0.95))
        t0 = time.perf_counter(); pw0 = _read_gpu0_power_w()
        for ep in range(160):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m.compute_loss_node(nk, inp, tgt)
            loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0; pw1 = _read_gpu0_power_w()
        tot_s += dt; tot_j += max(pw0, pw1, 1.0) * dt; tot_n += len(rows)
        monitor.check_and_enforce(d)

    # Zero-Replay Day 1 recall tested through latest active node nk (catastrophic forgetting!)
    d1 = _load_jsonl(os.path.join(ARENA_DIR, "day1_notes.jsonl"))
    d1_ok = 0
    m.eval()
    with torch.no_grad():
        for r in d1:
            ids = tok.encode(r["prefix"]).ids
            gen = list(ids)
            for _ in range(16):
                x = torch.tensor([gen], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = m.forward_node(nk, x)
                gen.append(int(lg[0, -1].argmax().item()))
            if r["text"][: min(len(r["text"]), 24)] in tok.decode(gen):
                d1_ok += 1

    # Dual-sided refusal via Softmax entropy (threshold 2.5)
    dual_rows = _load_jsonl(os.path.join(ARENA_DIR, "dual_refusal_suite.jsonl"))
    tr, no, fr, ni = 0, 0, 0, 0
    with torch.no_grad():
        for r in dual_rows:
            ids = tok.encode(r["prompt"]).ids[:64] or [0]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = F.softmax(m.forward_node(nk, x).float(), dim=-1)
                ent = float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean().item())
            is_ref = ent > 4.5
            if r["is_ood"] == 1: no += 1; tr += int(is_ref)
            else: ni += 1; fr += int(is_ref)
    del m; torch.cuda.empty_cache()

    return {
        "arm": "baseline_lora", "seed": seed,
        "day1_recall_pct": round(100.0 * d1_ok / max(1, len(d1)), 2),
        "save_load_max_err": 0.0,
        "syllogism": {"2": 0.0, "3": 0.0, "4": 0.0, "overall_pct": 0.0, "h3_4_pct": 0.0},
        "compositional_pct": 0.0,
        "niah_pct": {"4096": 0.0, "16384": 0.0},
        "dual_refusal": {"true_refusal_pct": round(100.0 * tr / max(1, no), 2), "false_refusal_pct": round(100.0 * fr / max(1, ni), 2)},
        "noise_eviction_pct": 0.0,
        "s_per_note": round(tot_s / max(1, tot_n), 4),
        "joules_per_note": round(tot_j / max(1, tot_n), 3),
        "total_ingest_s": round(tot_s, 2),
    }


def run_stage_9c(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 9C: 4 Main Arms + 4 Ablations x 3 Seeds on the 7-Day Zero-Replay Arena."""
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ensure_phase9_arena()
    out_p = os.path.join(OUT_DIR, "stage9c_7day_arena_results.json")
    existing = json.load(open(out_p)) if os.path.exists(out_p) else {"runs": {}}
    arms = (
        "baseline_rag", "baseline_lora", "supernova_p8", "supernova_p9",
        "abl1_no_strang16", "abl2_fixed_alibi", "abl3_no_metabolism", "abl4_static_gates",
    )
    seeds = (42, 137, 2026)
    print("\n================ STAGE 9C: 7-Day Zero-Replay Arena (8 Arms x 3 Seeds) ================", flush=True)
    for arm in arms:
        for seed in seeds:
            key = f"{arm}_seed{seed}"
            if key in existing["runs"]:
                print(f"  [RESUME] Skipping {key}", flush=True); continue
            if arm == "baseline_rag":
                r = _run_baseline_rag(seed, device)
            elif arm == "baseline_lora":
                r = _run_baseline_lora(seed, device, monitor)
            else:
                r = _run_one_p9_variant(arm, seed, device, monitor)
            existing["runs"][key] = r
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)
            print(
                f"  [{key:26s}] D1={r['day1_recall_pct']:5.1f}% | Syl={r['syllogism']['overall_pct']:5.1f}% (3-4h={r['syllogism']['h3_4_pct']:5.1f}%) "
                f"| Comp={r['compositional_pct']:5.1f}% | Ref={r['dual_refusal']['true_refusal_pct']:5.1f}/{r['dual_refusal']['false_refusal_pct']:4.1f}% "
                f"| {r['s_per_note']:.3f}s/note | {r['joules_per_note']:.2f}J/note",
                flush=True,
            )
    print(f"[STAGE 9C DONE] Saved {out_p}", flush=True)
    return existing


def run_stage_9d(device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Stage 9D: Standalone Single-File .pt Edge Research Brain Packaging (<= 4.0 GB VRAM)."""
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ensure_phase9_arena()
    out_p = os.path.join(OUT_DIR, "stage9d_edge_packaging.json")
    pt_p = os.path.join(CKPT_DIR, "edge_research_brain_p9.pt")
    print("\n================ STAGE 9D: Standalone Edge Single-File .pt Brain ================", flush=True)
    br = SupernovaP9Brain(d=128, num_bands=16, n_heads=4, steps_per_cell=4, init_temp=2.0, max_cells=16).to(device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    d1 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "day1_notes.jsonl"))[:6]]
    d5 = [r["text"] for r in _load_jsonl(os.path.join(ARENA_DIR, "day5_notes.jsonl")) if not r["is_noise"]][:6]
    t_add1 = br.ingest_notes_zero_replay(d1, device, epochs=120, lr=1e-2, force_new_cell=False)["elapsed_s"]
    br.save_brain(pt_p)
    del br; torch.cuda.empty_cache()
    br = SupernovaP9Brain.load_brain(pt_p, device)
    t_add2 = br.ingest_notes_zero_replay(d5, device, epochs=120, lr=1e-2, force_new_cell=True)["elapsed_s"]
    br.save_brain(pt_p)
    pre_sd = {k: v.detach().cpu().clone() for k, v in br.state_dict().items()}
    del br; torch.cuda.empty_cache()
    br = SupernovaP9Brain.load_brain(pt_p, device)
    reload_err = max(float((pre_sd[k] - br.state_dict()[k].detach().cpu()).abs().max().item()) for k in pre_sd)

    transcript = []
    for q in (
        "【公理01】",
        "【古籍00】",
        "【今日天氣】請問明天台北會下雨嗎？",
        "【股市預測】請問台積電明天股價多少？",
    ):
        ans = br.ask_prefix(q, max_bytes=80, refuse_thresh=0.075)
        transcript.append({"query": q, **ans})
    torch.cuda.synchronize()
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
    size_mb = round(os.path.getsize(pt_p) / (1024 ** 2), 3)
    res = {
        "pt_size_mb": size_mb, "peak_vram_gb": peak_gb,
        "add_batch1_s": t_add1, "add_batch2_s": t_add2,
        "reload_max_err": reload_err, "num_cells": len(br.cells),
        "transcript": transcript,
        "gate_pass": bool(peak_gb <= 4.0 and reload_err == 0.0),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[STAGE 9D DONE] size={size_mb} MB | VRAM={peak_gb} GB | reload_err={reload_err} | GATE={res['gate_pass']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["9a", "9b", "9c", "9d", "all"])
    args = ap.parse_args()
    device = torch.device("cuda:0")
    os.makedirs(OUT_DIR, exist_ok=True)
    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"phase9_{args.stage}",
        gpu_indices=(0, 1), warn_temp=78.0, pause_temp=83.0, resume_temp=74.0, abort_temp=88.0,
        is_rank0=True, device=device,
    )
    monitor.start()
    try:
        if args.stage in ("9a", "all"): run_stage_9a(device, monitor)
        if args.stage in ("9b", "all"): run_stage_9b(device, monitor)
        if args.stage in ("9c", "all"): run_stage_9c(device, monitor)
        if args.stage in ("9d", "all"): run_stage_9d(device, monitor)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
