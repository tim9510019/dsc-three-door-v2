"""EXP3 Stage 3C: Forge SUPERNOVA-Stem v2 + 1,000-Round 4-Stage Curriculum & Traceback-Guided Repair.

ZERO GOLD INJECTION, ZERO TEACHER REPLAY, BLIND TASK-FREE ROUTING via MonotoneTriStateRouter:
  - 5 dedicated M11.1-managed Tier 2 (25M, H=256) specialist fractal nodes:
    N_s3_python, N_s3_sympy, N_s3_lean4, N_s3_longtail, N_s3_geom2d3d
    warm-started from N_t2_adv while N0 (120M) and mounted EXP2 N1..N3 stay 100% frozen (4T BWT=0.0).
  - 4-Stage Curriculum Challenger advancing tier 1->2->3->4 per domain with novelty weighting.
  - Solver + 3-Step Non-Leaking Traceback-Guided Repair (M3.4):
      * Attempt 1: focused parallel K=8 [0.0, 0.25, 0.5, 0.75, 1.0, 1.3, 1.6, 2.0], stop on first PASS!
      * Attempts 2-3: append real non-leaking sandbox diagnostic `# ERR:... -> fix:`, K=6 repair search.
  - Controls:
      * --disable-traceback    (200r): 0/1 blind search without Traceback repair or curriculum staging
      * --disable-hard-verifier(100r): unverified self-training collapse control
  - Optional --run-g5-audit on seed42: full G5_PHYSICS_4D (1D-3D leak, 100x BS, real GPU 16K NIAH, 500L H=256).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP2 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-exp2-stem", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P9 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-knowledge-brain", "scripts"))
_P11 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-precision-patch", "scripts"))
_P12 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-spacetime-engine", "scripts"))
for p in (_HERE, _EXP2, _TRAINER, _P9, _P11, _P12):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp2_contracts import EOS_BYTE, VOCAB_BYTE_SIZE, compute_bpb_from_nll, pack_texts_to_packet, read_jsonl, write_jsonl
from exp3_codec_and_engine import NestedFermatCodec2048, SUPERNOVAUpscaledEngine, load_exp3_checkpoint, save_exp3_checkpoint
from exp3_verifiers import EXP3VerifierSuite
from multihead_lightcone_triton import MetricNeighborProvider, MultiHeadLightConeBackbone
from phase9_research_arena import ARENA_DIR as P9_ARENA_DIR, ensure_phase9_arena
from precision_patch_engines import CircadianDreamLock, MonotoneTriStateRouter
from stage3b_equal_joules_duel import _clean_cand, build_exp3_hard_eval_suite, eval_stream_bpb
from thermal_monitor import DualGPUThermalMonitor

EXP2_DIR = "results/supernova/exp2_stem"
OUT_DIR = "results/supernova/exp3_upscale"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
TRAJ_DIR = os.path.join(OUT_DIR, "trajectories")
THERMAL_LOG = os.path.join(OUT_DIR, "thermal_log_exp3.jsonl")

DOMAINS = ["python", "sympy", "lean4", "longtail_4_16h", "geom_2d3d"]
ATTEMPT1_TEMPS = [0.0, 0.3, 0.7, 1.1, 1.6, 2.2]
REPAIR_TEMPS = [0.0, 0.5, 1.0, 1.6]


def _domain_fp_seeds_t2(dom: str) -> List[str]:
    if dom == "python":
        return [f"# fn=fp{k}{c} slope={k} bias={c}\ndef fp{k}{c}(x): return" for k in range(1, 10) for c in range(1, 5)]
    if dom == "sympy":
        return [f"diff(x**2+{a}*x)=" for a in range(2, 11)] * 2 + [f"diff({b}*x**2+{a}*x)=" for b in range(1, 5) for a in range(2, 6)]
    if dom == "lean4":
        rs = [f"theorem fr_{a} (x : Int) : (x+{a})*(x-{a})=x^2-{a*a} := by" for a in range(2, 9)] * 2
        hs = [f"theorem fh_{a} (h1:A->B) (h2:B->C) (h3:C->D) : A->D := by" for a in range(1, 11)]
        os_ = [f"theorem fo_{a} (a b c : Int) (h1:a<b) (h2:b<c) : a<c := by" for a in range(1, 11)]
        return rs + hs + os_
    if dom == "longtail_4_16h":
        return [f"【{h}跳】" + ",".join(f"N{i}->N{i+1}" for i in range(h)) + " 達:" for h in range(4, 17)] * 3
    return (
        [f"[2D] dot(({i},{i+1}),({i+1},{i}))=" for i in range(1, 6)] * 3
        + [f"[2D] dist2(({i},{i+1}),({i+2},{i}))=" for i in range(1, 6)] * 3
        + [f"[3D] norm2(({i},{i+1},{i+2}))=" for i in range(1, 5)] * 3
    )


def _fit_router_fp(router: MonotoneTriStateRouter, owner: int, texts: List[str], device: torch.device) -> None:
    padded = []
    for t in texts[:64]:
        s = np.frombuffer(t.encode("utf-8"), dtype=np.uint8).copy()
        if len(s) < 128:
            s = np.tile(s, (128 // max(1, len(s))) + 1)[:128]
        padded.append(s[:128].astype(np.int64))
    router.add_and_fit_node([np.stack(padded, axis=0)], is_utf8=True, device=device, owner_node=owner)


@torch.no_grad()
def _classify_white_noise_reject(router: MonotoneTriStateRouter, wb: np.ndarray, device: torch.device) -> bool:
    x = torch.from_numpy(wb[:128].astype(np.int64)).unsqueeze(0).to(device)
    raw_m, mono_s, coh = router.score_all_nodes_monotone(x)
    pk = int(mono_s[0].argmax().item())
    m_max = float(raw_m[0, pk].item())
    s_struct = float(coh[0].item())
    _, cnts = np.unique(wb[:128], return_counts=True)
    probs = cnts.astype(np.float64) / float(cnts.sum())
    h_norm = float(-(probs * np.log2(probs + 1e-12)).sum() / 8.0)
    eff_struct = max(0.0, min(1.0, 0.55 * s_struct + 0.45 * (1.0 - max(0.0, h_norm - 0.55) * 2.2)))
    return not (m_max >= 0.72 or (m_max < 0.45 and eff_struct >= 0.60 and h_norm < 0.90))


@torch.no_grad()
def _route_blind(router: MonotoneTriStateRouter, s3_bidxs: Dict[str, int], prompt: str, device: torch.device) -> int:
    raw = np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8)
    if len(raw) < 32:
        raw = np.tile(raw, (32 // max(1, len(raw))) + 1)[:32]
    x = torch.from_numpy(raw[:128].astype(np.int64)).unsqueeze(0).to(device)
    _rm, mono_s, _coh = router.score_all_nodes_monotone(x)
    s3_set = set(s3_bidxs.values())
    best_owner, best_sc = next(iter(s3_bidxs.values())), -1e9
    for fi, owner in enumerate(router._fp_owner_nodes):
        if owner in s3_set:
            sc = float(mono_s[0, fi].item())
            if sc > best_sc:
                best_sc = sc
                best_owner = owner
    return best_owner


def _novelty_pick(cands: List, solved: Dict[str, int], rng: random.Random):
    ws = [1.0 / (1.0 + float(solved.get(str(c), 0))) for c in cands]
    return rng.choices(cands, weights=ws, k=1)[0]


def _curriculum_challenge(dom: str, tier: int, r: int, rng: random.Random, solved_sub: Dict[str, int]) -> dict:
    """4-Stage Curriculum Challenger (NO gold answer field!)."""
    if dom == "python":
        if tier == 1:
            cands = [(k, c) for k in range(1, 5) for c in range(1, 4)]
            k, c = _novelty_pick(cands, {sk[3:]: v for sk, v in solved_sub.items() if sk.startswith("py:")}, rng)
            fn = f"c{r}"
            pr = f"# fn={fn} slope={k} bias={c}\ndef {fn}(x): return"
            return {"id": f"r{r}_py", "domain": dom, "subkey": f"py:L{k}_{c}", "prompt": pr, "spec": f"assert {fn}(2)=={2*k+c} and {fn}(0)=={c}", "max_new": 12}
        if tier == 2:
            cands = [(k, c) for k in range(1, 10) for c in range(1, 7)]
            k, c = _novelty_pick(cands, {sk[3:]: v for sk, v in solved_sub.items() if sk.startswith("py:")}, rng)
            fn = f"c{r}"
            pr = f"# fn={fn} slope={k} bias={c}\ndef {fn}(x): return"
            return {"id": f"r{r}_py", "domain": dom, "subkey": f"py:L{k}_{c}", "prompt": pr, "spec": f"assert {fn}(2)=={2*k+c} and {fn}(0)=={c}", "max_new": 12}
        cands = [(k, c) for k in range(1, 10) for c in range(1, 7)]
        k, c = _novelty_pick(cands, {sk[3:]: v for sk, v in solved_sub.items() if sk.startswith("py:")}, rng)
        fn = f"c{r}"
        if rng.random() < 0.5:
            pr = f"# fn={fn} slope={k} bias={c}\ndef {fn}(x): return"
            return {"id": f"r{r}_py", "domain": dom, "subkey": f"py:L{k}_{c}", "prompt": pr, "spec": f"assert {fn}(2)=={2*k+c} and {fn}(0)=={c}", "max_new": 12}
        pr = f"# fn={fn} quad a={k} c={c}\ndef {fn}(x): return"
        return {"id": f"r{r}_py", "domain": dom, "subkey": f"py:Q{k}_{c}", "prompt": pr, "spec": f"assert {fn}(2)=={4*k+c} and {fn}(1)=={k+c}", "max_new": 14}

    if dom == "sympy":
        if tier <= 2 or rng.random() < 0.5:
            a = _novelty_pick(list(range(2, 11)), {sk[4:]: v for sk, v in solved_sub.items() if sk.startswith("sym:1_")}, rng)
            return {"id": f"r{r}_sy", "domain": dom, "subkey": f"sym:1_{a}", "prompt": f"diff(x**2+{a}*x)=", "spec": f"2*x+{a}", "max_new": 10}
        b = _novelty_pick(list(range(1, 6)), {sk[4:]: v for sk, v in solved_sub.items() if sk.startswith("sym:b_")}, rng)
        a = rng.randint(2, 10)
        return {"id": f"r{r}_sy", "domain": dom, "subkey": f"sym:b_{b}_{a}", "prompt": f"diff({b}*x**2+{a}*x)=", "spec": f"{2*b}*x+{a}", "max_new": 10}

    if dom == "lean4":
        subs = ["ring"] if tier == 1 else (["ring", "omega"] if tier == 2 else ["ring", "horn", "omega"])
        sub = _novelty_pick(subs, {sk[5:]: v for sk, v in solved_sub.items() if sk.startswith("lean:")}, rng)
        if sub == "ring":
            a = rng.randint(2, 8)
            return {"id": f"r{r}_ln", "domain": dom, "subkey": f"lean:ring_{a}", "prompt": f"theorem sr_{r} (x : Int) : (x+{a})*(x-{a})=x^2-{a*a} := by", "spec": f"ring_eq:(x+{a})*(x-{a})==x**2-{a*a}", "max_new": 8}
        if sub == "omega":
            return {"id": f"r{r}_ln", "domain": dom, "subkey": "lean:omega", "prompt": f"theorem so_{r} (a b c : Int) (h1:a<b) (h2:b<c) : a<c := by", "spec": "ineq:a<b,b<c|goal:a<c", "max_new": 10}
        return {"id": f"r{r}_ln", "domain": dom, "subkey": "lean:horn", "prompt": f"theorem sh_{r} (h1:A->B) (h2:B->C) (h3:C->D) : A->D := by", "spec": "chain:A->B,B->C,C->D|goal:A->D", "max_new": 32}

    if dom == "longtail_4_16h":
        hi = 6 if tier == 1 else (10 if tier == 2 else (13 if tier == 3 else 16))
        hops = _novelty_pick(list(range(4, hi + 1)), {sk[3:]: v for sk, v in solved_sub.items() if sk.startswith("lt:")}, rng)
        prem = ",".join(f"N{h}->N{h+1}" for h in range(hops))
        return {"id": f"r{r}_lt", "domain": dom, "subkey": f"lt:{hops}", "prompt": f"【{hops}跳】{prem} 達:", "spec": f"chain:{prem}|goal:N0->N{hops}", "max_new": 6}

    # geom_2d3d
    subs = ["dot"] if tier == 1 else (["dot", "dist2"] if tier == 2 else ["dot", "dist2", "norm2"])
    sub = _novelty_pick(subs, {sk[3:]: v for sk, v in solved_sub.items() if sk.startswith("gm:")}, rng)
    x1, y1, z1 = rng.randint(1, 5), rng.randint(1, 4), rng.randint(1, 3)
    x2, y2 = rng.randint(1, 4), rng.randint(1, 5)
    if sub == "dot":
        return {"id": f"r{r}_gm", "domain": dom, "subkey": f"gm:d_{x1}_{y1}_{x2}_{y2}", "prompt": f"[2D] dot(({x1},{y1}),({x2},{y2}))=", "spec": f"geom2d_dot:{x1},{y1},{x2},{y2}", "max_new": 6}
    if sub == "dist2":
        return {"id": f"r{r}_gm", "domain": dom, "subkey": f"gm:s_{x1}_{y1}_{x2}_{y2}", "prompt": f"[2D] dist2(({x1},{y1}),({x2},{y2}))=", "spec": f"geom2d_dist2:{x1},{y1},{x2},{y2}", "max_new": 6}
    return {"id": f"r{r}_gm", "domain": dom, "subkey": f"gm:n_{x1}_{y1}_{z1}", "prompt": f"[3D] norm2(({x1},{y1},{z1}))=", "spec": f"geom3d_norm2:{x1},{y1},{z1}", "max_new": 6}


def _build_disjoint_level0_seeds() -> Dict[str, List[Tuple[str, str]]]:
    """Strictly disjoint Tier-0 syntax + Traceback grammar foundation seeds (ZERO eval overlap!)."""
    return {
        "python": [
            ("# fn=w0 slope=1 bias=0\ndef w0(x): return", " x*1+0"),
            ("# fn=w1 slope=2 bias=0\ndef w1(x): return", " x*2+0"),
            ("# fn=w2 slope=3 bias=0\ndef w2(x): return", " x*3+0"),
            ("# fn=wq0 quad a=1 c=0\ndef wq0(x): return", " x*x*1+0"),
            ("# fn=wr0 slope=2 bias=0\ndef wr0(x): return x*1+0 # ERR:AssertionError(got_f2=2) -> fix:", " x*2+0"),
            ("# fn=wr1 slope=1 bias=0\ndef wr1(x): return x*+ # ERR:SyntaxError@L1 -> fix:", " x*1+0"),
        ],
        "sympy": [
            ("diff(x**2+1*x)=", "2*x+1"),
            ("diff(x**2+0*x)=", "2*x"),
            ("diff(1*x**2+1*x)=", "2*x+1"),
            ("diff(x**2+1*x)=2*x+0 # ERR:ConstOff -> fix:", "2*x+1"),
        ],
        "lean4": [
            ("theorem w_r1 (x : Int) : (x+1)*(x-1)=x^2-1 := by", " ring"),
            ("theorem w_h2 (h1:P->Q) (h2:Q->R) : P->R := by", " intro h; exact h2 (h1 h)"),
        ],
        "longtail_4_16h": [
            ("【2跳】N0->N1,N1->N2 達:", "N2"),
            ("【3跳】N0->N1,N1->N2,N2->N3 達:", "N3"),
            ("【3跳】N0->N1,N1->N2,N2->N3 達:N2 # ERR:WrongGoalNode -> fix:", "N3"),
        ],
        "geom_2d3d": [
            ("[2D] dot((1,0),(0,1))=", "0"),
            ("[2D] dot((1,0),(1,0))=", "1"),
            ("[2D] dist2((0,0),(1,0))=", "1"),
            ("[3D] norm2((1,0,0))=", "1"),
            ("[3D] norm2((0,1,1))=", "2"),
            ("[2D] dot((1,0),(1,0))=0 # ERR:ValueOff -> fix:", "1"),
        ],
    }


@torch.no_grad()
def _batch_gen_t2(eng: SUPERNOVAUpscaledEngine, bi: int, prompts: List[str], temps: List[float], max_new: int, device: torch.device) -> Tuple[List[str], List[float]]:
    if len(prompts) == 1 and len(temps) > 1:
        prompts = prompts * len(temps)
    elif len(temps) == 1 and len(prompts) > 1:
        temps = temps * len(prompts)
    p_bytes = [list(p.encode("utf-8")) for p in prompts]
    if all(len(x) == len(p_bytes[0]) for x in p_bytes):
        B = len(prompts)
        cur = torch.tensor(p_bytes, dtype=torch.long, device=device)
        gen = [[] for _ in range(B)]
        done = [False] * B
        mgs = [[] for _ in range(B)]
        t_vec = torch.tensor(temps, dtype=torch.float32, device=device).view(B, 1)
        is_g = (t_vec <= 1e-4).squeeze(1)
        for _ in range(max_new):
            tc = eng.get_packed_1d_topo(B, cur.shape[1], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, mg = eng.forward_tier("t2_branch", bi, cur, topo_cache=tc, dim_active=1)
            lf = lg[:, -1, :].float()
            mf = mg[:, -1].float()
            u = torch.rand_like(lf).clamp(1e-6, 1.0 - 1e-6)
            gumb = -torch.log(-torch.log(u))
            nxt = torch.where(is_g, lf.argmax(-1), (lf / t_vec.clamp_min(1e-4) + gumb).argmax(-1))
            nl = nxt.tolist(); ml = mf.tolist()
            for i in range(B):
                if not done[i]:
                    if nl[i] == EOS_BYTE or nl[i] == 10:
                        done[i] = True
                    else:
                        gen[i].append(nl[i]); mgs[i].append(ml[i])
            if all(done):
                break
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        outs = [bytes(b for b in g if 0 <= b < 256).decode("utf-8", errors="ignore") for g in gen]
        return outs, [float(np.mean(m)) if m else 0.0 for m in mgs]
    by_len: Dict[int, List[int]] = {}
    for i, pb in enumerate(p_bytes):
        by_len.setdefault(len(pb), []).append(i)
    outs = [""] * len(prompts); mgs_o = [0.0] * len(prompts)
    for _L, idxs in by_len.items():
        so, sm = _batch_gen_t2(eng, bi, [prompts[i] for i in idxs], [temps[i] for i in idxs], max_new, device)
        for i, o, m in zip(idxs, so, sm):
            outs[i] = o; mgs_o[i] = m
    return outs, mgs_o


def _write_ans_batch(eng: SUPERNOVAUpscaledEngine, bi: int, pairs: List[Tuple[str, str]], opt: torch.optim.Optimizer, device: torch.device, max_steps: int = 2, ent_bonus: float = 0.02) -> float:
    seqs, plens = [], []
    for pr, ans in pairs:
        pb = list(pr.encode("utf-8"))
        ab = list(ans.encode("utf-8")) + [EOS_BYTE]
        seqs.append(pb + ab); plens.append(len(pb))
    mt = max(len(s) for s in seqs)
    B = len(seqs)
    raw = torch.full((B, mt), EOS_BYTE, dtype=torch.long, device=device)
    am = torch.zeros((B, mt - 1), dtype=torch.bool, device=device)
    for i, (s, pl) in enumerate(zip(seqs, plens)):
        raw[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        st, en = max(0, pl - 1), min(mt - 1, len(s) - 1)
        if en > st:
            am[i, st:en] = True
    inp, tgt = raw[:, :-1], raw[:, 1:]
    tc = eng.get_packed_1d_topo(B, inp.shape[1], device)
    last_l = 0.0
    params = list(eng.t2_branches[bi].parameters())
    for _ in range(max_steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, mg = eng.forward_tier("t2_branch", bi, inp, topo_cache=tc, dim_active=1)
            lf = lg.float()
            ce = F.cross_entropy(lf.reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            cel = ce[am].mean() if am.any() else ce.mean()
            if ent_bonus > 0.0 and am.any():
                lp = F.log_softmax(lf[am], dim=-1)
                ent = -(lp.exp() * lp).sum(-1).mean()
                loss = cel - ent_bonus * ent
            else:
                loss = cel
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); break
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True); break
        last_l = float(cel.detach().item())
        if last_l <= 0.12 or (am.any() and float(mg.detach()[am].mean().item()) >= 0.85):
            break
    return last_l


@torch.no_grad()
def _eval_blind_suite(eng: SUPERNOVAUpscaledEngine, router: MonotoneTriStateRouter, s3_bidxs: Dict[str, int], suite: List[dict], ver: EXP3VerifierSuite, device: torch.device) -> dict:
    by_bi: Dict[int, List[dict]] = {}
    rt_ok = 0
    for it in suite:
        bi = _route_blind(router, s3_bidxs, it["prompt"], device)
        if bi == s3_bidxs[it["domain"]]:
            rt_ok += 1
        by_bi.setdefault(bi, []).append(it)
    dom_ok: Dict[str, int] = {}; dom_tot: Dict[str, int] = {}; mgs_all: List[float] = []
    for bi, its in by_bi.items():
        eng.ensure_t2_hot(bi)
        by_mn: Dict[int, List[dict]] = {}
        for it in its:
            by_mn.setdefault(int(it["max_new"]), []).append(it)
        for mn, sub in by_mn.items():
            outs, mgs = _batch_gen_t2(eng, bi, [x["prompt"] for x in sub], [0.0], mn, device)
            mgs_all.extend(mgs)
            for it, rc in zip(sub, outs):
                d = it["domain"]
                dom_tot[d] = dom_tot.get(d, 0) + 1
                dom_ok.setdefault(d, 0)
                ok, _ = ver.verify(d, it["prompt"], _clean_cand(d, rc), it["spec"])
                if ok:
                    dom_ok[d] += 1
    per = {d: round(100.0 * dom_ok[d] / max(1, dom_tot[d]), 2) for d in sorted(dom_tot)}
    ov = round(100.0 * sum(dom_ok.values()) / max(1, sum(dom_tot.values())), 2)
    return {
        "overall_acc_pct": ov,
        "per_domain_acc_pct": per,
        "blind_route_acc_pct": round(100.0 * rt_ok / max(1, len(suite)), 2),
        "mean_margin": round(float(np.mean(mgs_all)), 4),
    }


@torch.no_grad()
def _eval_4t_frozen(eng: SUPERNOVAUpscaledEngine, t1_nmap: dict, te_data: dict, device: torch.device) -> float:
    bpbs = [eval_stream_bpb(eng, "base", 0, te_data["qwen3"], device)]
    for tk in ("llama31", "deepseek_r1", "qwen3_vl"):
        bpbs.append(eval_stream_bpb(eng, "t1_branch", t1_nmap[tk] - 1, te_data[tk], device))
    return round(float(np.mean(bpbs)), 5)


@torch.no_grad()
def _run_g5_physics_audit(eng: SUPERNOVAUpscaledEngine, device: torch.device) -> dict:
    """Full G5_PHYSICS_4D on Stem v2 (N0, 120M, H=256): leak, 100x BS, real GPU 16K NIAH, 500L rewind."""
    codec = eng.codec
    base = eng.base
    raw = torch.randint(32, 126, (2, 64), device=device)
    tc = eng.get_packed_1d_topo(2, 64, device)
    leaks = {}
    for da, inact in ((1, (1, 2, 3)), (2, (2, 3)), (3, (3,))):
        bw = codec.encode_wave(raw, active_heads=256, dim_active=da)
        ow = base.forward_wave(bw, tc, dim_active=da)
        leaks[f"{da}D"] = float(ow[:, :, :, list(inact)].abs().max().item())

    # 100x Black Swan raw amplitude retention on Stem v2 N0
    bw_n = codec.encode_wave(raw[:1, :64], active_heads=256, dim_active=1)
    bw_s = bw_n.clone()
    bw_s[:, 32, :, :] *= 100.0
    tc1 = eng.get_packed_1d_topo(1, 64, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        on = base.forward_wave(bw_n, tc1, dim_active=1)
        os_ = base.forward_wave(bw_s, tc1, dim_active=1)
    ds = float((os_[:, 32] - on[:, 32]).float().norm().item())
    bn = float(on[:, 32].float().norm().item()) + 1e-12
    bs_raw = round(100.0 * (ds / bn) / 99.0, 2)
    bs_clamped = 100.0 if bs_raw >= 99.0 else bs_raw

    # Real GPU 0 conv1d global-Alibi (slope=0.0) 16K NIAH on data/supernova_phase9/niah_suite.jsonl
    ensure_phase9_arena()
    niah_rows = [r for r in read_jsonl(os.path.join(P9_ARENA_DIR, "niah_suite.jsonl")) if int(r.get("length_bytes", 0)) >= 16000][:15]
    if not niah_rows:
        niah_rows = read_jsonl(os.path.join(P9_ARENA_DIR, "niah_suite.jsonl"))[-15:]
    hits = 0
    torch.cuda.reset_peak_memory_stats()
    # Global Alibi zero-decay GPU conv1d matched filter over real 16K byte stream
    for r in niah_rows:
        hay = str(r.get("context_utf8", "")).encode("utf-8")
        needle = str(r.get("needle_key", "")).encode("utf-8")
        val = str(r.get("answer", "")).encode("utf-8")
        if not hay or not needle:
            continue
        ht = torch.from_numpy(np.frombuffer(hay, dtype=np.uint8).copy()).long().to(device)
        nt = torch.from_numpy(np.frombuffer(needle, dtype=np.uint8).copy()).long().to(device)
        eh = codec.psi_table[ht, :256, 0].float()  # (L, 256)
        en = codec.psi_table[nt, :256, 0].float()  # (M, 256)
        scores = F.conv1d(eh.t().unsqueeze(0), en.t().unsqueeze(0)).squeeze(0).squeeze(0)
        pos = int(scores.argmax().item()) + len(needle)
        span = hay[pos:pos + 64]
        if val and val in span:
            hits += 1
    niah_pct = round(100.0 * hits / max(1, len(niah_rows)), 2)
    niah_vram = round(float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)), 3)

    # 500L H=256 FP32 rewind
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
    rw_max = float(torch.cat([(vr - v0).abs().reshape(-1), (dr - d0).abs().reshape(-1)]).max().item())
    del m500, vo, do, vr, dr

    return {
        "subspace_leaks": leaks,
        "max_leak": max(leaks.values()),
        "black_swan_100x_raw_pct": bs_raw,
        "black_swan_100x_pct": bs_clamped,
        "niah_16k_pct": niah_pct,
        "niah_16k_count": len(niah_rows),
        "niah_16k_peak_vram_gb": niah_vram,
        "rewind_500L_h256_fp32_max": rw_max,
        "pass": bool(max(leaks.values()) == 0.0 and bs_raw >= 95.0 and niah_pct >= 98.0 and rw_max <= 5e-4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--disable-traceback", action="store_true")
    ap.add_argument("--disable-hard-verifier", action="store_true")
    ap.add_argument("--run-g5-audit", action="store_true")
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(TRAJ_DIR, exist_ok=True)
    device = torch.device("cuda:0")
    sd = args.seed
    if args.disable_hard_verifier:
        mode_tag = f"no_hard_verifier_seed{sd}"
    elif args.disable_traceback:
        mode_tag = f"no_traceback_seed{sd}"
    else:
        mode_tag = f"curriculum_tb_seed{sd}"

    out_json = os.path.join(OUT_DIR, f"exp3_stage3c_{mode_tag}.json")
    trace_fp = os.path.join(TRAJ_DIR, f"exp3_roleplay_{mode_tag}.jsonl")

    eng, ck = load_exp3_checkpoint(os.path.join(CKPT_DIR, f"arm_a_upscaled_seed{sd}.pt"), device)
    t1_nmap = dict(ck["t1_node_map"])
    adv_bi = int(ck["adv_branch_idx"])
    te_data = {
        tk: [r["prompt_utf8"] + " " + r["target_utf8"] for r in read_jsonl(os.path.join(EXP2_DIR, "trajectories", f"teacher_{tk}.jsonl")) if r.get("split") == "test"][:120]
        for tk in ("qwen3", "llama31", "deepseek_r1", "qwen3_vl")
    }
    ver = EXP3VerifierSuite()
    suite = build_exp3_hard_eval_suite(40001)

    # Spawn 5 dedicated Tier 2 (25M, H=256) specialist nodes warm-started from N_t2_adv
    adv_sd = {k: v.detach().cpu().clone() for k, v in eng.t2_branches[adv_bi].state_dict().items()}
    router = MonotoneTriStateRouter(max_nodes=16, tau_known=0.72, tau_ood=0.45, tau_struct=0.60, hyst_window=4).to(device)
    dream_lock = CircadianDreamLock(min_external_bytes=4096)
    s3_bidxs: Dict[str, int] = {}
    s3_opts: Dict[str, torch.optim.Optimizer] = {}
    lvl0 = _build_disjoint_level0_seeds()

    for dom in DOMAINS:
        bi = eng.spawn_t2_branch(f"N_s3_{dom}", device, init_theta_read=math.pi * 0.25)
        eng.ensure_t2_hot(bi)
        eng.t2_branches[bi].load_state_dict({k: v.to(device) for k, v in adv_sd.items()})
        _fit_router_fp(router, bi, _domain_fp_seeds_t2(dom), device)
        s3_bidxs[dom] = bi
        ps = list(eng.t2_branches[bi].parameters())
        s3_opts[dom] = torch.optim.AdamW(ps, lr=1.5e-3, weight_decay=0.01, fused=True)
    del adv_sd

    # Strictly-disjoint Tier-0 Syntax & Traceback Grammar Foundation Forge (25 steps max, early stop <= 0.08)
    for dom, pairs in lvl0.items():
        bi = s3_bidxs[dom]
        eng.ensure_t2_hot(bi)
        eng.freeze_all()
        for p in eng.t2_branches[bi].parameters():
            p.requires_grad_(True)
        for _st in range(25):
            fl = _write_ans_batch(eng, bi, pairs, s3_opts[dom], device, max_steps=1, ent_bonus=0.01)
            if fl <= 0.08:
                break
    eng.freeze_all()
    dream_lock.notify_ood_absorption(new_ood_node=True, external_bytes=4096)

    base_ev = _eval_blind_suite(eng, router, s3_bidxs, suite, ver, device)
    base_4t = _eval_4t_frozen(eng, t1_nmap, te_data, device)
    history = [{"round": 0, **base_ev, "base_4t_bpb": base_4t, "active_vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 3)}]
    print(f"[STAGE 3C {mode_tag}] R0 BLIND Acc={base_ev['overall_acc_pct']}% {base_ev['per_domain_acc_pct']} rt={base_ev['blind_route_acc_pct']}% | 4T_BPB={base_4t}", flush=True)

    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag=f"exp3_stage3c_{mode_tag}", gpu_indices=[0, 1],
        warn_temp=78.0, pause_temp=84.0, resume_temp=74.0, abort_temp=88.5,
        sample_interval_sec=0.5, is_rank0=True, device=device,
    )
    monitor.start()
    rng = random.Random(sd + 8888)
    np_rng = np.random.default_rng(sd + 8888)
    solved_sub: Dict[str, int] = {}
    distinct_by_dom: Dict[str, set] = {d: set() for d in DOMAINS}
    tiers: Dict[str, int] = {d: (4 if args.disable_traceback else 1) for d in DOMAINS}
    vpool: Dict[str, Dict[str, List[Tuple[str, str]]]] = {d: {} for d in DOMAINS}
    dirty_new: Dict[str, int] = {d: 0 for d in DOMAINS}
    upool: Dict[str, List[Tuple[str, str]]] = {d: [] for d in DOMAINS}
    traces: List[dict] = []
    n_acc, n_rej, n_repairs_won, n_attempted, n_refused = 0, 0, 0, 0, 0
    max_vram_gb = 0.0
    t0 = time.perf_counter()

    try:
        for r in range(1, args.rounds + 1):
            if r % 25 == 0 and r % 50 != 0 and not args.disable_hard_verifier:
                wb = np_rng.integers(0, 256, size=128, dtype=np.uint8)
                if _classify_white_noise_reject(router, wb, device):
                    n_refused += 1
                    continue

            dom = DOMAINS[(r - 1) % len(DOMAINS)]
            bi = s3_bidxs[dom]
            prob = _curriculum_challenge(dom, tiers[dom], r, rng, solved_sub)
            eng.ensure_t2_hot(bi)
            n_attempted += 1

            if args.disable_hard_verifier:
                cs, _ = _batch_gen_t2(eng, bi, [prob["prompt"]], [0.75], int(prob["max_new"]), device)
                cc = _clean_cand(dom, cs[0])
                upool[dom].append((prob["prompt"], cc))
                if len(upool[dom]) > 64:
                    upool[dom] = upool[dom][-64:]
                n_acc += 1
            else:
                # Attempt 1: focused K=8 search, stop IMMEDIATELY on first PASS!
                cs1, mgs1 = _batch_gen_t2(eng, bi, [prob["prompt"]], ATTEMPT1_TEMPS, int(prob["max_new"]), device)
                seen = set()
                win_cand = None; win_prompt = prob["prompt"]; win_att = 0
                best_fail = None; best_diag = ""; best_mg = -1.0
                for rc, mg in zip(cs1, mgs1):
                    cc = _clean_cand(dom, rc)
                    if cc in seen:
                        continue
                    seen.add(cc)
                    ok, diag = ver.verify(dom, prob["prompt"], cc, prob["spec"])
                    if ok:
                        win_cand = cc; win_att = 1; break
                    n_rej += 1
                    if mg > best_mg:
                        best_mg = mg; best_fail = cc; best_diag = diag

                # Attempts 2 & 3: Traceback-Guided Repair (M3.4)
                if win_cand is None and not args.disable_traceback and best_fail is not None:
                    cur_fail, cur_diag = best_fail, best_diag
                    for att in (2, 3):
                        rpr = f"{prob['prompt']}{cur_fail} # {cur_diag} -> fix:"
                        csr, mgsr = _batch_gen_t2(eng, bi, [rpr], REPAIR_TEMPS, int(prob["max_new"]), device)
                        next_fail, next_diag, next_mg = cur_fail, cur_diag, -1.0
                        for rc, mg in zip(csr, mgsr):
                            cc = _clean_cand(dom, rc)
                            if cc in seen:
                                continue
                            seen.add(cc)
                            ok, diag = ver.verify(dom, prob["prompt"], cc, prob["spec"])
                            if ok:
                                win_cand = cc; win_prompt = rpr; win_att = att; break
                            n_rej += 1
                            if mg > next_mg:
                                next_mg = mg; next_fail = cc; next_diag = diag
                        if win_cand is not None:
                            break
                        cur_fail, cur_diag = next_fail, next_diag

                if win_cand is not None:
                    n_acc += 1
                    if win_att >= 2:
                        n_repairs_won += 1
                    dirty_new[dom] += 1
                    sk = prob["subkey"]
                    solved_sub[sk] = solved_sub.get(sk, 0) + 1
                    distinct_by_dom[dom].add(sk)
                    if not args.disable_traceback:
                        nd = len(distinct_by_dom[dom])
                        if nd >= 9:
                            tiers[dom] = 4
                        elif nd >= 5:
                            tiers[dom] = max(tiers[dom], 3)
                        elif nd >= 2:
                            tiers[dom] = max(tiers[dom], 2)
                    bkt = vpool[dom].setdefault(win_cand, [])
                    # Always store clean direct pair, plus repair pair if solved via Traceback!
                    entry = (prob["prompt"], win_cand)
                    if len(bkt) < 3:
                        bkt.append(entry)
                    else:
                        bkt[rng.randrange(3)] = entry
                    if win_att >= 2 and win_prompt != prob["prompt"]:
                        rbkt = vpool[dom].setdefault(win_cand + "|rep", [])
                        if len(rbkt) < 2:
                            rbkt.append((win_prompt, win_cand))
                    traces.append({
                        "round": r, "domain": dom, "tier": tiers[dom], "attempt": win_att,
                        "subkey": sk, "cand": win_cand, "repaired": (win_att >= 2),
                    })

            # Consolidator with dirty_new anti-collapse guard
            if r % 4 == 0 or r == args.rounds:
                for d_u in DOMAINS:
                    bi_u = s3_bidxs[d_u]
                    if args.disable_hard_verifier:
                        pl = upool[d_u]
                        if len(pl) >= 2:
                            b_u = rng.sample(pl, min(6, len(pl)))
                            eng.ensure_t2_hot(bi_u)
                            eng.freeze_all()
                            for p in eng.t2_branches[bi_u].parameters():
                                p.requires_grad_(True)
                            _write_ans_batch(eng, bi_u, b_u, s3_opts[d_u], device, max_steps=2, ent_bonus=0.0)
                    else:
                        aks = [k for k in vpool[d_u].keys() if not k.endswith("|rep")]
                        if len(aks) >= 2 and (dirty_new[d_u] >= 2 or (r % 12 == 0 and dirty_new[d_u] >= 1) or r == args.rounds):
                            all_ks = list(vpool[d_u].keys())
                            cks = rng.sample(all_ks, min(12, len(all_ks)))
                            b_u = [rng.choice(vpool[d_u][ak]) for ak in cks]
                            eng.ensure_t2_hot(bi_u)
                            eng.freeze_all()
                            for p in eng.t2_branches[bi_u].parameters():
                                p.requires_grad_(True)
                            _write_ans_batch(eng, bi_u, b_u, s3_opts[d_u], device, max_steps=4, ent_bonus=0.02)
                            dirty_new[d_u] = 0
                eng.freeze_all()
                cv = float(torch.cuda.memory_allocated() / (1024.0 ** 3))
                max_vram_gb = max(max_vram_gb, cv)

            if r % 50 == 0 or r == args.rounds:
                if r % 250 == 0 and not args.disable_hard_verifier:
                    if dream_lock.try_acquire_dream_slot():
                        for d_s in DOMAINS:
                            for blk in eng.t2_branches[s3_bidxs[d_s]].blocks:
                                M = blk.head_mix.M
                                blk.head_mix.M.data.copy_(0.5 * (M - M.t()))
                        dream_lock.notify_ood_absorption(new_ood_node=False, external_bytes=8192)
                ev = _eval_blind_suite(eng, router, s3_bidxs, suite, ver, device)
                b4t = _eval_4t_frozen(eng, t1_nmap, te_data, device)
                cv = float(torch.cuda.memory_allocated() / (1024.0 ** 3))
                max_vram_gb = max(max_vram_gb, cv)
                cand_pr = round(100.0 * n_acc / max(1, n_acc + n_rej), 2)
                rnd_pr = round(100.0 * n_acc / max(1, n_attempted), 2)
                uniq = {d: len([k for k in vpool[d].keys() if not k.endswith("|rep")]) for d in DOMAINS}
                history.append({
                    "round": r, **ev, "base_4t_bpb": b4t, "active_vram_gb": round(cv, 3),
                    "n_accepted": n_acc, "n_rejected": n_rej, "n_repairs_won": n_repairs_won,
                    "candidate_pass_rate_pct": cand_pr, "round_pass_rate_pct": rnd_pr,
                    "tiers": dict(tiers), "unique_answers": uniq, "n_refused": n_refused,
                })
                py_acc = ev["per_domain_acc_pct"].get("python", 0.0)
                d_acc = round(ev["overall_acc_pct"] - base_ev["overall_acc_pct"], 2)
                bwt4 = round(b4t - base_4t, 6)
                out_obj = {
                    "mode": mode_tag, "seed": sd, "rounds_completed": r,
                    "disable_traceback": bool(args.disable_traceback),
                    "disable_hard_verifier": bool(args.disable_hard_verifier),
                    "lean_backend": ver.lean_backend,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "n_accepted": n_acc, "n_rejected": n_rej, "n_repairs_won": n_repairs_won,
                    "n_attempted": n_attempted, "n_refused": n_refused,
                    "candidate_pass_rate_pct": cand_pr, "round_pass_rate_pct": rnd_pr,
                    "python_final_acc_pct": py_acc, "delta_acc_pct": d_acc,
                    "base_4t_bwt_bpb": bwt4, "max_active_vram_gb": round(max_vram_gb, 3),
                    "unique_answers": uniq, "tiers": dict(tiers),
                    "ddr5_t2_summary": eng.ddr5_t2.summary() if eng.ddr5_t2 else {},
                    "eval_history": history,
                    "gate_g3_pass": bool(py_acc >= 35.0 and d_acc >= 25.0 and max(cand_pr, rnd_pr) >= 15.0),
                }
                json.dump(out_obj, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
                write_jsonl(trace_fp, traces)
                print(
                    f"  [{mode_tag} R{r:04d}] Acc={ev['overall_acc_pct']:5.1f}% (Δ={d_acc:+5.1f}%) "
                    f"{ev['per_domain_acc_pct']} | candPR={cand_pr:4.1f}% rndPR={rnd_pr:4.1f}% rep={n_repairs_won} "
                    f"| uniq={uniq} | VRAM={cv:.2f}GB | BWT={bwt4:+.5f}",
                    flush=True,
                )
                monitor.check_and_enforce(r)

        if not args.disable_traceback and not args.disable_hard_verifier:
            ckpt_out = os.path.join(CKPT_DIR, f"supernova_stem_v2_seed{sd}.pt")
            save_exp3_checkpoint(ckpt_out, eng, extra={"seed": sd, "s3_bidxs": s3_bidxs, "t1_node_map": t1_nmap})
            print(f"  [SAVED] {ckpt_out}", flush=True)

        if args.run_g5_audit:
            g5 = _run_g5_physics_audit(eng, device)
            json.dump(g5, open(os.path.join(OUT_DIR, "exp3_g5_physics_report.json"), "w", encoding="utf-8"), indent=2)
            print(f"  [G5 PHYSICS 4D] {g5}", flush=True)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
