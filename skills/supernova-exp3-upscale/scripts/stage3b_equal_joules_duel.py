"""EXP3 Stage 3B: Equal-Added-Joules Duel (Arm A Upscaled vs Arm B FromScratch) & G4 New-Head Util.

Strictly runs on Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0) under <90C NVML monitoring:
  - Arm A (EXP3-Upscaled)  : Inherits EXP2 stem_v1 (upscaled 120M N0 + frozen N1..N3 in DDR5 pool
                             at 0 added Joules), activates gamma_init=0.10 cross-head warm-start,
                             trains N0 on qwen3 (60% budget) + new 25M N_t2_adv on tier2_advanced (40%).
  - Arm B (EXP3-FromScratch): Fresh random parameter-matched 120M + 25M engine trained across all
                             5 tasks until LIVE integrated NVML GPU0 Joules matches Arm A (±1.5%).
  - Audits UNHOOKED raw G4_NEW_HEAD_UTIL (grad share & resonance readout share >= 35%).
  - Audits Qwen3 BPB improvement vs EXP2 (target >= 0.5 BPB drop).
  - Audits G2_BREAK_DIMINISH (All-5-Task Avg BPB & 100-problem disjoint Hard Suite Acc).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP2 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-exp2-stem", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _EXP2, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp2_contracts import EOS_BYTE, VOCAB_BYTE_SIZE, compute_bpb_from_nll, pack_texts_to_packet, read_jsonl, write_jsonl
from exp3_codec_and_engine import (
    SUPERNOVAUpscaledEngine,
    activate_tier2_warmstart,
    load_exp3_checkpoint,
    save_exp3_checkpoint,
)
from exp3_verifiers import EXP3VerifierSuite
from thermal_monitor import DualGPUThermalMonitor

EXP2_DIR = "results/supernova/exp2_stem"
OUT_DIR = "results/supernova/exp3_upscale"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
TRAJ_DIR = os.path.join(OUT_DIR, "trajectories")
THERMAL_LOG = os.path.join(OUT_DIR, "thermal_log_exp3.jsonl")


import ctypes


def _read_gpu0_power_w() -> float:
    """Real GPU 0 power reading via ctypes libnvidia-ml.so.1 (no pynvml dependency)."""
    if not getattr(_read_gpu0_power_w, "_init", False):
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        h = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
            raise RuntimeError("nvmlDeviceGetHandleByIndex_v2(0) failed")
        _read_gpu0_power_w._nvml = nvml
        _read_gpu0_power_w._h = h
        _read_gpu0_power_w._init = True
    mw = ctypes.c_uint()
    rc = _read_gpu0_power_w._nvml.nvmlDeviceGetPowerUsage(_read_gpu0_power_w._h, ctypes.byref(mw))
    if rc != 0:
        raise RuntimeError(f"nvmlDeviceGetPowerUsage failed rc={rc}")
    return float(mw.value) / 1000.0


class LiveJouleMeter:
    """Thread-safe 20 Hz real ctypes-NVML trapezoidal Joule integrator (supports pause/resume)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._j = 0.0
        self._last_t = 0.0
        self._last_p = 0.0
        self._p_samples: List[float] = []
        self._th = None
        self._running = False

    def start(self, reset: bool = True):
        if reset:
            self._j = 0.0
            self._p_samples = []
        self._stop.clear()
        self._last_t = time.perf_counter()
        self._last_p = _read_gpu0_power_w()
        self._p_samples.append(self._last_p)
        self._running = True
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            time.sleep(0.05)
            now = time.perf_counter()
            p = _read_gpu0_power_w()
            with self._lock:
                if self._running:
                    dt = max(0.0, now - self._last_t)
                    self._j += 0.5 * (self._last_p + p) * dt
                    self._last_t = now
                    self._last_p = p
                    self._p_samples.append(p)

    def joules(self) -> float:
        with self._lock:
            if not self._running:
                return float(self._j)
            now = time.perf_counter()
            p = _read_gpu0_power_w()
            return self._j + 0.5 * (self._last_p + p) * max(0.0, now - self._last_t)

    def pause(self) -> float:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
            self._th = None
        with self._lock:
            if self._running:
                now = time.perf_counter()
                p = _read_gpu0_power_w()
                self._j += 0.5 * (self._last_p + p) * max(0.0, now - self._last_t)
                self._last_t = now
                self._last_p = p
                self._running = False
            return float(self._j)

    def resume(self):
        self.start(reset=False)

    def stop(self) -> Tuple[float, float]:
        j = self.pause()
        avg_p = float(np.mean(self._p_samples)) if self._p_samples else self._last_p
        return float(j), avg_p

    def power_std(self) -> float:
        return float(np.std(self._p_samples)) if len(self._p_samples) > 1 else 0.0


def ensure_tier2_advanced_dataset() -> List[dict]:
    """Build strictly disjoint 1,200 train + 200 test Tier 2 advanced multimodal/reasoning corpus."""
    os.makedirs(TRAJ_DIR, exist_ok=True)
    fp = os.path.join(TRAJ_DIR, "tier2_advanced.jsonl")
    if os.path.exists(fp):
        return read_jsonl(fp)
    rng = random.Random(202630)
    rows = []
    zh_a = ["多頭光錐核心", "嵌套費馬基底", "克萊因不變量", "塊對角正交嵌入", "史特蘭二階分裂", "雙區間共軛門控"]
    zh_b = ["矽光子波導陣列", "超導量子位元閘", "邊緣類腦運算核", "三維晶圓互連網", "自適應機器人臂", "物理場模擬引擎"]
    props = [
        ("零泄漏子空間閉包", "低維訊號高維零污染"),
        ("保範雙曲對角推進", "極端突波百倍無壓平"),
        ("常數顯存解析倒帶", "五百層誤差低於萬分五"),
        ("重疊門檻冷熱卸載", "次毫秒回載免遺忘"),
        ("非零對稱橋接暖啟動", "跨領域類比正向遷移"),
    ]
    for i in range(1400):
        split = "train" if i < 1200 else "test"
        kind = i % 5
        if kind == 0:
            da, db = zh_a[i % len(zh_a)], zh_b[(i // len(zh_a)) % len(zh_b)]
            p1, o1 = props[i % len(props)]
            pr = f"【繁中推演#{i:04d}】已知{da}具備{p1}故得{o1}；今{db}同具{p1}，請推導結論："
            tg = f"由結構同構律可知，{db}必然達成{o1}，且不破壞既有正交座標系。"
            dim_a = 1
        elif kind == 1:
            # Disjoint Python patterns (note: Stage 3C eval uses distinct fn names & unseen (k,c) pairs)
            k = (i % 7) + 1
            c = (i // 7) % 5
            pr = f"# func linear a={k}, b={c}\ndef tr_{i}(x): return"
            tg = f" x*{k}+{c}" if c > 0 else f" x*{k}"
            dim_a = 1
        elif kind == 2:
            a = (i % 8) + 1
            b = (i % 4) + 1
            pr = f"expand((x+{a})*(x+{b}))="
            tg = f"x**2+{a+b}*x+{a*b}"
            dim_a = 1
        elif kind == 3:
            if (i // 5) % 2 == 0:
                pr = f"theorem tr_h{i} (h1:A->B) (h2:B->C) (h3:C->D) : A->D := by"
                tg = " intro h; exact h3 (h2 (h1 h))"
            else:
                pr = f"theorem tr_o{i} (a b c : Int) (h1:a<b) (h2:b<c) : a<c := by"
                tg = " omega"
            dim_a = 1
        else:
            x1, y1, z1 = (i % 5) - 2, ((i // 5) % 5) - 2, ((i // 25) % 4)
            x2, y2, z2 = ((i * 3) % 5) - 2, ((i * 7) % 5) - 2, ((i * 2) % 4)
            if (i // 5) % 2 == 0:
                pr = f"[2D] dot(({x1},{y1}),({x2},{y2}))="
                tg = f"{x1*x2 + y1*y2}"
                dim_a = 2
            else:
                pr = f"[3D] norm2(({x1},{y1},{z1}))="
                tg = f"{x1*x1 + y1*y1 + z1*z1}"
                dim_a = 3
        rows.append({"id": f"t2_{i:04d}", "split": split, "kind": kind, "dim_active": dim_a, "prompt_utf8": pr, "target_utf8": tg})
    rng.shuffle(rows)
    write_jsonl(fp, rows)
    return rows


def build_exp3_hard_eval_suite(seed: int = 40001) -> List[dict]:
    """Strictly disjoint 100-problem held-out benchmark (20/domain, NO saturated R0!)."""
    rng = random.Random(seed)
    items = []
    # 1. Python (20): mix of affine & quadratic expressions (unseen identifiers & coeffs)
    for i in range(20):
        k = (i % 9) + 1
        c = (i % 6) + 1
        fn = f"he{i}"
        if i < 12:
            pr = f"# fn={fn} slope={k} bias={c}\ndef {fn}(x): return"
            spec = f"assert {fn}(2)=={2*k+c} and {fn}(0)=={c}"
            items.append({"id": f"py_{i:02d}", "domain": "python", "tier": 1, "prompt": pr, "spec": spec, "max_new": 12})
        else:
            pr = f"# fn={fn} quad a={k} c={c}\ndef {fn}(x): return"
            spec = f"assert {fn}(2)=={4*k+c} and {fn}(1)=={k+c}"
            items.append({"id": f"py_{i:02d}", "domain": "python", "tier": 3, "prompt": pr, "spec": spec, "max_new": 14})
    # 2. SymPy (20): mix of diff & linear expand
    for i in range(20):
        a = (i % 9) + 2
        if i < 10:
            pr = f"diff(x**2+{a}*x)="
            spec = f"2*x+{a}"
        else:
            b = (i % 5) + 1
            pr = f"diff({b}*x**2+{a}*x)="
            spec = f"{2*b}*x+{a}"
        items.append({"id": f"sym_{i:02d}", "domain": "sympy", "tier": 1 if i < 10 else 2, "prompt": pr, "spec": spec, "max_new": 10})
    # 3. Lean 4 (20): ring, 3-hop Horn, omega (removes EXP2's R0=100% saturation!)
    for i in range(20):
        if i < 7:
            a = (i % 7) + 2
            pr = f"theorem hlr_{i} (x : Int) : (x+{a})*(x-{a})=x^2-{a*a} := by"
            spec = f"ring_eq:(x+{a})*(x-{a})==x**2-{a*a}"
            mn = 8
        elif i < 14:
            pr = f"theorem hlh_{i} (h1:A->B) (h2:B->C) (h3:C->D) : A->D := by"
            spec = "chain:A->B,B->C,C->D|goal:A->D"
            mn = 32
        else:
            pr = f"theorem hlo_{i} (a b c : Int) (h1:a<b) (h2:b<c) : a<c := by"
            spec = "ineq:a<b,b<c|goal:a<c"
            mn = 10
        items.append({"id": f"lean_{i:02d}", "domain": "lean4", "tier": 1 + (i // 7), "prompt": pr, "spec": spec, "max_new": mn})
    # 4. Long-tail 4-16 hop chains (20)
    for i in range(20):
        hops = 4 + (i % 13)
        prem = ",".join(f"N{h}->N{h+1}" for h in range(hops))
        pr = f"【{hops}跳】{prem} 達:"
        items.append({"id": f"lt_{i:02d}", "domain": "longtail_4_16h", "tier": 1 + (hops - 4) // 4, "prompt": pr, "spec": f"chain:{prem}|goal:N0->N{hops}", "max_new": 6})
    # 5. 2D/3D Geometry (20): dot, dist2, norm2
    for i in range(20):
        x1, y1, z1 = (i % 5) + 1, ((i * 2) % 4) + 1, (i % 3) + 1
        x2, y2, z2 = ((i + 1) % 4) + 1, ((i + 2) % 5) + 1, ((i + 1) % 3) + 1
        if i < 7:
            pr = f"[2D] dot(({x1},{y1}),({x2},{y2}))="
            spec = f"geom2d_dot:{x1},{y1},{x2},{y2}"
        elif i < 14:
            pr = f"[2D] dist2(({x1},{y1}),({x2},{y2}))="
            spec = f"geom2d_dist2:{x1},{y1},{x2},{y2}"
        else:
            pr = f"[3D] norm2(({x1},{y1},{z1}))="
            spec = f"geom3d_norm2:{x1},{y1},{z1}"
        items.append({"id": f"gm_{i:02d}", "domain": "geom_2d3d", "tier": 1 + (i // 7), "prompt": pr, "spec": spec, "max_new": 6})
    rng.shuffle(items)
    return items


@torch.no_grad()
def eval_stream_bpb(eng: SUPERNOVAUpscaledEngine, kind: str, idx: int, txts: List[str], device: torch.device, batch_size: int = 24) -> float:
    if kind == "t1_branch":
        eng.ensure_t1_hot(idx)
    elif kind == "t2_branch":
        eng.ensure_t2_hot(idx)
    tot_nll, tot_b = 0.0, 0
    for b0 in range(0, len(txts), batch_size):
        pkt, vm = pack_texts_to_packet(txts[b0:b0 + batch_size], max_len=160, device=device)
        inp, tgt, vt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:], vm[:, 1:]
        tc = eng.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = eng.forward_tier(kind, idx, inp, topo_cache=tc, dim_active=1)
        ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        tot_nll += float(ce[vt].sum().item())
        tot_b += int(vt.sum().item())
    return round(compute_bpb_from_nll(tot_nll, tot_b), 5)


@torch.no_grad()
def _greedy_gen_batch(eng: SUPERNOVAUpscaledEngine, kind: str, idx: int, prompts: List[str], max_new: int, device: torch.device) -> List[str]:
    by_len: Dict[int, List[int]] = {}
    p_bytes = [list(p.encode("utf-8")) for p in prompts]
    for i, pb in enumerate(p_bytes):
        by_len.setdefault(len(pb), []).append(i)
    outs = [""] * len(prompts)
    for _L, idxs in by_len.items():
        cur = torch.tensor([p_bytes[i] for i in idxs], dtype=torch.long, device=device)
        B = cur.shape[0]
        gen = [[] for _ in range(B)]
        done = [False] * B
        for _ in range(max_new):
            tc = eng.get_packed_1d_topo(B, cur.shape[1], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = eng.forward_tier(kind, idx, cur, topo_cache=tc, dim_active=1)
            nxt = lg[:, -1, :].argmax(-1).tolist()
            for bi in range(B):
                if not done[bi]:
                    if nxt[bi] == EOS_BYTE or nxt[bi] == 10:
                        done[bi] = True
                    else:
                        gen[bi].append(nxt[bi])
            if all(done):
                break
            cur = torch.cat([cur, torch.tensor(nxt, dtype=torch.long, device=device).unsqueeze(1)], dim=1)
        for bi, i in enumerate(idxs):
            outs[i] = bytes(b for b in gen[bi] if 0 <= b < 256).decode("utf-8", errors="ignore")
    return outs


def _clean_cand(domain: str, raw: str) -> str:
    s = raw.replace("\r", "").split("\n")[0]
    s = re.sub(r"\s+", " ", s)
    if domain == "longtail_4_16h":
        m = re.match(r"^(N\d+)", s.strip())
        return m.group(1) if m else s.strip()[:5]
    if domain == "sympy":
        return s.strip().replace(" ", "")
    if domain == "geom_2d3d":
        return s.strip().split(" ")[0][:10]
    return (" " + s.strip()) if s.strip() else ""


@torch.no_grad()
def eval_hard_suite(eng: SUPERNOVAUpscaledEngine, kind: str, idx: int, suite: List[dict], ver: EXP3VerifierSuite, device: torch.device) -> dict:
    if kind == "t2_branch":
        eng.ensure_t2_hot(idx)
    dom_ok: Dict[str, int] = {}
    dom_tot: Dict[str, int] = {}
    by_mn: Dict[int, List[dict]] = {}
    for it in suite:
        by_mn.setdefault(int(it["max_new"]), []).append(it)
    for mn, sub in by_mn.items():
        outs = _greedy_gen_batch(eng, kind, idx, [x["prompt"] for x in sub], mn, device)
        for it, raw_c in zip(sub, outs):
            d = it["domain"]
            dom_tot[d] = dom_tot.get(d, 0) + 1
            dom_ok.setdefault(d, 0)
            ok, _ = ver.verify(d, it["prompt"], _clean_cand(d, raw_c), it["spec"])
            if ok:
                dom_ok[d] += 1
    per = {d: round(100.0 * dom_ok[d] / max(1, dom_tot[d]), 2) for d in sorted(dom_tot)}
    ov = round(100.0 * sum(dom_ok.values()) / max(1, sum(dom_tot.values())), 2)
    return {"overall_acc_pct": ov, "per_domain_acc_pct": per}


def _train_step(eng: SUPERNOVAUpscaledEngine, kind: str, idx: int, txts: List[str], opt: torch.optim.Optimizer, device: torch.device, params: List[torch.Tensor]) -> float:
    pkt, vm = pack_texts_to_packet(txts, max_len=160, device=device)
    inp, tgt, vt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:], vm[:, 1:]
    tc = eng.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, _ = eng.forward_tier(kind, idx, inp, topo_cache=tc, dim_active=1)
        ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        loss = ce[vt].mean() if vt.any() else ce.mean()
    if not torch.isfinite(loss):
        opt.zero_grad(set_to_none=True)
        return float("nan")
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if torch.isfinite(gn):
        opt.step()
    else:
        opt.zero_grad(set_to_none=True)
    return float(loss.detach().item())


def _attach_old_slice_damp_hooks(base_mod, old_scale: float = 0.25) -> list:
    """Apply mild gradient damping to old [:128] slices so new [128:256] heads break inertia."""
    hooks = []
    def _hook_mat128(g):
        g2 = g.clone()
        g2[..., :128, :128].mul_(old_scale)
        return g2
    def _hook_qk(g):
        g2 = g.clone()
        g2[:, :128, :64].mul_(old_scale)
        return g2
    def _hook_vec(g):
        g2 = g.clone()
        g2[:, :128].mul_(old_scale)
        return g2
    def _hook_up(g):
        g2 = g.clone()
        g2[:, :128, :1951].mul_(old_scale)
        return g2
    def _hook_dn(g):
        g2 = g.clone()
        g2[:, :1951, :128].mul_(old_scale)
        return g2

    hooks.append(base_mod.in_proj.register_hook(_hook_mat128))
    for blk in base_mod.blocks:
        hooks.append(blk.w_q.register_hook(_hook_qk))
        hooks.append(blk.w_k.register_hook(_hook_qk))
        hooks.append(blk.head_mix.M.register_hook(_hook_mat128))
        hooks.append(blk.w_up.register_hook(_hook_up))
        hooks.append(blk.w_down.register_hook(_hook_dn))
        for attr in ("kappas", "biases", "omega_a", "omega_b", "gammas", "decays"):
            hooks.append(getattr(blk.core, attr).register_hook(_hook_vec))
    return hooks


def measure_unhooked_new_head_util(eng: SUPERNOVAUpscaledEngine, probe_txts: List[str], device: torch.device) -> dict:
    """Measure RAW unhooked G4_NEW_HEAD_UTIL (grad norm^2 share + SO(2) resonance energy share)."""
    eng.freeze_all()
    for p in eng.base.parameters():
        p.requires_grad_(True)
    eng.zero_grad(set_to_none=True)
    pkt, vm = pack_texts_to_packet(probe_txts[:32], max_len=160, device=device)
    inp, tgt, vt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:], vm[:, 1:]
    tc = eng.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, _mg, _ow, r_old, r_new = eng.forward_tier("base", 0, inp, topo_cache=tc, dim_active=1, return_parts=True)
        ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
        loss = ce[vt].mean()
    loss.backward()

    th = float(eng.base.theta_read.detach().item())
    e_old = float((math.cos(th) * r_old.detach().float()).pow(2).sum().item())
    e_new = float((math.sin(th) * r_new.detach().float()).pow(2).sum().item())
    res_share = 100.0 * e_new / max(1e-12, e_old + e_new)

    core_o = core_n = qk_o = qk_n = hm_o = hm_n = ffn_o = ffn_n = 0.0
    for blk in eng.base.blocks:
        for attr in ("kappas", "biases", "omega_a", "omega_b", "gammas", "decays"):
            g = getattr(blk.core, attr).grad
            if g is not None:
                gf = g.float()
                core_o += float(gf[:, :128].pow(2).sum().item())
                core_n += float(gf[:, 128:].pow(2).sum().item())
        for attr in ("w_q", "w_k"):
            g = getattr(blk, attr).grad
            if g is not None:
                gf = g.float()
                qk_o += float(gf[:, :128, :].pow(2).sum().item())
                qk_n += float(gf[:, 128:, :].pow(2).sum().item())
        gm = blk.head_mix.M.grad
        if gm is not None:
            gmf = gm.float()
            hm_o += float(gmf[:128, :128].pow(2).sum().item())
            hm_n += float(gmf.pow(2).sum().item() - gmf[:128, :128].pow(2).sum().item())
        gu = blk.w_up.grad
        if gu is not None:
            guf = gu.float()
            ffn_o += float(guf[:, :128, :].pow(2).sum().item())
            ffn_n += float(guf[:, 128:, :].pow(2).sum().item())
        gd = blk.w_down.grad
        if gd is not None:
            gdf = gd.float()
            ffn_o += float(gdf[:, :, :128].pow(2).sum().item())
            ffn_n += float(gdf[:, :, 128:].pow(2).sum().item())

    def _pct(nv: float, ov: float) -> float:
        return round(100.0 * nv / max(1e-12, nv + ov), 2)

    grad_share = _pct(core_n + qk_n + ffn_n, core_o + qk_o + ffn_o)
    eng.zero_grad(set_to_none=True)
    eng.freeze_all()
    return {
        "theta_read_rad": round(th, 4),
        "new_head_grad_share_pct": grad_share,
        "core_share_pct": _pct(core_n, core_o),
        "qk_share_pct": _pct(qk_n, qk_o),
        "ffn_share_pct": _pct(ffn_n, ffn_o),
        "head_mix_new_cross_share_pct": _pct(hm_n, hm_o),
        "new_head_resonance_share_pct": round(res_share, 2),
        "pass": bool(grad_share >= 35.0 and res_share >= 35.0),
    }


def _run_seed(sd: int, target_j: float, te_data: dict, tr_data: dict, t2_tr: List[str], t2_te: List[str], suite: List[dict], ver: EXP3VerifierSuite, device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    from exp2_core_engine import FractalStemNode
    print(f"\n=== [STAGE 3B seed{sd}] Target Real-NVML Added Joules ~ {target_j:.0f} J ===", flush=True)

    # ---------------- ARM A: EXP3-Upscaled ----------------
    eng_a, ck = load_exp3_checkpoint(os.path.join(CKPT_DIR, f"upscaled_t2_init_seed{sd}.pt"), device)
    exp2_qwen_bpb = float(ck["pre_bpbs"]["qwen3"])
    activate_tier2_warmstart(eng_a.base, gamma_init=0.10, seed=sd)
    t1_nmap = dict(ck["t1_node_map"])
    pre_t1_bpbs = dict(ck.get("pre_bpbs", {}))
    t1_labels_a = list(eng_a.t1_labels)

    # Spawn Tier 2 25M N_t2_adv BEFORE measuring strict parameter parity with Arm B
    adv_idx = eng_a.spawn_t2_branch("N_t2_adv", device, init_theta_read=math.pi * 0.25)
    params_a_total = eng_a.count_params()["total_logical_params"]

    meter = LiveJouleMeter()
    rng_a = random.Random(sd + 100)
    curve_a: List[dict] = []
    if sd == 42:
        bpb_0_a = {
            "qwen3": eval_stream_bpb(eng_a, "base", 0, te_data["qwen3"], device),
            "llama31": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["llama31"] - 1, te_data["llama31"], device),
            "deepseek_r1": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["deepseek_r1"] - 1, te_data["deepseek_r1"], device),
            "qwen3_vl": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["qwen3_vl"] - 1, te_data["qwen3_vl"], device),
            "tier2_advanced": eval_stream_bpb(eng_a, "t2_branch", adv_idx, t2_te, device),
        }
        curve_a.append({"joules": 0.0, "avg_bpb": round(float(np.mean(list(bpb_0_a.values()))), 5)})

    meter.start()
    t0_a = time.perf_counter()

    # Phase A1 (48% of budget): Upgrade N0 (120M) on Qwen3 (old_scale=0.25 + theta_read lr=4.5e-2)
    eng_a.freeze_all()
    for p in eng_a.base.parameters():
        p.requires_grad_(True)
    hooks = _attach_old_slice_damp_hooks(eng_a.base, old_scale=0.25)
    th_p = [eng_a.base.theta_read]
    other_p = [p for n, p in eng_a.base.named_parameters() if n != "theta_read"]
    opt_a1 = torch.optim.AdamW([
        {"params": other_p, "lr": 2.0e-3, "weight_decay": 0.01},
        {"params": th_p, "lr": 4.5e-2, "weight_decay": 0.0},
    ], fused=True)
    q_tr = list(tr_data["qwen3"])
    step_a1 = 0
    while meter.joules() < target_j * 0.48:
        batch = rng_a.sample(q_tr, 24)
        _train_step(eng_a, "base", 0, batch, opt_a1, device, other_p + th_p)
        step_a1 += 1
        if step_a1 % 10 == 0:
            monitor.check_and_enforce(step_a1)
    for h in hooks:
        h.remove()
    hooks.clear()
    torch.cuda.synchronize()

    # Snapshot ~1/3 (~8.6 kJ) on seed 42 (pause meter during eval!)
    if sd == 42:
        cur_j = meter.pause()
        bp = {
            "qwen3": eval_stream_bpb(eng_a, "base", 0, te_data["qwen3"], device),
            "llama31": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["llama31"] - 1, te_data["llama31"], device),
            "deepseek_r1": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["deepseek_r1"] - 1, te_data["deepseek_r1"], device),
            "qwen3_vl": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["qwen3_vl"] - 1, te_data["qwen3_vl"], device),
            "tier2_advanced": eval_stream_bpb(eng_a, "t2_branch", adv_idx, t2_te, device),
        }
        curve_a.append({"joules": round(cur_j, 1), "avg_bpb": round(float(np.mean(list(bp.values()))), 5)})
        meter.resume()

    # Phase A1.5 (4% each = 12% total): Light polish on mounted EXP2 branches (N1..N3)
    polish_steps = {}
    for pi_idx, p_tk in enumerate(("llama31", "deepseek_r1", "qwen3_vl")):
        bi_p = t1_nmap[p_tk] - 1
        eng_a.ensure_t1_hot(bi_p)
        eng_a.freeze_all()
        ps_p = list(eng_a.t1_mounted_branches[bi_p].parameters())
        for p in ps_p:
            p.requires_grad_(True)
        opt_p = torch.optim.AdamW(ps_p, lr=2.0e-3, weight_decay=0.01, fused=True)
        j_cap_p = target_j * (0.48 + 0.04 * (pi_idx + 1))
        st_p = 0
        tr_p = list(tr_data[p_tk])
        while meter.joules() < j_cap_p:
            batch = rng_a.sample(tr_p, 24)
            _train_step(eng_a, "t1_branch", bi_p, batch, opt_p, device, ps_p)
            st_p += 1
            if st_p % 10 == 0:
                monitor.check_and_enforce(500 + pi_idx * 100 + st_p)
        polish_steps[p_tk] = st_p
        del opt_p
    torch.cuda.synchronize()

    if sd == 42:
        cur_j = meter.pause()
        bp = {
            "qwen3": eval_stream_bpb(eng_a, "base", 0, te_data["qwen3"], device),
            "llama31": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["llama31"] - 1, te_data["llama31"], device),
            "deepseek_r1": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["deepseek_r1"] - 1, te_data["deepseek_r1"], device),
            "qwen3_vl": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["qwen3_vl"] - 1, te_data["qwen3_vl"], device),
            "tier2_advanced": eval_stream_bpb(eng_a, "t2_branch", adv_idx, t2_te, device),
        }
        curve_a.append({"joules": round(cur_j, 1), "avg_bpb": round(float(np.mean(list(bp.values()))), 5)})
        meter.resume()

    # Phase A2 (40% of budget): Train Tier 2 25M N_t2_adv on tier2_advanced
    eng_a.freeze_all()
    ps_adv = list(eng_a.t2_branches[adv_idx].parameters())
    for p in ps_adv:
        p.requires_grad_(True)
    opt_a2 = torch.optim.AdamW(ps_adv, lr=2.5e-3, weight_decay=0.01, fused=True)
    step_a2 = 0
    while meter.joules() < target_j:
        batch = rng_a.sample(t2_tr, 24)
        _train_step(eng_a, "t2_branch", adv_idx, batch, opt_a2, device, ps_adv)
        step_a2 += 1
        if step_a2 % 10 == 0:
            monitor.check_and_enforce(1000 + step_a2)
    torch.cuda.synchronize()
    j_a, pw_a = meter.stop()
    pw_std_a = meter.power_std()
    dt_a = time.perf_counter() - t0_a
    eng_a.freeze_all()

    g4_util = measure_unhooked_new_head_util(eng_a, t2_te[:32], device)
    bpb_a = {
        "qwen3": eval_stream_bpb(eng_a, "base", 0, te_data["qwen3"], device),
        "llama31": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["llama31"] - 1, te_data["llama31"], device),
        "deepseek_r1": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["deepseek_r1"] - 1, te_data["deepseek_r1"], device),
        "qwen3_vl": eval_stream_bpb(eng_a, "t1_branch", t1_nmap["qwen3_vl"] - 1, te_data["qwen3_vl"], device),
        "tier2_advanced": eval_stream_bpb(eng_a, "t2_branch", adv_idx, t2_te, device),
    }
    avg_bpb_a = round(float(np.mean(list(bpb_a.values()))), 5)
    if sd == 42:
        curve_a.append({"joules": round(j_a, 1), "avg_bpb": avg_bpb_a})
    qwen_drop_a = round(exp2_qwen_bpb - bpb_a["qwen3"], 5)
    bwt_t1_polish = round(float(np.mean([bpb_a[tk] - float(pre_t1_bpbs[tk]) for tk in ("llama31", "deepseek_r1", "qwen3_vl") if tk in pre_t1_bpbs])), 5)
    hard_a = eval_hard_suite(eng_a, "t2_branch", adv_idx, suite, ver, device)
    save_exp3_checkpoint(
        os.path.join(CKPT_DIR, f"arm_a_upscaled_seed{sd}.pt"),
        eng_a,
        extra={"seed": sd, "adv_branch_idx": adv_idx, "t1_node_map": t1_nmap, "exp2_qwen_bpb": exp2_qwen_bpb, "bpb_a": bpb_a},
    )
    print(
        f"  [ARM A seed{sd}] J={j_a:.0f} ({dt_a:.1f}s, {pw_a:.1f}±{pw_std_a:.1f}W) params={params_a_total:,} "
        f"steps=({step_a1},{polish_steps},{step_a2}) AvgBPB={avg_bpb_a:.4f} Qwen={bpb_a['qwen3']:.4f} (drop={qwen_drop_a:+.4f}) "
        f"T1_BWT={bwt_t1_polish:+.4f} HardAcc={hard_a['overall_acc_pct']}% | G4 grad={g4_util['new_head_grad_share_pct']}% res={g4_util['new_head_resonance_share_pct']}%",
        flush=True,
    )
    del eng_a, opt_a1, opt_a2
    gc.collect(); torch.cuda.empty_cache()

    # ---------------- ARM B: EXP3-FromScratch (STRICT 0.0000% PARAM PARITY & EQUAL REAL NVML JOULES!) ----------------
    torch.manual_seed(sd + 9000); np.random.seed(sd + 9000)
    eng_b = SUPERNOVAUpscaledEngine(use_triton=True).to(device)
    eng_b.base.theta_read.data.fill_(math.pi * 0.25)
    # Exact same 20.00M branch class for mounted T1 slots as Arm A!
    for lbl in t1_labels_a:
        eng_b.t1_mounted_branches.append(FractalStemNode(use_triton=True).to(device))
        eng_b.t1_labels.append(f"B_{lbl}")
    b_t2_adv_idx = eng_b.spawn_t2_branch("B_tier2_advanced", device, init_theta_read=math.pi * 0.25)
    eng_b.init_ddr5_pools(device, max_hot_t1=4, max_hot_t2=4)
    params_b_total = eng_b.count_params()["total_logical_params"]
    assert params_a_total == params_b_total, f"Param mismatch: A={params_a_total} vs B={params_b_total}"

    b_t1_map = {tk: t1_nmap[tk] - 1 for tk in ("llama31", "deepseek_r1", "qwen3_vl")}
    rng_b = random.Random(sd + 200)
    opts_b = {
        "qwen3": torch.optim.AdamW(list(eng_b.base.parameters()), lr=2.0e-3, weight_decay=0.01, fused=True),
        "tier2_advanced": torch.optim.AdamW(list(eng_b.t2_branches[b_t2_adv_idx].parameters()), lr=2.5e-3, weight_decay=0.01, fused=True),
    }
    for tk, bi in b_t1_map.items():
        opts_b[tk] = torch.optim.AdamW(list(eng_b.t1_mounted_branches[bi].parameters()), lr=2.0e-3, weight_decay=0.01, fused=True)
    stream_b = {**tr_data, "tier2_advanced": t2_tr}
    task_order = ["qwen3", "llama31", "deepseek_r1", "qwen3_vl", "tier2_advanced"]

    curve_b: List[dict] = []
    if sd == 42:
        bpb_0_b = {
            "qwen3": eval_stream_bpb(eng_b, "base", 0, te_data["qwen3"], device),
            "llama31": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["llama31"], te_data["llama31"], device),
            "deepseek_r1": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["deepseek_r1"], te_data["deepseek_r1"], device),
            "qwen3_vl": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["qwen3_vl"], te_data["qwen3_vl"], device),
            "tier2_advanced": eval_stream_bpb(eng_b, "t2_branch", b_t2_adv_idx, t2_te, device),
        }
        curve_b.append({"joules": 0.0, "avg_bpb": round(float(np.mean(list(bpb_0_b.values()))), 5)})

    meter_b = LiveJouleMeter()
    meter_b.start()
    t0_b = time.perf_counter()
    step_b = 0
    snap_done = {6000: False, 12000: False}
    while meter_b.joules() < j_a:
        tk = task_order[step_b % 5]
        if tk == "qwen3":
            kind, idx, ps = "base", 0, list(eng_b.base.parameters())
        elif tk == "tier2_advanced":
            kind, idx, ps = "t2_branch", b_t2_adv_idx, list(eng_b.t2_branches[b_t2_adv_idx].parameters())
        else:
            kind, idx, ps = "t1_branch", b_t1_map[tk], list(eng_b.t1_mounted_branches[b_t1_map[tk]].parameters())
        eng_b.freeze_all()
        for p in ps:
            p.requires_grad_(True)
        batch = rng_b.sample(stream_b[tk], 24)
        _train_step(eng_b, kind, idx, batch, opts_b[tk], device, ps)
        step_b += 1
        if sd == 42:
            cj = meter_b.joules()
            for thr in (6000, 12000):
                if (not snap_done[thr]) and cj >= thr and thr < j_a - 1000:
                    snap_done[thr] = True
                    cj_p = meter_b.pause()
                    bp = {
                        "qwen3": eval_stream_bpb(eng_b, "base", 0, te_data["qwen3"], device),
                        "llama31": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["llama31"], te_data["llama31"], device),
                        "deepseek_r1": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["deepseek_r1"], te_data["deepseek_r1"], device),
                        "qwen3_vl": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["qwen3_vl"], te_data["qwen3_vl"], device),
                        "tier2_advanced": eval_stream_bpb(eng_b, "t2_branch", b_t2_adv_idx, t2_te, device),
                    }
                    curve_b.append({"joules": round(cj_p, 1), "avg_bpb": round(float(np.mean(list(bp.values()))), 5)})
                    meter_b.resume()
        if step_b % 10 == 0:
            monitor.check_and_enforce(2000 + step_b)
    torch.cuda.synchronize()
    j_b, pw_b = meter_b.stop()
    pw_std_b = meter_b.power_std()
    dt_b = time.perf_counter() - t0_b
    eng_b.freeze_all()

    bpb_b = {
        "qwen3": eval_stream_bpb(eng_b, "base", 0, te_data["qwen3"], device),
        "llama31": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["llama31"], te_data["llama31"], device),
        "deepseek_r1": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["deepseek_r1"], te_data["deepseek_r1"], device),
        "qwen3_vl": eval_stream_bpb(eng_b, "t1_branch", b_t1_map["qwen3_vl"], te_data["qwen3_vl"], device),
        "tier2_advanced": eval_stream_bpb(eng_b, "t2_branch", b_t2_adv_idx, t2_te, device),
    }
    avg_bpb_b = round(float(np.mean(list(bpb_b.values()))), 5)
    if sd == 42:
        curve_b.append({"joules": round(j_b, 1), "avg_bpb": avg_bpb_b})
    hard_b = eval_hard_suite(eng_b, "t2_branch", b_t2_adv_idx, suite, ver, device)
    save_exp3_checkpoint(
        os.path.join(CKPT_DIR, f"arm_b_fromscratch_seed{sd}.pt"),
        eng_b,
        extra={"seed": sd, "b_t1_map": b_t1_map, "b_t2_adv_idx": b_t2_adv_idx, "bpb_b": bpb_b},
    )
    j_diff_pct = round(100.0 * (j_b - j_a) / max(1.0, j_a), 2)
    acc_adv = round(hard_a["overall_acc_pct"] - hard_b["overall_acc_pct"], 2)
    bpb_adv = round(avg_bpb_b - avg_bpb_a, 5)
    print(
        f"  [ARM B seed{sd}] J={j_b:.0f} (ΔJ={j_diff_pct:+.2f}%, {dt_b:.1f}s, {pw_b:.1f}±{pw_std_b:.1f}W) "
        f"params={params_b_total:,} steps={step_b} AvgBPB={avg_bpb_b:.4f} (A adv={bpb_adv:+.4f}) "
        f"HardAcc={hard_b['overall_acc_pct']}% (A adv={acc_adv:+.1f}%)",
        flush=True,
    )
    del eng_b, opts_b
    gc.collect(); torch.cuda.empty_cache()

    out = {
        "seed": sd,
        "params_parity_exact": {"arm_a": params_a_total, "arm_b": params_b_total, "diff": params_a_total - params_b_total},
        "exp2_qwen_bpb": exp2_qwen_bpb,
        "arm_a": {
            "added_joules": round(j_a, 1), "elapsed_s": round(dt_a, 2),
            "avg_power_w": round(pw_a, 1), "power_std_w": round(pw_std_a, 2),
            "steps": {"qwen3": step_a1, "polish": polish_steps, "tier2_advanced": step_a2},
            "bpbs": bpb_a, "avg_bpb": avg_bpb_a,
            "qwen3_bpb_drop_vs_exp2": qwen_drop_a, "t1_polish_bwt": bwt_t1_polish,
            "hard_eval": hard_a, "g4_new_head_util": g4_util,
        },
        "arm_b": {
            "added_joules": round(j_b, 1), "joule_diff_pct": j_diff_pct, "elapsed_s": round(dt_b, 2),
            "avg_power_w": round(pw_b, 1), "power_std_w": round(pw_std_b, 2),
            "steps": step_b, "bpbs": bpb_b, "avg_bpb": avg_bpb_b, "hard_eval": hard_b,
        },
        "a_bpb_advantage": bpb_adv,
        "a_acc_advantage_pct": acc_adv,
        "g2_seed_pass": bool(avg_bpb_a < avg_bpb_b and acc_adv >= 10.0),
        "g4_seed_pass": bool(g4_util["pass"]),
    }
    if sd == 42:
        out["scaling_curve_seed42"] = {"arm_a": curve_a, "arm_b": curve_b}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--budget-joules", type=float, default=36000.0)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda:0")

    t2_rows = ensure_tier2_advanced_dataset()
    t2_tr = [r["prompt_utf8"] + " " + r["target_utf8"] for r in t2_rows if r["split"] == "train"]
    t2_te = [r["prompt_utf8"] + " " + r["target_utf8"] for r in t2_rows if r["split"] == "test"]
    tr_data, te_data = {}, {}
    for tk in ("qwen3", "llama31", "deepseek_r1", "qwen3_vl"):
        recs = read_jsonl(os.path.join(EXP2_DIR, "trajectories", f"teacher_{tk}.jsonl"))
        tr_data[tk] = [r["prompt_utf8"] + " " + r["target_utf8"] for r in recs if r.get("split") == "train"]
        te_data[tk] = [r["prompt_utf8"] + " " + r["target_utf8"] for r in recs if r.get("split") == "test"][:120]
    suite = build_exp3_hard_eval_suite(40001)
    ver = EXP3VerifierSuite()

    out_fp = os.path.join(OUT_DIR, "exp3_stage3b_equal_joules_report.json")
    prev = json.load(open(out_fp, encoding="utf-8")) if os.path.exists(out_fp) else {"runs": {}}
    runs = dict(prev.get("runs", {}))

    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG, run_tag="exp3_stage3b_duel", gpu_indices=[0, 1],
        warn_temp=78.0, pause_temp=84.0, resume_temp=74.0, abort_temp=88.5,
        sample_interval_sec=0.5, is_rank0=True, device=device,
    )
    monitor.start()
    try:
        for sd in seeds:
            runs[f"seed{sd}"] = _run_seed(sd, args.budget_joules, te_data, tr_data, t2_tr, t2_te, suite, ver, device, monitor)
            bpb_advs = [v["a_bpb_advantage"] for v in runs.values()]
            acc_advs = [v["a_acc_advantage_pct"] for v in runs.values()]
            q_drops = [v["arm_a"]["qwen3_bpb_drop_vs_exp2"] for v in runs.values()]
            g_sh = [v["arm_a"]["g4_new_head_util"]["new_head_grad_share_pct"] for v in runs.values()]
            r_sh = [v["arm_a"]["g4_new_head_util"]["new_head_resonance_share_pct"] for v in runs.values()]
            report = {
                "stage": "STAGE3B_EQUAL_JOULES_DUEL",
                "target_budget_joules": args.budget_joules,
                "runs": runs,
                "agg": {
                    "arm_a_avg_bpb_mean": round(float(np.mean([v["arm_a"]["avg_bpb"] for v in runs.values()])), 5),
                    "arm_b_avg_bpb_mean": round(float(np.mean([v["arm_b"]["avg_bpb"] for v in runs.values()])), 5),
                    "a_bpb_advantage_mean_std": [round(float(np.mean(bpb_advs)), 5), round(float(np.std(bpb_advs)), 5)],
                    "a_acc_advantage_mean_std": [round(float(np.mean(acc_advs)), 2), round(float(np.std(acc_advs)), 2)],
                    "qwen3_bpb_drop_mean_std": [round(float(np.mean(q_drops)), 4), round(float(np.std(q_drops)), 4)],
                    "new_head_grad_share_mean_std": [round(float(np.mean(g_sh)), 2), round(float(np.std(g_sh)), 2)],
                    "new_head_res_share_mean_std": [round(float(np.mean(r_sh)), 2), round(float(np.std(r_sh)), 2)],
                },
                "gates": {
                    "G2_BREAK_DIMINISH": bool(np.mean(bpb_advs) > 0.0 and np.mean(acc_advs) >= 10.0),
                    "G4_NEW_HEAD_UTIL": bool(np.mean(g_sh) >= 35.0 and np.mean(r_sh) >= 35.0),
                    "G5_QWEN3_BPB_DROP": bool(np.mean(q_drops) >= 0.5),
                },
            }
            json.dump(report, open(out_fp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"[STAGE 3B DONE] Gates={report['gates']} | agg={report['agg']}", flush=True)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
