"""Section 7 Benchmark Driver v2: Closed-Loop S1 Rollout, S2 Analogy v2, S4 Symmetry Ablation.

Dual-GPU TP=2 compatible with active <90°C NVML thermal monitor.
Arm 0 uses exact ASCII byte-level vocab (vocab_size=128) for zero tokenization handicap
and strict parameter parity (10M / 50M <= 0.15%).
All evaluations use STRICT CLOSED-LOOP AUTOREGRESSIVE ROLLOUT (zero teacher forcing!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from ascent_sandwich_engine import AscentSandwichEngine
from supernova_models import (
    LlamaBaselineTransformer,
    LlamaConfig,
    SupernovaConfig,
    SupernovaModel,
    build_model,
)
from thermal_monitor import DualGPUThermalMonitor
from tp2_parallel import cleanup_tp, count_unique_global_params, init_tp, sync_replicated_grads


def _load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _roc_auc(y_true: List[int], y_score: List[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        rank_sum += avg_r * sum(pairs[k][1] for k in range(i, j))
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / float(pos * neg)


def _compute_ece(confs: List[float], correct: List[int], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    c_a = np.asarray(confs, dtype=np.float64)
    y_a = np.asarray(correct, dtype=np.float64)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = bi / n_bins, (bi + 1) / n_bins
        mask = (c_a >= lo) & (c_a < hi if bi < n_bins - 1 else c_a <= hi)
        if mask.any():
            ece += (mask.sum() / len(c_a)) * abs(y_a[mask].mean() - c_a[mask].mean())
    return float(ece)


def _hop_half_life(hop_accs: Dict[str, float]) -> float:
    pts = sorted([(int(k), float(v)) for k, v in hop_accs.items()])
    if not pts:
        return 0.0
    if pts[0][1] < 50.0:
        return round(pts[0][0] * (pts[0][1] / 50.0), 2)
    for i in range(len(pts) - 1):
        h0, a0 = pts[i]
        h1, a1 = pts[i + 1]
        if a0 >= 50.0 and a1 < 50.0:
            return round(h0 + ((a0 - 50.0) / max(1e-6, a0 - a1)) * (h1 - h0), 2)
    return float(pts[-1][0])


def _make_rollout_batch(rows: List[dict], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    texts = [r["text"] for r in rows]
    T = max(len(s) for s in texts)
    arr = np.zeros((len(rows), T), dtype=np.int64)
    tgt = np.full((len(rows), T - 1), -100, dtype=np.int64)
    gt_mark = ord(">")
    for i, s in enumerate(texts):
        b = np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64)
        arr[i, :len(b)] = b
        # Train exact 2-digit next state right after every '>'
        for pos in range(len(b) - 1):
            if b[pos] == gt_mark or (pos > 0 and b[pos - 1] == gt_mark):
                tgt[i, pos] = b[pos + 1]
    return torch.from_numpy(arr[:, :-1]).to(device), torch.from_numpy(tgt).to(device)


def _build_task_model(arm: str, scale: str, tp_size: int, tp_rank: int, tp_group, sym_flags: Optional[dict] = None):
    sf = sym_flags or {}
    if arm == "arm0":
        if scale == "s0":
            cfg = LlamaConfig(name="s0_arm0", vocab_size=128, d_model=96, n_heads=4, n_layers=4, d_ff=256, tp_size=tp_size, tp_rank=tp_rank)
        elif scale == "10m":
            cfg = LlamaConfig(name="zt_arm0_10m", vocab_size=128, d_model=320, n_heads=8, n_layers=8, d_ff=872, tp_size=tp_size, tp_rank=tp_rank)
        else:
            cfg = LlamaConfig(name="zt_arm0_50m", vocab_size=128, d_model=640, n_heads=10, n_layers=10, d_ff=1744, tp_size=tp_size, tp_rank=tp_rank)
        return LlamaBaselineTransformer(cfg, tp_group=tp_group)

    if scale == "s0":
        cfg = SupernovaConfig(
            name=f"s0_{arm}", num_nodes=4, node_dim=32, num_layers=4, ffn_hidden=96,
            mirror_every=2, use_triton=True, tp_size=tp_size, tp_rank=tp_rank,
            sym_codec_tie=sf.get("sym_codec_tie", True),
            sym_dual_sector_z2=sf.get("sym_dual_sector_z2", True),
            sym_bidirectional_time=sf.get("sym_bidirectional_time", True),
            sym_butterfly_orth=sf.get("sym_butterfly_orth", True),
        )
        return SupernovaModel(cfg, tp_group=tp_group)

    m = build_model("arm1" if arm.startswith("arm1") else "arm2", scale, use_triton=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
    if not sf.get("sym_codec_tie", True):
        m.set_sym_codec_tie(False)
    if not sf.get("sym_dual_sector_z2", True):
        m.cfg.sym_dual_sector_z2 = False
        for blk in m.clusters:
            blk.sym_dual_sector_z2 = False
    if not sf.get("sym_bidirectional_time", True):
        m.cfg.sym_bidirectional_time = False
        for blk in m.clusters:
            blk.sym_bidirectional_time = False
    if not sf.get("sym_butterfly_orth", True):
        m.set_sym_butterfly_orth(False)
    return m


def _forward_logits_full(model, is_byte: bool, x: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if is_byte:
            s = torch.zeros_like(x)
            fl = torch.ones((x.shape[0],), dtype=torch.bool, device=x.device)
            return model(x, utf8_s_in=s, utf8_s_target=s, is_utf8_text=fl, apply_utf8_mask=False)[:, :, :128].float()
        loc = model(x).float()
    if model.tp_size > 1:
        parts = [torch.empty_like(loc[:, -1:, :]) for _ in range(model.tp_size)]
        dist.all_gather(parts, loc[:, -1:, :].contiguous(), group=model.tp_group)
        return torch.cat(parts, dim=-1)
    return loc


@torch.no_grad()
def _eval_closed_loop_rollout(model, is_byte: bool, rows: List[dict], device: torch.device, batch_size: int = 100) -> dict:
    """Strictly closed-loop autoregressive rollout (model's own outputs feed next step!)."""
    model.eval()
    n_chain_ok = 0
    n_node_ok = 0
    n_node_tot = 0
    n_total = len(rows)

    # Group by exact hop length so batching is exact with zero padding
    by_h: Dict[int, List[dict]] = {}
    for r in rows:
        by_h.setdefault(int(r["hops"]), []).append(r)

    for h, grp in by_h.items():
        for st_i in range(0, len(grp), batch_size):
            chunk = grp[st_i:st_i + batch_size]
            B = len(chunk)
            cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in chunk], dtype=torch.long, device=device)
            ok_chain = np.ones(B, dtype=bool)
            for k in range(h):
                if k > 0:
                    op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in chunk], dtype=torch.long, device=device)
                    cur = torch.cat([cur, op_t], dim=1)
                preds = []
                for _ in range(2):
                    lg = _forward_logits_full(model, is_byte, cur)[:, -1, :]
                    tk = lg.argmax(dim=-1)
                    preds.append(tk.cpu().numpy())
                    cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                p_mat = np.stack(preds, axis=1)
                for i, r in enumerate(chunk):
                    n_node_tot += 1
                    pred_s = bytes(p_mat[i].tolist()).decode("ascii", errors="ignore")
                    if pred_s == r["states"][k + 1]:
                        n_node_ok += 1
                    else:
                        ok_chain[i] = False
            n_chain_ok += int(ok_chain.sum())

    return {
        "acc_pct": round(n_chain_ok / max(1, n_total) * 100.0, 2),
        "step_acc_pct": round(n_node_ok / max(1, n_node_tot) * 100.0, 2),
        "n_correct": n_chain_ok,
        "n_total": n_total,
    }


@torch.no_grad()
def _eval_s1_ood_ece(model, is_byte: bool, rows: List[dict], device: torch.device) -> dict:
    model.eval()
    y_true, y_score, confs, corr = [], [], [], []
    for r in rows:
        raw = np.frombuffer(r["text"].encode("ascii", errors="replace"), dtype=np.uint8).clip(0, 127).astype(np.int64)
        x = torch.from_numpy(raw).unsqueeze(0).to(device)
        if is_byte:
            s = torch.zeros_like(x)
            fl = torch.tensor([True], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, tele = model(x, utf8_s_in=s, utf8_s_target=s, is_utf8_text=fl, apply_utf8_mask=False, return_telemetry=True)
            rr = tele["raw_res"].float()
            top2 = torch.topk(rr, k=2, dim=-1).values
            margin = float((top2[..., 0] - top2[..., 1]).mean().item())
            y_score.append(-margin)
            confs.append(float(F.softmax(logits[:, -1, :128].float(), dim=-1).max().item()))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loc = model(x).float()
            if model.tp_size > 1:
                parts = [torch.empty_like(loc) for _ in range(model.tp_size)]
                dist.all_gather(parts, loc.contiguous(), group=model.tp_group)
                full_l = torch.cat(parts, dim=-1)
            else:
                full_l = loc
            probs = F.softmax(full_l, dim=-1)
            ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item())
            y_score.append(ent)
            confs.append(float(probs[:, -1, :].max().item()))
        y_true.append(int(r["is_unanswerable"]))
        corr.append(1 - int(r["is_unanswerable"]))
    return {
        "ood_auroc": round(_roc_auc(y_true, y_score), 4),
        "ood_ece": round(_compute_ece(confs, corr, n_bins=10), 4),
        "metric": "conjugate_margin" if is_byte else "softmax_entropy",
    }


def train_rollout(model, arm: str, train_rows: List[dict], device: torch.device, steps: int, batch_size: int, lr: float,
                  tp_size: int, tp_group, monitor: DualGPUThermalMonitor, ascent_mode: str = "adjoint_sandwich", seed: int = 42) -> dict:
    rng = random.Random(seed)
    is_byte = (arm != "arm0")
    is_ascent = arm.startswith("arm2")
    model.train()

    if is_ascent:
        eng = AscentSandwichEngine(model, lr=lr, eta=0.30, alpha_seed=0.25, num_segments=4,
                                   grad_clip=1.0, use_amp=True, tp_group=tp_group, mode=ascent_mode, seg_layers=3)
        opt = None
    else:
        eng = None
        if is_byte:
            mp = [p for n, p in model.named_parameters() if "logit_scale" not in n]
            sp = [p for n, p in model.named_parameters() if "logit_scale" in n]
            opt = torch.optim.AdamW([{"params": mp, "lr": lr}, {"params": sp, "lr": min(0.25, lr * 40.0), "weight_decay": 0.0}], betas=(0.9, 0.95), weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)

    warmup = max(10, int(0.06 * steps))
    t0 = time.monotonic()
    cool = 0.0
    last_loss = 0.0
    nan_cnt = 0
    for s in range(1, steps + 1):
        cool += monitor.check_and_enforce(s)
        if s - 1 < warmup:
            cur_lr = lr * s / warmup
        else:
            prog = min(1.0, (s - 1 - warmup) / max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        batch_rows = [train_rows[rng.randrange(len(train_rows))] for _ in range(batch_size)]
        x, y = _make_rollout_batch(batch_rows, device)
        if is_ascent:
            eng.set_lr(cur_lr, cur_lr * 1.5)
            st = torch.zeros_like(x)
            fl = torch.ones((batch_size,), dtype=torch.bool, device=device)
            stats = eng.step(x, y, st, st, is_utf8_text=fl, apply_utf8_mask=False)
            last_loss = stats["loss"]
            if stats["nan_detected"]:
                nan_cnt += 1
        else:
            opt.param_groups[0]["lr"] = cur_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = min(0.25, cur_lr * 40.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_byte:
                    st = torch.zeros_like(x)
                    fl = torch.ones((batch_size,), dtype=torch.bool, device=device)
                    loss, _ = model.compute_loss(x, y, st, st, is_utf8_text=fl, apply_utf8_mask=False)
                else:
                    loss, _ = model.compute_loss(x, y)
            last_loss = float(loss.detach().item())
            if not math.isfinite(last_loss):
                nan_cnt += 1
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if tp_size > 1:
                sync_replicated_grads(model, tp_group)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    return {"final_loss": round(last_loss, 4) if math.isfinite(last_loss) else "inf",
            "active_sec": round(max(1e-6, time.monotonic() - t0 - cool), 1),
            "steps": steps, "nan_count": nan_cnt}


def run_s1_suite(scale: str, arms, steps: int, batch_size: int, lr_map: dict, tp_rank: int, tp_size: int, device, tp_group, monitor) -> dict:
    s1_dir = "data/supernova_zero_tail/s1_rollout"
    tr = _load_jsonl(os.path.join(s1_dir, "train.jsonl"))
    ood_rows = _load_jsonl(os.path.join(s1_dir, "s1_ood_ece.jsonl"))  # Strictly 50/50 interleaved!
    tests = {str(h): _load_jsonl(os.path.join(s1_dir, f"test_h{h}.jsonl")) for h in (2, 4, 6, 8, 12, 16)}

    out = {}
    for label, arm, sym_flags in arms:
        sf = dict(sym_flags)
        amode = sf.pop("_ascent_mode", "adjoint_sandwich")
        is_byte = (arm != "arm0")
        torch.manual_seed(42)
        m = _build_task_model(arm, scale, tp_size, tp_rank, tp_group, sf).to(device)
        n_p = count_unique_global_params(m, tp_size)
        tr_info = train_rollout(m, arm, tr, device, steps=steps, batch_size=batch_size, lr=lr_map[arm],
                                tp_size=tp_size, tp_group=tp_group, monitor=monitor, ascent_mode=amode)
        hop_res, hop_acc = {}, {}
        for h, rows in tests.items():
            er = _eval_closed_loop_rollout(m, is_byte, rows, device)
            hop_res[h] = er
            hop_acc[h] = er["acc_pct"]
        h50 = _hop_half_life(hop_acc)
        ood = _eval_s1_ood_ece(m, is_byte, ood_rows, device)
        out[label] = {"arm": arm, "scale": scale, "n_params": n_p, "train": tr_info,
                      "s1a_hops": hop_res, "h50_hops": h50, "s1a_ood_ece": ood}
        if tp_rank == 0:
            print(f"[S1 {label:20s}] p={n_p:,} loss={tr_info['final_loss']} | "
                  f"h2/4/6/8/12/16={hop_acc['2']}/{hop_acc['4']}/{hop_acc['6']}/{hop_acc['8']}/{hop_acc['12']}/{hop_acc['16']}% | "
                  f"H50={h50} | OOD={ood['ood_auroc']} ECE={ood['ood_ece']}", flush=True)
        del m; torch.cuda.empty_cache()
    return out


def run_s2_suite(scale: str, arms, steps: int, batch_size: int, lr_map: dict, tp_rank: int, tp_size: int, device, tp_group, monitor) -> dict:
    s2_dir = "data/supernova_zero_tail/s2_analogy_v2"
    tr = _load_jsonl(os.path.join(s2_dir, "train.jsonl"))
    te_a = _load_jsonl(os.path.join(s2_dir, "test_A_2to4.jsonl"))
    te_b24 = _load_jsonl(os.path.join(s2_dir, "test_B_2to4.jsonl"))
    te_b68 = _load_jsonl(os.path.join(s2_dir, "test_B_6to8.jsonl"))

    out = {}
    for label, arm, sym_flags in arms:
        sf = dict(sym_flags)
        amode = sf.pop("_ascent_mode", "adjoint_sandwich")
        is_byte = (arm != "arm0")
        torch.manual_seed(51)
        m = _build_task_model(arm, scale, tp_size, tp_rank, tp_group, sf).to(device)
        n_p = count_unique_global_params(m, tp_size)
        tr_info = train_rollout(m, arm, tr, device, steps=steps, batch_size=batch_size, lr=lr_map[arm],
                                tp_size=tp_size, tp_group=tp_group, monitor=monitor, ascent_mode=amode, seed=51)
        aa = _eval_closed_loop_rollout(m, is_byte, te_a, device)["acc_pct"]
        ab24 = _eval_closed_loop_rollout(m, is_byte, te_b24, device)["acc_pct"]
        ab68 = _eval_closed_loop_rollout(m, is_byte, te_b68, device)["acc_pct"]
        ratio24 = round(ab24 / max(1.0, aa), 4)
        ratio68 = round(ab68 / max(1.0, aa), 4)
        out[label] = {
            "arm": arm, "n_params": n_p, "train": tr_info,
            "acc_A_2to4_pct": aa, "acc_B_2to4_pct": ab24, "acc_B_6to8_pct": ab68,
            "analogy_transfer_ratio": ratio24, "analogy_extrap_ratio_6to8": ratio68,
        }
        if tp_rank == 0:
            print(f"[S2 {label:20s}] loss={tr_info['final_loss']} | A(2-4)={aa:.1f}% | B(2-4)={ab24:.1f}% (R={ratio24:.3f}) | B(6-8)={ab68:.1f}% (R={ratio68:.3f})", flush=True)
        del m; torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="results/supernova/zero_tail/s1_s2_s4_results.json")
    parser.add_argument("--thermal-log", default="results/supernova/thermal_log_abc.jsonl")
    args = parser.parse_args()

    tp_rank, tp_size, _, device, tp_group = init_tp()
    is_rank0 = (tp_rank == 0)
    if is_rank0:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    monitor = DualGPUThermalMonitor(
        log_path=args.thermal_log if is_rank0 else None,
        run_tag="sec7_s1s2s4_v2", is_rank0=is_rank0, device=device, tp_group=tp_group,
    )
    monitor.start()
    try:
        lr_s0 = {"arm0": 3e-3, "arm1": 5e-3, "arm2": 4e-3}
        lr_10m = {"arm0": 2e-3, "arm1": 3e-3, "arm2": 3e-3}
        lr_50m = {"arm0": 1.5e-3, "arm1": 2e-3, "arm2": 2e-3}

        s0_res = run_s1_suite("s0", [("s0_arm0", "arm0", {}), ("s0_arm1", "arm1", {}), ("s0_arm2_adj", "arm2", {"_ascent_mode": "adjoint_sandwich"})],
                              steps=600, batch_size=64, lr_map=lr_s0, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)

        main_arms = [("arm0_10m", "arm0", {}), ("arm1_10m", "arm1", {}), ("arm2_10m_adj", "arm2", {"_ascent_mode": "adjoint_sandwich"}), ("arm2_10m_dtp_seg", "arm2", {"_ascent_mode": "dtp_seg"})]
        s1_10m = run_s1_suite("10m", main_arms, steps=800, batch_size=64, lr_map=lr_10m, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)

        s2_arms = [("arm0_10m", "arm0", {}), ("arm1_10m", "arm1", {}), ("arm2_10m_adj", "arm2", {"_ascent_mode": "adjoint_sandwich"})]
        s2_10m = run_s2_suite("10m", s2_arms, steps=800, batch_size=64, lr_map=lr_10m, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)

        s4_arms = [
            ("s4_intact_arm1", "arm1", {}),
            ("s4_no_sym_a_codec", "arm1", {"sym_codec_tie": False}),
            ("s4_no_sym_b_z2", "arm1", {"sym_dual_sector_z2": False}),
            ("s4_no_sym_c_time", "arm1", {"sym_bidirectional_time": False}),
            ("s4_no_sym_d_orth", "arm1", {"sym_butterfly_orth": False}),
        ]
        s4_s1 = run_s1_suite("10m", s4_arms, steps=700, batch_size=64, lr_map=lr_10m, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)
        s4_s2 = run_s2_suite("10m", s4_arms, steps=700, batch_size=64, lr_map=lr_10m, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)

        s1_50m = run_s1_suite("50m", [("arm0_50m", "arm0", {}), ("arm1_50m", "arm1", {}), ("arm2_50m_adj", "arm2", {"_ascent_mode": "adjoint_sandwich"})],
                              steps=600, batch_size=64, lr_map=lr_50m, tp_rank=tp_rank, tp_size=tp_size, device=device, tp_group=tp_group, monitor=monitor)

        b4 = s4_s1["s4_intact_arm1"]["s1a_hops"]["4"]["acc_pct"]
        b8 = s4_s1["s4_intact_arm1"]["s1a_hops"]["8"]["acc_pct"]
        b12 = s4_s1["s4_intact_arm1"]["s1a_hops"]["12"]["acc_pct"]
        bs2 = s4_s2["s4_intact_arm1"]["acc_B_6to8_pct"]
        delta_sym = {}
        for k in ("s4_no_sym_a_codec", "s4_no_sym_b_z2", "s4_no_sym_c_time", "s4_no_sym_d_orth"):
            delta_sym[k] = {
                "dAcc_S1_h4": round(b4 - s4_s1[k]["s1a_hops"]["4"]["acc_pct"], 2),
                "dAcc_S1_h8": round(b8 - s4_s1[k]["s1a_hops"]["8"]["acc_pct"], 2),
                "dAcc_S1_h12": round(b12 - s4_s1[k]["s1a_hops"]["12"]["acc_pct"], 2),
                "dAcc_S2_B68": round(bs2 - s4_s2[k]["acc_B_6to8_pct"], 2),
            }

        out = {
            "s0_prescreen": s0_res,
            "s1_10m": s1_10m,
            "s2_10m": s2_10m,
            "s4_symmetry_ablation": {"s1": s4_s1, "s2": s4_s2, "delta_acc_sym": delta_sym},
            "s1_50m_gonogo": s1_50m,
            "thermal": monitor.summary() if is_rank0 else {},
        }
        if is_rank0:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            print(f"[SAVED] {args.out_json}", flush=True)
    finally:
        monitor.stop()
        if dist.is_initialized():
            dist.barrier()
        cleanup_tp()


if __name__ == "__main__":
    main()
