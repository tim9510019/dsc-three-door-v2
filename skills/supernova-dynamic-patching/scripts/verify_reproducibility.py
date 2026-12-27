"""Automated End-to-End Reproducibility Audit for SUPERNOVA (Phases 1-4).

Executes 4 independent checks and writes results/supernova/phase4_dp/reproducibility_audit.json:
  1. Environment & Hardware Manifest (versions, GPUs, driver, live temps < 90°C)
  2. Seeded GPU Determinism Proof (2 identical-seed 3-step trajectories on real corpus batches)
  3. Cross-File Numeric Consistency Audit (summary.json vs stage4a/4c/master JSONs, thermal log recount,
     all 4 master JSONs & all 22 PNG figures present and non-empty > 10 KB)
  4. Zero-Leakage & Portability Hygiene (corpus manifest, S1/S2 strict masking, zero /home/ paths)

Exits non-zero if ANY check fails.
"""
from __future__ import annotations

import glob
import json
import math
import os
import platform
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import AlignedCorpusLoader
from supernova_dp_models import AscentSandwichDP, build_dp_model
from supernova_models import build_model


def _collect_env_and_hw() -> Tuple[bool, dict]:
    import huggingface_hub
    import matplotlib
    import pyarrow
    import tokenizers
    import triton
    import subprocess

    gpus = []
    temps_ok = True
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,temperature.gpu,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            temp_c = float(parts[2])
            if temp_c >= 90.0:
                temps_ok = False
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "temp_c": temp_c,
                    "vram_total_mib": int(parts[3]),
                    "driver_version": parts[4],
                }
            )
    except Exception as e:
        return False, {"error": f"nvidia-smi failed: {e}"}

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "tokenizers": tokenizers.__version__,
        "pyarrow": pyarrow.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "gpus": gpus,
        "all_temps_under_90c": temps_ok,
    }
    ok = torch.cuda.is_available() and len(gpus) >= 1 and temps_ok
    print(f"[CHECK 1] Environment & HW: {'PASS' if ok else 'FAIL'} | python={info['python']} torch={info['torch']} triton={info['triton']} gpus={len(gpus)} temps={[g['temp_c'] for g in gpus]}")
    return ok, info


def _run_dp_traj(
    mode: str,
    tau: float,
    is_arm2: bool,
    use_bf16: bool,
    corpus_dir: str,
    device: torch.device,
    seed: int = 42,
    steps: int = 3,
) -> Tuple[List[float], List[int]]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if not use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        m = build_dp_model(
            scale="10m", mode=mode, tau=tau, use_triton=True, use_reversible=False, tp_size=1, tp_rank=0
        ).to(device)
        lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=256, batch_size=4, seed=seed)
        losses: List[float] = []
        n_patches_list: List[int] = []
        if is_arm2:
            eng = AscentSandwichDP(m, lr=3e-3, eta=0.30, alpha_seed=0.25, grad_clip=1.0, use_amp=use_bf16)
            for s in range(steps):
                b = lo.get_byte_batch(device)
                st = eng.step(
                    b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"],
                    b["is_utf8_text"], verify_cut=(s == 0),
                )
                losses.append(float(st["loss"]))
                n_patches_list.append(int(st["n_patches"]))
        else:
            main_p = [p for n, p in m.named_parameters() if "logit_scale" not in n]
            scale_p = [p for n, p in m.named_parameters() if "logit_scale" in n]
            opt = torch.optim.AdamW(
                [{"params": main_p, "lr": 3e-3}, {"params": scale_p, "lr": 0.12, "weight_decay": 0.0}],
                betas=(0.9, 0.95), weight_decay=1e-2,
            )
            for _ in range(steps):
                b = lo.get_byte_batch(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    lg, aux_l, meta = m.forward(
                        b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"],
                        is_utf8_text=b["is_utf8_text"], return_aux=True,
                    )
                    main_l = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                    loss = main_l + (
                        m.cfg.aux_loss_weight * F.cross_entropy(aux_l.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
                        if aux_l is not None else 0.0
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                losses.append(float(main_l.item()))
                n_patches_list.append(int(meta["n_patches"]))
        del m
        torch.cuda.empty_cache()
        return losses, n_patches_list
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _run_arm1_traj(corpus_dir: str, device: torch.device, seed: int = 42, steps: int = 3) -> Tuple[List[float], List[int]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    m = build_model("arm1", scale="10m", use_triton=True, tp_size=1, tp_rank=0).to(device)
    lo = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=256, batch_size=4, seed=seed)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=1e-2)
    losses: List[float] = []
    tokens_list: List[int] = []
    for _ in range(steps):
        b = lo.get_byte_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.compute_loss(
                b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"]
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
        tokens_list.append(int(b["raw_bytes"]))
    del m
    torch.cuda.empty_cache()
    return losses, tokens_list


def _check_determinism() -> Tuple[bool, dict]:
    corpus_dir = os.path.join(_REPO, "data", "supernova_corpus")
    device = torch.device("cuda:0")
    cases = [
        ("dp_static_10m_fp32", lambda: _run_dp_traj("static", 0.0, False, False, corpus_dir, device), 1e-5),
        ("dp_static_10m_bf16", lambda: _run_dp_traj("static", 0.0, False, True, corpus_dir, device), 1e-4),
        ("supernova_dp_10m_bf16", lambda: _run_dp_traj("dynamic", 0.3315, False, True, corpus_dir, device), 1e-4),
        ("supernova_dp_arm2_10m_bf16", lambda: _run_dp_traj("dynamic", 0.3315, True, True, corpus_dir, device), 1e-4),
        ("supernova_arm1_10m_bf16", lambda: _run_arm1_traj(corpus_dir, device), 1e-4),
    ]
    all_ok = True
    details: Dict[str, Any] = {}
    for name, fn, tol in cases:
        l1, p1 = fn()
        l2, p2 = fn()
        max_diff = max(abs(a - b) for a, b in zip(l1, l2))
        same_patches = (p1 == p2)
        ok = same_patches and (max_diff <= tol)
        if not ok:
            all_ok = False
        details[name] = {
            "pass": ok,
            "tol": tol,
            "max_loss_abs_diff": max_diff,
            "run1_losses": [round(x, 6) for x in l1],
            "run2_losses": [round(x, 6) for x in l2],
            "run1_patches_or_bytes": p1,
            "run2_patches_or_bytes": p2,
            "same_patches_or_bytes": same_patches,
        }
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s}: max_diff={max_diff:.3e} (tol={tol:.0e}) same_patches={same_patches}")
    print(f"[CHECK 2] Seeded GPU Determinism: {'PASS' if all_ok else 'FAIL'}")
    return all_ok, details


def _compare_dicts(src: dict, dst: dict, tol: float = 1e-6, prefix: str = "") -> List[str]:
    errs: List[str] = []
    for k, v in src.items():
        if k not in dst:
            errs.append(f"missing key {prefix}{k}")
            continue
        dv = dst[k]
        if isinstance(v, dict) and isinstance(dv, dict):
            errs.extend(_compare_dicts(v, dv, tol=tol, prefix=f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if not isinstance(dv, (int, float)) or abs(float(v) - float(dv)) > tol:
                errs.append(f"mismatch {prefix}{k}: {v} vs {dv}")
        else:
            if v != dv:
                errs.append(f"mismatch {prefix}{k}: {v!r} vs {dv!r}")
    return errs


def _check_cross_file_consistency() -> Tuple[bool, dict]:
    p4_root = os.path.join(_REPO, "results", "supernova", "phase4_dp")
    s4a = json.load(open(os.path.join(p4_root, "stage4a_pareto_10m.json"), encoding="utf-8"))
    s4c = json.load(open(os.path.join(p4_root, "stage4c_results.json"), encoding="utf-8"))
    master_p4 = json.load(open(os.path.join(p4_root, "master_phase4_dp_results.json"), encoding="utf-8"))

    # 1. Compare every run's summary.json against stage4a/stage4c/master_phase4_dp_results.json
    summary_checks: List[Tuple[str, str, dict]] = []
    for tag in ("dp_static_10m", "dp_dyn_tau0", "dp_dyn_tau1", "dp_dyn_tau2", "dp_dyn_tau3", "dp_dyn_tau4"):
        summary_checks.append((f"stage4a/{tag}", os.path.join(p4_root, "stage4a", tag, "summary.json"), s4a["runs"][tag]))
    for tag in ("dp_static_50m", "supernova_dp_50m", "supernova_dp_arm2_50m"):
        summary_checks.append((f"runs_50m/{tag}", os.path.join(p4_root, "runs_50m", tag, "summary.json"), s4c["kpis_50m_200mb"][tag]["training_summary"]))
    summary_checks.append(("runs_1b/supernova_dp_50m_1b", os.path.join(p4_root, "runs_1b", "supernova_dp_50m_1b", "summary.json"), s4c["kpis_50m_1b"]["supernova_dp_50m_1b"]["training_summary"]))
    for tag in ("dp_static_165m", "supernova_dp_165m"):
        summary_checks.append((f"runs_165m/{tag}", os.path.join(p4_root, "runs_165m", tag, "summary.json"), s4c["kpis_165m_250mb"][tag]["training_summary"]))
    for tag in ("supernova_dp_50m_p50", "supernova_dp_arm2_50m_p50"):
        summary_checks.append((f"s3/{tag}", os.path.join(p4_root, "s3", tag, "summary.json"), s4c["s3_50m_p50"][tag]))

    summary_errs: Dict[str, List[str]] = {}
    for label, sp, target in summary_checks:
        if not os.path.exists(sp):
            summary_errs[label] = [f"missing file {sp}"]
            continue
        src = json.load(open(sp, encoding="utf-8"))
        errs = _compare_dicts(src, target, tol=1e-6)
        if errs:
            summary_errs[label] = errs

    # Compare master_phase4_dp_results against stage4a/4c directly
    master_sync_errs = (
        _compare_dicts(s4a, master_p4["stage4a_pareto_10m"], tol=1e-6, prefix="s4a.")
        + _compare_dicts(s4c, master_p4["stage4c_results"], tol=1e-6, prefix="s4c.")
    )

    # 2. Independently recount thermal_log_phase4_dp.jsonl
    t_path = os.path.join(_REPO, "results", "supernova", "thermal_log_phase4_dp.jsonl")
    t_samples = 0
    max_g0, max_g1 = 0.0, 0.0
    max_p0, max_p1 = 0.0, 0.0
    throttles = pauses = aborts = 0
    with open(t_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t_samples += 1
            act = r.get("action", "")
            if act == "THROTTLE":
                throttles += 1
            elif act == "PAUSE":
                pauses += 1
            elif act in ("ABORT", "EMERGENCY_ABORT"):
                aborts += 1
            for g in r.get("gpus", []):
                idx = int(g.get("index", 0))
                tc = float(g.get("temp_c", 0.0))
                pw = float(g.get("power_w", 0.0))
                if idx == 0:
                    max_g0 = max(max_g0, tc); max_p0 = max(max_p0, pw)
                elif idx == 1:
                    max_g1 = max(max_g1, tc); max_p1 = max(max_p1, pw)

    recounted_thermal = {
        "samples": t_samples,
        "max_temp_gpu0_c": round(max_g0, 1),
        "max_temp_gpu1_c": round(max_g1, 1),
        "max_power_gpu0_w": round(max_p0, 1),
        "max_power_gpu1_w": round(max_p1, 1),
        "throttle_events": throttles,
        "pause_events": pauses,
        "abort_events": aborts,
        "strict_under_90c": max(max_g0, max_g1) < 90.0 and aborts == 0,
    }
    therm_errs = _compare_dicts(recounted_thermal, master_p4["thermal_phase4"], tol=1e-6, prefix="thermal.")

    # 3. Verify all 4 master JSONs and all 22 PNG figures (> 10 KB)
    master_files = [
        "results/supernova/master_results.json",
        "results/supernova/master_results_abc.json",
        "results/supernova/zero_tail/master_zero_tail_results.json",
        "results/supernova/phase4_dp/master_phase4_dp_results.json",
    ]
    missing_masters = [p for p in master_files if not os.path.exists(os.path.join(_REPO, p))]
    fig_dirs = {
        "figures": 7,
        "figures_abc": 6,
        "figures_zero_tail": 4,
        "figures_phase4_dp": 5,
    }
    fig_status = {}
    fig_ok = True
    total_figs = 0
    for d, expected_n in fig_dirs.items():
        full_d = os.path.join(_REPO, "results", "supernova", d)
        pngs = sorted(glob.glob(os.path.join(full_d, "*.png")))
        small = [os.path.basename(p) for p in pngs if os.path.getsize(p) <= 10 * 1024]
        ok_d = (len(pngs) == expected_n) and (len(small) == 0)
        if not ok_d:
            fig_ok = False
        total_figs += len(pngs)
        fig_status[d] = {"count": len(pngs), "expected": expected_n, "undersized_le_10kb": small, "pass": ok_d}

    ok = (
        not summary_errs
        and not master_sync_errs
        and not therm_errs
        and recounted_thermal["strict_under_90c"]
        and not missing_masters
        and fig_ok
    )
    out = {
        "pass": ok,
        "summaries_checked": len(summary_checks),
        "summary_errors": summary_errs,
        "master_sync_errors": master_sync_errs,
        "recounted_thermal": recounted_thermal,
        "thermal_errors": therm_errs,
        "missing_master_jsons": missing_masters,
        "figures_total": total_figs,
        "figures_status": fig_status,
    }
    print(
        f"[CHECK 3] Cross-File Consistency: {'PASS' if ok else 'FAIL'} | "
        f"summaries={len(summary_checks)} errs={len(summary_errs)} | master_errs={len(master_sync_errs)} | "
        f"thermal={t_samples} samples max={max_g0}/{max_g1}C errs={len(therm_errs)} | figs={total_figs}/22"
    )
    if summary_errs:
        print("  summary_errors:", summary_errs)
    if master_sync_errs:
        print("  master_sync_errors:", master_sync_errs)
    if therm_errs:
        print("  thermal_errors:", therm_errs)
    return ok, out


def _check_zero_leakage_and_portability() -> Tuple[bool, dict]:
    # 1. Corpus manifest
    cm_path = os.path.join(_REPO, "results", "supernova", "corpus_manifest.json")
    cm = json.load(open(cm_path, encoding="utf-8"))
    cm_ok = cm.get("overlap_check") == "ZERO_OVERLAP_VERIFIED"

    # 2. S1 rollout train hops strictly in {1, 2}
    s1_path = os.path.join(_REPO, "data", "supernova_zero_tail", "s1_rollout", "train.jsonl")
    s1_hops = set()
    s1_n = 0
    with open(s1_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            s1_hops.add(int(r["hops"]))
            s1_n += 1
    s1_ge4 = sum(1 for h in s1_hops if h >= 4)
    s1_ok = (s1_ge4 == 0) and s1_hops.issubset({1, 2}) and s1_n > 0

    # 3. S2 analogy v2 train: zero Domain B multi-hop (hops > 1)
    s2_path = os.path.join(_REPO, "data", "supernova_zero_tail", "s2_analogy_v2", "train.jsonl")
    s2_b_multihop = 0
    s2_n = 0
    s2_combos = set()
    with open(s2_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dom = r.get("domain", "")
            hops = int(r["hops"])
            s2_combos.add((dom, hops))
            if dom != "A" and hops > 1:
                s2_b_multihop += 1
            s2_n += 1
    s2_ok = (s2_b_multihop == 0) and s2_n > 0

    # 4. Zero hardcoded /home/<user>/ paths in skills/supernova-*/scripts/*.py and results/supernova/SUPERNOVA_*.md
    hits = []
    targets = sorted(
        glob.glob(os.path.join(_REPO, "skills", "supernova-*", "scripts", "*.py"))
        + glob.glob(os.path.join(_REPO, "results", "supernova", "SUPERNOVA_*.md"))
    )
    pat = re.compile(r"/home/[A-Za-z0-9._-]+/")
    for fp in targets:
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f, 1):
                if pat.search(line):
                    hits.append(f"{os.path.relpath(fp, _REPO)}:{idx}")
    port_ok = (len(hits) == 0)

    ok = cm_ok and s1_ok and s2_ok and port_ok
    out = {
        "pass": ok,
        "corpus_manifest_overlap_check": cm.get("overlap_check"),
        "corpus_actual_total_mb": cm.get("actual_total_mb"),
        "s1_train_count": s1_n,
        "s1_train_hops": sorted(s1_hops),
        "s1_p_train_ge_4": 0.0 if s1_ge4 == 0 else None,
        "s2_train_count": s2_n,
        "s2_train_domain_hops": [list(x) for x in sorted(s2_combos)],
        "s2_domain_b_multihop_count": s2_b_multihop,
        "files_scanned_for_home_paths": len(targets),
        "home_path_hits": hits,
    }
    print(
        f"[CHECK 4] Zero-Leakage & Portability: {'PASS' if ok else 'FAIL'} | "
        f"overlap={cm.get('overlap_check')} | s1_hops={sorted(s1_hops)} | "
        f"s2_b_multihop={s2_b_multihop} | home_hits={len(hits)}/{len(targets)} files"
    )
    if hits:
        print("  home_path_hits:", hits[:20])
    return ok, out


def main() -> None:
    t0 = time.monotonic()
    ok1, env_info = _collect_env_and_hw()
    ok2, det_info = _check_determinism()
    ok3, cons_info = _check_cross_file_consistency()
    ok4, hyg_info = _check_zero_leakage_and_portability()
    overall = ok1 and ok2 and ok3 and ok4

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "overall_pass": overall,
        "check1_environment": env_info,
        "check2_seeded_gpu_determinism": det_info,
        "check3_cross_file_consistency": cons_info,
        "check4_zero_leakage_and_portability": hyg_info,
    }
    out_path = os.path.join(_REPO, "results", "supernova", "phase4_dp", "reproducibility_audit.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[{'PASS' if overall else 'FAIL'}] Saved {os.path.relpath(out_path, _REPO)} in {report['elapsed_sec']}s")
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
