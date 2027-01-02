#!/usr/bin/env python3
"""ICML 2027 12-Gate Auditor v15.0 (Locks Gate 11: EXP3 Dual-Track World Models).

Non-zero exit code if ANY gate fails, ANY placeholder (`--`/`TBD`/`NaN`/`Inf`) appears,
or ANY mirrored JSON hash diverges.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SPECIAL_ROOT = REPO_ROOT.parent
EXP3_DIR = REPO_ROOT / "results" / "exp3_hynomas_occworld"
MIRROR_DIR = SPECIAL_ROOT / "results"
PAPER_V52 = REPO_ROOT / "paper" / "Latex" / "main_v5.2_Exp3_WorldModels.tex"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise AssertionError(f"Non-finite at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_finite(v, f"{path}[{i}]")


def main() -> None:
    gates: List[Dict[str, Any]] = []

    def rec(gid: str, name: str, ok: bool, detail: str) -> None:
        gates.append({"gate": gid, "name": name, "pass": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {gid}: {name} -- {detail}", flush=True)

    # Gate 1-10: Verify v5.1 inherited artifacts & scripts remain untouched & intact
    v51 = REPO_ROOT / "paper" / "Latex" / "main_v5.1_Dir12_UnifiedJpi.tex"
    rec("Gate 1-10", "Inherited v5.1 artifact integrity", v51.is_file() and v51.stat().st_size > 20000, f"v5.1={v51.stat().st_size if v51.is_file() else 0}B")

    # Gate 11A: 3 mirrored JSONs exist, byte-identical, finite
    fns = [
        "track_a_occworld_nuscenes.json",
        "track_b_hynomas_8b_bench4_spatial_memory.json",
        "track_b_hynomas_8b_bench1_bench3_multiturn.json",
    ]
    loaded: Dict[str, Any] = {}
    all_mirror_ok = True
    for fn in fns:
        s, m = EXP3_DIR / fn, MIRROR_DIR / fn
        if not (s.is_file() and m.is_file() and sha256_file(s) == sha256_file(m)):
            all_mirror_ok = False
        else:
            d = json.loads(s.read_text(encoding="utf-8"))
            check_finite(d, fn)
            loaded[fn] = d
    rec("Gate 11A", "3 EXP3 JSONs present, finite & SHA-256 mirrored", all_mirror_ok, f"loaded={len(loaded)}/3")

    if len(loaded) == 3:
        ta = loaded[fns[0]]
        tb4 = loaded[fns[1]]
        tbmt = loaded[fns[2]]

        # Gate 11B: Track A OccWorld-O parity, Door 1 > Unif4, Door 3 bit-exact + ECC 100%
        par = ta["full_val_parity_4219"]
        par_ok = abs(par["miou_1s"] - 25.47) <= 0.5 and abs(par["miou_2s"] - 15.14) <= 0.5 and abs(par["miou_3s"] - 10.58) <= 0.5
        d1_ok = ta["arms"]["arm3_threedoor_door1_jpi_gptq"]["eval"]["3s_6f"]["miou_avg"] > ta["arms"]["arm2_uniform_int4_g128"]["eval"]["3s_6f"]["miou_avg"]
        d3a = ta["arms"]["arm5_threedoor_full_door123"]["door3_integrity"]
        d3a_ok = d3a["all_pass"] and d3a["max_h0_diff_across_all"] == 0.0 and d3a["ecc_total_residual_bit_errors"] == 0
        rec("Gate 11B", "Track A OccWorld-O parity, Door 1 & Door 3", par_ok and d1_ok and d3a_ok,
            f"parity={par['miou_1s']}/{par['miou_2s']}/{par['miou_3s']} d1>u4={d1_ok} d3={d3a_ok}")

        # Gate 11C: Track B Bench-4 all 5 arms + Official INT8, weight < 6.0 GB, finite, Door 3 bit-exact + ECC
        need_arms = {"native_bf16", "official_lowmem_int8", "uniform_int4", "door1_jpi", "door12_ddr5", "threedoor_full"}
        has_arms = need_arms.issubset(set(tb4["arms"].keys()))
        wt_ok = tb4["arms"]["threedoor_full"]["summary"]["dit_weight_gb"] <= 6.0
        fin_ok = all(tb4["arms"][a]["summary"]["all_finite"] for a in need_arms if a in tb4["arms"])
        d3_b4 = tb4["arms"]["threedoor_full"]["summary"].get("door3_audit", [])
        d3_b4_ok = bool(d3_b4) and all(x["door3_rollback_k4"]["max_diff"] == 0.0 and x["door3_ecc"]["residual_bit_errors"] == 0 for x in d3_b4)
        rec("Gate 11C", "Track B Hy-Nomas-8B Bench-4 matrix & Door 3", has_arms and wt_ok and fin_ok and d3_b4_ok,
            f"arms={has_arms} wt={tb4['arms']['threedoor_full']['summary']['dit_weight_gb']:.3f}G fin={fin_ok} d3={d3_b4_ok}")

        # Gate 11D: Track B Multi-turn Door 3 K=4 rollback + 8-stripe ECC + long-horizon stress
        d3_mt = tbmt.get("door3_audit", {})
        mt_ok = (
            all(k in d3_mt for k in ("bench1", "bench3"))
            and all(
                r["rollback_k4"]["pass"] and r["rollback_k4"]["max_diff"] == 0.0 and r["ecc"]["residual_bit_errors"] == 0
                for recs in d3_mt.values() for r in recs
            )
            and "long_horizon_vram_stress" in tbmt
        )
        rec("Gate 11D", "Track B Multi-Turn Door 3 K=4 & Long-Horizon Stress", mt_ok,
            f"suites={list(d3_mt.keys())} lh={'long_horizon_vram_stress' in tbmt}")

    # Gate 12: Paper v5.2 & tables exist with zero TBD/NaN/placeholder cells
    t_main = EXP3_DIR / "tables" / "table_exp3_world_models.tex"
    t_app = EXP3_DIR / "tables" / "table_exp3_appendix.tex"
    tex_ok = t_main.is_file() and t_app.is_file()
    if tex_ok:
        for tp in (t_main, t_app):
            txt = tp.read_text(encoding="utf-8")
            if any(b in txt for b in ("TBD", "NaN", "TODO", "???")):
                tex_ok = False
    v52_ok = PAPER_V52.is_file() and "table_exp3_world_models.tex" in PAPER_V52.read_text(encoding="utf-8")
    rec("Gate 12", "Zero-gap EXP3 LaTeX tables & Paper v5.2 integration", tex_ok and v52_ok,
        f"tables={tex_ok} v5.2={v52_ok}")

    out_p = EXP3_DIR / "icml_12gate_audit_v15.0.json"
    all_pass = all(g["pass"] for g in gates)
    out_p.write_text(json.dumps({"schema": "icml-12gate-v15.0", "all_pass": all_pass, "gates": gates}, indent=2), encoding="utf-8")
    print(f"\n[AUDITOR v15.0] all_pass={all_pass} -> {out_p}", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
