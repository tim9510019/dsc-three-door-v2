#!/usr/bin/env python3
"""Exp2 Stage 0: Prepare full-corpus text datasets, LongVideoBench val, and Scale-Up models.

Tasks (`--task`):
  - text_datasets  : RULER 100/task x 13 x 6 lengths (7,800 samples), LongBench 16/16 English tasks,
                     PIQA validation jsonl (from baber/piqa parquet).
  - longvideobench : Jialuo21/LongVideoBench (lvb_val.json + videos/, ~16.9 GB).
  - models_scaleup : Qwen/Qwen3-30B-A3B (~56.9 GB) + unsloth/Llama-3.3-70B-Instruct (~131.4 GB).
  - all_bg         : longvideobench + models_scaleup + manifest.
  - manifest       : Generate eval_sota/MANIFEST_EXP2.json with SHA-256 digests & repo info.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
sys.path.insert(0, str(HERE))

from generate_ruler_and_cache import TASKS_13, _build_ruler_sample  # noqa: E402

RULER_LENGTHS_6 = [4096, 8192, 16384, 32768, 65536, 131072]
LONGBENCH_EN16 = [
    "narrativeqa", "qasper", "multifieldqa_en",
    "hotpotqa", "2wikimqa", "musique",
    "gov_report", "qmsum", "multi_news",
    "trec", "triviaqa", "samsum",
    "passage_count", "passage_retrieval_en",
    "lcc", "repobench-p",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ruler_100() -> Dict[str, Any]:
    out_root = CACHE_DIR / "ruler_100"
    out_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(DATA_DIR / "Meta-Llama-3.1-8B-Instruct"))
    t0 = time.perf_counter()
    n_files = 0
    total_samples = 0
    errors = 0
    for L in RULER_LENGTHS_6:
        ldir = out_root / str(L)
        ldir.mkdir(parents=True, exist_ok=True)
        for task in TASKS_13:
            op = ldir / f"{task}_{L}.jsonl"
            if op.exists():
                cnt = sum(1 for ln in op.open("r", encoding="utf-8") if ln.strip())
                if cnt == 100:
                    n_files += 1
                    total_samples += cnt
                    continue
            rng = random.Random(42 + L * 31 + TASKS_13.index(task) * 997)
            with op.open("w", encoding="utf-8") as f:
                for i in range(100):
                    rec = _build_ruler_sample(task, L, rng, tok, i)
                    assert {"index", "task", "length", "input", "outputs"}.issubset(rec.keys())
                    f.write(json.dumps(rec) + "\n")
            n_files += 1
            total_samples += 100
        # Schema verify
        len_cnt = 0
        for task in TASKS_13:
            for ln in (ldir / f"{task}_{L}.jsonl").open("r", encoding="utf-8"):
                obj = json.loads(ln)
                if not obj.get("input") or not obj.get("outputs"):
                    errors += 1
                len_cnt += 1
        assert len_cnt == 1300, f"Length {L}: expected 1300, got {len_cnt}"
    print(f"[RULER-100] {n_files} files, {total_samples} samples, errors={errors} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {"n_files": n_files, "total_samples": total_samples, "lengths": RULER_LENGTHS_6, "schema_errors": errors}


def download_longbench_en16() -> Dict[str, Any]:
    out_dir = CACHE_DIR / "longbench_en16"
    out_dir.mkdir(parents=True, exist_ok=True)
    have = [t for t in LONGBENCH_EN16 if (out_dir / f"{t}.jsonl").exists()]
    if len(have) < 16:
        print("[LongBench-EN16] Downloading THUDM/LongBench data.zip ...", flush=True)
        zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(zpath, "r") as zf:
            names = zf.namelist()
            for tk in LONGBENCH_EN16:
                tgt = out_dir / f"{tk}.jsonl"
                if tgt.exists():
                    continue
                cand = [n for n in names if n.endswith(f"/{tk}.jsonl") or n == f"{tk}.jsonl"]
                if not cand:
                    raise FileNotFoundError(f"Missing {tk}.jsonl in THUDM/LongBench data.zip")
                with zf.open(cand[0]) as src, tgt.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    counts = {tk: sum(1 for ln in (out_dir / f"{tk}.jsonl").open("r", encoding="utf-8") if ln.strip()) for tk in LONGBENCH_EN16}
    print(f"[LongBench-EN16] 16/16 tasks ready, total={sum(counts.values())} samples", flush=True)
    return {"n_tasks": len(counts), "counts": counts, "total_samples": sum(counts.values())}


def download_piqa_parquet() -> Dict[str, Any]:
    out_dir = CACHE_DIR / "piqa"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = out_dir / "piqa_val.jsonl"
    if not jsonl_p.exists():
        pq_p = hf_hub_download("baber/piqa", "piqa_validation.parquet", repo_type="dataset", local_dir=str(out_dir))
        df = pd.read_parquet(pq_p)
        with jsonl_p.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(df.to_dict(orient="records")):
                f.write(json.dumps({
                    "id": idx,
                    "goal": str(r["goal"]),
                    "sol1": str(r["sol1"]),
                    "sol2": str(r["sol2"]),
                    "label": int(r["label"]),
                }) + "\n")
    rows = [json.loads(ln) for ln in jsonl_p.open("r", encoding="utf-8") if ln.strip()]
    assert len(rows) > 1000 and {"goal", "sol1", "sol2", "label"}.issubset(rows[0].keys())
    print(f"[PIQA] Ready: {len(rows)} validation items -> {jsonl_p}", flush=True)
    return {"count": len(rows), "path": str(jsonl_p), "sha256": _sha256_file(jsonl_p)}


def download_longvideobench() -> Dict[str, Any]:
    out_dir = CACHE_DIR / "longvideobench"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[LongVideoBench] Downloading Jialuo21/LongVideoBench (lvb_val.json + videos/) ...", flush=True)
    t0 = time.perf_counter()
    snapshot_download(
        "Jialuo21/LongVideoBench",
        repo_type="dataset",
        local_dir=str(out_dir),
        max_workers=8,
    )
    meta_p = out_dir / "lvb_val.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else []
    n_mp4 = len(list((out_dir / "videos").rglob("*.mp4"))) if (out_dir / "videos").exists() else 0
    print(f"[LongVideoBench] Done in {time.perf_counter()-t0:.1f}s: qas={len(meta)}, mp4s={n_mp4}", flush=True)
    return {"source": "Jialuo21/LongVideoBench", "n_qas": len(meta), "n_mp4": n_mp4}


def download_models_scaleup() -> Dict[str, Any]:
    res = {}
    for repo, local_name in [
        ("Qwen/Qwen3-30B-A3B", "Qwen3-30B-A3B"),
        ("unsloth/Llama-3.3-70B-Instruct", "Llama-3.3-70B-Instruct"),
    ]:
        dst = DATA_DIR / local_name
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[Model] Downloading {repo} -> {dst} ...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            repo,
            local_dir=str(dst),
            ignore_patterns=["original/*", "*.bin", "*.pth", "*.pt", "*.gguf"],
            max_workers=8,
        )
        shards = sorted(dst.glob("*.safetensors"))
        gb = round(sum(p.stat().st_size for p in shards) / 1024**3, 2)
        print(f"[Model] {local_name} done in {time.perf_counter()-t0:.1f}s: {len(shards)} shards, {gb} GB", flush=True)
        res[local_name] = {"repo": repo, "path": str(dst), "n_safetensors": len(shards), "total_gb": gb}
    return res


def write_manifest() -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exp": "Exp2 (v5.0_Exp2_Complete)",
        "hardware": {
            "gpus": "2x NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, SM 12.0)",
            "cpu": "AMD Ryzen Threadripper 9970X 32C/64T (AVX-512 VNNI)",
            "host_ram": "251 GiB DDR5",
        },
        "models": {},
        "datasets": {},
    }
    for nm in ["Meta-Llama-3.1-8B-Instruct", "Qwen3-VL-8B-Instruct", "Llama-V-JEPA-LM-Qwen3-8B", "Qwen3-30B-A3B", "Llama-3.3-70B-Instruct"]:
        p = DATA_DIR / nm
        if p.exists():
            sh = sorted(p.glob("*.safetensors"))
            m["models"][nm] = {"path": str(p), "n_safetensors": len(sh), "total_gb": round(sum(x.stat().st_size for x in sh) / 1024**3, 2)}
    rdir = CACHE_DIR / "ruler_100"
    if rdir.exists():
        m["datasets"]["ruler_100"] = {"lengths": RULER_LENGTHS_6, "n_files": len(list(rdir.rglob("*.jsonl")))}
    lbdir = CACHE_DIR / "longbench_en16"
    if lbdir.exists():
        m["datasets"]["longbench_en16"] = {p.stem: _sha256_file(p) for p in sorted(lbdir.glob("*.jsonl"))}
    piqa_p = CACHE_DIR / "piqa" / "piqa_val.jsonl"
    if piqa_p.exists():
        m["datasets"]["piqa_val_sha256"] = _sha256_file(piqa_p)
    lvb_p = CACHE_DIR / "longvideobench" / "lvb_val.json"
    if lvb_p.exists():
        vdir = CACHE_DIR / "longvideobench" / "videos"
        m["datasets"]["longvideobench"] = {
            "lvb_val_sha256": _sha256_file(lvb_p),
            "n_mp4": len(list(vdir.rglob("*.mp4"))) if vdir.exists() else 0,
        }
    out_p = REPO_ROOT / "eval_sota" / "MANIFEST_EXP2.json"
    out_p.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[Manifest] Wrote {out_p}", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["text_datasets", "longvideobench", "models_scaleup", "all_bg", "manifest"], required=True)
    args = ap.parse_args()
    if args.task == "text_datasets":
        r1 = build_ruler_100()
        r2 = download_longbench_en16()
        r3 = download_piqa_parquet()
        write_manifest()
        print("TEXT DATASETS DONE:", json.dumps({"ruler_100": r1, "longbench_en16": {"n_tasks": r2["n_tasks"], "total": r2["total_samples"]}, "piqa": r3["count"]}, indent=2), flush=True)
    elif args.task == "longvideobench":
        download_longvideobench()
        write_manifest()
    elif args.task == "models_scaleup":
        download_models_scaleup()
        write_manifest()
    elif args.task == "all_bg":
        download_longvideobench()
        download_models_scaleup()
        write_manifest()
    elif args.task == "manifest":
        write_manifest()


if __name__ == "__main__":
    main()
