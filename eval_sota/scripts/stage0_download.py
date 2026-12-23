#!/usr/bin/env python3
"""Background Stage 0 downloader:
1. NousResearch/Meta-Llama-3.1-8B-Instruct -> data/Meta-Llama-3.1-8B-Instruct
2. yubo2333/MMLongBench-Doc (all 135 PDFs) -> data/mmlongbench_doc/documents
3. lmms-lab/Video-MME subtitle.zip + all 300 Long MP4s across chunked zips (deletes temp zip after extract)
4. THUDM/LongBench 8 core English tasks + wikitext-2-raw-v1 + pg19 test + gov_report test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = Path("/home/tim9510019/special/dsc-three-door-v2")
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"


def download_llama31() -> dict:
    dst = DATA_DIR / "Meta-Llama-3.1-8B-Instruct"
    dst.mkdir(parents=True, exist_ok=True)
    if list(dst.glob("*.safetensors")) and (dst / "config.json").exists():
        print(f"[Llama31] Already downloaded at {dst}", flush=True)
    else:
        print(f"[Llama31] Downloading NousResearch/Meta-Llama-3.1-8B-Instruct -> {dst} ...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            "NousResearch/Meta-Llama-3.1-8B-Instruct",
            local_dir=str(dst),
            ignore_patterns=["original/*", "*.bin", "*.pth", "*.pt"],
        )
        print(f"[Llama31] Done in {time.perf_counter()-t0:.1f}s", flush=True)
    shards = sorted(dst.glob("*.safetensors"))
    return {"path": str(dst), "n_safetensors": len(shards), "total_gb": round(sum(p.stat().st_size for p in shards) / 1024**3, 2)}


def download_mmlongbench_full() -> dict:
    dst = DATA_DIR / "mmlongbench_doc"
    docs_dir = dst / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    pq = dst / "data" / "train-00000-of-00001.parquet"
    if not pq.exists():
        hf_hub_download("yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=str(dst))
    df = pd.read_parquet(pq)
    needed = sorted(df["doc_id"].unique().tolist())
    existing = {p.name for p in docs_dir.glob("*.pdf")}
    missing = [d for d in needed if d not in existing]
    print(f"[MMLongBench] Needed={len(needed)}, existing={len(existing)}, missing={len(missing)}", flush=True)
    if missing:
        t0 = time.perf_counter()
        snapshot_download(
            "yubo2333/MMLongBench-Doc",
            repo_type="dataset",
            local_dir=str(dst),
            allow_patterns=["documents/*.pdf", "documents/*.PDF"],
        )
        print(f"[MMLongBench] Downloaded full docs in {time.perf_counter()-t0:.1f}s", flush=True)
    final_pdfs = sorted(docs_dir.glob("*.pdf"))
    still_missing = [d for d in needed if d not in {p.name for p in final_pdfs}]
    return {"n_rows": len(df), "n_needed": len(needed), "n_present": len(final_pdfs), "missing": still_missing[:10]}


def download_videomme_long() -> dict:
    dst = DATA_DIR / "videomme"
    vid_dir = dst / "videos"
    sub_dir = dst / "subtitle"
    vid_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 1. Subtitles
    sub_zip = dst / "subtitle.zip"
    if not list(sub_dir.glob("**/*.srt")):
        print("[VideoMME] Downloading subtitle.zip ...", flush=True)
        hf_hub_download("lmms-lab/Video-MME", "subtitle.zip", repo_type="dataset", local_dir=str(dst))
        with zipfile.ZipFile(sub_zip) as zf:
            zf.extractall(str(sub_dir))
        print(f"[VideoMME] Subtitles extracted: {len(list(sub_dir.glob('**/*.srt')))} srt files", flush=True)

    # 2. Check which Long videoIDs we need
    pq = dst / "videomme" / "test-00000-of-00001.parquet"
    df = pd.read_parquet(pq)
    long_ids = set(df[df["duration"] == "long"]["videoID"].astype(str).tolist())
    assert len(long_ids) == 300, f"Expected 300 long videos, got {len(long_ids)}"

    def _have_long() -> set[str]:
        found = set()
        for p in vid_dir.glob("**/*.mp4"):
            if p.stem in long_ids:
                found.add(p.stem)
        return found

    have = _have_long()
    print(f"[VideoMME] Long videos already present: {len(have)}/300", flush=True)

    # Also extract any Long videos from already-present chunks 19 and 20!
    for existing_chunk in (19, 20):
        cz = dst / f"videos_chunked_{existing_chunk:02d}.zip"
        if cz.exists():
            with zipfile.ZipFile(cz) as zf:
                extracted = 0
                for name in zf.namelist():
                    stem = Path(name).stem
                    if name.endswith(".mp4") and stem in long_ids and stem not in have:
                        zf.extract(name, str(vid_dir))
                        have.add(stem)
                        extracted += 1
                if extracted:
                    print(f"[VideoMME] Extracted {extracted} long videos from local chunk {existing_chunk:02d} (have {len(have)}/300)", flush=True)

    # Download chunks 18 down to 01 (Video-MME puts long videos heavily in higher-numbered chunks!)
    # Check existing cache dir so we clean up both symlink & blob safely
    tmp_dir = CACHE_DIR / "videomme_tmp_zips"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for ch in range(18, 0, -1):
        if len(have) >= 300:
            break
        fname = f"videos_chunked_{ch:02d}.zip"
        print(f"[VideoMME] Downloading {fname} (have {len(have)}/300 long) ...", flush=True)
        t0 = time.perf_counter()
        try:
            zp = Path(hf_hub_download(
                "lmms-lab/Video-MME", fname, repo_type="dataset",
                local_dir=str(tmp_dir),
            ))
            with zipfile.ZipFile(zp) as zf:
                extracted = 0
                for name in zf.namelist():
                    if not name.endswith(".mp4"):
                        continue
                    stem = Path(name).stem
                    if stem in long_ids and stem not in have:
                        # Extract flat into videos/data/
                        zf.extract(name, str(vid_dir))
                        have.add(stem)
                        extracted += 1
            print(f"[VideoMME] {fname}: +{extracted} long videos ({time.perf_counter()-t0:.1f}s) -> {len(have)}/300", flush=True)
            # Clean up zip and HF blob cache inside tmp_dir to save disk
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            print(f"[VideoMME] WARN {fname}: {e}", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    have = _have_long()
    return {"long_needed": 300, "long_present": len(have), "missing_count": 300 - len(have), "n_srt": len(list(sub_dir.glob("**/*.srt")))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["llama31", "mmlongbench", "videomme_long", "all"], required=True)
    args = parser.parse_args()
    out = {}
    if args.task in ("llama31", "all"):
        out["llama31"] = download_llama31()
    if args.task in ("mmlongbench", "all"):
        out["mmlongbench"] = download_mmlongbench_full()
    if args.task in ("videomme_long", "all"):
        out["videomme_long"] = download_videomme_long()
    print("SUMMARY:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
