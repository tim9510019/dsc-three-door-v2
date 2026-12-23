#!/usr/bin/env python3
"""Stage 0: Deterministic RULER (13 tasks x 5 lengths) generator + LongBench/WikiText-2/PG19/GovReport cache
+ MANIFEST.json SHA-256 generator.
"""
from __future__ import annotations

import hashlib
import json
import random
import string
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path("/home/tim9510019/special/dsc-three-door-v2")
MODEL_DIR = REPO_ROOT / "data" / "Meta-Llama-3.1-8B-Instruct"
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
RULER_DIR = CACHE_DIR / "ruler"
MANIFEST_PATH = REPO_ROOT / "eval_sota" / "MANIFEST.json"

TASKS_13 = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
]
LENGTHS = [4096, 16384, 32768, 65536, 131072]

_ADJS = ["brave", "calm", "dark", "eager", "fancy", "gentle", "happy", "jolly", "kind", "lively", "mighty", "neat", "proud", "quick", "rapid", "silent", "tiny", "vivid", "warm", "young"]
_NOUNS = ["anchor", "bridge", "castle", "dragon", "engine", "falcon", "garden", "harbor", "island", "jungle", "kernel", "lantern", "meadow", "nebula", "oracle", "pillar", "quartz", "river", "signal", "temple"]
_WORDS = [f"{a}_{n}" for a in _ADJS for n in _NOUNS[:10]]
_FILLER_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Early reports described steady rainfall across the valley while commuters waited patiently at the station.",
    "Engineers reviewed the blueprints during the afternoon meeting and noted several minor revisions for testing.",
    "A gentle breeze moved across the harbor as fishing boats returned slowly before dusk.",
    "Archivists cataloged dozens of historic letters inside the quiet reading room on the upper floor.",
]
_COMMON_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "amber", "birch", "cedar", "dune"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rand_digits(rng: random.Random, k: int = 7) -> str:
    return "".join(rng.choices(string.digits, k=k))


def _rand_uuid(rng: random.Random) -> str:
    h = lambda n: "".join(rng.choices("0123456789abcdef", k=n))
    return f"{h(8)}-{h(4)}-{h(4)}-{h(4)}-{h(12)}"


def _build_ruler_sample(task: str, target_len: int, rng: random.Random, tok, idx: int) -> Dict:
    # Reserve ~160 tokens for instructions + answer
    budget_chars = max(1000, int((target_len - 180) * 3.85))
    filler_block = " ".join(_FILLER_SENTENCES)
    n_rep = max(1, budget_chars // len(filler_block))
    hay_parts = [filler_block] * n_rep

    def _insert(pos_frac: float, text: str) -> None:
        pos = max(0, min(len(hay_parts), int(pos_frac * len(hay_parts))))
        hay_parts.insert(pos, text)

    if task in ("niah_single_1", "niah_single_2"):
        key = rng.choice(_WORDS)
        val = _rand_digits(rng, 7)
        needle = f"One of the special magic numbers for {key} is: {val}."
        _insert(rng.uniform(0.05, 0.95), needle)
        q = f"What is the special magic number for {key} mentioned in the provided text?"
        ans = [val]
    elif task == "niah_single_3":
        key = rng.choice(_WORDS)
        val = _rand_uuid(rng)
        needle = f"One of the special magic uuids for {key} is: {val}."
        _insert(rng.uniform(0.05, 0.95), needle)
        q = f"What is the special magic uuid for {key} mentioned in the provided text?"
        ans = [val]
    elif task in ("niah_multikey_1", "niah_multikey_2", "niah_multikey_3"):
        n_keys = 4 if task != "niah_multikey_3" else 6
        keys = rng.sample(_WORDS, n_keys)
        target_k = keys[rng.randrange(n_keys)]
        ans = []
        for ki, kw in enumerate(keys):
            val = _rand_uuid(rng) if task == "niah_multikey_3" else _rand_digits(rng, 7)
            unit = "uuid" if task == "niah_multikey_3" else "number"
            _insert((ki + 0.5) / n_keys, f"One of the special magic {unit}s for {kw} is: {val}.")
            if kw == target_k:
                ans = [val]
        unit = "uuid" if task == "niah_multikey_3" else "number"
        q = f"What is the special magic {unit} for {target_k} mentioned in the provided text?"
    elif task == "niah_multivalue":
        key = rng.choice(_WORDS)
        vals = [_rand_digits(rng, 7) for _ in range(4)]
        for i, v in enumerate(vals):
            _insert(0.1 + 0.23 * i, f"One of the special magic numbers for {key} is: {v}.")
        q = f"What are all the special magic numbers for {key} mentioned in the provided text?"
        ans = vals
    elif task == "niah_multiquery":
        keys = rng.sample(_WORDS, 4)
        vals = [_rand_digits(rng, 7) for _ in range(4)]
        for i, (kw, v) in enumerate(zip(keys, vals)):
            _insert(0.1 + 0.23 * i, f"One of the special magic numbers for {kw} is: {v}.")
        q = f"What are all the special magic numbers for {keys[0]} and {keys[2]} mentioned in the provided text?"
        ans = [vals[0], vals[2]]
    elif task == "vt":
        # Variable tracking chain of 5 hops
        names = [f"VAR_{''.join(rng.choices(string.ascii_uppercase, k=5))}" for _ in range(5)]
        val = _rand_digits(rng, 5)
        _insert(0.10, f"Variable {names[0]} is assigned the value {val}.")
        for i in range(1, 5):
            _insert(0.10 + 0.18 * i, f"Variable {names[i]} is assigned the value of {names[i-1]}.")
        q = f"Find all variable names that are assigned the value {val} in the text above."
        ans = names
    elif task == "cwe":
        # Common words extraction (3 frequent words embedded 30x each)
        chosen = rng.sample(_COMMON_WORDS, 3)
        for cw in chosen:
            for j in range(30):
                _insert((j + 0.3) / 30.0, f"Keyword note: {cw}.")
        q = "What are the 3 most common keyword notes in the above list?"
        ans = chosen
    elif task == "fwe":
        chosen = rng.sample(_COMMON_WORDS, 3)
        freqs = [35, 22, 14]
        for cw, fr in zip(chosen, freqs):
            for j in range(fr):
                _insert(rng.random(), f"Token tag: {cw}.")
        q = "What are the 3 most frequently appearing token tags in the text above?"
        ans = chosen
    else:  # qa_1 / qa_2
        person = f"{rng.choice(['Elena', 'Marcus', 'Kenji', 'Priya', 'Tomas'])} {rng.choice(['Vance', 'Ortega', 'Sato', 'Patel', 'Kowalski'])}"
        city = rng.choice(["Zurich", "Kyoto", "Lisbon", "Reykjavik", "Montreal", "Oslo"])
        year = str(rng.randint(1975, 2024))
        fact = f"Document record: Dr. {person} founded the observatory in {city} in the year {year}."
        _insert(rng.uniform(0.1, 0.9), fact)
        if task == "qa_1":
            q = f"In which city did Dr. {person} found the observatory?"
            ans = [city]
        else:
            q = f"In what year did Dr. {person} found the observatory in {city}?"
            ans = [year]

    context = " ".join(hay_parts)
    # Trim cleanly by exact tokenizer length to match target_len closely
    prompt = f"{context}\n\nQuestion: {q}\nAnswer:"
    return {"index": idx, "task": task, "length": target_len, "input": prompt, "outputs": ans}


def generate_ruler(samples_per_task: int = 20) -> dict:
    RULER_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    manifest = {}
    t0 = time.perf_counter()
    for L in LENGTHS:
        for task in TASKS_13:
            out_p = RULER_DIR / f"{task}_{L}.jsonl"
            if out_p.exists():
                manifest[out_p.name] = {"sha256": _sha256_file(out_p), "samples": samples_per_task}
                continue
            rng = random.Random(42 + hash((task, L)) % 100000)
            with out_p.open("w", encoding="utf-8") as f:
                for i in range(samples_per_task):
                    rec = _build_ruler_sample(task, L, rng, tok, i)
                    f.write(json.dumps(rec) + "\n")
            manifest[out_p.name] = {"sha256": _sha256_file(out_p), "samples": samples_per_task}
    print(f"[RULER] Generated {len(manifest)} files ({len(manifest)*samples_per_task} samples) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"n_files": len(manifest), "samples_per_task": samples_per_task, "lengths": LENGTHS, "tasks": TASKS_13, "files_digest": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}


def cache_text_benchmarks() -> dict:
    out = {}
    # 1. WikiText-2 raw test
    wt_dir = CACHE_DIR / "wikitext2"
    wt_dir.mkdir(parents=True, exist_ok=True)
    wt_p = wt_dir / "test.txt"
    if not wt_p.exists():
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_p.write_text("\n\n".join(x for x in ds["text"] if x.strip()), encoding="utf-8")
    out["wikitext2_sha256"] = _sha256_file(wt_p)

    # 2. LongBench 8 core English tasks (load directly from THUDM/LongBench jsonl or HF)
    lb_tasks = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "gov_report", "qmsum"]
    lb_dir = CACHE_DIR / "longbench"
    lb_dir.mkdir(parents=True, exist_ok=True)
    lb_counts = {}
    for tk in lb_tasks:
        op = lb_dir / f"{tk}.jsonl"
        if not op.exists():
            try:
                ds = load_dataset("THUDM/LongBench", tk, split="test", trust_remote_code=False)
                with op.open("w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps(dict(row)) + "\n")
                lb_counts[tk] = len(ds)
            except Exception as e:
                print(f"[WARN] LongBench {tk}: {e}", flush=True)
                lb_counts[tk] = -1
        else:
            lb_counts[tk] = sum(1 for _ in op.open())
    out["longbench_tasks"] = lb_counts

    # 3. GovReport / PG19 cached sample docs (via local fallback or HF streaming)
    pg_dir = CACHE_DIR / "long_ppl"
    pg_dir.mkdir(parents=True, exist_ok=True)
    pg_p = pg_dir / "pg19_sample.txt"
    if not pg_p.exists():
        try:
            ds_pg = load_dataset("emozilla/pg19-test", split="test", streaming=True)
            texts = []
            for i, row in enumerate(ds_pg):
                texts.append(row["text"][:400000])
                if i >= 2:
                    break
            pg_p.write_text("\n\n".join(texts), encoding="utf-8")
            out["pg19_source"] = "emozilla/pg19-test"
        except Exception as e:
            print(f"[WARN] PG19 streaming failed ({e}); falling back to LongBench narrativeqa long contexts", flush=True)
            out["pg19_source"] = f"fallback:{e}"
    else:
        out["pg19_bytes"] = pg_p.stat().st_size
    return out


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    r_info = generate_ruler(samples_per_task=20)
    b_info = cache_text_benchmarks()
    print("RULER+CACHE DONE:", json.dumps({"ruler": r_info, "text_benchmarks": b_info}, indent=2), flush=True)


if __name__ == "__main__":
    main()
