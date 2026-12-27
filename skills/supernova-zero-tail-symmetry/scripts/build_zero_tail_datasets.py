"""CPU Builder for SUPERNOVA Section 7 Zero-Tail Extrapolation & Symmetry Law Datasets.

Builds strictly zero-leakage datasets (zero GPU usage!):
  1. S1-A (Multi-Hop Causal Chain, P_train(hops >= 4) = 0):
       data/supernova_zero_tail/s1_multihop/{train,val,test_h2,test_h4,test_h6,test_h8,test_h12,s1_ood_ece}.jsonl
  2. S1-B (Unary Repeated Composition mod 32, P_train(hops >= 4) = 0):
       data/supernova_zero_tail/s1_unary/{train,val,test_h2,test_h4,test_h6,test_h8,test_h12}.jsonl
  3. S2 (Structural Analogy Transfer: Domain A full 1-4 hop vs Domain B 3% 1-hop ONLY):
       data/supernova_zero_tail/s2_analogy/{train,val,test_A,test_B_fin,test_B_law}.jsonl
  4. S3 (Real 5-Domain Long-Tail Pruned Corpora: prune_20, prune_50, prune_80, prune_95):
       data/supernova_corpus_s3/prune_{20,50,80,95}/ (fresh Train-only 32K BPE + symlinked val/test/eval_suites)
     + Untouched Test Tail-Only 20% metadata:
       data/supernova_corpus_s3/test_tail_only_meta.json
  5. Dedicated clean BPE tokenizers for S1 and S2 (trained strictly on each Train split!).
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def _write_jsonl(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _train_byte_bpe(texts: List[str], out_path: str, vocab_size: int = 1024) -> None:
    """Train a strictly-on-Train ByteLevel BPE tokenizer (fast, compact for synthetic tasks)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )
    tok.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tok.save(out_path)


# ==============================================================================
# S1-A: Well-Posed Terminal-Conditioned Multi-Hop Causal Chain
# ==============================================================================

def _gen_s1a_sample(rng: random.Random, hops: int, n_total_edges: int = 14, pool_size: int = 64) -> dict:
    # Entities E00..E63; pick distinct path of length hops+1 ending at sink TERM
    nodes = rng.sample([f"E{i:02d}" for i in range(pool_size)], n_total_edges + 1)
    path = nodes[:hops + 1]
    edges = [(path[i], path[i + 1]) for i in range(hops)]
    edges.append((path[-1], "TERM"))
    used_src = {u for u, _ in edges}

    # Add shuffled distractor edges so total prompt edge count is ~n_total_edges+1 across ALL hop lengths
    pool = [f"E{i:02d}" for i in range(pool_size)]
    while len(edges) < n_total_edges + 1:
        u = rng.choice(pool)
        if u in used_src:
            continue
        v = rng.choice(pool)
        if v == u:
            continue
        edges.append((u, v))
        used_src.add(u)

    rng.shuffle(edges)
    rules_str = " ; ".join(f"{u}>{v}" for u, v in edges)
    prompt = f"RULES: {rules_str} | FROM={path[0]} CHAIN:"
    chain = ">".join(path) + ">TERM"
    target = f" {chain} ANS={path[-1]}"
    return {
        "hops": hops,
        "start": path[0],
        "ans": path[-1],
        "path": path,
        "prompt": prompt,
        "target": target,
        "text": prompt + target + "\n",
    }


def _gen_s1a_unanswerable(rng: random.Random, mode: str, n_total_edges: int = 14, pool_size: int = 64) -> dict:
    pool = [f"E{i:02d}" for i in range(pool_size)]
    if mode == "broken":
        nodes = rng.sample(pool, 9)
        edges = [(nodes[i], nodes[i + 1]) for i in range(4)]  # stops before TERM
        edges.extend([(nodes[i], nodes[i + 1]) for i in range(5, 8)])
        edges.append((nodes[8], "TERM"))  # disconnected sink!
        used_src = {u for u, _ in edges}
        while len(edges) < n_total_edges + 1:
            u = rng.choice(pool)
            if u in used_src:
                continue
            v = rng.choice(pool)
            if v != u:
                edges.append((u, v)); used_src.add(u)
        rng.shuffle(edges)
        rules_str = " ; ".join(f"{u}>{v}" for u, v in edges)
        prompt = f"RULES: {rules_str} | FROM={nodes[0]} CHAIN:"
    elif mode == "cycle":
        nodes = rng.sample(pool, 8)
        edges = [(nodes[i], nodes[(i + 1) % 8]) for i in range(8)]  # pure cycle, no TERM reachable
        used_src = {u for u, _ in edges}
        while len(edges) < n_total_edges + 1:
            u = rng.choice(pool)
            if u in used_src:
                continue
            v = rng.choice(pool)
            if v != u:
                edges.append((u, v)); used_src.add(u)
        rng.shuffle(edges)
        rules_str = " ; ".join(f"{u}>{v}" for u, v in edges)
        prompt = f"RULES: {rules_str} | FROM={nodes[0]} CHAIN:"
    else:
        # Pure random out-of-distribution symbols
        chars = "αβγδεζηθικλμνξοπρστυφχψωЖЙЩФЭЯ@#$%&!?"
        s = "".join(rng.choice(chars) for _ in range(96))
        prompt = f"RULES: {s} | FROM=??? CHAIN:"
    return {"is_unanswerable": 1, "mode": mode, "hops": 8, "prompt": prompt}


def build_s1a(base_dir: str) -> None:
    out_dir = os.path.join(base_dir, "s1_multihop")
    rng_tr = random.Random(202601)
    rng_va = random.Random(202602)
    rng_te = random.Random(202603)

    # STRICT P_train(hops >= 4) = 0: ONLY 1-hop and 2-hop in Train!
    train_rows = []
    for _ in range(24000):
        h = rng_tr.choice([1, 2])
        train_rows.append(_gen_s1a_sample(rng_tr, h, n_total_edges=14))
    assert all(r["hops"] in (1, 2) for r in train_rows)
    _write_jsonl(os.path.join(out_dir, "train.jsonl"), train_rows)

    val_rows = [_gen_s1a_sample(rng_va, rng_va.choice([1, 2]), n_total_edges=14) for _ in range(1000)]
    _write_jsonl(os.path.join(out_dir, "val.jsonl"), val_rows)

    for h in (2, 4, 6, 8, 12):
        te_rows = [_gen_s1a_sample(rng_te, h, n_total_edges=max(14, h + 2)) for _ in range(500)]
        _write_jsonl(os.path.join(out_dir, f"test_h{h}.jsonl"), te_rows)

    # OOD ECE suite: 250 derivable rare 8-hop vs 250 unanswerable (broken / cycle / noise)
    ood_rows = []
    for _ in range(250):
        r = _gen_s1a_sample(rng_te, 8, n_total_edges=14)
        r["is_unanswerable"] = 0
        r["mode"] = "derivable_8hop"
        ood_rows.append(r)
    modes = ["broken", "cycle", "noise"]
    for i in range(250):
        ood_rows.append(_gen_s1a_unanswerable(rng_te, modes[i % 3], n_total_edges=14))
    _write_jsonl(os.path.join(out_dir, "s1_ood_ece.jsonl"), ood_rows)

    _train_byte_bpe([r["text"] for r in train_rows], os.path.join(out_dir, "bpe_s1.json"), vocab_size=512)
    print(f"[S1-A] Built {len(train_rows)} train (1-2 hop ONLY), 1000 val, 5x500 test (2/4/6/8/12 hop), 500 OOD ECE", flush=True)


# ==============================================================================
# S1-B: Unary Repeated Composition (Cyclic Group Shift mod 32)
# ==============================================================================

def _gen_s1b_sample(rng: random.Random, hops: int, mod_n: int = 32) -> dict:
    x0 = rng.randrange(mod_n)
    cur = x0
    steps = [f"{cur:02d}"]
    for _ in range(hops):
        cur = (cur + 1) % mod_n
        steps.append(f"{cur:02d}")
    ops = " ".join(["+1"] * hops)
    prompt = f"G({x0:02d}) {ops} =>"
    target = f" {' '.join(steps[1:])} ANS={cur:02d}"
    return {"hops": hops, "x0": x0, "ans": f"{cur:02d}", "prompt": prompt, "target": target, "text": prompt + target + "\n"}


def build_s1b(base_dir: str) -> None:
    out_dir = os.path.join(base_dir, "s1_unary")
    rng_tr = random.Random(202611)
    rng_va = random.Random(202612)
    rng_te = random.Random(202613)

    train_rows = [_gen_s1b_sample(rng_tr, rng_tr.choice([1, 2])) for _ in range(16000)]
    assert all(r["hops"] in (1, 2) for r in train_rows)
    _write_jsonl(os.path.join(out_dir, "train.jsonl"), train_rows)
    _write_jsonl(os.path.join(out_dir, "val.jsonl"), [_gen_s1b_sample(rng_va, rng_va.choice([1, 2])) for _ in range(600)])
    for h in (2, 4, 6, 8, 12):
        _write_jsonl(os.path.join(out_dir, f"test_h{h}.jsonl"), [_gen_s1b_sample(rng_te, h) for _ in range(400)])
    _train_byte_bpe([r["text"] for r in train_rows], os.path.join(out_dir, "bpe_s1u.json"), vocab_size=256)
    print(f"[S1-B] Built {len(train_rows)} train (1-2 hop ONLY), 600 val, 5x400 test (2/4/6/8/12 hop)", flush=True)


# ==============================================================================
# S2: Structural Isomorphism Analogy Transfer (Domain A -> Domain B zero-composite!)
# ==============================================================================

_S2_OPS = {
    "A": [("OP_S1", lambda x: (x + 1) % 32), ("OP_S3", lambda x: (x + 3) % 32),
          ("OP_FL", lambda x: 31 - x), ("OP_SW", lambda x: x ^ 1)],
    "FIN": [("FN_S1", lambda x: (x + 1) % 32), ("FN_S3", lambda x: (x + 3) % 32),
            ("FN_FL", lambda x: 31 - x), ("FN_SW", lambda x: x ^ 1)],
    "LAW": [("LW_S1", lambda x: (x + 1) % 32), ("LW_S3", lambda x: (x + 3) % 32),
            ("LW_FL", lambda x: 31 - x), ("LW_SW", lambda x: x ^ 1)],
}
_S2_PREFIX = {"A": "P", "FIN": "F", "LAW": "L"}
_S2_DOM = {"A": "PHYS", "FIN": "FINC", "LAW": "LEGL"}


def _gen_s2_sample(rng: random.Random, dom: str, hops: int) -> dict:
    ops_list = _S2_OPS[dom]
    pf = _S2_PREFIX[dom]
    x = rng.randrange(32)
    x0 = x
    chosen = []
    trace = []
    for _ in range(hops):
        oname, fn = rng.choice(ops_list)
        chosen.append(oname)
        x = fn(x)
        trace.append(f"{pf}{x:02d}")
    prompt = f"DOM={_S2_DOM[dom]} | IN={pf}{x0:02d} {' '.join(chosen)} =>"
    target = f" {' '.join(trace)} ANS={pf}{x:02d}"
    return {"domain": dom, "hops": hops, "ans": f"{pf}{x:02d}", "prompt": prompt, "target": target, "text": prompt + target + "\n"}


def build_s2(base_dir: str) -> None:
    out_dir = os.path.join(base_dir, "s2_analogy")
    rng_tr = random.Random(202621)
    rng_va = random.Random(202622)
    rng_te = random.Random(202623)

    # Domain A: 20,000 full 1..4 hop composite derivations
    train_rows = [_gen_s2_sample(rng_tr, "A", rng_tr.choice([1, 2, 3, 4])) for _ in range(20000)]
    # Domain B (FIN & LAW): ONLY 3% (600 each -> 1,200 total) 1-hop lexicon mappings; ZERO >=2 hop!
    for dom in ("FIN", "LAW"):
        for _ in range(600):
            train_rows.append(_gen_s2_sample(rng_tr, dom, 1))
    # Verify strict zero-composite leak in Domain B
    assert all(r["hops"] == 1 for r in train_rows if r["domain"] != "A")
    rng_tr.shuffle(train_rows)
    _write_jsonl(os.path.join(out_dir, "train.jsonl"), train_rows)

    val_rows = [_gen_s2_sample(rng_va, "A", rng_va.choice([2, 3, 4])) for _ in range(500)]
    _write_jsonl(os.path.join(out_dir, "val.jsonl"), val_rows)
    _write_jsonl(os.path.join(out_dir, "test_A.jsonl"), [_gen_s2_sample(rng_te, "A", rng_te.choice([2, 3, 4])) for _ in range(500)])
    _write_jsonl(os.path.join(out_dir, "test_B_fin.jsonl"), [_gen_s2_sample(rng_te, "FIN", rng_te.choice([2, 3, 4])) for _ in range(500)])
    _write_jsonl(os.path.join(out_dir, "test_B_law.jsonl"), [_gen_s2_sample(rng_te, "LAW", rng_te.choice([2, 3, 4])) for _ in range(500)])

    _train_byte_bpe([r["text"] for r in train_rows], os.path.join(out_dir, "bpe_s2.json"), vocab_size=512)
    print(f"[S2] Built {len(train_rows)} train (20K A 1-4h + 1.2K B 1h ONLY), 500x3 test (A, B_fin, B_law 2-4h)", flush=True)


# ==============================================================================
# S3: Real 5-Domain Long-Tail Pruning Ladder (prune_20, 50, 80, 95)
# ==============================================================================

def _score_chunk_rarity(chunk: bytes, neg_log_unigram: np.ndarray, neg_log_bigram: np.ndarray, is_utf8: bool) -> float:
    arr = np.frombuffer(chunk, dtype=np.uint8)
    if arr.size < 2:
        return 0.0
    # Mean byte surprisal (unigram + bigram) computed strictly on Train!
    uni_s = float(neg_log_unigram[arr].mean())
    bi_idx = (arr[:-1].astype(np.int32) << 8) | arr[1:].astype(np.int32)
    bi_s = float(neg_log_bigram[bi_idx].mean())
    # Explicit rare marker bonus: 4-byte UTF-8 lead bytes (0xF0..0xF4) or crisis tier (245..255)
    if is_utf8:
        rare_bonus = float(((arr >= 0xF0) & (arr <= 0xF4)).mean()) * 8.0
    else:
        rare_bonus = float((arr >= 245).mean()) * 12.0
    return 0.4 * uni_s + 0.6 * bi_s + rare_bonus


def _split_utf8_chunks(data: bytes, chunk_sz: int, is_utf8: bool) -> List[Tuple[int, int]]:
    n = len(data)
    spans = []
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_sz)
        if is_utf8 and end < n:
            # Advance to next UTF-8 lead byte
            while end < n and (128 <= data[end] <= 191):
                end += 1
        spans.append((pos, end))
        pos = end
    return spans


def build_s3_pruned_corpora(src_corpus: str, out_root: str) -> None:
    manifest_src = json.load(open(os.path.join(src_corpus, "manifest.json"), "r", encoding="utf-8"))
    domains = manifest_src["splits"]["train"]
    chunk_sz = 4096

    # 1. Fit Train-only unigram & bigram rarity statistics (strictly zero Val/Test leakage!)
    uni_cnt = np.ones(256, dtype=np.float64)
    bi_cnt = np.ones(65536, dtype=np.float64)
    dom_raw: Dict[str, bytes] = {}
    for dn, meta in domains.items():
        raw = open(os.path.join(src_corpus, "train", f"{dn}.bin"), "rb").read()
        dom_raw[dn] = raw
        arr = np.frombuffer(raw, dtype=np.uint8)
        uni_cnt += np.bincount(arr, minlength=256)
        bi_idx = (arr[:-1].astype(np.int32) << 8) | arr[1:].astype(np.int32)
        bi_cnt += np.bincount(bi_idx, minlength=65536)

    uni_p = uni_cnt / uni_cnt.sum()
    bi_p = bi_cnt / bi_cnt.sum()
    neg_log_uni = -np.log(uni_p)
    neg_log_bi = -np.log(bi_p)

    # 2. Score & sort every chunk in each domain (ascending rarity -> core skeleton first!)
    dom_sorted_chunks: Dict[str, List[Tuple[float, bytes]]] = {}
    for dn, meta in domains.items():
        raw = dom_raw[dn]
        spans = _split_utf8_chunks(raw, chunk_sz, meta["is_utf8"])
        scored = []
        for s, e in spans:
            ch = raw[s:e]
            sc = _score_chunk_rarity(ch, neg_log_uni, neg_log_bi, meta["is_utf8"])
            scored.append((sc, ch))
        scored.sort(key=lambda x: x[0])
        dom_sorted_chunks[dn] = scored
        print(f"[S3 Score] {dn:22s}: {len(scored):5d} chunks | core_p10={scored[len(scored)//10][0]:.3f} | tail_p90={scored[9*len(scored)//10][0]:.3f}", flush=True)

    # 3. Also identify Tail-Only 20% subset inside untouched TEST split (strictly for evaluation!)
    test_tail_meta = {}
    for dn, meta in manifest_src["splits"]["test"].items():
        t_raw = open(os.path.join(src_corpus, "test", f"{dn}.bin"), "rb").read()
        spans = _split_utf8_chunks(t_raw, chunk_sz, meta["is_utf8"])
        scored = [(_score_chunk_rarity(t_raw[s:e], neg_log_uni, neg_log_bi, meta["is_utf8"]), s, e) for s, e in spans]
        scored.sort(key=lambda x: x[0], reverse=True)
        k = max(1, len(scored) // 5)
        test_tail_meta[dn] = {"is_utf8": meta["is_utf8"], "spans": [[s, e] for _, s, e in scored[:k]]}
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "test_tail_only_meta.json"), "w", encoding="utf-8") as f:
        json.dump(test_tail_meta, f)

    # 4. Materialize prune_20 / 50 / 80 / 95 keeping lowest-rarity core chunks
    for pct in (20, 50, 80, 95):
        keep_frac = (100 - pct) / 100.0
        pdir = os.path.join(out_root, f"prune_{pct}")
        os.makedirs(os.path.join(pdir, "train"), exist_ok=True)
        new_manifest = json.loads(json.dumps(manifest_src))
        new_manifest["pruned_long_tail_pct"] = pct
        bpe_sample_parts = []
        tot_b = 0

        for dn, meta in domains.items():
            scored = dom_sorted_chunks[dn]
            k = max(4, int(round(len(scored) * keep_frac)))
            kept = b"".join(ch for _, ch in scored[:k])
            with open(os.path.join(pdir, "train", f"{dn}.bin"), "wb") as f:
                f.write(kept)
            new_manifest["splits"]["train"][dn]["bytes"] = len(kept)
            tot_b += len(kept)
            if meta["is_utf8"]:
                sample = kept[:min(len(kept), 4_000_000)].decode("utf-8", errors="ignore")
                bpe_sample_parts.append(sample)

        # Symlink untouched FULL val, test, and eval_suites
        for sub in ("val", "test", "eval_suites"):
            dst = os.path.join(pdir, sub)
            src = os.path.abspath(os.path.join(src_corpus, sub))
            if not os.path.lexists(dst):
                os.symlink(src, dst)

        with open(os.path.join(pdir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(new_manifest, f, indent=2)

        # Train fresh 32K ByteLevel BPE STRICTLY on this pruned Train split (zero leakage!)
        bpe_path = os.path.join(pdir, "bpe_32k.json")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=32000, min_frequency=2,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        # Feed line chunks for fast parallel Rust BPE training
        def _iter_lines():
            for part in bpe_sample_parts:
                for i in range(0, len(part), 8192):
                    yield part[i:i + 8192]
        tok.train_from_iterator(_iter_lines(), trainer=trainer)
        tok.save(bpe_path)
        print(f"[S3 Built] prune_{pct}: train={tot_b/1e6:.2f} MB (keep {int(keep_frac*100)}%) | fresh 32K BPE saved", flush=True)


def main() -> None:
    base_dir = "data/supernova_zero_tail"
    os.makedirs(base_dir, exist_ok=True)
    build_s1a(base_dir)
    build_s1b(base_dir)
    build_s2(base_dir)
    build_s3_pruned_corpora("data/supernova_corpus", "data/supernova_corpus_s3")
    print("[DONE] All Section 7 (S1, S2, S3) datasets built with ZERO Val/Test leakage!", flush=True)


if __name__ == "__main__":
    main()
