"""Rebuild S1 (closed-loop causal rollout) & S2 (clean shared-manifold analogy v2) ONLY.

Leaves the already-built & verified S3 pruned corpora untouched!
"""
from __future__ import annotations

import json
import os
import random
from typing import List


def _write_jsonl(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_s1_rollout(base_dir: str = "data/supernova_zero_tail/s1_rollout") -> None:
    rng_w = random.Random(2026)
    p1 = list(range(32)); rng_w.shuffle(p1)
    p2 = list(range(32)); rng_w.shuffle(p2)
    OPS = {"A": p1, "B": p2}

    def gen(r: random.Random, hops: int) -> dict:
        x = r.randrange(32)
        parts = [f"{x:02d}"]
        seq_ops = [r.choice(["A", "B"]) for _ in range(hops)]
        states = [f"{x:02d}"]
        for op in seq_ops:
            x = OPS[op][x]
            parts.append(f" {op}>{x:02d}")
            states.append(f"{x:02d}")
        return {"hops": hops, "ops": seq_ops, "states": states, "text": "".join(parts) + "\n"}

    rng_tr = random.Random(202601)
    rng_te = random.Random(202603)
    # STRICT P_train(hops >= 4) = 0: ONLY 1-hop and 2-hop!
    train_rows = [gen(rng_tr, rng_tr.choice([1, 2])) for _ in range(16000)]
    assert all(r["hops"] in (1, 2) for r in train_rows)
    _write_jsonl(os.path.join(base_dir, "train.jsonl"), train_rows)

    for h in (2, 4, 6, 8, 12, 16):
        _write_jsonl(os.path.join(base_dir, f"test_h{h}.jsonl"), [gen(rng_te, h) for _ in range(200)])

    # Strictly 50/50 interleaved OOD ECE suite: 150 valid 8-hop vs 150 unanswerable unknown-op / corrupted
    ood_rows = []
    unk_ops = ["X", "Y", "Z", "?"]
    for i in range(150):
        r = gen(rng_te, 8)
        r["is_unanswerable"] = 0
        r["mode"] = "derivable_8hop"
        ood_rows.append(r)
        # Unanswerable: unknown operator or corrupted random symbols
        x0 = rng_te.randrange(32)
        if i % 2 == 0:
            bad_ops = [rng_te.choice(unk_ops) for _ in range(8)]
            txt = f"{x0:02d}" + "".join(f" {op}>" for op in bad_ops) + "\n"
            mode = "unknown_op"
        else:
            chars = "?!@#$%&*XYZQVW"
            txt = "".join(rng_te.choice(chars) for _ in range(32)) + "\n"
            mode = "corrupt_noise"
        ood_rows.append({"hops": 8, "ops": [], "states": [], "text": txt, "is_unanswerable": 1, "mode": mode})

    _write_jsonl(os.path.join(base_dir, "s1_ood_ece.jsonl"), ood_rows)
    print(f"[S1-Rollout] Built 16K train (1-2h ONLY), 6x200 test (2/4/6/8/12/16h), 300 balanced 50/50 OOD ECE", flush=True)


def build_s2_v2(base_dir: str = "data/supernova_zero_tail/s2_analogy_v2") -> None:
    OP_FNS = {
        "P": lambda x: (x + 1) % 32, "Q": lambda x: (x + 3) % 32, "R": lambda x: 31 - x, "S": lambda x: x ^ 1,
        "F": lambda x: (x + 1) % 32, "G": lambda x: (x + 3) % 32, "H": lambda x: 31 - x, "J": lambda x: x ^ 1,
        "K": lambda x: (x + 1) % 32, "L": lambda x: (x + 3) % 32, "M": lambda x: 31 - x, "N": lambda x: x ^ 1,
    }
    A_OPS = ["P", "Q", "R", "S"]
    B_FIN = ["F", "G", "H", "J"]
    B_LAW = ["K", "L", "M", "N"]

    def gen(r: random.Random, pool: List[str], hops: int, dom: str) -> dict:
        x = r.randrange(32)
        parts = [f"{x:02d}"]
        seq_ops = [r.choice(pool) for _ in range(hops)]
        states = [f"{x:02d}"]
        for op in seq_ops:
            x = OP_FNS[op](x)
            parts.append(f" {op}>{x:02d}")
            states.append(f"{x:02d}")
        return {"domain": dom, "hops": hops, "ops": seq_ops, "states": states, "text": "".join(parts) + "\n"}

    rng_tr = random.Random(202621)
    rng_te = random.Random(202623)
    # 12,000 Domain A (1..4 hop) + ONLY 3% (180 FIN + 180 LAW = 360) 1-hop mappings; ZERO >=2 hop!
    train_rows = [gen(rng_tr, A_OPS, rng_tr.choice([1, 2, 3, 4]), "A") for _ in range(12000)]
    train_rows += [gen(rng_tr, B_FIN, 1, "FIN") for _ in range(180)]
    train_rows += [gen(rng_tr, B_LAW, 1, "LAW") for _ in range(180)]
    assert all(r["hops"] == 1 for r in train_rows if r["domain"] != "A")
    rng_tr.shuffle(train_rows)
    _write_jsonl(os.path.join(base_dir, "train.jsonl"), train_rows)

    _write_jsonl(os.path.join(base_dir, "test_A_2to4.jsonl"), [gen(rng_te, A_OPS, rng_te.choice([2, 3, 4]), "A") for _ in range(200)])
    _write_jsonl(os.path.join(base_dir, "test_B_2to4.jsonl"), [gen(rng_te, rng_te.choice([B_FIN, B_LAW]), rng_te.choice([2, 3, 4]), "B") for _ in range(200)])
    _write_jsonl(os.path.join(base_dir, "test_B_6to8.jsonl"), [gen(rng_te, rng_te.choice([B_FIN, B_LAW]), rng_te.choice([6, 7, 8]), "B") for _ in range(200)])
    print("[S2-v2] Built 12,360 train (12K A 1-4h + 360 B 1h ONLY), 3x200 test (A_2to4, B_2to4, B_6to8)", flush=True)


if __name__ == "__main__":
    build_s1_rollout()
    build_s2_v2()
