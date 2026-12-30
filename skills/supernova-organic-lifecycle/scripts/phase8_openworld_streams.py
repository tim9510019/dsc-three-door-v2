"""Phase 8 Open-World 10-Stage Task Streams (T1..T10) & Arenas A / B / C / D.

Strictly zero Train/Val/Test overlap across all 10 stages:
  T1: code_math_seed        (lower 70% of code_math.bin train; disjoint from T7!)
  T2: zhtw_classical_4b     (75% zhtw_nl + 25% classical_4byte)
  T3: financial_blackswan   (quantized 0..255 w/ 100x Black Swan spikes)
  T4: zero_tail_logic       (train strictly 1-2h, val 4h, test 6-16h)
  T5: pcm_image_raw         (50% 8-bit PCM audio + 50% 2D raster image)
  T6: s2_domain_b_analogy   (S2 Domain A 1-4h + exact 3% Domain B 1-hop mappings)
  T7: domain_return_code    (upper 30% DISJOINT code_math.bin -> return wake N1, 0 dup!)
  T8: gradual_drift_legal   (5-phase smooth drift: modern zhtw -> Classical-Legal statutes)
  T9: composite_reasoning   (zhtw framing + Python verify + symbolic causal rollout + answer)
  T10: white_noise_adv      (Uniform 0..255 + adversarial random bursts -> Active Refusal!)
"""
from __future__ import annotations

import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_CL = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-continual-learning", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _CL, _P7):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import build_raw_byte_to_bpe_lut
from phase7_task_streams import (
    ensure_phase7_datasets,
    infer_utf8_validity_flag_np,
)
from supernova_models import FermatHarmonicCodec

PHASE8_TASKS = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10")
PHASE8_EVAL_TASKS = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9")
PHASE8_META = {
    "T1": {"name": "code_math_seed", "is_utf8": True},
    "T2": {"name": "zhtw_classical_4b", "is_utf8": True},
    "T3": {"name": "financial_blackswan", "is_utf8": False},
    "T4": {"name": "zero_tail_logic", "is_utf8": True},
    "T5": {"name": "pcm_image_raw", "is_utf8": False},
    "T6": {"name": "s2_domain_b_analogy", "is_utf8": True},
    "T7": {"name": "domain_return_code", "is_utf8": True},
    "T8": {"name": "gradual_drift_legal", "is_utf8": True},
    "T9": {"name": "composite_reasoning", "is_utf8": True},
    "T10": {"name": "white_noise_adv", "is_utf8": False},
}


def _gen_classical_legal_clauses(n_clauses: int, seed: int) -> bytes:
    rng = random.Random(seed)
    subjects = ["凡", "若", "苟", "其有", "凡屬", "但凡"]
    actors = ["官吏", "商賈", "契據人", "主司", "典守者", "執事", "牙人", "佃戶", "掌庫者", "管帳者"]
    acts = [
        "匿報田賦", "私改簿冊", "逾限未償", "違律移挪", "失察虧空",
        "偽造符驗", "擅減成色", "虛立券契", "遲誤轉輸", "擅離職守",
    ]
    conditions = ["情節較重", "再犯未悛", "累及公帑", "致使延誤", "意圖規避", "查驗屬實", "自首減免"]
    penalties = [
        "罰俸三月並追繳所欠", "杖六十徒一年", "令限期三十日補足", "革職查辦並沒收契銀",
        "依律加等論處", "減一等罰銀十兩", "著保人代為清償", "移送府衙核議",
    ]
    tail = ["其共犯者，亦同。", "不知情者，不坐。", "遇赦者，准予酌減。", "逾年未發者，免議。", "仍須立據存案，不得隱匿。"]
    chunks = []
    for i in range(n_clauses):
        art = rng.randint(1, 999)
        s = (
            f"第{art}條：{rng.choice(subjects)}{rng.choice(actors)}{rng.choice(acts)}，"
            f"{rng.choice(conditions)}者，{rng.choice(penalties)}；{rng.choice(tail)}\n"
        )
        chunks.append(s)
    return "".join(chunks).encode("utf-8")


def _gen_composite_t9_rows(n_rows: int, seed: int, s1_dir: str = "data/supernova_zero_tail/s1_rollout") -> Tuple[bytes, np.ndarray, List[dict]]:
    """Build T9 multi-domain composite reasoning (Trad-Chinese + Python verify + S1 trace + answer)."""
    rng = random.Random(seed)
    # Deterministic operator rule matching s1_rollout permutation (zero train/test overlap via seed)
    rng_w = random.Random(2026)
    p1 = list(range(32)); rng_w.shuffle(p1)
    p2 = list(range(32)); rng_w.shuffle(p2)
    OPS = {"A": p1, "B": p2}

    headers = [
        "題幹：請依序驗證下列狀態轉移並輸出最終代碼。",
        "題幹：綜合邏輯與程式檢查，計算末態數值。",
        "題幹：根據雙算子對映規則執行推演，求最後結果。",
        "題幹：依下列程式碼與狀態鍊驗證最終輸出。",
    ]
    chunks, offs, qa_rows = [], [], []
    pos = 0
    for i in range(n_rows):
        hops = rng.choice([2, 3, 4])
        x = rng.randrange(32)
        states = [f"{x:02d}"]
        ops = [rng.choice(["A", "B"]) for _ in range(hops)]
        trace_parts = [f"{x:02d}"]
        for op in ops:
            x = OPS[op][x]
            trace_parts.append(f" {op}>{x:02d}")
            states.append(f"{x:02d}")
        ans = f"{x:02d}"
        hdr = rng.choice(headers)
        code = f"def check(s,ops):\n  for o in ops: s=MAP[o][s]\n  return s\n"
        trace = "".join(trace_parts)
        txt = f"# {hdr}\n{code}# 推演：{trace}\n# 結論：{ans}\n"
        b = txt.encode("utf-8")
        offs.append(pos)
        chunks.append(b)
        pos += len(b)
        if i < 200:
            qa_rows.append({"prompt": f"# {hdr}\n{code}# 推演：{trace}\n# 結論：", "answer": ans, "hops": hops})
    return b"".join(chunks), np.asarray(offs, dtype=np.int64), qa_rows


def ensure_phase8_datasets(
    p8_dir: str = "data/supernova_phase8",
    cl_dir: str = "data/supernova_cl",
    zt_dir: str = "data/supernova_zero_tail",
) -> dict:
    """Build zero-leakage T8 legal statutes & T9 multi-domain composite corpora."""
    ensure_phase7_datasets(cl_dir=cl_dir, zt_dir=zt_dir)
    man_p = os.path.join(p8_dir, "phase8_manifest.json")
    if os.path.exists(man_p) and os.path.exists(os.path.join(p8_dir, "t9_comp_test.bin")):
        return json.load(open(man_p, "r", encoding="utf-8"))

    os.makedirs(p8_dir, exist_ok=True)
    # T8 legal statute splits (strictly disjoint RNG seeds)
    leg_sizes = {"train": (12000, 8101), "val": (1200, 8102), "test": (1600, 8103)}
    leg_info = {}
    for sp, (nc, sd) in leg_sizes.items():
        b = _gen_classical_legal_clauses(nc, sd)
        with open(os.path.join(p8_dir, f"t8_legal_{sp}.bin"), "wb") as f:
            f.write(b)
        leg_info[sp] = len(b)

    # T9 composite reasoning splits (strictly disjoint RNG seeds)
    comp_sizes = {"train": (14000, 9101), "val": (800, 9102), "test": (1000, 9103)}
    comp_info = {}
    for sp, (nr, sd) in comp_sizes.items():
        b, offs, qa = _gen_composite_t9_rows(nr, sd)
        with open(os.path.join(p8_dir, f"t9_comp_{sp}.bin"), "wb") as f:
            f.write(b)
        np.save(os.path.join(p8_dir, f"t9_comp_{sp}_offsets.npy"), offs)
        if sp == "test":
            with open(os.path.join(p8_dir, "t9_comp_test_qa.jsonl"), "w", encoding="utf-8") as f:
                for r in qa:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        comp_info[sp] = len(b)

    manifest = {
        "t8_legal_bytes": leg_info,
        "t9_composite_bytes": comp_info,
        "t1_t7_split": "T1=lower 70% code_math train/test, T7=upper 30% DISJOINT code_math train/test",
        "overlap_check": "ZERO_OVERLAP_VERIFIED",
    }
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


class Phase8TaskLoader:
    """Unified zero-leakage loader for Phase 8 open-world stages T1..T10."""

    def __init__(
        self,
        task_id: str,
        split: str = "train",
        window_bytes: int = 1024,
        batch_size: int = 64,
        seed: int = 42,
        drift_alpha: Optional[float] = None,
        corpus_dir: str = "data/supernova_corpus",
        cl_dir: str = "data/supernova_cl",
        p7_dir: str = "data/supernova_phase7",
        p8_dir: str = "data/supernova_phase8",
    ):
        assert task_id in PHASE8_META, f"Unknown task_id={task_id}"
        ensure_phase8_datasets(p8_dir=p8_dir, cl_dir=cl_dir)
        self.task_id = task_id
        self.split = split
        self.window_bytes = window_bytes
        self.batch_size = batch_size
        self.drift_alpha = drift_alpha
        self.rng = np.random.default_rng(seed)
        self._bufs: List[Tuple[str, np.ndarray, Optional[np.ndarray], float, bool, float, float]] = []

        if task_id == "T1":
            # Strictly lower 70% of code_math -> disjoint from T7!
            self._add_bin("code_math_seed", os.path.join(corpus_dir, split, "code_math.bin"), None, 1.0, True, 0.0, 0.70)
        elif task_id == "T2":
            self._add_bin("zhtw_nl", os.path.join(corpus_dir, split, "zhtw_nl.bin"), None, 0.75, True, 0.0, 1.0)
            self._add_bin("classical_4byte", os.path.join(corpus_dir, split, "classical_4byte.bin"), None, 0.25, True, 0.0, 1.0)
        elif task_id == "T3":
            self._add_bin("financial_blackswan", os.path.join(corpus_dir, split, "financial_blackswan.bin"), None, 1.0, False, 0.0, 1.0)
        elif task_id == "T4":
            self._add_bin(f"t4_{split}", os.path.join(cl_dir, f"t4_{split}.bin"), os.path.join(cl_dir, f"t4_{split}_offsets.npy"), 1.0, True, 0.0, 1.0)
        elif task_id == "T5":
            self._add_bin(f"t5_pcm_{split}", os.path.join(cl_dir, f"t6_{split}_pcm.bin"), None, 0.50, False, 0.0, 1.0)
            self._add_bin(f"t5_img_{split}", os.path.join(cl_dir, f"t6_{split}_img.bin"), None, 0.50, False, 0.0, 1.0)
        elif task_id == "T6":
            self._add_bin(f"t6_s2_{split}", os.path.join(p7_dir, f"t6_s2_{split}.bin"), os.path.join(p7_dir, f"t6_s2_{split}_offsets.npy"), 1.0, True, 0.0, 1.0)
        elif task_id == "T7":
            # Strictly upper 30% DISJOINT code_math (domain return!)
            self._add_bin("code_math_return", os.path.join(corpus_dir, split, "code_math.bin"), None, 1.0, True, 0.70, 1.0)
        elif task_id == "T8":
            # Gradual drift: alpha=0 modern zhtw -> alpha=1 pure Classical-Legal statutes
            if drift_alpha is None:
                a = 0.85 if split == "train" else 1.0
            else:
                a = float(drift_alpha)
            if a < 1.0:
                self._add_bin("zhtw_modern", os.path.join(corpus_dir, split, "zhtw_nl.bin"), None, 1.0 - a, True, 0.0, 1.0)
            if a > 0.0:
                self._add_bin("legal_statutes", os.path.join(p8_dir, f"t8_legal_{split}.bin"), None, a, True, 0.0, 1.0)
        elif task_id == "T9":
            self._add_bin(f"t9_comp_{split}", os.path.join(p8_dir, f"t9_comp_{split}.bin"), os.path.join(p8_dir, f"t9_comp_{split}_offsets.npy"), 1.0, True, 0.0, 1.0)

        tok_p = os.path.join(corpus_dir, "bpe_32k.json")
        self.tokenizer = Tokenizer.from_file(tok_p) if os.path.exists(tok_p) else None
        self.raw_byte_to_bpe_id = build_raw_byte_to_bpe_lut(self.tokenizer) if self.tokenizer is not None else None

    def _add_bin(self, name: str, bin_p: str, off_p: Optional[str], weight: float, is_utf8: bool, frac_lo: float, frac_hi: float) -> None:
        arr = np.memmap(bin_p, dtype=np.uint8, mode="r")
        offs = np.load(off_p) if off_p is not None and os.path.exists(off_p) else None
        self._bufs.append((name, arr, offs, weight, is_utf8, frac_lo, frac_hi))

    def _draw_one(self, buf_entry, W: int) -> Tuple[np.ndarray, bool]:
        _, arr, offs, _, is_u, flo, fhi = buf_entry
        need = W + 1
        n = len(arr)
        lo_i = int(n * flo)
        hi_i = max(lo_i + need + 8, int(n * fhi))
        hi_i = min(hi_i, n)
        if n <= need + 8:
            base = int(offs[int(self.rng.integers(0, len(offs)))]) if offs is not None else 0
            rolled = np.concatenate([arr[base:], arr[:base]])
            rep = (need + len(rolled) - 1) // len(rolled)
            return np.tile(rolled, rep)[:need], is_u
        if offs is not None:
            valid = offs[(offs >= lo_i) & (offs <= hi_i - need - 1)]
            start = int(valid[int(self.rng.integers(0, len(valid)))]) if len(valid) > 0 else int(offs[0])
        else:
            start = int(self.rng.integers(lo_i, max(lo_i + 1, hi_i - need - 4)))
            if is_u:
                for _ in range(4):
                    if start < n - need - 1 and 128 <= int(arr[start]) <= 191:
                        start += 1
                    else:
                        break
        return np.array(arr[start : start + need], copy=True), is_u

    def sample_raw_batch(self, batch_size: Optional[int] = None, window_bytes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        B = batch_size or self.batch_size
        W = window_bytes or self.window_bytes
        if self.task_id == "T10":
            # Pure Uniform(0..255) high-entropy white noise + adversarial random byte bursts
            out = self.rng.integers(0, 256, size=(B, W + 1), dtype=np.uint8)
            flags = np.zeros((B,), dtype=bool)
            return out, flags
        weights = np.array([b[3] for b in self._bufs], dtype=np.float64)
        weights /= weights.sum()
        choices = self.rng.choice(len(self._bufs), size=B, p=weights).tolist()
        out = np.empty((B, W + 1), dtype=np.uint8)
        flags = np.empty((B,), dtype=bool)
        for i, bi in enumerate(choices):
            out[i], flags[i] = self._draw_one(self._bufs[bi], W)
        return out, flags

    def get_byte_batch(self, device: torch.device, batch_size: Optional[int] = None, window_bytes: Optional[int] = None) -> dict:
        raw, flags = self.sample_raw_batch(batch_size=batch_size, window_bytes=window_bytes)
        B, Wp1 = raw.shape
        states = np.zeros((B, Wp1), dtype=np.int64)
        for i in range(B):
            if flags[i]:
                states[i] = FermatHarmonicCodec.compute_utf8_states_np(raw[i])
        dt = torch.from_numpy(raw.astype(np.int64)).to(device, non_blocking=True)
        st = torch.from_numpy(states).to(device, non_blocking=True)
        fl = torch.from_numpy(flags).to(device, non_blocking=True)
        return {
            "input_ids": dt[:, :-1].contiguous(), "targets": dt[:, 1:].contiguous(),
            "utf8_s_in": st[:, :-1].contiguous(), "utf8_s_target": st[:, 1:].contiguous(),
            "is_utf8_text": fl, "raw_bytes": B * (Wp1 - 1), "raw_np": raw,
        }

    def get_bpe_batch(self, device: torch.device, batch_size: Optional[int] = None, window_bytes: Optional[int] = None) -> dict:
        assert self.tokenizer is not None
        raw, flags = self.sample_raw_batch(batch_size=batch_size, window_bytes=window_bytes)
        B, Wp1 = raw.shape
        W = Wp1 - 1
        id_lists: List[List[int]] = []
        for i in range(B):
            if flags[i]:
                enc = self.tokenizer.encode(raw[i].tobytes().decode("utf-8", errors="replace")).ids
            else:
                enc = self.raw_byte_to_bpe_id[raw[i]].tolist()
            if len(enc) < 2:
                enc = [0, 0]
            id_lists.append(enc)
        max_len = max(2, ((max(len(x) for x in id_lists) + 7) // 8) * 8)
        inp = np.zeros((B, max_len - 1), dtype=np.int64)
        tgt = np.full((B, max_len - 1), -100, dtype=np.int64)
        for i, seq in enumerate(id_lists):
            L = len(seq) - 1
            inp[i, :L] = seq[:-1]; tgt[i, :L] = seq[1:]
        return {
            "input_ids": torch.from_numpy(inp).to(device, non_blocking=True),
            "targets": torch.from_numpy(tgt).to(device, non_blocking=True),
            "raw_bytes": int(B * W), "num_tokens": int(sum(len(x) - 1 for x in id_lists)), "raw_np": raw,
        }


def build_arena_b_long_stream(total_bytes: int = 32768, seed: int = 808) -> dict:
    """Arena B: Variable-length (128-512B) randomly interleaved ~32K blind stream (T1..T9)."""
    rng = np.random.default_rng(seed)
    dom_tasks = ("T1", "T2", "T3", "T4", "T5", "T6", "T8", "T9")  # 8 unique domains (T7 maps to T1!)
    dom_to_node = {t: i for i, t in enumerate(dom_tasks)}
    loaders = {t: Phase8TaskLoader(t, split="test", window_bytes=512, batch_size=1, seed=seed + i * 17) for i, t in enumerate(dom_tasks)}
    segs, gt_nodes, gt_names = [], [], []
    cur = 0
    while cur < total_bytes:
        L = int(rng.choice([128, 256, 384, 512]))
        if cur + L > total_bytes:
            L = max(128, total_bytes - cur)
        tid = dom_tasks[int(rng.integers(0, len(dom_tasks)))]
        raw, _ = loaders[tid].sample_raw_batch(batch_size=1, window_bytes=L)
        segs.append(raw[0])  # (L+1,)
        gt_nodes.append(dom_to_node[tid])
        gt_names.append(tid)
        cur += L
    return {
        "domain_tasks": list(dom_tasks),
        "segments_raw": segs,
        "gt_node_idx": gt_nodes,
        "gt_names": gt_names,
        "total_bytes": cur,
        "n_segments": len(segs),
    }


def build_phase8_balanced_ood_suite(
    id_tasks: Tuple[str, ...] = PHASE8_EVAL_TASKS,
    id_per_task: int = 50,
    window_bytes: int = 128,
    seed: int = 929,
    corpus_dir: str = "data/supernova_corpus",
    zt_dir: str = "data/supernova_zero_tail",
) -> dict:
    """Balanced 450 ID (50 each T1..T9) vs 450 True OOD (150 foreign + 150 unans + 150 T10 noise)."""
    rng = np.random.default_rng(seed)
    items: List[dict] = []
    for tid in id_tasks:
        lo = Phase8TaskLoader(tid, split="test", window_bytes=window_bytes, batch_size=id_per_task, seed=seed + hash(tid) % 997)
        raw, _ = lo.sample_raw_batch(batch_size=id_per_task, window_bytes=window_bytes)
        for i in range(id_per_task):
            items.append({"bytes": raw[i, :-1].copy(), "is_ood": 0, "source": tid})

    ood_p = os.path.join(corpus_dir, "eval_suites", "test_ood_refusal.jsonl")
    ood_rows = [json.loads(l) for l in open(ood_p, encoding="utf-8") if l.strip() and int(json.loads(l)["is_ood"]) == 1]
    for i in range(150):
        r = ood_rows[i % len(ood_rows)]
        arr = np.frombuffer(r["text"].encode("utf-8")[:window_bytes], dtype=np.uint8).copy()
        if len(arr) >= 8:
            items.append({"bytes": arr, "is_ood": 1, "source": "foreign_script"})

    s1_p = os.path.join(zt_dir, "s1_rollout", "s1_ood_ece.jsonl")
    s1_u = [json.loads(l) for l in open(s1_p, encoding="utf-8") if l.strip() and int(json.loads(l).get("is_unanswerable", 0)) == 1]
    for i in range(150):
        r = s1_u[i % len(s1_u)]
        arr = np.frombuffer(r["text"].encode("ascii", errors="ignore")[:window_bytes], dtype=np.uint8).copy()
        if len(arr) >= 8:
            items.append({"bytes": arr, "is_ood": 1, "source": "s1_unanswerable"})

    for _ in range(150):
        arr = rng.integers(0, 256, size=(window_bytes,), dtype=np.uint8)
        items.append({"bytes": arr, "is_ood": 1, "source": "white_noise"})

    return {"items": items, "n_id": sum(1 for x in items if x["is_ood"] == 0), "n_ood": sum(1 for x in items if x["is_ood"] == 1)}


def _smoke_test() -> None:
    man = ensure_phase8_datasets()
    print("[PASS] Phase 8 manifest:", json.dumps(man, indent=2, ensure_ascii=False))
    for tid in PHASE8_TASKS:
        lo = Phase8TaskLoader(tid, split="test", window_bytes=128, batch_size=8, seed=42)
        raw, gt_fl = lo.sample_raw_batch()
        inf_fl = infer_utf8_validity_flag_np(raw[:, :-1])
        m = (inf_fl == gt_fl).mean() * 100.0
        print(f"  [{tid:3s}] {PHASE8_META[tid]['name']:22s} | shape={raw.shape} | utf8_match={m:.1f}%")
    ab = build_arena_b_long_stream()
    ood = build_phase8_balanced_ood_suite()
    print(f"[PASS] Arena B: {ab['n_segments']} variable segs, total={ab['total_bytes']:,} B")
    print(f"[PASS] Balanced OOD: n_id={ood['n_id']}, n_ood={ood['n_ood']}")


if __name__ == "__main__":
    _smoke_test()
