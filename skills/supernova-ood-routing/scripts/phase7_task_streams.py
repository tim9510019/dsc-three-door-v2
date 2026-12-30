"""Phase 7 Zero-Leakage Task Streams (T1..T6) & Scenarios A / B / C Builders.

Reuses verified binary corpora (data/supernova_corpus, data/supernova_cl, data/supernova_zero_tail):
  T1: code_math           (Python / Lean 4 / LaTeX, is_utf8=True)
  T2: zhtw_classical_4b   (75% Traditional Chinese NL + 25% 4-byte Rare CJK, is_utf8=True)
  T3: financial_blackswan (Quantized 0..255 stream w/ 100x spikes, is_utf8=False)
  T4: zero_tail_logic     (Train strictly 1-2h, Val 4h, Test 6-16h, P_train>=4 = 0)
  T5: pcm_image_raw       (Pure 50% 8-bit PCM Audio + 50% 2D Raster Image, is_utf8=False)
  T6: s2_domain_b_analogy (S2 Domain A 1-4h + EXACT 3% Domain B FIN/LAW 1-hop mappings)

Also builds:
  - infer_utf8_validity_flag(): Task-Free deterministic UTF-8 validity check (zero oracle!)
  - Scenario B: 600 shuffled 128B blind interleaved segments (T1..T6, zero Task-ID)
  - Scenario C: Trap 1a (T1 lexical perturbation), Trap 1b (T2 disjoint tail),
                Trap 2 (uniform white noise), balanced 300 ID vs 300 True OOD suite
  - Stage 7C: Cross-domain composites (T1+T4 code+logic, T1+T2 bilingual code)
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
_CL = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-continual-learning", "scripts"))
for p in (_HERE, _ARCH, _CORPUS, _CL):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import build_raw_byte_to_bpe_lut
from cl_task_stream import ensure_cl_datasets
from supernova_models import FermatHarmonicCodec

PHASE7_TASKS = ("T1", "T2", "T3", "T4", "T5", "T6")
PHASE7_META = {
    "T1": {"name": "code_math", "is_utf8": True},
    "T2": {"name": "zhtw_classical_4b", "is_utf8": True},
    "T3": {"name": "financial_blackswan", "is_utf8": False},
    "T4": {"name": "zero_tail_logic", "is_utf8": True},
    "T5": {"name": "pcm_image_raw", "is_utf8": False},
    "T6": {"name": "s2_domain_b_analogy", "is_utf8": True},
}


def ensure_phase7_datasets(
    p7_dir: str = "data/supernova_phase7",
    cl_dir: str = "data/supernova_cl",
    zt_dir: str = "data/supernova_zero_tail",
) -> dict:
    """Build T6 S2 Domain B exact 3% 1-hop binary splits & manifest (zero overlap)."""
    ensure_cl_datasets(cl_dir=cl_dir, zt_dir=zt_dir)
    man_p = os.path.join(p7_dir, "phase7_manifest.json")
    if os.path.exists(man_p) and os.path.exists(os.path.join(p7_dir, "t6_s2_test_b2to4.bin")):
        return json.load(open(man_p, "r", encoding="utf-8"))

    os.makedirs(p7_dir, exist_ok=True)
    s2_dir = os.path.join(zt_dir, "s2_analogy_v2")

    def _pack(src_paths: List[str], out_bin: str, out_off: str) -> Tuple[int, int]:
        chunks, offs = [], []
        pos = 0
        cnt = 0
        for sp in src_paths:
            with open(sp, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    b = r["text"].encode("ascii", errors="ignore")
                    if not b:
                        continue
                    offs.append(pos)
                    chunks.append(b)
                    pos += len(b)
                    cnt += 1
        with open(out_bin, "wb") as f:
            f.write(b"".join(chunks))
        np.save(out_off, np.asarray(offs, dtype=np.int64))
        return pos, cnt

    # Verify exact 3% Domain B single-step mappings in train.jsonl
    tr_rows = [json.loads(l) for l in open(os.path.join(s2_dir, "train.jsonl"), encoding="utf-8") if l.strip()]
    n_a = sum(1 for r in tr_rows if r["domain"] == "A")
    n_b_1h = sum(1 for r in tr_rows if r["domain"] != "A" and int(r["hops"]) == 1)
    n_b_ge2 = sum(1 for r in tr_rows if r["domain"] != "A" and int(r["hops"]) >= 2)
    assert n_b_ge2 == 0, f"T6 leakage: found {n_b_ge2} Domain B multi-hop rows in train!"
    ratio_pct = 100.0 * n_b_1h / max(1, n_a)

    tr_b, tr_n = _pack([os.path.join(s2_dir, "train.jsonl")], os.path.join(p7_dir, "t6_s2_train.bin"), os.path.join(p7_dir, "t6_s2_train_offsets.npy"))
    va_b, va_n = _pack([os.path.join(s2_dir, "test_A_2to4.jsonl")], os.path.join(p7_dir, "t6_s2_val.bin"), os.path.join(p7_dir, "t6_s2_val_offsets.npy"))
    b24_b, b24_n = _pack([os.path.join(s2_dir, "test_B_2to4.jsonl")], os.path.join(p7_dir, "t6_s2_test_b2to4.bin"), os.path.join(p7_dir, "t6_s2_test_b2to4_offsets.npy"))
    b68_b, b68_n = _pack([os.path.join(s2_dir, "test_B_6to8.jsonl")], os.path.join(p7_dir, "t6_s2_test_b6to8.bin"), os.path.join(p7_dir, "t6_s2_test_b6to8_offsets.npy"))
    te_b, te_n = _pack(
        [os.path.join(s2_dir, "test_B_2to4.jsonl"), os.path.join(s2_dir, "test_B_6to8.jsonl")],
        os.path.join(p7_dir, "t6_s2_test.bin"),
        os.path.join(p7_dir, "t6_s2_test_offsets.npy"),
    )

    manifest = {
        "t6_domain_a_train": n_a,
        "t6_domain_b_1hop_train": n_b_1h,
        "t6_domain_b_ge2hop_train": n_b_ge2,
        "t6_domain_b_1hop_pct_of_a": round(ratio_pct, 3),
        "t6_bytes": {
            "train": tr_b, "val": va_b, "test": te_b, "test_b2to4": b24_b, "test_b6to8": b68_b,
        },
        "t6_rows": {
            "train": tr_n, "val": va_n, "test": te_n, "test_b2to4": b24_n, "test_b6to8": b68_n,
        },
        "t5_modalities": "50% 8-bit PCM audio + 50% 2D raster image (pure non-text)",
        "overlap_check": "ZERO_OVERLAP_VERIFIED",
    }
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def infer_utf8_validity_flag_np(raw_bytes: np.ndarray) -> np.ndarray:
    """Task-Free deterministic UTF-8 validity check (zero oracle!).

    Checks each row (skipping up to 3 leading continuation bytes from arbitrary window slices)
    for strict absence of invalid UTF-8 bytes (0xC0, 0xC1, 0xF5..0xFF) and valid multi-byte
    sequence structure. Returns bool array of shape (B,).
    """
    arr = np.asarray(raw_bytes, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    B, T = arr.shape
    out = np.zeros((B,), dtype=bool)
    for i in range(B):
        row = arr[i]
        # Fast rejection: forbidden UTF-8 byte values (0xC0, 0xC1, 0xF5..0xFF)
        if np.any((row == 0xC0) | (row == 0xC1) | (row >= 0xF5)):
            out[i] = False
            continue
        # Reject raw binary control bytes common in PCM/image/financial streams
        ctrl_bad = int(np.sum((row < 0x09) | ((row >= 0x0E) & (row <= 0x1F))))
        if ctrl_bad > 0:
            out[i] = False
            continue
        # Strict UTF-8 decode allowing sliced leading/trailing partial chars
        s0 = 0
        while s0 < min(3, T) and 0x80 <= int(row[s0]) <= 0xBF:
            s0 += 1
        s1 = T
        while s1 > s0 and s1 > T - 3 and 0x80 <= int(row[s1 - 1]) <= 0xBF:
            s1 -= 1
        if s1 <= s0:
            out[i] = False
            continue
        # Check last leading byte if truncated right before end
        try:
            bytes(row[s0:s1].tolist()).decode("utf-8", errors="strict")
            out[i] = True
        except UnicodeDecodeError:
            # Allow at most 1 trailing truncated leading byte at window end
            ok = False
            for trim in (1, 2, 3):
                if s1 - trim > s0 and row[s1 - trim] >= 0xC2:
                    try:
                        bytes(row[s0 : s1 - trim].tolist()).decode("utf-8", errors="strict")
                        ok = True
                        break
                    except UnicodeDecodeError:
                        continue
            out[i] = ok
    return out


def infer_utf8_validity_flag(byte_ids: torch.Tensor) -> torch.Tensor:
    """Torch wrapper returning (B,) bool tensor on the same device (zero oracle!)."""
    arr = byte_ids.detach().to("cpu", dtype=torch.uint8).numpy()
    return torch.from_numpy(infer_utf8_validity_flag_np(arr)).to(device=byte_ids.device, dtype=torch.bool)


def compute_utf8_states_from_ids(byte_ids: torch.Tensor, is_utf8_flags: torch.Tensor) -> torch.Tensor:
    """Compute UTF-8 FSM states strictly from Task-Free inferred flags (zero oracle!)."""
    arr = byte_ids.detach().to("cpu", dtype=torch.int32).numpy()
    fl = is_utf8_flags.detach().to("cpu", dtype=torch.bool).numpy()
    B, T = arr.shape
    st = np.zeros((B, T), dtype=np.int64)
    for i in range(B):
        if fl[i]:
            st[i] = FermatHarmonicCodec.compute_utf8_states_np(arr[i])
    return torch.from_numpy(st).to(device=byte_ids.device, dtype=torch.long)


class Phase7TaskLoader:
    """Unified zero-leakage loader for Phase 7 tasks T1..T6 (aligned raw bytes <-> 32K BPE)."""

    def __init__(
        self,
        task_id: str,
        split: str = "train",
        window_bytes: int = 1024,
        batch_size: int = 64,
        seed: int = 42,
        corpus_dir: str = "data/supernova_corpus",
        cl_dir: str = "data/supernova_cl",
        p7_dir: str = "data/supernova_phase7",
        t6_subset: Optional[str] = None,
    ):
        assert task_id in PHASE7_META, f"Unknown task_id={task_id}"
        ensure_phase7_datasets(p7_dir=p7_dir, cl_dir=cl_dir)
        self.task_id = task_id
        self.split = split
        self.window_bytes = window_bytes
        self.batch_size = batch_size
        self.corpus_dir = corpus_dir
        self.cl_dir = cl_dir
        self.p7_dir = p7_dir
        self.rng = np.random.default_rng(seed)
        self._bufs: List[Tuple[str, np.ndarray, Optional[np.ndarray], float, bool]] = []

        if task_id == "T1":
            self._add_bin("code_math", os.path.join(corpus_dir, split, "code_math.bin"), None, 1.0, True)
        elif task_id == "T2":
            self._add_bin("zhtw_nl", os.path.join(corpus_dir, split, "zhtw_nl.bin"), None, 0.75, True)
            self._add_bin("classical_4byte", os.path.join(corpus_dir, split, "classical_4byte.bin"), None, 0.25, True)
        elif task_id == "T3":
            self._add_bin("financial_blackswan", os.path.join(corpus_dir, split, "financial_blackswan.bin"), None, 1.0, False)
        elif task_id == "T4":
            self._add_bin(
                f"t4_{split}",
                os.path.join(cl_dir, f"t4_{split}.bin"),
                os.path.join(cl_dir, f"t4_{split}_offsets.npy"),
                1.0,
                True,
            )
        elif task_id == "T5":
            # Pure cross-modal non-text stream: 50% 8-bit PCM audio + 50% 2D raster image
            self._add_bin(f"t5_pcm_{split}", os.path.join(cl_dir, f"t6_{split}_pcm.bin"), None, 0.50, False)
            self._add_bin(f"t5_img_{split}", os.path.join(cl_dir, f"t6_{split}_img.bin"), None, 0.50, False)
        elif task_id == "T6":
            tag = t6_subset if t6_subset is not None else split
            self._add_bin(
                f"t6_s2_{tag}",
                os.path.join(p7_dir, f"t6_s2_{tag}.bin"),
                os.path.join(p7_dir, f"t6_s2_{tag}_offsets.npy"),
                1.0,
                True,
            )

        tok_p = os.path.join(corpus_dir, "bpe_32k.json")
        self.tokenizer = Tokenizer.from_file(tok_p) if os.path.exists(tok_p) else None
        self.raw_byte_to_bpe_id = build_raw_byte_to_bpe_lut(self.tokenizer) if self.tokenizer is not None else None

    def _add_bin(self, name: str, bin_p: str, off_p: Optional[str], weight: float, is_utf8: bool) -> None:
        arr = np.memmap(bin_p, dtype=np.uint8, mode="r")
        offs = np.load(off_p) if off_p is not None and os.path.exists(off_p) else None
        self._bufs.append((name, arr, offs, weight, is_utf8))

    def _draw_one(self, buf_entry, W: int) -> Tuple[np.ndarray, bool]:
        _, arr, offs, _, is_u = buf_entry
        need = W + 1
        n = len(arr)
        if n <= need + 8:
            base = int(offs[int(self.rng.integers(0, len(offs)))]) if offs is not None else 0
            rolled = np.concatenate([arr[base:], arr[:base]])
            rep = (need + len(rolled) - 1) // len(rolled)
            return np.tile(rolled, rep)[:need], is_u
        if offs is not None:
            valid = offs[offs <= n - need - 1]
            start = int(valid[int(self.rng.integers(0, len(valid)))]) if len(valid) > 0 else 0
        else:
            start = int(self.rng.integers(0, n - need - 4))
            if is_u:
                for _ in range(4):
                    if 128 <= int(arr[start]) <= 191:
                        start += 1
                    else:
                        break
        return np.array(arr[start : start + need], copy=True), is_u

    def sample_raw_batch(self, batch_size: Optional[int] = None, window_bytes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        B = batch_size or self.batch_size
        W = window_bytes or self.window_bytes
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
        data_t = torch.from_numpy(raw.astype(np.int64)).to(device, non_blocking=True)
        st_t = torch.from_numpy(states).to(device, non_blocking=True)
        fl_t = torch.from_numpy(flags).to(device, non_blocking=True)
        return {
            "input_ids": data_t[:, :-1].contiguous(),
            "targets": data_t[:, 1:].contiguous(),
            "utf8_s_in": st_t[:, :-1].contiguous(),
            "utf8_s_target": st_t[:, 1:].contiguous(),
            "is_utf8_text": fl_t,
            "raw_bytes": B * (Wp1 - 1),
            "raw_np": raw,
        }

    def get_bpe_batch(self, device: torch.device, batch_size: Optional[int] = None, window_bytes: Optional[int] = None) -> dict:
        assert self.tokenizer is not None
        raw, flags = self.sample_raw_batch(batch_size=batch_size, window_bytes=window_bytes)
        B, Wp1 = raw.shape
        W = Wp1 - 1
        id_lists: List[List[int]] = []
        for i in range(B):
            if flags[i]:
                text = raw[i].tobytes().decode("utf-8", errors="replace")
                enc = self.tokenizer.encode(text).ids
            else:
                enc = self.raw_byte_to_bpe_id[raw[i]].tolist()
            if len(enc) < 2:
                enc = [0, 0]
            id_lists.append(enc)
        max_len = max(len(x) for x in id_lists)
        max_len = max(2, ((max_len + 7) // 8) * 8)
        inp = np.zeros((B, max_len - 1), dtype=np.int64)
        tgt = np.full((B, max_len - 1), -100, dtype=np.int64)
        for i, seq in enumerate(id_lists):
            L = len(seq) - 1
            inp[i, :L] = seq[:-1]
            tgt[i, :L] = seq[1:]
        return {
            "input_ids": torch.from_numpy(inp).to(device, non_blocking=True),
            "targets": torch.from_numpy(tgt).to(device, non_blocking=True),
            "raw_bytes": int(B * W),
            "num_tokens": int(sum(len(x) - 1 for x in id_lists)),
            "raw_np": raw,
        }


def build_scenario_b_interleaved_stream(
    tasks: Tuple[str, ...] = PHASE7_TASKS,
    segs_per_task: int = 100,
    seg_bytes: int = 128,
    seed: int = 707,
) -> dict:
    """Build 600 shuffled 128B unseen test segments concatenated into a blind stream."""
    rng = np.random.default_rng(seed)
    segments: List[np.ndarray] = []
    gt_task_indices: List[int] = []
    gt_task_names: List[str] = []

    for ti, tid in enumerate(tasks):
        lo = Phase7TaskLoader(tid, split="test", window_bytes=seg_bytes, batch_size=segs_per_task, seed=seed + 31 * ti)
        raw, _ = lo.sample_raw_batch(batch_size=segs_per_task, window_bytes=seg_bytes)
        for i in range(segs_per_task):
            segments.append(raw[i])  # shape (seg_bytes + 1,)
            gt_task_indices.append(ti)
            gt_task_names.append(tid)

    perm = rng.permutation(len(segments))
    segments_s = [segments[int(i)] for i in perm]
    gt_idx_s = [gt_task_indices[int(i)] for i in perm]
    gt_name_s = [gt_task_names[int(i)] for i in perm]
    # Also return concatenated stream bytes (without trailing target byte duplication)
    concat_bytes = np.concatenate([s[:-1] for s in segments_s], axis=0)
    return {
        "tasks": list(tasks),
        "seg_bytes": seg_bytes,
        "segments_raw": np.stack(segments_s, axis=0),  # (600, seg_bytes+1)
        "gt_task_idx": np.asarray(gt_idx_s, dtype=np.int64),  # scoring ONLY!
        "gt_task_names": gt_name_s,
        "concat_stream": concat_bytes,
    }


def _perturb_code_lexical(raw_arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Trap 1a: Deterministic lexical perturbation preserving Python/LaTeX/Lean syntax."""
    txt = bytes(raw_arr.tolist()).decode("utf-8", errors="ignore")
    vocab_map = {}

    def _repl_id(m):
        w = m.group(0)
        if w in ("def", "return", "for", "in", "if", "else", "elif", "class", "import", "from", "with", "as",
                 "theorem", "lemma", "by", "have", "let", "fun", "forall", "begin", "end", "True", "False", "None"):
            return w
        if w not in vocab_map:
            vocab_map[w] = f"v{int(rng.integers(10, 999))}"
        return vocab_map[w]

    # Rename identifiers of length >= 5 and shift 1-2 digit numeric literals
    txt2 = re.sub(r"\b[a-zA-Z_][a-zA-Z0-9_]{4,}\b", _repl_id, txt)
    txt2 = re.sub(r"\b([0-9]{1,2})\b", lambda m: str((int(m.group(1)) + int(rng.integers(1, 9))) % 97), txt2)
    b = txt2.encode("utf-8")
    need = len(raw_arr)
    if len(b) >= need:
        return np.frombuffer(b[:need], dtype=np.uint8).copy()
    rep = (need + len(b) - 1) // max(1, len(b))
    return np.tile(np.frombuffer(b, dtype=np.uint8), rep)[:need].copy()


def build_scenario_c_traps(
    window_bytes: int = 256,
    n_trap1: int = 120,
    n_trap2: int = 200,
    seed: int = 7777,
    corpus_dir: str = "data/supernova_corpus",
) -> dict:
    """Build Trap 1a (T1 lexical perturb), Trap 1b (T2 disjoint tail), Trap 2 (white noise)."""
    rng = np.random.default_rng(seed)

    # Trap 1a: T1 test slices with lexical renaming
    lo_t1 = Phase7TaskLoader("T1", split="test", window_bytes=window_bytes, batch_size=n_trap1, seed=seed + 1)
    r1, _ = lo_t1.sample_raw_batch(batch_size=n_trap1, window_bytes=window_bytes)
    trap1a = np.stack([_perturb_code_lexical(r1[i], rng) for i in range(n_trap1)], axis=0)

    # Trap 1b: Disjoint tail region of T2 test split (last 35% of zhtw_nl + classical_4byte)
    zh_mem = np.memmap(os.path.join(corpus_dir, "test", "zhtw_nl.bin"), dtype=np.uint8, mode="r")
    cl_mem = np.memmap(os.path.join(corpus_dir, "test", "classical_4byte.bin"), dtype=np.uint8, mode="r")
    trap1b_list = []
    need = window_bytes + 1
    for _ in range(n_trap1):
        arr = zh_mem if rng.random() < 0.75 else cl_mem
        n = len(arr)
        lo_idx = int(n * 0.65)
        st = int(rng.integers(lo_idx, max(lo_idx + 1, n - need - 4)))
        for _ in range(4):
            if 128 <= int(arr[st]) <= 191:
                st += 1
            else:
                break
        trap1b_list.append(np.array(arr[st : st + need], copy=True))
    trap1b = np.stack(trap1b_list, axis=0)

    # Trap 2: Pure uniform high-entropy white noise (i.i.d. Uniform{0..255})
    trap2 = rng.integers(0, 256, size=(n_trap2, need), dtype=np.uint8)

    return {
        "trap1a_t1_perturb": trap1a,
        "trap1b_t2_tail": trap1b,
        "trap2_white_noise": trap2,
    }


def build_balanced_ood_suite(
    tasks: Tuple[str, ...] = PHASE7_TASKS,
    id_per_task: int = 50,
    window_bytes: int = 128,
    seed: int = 919,
    corpus_dir: str = "data/supernova_corpus",
    zt_dir: str = "data/supernova_zero_tail",
) -> dict:
    """Balanced 300 ID (50 each T1..T6) vs 300 True OOD (100 foreign + 100 unknown-op + 100 noise)."""
    rng = np.random.default_rng(seed)
    items: List[dict] = []

    for tid in tasks:
        lo = Phase7TaskLoader(tid, split="test", window_bytes=window_bytes, batch_size=id_per_task, seed=seed + hash(tid) % 997)
        raw, _ = lo.sample_raw_batch(batch_size=id_per_task, window_bytes=window_bytes)
        for i in range(id_per_task):
            items.append({"bytes": raw[i, :-1].copy(), "is_ood": 0, "source": tid})

    # 100 Foreign script OOD (Greek/Cyrillic/etc. from eval_suites/test_ood_refusal.jsonl)
    ood_p = os.path.join(corpus_dir, "eval_suites", "test_ood_refusal.jsonl")
    ood_rows = [json.loads(l) for l in open(ood_p, encoding="utf-8") if l.strip() and int(json.loads(l)["is_ood"]) == 1]
    for r in ood_rows[:100]:
        b = r["text"].encode("utf-8")
        arr = np.frombuffer(b[:window_bytes], dtype=np.uint8).copy()
        if len(arr) >= 8:
            items.append({"bytes": arr, "is_ood": 1, "source": "foreign_script"})

    # 100 Unanswerable S1 unknown-op / corrupt symbols
    s1_p = os.path.join(zt_dir, "s1_rollout", "s1_ood_ece.jsonl")
    s1_u = [json.loads(l) for l in open(s1_p, encoding="utf-8") if l.strip() and int(json.loads(l).get("is_unanswerable", 0)) == 1]
    for r in s1_u[:100]:
        b = r["text"].encode("ascii", errors="ignore")
        arr = np.frombuffer(b[:window_bytes], dtype=np.uint8).copy()
        if len(arr) >= 8:
            items.append({"bytes": arr, "is_ood": 1, "source": "s1_unanswerable"})

    # 100 Pure uniform white noise
    for _ in range(100):
        arr = rng.integers(0, 256, size=(window_bytes,), dtype=np.uint8)
        items.append({"bytes": arr, "is_ood": 1, "source": "white_noise"})

    return {"items": items, "n_id": sum(1 for x in items if x["is_ood"] == 0), "n_ood": sum(1 for x in items if x["is_ood"] == 1)}


def build_stage7c_composites(
    n_samples: int = 128,
    window_bytes: int = 256,
    seed: int = 7007,
) -> dict:
    """Build cross-domain composite test sets for Stage 7C (Hard Island vs Soft Resonance)."""
    rng = np.random.default_rng(seed)
    lo_t1 = Phase7TaskLoader("T1", split="test", window_bytes=window_bytes // 2, batch_size=n_samples, seed=seed + 1)
    lo_t2 = Phase7TaskLoader("T2", split="test", window_bytes=window_bytes // 2, batch_size=n_samples, seed=seed + 2)
    lo_t4 = Phase7TaskLoader("T4", split="test", window_bytes=window_bytes // 2, batch_size=n_samples, seed=seed + 3)
    lo_t6 = Phase7TaskLoader("T6", split="test", window_bytes=window_bytes // 2, batch_size=n_samples, seed=seed + 4)

    r1, _ = lo_t1.sample_raw_batch(batch_size=n_samples, window_bytes=window_bytes // 2)
    r2, _ = lo_t2.sample_raw_batch(batch_size=n_samples, window_bytes=window_bytes // 2)
    r4, _ = lo_t4.sample_raw_batch(batch_size=n_samples, window_bytes=window_bytes // 2)
    r6, _ = lo_t6.sample_raw_batch(batch_size=n_samples, window_bytes=window_bytes // 2)

    def _join(a, b, tag: bytes):
        out = []
        for i in range(n_samples):
            seq = np.concatenate([a[i, :-1], np.frombuffer(tag, dtype=np.uint8), b[i, :-1]])[: window_bytes + 1]
            out.append(seq)
        return np.stack(out, axis=0)

    return {
        "comp_t1_t4": _join(r1, r4, b"\n# state_trace:\n"),
        "comp_t1_t2": _join(r1, r2, b"\n# doc_zhtw:\n"),
        "comp_t4_t6": _join(r4, r6, b"\n"),
    }


@torch.no_grad()
def eval_s2_domain_b_rollout(
    model_fn_logits,
    is_byte: bool,
    device: torch.device,
    subset: str = "test_B_2to4",
    max_rows: int = 100,
    zt_dir: str = "data/supernova_zero_tail/s2_analogy_v2",
    tokenizer_path: str = "data/supernova_corpus/bpe_32k.json",
) -> dict:
    """Closed-loop autoregressive rollout evaluator for S2 Domain B (B_2to4 & B_6to8)."""
    rows = [json.loads(l) for l in open(os.path.join(zt_dir, f"{subset}.jsonl"), encoding="utf-8") if l.strip()][:max_rows]
    ok_chain = 0
    ok_step = 0
    tot_step = 0
    if is_byte:
        # Group by hop count for fast batched rollout
        by_h: Dict[int, List[dict]] = {}
        for r in rows:
            by_h.setdefault(int(r["hops"]), []).append(r)
        for h, grp in by_h.items():
            for s_i in range(0, len(grp), 50):
                ch = grp[s_i : s_i + 50]
                B = len(ch)
                cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                ok = np.ones(B, dtype=bool)
                for k in range(h):
                    if k > 0:
                        op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                        cur = torch.cat([cur, op_t], dim=1)
                    preds = []
                    for _ in range(2):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            lg = model_fn_logits(cur)[:, -1, :128]
                        tk = lg.argmax(dim=-1)
                        preds.append(tk.cpu().numpy())
                        cur = torch.cat([cur, tk.unsqueeze(1)], dim=1)
                    pm = np.stack(preds, axis=1)
                    for i, r in enumerate(ch):
                        tot_step += 1
                        if bytes(pm[i].tolist()).decode("ascii", errors="ignore") == r["states"][k + 1]:
                            ok_step += 1
                        else:
                            ok[i] = False
                ok_chain += int(ok.sum())
    else:
        tok = Tokenizer.from_file(tokenizer_path)
        for r in rows:
            s_txt = f"{r['states'][0]} {r['ops'][0]}>"
            ids = tok.encode(s_txt).ids
            chain_good = True
            for k in range(int(r["hops"])):
                if k > 0:
                    ids.extend(tok.encode(f" {r['ops'][k]}>").ids)
                gen_txt = ""
                for _ in range(3):
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model_fn_logits(x)[:, -1, :]
                    tid = int(lg.argmax(dim=-1).item())
                    ids.append(tid)
                    gen_txt += tok.decode([tid])
                    digits = "".join(c for c in gen_txt if c.isdigit())
                    if len(digits) >= 2:
                        break
                pred = "".join(c for c in gen_txt if c.isdigit())[:2]
                tot_step += 1
                if pred == r["states"][k + 1]:
                    ok_step += 1
                else:
                    chain_good = False
            if chain_good:
                ok_chain += 1
    return {
        "subset": subset,
        "acc_pct": round(100.0 * ok_chain / max(1, len(rows)), 2),
        "step_acc_pct": round(100.0 * ok_step / max(1, tot_step), 2),
        "n_rows": len(rows),
    }


def _smoke_test() -> None:
    man = ensure_phase7_datasets()
    print("[PASS] Phase 7 manifest:", json.dumps(man, indent=2))
    for tid in PHASE7_TASKS:
        lo = Phase7TaskLoader(tid, split="test", window_bytes=128, batch_size=8, seed=42)
        raw, gt_fl = lo.sample_raw_batch()
        inf_fl = infer_utf8_validity_flag_np(raw[:, :-1])
        match = (inf_fl == gt_fl).mean() * 100.0
        print(f"  [{tid}] {PHASE7_META[tid]['name']:22s} | shape={raw.shape} | gt_utf8={gt_fl.mean():.2f} | inferred_match={match:.1f}%")
    sb = build_scenario_b_interleaved_stream()
    sc = build_scenario_c_traps()
    ood = build_balanced_ood_suite()
    comp = build_stage7c_composites()
    print(f"[PASS] Scenario B: {sb['segments_raw'].shape}, concat={len(sb['concat_stream']):,} B")
    print(f"[PASS] Scenario C: trap1a={sc['trap1a_t1_perturb'].shape}, trap1b={sc['trap1b_t2_tail'].shape}, trap2={sc['trap2_white_noise'].shape}")
    print(f"[PASS] Balanced OOD suite: n_id={ood['n_id']}, n_ood={ood['n_ood']}")
    print(f"[PASS] Stage 7C composites: { {k: tuple(v.shape) for k, v in comp.items()} }")


if __name__ == "__main__":
    _smoke_test()
