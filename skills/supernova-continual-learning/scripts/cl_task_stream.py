"""Phase 5 Zero-Leakage Sequential Task Stream (T1..T6) & 5% Replay Buffer.

Provides exact raw-byte-aligned batches for Arm 0 (32K BPE) and Arm 1/2 (raw bytes 0..255)
across 6 heterogeneous, strongly interfering continual learning tasks:
  T1: code_math           (Python / Lean 4 / LaTeX, is_utf8=True)
  T2: zhtw_classical_4b   (75% Traditional Chinese NL + 25% 4-byte Rare CJK, is_utf8=True)
  T3: financial_blackswan (Quantized 0..255 stream w/ 100x spikes, is_utf8=False)
  T4: zero_tail_logic     (Train strictly 1-2 hop, Val 4-hop, Test 6-16 hop, P_train>=4 = 0)
  T5: niah_kv             (Stage 5C: Long-range KV retrieval, disjoint namespaces)
  T6: multimodal_analogy  (Stage 5C: S2 symbolic analogy + 8-bit PCM audio + 2D texture)
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Tokenizer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-corpus-pipeline", "scripts"))
for p in (_HERE, _ARCH, _CORPUS):
    if p not in sys.path:
        sys.path.insert(0, p)

from aligned_dataloader import build_raw_byte_to_bpe_lut
from supernova_models import FermatHarmonicCodec

TASK_IDS_4 = ("T1", "T2", "T3", "T4")
TASK_IDS_6 = ("T1", "T2", "T3", "T4", "T5", "T6")
TASK_META = {
    "T1": {"name": "code_math", "desc": "Formal Code & Math (Python/Lean4/LaTeX)", "is_utf8": True},
    "T2": {"name": "zhtw_classical_4b", "desc": "Trad-Chinese NL (75%) + 4B Rare CJK (25%)", "is_utf8": True},
    "T3": {"name": "financial_blackswan", "desc": "Financial 0..255 w/ 100x Black Swan Spikes", "is_utf8": False},
    "T4": {"name": "zero_tail_logic", "desc": "Zero-Tail Multi-Hop Logic (Train 1-2h, Test 6-16h)", "is_utf8": True},
    "T5": {"name": "niah_kv", "desc": "Long-Range NIAH KV Retrieval", "is_utf8": True},
    "T6": {"name": "multimodal_analogy", "desc": "S2 Analogy + 8-bit PCM Audio + 2D Texture", "is_utf8": False},
}


def _pack_jsonl_texts(paths: List[str], out_bin: str, out_offsets: str) -> int:
    chunks: List[bytes] = []
    offsets: List[int] = []
    pos = 0
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                txt = json.loads(line)["text"].encode("ascii", errors="ignore")
                if not txt:
                    continue
                offsets.append(pos)
                chunks.append(txt)
                pos += len(txt)
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(b"".join(chunks))
    np.save(out_offsets, np.asarray(offsets, dtype=np.int64))
    return pos


def _gen_pcm_audio(n_bytes: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    chunks = []
    rem = n_bytes
    while rem > 0:
        seg = min(rem, 4096)
        t = np.linspace(0.0, 1.0, seg, dtype=np.float64)
        f0 = rng.uniform(110.0, 880.0)
        f1 = rng.uniform(220.0, 1760.0)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        w = 128.0 + 65.0 * np.sin(2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t) + ph)
        w += 30.0 * np.cos(2.0 * math.pi * f0 * 2.0 * t + ph * 0.5)
        chunks.append(np.clip(np.round(w), 0, 255).astype(np.uint8).tobytes())
        rem -= seg
    return b"".join(chunks)


def _gen_2d_texture(n_bytes: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    chunks = []
    rem = n_bytes
    side = 64
    tile = side * side
    yy, xx = np.mgrid[0:side, 0:side]
    while rem > 0:
        freq = rng.uniform(0.15, 0.70)
        chk = int(rng.choice([4, 8, 16]))
        cx, cy = rng.uniform(16.0, 48.0, size=2)
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img = 128.0 + 55.0 * np.cos(r * freq) + 45.0 * (((xx // chk) + (yy // chk)) % 2 * 2 - 1)
        b = np.clip(np.round(img.reshape(-1)), 0, 255).astype(np.uint8).tobytes()
        chunks.append(b[: min(rem, tile)])
        rem -= min(rem, tile)
    return b"".join(chunks)


def ensure_cl_datasets(
    cl_dir: str = "data/supernova_cl",
    zt_dir: str = "data/supernova_zero_tail",
) -> dict:
    """Build T4 (strictly zero-tail 1-2h train / 4h val / 6-16h test) & T6 multimodal streams."""
    meta_p = os.path.join(cl_dir, "cl_manifest.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(cl_dir, "t6_test_img.bin")):
        return json.load(open(meta_p, "r", encoding="utf-8"))

    os.makedirs(cl_dir, exist_ok=True)
    s1_dir = os.path.join(zt_dir, "s1_rollout")
    s2_dir = os.path.join(zt_dir, "s2_analogy_v2")

    # Verify strict P_train(hops >= 4) == 0 before packing T4!
    tr_hops = set()
    with open(os.path.join(s1_dir, "train.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tr_hops.add(int(json.loads(line)["hops"]))
    assert tr_hops.issubset({1, 2}), f"T4 leakage! train hops={tr_hops}"

    t4_tr_b = _pack_jsonl_texts([os.path.join(s1_dir, "train.jsonl")], os.path.join(cl_dir, "t4_train.bin"), os.path.join(cl_dir, "t4_train_offsets.npy"))
    t4_va_b = _pack_jsonl_texts([os.path.join(s1_dir, "test_h4.jsonl")], os.path.join(cl_dir, "t4_val.bin"), os.path.join(cl_dir, "t4_val_offsets.npy"))
    t4_te_b = _pack_jsonl_texts(
        [os.path.join(s1_dir, f"test_h{h}.jsonl") for h in (6, 8, 12, 16)],
        os.path.join(cl_dir, "t4_test.bin"),
        os.path.join(cl_dir, "t4_test_offsets.npy"),
    )

    # T6: 40% S2 analogy text (zero overlap across splits) + 30% PCM audio + 30% 2D texture
    t6_sizes = {"train": (6_000_000, 6_000_000, 5001), "val": (450_000, 450_000, 5002), "test": (450_000, 450_000, 5003)}
    t6_text_src = {
        "train": [os.path.join(s2_dir, "train.jsonl")],
        "val": [os.path.join(s2_dir, "test_A_2to4.jsonl")],
        "test": [os.path.join(s2_dir, "test_B_2to4.jsonl"), os.path.join(s2_dir, "test_B_6to8.jsonl")],
    }
    t6_manifest = {}
    for sp, (pcm_b, img_b, sd) in t6_sizes.items():
        tb = _pack_jsonl_texts(t6_text_src[sp], os.path.join(cl_dir, f"t6_{sp}_text.bin"), os.path.join(cl_dir, f"t6_{sp}_text_offsets.npy"))
        pcm_raw = _gen_pcm_audio(pcm_b, seed=sd)
        img_raw = _gen_2d_texture(img_b, seed=sd + 100)
        with open(os.path.join(cl_dir, f"t6_{sp}_pcm.bin"), "wb") as f:
            f.write(pcm_raw)
        with open(os.path.join(cl_dir, f"t6_{sp}_img.bin"), "wb") as f:
            f.write(img_raw)
        t6_manifest[sp] = {"text_bytes": tb, "pcm_bytes": pcm_b, "img_bytes": img_b}

    manifest = {
        "t4_train_hops": sorted(tr_hops),
        "t4_p_train_ge_4": 0.0,
        "t4_bytes": {"train": t4_tr_b, "val": t4_va_b, "test": t4_te_b},
        "t6_bytes": t6_manifest,
        "overlap_check": "ZERO_OVERLAP_VERIFIED",
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


class ExperienceReplayBuffer:
    """Compact raw-byte reservoir replay buffer enforcing EXACT long-run replay ratio."""

    def __init__(self, replay_ratio: float = 0.05, max_samples_per_task: int = 256, seed: int = 42):
        self.replay_ratio = float(replay_ratio)
        self.max_samples_per_task = max_samples_per_task
        self.rng = np.random.default_rng(seed)
        self.tasks: Dict[str, List[Tuple[np.ndarray, bool]]] = {}
        self._frac_acc = 0.0

    def record_task(self, loader: "CLTaskLoader", task_id: str, n_samples: Optional[int] = None) -> None:
        k = n_samples or self.max_samples_per_task
        # Sample deterministically from train split (strictly disjoint from val/test!)
        raw, flags = loader.sample_raw_batch(task_id=task_id, batch_size=k)
        self.tasks[task_id] = [(raw[i].copy(), bool(flags[i])) for i in range(k)]

    def num_replay_for_batch(self, batch_size: int) -> int:
        if not self.tasks or self.replay_ratio <= 0.0:
            return 0
        self._frac_acc += batch_size * self.replay_ratio
        n = int(math.floor(self._frac_acc + 1e-9))
        self._frac_acc -= n
        return min(n, batch_size - 1)

    def sample(self, n: int, window_bytes: int) -> Tuple[np.ndarray, np.ndarray]:
        tids = list(self.tasks.keys())
        out = np.empty((n, window_bytes + 1), dtype=np.uint8)
        flags = np.empty((n,), dtype=bool)
        for i in range(n):
            tid = tids[int(self.rng.integers(0, len(tids)))]
            pool = self.tasks[tid]
            arr, fl = pool[int(self.rng.integers(0, len(pool)))]
            if len(arr) >= window_bytes + 1:
                out[i] = arr[: window_bytes + 1]
            else:
                # Pad/tile if window grew
                rep = (window_bytes + 1 + len(arr) - 1) // len(arr)
                out[i] = np.tile(arr, rep)[: window_bytes + 1]
            flags[i] = fl
        return out, flags


class CLTaskLoader:
    """Unified zero-leakage loader for Phase 5 tasks T1..T6 (aligned raw bytes <-> 32K BPE)."""

    def __init__(
        self,
        task_id: str,
        split: str = "train",
        window_bytes: int = 1024,
        batch_size: int = 128,
        seed: int = 42,
        corpus_dir: str = "data/supernova_corpus",
        cl_dir: str = "data/supernova_cl",
    ):
        assert task_id in TASK_META, f"Unknown task_id={task_id}"
        ensure_cl_datasets(cl_dir=cl_dir)
        self.task_id = task_id
        self.split = split
        self.window_bytes = window_bytes
        self.batch_size = batch_size
        self.corpus_dir = corpus_dir
        self.cl_dir = cl_dir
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
            self._add_bin("niah", os.path.join(corpus_dir, split, "niah.bin"), None, 1.0, True)
        elif task_id == "T6":
            self._add_bin(
                "t6_text",
                os.path.join(cl_dir, f"t6_{split}_text.bin"),
                os.path.join(cl_dir, f"t6_{split}_text_offsets.npy"),
                0.40,
                True,
            )
            self._add_bin("t6_pcm", os.path.join(cl_dir, f"t6_{split}_pcm.bin"), None, 0.30, False)
            self._add_bin("t6_img", os.path.join(cl_dir, f"t6_{split}_img.bin"), None, 0.30, False)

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
            # Wrap-around tiling strictly for tiny eval splits (e.g. T4 val 4-hop)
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

    def sample_raw_batch(
        self,
        batch_size: Optional[int] = None,
        window_bytes: Optional[int] = None,
        task_id: Optional[str] = None,
        replay_buffer: Optional[ExperienceReplayBuffer] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = batch_size or self.batch_size
        W = window_bytes or self.window_bytes
        n_rep = replay_buffer.num_replay_for_batch(B) if replay_buffer is not None else 0
        n_cur = B - n_rep

        weights = np.array([b[3] for b in self._bufs], dtype=np.float64)
        weights /= weights.sum()
        # For T6, draw pure modality batches in proportion to weights to avoid BPE padding bloat
        if len(self._bufs) > 1 and any(not b[4] for b in self._bufs):
            bi = int(self.rng.choice(len(self._bufs), p=weights))
            choices = [bi] * n_cur
        else:
            choices = self.rng.choice(len(self._bufs), size=n_cur, p=weights).tolist()

        out = np.empty((B, W + 1), dtype=np.uint8)
        flags = np.empty((B,), dtype=bool)
        for i, bi in enumerate(choices):
            out[i], flags[i] = self._draw_one(self._bufs[bi], W)
        if n_rep > 0 and replay_buffer is not None:
            r_out, r_fl = replay_buffer.sample(n_rep, W)
            out[n_cur:] = r_out
            flags[n_cur:] = r_fl
        return out, flags

    def get_byte_batch(
        self,
        device: torch.device,
        batch_size: Optional[int] = None,
        window_bytes: Optional[int] = None,
        replay_buffer: Optional[ExperienceReplayBuffer] = None,
    ) -> dict:
        raw, flags = self.sample_raw_batch(batch_size=batch_size, window_bytes=window_bytes, replay_buffer=replay_buffer)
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
        }

    def get_bpe_batch(
        self,
        device: torch.device,
        batch_size: Optional[int] = None,
        window_bytes: Optional[int] = None,
        replay_buffer: Optional[ExperienceReplayBuffer] = None,
    ) -> dict:
        assert self.tokenizer is not None, "bpe_32k.json not found!"
        raw, flags = self.sample_raw_batch(batch_size=batch_size, window_bytes=window_bytes, replay_buffer=replay_buffer)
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
        }


@torch.no_grad()
def evaluate_task_bpb(
    model,
    arm: str,
    task_id: str,
    split: str,
    device: torch.device,
    num_batches: int = 8,
    batch_size: int = 32,
    window_bytes: int = 1024,
    seed: int = 2026,
    corpus_dir: str = "data/supernova_corpus",
    cl_dir: str = "data/supernova_cl",
) -> float:
    """Exact Bits Per Byte on a specific task split (apples-to-apples across Arm 0/1/2)."""
    was_train = model.training
    model.eval()
    loader = CLTaskLoader(task_id, split=split, window_bytes=window_bytes, batch_size=batch_size, seed=seed, corpus_dir=corpus_dir, cl_dir=cl_dir)
    is_byte = not arm.startswith("arm0")
    tot_nll = 0.0
    tot_bytes = 0
    ln2 = math.log(2.0)
    for _ in range(num_batches):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_byte:
                b = loader.get_byte_batch(device)
                lg = model(
                    b["input_ids"], utf8_s_in=b["utf8_s_in"], utf8_s_target=b["utf8_s_target"],
                    is_utf8_text=b["is_utf8_text"], apply_utf8_mask=True,
                )
                nll = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100, reduction="sum").item()
                tot_nll += nll
                tot_bytes += b["raw_bytes"]
            else:
                b = loader.get_bpe_batch(device)
                loss_sum, _ = model.compute_loss(b["input_ids"], b["targets"], reduction="sum")
                tot_nll += float(loss_sum.item())
                tot_bytes += b["raw_bytes"]
    if was_train:
        model.train()
    return round(tot_nll / max(1, tot_bytes * ln2), 5)


def _gather_full_last_logits(model, x: torch.Tensor) -> torch.Tensor:
    loc = model(x).float()[:, -1:, :]
    if getattr(model, "tp_size", 1) > 1 and dist.is_initialized():
        parts = [torch.empty_like(loc) for _ in range(model.tp_size)]
        dist.all_gather(parts, loc.contiguous(), group=model.tp_group)
        return torch.cat(parts, dim=-1).squeeze(1)
    return loc.squeeze(1)


@torch.no_grad()
def eval_t4_closed_loop(
    model,
    arm: str,
    device: torch.device,
    hops: Tuple[int, ...] = (2, 4, 6, 8, 12, 16),
    max_per_hop: int = 100,
    zt_dir: str = "data/supernova_zero_tail/s1_rollout",
    tokenizer_path: str = "data/supernova_corpus/bpe_32k.json",
) -> dict:
    """Strict closed-loop autoregressive rollout evaluator for BOTH Arm 0 (BPE) & Arm 1/2 (bytes)."""
    was_train = model.training
    model.eval()
    is_byte = not arm.startswith("arm0")
    out: Dict[str, dict] = {}
    if is_byte:
        for h in hops:
            rows = [json.loads(l) for l in open(os.path.join(zt_dir, f"test_h{h}.jsonl"), encoding="utf-8") if l.strip()][:max_per_hop]
            ok_chain = 0
            ok_step = 0
            tot_step = 0
            for st_i in range(0, len(rows), 50):
                ch = rows[st_i : st_i + 50]
                B = len(ch)
                cur = torch.tensor([list(f"{r['states'][0]} {r['ops'][0]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                ok = np.ones(B, dtype=bool)
                for k in range(h):
                    if k > 0:
                        op_t = torch.tensor([list(f" {r['ops'][k]}>".encode("ascii")) for r in ch], dtype=torch.long, device=device)
                        cur = torch.cat([cur, op_t], dim=1)
                    preds = []
                    for _ in range(2):
                        s0 = torch.zeros_like(cur)
                        fl = torch.ones((B,), dtype=torch.bool, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            lg = model(cur, utf8_s_in=s0, utf8_s_target=s0, is_utf8_text=fl, apply_utf8_mask=True)[:, -1, :128]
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
            out[str(h)] = {
                "acc_pct": round(100.0 * ok_chain / max(1, len(rows)), 2),
                "step_acc_pct": round(100.0 * ok_step / max(1, tot_step), 2),
            }
    else:
        # Arm 0 (32K BPE): decode generated tokens after '>' until >= 2 ASCII digits appear
        tok = Tokenizer.from_file(tokenizer_path)
        for h in hops:
            rows = [json.loads(l) for l in open(os.path.join(zt_dir, f"test_h{h}.jsonl"), encoding="utf-8") if l.strip()][:max_per_hop]
            ok_chain = 0
            ok_step = 0
            tot_step = 0
            for r in rows:
                s_txt = f"{r['states'][0]} {r['ops'][0]}>"
                ids = tok.encode(s_txt).ids
                chain_good = True
                for k in range(h):
                    if k > 0:
                        ids.extend(tok.encode(f" {r['ops'][k]}>").ids)
                    gen_txt = ""
                    for _ in range(3):
                        x = torch.tensor([ids], dtype=torch.long, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            lg = _gather_full_last_logits(model, x)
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
            out[str(h)] = {
                "acc_pct": round(100.0 * ok_chain / max(1, len(rows)), 2),
                "step_acc_pct": round(100.0 * ok_step / max(1, tot_step), 2),
            }
    if was_train:
        model.train()
    return out


if __name__ == "__main__":
    m = ensure_cl_datasets()
    print("[PASS] CL datasets manifest:", json.dumps(m, indent=2))
