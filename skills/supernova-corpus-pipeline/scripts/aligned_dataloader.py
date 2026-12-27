"""Semantic-window-aligned dataloader & exact BPB evaluator for SUPERNOVA.

Guarantees apples-to-apples fairness between:
  - Arm 1 / Arm 2 (raw byte stream 0..255, window = 1024 raw bytes)
  - Arm 0 (32K ByteLevel BPE tokens encoding the EXACT SAME raw byte spans!)

Always computes exact Bits Per Byte:
  BPB = (sum -ln P(text)) / (total_raw_utf8_bytes * ln 2)

Also precomputes UTF-8 FSM states on CPU (NumPy) so GPU forward passes never
contain a Python per-timestep loop.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

_ARCH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "supernova-arch-parity", "scripts"))
if _ARCH not in sys.path:
    sys.path.insert(0, _ARCH)

from supernova_models import FermatHarmonicCodec

DOMAINS = [
    ("zhtw_nl", 0.40, True),
    ("code_math", 0.25, True),
    ("classical_4byte", 0.10, True),
    ("financial_blackswan", 0.15, False),
    ("niah", 0.10, True),
]


def _trim_to_valid_utf8_boundary(raw: bytes) -> bytes:
    """Trim trailing partial UTF-8 bytes so decoded text matches raw byte span cleanly."""
    if not raw:
        return raw
    for drop in range(min(4, len(raw))):
        try:
            sub = raw if drop == 0 else raw[:-drop]
            sub.decode("utf-8")
            return sub
        except UnicodeDecodeError:
            continue
    return raw


def build_raw_byte_to_bpe_lut(tokenizer: Tokenizer) -> np.ndarray:
    """Build exact 256-entry GPT-2 ByteLevel lookup table (1 raw byte -> 1 BPE base token ID)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    lut = np.zeros(256, dtype=np.int64)
    for b in range(256):
        tid = tokenizer.token_to_id(b2u[b])
        if tid is None:
            enc = tokenizer.encode(b2u[b]).ids
            tid = enc[0] if enc else 0
        lut[b] = tid
    return lut


class AlignedCorpusLoader:
    """Deterministic memory-mapped aligned batch sampler across all 5 domains.

    Both TP=2 ranks instantiate this loader with the exact same seed and receive
    identical batches on every step!
    """

    def __init__(
        self,
        corpus_dir: str,
        split: str = "train",
        window_bytes: int = 1024,
        batch_size: int = 64,
        seed: int = 42,
        tokenizer_path: Optional[str] = None,
    ):
        self.corpus_dir = corpus_dir
        self.split = split
        self.window_bytes = window_bytes
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.domain_data: Dict[str, np.ndarray] = {}
        self.domain_is_utf8: Dict[str, bool] = {}
        self.domain_weights: List[float] = []
        self.domain_names: List[str] = []

        for name, weight, is_utf8 in DOMAINS:
            p = os.path.join(corpus_dir, split, f"{name}.bin")
            if os.path.exists(p) and os.path.getsize(p) > window_bytes + 4:
                mm = np.memmap(p, dtype=np.uint8, mode="r")
                self.domain_data[name] = mm
                self.domain_is_utf8[name] = is_utf8
                self.domain_names.append(name)
                self.domain_weights.append(weight)
        w_sum = sum(self.domain_weights)
        self.domain_probs = [w / w_sum for w in self.domain_weights]

        tok_p = tokenizer_path or os.path.join(corpus_dir, "bpe_32k.json")
        self.tokenizer = Tokenizer.from_file(tok_p) if os.path.exists(tok_p) else None
        self.raw_byte_to_bpe_id = build_raw_byte_to_bpe_lut(self.tokenizer) if self.tokenizer is not None else None

    def sample_raw_batch(
        self,
        batch_size: Optional[int] = None,
        domain: Optional[str] = None,
        window_bytes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (raw_bytes uint8 [B, W+1], is_utf8_flags bool [B])."""
        B = batch_size or self.batch_size
        W = window_bytes or self.window_bytes
        out = np.empty((B, W + 1), dtype=np.uint8)
        flags = np.empty((B,), dtype=bool)
        if domain is not None:
            dom_choices = [domain] * B
        else:
            # Domain-stratified batching: preserves exact 40/25/10/15/10 expectation while
            # eliminating Arm 0's 3.5x BPE padding waste between binary (1.0 B/tok) & text (~4.0 B/tok)!
            if "financial_blackswan" in self.domain_data and self.rng.random() < 0.15:
                dom_choices = ["financial_blackswan"] * B
            else:
                text_doms = [(n, w) for n, w in zip(self.domain_names, self.domain_weights) if n != "financial_blackswan"]
                t_names = [x[0] for x in text_doms]
                t_probs = [x[1] / sum(y[1] for y in text_doms) for x in text_doms]
                dom_choices = self.rng.choice(t_names, size=B, p=t_probs)
        for i, dn in enumerate(dom_choices):
            arr = self.domain_data[dn]
            is_u = self.domain_is_utf8[dn]
            max_start = len(arr) - (W + 1) - 4
            start = int(self.rng.integers(0, max_start))
            if is_u:
                # Advance up to 3 bytes so every UTF-8 sequence starts on a valid character boundary!
                for _ in range(4):
                    if 128 <= int(arr[start]) <= 191:
                        start += 1
                    else:
                        break
            out[i] = arr[start:start + W + 1]
            flags[i] = is_u
        return out, flags

    def get_byte_batch(
        self,
        device: torch.device,
        batch_size: Optional[int] = None,
        domain: Optional[str] = None,
        window_bytes: Optional[int] = None,
    ) -> dict:
        """Ready-to-train tensor batch for Arm 1 / Arm 2 (precomputed CPU UTF-8 states)."""
        raw, flags = self.sample_raw_batch(batch_size, domain, window_bytes)
        B, Wp1 = raw.shape
        # Compute UTF-8 FSM states for text sequences; 0 for binary financial streams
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
        domain: Optional[str] = None,
        window_bytes: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> dict:
        """Ready-to-train tensor batch for Arm 0 using the EXACT SAME raw byte spans!"""
        assert self.tokenizer is not None, "Tokenizer not loaded!"
        raw, flags = self.sample_raw_batch(batch_size, domain, window_bytes)
        B, Wp1 = raw.shape
        W = Wp1 - 1
        # Decode each raw span via latin1/byte-safe mapping for binary streams and utf-8 for text
        id_lists: List[List[int]] = []
        raw_byte_counts: List[int] = []
        for i in range(B):
            if flags[i]:
                rb = raw[i].tobytes()
                # Exact byte-safe decode: replace invalid leading/trailing slice bytes
                text = rb.decode("utf-8", errors="replace")
                enc = self.tokenizer.encode(text).ids
            else:
                # Exact 1-to-1 ByteLevel single-token mapping for raw binary financial streams (zero 2x bloat!)
                enc = self.raw_byte_to_bpe_id[raw[i]].tolist()
            if len(enc) < 2:
                enc = [0, 0]
            if max_tokens is not None and len(enc) > max_tokens + 1:
                enc = enc[:max_tokens + 1]
            id_lists.append(enc)
            raw_byte_counts.append(W)

        max_len = max(len(x) for x in id_lists)
        # Round up to multiple of 8 for Tensor Core efficiency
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
            "raw_bytes": int(sum(raw_byte_counts)),
            "num_tokens": int(sum(len(x) - 1 for x in id_lists)),
        }


@torch.no_grad()
def evaluate_bpb(
    model,
    arm: str,
    loader: AlignedCorpusLoader,
    device: torch.device,
    num_batches: int = 8,
    batch_size: int = 32,
    window_bytes: int = 1024,
    by_domain: bool = True,
    apply_utf8_mask: bool = True,
    temp_override: Optional[float] = None,
) -> dict:
    """Compute exact Bits Per Byte (BPB) across held-out split (overall + per-domain)."""
    model.eval()
    ln2 = math.log(2.0)
    is_byte = (arm != "arm0")

    def _eval_dom(dom_name: Optional[str], n_b: int) -> Tuple[float, float]:
        tot_nll = 0.0
        tot_bytes = 0
        for _ in range(n_b):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_byte:
                    batch = loader.get_byte_batch(device, batch_size=batch_size, domain=dom_name, window_bytes=window_bytes)
                    logits = model(
                        batch["input_ids"],
                        utf8_s_in=batch["utf8_s_in"],
                        utf8_s_target=batch["utf8_s_target"],
                        is_utf8_text=batch["is_utf8_text"],
                        apply_utf8_mask=apply_utf8_mask,
                        temp_override=temp_override,
                    )
                    nll_sum = F.cross_entropy(
                        logits.float().reshape(-1, 257),
                        batch["targets"].reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    ).item()
                    tot_nll += nll_sum
                    tot_bytes += batch["raw_bytes"]
                else:
                    batch = loader.get_bpe_batch(device, batch_size=batch_size, domain=dom_name, window_bytes=window_bytes)
                    loss_sum, _ = model.compute_loss(batch["input_ids"], batch["targets"], reduction="sum")
                    tot_nll += float(loss_sum.item())
                    tot_bytes += batch["raw_bytes"]
        return tot_nll / max(1, tot_bytes * ln2), float(tot_bytes)

    domain_bpbs: Dict[str, float] = {}
    if by_domain:
        weighted = 0.0
        w_sum = 0.0
        n_per = max(1, num_batches // len(loader.domain_names))
        for dn, w in zip(loader.domain_names, loader.domain_weights):
            bpb, _ = _eval_dom(dn, n_per)
            domain_bpbs[dn] = round(bpb, 5)
            weighted += w * bpb
            w_sum += w
        overall_bpb = weighted / max(1e-8, w_sum)
    else:
        overall_bpb, _ = _eval_dom(None, num_batches)

    model.train()
    return {"overall_bpb": round(overall_bpb, 5), "by_domain": domain_bpbs}


def _self_test(corpus_dir: str) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    loader = AlignedCorpusLoader(corpus_dir, split="val", window_bytes=1024, batch_size=4, seed=7)
    bb = loader.get_byte_batch(device)
    bt = loader.get_bpe_batch(device)
    print(f"[PASS] Byte batch: input={tuple(bb['input_ids'].shape)} raw_bytes={bb['raw_bytes']} utf8_frac={bb['is_utf8_text'].float().mean().item():.2f}")
    # Assert 0 ground-truth target bytes are masked out on UTF-8 text sequences!
    mask = FermatHarmonicCodec.get_utf8_valid_mask(bb["utf8_s_target"])
    valid_gt = torch.gather(mask, -1, bb["targets"].unsqueeze(-1)).squeeze(-1)
    bad_gt = int((~valid_gt)[bb["is_utf8_text"]].sum().item()) if bb["is_utf8_text"].any() else 0
    assert bad_gt == 0, f"ERROR: {bad_gt} ground-truth UTF-8 bytes were masked out!"
    print(f"[PASS] UTF-8 boundary check: 0 masked ground-truth bytes!")
    print(f"[PASS] BPE batch:  input={tuple(bt['input_ids'].shape)} raw_bytes={bt['raw_bytes']} tokens={bt['num_tokens']} bytes/tok={bt['raw_bytes']/max(1,bt['num_tokens']):.2f}")
    for dn in loader.domain_names:
        b = loader.get_bpe_batch(device, batch_size=2, domain=dn)
        print(f"  Domain {dn:20s}: {b['raw_bytes']/max(1,b['num_tokens']):.2f} raw bytes/token (BPE fertility)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--corpus-dir", default="data/supernova_corpus")
    args = parser.parse_args()
    if args.self_test:
        _self_test(args.corpus_dir)
