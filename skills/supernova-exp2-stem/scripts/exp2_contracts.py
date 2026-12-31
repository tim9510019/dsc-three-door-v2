"""SUPERNOVA EXP2 Unified 1D-4D Tensor Contracts & Trajectory JSONL Schemas.

All modalities and open-source teacher outputs are stripped of BPE tokenizers and
converted to raw UTF-8 byte fields (0..255, 256=EOS) accompanied by continuous 4D
spacetime coordinates (t, x, y, z) and a subspace-closure dim_mask.

Zero teacher logits are ever accepted or persisted.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

EOS_BYTE = 256
VOCAB_BYTE_SIZE = 257

DIM_MASK_1D = (True, False, False, False)
DIM_MASK_2D = (False, True, True, False)
DIM_MASK_3D = (True, True, True, False)
DIM_MASK_4D = (True, True, True, True)

VALID_ROUTING_MODES = ("hard_exact", "soft_analogical")


@dataclass
class SpacetimeBytePacket:
    """Unified 1D-4D input tensor packet entering the frozen Base Codec."""

    raw_bytes: torch.Tensor      # [B, T] int64, range 0..255 (256=EOS)
    coords_4d: torch.Tensor      # [B, T, 4] float32, (t, x, y, z)
    dim_mask: torch.Tensor       # [B, 4] bool: 1D=(1,0,0,0), 2D=(0,1,1,0), 3D=(1,1,1,0), 4D=(1,1,1,1)
    routing_mode: str = "hard_exact"   # "hard_exact" | "soft_analogical"
    source_tag: str = "unknown"

    def __post_init__(self) -> None:
        if self.routing_mode not in VALID_ROUTING_MODES:
            raise ValueError(f"Invalid routing_mode={self.routing_mode!r}; expected one of {VALID_ROUTING_MODES}")
        if self.raw_bytes.ndim != 2:
            raise ValueError(f"raw_bytes must be [B, T], got {tuple(self.raw_bytes.shape)}")
        if self.coords_4d.ndim != 3 or self.coords_4d.shape[:2] != self.raw_bytes.shape or self.coords_4d.shape[2] != 4:
            raise ValueError(f"coords_4d must be [B, T, 4], got {tuple(self.coords_4d.shape)}")
        if self.dim_mask.ndim != 2 or self.dim_mask.shape != (self.raw_bytes.shape[0], 4):
            raise ValueError(f"dim_mask must be [B, 4], got {tuple(self.dim_mask.shape)}")

    def dim_active(self) -> int:
        """Map spec dim_mask to canonical Triton plane count (1=1D, 2=2D, 3=3D, 4=4D)."""
        m = tuple(bool(x) for x in self.dim_mask[0].detach().cpu().tolist())
        if m == DIM_MASK_1D:
            return 1
        if m == DIM_MASK_2D:
            return 2
        if m == DIM_MASK_3D:
            return 3
        if m == DIM_MASK_4D:
            return 4
        return max(1, min(4, int(sum(m))))

    def to(self, device: torch.device) -> "SpacetimeBytePacket":
        return SpacetimeBytePacket(
            raw_bytes=self.raw_bytes.to(device),
            coords_4d=self.coords_4d.to(device),
            dim_mask=self.dim_mask.to(device),
            routing_mode=self.routing_mode,
            source_tag=self.source_tag,
        )


@dataclass
class TeacherTrajectory:
    """Distillation-free teacher trajectory record (strictly zero logits)."""

    id: str
    teacher: str
    modality: str
    prompt_utf8: str
    target_utf8: str
    coords_mode: str = "1d_causal"
    verifier_type: str = "none_text"
    expected_check: str = ""
    routing_mode: str = "hard_exact"
    split: str = "train"
    meta: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        assert "logits" not in d and "token_logits" not in d, "Logits forbidden in distillation-free EXP2!"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TeacherTrajectory":
        if "logits" in d or "token_logits" in d or "logprobs" in d:
            raise ValueError(f"Trajectory {d.get('id')} contains forbidden logits!")
        return cls(
            id=str(d["id"]),
            teacher=str(d["teacher"]),
            modality=str(d["modality"]),
            prompt_utf8=str(d["prompt_utf8"]),
            target_utf8=str(d["target_utf8"]),
            coords_mode=str(d.get("coords_mode", "1d_causal")),
            verifier_type=str(d.get("verifier_type", "none_text")),
            expected_check=str(d.get("expected_check", "")),
            routing_mode=str(d.get("routing_mode", "hard_exact")),
            split=str(d.get("split", "train")),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class RoleplayTrace:
    """Single round trace from the Stage 3 four-role evolution loop."""

    round_idx: int
    domain: str
    problem_id: str
    prompt_utf8: str
    solution_utf8: str
    verifier_type: str
    physical_ok: bool
    margin: float
    krein_drift: float
    external_ok: bool
    external_msg: str
    accepted: bool
    refused_ood: bool
    expanded_node: bool
    active_vram_gb: float
    energy_j: float


def build_coords_4d(
    seq_len: int,
    coords_mode: str = "1d_causal",
    grid_shape: Optional[Tuple[int, ...]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Tuple[bool, bool, bool, bool]]:
    """Construct continuous 4D coordinates [T, 4] and spec dim_mask."""
    if coords_mode in ("1d_causal", "1d"):
        t = torch.linspace(0.0, 1.0, max(1, seq_len), dtype=torch.float32, device=device)
        z = torch.zeros_like(t)
        return torch.stack([t, z, z, z], dim=-1), DIM_MASK_1D
    if coords_mode in ("2d_grid", "2d"):
        h = int(round(seq_len ** 0.5)) if grid_shape is None else int(grid_shape[0])
        w = max(1, (seq_len + h - 1) // h) if grid_shape is None else int(grid_shape[1])
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, dtype=torch.float32, device=device),
            torch.linspace(-1.0, 1.0, w, dtype=torch.float32, device=device),
            indexing="ij",
        )
        gx_f, gy_f = gx.reshape(-1)[:seq_len], gy.reshape(-1)[:seq_len]
        z = torch.zeros_like(gx_f)
        return torch.stack([z, gx_f, gy_f, z], dim=-1), DIM_MASK_2D
    if coords_mode in ("3d_spatiotemporal", "3d"):
        if grid_shape is None:
            t_d = max(2, int(round(seq_len ** (1.0 / 3.0))))
            h_d = t_d
            w_d = max(1, (seq_len + t_d * h_d - 1) // (t_d * h_d))
        else:
            t_d, h_d, w_d = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
        gt, gy, gx = torch.meshgrid(
            torch.linspace(0.0, 1.0, t_d, dtype=torch.float32, device=device),
            torch.linspace(-1.0, 1.0, h_d, dtype=torch.float32, device=device),
            torch.linspace(-1.0, 1.0, w_d, dtype=torch.float32, device=device),
            indexing="ij",
        )
        gt_f, gx_f, gy_f = gt.reshape(-1)[:seq_len], gx.reshape(-1)[:seq_len], gy.reshape(-1)[:seq_len]
        z = torch.zeros_like(gt_f)
        return torch.stack([gt_f, gx_f, gy_f, z], dim=-1), DIM_MASK_3D
    # 4D spacetime
    if grid_shape is None:
        s = max(2, int(round(seq_len ** 0.25)))
        t_d, x_d, y_d, z_d = s, s, s, max(1, (seq_len + s**3 - 1) // (s**3))
    else:
        t_d, x_d, y_d, z_d = [int(v) for v in grid_shape]
    gt, gx, gy, gz = torch.meshgrid(
        torch.linspace(0.0, 1.0, t_d, dtype=torch.float32, device=device),
        torch.linspace(-1.0, 1.0, x_d, dtype=torch.float32, device=device),
        torch.linspace(-1.0, 1.0, y_d, dtype=torch.float32, device=device),
        torch.linspace(-1.0, 1.0, z_d, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return (
        torch.stack(
            [gt.reshape(-1)[:seq_len], gx.reshape(-1)[:seq_len], gy.reshape(-1)[:seq_len], gz.reshape(-1)[:seq_len]],
            dim=-1,
        ),
        DIM_MASK_4D,
    )


def pack_texts_to_packet(
    texts: List[str],
    coords_mode: str = "1d_causal",
    routing_mode: str = "hard_exact",
    source_tag: str = "batch",
    max_len: int = 256,
    add_eos: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[SpacetimeBytePacket, torch.Tensor]:
    """Pack UTF-8 strings into a SpacetimeBytePacket + validity mask [B, T] (True for real bytes)."""
    seqs = []
    for s in texts:
        raw_s = s.encode("utf-8")
        cap = max_len - (1 if add_eos else 0)
        if len(raw_s) > cap:
            raw_s = raw_s[:cap]
            # Trim incomplete trailing UTF-8 continuation bytes cleanly
            while raw_s and (raw_s[-1] & 0xC0) == 0x80:
                raw_s = raw_s[:-1]
            if raw_s and raw_s[-1] >= 0xC0:
                raw_s = raw_s[:-1]
        b = list(raw_s)
        if add_eos:
            b.append(EOS_BYTE)
        if not b:
            b = [EOS_BYTE]
        seqs.append(b)
    T = max(len(x) for x in seqs)
    B = len(seqs)
    raw = torch.full((B, T), EOS_BYTE, dtype=torch.long, device=device)
    valid = torch.zeros((B, T), dtype=torch.bool, device=device)
    for i, seq in enumerate(seqs):
        raw[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        valid[i, : len(seq)] = True
    c1, dm = build_coords_4d(T, coords_mode=coords_mode, device=device)
    coords = c1.unsqueeze(0).expand(B, T, 4).contiguous()
    dim_mask = torch.tensor([dm], dtype=torch.bool, device=device).expand(B, 4).contiguous()
    return SpacetimeBytePacket(raw_bytes=raw, coords_4d=coords, dim_mask=dim_mask, routing_mode=routing_mode, source_tag=source_tag), valid


def write_jsonl(path: str, records: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            assert "logits" not in r and "token_logits" not in r, "Forbidden logits field!"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def compute_bpb_from_nll(nll_sum: float, num_bytes: int) -> float:
    return float(nll_sum / max(1.0, float(num_bytes) * float(np.log(2.0))))
