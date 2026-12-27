"""Tokenizer-free Byte-Patch (P=2) SUPERNOVA Ablation Model.

Zero 32K vocab, zero BPE, strictly parameter-matched (<= +/-0.10% of Arm 0 at 10M & 50M).
Groups consecutive raw bytes (b_{2k}, b_{2k+1}) into orthogonal half-projections
via FermatHarmonicCodec.encode(), mixes via learnable orthogonal Butterfly into
T/2 reversible FractalCognitiveCluster backbone steps, and decodes BOTH next bytes
causally using the exact FermatHarmonicCodec static basis + UTF-8 FSM mask:
  - b_{2k+1} predicted from (h_k, e(b_{2k}))   (strictly causal!)
  - b_{2k+2} predicted from h_k
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from supernova_models import (
    FastButterflyOrthogonal,
    FermatHarmonicCodec,
    FractalCognitiveCluster,
    LlamaBaselineTransformer,
    LlamaConfig,
    _ReversibleSegmentFn,
    get_parity_configs,
)
from tp2_parallel import count_unique_global_params, gather_from_tp, mark_sharded, tp_all_gather_nograd


class Patch2SupernovaModel(nn.Module):
    """Parameter-matched tokenizer-free P=2 byte-patch SUPERNOVA (2x faster backbone!)."""

    def __init__(
        self,
        num_nodes: int = 8,
        node_dim: int = 64,
        num_layers: int = 12,
        ffn_hidden: int = 808,
        mirror_every: int = 3,
        phi_max: float = 0.08,
        use_triton: bool = True,
        use_reversible: bool = True,
        rev_num_segments: int = 4,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_dim = node_dim
        self.D = num_nodes * node_dim
        self.half_d = self.D // 2
        self.num_layers = num_layers
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.H_local = num_nodes // tp_size
        self.use_reversible = use_reversible
        self.rev_num_segments = rev_num_segments

        self.codec = FermatHarmonicCodec(half_d=self.half_d, use_z2_potential=True, use_triton=use_triton)
        # Learnable orthogonal patch mixer (0 vocab overhead, O(D log D) params!)
        self.patch_mix = FastButterflyOrthogonal(self.D, init_scale=0.05, use_triton=use_triton)
        # Tiny causal intra-patch refinement for predicting odd byte b_{2k+1} from (h_k, w(b_{2k}))
        self.odd_proj = nn.Linear(self.D * 2, self.D, bias=False)
        nn.init.normal_(self.odd_proj.weight, std=0.02)
        # Even byte b_{2k+2} readout head (orthogonal residual projection)
        self.even_proj = nn.Linear(self.D, self.D, bias=False)
        nn.init.eye_(self.even_proj.weight)

        self.clusters = nn.ModuleList([
            FractalCognitiveCluster(
                num_nodes=num_nodes,
                node_dim=node_dim,
                ffn_hidden=ffn_hidden,
                use_mirror=(l % mirror_every == 0),
                phi_max=phi_max,
                E_scale=float(self.half_d),
                use_triton=use_triton,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=tp_group,
            )
            for l in range(num_layers)
        ])

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, node_dim, 2, dtype=torch.float32) / node_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _get_rope_cos_sin(self, Tp: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(Tp, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        return torch.cos(freqs).view(1, 1, Tp, -1).to(dtype=dtype), torch.sin(freqs).view(1, 1, Tp, -1).to(dtype=dtype)

    def forward(
        self,
        byte_ids: torch.Tensor,
        utf8_s_in: torch.Tensor,
        utf8_s_target: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        temp_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Input shape (B, T) where T is even.

        For patch k covering input pair (b_{2k}, b_{2k+1}) targeting (b_{2k+1}, b_{2k+2}):
          - Backbone state h_k is produced causally from patches 0..k-1 (so it sees up to b_{2k-1})!
          - Even target b_{2k} (Wait: shift by 1 so standard targets = [b_1, b_2, ..., b_T]):
            Actually, input b_{0..T-1} and target b_{1..T}:
            Patch k feeds pair (b_{2k}, b_{2k+1}) -> backbone outputs h_k (strictly sees bytes <= 2k+1).
            * Predicts target b_{2k+2} (pos 2k+1 in targets) from even_proj(h_k).
            * Predicts target b_{2k+3} (pos 2k+2 in targets) from odd_proj([h_k, w(b_{2k+2})]).
            * For pos 0 (target b_1 from b_0 alone): predicted from odd_proj([0, w(b_0)])!
          100% strictly causal with ZERO future leakage!
        """
        B, T = byte_ids.shape
        assert T % 2 == 0, f"Patch2 expects even sequence length, got {T}"
        Tp = T // 2

        w_all = self.codec.encode(byte_ids, utf8_s=utf8_s_in)  # (B, T, D)
        # Concatenate even/odd half projections into (B, Tp, D)
        w_even = w_all[:, 0::2, :self.half_d]
        w_odd = w_all[:, 1::2, :self.half_d]
        patch_wave = self.patch_mix.forward(torch.cat([w_even, w_odd], dim=-1))

        X_p_full = patch_wave.view(B, Tp, self.num_nodes, self.node_dim)
        start = self.tp_rank * self.H_local
        X_p = X_p_full[:, :, start:start + self.H_local, :].contiguous()
        X_m = 0.5 * torch.flip(X_p, dims=[-1])

        use_amp = torch.is_autocast_enabled("cuda") if hasattr(torch, "is_autocast_enabled") else False
        amp_dt = torch.get_autocast_dtype("cuda") if use_amp else X_p.dtype
        rope_cs = self._get_rope_cos_sin(Tp, X_p.device, amp_dt if use_amp else X_p.dtype)

        if self.use_reversible and self.training and torch.is_grad_enabled():
            L = len(self.clusters)
            n_seg = max(1, min(self.rev_num_segments, L))
            seg_sz = max(1, math.ceil(L / n_seg))
            for s_i in range(0, L, seg_sz):
                seg = list(self.clusters[s_i:min(L, s_i + seg_sz)])
                seg_params = [p for b in seg for p in b.parameters()]
                X_p, X_m = _ReversibleSegmentFn.apply(
                    X_p, X_m, seg, None, rope_cs, use_amp, amp_dt, *seg_params
                )
        else:
            for blk in self.clusters:
                X_p, X_m = blk(X_p, X_m, rope_cos_sin=rope_cs)

        if self.tp_size > 1:
            if torch.is_grad_enabled():
                h_full = gather_from_tp(X_p, dim=2, tp_group=self.tp_group)
            else:
                h_full = tp_all_gather_nograd(X_p, dim=2, tp_group=self.tp_group)
        else:
            h_full = X_p
        h_k = h_full.reshape(B, Tp, self.D)  # h_k sees up to byte 2k+1

        # Build strictly causal decode wave for targets[0..T-1] (= bytes 1..T):
        #   - Target idx 0 (byte 1): from [zeros, w(byte 0)]
        #   - Target idx 2k+1 (byte 2k+2, even byte): from even_proj(h_k)  (k=0..Tp-1)
        #   - Target idx 2k+2 (byte 2k+3, odd byte): from odd_proj([h_k, w(byte 2k+2)])  (k=0..Tp-2)
        even_waves = self.even_proj(h_k)  # (B, Tp, D) -> predicts targets 1, 3, ..., T-1
        z0 = torch.zeros((B, 1, self.D), device=h_k.device, dtype=h_k.dtype)
        h_for_odd = torch.cat([z0, h_k[:, :-1, :]], dim=1)  # (B, Tp, D) -> aligned with byte_ids[:, 0::2]
        odd_waves = self.odd_proj(torch.cat([h_for_odd, w_all[:, 0::2, :]], dim=-1))  # predicts targets 0, 2, ..., T-2

        out_wave = torch.empty((B, T, self.D), device=h_k.device, dtype=h_k.dtype)
        out_wave[:, 0::2, :] = odd_waves
        out_wave[:, 1::2, :] = even_waves

        logits, _ = self.codec.decode_logits(
            out_wave,
            utf8_s=utf8_s_target,
            is_utf8_text=is_utf8_text,
            apply_utf8_mask=apply_utf8_mask,
        )
        return logits

    def compute_loss(
        self,
        byte_ids: torch.Tensor,
        targets: torch.Tensor,
        utf8_s_in: torch.Tensor,
        utf8_s_target: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(byte_ids, utf8_s_in, utf8_s_target, is_utf8_text, apply_utf8_mask)
        loss = F.cross_entropy(logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        return loss, logits


def build_patch2_parity(
    scale: str = "10m",
    use_triton: bool = True,
    use_reversible: bool = True,
    tp_size: int = 1,
    tp_rank: int = 0,
    tp_group=None,
) -> Patch2SupernovaModel:
    """Build parameter-matched Patch-2 model (<= +/-0.10% of Arm 0)."""
    base = get_parity_configs(scale=scale, use_triton=use_triton, tp_size=1, tp_rank=0)
    target = base["arm0"]["target_params"]
    num_nodes = 8 if scale in ("10m", "50m") else 16
    node_dim = 32 if scale == "10m" else 64
    num_layers = 12 if scale in ("10m", "50m") else 16
    mirror_every = 3 if scale in ("10m", "50m") else 4
    lo, hi = 16, 4096
    best_f, best_diff = lo, 10**18
    while lo <= hi:
        mid = max(2, (((lo + hi) // 2) // 2) * 2)
        m = Patch2SupernovaModel(num_nodes=num_nodes, node_dim=node_dim, num_layers=num_layers, ffn_hidden=mid,
                                 mirror_every=mirror_every, use_triton=use_triton, tp_size=1, tp_rank=0)
        n = count_unique_global_params(m, 1)
        if abs(n - target) < best_diff:
            best_diff = abs(n - target)
            best_f = mid
        if n < target:
            lo = mid + 2
        elif n > target:
            hi = mid - 2
        else:
            break
    return Patch2SupernovaModel(
        num_nodes=num_nodes, node_dim=node_dim, num_layers=num_layers, ffn_hidden=best_f,
        mirror_every=mirror_every, phi_max=min(0.08, 0.96 / num_layers),
        use_triton=use_triton, use_reversible=use_reversible, rev_num_segments=4,
        tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
    )
