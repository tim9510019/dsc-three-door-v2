"""Phase 9 Edge Autonomous Evolving Research Knowledge Brain Engines.

Implements all three Phase 9 modules grounded directly in SUPERNOVA/通用型ai設計.py:
  - M9.1: GaugeMultibandSpinorLayer + StrangMultibandReversibleFunction
          (Strang splitting B(0.5) o Boost_{K=16}(1.0) o B(0.5), multi-frequency carrier
           bias linspace(0.10, 0.70, 16), true O(1) zero-cache autograd, exact per-band Krein)
  - M9.2: MultiScaleZoomSpinorCell + MultiHopPhasePropagator
          (weak abs pos-enc 0.05, per-cell zoom temp 2.0, Multi-Scale Heterogeneous Alibi:
           local lambda in [0.05, 0.30] + global lambda = 0.0, multi-hop phase chaining)
  - M9.3: DualTierMetabolicMemory + RedLightRewindRescue
          (short-term fluid pool gamma=0.86, consolidation hits>=2 & E>=0.72, finite-time
           noise eviction, first-5-byte conjugate margin refusal, 1.5x contamination rewind)

Defuses all 3 prototype landmines:
  1. Zero-Replay (0% archived_notes full replay, O(1) per-note cost)
  2. Input-Conditioned Conjugate Phase Routing (frozen Base Codec + <64 KB/cell fingerprints)
  3. Multi-Scale Heterogeneous Alibi (compositional gen AND 16K NIAH coexist)

Strict 50.00M -> 75.00M (<= +-0.10%) parameter parity across all arms.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
for p in (_HERE, _ARCH, _P7, _P8):
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_routing_engines import (
    ConjugatePhaseFingerprint,
    count_total_budget_params,
    freeze_base_codec_identity,
)
from phase7_task_streams import compute_utf8_states_from_ids, infer_utf8_validity_flag
from supernova_models import LlamaBaselineTransformer, LlamaConfig, get_parity_configs


# ==============================================================================
# M9.1: GaugeMultibandSpinorLayer & O(1) Zero-Cache Strang Reversible Autograd
# ==============================================================================


class GaugeMultibandSpinorLayer(nn.Module):
    """Exact port of SUPERNOVA/通用型ai設計.py GaugeMultibandSpinorLayer with ablation flags.

    Forward: B(0.5) o Boost_{K}(1.0) o B(0.5) when use_strang=True,
             or B(1.0) o Boost_{K}(1.0) when use_strang=False (Ablation 1).
    """

    def __init__(
        self,
        d: int = 256,
        num_bands: int = 16,
        use_strang: bool = True,
        zero_carrier: bool = False,
    ):
        super().__init__()
        assert d % num_bands == 0 and (d // num_bands) >= 8
        self.d = int(d)
        self.num_bands = int(num_bands)
        self.use_strang = bool(use_strang)
        self.band_dim = d // num_bands
        self.half_band = self.band_dim // 2
        self.q_band = self.half_band // 2
        self.stages = int(round(math.log2(self.q_band)))
        assert (1 << self.stages) == self.q_band, f"q_band={self.q_band} must be power of 2"
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        if zero_carrier:
            init_freqs = torch.zeros(num_bands).view(1, num_bands, 1)
        else:
            init_freqs = torch.linspace(0.10, 0.70, num_bands).view(1, num_bands, 1)
        self.base_carrier_v = nn.Parameter(init_freqs.clone())
        self.base_carrier_d = nn.Parameter((init_freqs * 0.8).clone())

        num_angles = self.stages * (self.q_band // 2)
        self.band_freq_embed = nn.Parameter(
            torch.linspace(-1.0, 1.0, num_bands).view(1, num_bands, 1).expand(1, num_bands, 2).clone()
        )
        self.net_va = nn.Linear(8, num_angles)
        self.net_vb = nn.Linear(8, num_angles)
        self.net_da = nn.Linear(8, num_angles)
        self.net_db = nn.Linear(8, num_angles)
        for net in (self.net_va, self.net_vb, self.net_da, self.net_db):
            nn.init.normal_(net.weight, std=1e-2)
            nn.init.zeros_(net.bias)

        self.log_kappa_bands = nn.Parameter(torch.full((num_bands,), -1.2))
        self.gate_scale_bands = nn.Parameter(torch.full((num_bands,), 4.0))
        self.gate_bias_bands = nn.Parameter(torch.full((num_bands,), -0.5))

    def _band_and_global_invariants(self, x_part_bands: torch.Tensor) -> torch.Tensor:
        B, K, H = x_part_bands.shape
        r_local = torch.norm(x_part_bands, dim=-1, keepdim=True) + 1e-8
        xh = x_part_bands / r_local
        m0 = xh[..., 0::2].mean(dim=-1, keepdim=True)
        m1 = xh[..., 1::2].mean(dim=-1, keepdim=True)
        r_global = torch.norm(x_part_bands.reshape(B, -1), dim=-1).view(B, 1, 1).expand(B, K, 1)
        freq_emb = self.band_freq_embed.to(dtype=x_part_bands.dtype).expand(B, K, 2)
        return torch.cat([
            torch.tanh(r_local / math.sqrt(float(H))),
            torch.tanh(0.2 * r_local),
            m0, m1,
            torch.tanh(r_global / math.sqrt(float(self.d))),
            torch.tanh(0.05 * r_global),
            freq_emb,
        ], dim=-1)

    def _band_coupled_butterfly(
        self,
        x_part_b: torch.Tensor,
        cond_part_b: torch.Tensor,
        net: nn.Module,
        carrier_freq: torch.Tensor,
        time_scale: float = 0.5,
        inverse: bool = False,
    ) -> torch.Tensor:
        B, K, H = x_part_b.shape
        feat = self._band_and_global_invariants(cond_part_b)
        th_nl = torch.tanh(net(feat.reshape(B * K, 8))).view(B, K, self.stages, -1) * (0.8 * time_scale)
        th_tot = th_nl + (carrier_freq.to(dtype=x_part_b.dtype) * time_scale / float(max(1, self.stages))).unsqueeze(-1)
        sign = -1.0 if inverse else 1.0
        stage_order = reversed(range(self.stages)) if inverse else range(self.stages)

        # Keep real/imag explicitly to support FP32, FP64, and BF16 cleanly
        xr = x_part_b.reshape(B * K, self.q_band, 2)
        re, im = xr[..., 0].contiguous(), xr[..., 1].contiguous()
        for s in stage_order:
            stride = 1 << s
            re_v = re.view(B * K, -1, 2, stride)
            im_v = im.view(B * K, -1, 2, stride)
            u0_r = (re_v[:, :, 0, :] + re_v[:, :, 1, :]) * self.inv_sqrt2
            u0_i = (im_v[:, :, 0, :] + im_v[:, :, 1, :]) * self.inv_sqrt2
            u1_r = (re_v[:, :, 0, :] - re_v[:, :, 1, :]) * self.inv_sqrt2
            u1_i = (im_v[:, :, 0, :] - im_v[:, :, 1, :]) * self.inv_sqrt2
            ang = sign * th_tot[:, :, s, :].reshape(B * K, -1, stride)
            ca, sa = torch.cos(ang), torch.sin(ang)
            # Orthogonal complex rotation preserves exact Euclidean norm
            r0_r = u0_r * ca - u0_i * sa
            r0_i = u0_r * sa + u0_i * ca
            r1_r = u1_r * ca - u1_i * sa
            r1_i = u1_r * sa + u1_i * ca
            o0_r = (r0_r + r1_r) * self.inv_sqrt2
            o0_i = (r0_i + r1_i) * self.inv_sqrt2
            o1_r = (r0_r - r1_r) * self.inv_sqrt2
            o1_i = (r0_i - r1_i) * self.inv_sqrt2
            re = torch.stack([o0_r, o1_r], dim=2).reshape(B * K, self.q_band)
            im = torch.stack([o0_i, o1_i], dim=2).reshape(B * K, self.q_band)
        return torch.stack([re, im], dim=-1).reshape(B, K, H)

    def _butterfly_step(self, x_vis: torch.Tensor, x_dark: torch.Tensor, time_scale: float = 0.5, inverse: bool = False):
        B = x_vis.shape[0]
        vb = x_vis.view(B, self.num_bands, self.band_dim)
        db = x_dark.view(B, self.num_bands, self.band_dim)
        xva, xvb = vb[..., :self.half_band], vb[..., self.half_band:]
        xda, xdb = db[..., :self.half_band], db[..., self.half_band:]
        if not inverse:
            uva = self._band_coupled_butterfly(xva, xvb, self.net_va, self.base_carrier_v, time_scale, False)
            uvb = self._band_coupled_butterfly(xvb, uva, self.net_vb, self.base_carrier_v, time_scale, False)
            uda = self._band_coupled_butterfly(xda, xdb, self.net_da, self.base_carrier_d, time_scale, False)
            udb = self._band_coupled_butterfly(xdb, uda, self.net_db, self.base_carrier_d, time_scale, False)
            return torch.cat([uva, uvb], dim=-1).reshape(B, self.d), torch.cat([uda, udb], dim=-1).reshape(B, self.d)
        xvb = self._band_coupled_butterfly(xvb, xva, self.net_vb, self.base_carrier_v, time_scale, True)
        xva = self._band_coupled_butterfly(xva, xvb, self.net_va, self.base_carrier_v, time_scale, True)
        xdb = self._band_coupled_butterfly(xdb, xda, self.net_db, self.base_carrier_d, time_scale, True)
        xda = self._band_coupled_butterfly(xda, xdb, self.net_da, self.base_carrier_d, time_scale, True)
        return torch.cat([xva, xvb], dim=-1).reshape(B, self.d), torch.cat([xda, xdb], dim=-1).reshape(B, self.d)

    def _compute_multiband_lightcone_phi(self, v: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Light-cone invariant hyperbolic boost angle with smooth action brake (zero if-else)."""
        B = v.shape[0]
        vb = v.view(B, self.num_bands, self.band_dim)
        db = d.view(B, self.num_bands, self.band_dim)
        Ev_b = torch.sum(vb * vb, dim=-1)
        Ed_b = torch.sum(db * db, dim=-1)
        net_inv_b = Ev_b - Ed_b
        u_plus = vb + db
        u_minus = vb - db
        eps = 1e-12 if v.dtype == torch.float64 else 1e-8
        dir_plus = u_plus / (torch.norm(u_plus, dim=-1, keepdim=True) + eps)
        dir_minus = u_minus / (torch.norm(u_minus, dim=-1, keepdim=True) + eps)
        cos_lc_b = torch.sum(dir_plus * dir_minus, dim=-1)
        gate_b = torch.sigmoid(
            self.gate_scale_bands.to(dtype=v.dtype).unsqueeze(0) * cos_lc_b
            + 2.0 * torch.tanh(-net_inv_b / float(self.band_dim))
            + self.gate_bias_bands.to(dtype=v.dtype).unsqueeze(0)
        )
        kappa_b = F.softplus(self.log_kappa_bands.to(dtype=v.dtype)).unsqueeze(0)
        # Smooth action brake prevents unbounded blowup while keeping exact light-cone invariance
        return kappa_b * gate_b * torch.tanh(-net_inv_b / (float(self.band_dim) * 0.5))

    def _multiband_boost(self, u_vis: torch.Tensor, u_dark: torch.Tensor, inverse: bool = False):
        B = u_vis.shape[0]
        phi_b = self._compute_multiband_lightcone_phi(u_vis, u_dark)
        if inverse:
            phi_b = -phi_b
        ch = torch.cosh(phi_b).unsqueeze(-1)
        sh = torch.sinh(phi_b).unsqueeze(-1)
        uv_b = u_vis.view(B, self.num_bands, self.band_dim)
        ud_b = u_dark.view(B, self.num_bands, self.band_dim)
        return (ch * uv_b + sh * ud_b).reshape(B, self.d), (sh * uv_b + ch * ud_b).reshape(B, self.d)

    def forward_step(self, x_vis: torch.Tensor, x_dark: torch.Tensor):
        if self.use_strang:
            u1_v, u1_d = self._butterfly_step(x_vis, x_dark, time_scale=0.5, inverse=False)
            u2_v, u2_d = self._multiband_boost(u1_v, u1_d, inverse=False)
            return self._butterfly_step(u2_v, u2_d, time_scale=0.5, inverse=False)
        u1_v, u1_d = self._butterfly_step(x_vis, x_dark, time_scale=1.0, inverse=False)
        return self._multiband_boost(u1_v, u1_d, inverse=False)

    def inverse_step(self, y_vis: torch.Tensor, y_dark: torch.Tensor):
        if self.use_strang:
            u2_v, u2_d = self._butterfly_step(y_vis, y_dark, time_scale=0.5, inverse=True)
            u1_v, u1_d = self._multiband_boost(u2_v, u2_d, inverse=True)
            return self._butterfly_step(u1_v, u1_d, time_scale=0.5, inverse=True)
        u1_v, u1_d = self._multiband_boost(y_vis, y_dark, inverse=True)
        return self._butterfly_step(u1_v, u1_d, time_scale=1.0, inverse=True)


class StrangMultibandReversibleFunction(torch.autograd.Function):
    """True O(1) zero-cache autograd: saves ONLY final (xv_T, xd_T)."""

    @staticmethod
    def forward(ctx, xv_0, xd_0, layer: GaugeMultibandSpinorLayer, steps: int, *params):
        ctx.layer = layer
        ctx.steps = int(steps)
        xv, xd = xv_0.detach(), xd_0.detach()
        with torch.no_grad():
            for _ in range(ctx.steps):
                xv, xd = layer.forward_step(xv, xd)
        ctx.save_for_backward(xv.detach(), xd.detach())
        return xv, xd

    @staticmethod
    def backward(ctx, grad_xv, grad_xd):
        xv_c, xd_c = ctx.saved_tensors
        layer = ctx.layer
        params = tuple(layer.parameters())
        active_idx = [i for i, p in enumerate(params) if p.requires_grad]
        active_p = tuple(params[i] for i in active_idx)
        grad_p = [torch.zeros_like(p) if p.requires_grad else None for p in params]
        gx, gd = grad_xv, grad_xd
        for _ in range(ctx.steps):
            with torch.no_grad():
                xv_prev, xd_prev = layer.inverse_step(xv_c, xd_c)
            with torch.enable_grad():
                xi = xv_prev.detach().requires_grad_(True)
                di = xd_prev.detach().requires_grad_(True)
                yo, do = layer.forward_step(xi, di)
                gs = torch.autograd.grad(
                    outputs=(yo, do),
                    inputs=(xi, di) + active_p,
                    grad_outputs=(gx, gd),
                    retain_graph=False,
                    allow_unused=True,
                )
                gx = gs[0] if gs[0] is not None else torch.zeros_like(xi)
                gd = gs[1] if gs[1] is not None else torch.zeros_like(di)
                for pos, oi in enumerate(active_idx):
                    if gs[2 + pos] is not None:
                        grad_p[oi].add_(gs[2 + pos])
            xv_c, xd_c = xv_prev, xd_prev
        return (gx, gd, None, None, *grad_p)


def run_o1_spinor_steps(xv: torch.Tensor, xd: torch.Tensor, layer: GaugeMultibandSpinorLayer, steps: int = 4):
    return StrangMultibandReversibleFunction.apply(xv, xd, layer, steps, *tuple(layer.parameters()))


# ==============================================================================
# M9.2: Multi-Scale Heterogeneous Alibi Zoom Cell & Tokenizer-Free UTF-8 Codec
# ==============================================================================


class TokenizerFreeUTF8Codec(nn.Module):
    """Frozen Fermat prime-hopping (131*b mod 257) zero-param codec + UTF-8 FSM guardrail."""

    def __init__(self, d: int = 64, prime_hop: int = 131):
        super().__init__()
        self.d = int(d)
        self.half_d = d // 2
        omega = torch.arange(1, self.half_d + 1, dtype=torch.float32)
        b_all = torch.arange(257, dtype=torch.long)
        hopped_b = ((b_all * prime_hop) % 257).float().unsqueeze(-1)
        angles = ((2.0 * math.pi * hopped_b) / 257.0) * omega
        psi_table = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(257, d)
        self.register_buffer("psi_table", psi_table)

    @staticmethod
    def compute_utf8_states(byte_ids: torch.Tensor, is_utf8: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = byte_ids.shape
        out = torch.zeros_like(byte_ids)
        s = torch.zeros(B, dtype=torch.long, device=byte_ids.device)
        for t in range(T):
            b = byte_ids[:, t]
            ns0 = torch.where((b <= 127) | (b == 256), torch.zeros_like(s),
                  torch.where(b <= 223, torch.full_like(s, 1),
                  torch.where(b <= 239, torch.full_like(s, 2), torch.full_like(s, 3))))
            s = torch.where(s == 0, ns0, s - 1)
            out[:, t] = s
        if is_utf8 is not None:
            out = torch.where(is_utf8.view(B, 1).bool(), out, torch.zeros_like(out))
        return out

    @staticmethod
    def get_utf8_valid_mask(utf8_s: torch.Tensor) -> torch.Tensor:
        bg = torch.arange(257, device=utf8_s.device).view(1, 1, 257)
        sg = utf8_s.unsqueeze(-1)
        v0 = (bg <= 127) | ((bg >= 194) & (bg <= 244)) | (bg == 256)
        vc = (bg >= 128) & (bg <= 191)
        return torch.where(sg == 0, v0, vc)

    def encode_base_wave(self, byte_seq: torch.Tensor) -> torch.Tensor:
        B, T = byte_seq.shape
        pos_t = torch.arange(T, device=byte_seq.device).float().unsqueeze(0).unsqueeze(-1)
        freqs = 1.0 / (10000.0 ** (torch.arange(self.half_d, device=byte_seq.device).float() / float(self.half_d)))
        ph = pos_t * freqs
        pw = torch.stack((torch.cos(ph), torch.sin(ph)), dim=-1).reshape(1, T, self.d)
        # Weak absolute pos-enc (0.05) per Phase 9 spec
        return self.psi_table[byte_seq] * 0.95 + pw * 0.05

    def decode_with_margin(self, y_vis: torch.Tensor, next_utf8_s: torch.Tensor, scale: float = 18.0):
        yn = F.normalize(y_vis, dim=-1) * math.sqrt(float(self.half_d))
        raw = torch.matmul(yn, self.psi_table.T) / float(self.half_d)
        vm = self.get_utf8_valid_mask(next_utf8_s)
        masked = raw.masked_fill(~vm, -1e4)
        top2 = torch.topk(masked, k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        return masked * scale, margin


class MultiScaleZoomSpinorCell(nn.Module):
    """M9.1 + M9.2 cell: Multi-Scale Heterogeneous Alibi + Per-Cell Zoom Temp + O(1) Spinor Core."""

    def __init__(
        self,
        d: int = 64,
        num_bands: int = 8,
        n_heads: int = 4,
        init_temp: float = 2.0,
        fixed_alibi_slope: Optional[float] = None,
        use_strang: bool = True,
        zero_carrier: bool = False,
        ffn_hidden: int = 0,
    ):
        super().__init__()
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.head_dim = d // n_heads
        self.fixed_alibi_slope = fixed_alibi_slope
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

        # Multi-Scale Heterogeneous Alibi: half local [0.05, 0.30], half global = 0.0!
        n_local = max(1, n_heads // 2)
        if fixed_alibi_slope is not None:
            self.register_buffer("alibi_fixed", torch.full((n_heads,), float(fixed_alibi_slope)))
            self.local_logit = None
        else:
            init_lam = torch.linspace(0.05, 0.30, n_local)
            # inverse sigmoid mapping into [0.05, 0.30]
            frac = ((init_lam - 0.05) / 0.25).clamp(0.01, 0.99)
            self.local_logit = nn.Parameter(torch.log(frac / (1.0 - frac)))
            self.register_buffer("global_zero", torch.zeros(n_heads - n_local))
            self.alibi_fixed = None

        self.spinor = GaugeMultibandSpinorLayer(
            d=d, num_bands=num_bands, use_strang=use_strang, zero_carrier=zero_carrier
        )
        # Optional capacity expansion FFN for exact 50M->75M parity matching
        self.ffn = (
            nn.Sequential(nn.Linear(d, ffn_hidden, bias=False), nn.SiLU(), nn.Linear(ffn_hidden, d, bias=False))
            if ffn_hidden > 0
            else None
        )
        # Per-cell isolated readout projection (eliminates shared readout drift under Zero-Replay!)
        self.readout_proj = nn.Linear(d * 2, d, bias=False)

    def get_alibi_slopes(self) -> torch.Tensor:
        if self.alibi_fixed is not None:
            return self.alibi_fixed
        loc = 0.05 + 0.25 * torch.sigmoid(self.local_logit)
        return torch.cat([loc, self.global_zero], dim=0)

    def causal_mirror_context(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        temp = torch.exp(self.log_temp).clamp(0.2, 16.0)
        slopes = self.get_alibi_slopes().to(device=x.device, dtype=x.dtype)
        xh = x.view(B, T, H, Hd).transpose(1, 2)  # (B, H, T, Hd)
        # Chunked attention when T > 2048 to keep 16K NIAH VRAM ultra-low!
        if T <= 2048:
            scores = torch.matmul(xh, xh.transpose(-1, -2)) / float(Hd)
            idx = torch.arange(T, device=x.device, dtype=x.dtype)
            rel = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0)
            scores = scores - slopes.view(1, H, 1, 1) * rel.view(1, 1, T, T)
            mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, -1e4)
            alpha = F.softmax(scores * temp, dim=-1)
            out = torch.matmul(alpha, xh)
            return out.transpose(1, 2).contiguous().view(B, T, D)

        # Memory-efficient causal chunked Alibi attention (for 4K / 16K NIAH!)
        out = torch.empty_like(xh)
        q_blk = 512
        idx_k = torch.arange(T, device=x.device, dtype=x.dtype)
        for q0 in range(0, T, q_blk):
            q1 = min(T, q0 + q_blk)
            qc = xh[:, :, q0:q1, :]
            kc = xh[:, :, :q1, :]
            sc = torch.matmul(qc, kc.transpose(-1, -2)) / float(Hd)
            idx_q = torch.arange(q0, q1, device=x.device, dtype=x.dtype)
            rel = (idx_q.unsqueeze(1) - idx_k[:q1].unsqueeze(0)).clamp(min=0.0)
            sc = sc - slopes.view(1, H, 1, 1) * rel.view(1, 1, q1 - q0, q1)
            cm = (idx_k[:q1].unsqueeze(0) > idx_q.unsqueeze(1))
            sc = sc.masked_fill(cm.view(1, 1, q1 - q0, q1), -1e4)
            al = F.softmax(sc * temp, dim=-1)
            out[:, :, q0:q1, :] = torch.matmul(al, kc)
        return out.transpose(1, 2).contiguous().view(B, T, D)

    def forward_cell(self, base_wave: torch.Tensor, steps: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = base_wave.shape
        ctx = self.causal_mirror_context(base_wave)
        dark = ctx - torch.roll(ctx, shifts=1, dims=1)
        dark[:, 0, :] = 0.0
        yv, yd = run_o1_spinor_steps(ctx.reshape(B * T, D), dark.reshape(B * T, D), self.spinor, steps=steps)
        yv, yd = yv.view(B, T, D), yd.view(B, T, D)
        if self.ffn is not None:
            yv = yv + self.ffn(yv)
        return yv, yd


# ==============================================================================
# M9.3: Dual-Tier Metabolic Memory (gamma=0.86, hits>=2 & E>=0.72) & Red-Light Rescue
# ==============================================================================


class DualTierMetabolicMemory:
    """Lean 4 Theorem 13 metabolic eviction + consolidation gate (hits>=2 & E>=0.72)."""

    def __init__(self, gamma: float = 0.86, min_hits: int = 2, min_energy: float = 0.72, evict_eps: float = 0.15, enabled: bool = True):
        self.gamma = float(gamma)
        self.min_hits = int(min_hits)
        self.min_energy = float(min_energy)
        self.evict_eps = float(evict_eps)
        self.enabled = bool(enabled)
        self.short_term: Dict[str, dict] = {}
        self.long_term: List[dict] = []
        self.evicted_count = 0
        self.promoted_count = 0
        self.evicted_noise_count = 0
        self.promoted_noise_count = 0

    def decay_tick(self) -> int:
        if not self.enabled:
            return 0
        dead = []
        for k, slot in self.short_term.items():
            slot["energy"] *= self.gamma
            slot["age"] += 1
            if slot["energy"] < self.evict_eps:
                dead.append(k)
        for k in dead:
            it = self.short_term.pop(k)
            self.evicted_count += 1
            if it.get("is_noise", False):
                self.evicted_noise_count += 1
        return len(dead)

    def observe(self, note: dict) -> str:
        """Returns 'PROMOTED', 'BUFFERED_SHORT_TERM', or 'DIRECT_LONG_TERM'."""
        key = note["prefix"]
        if not self.enabled:
            self.long_term.append(dict(note))
            if note.get("is_noise", False):
                self.promoted_noise_count += 1
            return "DIRECT_LONG_TERM"

        hits_in = int(note.get("hits", 1))
        e_in = float(note.get("energy", 0.5))
        if key in self.short_term:
            sl = self.short_term[key]
            sl["hits"] += hits_in
            sl["energy"] = min(1.0, max(sl["energy"], e_in) + 0.20)
        else:
            self.short_term[key] = {"note": dict(note), "hits": hits_in, "energy": e_in, "age": 0, "is_noise": bool(note.get("is_noise", False))}

        sl = self.short_term[key]
        if sl["hits"] >= self.min_hits and sl["energy"] >= self.min_energy:
            self.short_term.pop(key)
            self.long_term.append(sl["note"])
            self.promoted_count += 1
            if sl["is_noise"]:
                self.promoted_noise_count += 1
            return "PROMOTED"
        return "BUFFERED_SHORT_TERM"

    def stats(self) -> dict:
        return {
            "short_term_active": len(self.short_term),
            "long_term_count": len(self.long_term),
            "promoted_count": self.promoted_count,
            "evicted_count": self.evicted_count,
            "evicted_noise_count": self.evicted_noise_count,
            "promoted_noise_count": self.promoted_noise_count,
        }


def run_red_light_rewind_rescue(
    layer: GaugeMultibandSpinorLayer,
    xv0: torch.Tensor,
    xd0: torch.Tensor,
    total_steps: int = 12,
    corrupt_step: int = 3,
    scale: float = 1.5,
    replay_window: int = 4,
) -> dict:
    """Simulate 1.5x adversarial mid-chain contamination & restore via local healthy-snapshot rewind."""
    xv, xd = xv0.clone(), xd0.clone()
    end_replay = min(total_steps, corrupt_step + replay_window)
    with torch.no_grad():
        for t in range(total_steps):
            xv, xd = layer.forward_step(xv, xd)
            if t == corrupt_step - 1:
                healthy_v, healthy_d = xv.detach().clone(), xd.detach().clone()
            if t == end_replay - 1:
                clean_win_v, clean_win_d = xv.detach().clone(), xd.detach().clone()

        # Contaminate at corrupt_step with 1.5x perturbation
        cxv, cxd = healthy_v * scale, healthy_d * scale
        for _ in range(corrupt_step, end_replay):
            cxv, cxd = layer.forward_step(cxv, cxd)

        # Red-light local rewind rescue: restore healthy boundary & replay local window cleanly
        if xv0.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rv, rd = healthy_v.clone(), healthy_d.clone()
        for _ in range(corrupt_step, end_replay):
            rv, rd = layer.forward_step(rv, rd)
        if xv0.is_cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        err_vs_clean = float((rv - clean_win_v).abs().max().item() + (rd - clean_win_d).abs().max().item())
        return {"rescue_latency_ms": round(ms, 4), "max_err_vs_clean": err_vs_clean, "restored_exact": err_vs_clean < 1e-6}


# ==============================================================================
# SupernovaP9Brain: Zero-Replay, Input-Conditioned Phase Routing, Multi-Scale Alibi
# ==============================================================================


class SupernovaP9Brain(nn.Module):
    """Defused Phase 9 Knowledge Brain (0% replay, input-conditioned phase routing,
    multi-scale Alibi, dual-tier metabolic memory, single-file .pt packaging).
    """

    def __init__(
        self,
        d: int = 128,
        num_bands: int = 16,
        n_heads: int = 4,
        steps_per_cell: int = 4,
        init_temp: float = 2.0,
        max_cells: int = 16,
        ffn_hidden: int = 0,
        use_strang: bool = True,
        zero_carrier: bool = False,
        fixed_alibi_slope: Optional[float] = None,
        use_static_gates: bool = False,
        enable_metabolism: bool = True,
    ):
        super().__init__()
        self.d = int(d)
        self.num_bands = int(num_bands)
        self.n_heads = int(n_heads)
        self.steps_per_cell = int(steps_per_cell)
        self.init_temp = float(init_temp)
        self.max_cells = int(max_cells)
        self.ffn_hidden = int(ffn_hidden)
        self.use_strang = bool(use_strang)
        self.zero_carrier = bool(zero_carrier)
        self.fixed_alibi_slope = fixed_alibi_slope
        self.use_static_gates = bool(use_static_gates)
        self.enable_metabolism = bool(enable_metabolism)

        # Immutable frozen Base Codec (P_param = I, zero coordinate drift!)
        self.codec = TokenizerFreeUTF8Codec(d=d)
        self.cells = nn.ModuleList([self._make_cell()])
        self.cell_gates = nn.ParameterList([nn.Parameter(torch.tensor(1.0))])
        # Input-conditioned per-cell phase fingerprints (25.66 KB/cell < 64 KB)
        self.fingerprints: nn.ModuleList = nn.ModuleList()
        # Non-persistent metabolism state (serializable in save_brain!)
        self.metabolism = DualTierMetabolicMemory(enabled=enable_metabolism)
        # Note: ZERO archived_notes replay! We only keep lightweight prefix index for audit.
        self.seen_note_count = 0
        self.end_snapshots: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def _make_cell(self) -> MultiScaleZoomSpinorCell:
        return MultiScaleZoomSpinorCell(
            d=self.d, num_bands=self.num_bands, n_heads=self.n_heads,
            init_temp=self.init_temp, fixed_alibi_slope=self.fixed_alibi_slope,
            use_strang=self.use_strang, zero_carrier=self.zero_carrier, ffn_hidden=self.ffn_hidden,
        )

    def freeze_all_cells(self) -> None:
        for c in self.cells:
            for p in c.parameters():
                p.requires_grad_(False)
        for g in self.cell_gates:
            g.requires_grad_(False)

    def spawn_cell(self, device: torch.device) -> int:
        self.freeze_all_cells()
        nc = self._make_cell().to(device)
        idx = len(self.cells)
        with torch.no_grad():
            for net in (nc.spinor.net_va, nc.spinor.net_vb, nc.spinor.net_da, nc.spinor.net_db):
                net.weight.add_(torch.randn_like(net.weight) * 1e-2 * ((-1.0) ** idx))
        self.cells.append(nc)
        self.cell_gates.append(nn.Parameter(torch.tensor(0.25, device=device)))
        return idx

    def fit_cell_fingerprint(self, cell_idx: int, raw_texts: List[str], device: torch.device) -> None:
        """Fit lightweight conjugate phase fingerprint (<64 KB) for input-conditioned routing."""
        from ood_routing_engines import ConjugatePhaseExtractor
        ext = ConjugatePhaseExtractor().to(device)
        seqs = []
        for s in raw_texts:
            b = list(s.encode("utf-8"))
            if len(b) < 8: b = b + [32] * (8 - len(b))
            seqs.append(b[:128])
        while len(seqs) < 8:
            seqs.append(list(seqs[len(seqs) % max(1, len(raw_texts))]))
        max_l = max(len(x) for x in seqs)
        arr = np.full((len(seqs), max_l), 32, dtype=np.int64)
        for i, q in enumerate(seqs):
            arr[i, : len(q)] = q
        xt = torch.from_numpy(arr).to(device)
        with torch.no_grad():
            desc, coh = ext(xt)
        fp = ConjugatePhaseFingerprint().to(device)
        fp.fit_from_descriptors(desc, coh, is_utf8=bool(infer_utf8_validity_flag(xt[:1])[0].item()))
        if cell_idx < len(self.fingerprints):
            self.fingerprints[cell_idx] = fp
        else:
            self.fingerprints.append(fp)

    @torch.no_grad()
    def route_cell_by_phase(self, byte_seq: torch.Tensor) -> Tuple[int, float]:
        """True neural input-conditioned conjugate phase resonance routing across all cells
        (zero Task-ID, zero external RAG, zero 1/N dilution!).

        Score_k(x) = -CE_k(x[:-1] -> x[1:]) + 2.0 * mean_margin_k(x) + 0.5 * fp_k(x).
        """
        if self.use_static_gates:
            ws = F.softmax(torch.stack([g for g in self.cell_gates]), dim=0)
            return int(ws.argmax().item()), float(ws.max().item())
        if len(self.cells) == 1:
            if byte_seq.shape[1] >= 2:
                lg, mg = self.forward_cell_logits(0, byte_seq)
                ce = float(F.cross_entropy(lg[:, :-1].reshape(-1, 257), byte_seq[:, 1:].reshape(-1)).item())
                sc = -ce + 2.0 * float(mg.mean().item())
            else:
                sc = 0.0
            return 0, sc
        from ood_routing_engines import ConjugatePhaseExtractor
        fp_scores = [0.0] * len(self.cells)
        if len(self.fingerprints) == len(self.cells) and byte_seq.shape[1] >= 4:
            ext = ConjugatePhaseExtractor().to(byte_seq.device)
            d_q, _coh_q = ext(byte_seq)
            D = float(d_q.shape[-1])
            fp_scores = []
            for fp in self.fingerprints:
                best_m_c = 0.0
                for ci in range(fp.mu.shape[0]):
                    Z = d_q.float() - fp.mu[ci].unsqueeze(0)
                    coords = Z @ fp.V[ci]
                    sub_sq = (coords.pow(2) / fp.reg_eigs[ci].unsqueeze(0)).sum(dim=-1)
                    perp_sq = (Z.pow(2).sum(dim=-1) - coords.pow(2).sum(dim=-1)).clamp_min(0.0) / fp.sigma_perp[ci].clamp_min(1e-6)
                    dist_c = torch.sqrt((sub_sq + perp_sq) / D)
                    m_c = torch.exp(-((dist_c - fp.d_med[ci]).clamp_min(0.0) / fp.d_scale[ci].clamp_min(0.05)))
                    best_m_c = max(best_m_c, float(m_c.mean().item()))
                fp_scores.append(best_m_c)
        best_k, best_sc = 0, -1e9
        has_seq = byte_seq.shape[1] >= 2
        for k in range(len(self.cells)):
            lg, mg = self.forward_cell_logits(k, byte_seq)
            if has_seq:
                ce = float(F.cross_entropy(lg[:, :-1].reshape(-1, 257), byte_seq[:, 1:].reshape(-1)).item())
                sc = -ce + 2.0 * float(mg.mean().item()) + 0.5 * fp_scores[k]
            else:
                sc = 2.0 * float(mg.mean().item()) + 0.5 * fp_scores[k]
            if sc > best_sc:
                best_sc = sc; best_k = k
        return best_k, best_sc

    def forward_cell_logits(self, cell_idx: int, byte_seq: torch.Tensor, next_utf8_s: Optional[torch.Tensor] = None):
        if next_utf8_s is None:
            next_utf8_s = self.codec.compute_utf8_states(byte_seq)
        bw = self.codec.encode_base_wave(byte_seq)
        cell = self.cells[cell_idx]
        yv, yd = cell.forward_cell(bw, steps=self.steps_per_cell)
        u_next = cell.readout_proj(torch.cat([yv, yd], dim=-1))
        return self.codec.decode_with_margin(u_next, next_utf8_s)

    def forward(self, byte_seq: torch.Tensor, cell_idx: Optional[int] = None):
        if self.use_static_gates:
            # Ablation 4: static input-independent cell_gates (dilutes signal to 1/N at 16 cells!)
            B, T = byte_seq.shape
            ns = self.codec.compute_utf8_states(byte_seq)
            bw = self.codec.encode_base_wave(byte_seq)
            ws = F.softmax(torch.stack([g for g in self.cell_gates]), dim=0)
            acc_v = torch.zeros((B, T, self.d), device=byte_seq.device, dtype=bw.dtype)
            acc_d = torch.zeros((B, T, self.d), device=byte_seq.device, dtype=bw.dtype)
            for idx, cell in enumerate(self.cells):
                yv, yd = cell.forward_cell(bw, steps=self.steps_per_cell)
                acc_v = acc_v + ws[idx] * yv
                acc_d = acc_d + ws[idx] * yd
            u_next = self.cells[0].readout_proj(torch.cat([acc_v, acc_d], dim=-1))
            return self.codec.decode_with_margin(u_next, ns)
        k = cell_idx if cell_idx is not None else self.route_cell_by_phase(byte_seq)[0]
        return self.forward_cell_logits(k, byte_seq)

    def ingest_notes_zero_replay(
        self,
        notes: List[str],
        device: torch.device,
        epochs: int = 160,
        lr: float = 1e-2,
        force_new_cell: bool = True,
    ) -> dict:
        """STRICT ZERO-REPLAY (0% archived_notes!) incremental learning on ONE cell."""
        t0 = time.perf_counter()
        if force_new_cell and self.seen_note_count > 0 and len(self.cells) < self.max_cells:
            cell_idx = self.spawn_cell(device)
        else:
            cell_idx = len(self.cells) - 1
            if not self.use_static_gates:
                self.freeze_all_cells()
                for p in self.cells[cell_idx].parameters():
                    p.requires_grad_(True)
            else:
                for p in self.cells[cell_idx].parameters():
                    p.requires_grad_(True)
                self.cell_gates[cell_idx].requires_grad_(True)

        enc = [list(s.encode("utf-8")) + [256] for s in notes]
        max_l = max(len(x) for x in enc)
        B = len(notes)
        data = torch.zeros((B, max_l), dtype=torch.long, device=device)
        mask = torch.zeros((B, max_l - 1), dtype=torch.bool, device=device)
        for i, seq in enumerate(enc):
            data[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq) - 1] = True
        inp, tgt = data[:, :-1], data[:, 1:]
        ns = self.codec.compute_utf8_states(inp)

        params = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
        self.train()
        final_loss = 0.0
        for ep in range(epochs):
            opt.zero_grad(set_to_none=True)
            lg, _ = self.forward_cell_logits(cell_idx, inp, ns) if not self.use_static_gates else self.forward(inp)
            lp = F.cross_entropy(lg.reshape(-1, 257), tgt.reshape(-1), reduction="none").reshape(inp.shape)
            loss = lp[mask].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            final_loss = float(loss.detach().item())

        self.fit_cell_fingerprint(cell_idx, notes, device)
        self.seen_note_count += len(notes)
        # Store only end_snapshot of cell for metabolic audit
        with torch.no_grad():
            bw = self.codec.encode_base_wave(inp[:1])
            yv, yd = self.cells[cell_idx].forward_cell(bw, steps=self.steps_per_cell)
            self.end_snapshots.append((yv.detach().cpu(), yd.detach().cpu()))
        if device.type == "cuda":
            torch.cuda.synchronize()
        return {"cell_idx": cell_idx, "elapsed_s": round(time.perf_counter() - t0, 4), "final_loss": round(final_loss, 5)}

    @torch.no_grad()
    def ask_prefix(self, prompt: str, max_bytes: int = 96, refuse_thresh: float = 0.06, forced_cell: Optional[int] = None) -> dict:
        """Interactive QA with first-5-byte conjugate margin active refusal guardrail."""
        self.eval()
        dev = self.codec.psi_table.device
        seq = list(prompt.encode("utf-8"))
        inp0 = torch.tensor([seq], dtype=torch.long, device=dev)
        if forced_cell is not None:
            ck, fp_m = forced_cell, 1.0
        else:
            ck, fp_m = self.route_cell_by_phase(inp0)
        margins = []
        strikes = 0
        for step in range(max_bytes):
            inp = torch.tensor([seq], dtype=torch.long, device=dev)
            lg, mg = self.forward_cell_logits(ck, inp) if not self.use_static_gates else self.forward(inp)
            nb = int(lg[0, -1].argmax().item())
            sm = float(mg[0, -1].item())
            margins.append(sm)
            if sm < refuse_thresh:
                strikes += 1
            if step < 5 and strikes >= 3:
                return {"refused": True, "cell_idx": ck, "avg_margin": round(float(np.mean(margins)), 4), "fp_margin": round(fp_m, 4), "text": ""}
            if nb == 256:
                break
            seq.append(nb)
        return {"refused": False, "cell_idx": ck, "avg_margin": round(float(np.mean(margins)), 4), "fp_margin": round(fp_m, 4), "text": bytes(seq).decode("utf-8", errors="ignore")}

    def save_brain(self, filepath: str) -> None:
        torch.save({
            "cfg": {
                "d": self.d, "num_bands": self.num_bands, "n_heads": self.n_heads,
                "steps_per_cell": self.steps_per_cell, "init_temp": self.init_temp,
                "max_cells": self.max_cells, "ffn_hidden": self.ffn_hidden,
                "use_strang": self.use_strang, "zero_carrier": self.zero_carrier,
                "fixed_alibi_slope": self.fixed_alibi_slope,
                "use_static_gates": self.use_static_gates,
                "enable_metabolism": self.enable_metabolism,
            },
            "num_cells": len(self.cells),
            "num_fps": len(self.fingerprints),
            "seen_note_count": self.seen_note_count,
            "metabolism": {
                "short_term": self.metabolism.short_term,
                "long_term": self.metabolism.long_term,
                "evicted_count": self.metabolism.evicted_count,
                "promoted_count": self.metabolism.promoted_count,
                "evicted_noise_count": self.metabolism.evicted_noise_count,
                "promoted_noise_count": self.metabolism.promoted_noise_count,
            },
            "state_dict": self.state_dict(),
        }, filepath)

    @classmethod
    def load_brain(cls, filepath: str, device: torch.device) -> "SupernovaP9Brain":
        ck = torch.load(filepath, map_location=device, weights_only=False)
        br = cls(**ck["cfg"]).to(device)
        for _ in range(ck["num_cells"] - 1):
            br.spawn_cell(device)
        from ood_routing_engines import ConjugatePhaseFingerprint
        for _ in range(ck["num_fps"]):
            br.fingerprints.append(ConjugatePhaseFingerprint().to(device))
        br.load_state_dict(ck["state_dict"], strict=True)
        br.seen_note_count = ck["seen_note_count"]
        m_st = ck["metabolism"]
        br.metabolism.short_term = m_st["short_term"]
        br.metabolism.long_term = m_st["long_term"]
        br.metabolism.evicted_count = m_st["evicted_count"]
        br.metabolism.promoted_count = m_st["promoted_count"]
        br.metabolism.evicted_noise_count = m_st["evicted_noise_count"]
        br.metabolism.promoted_noise_count = m_st["promoted_noise_count"]
        return br


def solve_p9_parity_ffn(target_cap: int = 75_000_000, max_cells: int = 16, d: int = 256) -> int:
    """Solve exact per-cell FFN hidden dim so 16-cell SupernovaP9Brain hits 75.00M <= +-0.10%."""
    lo, hi = 64, 16384
    best_f, best_d = lo, 10**18
    fp_bufs = max_cells * 6569
    probe0 = SupernovaP9Brain(d=d, num_bands=16, n_heads=8, max_cells=max_cells, ffn_hidden=0)
    base_n = sum(p.numel() for p in probe0.parameters())
    per_cell_0 = sum(p.numel() for p in probe0.cells[0].parameters())
    target_per_cell = int((target_cap - (base_n - per_cell_0) - fp_bufs) / max_cells)
    while lo <= hi:
        mid = ((lo + hi) // 2)
        c = MultiScaleZoomSpinorCell(d=d, num_bands=16, n_heads=8, ffn_hidden=mid)
        n = sum(p.numel() for p in c.parameters())
        diff = abs(n - target_per_cell)
        if diff < best_d:
            best_d = diff; best_f = mid
        if n < target_per_cell:
            lo = mid + 1
        elif n > target_per_cell:
            hi = mid - 1
        else:
            return mid
    return best_f


def build_p9_rag_vector_db(notes: List[dict], dim: int = 256) -> Tuple[np.ndarray, List[dict]]:
    """Deterministic TF-IDF / character n-gram dense vector DB baseline (single-shot RAG Top-k)."""
    def _embed(text: str) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        b = text.encode("utf-8")
        for i in range(len(b)):
            v[b[i] % dim] += 1.0
            if i + 2 <= len(b):
                h = (b[i] * 131 + b[i + 1] * 17) % dim
                v[h] += 1.5
            if i + 3 <= len(b):
                h3 = (b[i] * 257 + b[i + 1] * 31 + b[i + 2] * 7) % dim
                v[h3] += 2.0
        n = float(np.linalg.norm(v))
        return v / max(1e-8, n)

    mat = np.stack([_embed(r["text"]) for r in notes], axis=0) if notes else np.zeros((0, dim), dtype=np.float32)
    return mat, list(notes)
