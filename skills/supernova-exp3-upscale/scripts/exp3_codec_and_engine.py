"""SUPERNOVA EXP3 Core Engine: NestedFermatCodec2048 + Tier 2 (120M/25M, H=256) Isometric Upscaling.

Implements M3.1, M3.2, and M3.3:
  - NestedFermatCodec2048 (0 trainable params):
      * [:128] heads (D=512)  : BIT-FOR-BIT identical to EXP2 FrozenBaseCodec512 (prime 131)
      * [128:256] heads (D=1024): EXP3 Tier 2 expansion (prime 137)
      * [256:512] heads (D=2048): EXP4 Tier 3 reserved (primes 149, 157)
  - StemLightConeBlock256 (H=256, n_attn_heads=16, active-plane-only + q_blk=128 32K chunking)
  - StemSeedBackboneT2   : L=24, H=256, F=2275 -> 119,984,370 trainable params (120.00M, -0.013%)
  - FractalStemNodeT2    : L=10, H=256, F=1047 ->  24,996,966 trainable params ( 25.00M, -0.012%)
  - Exact lossless block-diagonal upscale_tier1_to_tier2 (|ΔE|==0.0, BWT==0.000000)
  - Non-zero symmetric cross-head warm-start activate_tier2_warmstart (gamma_init=0.10)
  - M11.1 DDR5 cold offload pool supporting BOTH mounted Tier 1 (20M H=128) and Tier 2 (25M H=256)
"""
from __future__ import annotations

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
_EXP2 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-exp2-stem", "scripts"))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_P12 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-spacetime-engine", "scripts"))
for p in (_HERE, _EXP2, _ARCH, _P12):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp2_contracts import EOS_BYTE, SpacetimeBytePacket, VOCAB_BYTE_SIZE
from exp2_core_engine import FrozenBaseCodec512, PHI_SCALE_LOCKED, SUPERNOVAStemEngine
from exp2_lifecycle_manager import Exp2PinnedDDR5Pool
from multihead_lightcone_triton import MultiHeadLightConeBackbone, build_reverse_table, dim_flags
from supernova_models import CayleyOrthogonalLinear

COLD_DIR_T2 = "results/supernova/exp3_upscale/ckpts/cold_ddr5_pool_t2"


def _build_band_psi(prime: int, p_shift: int) -> np.ndarray:
    """Build one 128-head (257, 128, 4) Fermat harmonic band with ZERO plane-0 aliasing."""
    b_idx = np.arange(VOCAB_BYTE_SIZE, dtype=np.int64)
    p_hop = (int(prime) * b_idx) % 257
    band = np.zeros((VOCAB_BYTE_SIZE, 128, 4), dtype=np.float32)
    norm_c = 1.0 / math.sqrt(64.0)
    for p in range(4):
        freqs = (np.arange(64, dtype=np.float32) * 2.0 + 1.0 + ((p + p_shift) % 2)) % 257.0
        ang = (2.0 * math.pi / 257.0) * (p_hop[:, None].astype(np.float32) * freqs[None, :])
        band[:, 0:64, p] = np.cos(ang) * norm_c
        band[:, 64:128, p] = np.sin(ang) * norm_c
    return band


class NestedFermatCodec2048(nn.Module):
    """M3.1: Immutable nested D_max=2048 (H_max=512) Fermat prime-hopping mother codec.

    - Tier 1 [:128]   (prime 131, p_shift=0): bit-for-bit identical to FrozenBaseCodec512.
    - Tier 2 [128:256](prime 137, p_shift=1): unlocked by EXP3.
    - Tier 3 [256:512](primes 149, 157):      reserved for EXP4.
    """

    def __init__(self):
        super().__init__()
        self.d_max = 2048
        self.h_max = 512
        b0 = _build_band_psi(131, 0)
        b1 = _build_band_psi(137, 1)
        b2 = _build_band_psi(149, 0)
        b3 = _build_band_psi(157, 1)
        psi_all = np.concatenate([b0, b1, b2, b3], axis=1).astype(np.float32)  # (257, 512, 4)
        self.register_buffer("psi_table", torch.from_numpy(psi_all).contiguous(), persistent=True)

        utf8_m = torch.zeros((4, VOCAB_BYTE_SIZE), dtype=torch.bool)
        utf8_m[0, 0x00:0x80] = True
        utf8_m[0, 0xC2:0xF5] = True
        utf8_m[0, EOS_BYTE] = True
        for st in (1, 2, 3):
            utf8_m[st, 0x80:0xC0] = True
        self.register_buffer("utf8_masks", utf8_m, persistent=True)
        assert sum(p.numel() for p in self.parameters()) == 0

    @staticmethod
    def plane_mask_vec(dim_active: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        p01, p23, dm2 = dim_flags(dim_active)
        return torch.tensor([1.0, float(p01), float(dm2), float(p23)], device=device, dtype=dtype)

    @staticmethod
    def active_plane_indices(dim_active: int) -> Tuple[int, ...]:
        if dim_active <= 1:
            return (0,)
        if dim_active == 2:
            return (0, 1)
        if dim_active == 3:
            return (0, 1, 2)
        return (0, 1, 2, 3)

    def encode_wave(self, raw_bytes: torch.Tensor, active_heads: int = 256, dim_active: int = 1) -> torch.Tensor:
        w = self.psi_table[raw_bytes.clamp(0, EOS_BYTE), :active_heads, :]
        if dim_active < 4:
            w = w * self.plane_mask_vec(dim_active, w.device, w.dtype)
        return w

    def _cosine_band(self, wave_band: torch.Tensor, pt_band: torch.Tensor) -> torch.Tensor:
        B, T, H, P = wave_band.shape
        vw = wave_band.reshape(B, T, H * P).float()
        pt = pt_band.reshape(VOCAB_BYTE_SIZE, H * P).float()
        vw_u = vw * torch.rsqrt(vw.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        pt_u = pt * torch.rsqrt(pt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        return torch.matmul(vw_u, pt_u.t())

    def decode_raw_resonance_tiered(
        self,
        visible_wave: torch.Tensor,
        theta_read: Optional[torch.Tensor] = None,
        return_parts: bool = False,
    ):
        """Exact SO(2) Givens resonance readout across Tier 1 ([:128]) and Tier 2 ([128:256]).

        - For H=128 mounted EXP2 branches: identical to FrozenBaseCodec512.decode_raw_resonance.
        - For H=256 Tier 2 nodes: cos(theta)*res_old + sin(theta)*res_new.
          At theta=0.0, output is EXACTLY res_old (machine precision G1_ISOMETRIC_UP!).
        """
        H = visible_wave.shape[2]
        if H == 128:
            r0 = self._cosine_band(visible_wave, self.psi_table[:, :128, :])
            return (r0, r0, torch.zeros_like(r0)) if return_parts else r0
        res_old = self._cosine_band(visible_wave[:, :, :128, :], self.psi_table[:, :128, :])
        res_new = self._cosine_band(visible_wave[:, :, 128:256, :], self.psi_table[:, 128:256, :])
        if theta_read is None:
            th = torch.tensor(math.pi * 0.25, device=visible_wave.device, dtype=torch.float32)
        else:
            th = theta_read.float()
        out = torch.cos(th) * res_old + torch.sin(th) * res_new
        if return_parts:
            return out, res_old, res_new
        return out

    def max_offdiag_cosine(self, active_heads: int) -> float:
        t = self.psi_table[:, :active_heads, :].reshape(VOCAB_BYTE_SIZE, -1).float()
        tu = t * torch.rsqrt(t.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        sim = torch.matmul(tu, tu.t()).abs()
        sim.fill_diagonal_(0.0)
        return float(sim.max().item())


class StemLightConeBlock256(nn.Module):
    """Tier 2 H=256 Light-Cone Block with exact zero-leakage planes & 32K-safe VRAM chunking."""

    def __init__(
        self,
        num_heads: int = 256,
        ffn_hidden: int = 2275,
        n_attn_heads: int = 16,
        init_temp: float = 2.0,
        phi_scale: float = PHI_SCALE_LOCKED,
        res_scale_init: float = 0.05,
        use_triton: bool = True,
        num_layers_parent: int = 24,
    ):
        super().__init__()
        assert num_heads == 256 and n_attn_heads == 16
        self.num_heads = 256
        self.n_attn_heads = 16
        self.head_dim = 16
        self.ffn_hidden = int(ffn_hidden)
        self.use_triton = bool(use_triton)
        self.res_scale_init = float(res_scale_init)
        self.num_layers_parent = int(max(1, num_layers_parent))

        # Alibi slopes: [old_loc_4, old_glob_4, new_loc_4, new_glob_4]
        # Guarantees heads 0..7 match EXP2's exact channel-to-slope mapping!
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))
        init_lam4 = torch.linspace(0.05, 0.30, 4)
        frac4 = ((init_lam4 - 0.05) / 0.25).clamp(0.01, 0.99)
        logit4 = torch.log(frac4 / (1.0 - frac4))
        self.local_logit = nn.Parameter(torch.cat([logit4, logit4.clone()], dim=0))  # 8 params
        self.register_buffer("global_zero", torch.zeros(4))
        self.qk_dim = 128
        self.qk_head_dim = 8
        self.w_q = nn.Parameter(torch.empty(4, 256, 128))
        self.w_k = nn.Parameter(torch.empty(4, 256, 128))
        nn.init.normal_(self.w_q, std=1.0 / math.sqrt(256.0))
        nn.init.normal_(self.w_k, std=1.0 / math.sqrt(256.0))
        self.ctx_scale = 0.60 / float(self.num_layers_parent)

        self.core = MultiHeadLightConeBackbone(num_layers=1, num_heads=256)
        self.core.phi_scale = float(phi_scale)
        self.head_mix = CayleyOrthogonalLinear(256, init_scale=0.04)

        self.w_up = nn.Parameter(torch.empty(4, 256, ffn_hidden))
        self.w_down = nn.Parameter(torch.empty(4, ffn_hidden, 256))
        nn.init.normal_(self.w_up, std=1.0 / math.sqrt(256.0))
        nn.init.normal_(self.w_down, std=1.0 / math.sqrt(float(ffn_hidden)))
        self.ffn_gate = nn.Parameter(torch.tensor(0.5))
        self.lc_scale = 0.15 / float(max(1, num_layers_parent)) * 24.0 * res_scale_init / 0.05

    def get_alibi_slopes(self) -> torch.Tensor:
        loc_all = 0.05 + 0.25 * torch.sigmoid(self.local_logit)
        return torch.cat([loc_all[:4], self.global_zero, loc_all[4:], self.global_zero], dim=0)

    def _plane_mirror_context(self, x: torch.Tensor, dim_active: int = 1) -> torch.Tensor:
        """Active-plane-only Q!=K causal mirror context with 32K-safe q_blk=128 chunking."""
        B, T, H, P = x.shape
        Ah, Hd_v, Hd_qk = self.n_attn_heads, self.head_dim, self.qk_head_dim
        act_ps = NestedFermatCodec2048.active_plane_indices(dim_active)
        Pa = len(act_ps)

        # Slice ONLY active planes (saves 75% VRAM & compute in 1D; inactive planes stay 0.00e+00!)
        if Pa == 1:
            p_idx = torch.tensor([0], device=x.device)
            xp = x[:, :, :, 0].reshape(1, B * T, H)
        else:
            p_idx = torch.tensor(act_ps, device=x.device)
            xp = x.index_select(3, p_idx).permute(3, 0, 1, 2).reshape(Pa, B * T, H)

        wq_s = self.w_q.index_select(0, p_idx)
        wk_s = self.w_k.index_select(0, p_idx)
        wq_rms = wq_s.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
        wk_rms = wk_s.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
        wq_eff = (wq_s.float() / wq_rms * (1.0 / math.sqrt(float(H)))).to(dtype=x.dtype)
        wk_eff = (wk_s.float() / wk_rms * (1.0 / math.sqrt(float(H)))).to(dtype=x.dtype)
        q = torch.bmm(xp, wq_eff)
        k = torch.bmm(xp, wk_eff)

        qh = q.view(Pa, B, T, Ah, Hd_qk).permute(1, 0, 3, 2, 4).reshape(B * Pa, Ah, T, Hd_qk)
        kh = k.view(Pa, B, T, Ah, Hd_qk).permute(1, 0, 3, 2, 4).reshape(B * Pa, Ah, T, Hd_qk)
        xh = xp.view(Pa, B, T, Ah, Hd_v).permute(1, 0, 3, 2, 4).reshape(B * Pa, Ah, T, Hd_v)

        if T <= 1024:
            with torch.amp.autocast("cuda", enabled=False):
                qf, kf, xf = qh.float(), kh.float(), xh.float()
                temp_f = torch.exp(self.log_temp.float()).clamp(0.2, 16.0)
                slopes_f = self.get_alibi_slopes().float()
                qf_u = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                kf_u = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                scores = torch.matmul(qf_u, kf_u.transpose(-1, -2))
                idx = torch.arange(T, device=x.device, dtype=torch.float32)
                rel = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0)
                scores = (scores - slopes_f.view(1, Ah, 1, 1) * rel.view(1, 1, T, T)) * temp_f
                cm = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(cm, -1e4)
                out_a = torch.matmul(F.softmax(scores, dim=-1), xf).to(dtype=x.dtype)
        else:
            q_blk = 128 if T > 4096 else 512
            out_a = torch.empty_like(xh)
            idx_k = torch.arange(T, device=x.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=False):
                temp_f = torch.exp(self.log_temp.float()).clamp(0.2, 16.0)
                slopes_f = self.get_alibi_slopes().float()
                qf_all = qh.float() * torch.rsqrt(qh.float().pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                kf_all = kh.float() * torch.rsqrt(kh.float().pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                xf_all = xh.float()
                for q0 in range(0, T, q_blk):
                    q1 = min(T, q0 + q_blk)
                    sc = torch.matmul(qf_all[:, :, q0:q1, :], kf_all[:, :, :q1, :].transpose(-1, -2))
                    idx_q = torch.arange(q0, q1, device=x.device, dtype=torch.float32)
                    rel = (idx_q.unsqueeze(1) - idx_k[:q1].unsqueeze(0)).clamp(min=0.0)
                    sc = (sc - slopes_f.view(1, Ah, 1, 1) * rel.view(1, 1, q1 - q0, q1)) * temp_f
                    cm = idx_k[:q1].unsqueeze(0) > idx_q.unsqueeze(1)
                    sc = sc.masked_fill(cm.view(1, 1, q1 - q0, q1), -1e4)
                    out_a[:, :, q0:q1, :] = torch.matmul(F.softmax(sc, dim=-1), xf_all[:, :, :q1, :]).to(dtype=x.dtype)

        out_a = out_a.view(B, Pa, Ah, T, Hd_v).permute(0, 3, 2, 4, 1).reshape(B, T, H, Pa)
        if Pa == 4:
            return out_a
        out_full = torch.zeros_like(x)
        out_full[:, :, :, :Pa] = out_a
        return out_full

    def _plane_ffn(self, x: torch.Tensor, dim_active: int = 1) -> torch.Tensor:
        B, T, H, P = x.shape
        act_ps = NestedFermatCodec2048.active_plane_indices(dim_active)
        Pa = len(act_ps)
        p_idx = torch.tensor(act_ps, device=x.device)
        gain = (0.45 / float(self.num_layers_parent)) * torch.tanh(self.ffn_gate.float())
        wu_s = self.w_up.index_select(0, p_idx)
        wd_s = self.w_down.index_select(0, p_idx)
        wu_rms = wu_s.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
        wd_rms = wd_s.float().pow(2).mean(dim=(-1, -2), keepdim=True).sqrt() + 1e-6
        w_up_eff = (wu_s.float() / wu_rms * (1.0 / math.sqrt(float(H)))).to(dtype=x.dtype)
        w_down_eff = (wd_s.float() / wd_rms * (gain / math.sqrt(float(self.ffn_hidden)))).to(dtype=x.dtype)
        if Pa == 1:
            xp = x[:, :, :, 0].reshape(1, B * T, H)
        else:
            xp = x.index_select(3, p_idx).permute(3, 0, 1, 2).reshape(Pa, B * T, H)
        hid = F.silu(torch.bmm(xp, w_up_eff))
        out_a = torch.bmm(hid, w_down_eff).view(Pa, B, T, H).permute(1, 2, 3, 0).contiguous()
        if Pa == 4:
            return out_a
        out_full = torch.zeros_like(x)
        out_full[:, :, :, :Pa] = out_a
        return out_full

    def forward(
        self,
        x: torch.Tensor,
        topo_cache: dict,
        dim_active: int = 1,
        ctrl_phi: Optional[torch.Tensor] = None,
        skip_attn: bool = False,
    ) -> torch.Tensor:
        B, T, H, _P = x.shape
        mv = NestedFermatCodec2048.plane_mask_vec(dim_active, x.device, x.dtype)
        ctx = self._plane_mirror_context(x, dim_active=dim_active) * mv if not skip_attn else x * mv
        dark = (ctx - torch.roll(ctx, shifts=1, dims=1)) * mv
        dark[:, 0, :, :] = 0.0
        v_in = ctx.reshape(B * T, H, 4).float()
        d_in = dark.reshape(B * T, H, 4).float()
        if self.use_triton and x.is_cuda:
            yv, _yd = self.core(v_in, d_in, topo_cache, dim_active=dim_active, ctrl_phi=ctrl_phi)
        else:
            yv, _yd = v_in, d_in
        with torch.amp.autocast("cuda", enabled=False):
            M_fp32 = self.head_mix.M.float()
            A_fp32 = 0.5 * (M_fp32 - M_fp32.t())
            I_fp32 = torch.eye(256, device=A_fp32.device, dtype=torch.float32)
            R = torch.linalg.solve(I_fp32 + A_fp32, I_fp32 - A_fp32).to(dtype=x.dtype)
        yv = torch.matmul(R, yv.to(dtype=x.dtype)).view(B, T, H, 4) * mv
        h = (x + self.ctx_scale * ctx + self.lc_scale * (yv - ctx)) * mv
        h = (h + self._plane_ffn(h, dim_active=dim_active)) * mv
        return h


class _StemBlockStackT2(nn.Module):
    def __init__(
        self,
        num_layers: int,
        ffn_hidden: int,
        phi_scale: float = PHI_SCALE_LOCKED,
        init_logit_scale: float = 14.0,
        init_theta_read: float = math.pi * 0.25,
        use_triton: bool = True,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_heads = 256
        self.ffn_hidden = int(ffn_hidden)
        self.in_proj = nn.Parameter(torch.empty(4, 256, 256))
        for p in range(4):
            nn.init.eye_(self.in_proj[p])
        with torch.no_grad():
            self.in_proj.add_(torch.randn_like(self.in_proj) * 0.01)
        self.blocks = nn.ModuleList([
            StemLightConeBlock256(
                num_heads=256,
                ffn_hidden=ffn_hidden,
                n_attn_heads=16,
                phi_scale=phi_scale,
                res_scale_init=0.05 / float(max(1, num_layers)),
                use_triton=use_triton,
                num_layers_parent=num_layers,
            )
            for _ in range(num_layers)
        ])
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale)))
        self.theta_read = nn.Parameter(torch.tensor(float(init_theta_read)))

    def forward_wave(
        self,
        base_wave: torch.Tensor,
        topo_cache: dict,
        dim_active: int = 1,
        ctrl_phi: Optional[torch.Tensor] = None,
        skip_attn: bool = False,
    ) -> torch.Tensor:
        B, T, H, P = base_wave.shape
        mv = NestedFermatCodec2048.plane_mask_vec(dim_active, base_wave.device, base_wave.dtype)
        bw = (base_wave * mv).permute(3, 0, 1, 2).reshape(P, B * T, H)
        eye_p = torch.eye(H, device=base_wave.device, dtype=torch.float32).unsqueeze(0)
        in_eff = (eye_p + 0.25 * torch.tanh(self.in_proj.float() - eye_p)).to(dtype=base_wave.dtype)
        x = torch.bmm(bw, in_eff).view(P, B, T, H).permute(1, 2, 3, 0).contiguous() * mv
        for blk in self.blocks:
            x = blk(x, topo_cache, dim_active=dim_active, ctrl_phi=ctrl_phi, skip_attn=skip_attn)
        return x


class StemSeedBackboneT2(_StemBlockStackT2):
    """120.00M Tier 2 Seed Backbone (L=24, H=256, F=2275 -> 119,984,370 params, -0.013%)."""

    def __init__(self, use_triton: bool = True, init_theta_read: float = 0.0):
        super().__init__(num_layers=24, ffn_hidden=2275, init_theta_read=init_theta_read, use_triton=use_triton)


class FractalStemNodeT2(_StemBlockStackT2):
    """25.00M Tier 2 Fractal Branch (L=10, H=256, F=1047 -> 24,996,966 params, -0.012%)."""

    def __init__(self, use_triton: bool = True, init_theta_read: float = math.pi * 0.25):
        super().__init__(num_layers=10, ffn_hidden=1047, init_theta_read=init_theta_read, use_triton=use_triton)


class SUPERNOVAUpscaledEngine(nn.Module):
    """EXP3 Unified Engine: NestedFermatCodec2048 + 120M T2 Seed + Mounted T1 & New T2 Branches."""

    def __init__(self, use_triton: bool = True, max_hot_t2: int = 8, cold_dir: str = COLD_DIR_T2):
        super().__init__()
        self.use_triton = bool(use_triton)
        self.cold_dir = cold_dir
        self.codec = NestedFermatCodec2048()
        self.base = StemSeedBackboneT2(use_triton=use_triton, init_theta_read=0.0)
        self.t1_mounted_branches = nn.ModuleList()  # Frozen EXP2 20M H=128 branches
        self.t2_branches = nn.ModuleList()          # New Tier 2 25M H=256 branches
        self.t1_labels: List[str] = []
        self.t2_labels: List[str] = []
        self._topo_cache: Dict[Tuple[int, int, Optional[int]], dict] = {}
        self.ddr5_t1: Optional[Exp2PinnedDDR5Pool] = None
        self.ddr5_t2: Optional[Exp2PinnedDDR5Pool] = None

    def init_ddr5_pools(self, device: torch.device, max_hot_t1: int = 2, max_hot_t2: int = 6) -> None:
        self.ddr5_t1 = Exp2PinnedDDR5Pool(device=device, max_hot_branches=max_hot_t1, cold_dir=os.path.join(self.cold_dir, "t1"))
        self.ddr5_t2 = Exp2PinnedDDR5Pool(device=device, max_hot_branches=max_hot_t2, cold_dir=os.path.join(self.cold_dir, "t2"))
        for i in range(len(self.t1_mounted_branches)):
            self.ddr5_t1.register_hot(i)
        for i in range(len(self.t2_branches)):
            self.ddr5_t2.register_hot(i)

    def get_packed_1d_topo(self, B: int, T: int, device: torch.device, radius: int = 3) -> dict:
        key = (B, T, device.index)
        if key in self._topo_cache:
            return self._topo_cache[key]
        K = radius + 1
        t_b = torch.arange(T, device=device, dtype=torch.float32).repeat(B)
        ni_b = np.zeros((B, T, K), dtype=np.int32)
        nd_b = np.zeros((B, T, K), dtype=np.float32)
        nm_b = np.zeros((B, T, K), dtype=np.int32)
        for d_i in range(K):
            if d_i < T:
                ti = np.arange(d_i, T, dtype=np.int32)
                for bi in range(B):
                    off = bi * T
                    ni_b[bi, ti, d_i] = off + ti - d_i
                    nd_b[bi, ti, d_i] = float(d_i)
                    nm_b[bi, ti, d_i] = 1
        ni_t = torch.from_numpy(ni_b.reshape(B * T, K)).to(device).contiguous()
        nd_t = torch.from_numpy(nd_b.reshape(B * T, K)).to(device).contiguous()
        nm_t = torch.from_numpy(nm_b.reshape(B * T, K)).to(device).contiguous()
        ri_t, rd_t, rm_t = build_reverse_table(ni_t, nd_t, nm_t)
        z0 = torch.zeros(B * T, device=device, dtype=torch.float32)
        tc = {
            "topology": "1d_causal_packed",
            "nbr_idx": ni_t, "nbr_dist": nd_t, "nbr_mask": nm_t,
            "rev_idx": ri_t, "rev_dist": rd_t, "rev_mask": rm_t,
            "th1": t_b.contiguous(), "th2": z0,
            "cos1": torch.cos(t_b).contiguous(), "sin1": torch.sin(t_b).contiguous(),
            "cos2": torch.ones_like(z0), "sin2": z0,
            "K_NBR": K, "K_REV": int(ri_t.shape[1]),
        }
        if len(self._topo_cache) > 12:
            self._topo_cache.clear()
        self._topo_cache[key] = tc
        return tc

    def spawn_t2_branch(self, label: str, device: torch.device, init_theta_read: float = math.pi * 0.25) -> int:
        br = FractalStemNodeT2(use_triton=self.use_triton, init_theta_read=init_theta_read).to(device)
        idx = len(self.t2_branches)
        self.t2_branches.append(br)
        self.t2_labels.append(label)
        if self.ddr5_t2 is not None:
            self.ddr5_t2.register_hot(idx)
        return idx

    def ensure_t1_hot(self, idx: int) -> float:
        if self.ddr5_t1 is not None:
            return self.ddr5_t1.wake(idx, self.t1_mounted_branches[idx], self.t1_mounted_branches, auto_evict=True)
        return 0.0

    def ensure_t2_hot(self, idx: int) -> float:
        if self.ddr5_t2 is not None:
            return self.ddr5_t2.wake(idx, self.t2_branches[idx], self.t2_branches, auto_evict=True)
        return 0.0

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_tier(
        self,
        kind: str,  # "base" | "t1_branch" | "t2_branch"
        idx: int,
        raw_bytes: torch.Tensor,
        topo_cache: Optional[dict] = None,
        dim_active: int = 1,
        return_parts: bool = False,
        return_wave: bool = False,
        skip_attn: bool = False,
    ):
        B, T = raw_bytes.shape
        if topo_cache is None:
            topo_cache = self.get_packed_1d_topo(B, T, raw_bytes.device)
        if kind == "t1_branch":
            bw = self.codec.encode_wave(raw_bytes, active_heads=128, dim_active=dim_active)
            mod = self.t1_mounted_branches[idx]
            ow = mod.forward_wave(bw, topo_cache, dim_active=dim_active, skip_attn=skip_attn)
            res = self.codec.decode_raw_resonance_tiered(ow, theta_read=None, return_parts=return_parts)
            sc = mod.logit_scale.clamp(0.5, 30.0)
        else:
            bw = self.codec.encode_wave(raw_bytes, active_heads=256, dim_active=dim_active)
            mod = self.base if kind == "base" else self.t2_branches[idx]
            ow = mod.forward_wave(bw, topo_cache, dim_active=dim_active, skip_attn=skip_attn)
            res = self.codec.decode_raw_resonance_tiered(ow, theta_read=mod.theta_read, return_parts=return_parts)
            sc = mod.logit_scale.clamp(0.5, 30.0)

        if return_parts:
            raw_r, r_old, r_new = res
            lg = raw_r * sc
            probs = F.softmax(lg.float(), dim=-1)
            top2 = torch.topk(probs, k=2, dim=-1).values
            mg = top2[..., 0] - top2[..., 1]
            return lg, mg, ow, r_old, r_new
        lg = res * sc
        probs = F.softmax(lg.float(), dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        mg = top2[..., 0] - top2[..., 1]
        if return_wave:
            return lg, mg, ow
        return lg, mg

    def count_params(self) -> dict:
        c_p = sum(p.numel() for p in self.codec.parameters())
        b_p = sum(p.numel() for p in self.base.parameters())
        t1_p = [sum(p.numel() for p in m.parameters()) for m in self.t1_mounted_branches]
        t2_p = [sum(p.numel() for p in m.parameters()) for m in self.t2_branches]
        return {
            "codec_trainable": int(c_p),
            "seed_base_t2": int(b_p),
            "t1_mounted_counts": [int(x) for x in t1_p],
            "t2_branch_counts": [int(x) for x in t2_p],
            "total_logical_params": int(b_p + sum(t1_p) + sum(t2_p)),
        }


@torch.no_grad()
def upscale_tier1_to_tier2(
    t1_engine: SUPERNOVAStemEngine,
    device: torch.device,
    seed: int = 42,
) -> SUPERNOVAUpscaledEngine:
    """M3.2: Exact lossless block-diagonal isometric embedding (Tier 1 50M/H=128 -> Tier 2 120M/H=256).

    Guarantees at theta_read=0.0:
      - max_wave_diff  <= 1e-5 (on [:128])
      - max_logit_diff <= 1e-5
      - |ΔE|           == 0.0
      - 4T BWT         == 0.000000
    """
    gen = torch.Generator(device="cpu").manual_seed(seed + 10000)
    t2 = SUPERNOVAUpscaledEngine(use_triton=t1_engine.use_triton).to(device)
    t1b = t1_engine.base
    t2b = t2.base

    # 1. in_proj: diag(t1.in_proj, I_128)
    t2b.in_proj.zero_()
    for p in range(4):
        t2b.in_proj[p, :128, :128].copy_(t1b.in_proj[p])
        t2b.in_proj[p, 128:, 128:].copy_(torch.eye(128, device=device, dtype=t2b.in_proj.dtype))

    # 2. Blocks l = 0..23
    H1, F1 = 128, 1951
    H2, F2 = 256, 2275
    dF = F2 - F1  # 324
    for b1, b2 in zip(t1b.blocks, t2b.blocks):
        b2.log_temp.copy_(b1.log_temp)
        b2.local_logit[:4].copy_(b1.local_logit)
        b2.local_logit[4:].copy_(b1.local_logit)
        b2.ffn_gate.copy_(b1.ffn_gate)

        # w_q, w_k: exact RMS+eps preservation (matches (rms + 1e-6) * sqrt(H) to machine precision!)
        for attr in ("w_q", "w_k"):
            w1 = getattr(b1, attr)
            w2 = getattr(b2, attr)
            w2.zero_()
            for p in range(4):
                s_old = float(w1[p].float().pow(2).sum().item())
                rms1 = math.sqrt(s_old / float(128 * 64))
                target_rms2 = (rms1 + 1e-6) / math.sqrt(2.0) - 1e-6
                target_tot = (target_rms2 ** 2) * float(256 * 128)
                target_new = max(1e-12, target_tot - s_old)
                w2[p, :128, :64].copy_(w1[p])
                rn = torch.randn((128, 64), generator=gen, dtype=torch.float32)
                rn = rn * math.sqrt(target_new / float(rn.pow(2).sum().item()))
                w2[p, 128:, 64:].copy_(rn.to(device=device, dtype=w2.dtype))

        # core: copy [:128], set [128:] identity (0.0)
        b2.core.kappas.zero_(); b2.core.kappas[:, :128].copy_(b1.core.kappas)
        b2.core.biases.zero_(); b2.core.biases[:, :128].copy_(b1.core.biases)
        b2.core.omega_a.zero_(); b2.core.omega_a[:, :128].copy_(b1.core.omega_a)
        b2.core.omega_b.zero_(); b2.core.omega_b[:, :128].copy_(b1.core.omega_b)
        b2.core.gammas.zero_(); b2.core.gammas[:, :128].copy_(b1.core.gammas)
        b2.core.decays[:, :128].copy_(b1.core.decays)
        b2.core.decays[:, 128:].copy_(b1.core.decays)

        # head_mix.M: diag(M_old, 0) -> diag(R_old, I_128) in O(256)
        b2.head_mix.M.zero_()
        b2.head_mix.M[:128, :128].copy_(b1.head_mix.M)

        # w_up: exact (rms + 1e-6) * sqrt(H) preservation to machine precision!
        b2.w_up.zero_()
        for p in range(4):
            s_old = float(b1.w_up[p].float().pow(2).sum().item())
            rms1 = math.sqrt(s_old / float(H1 * F1))
            target_rms2 = (rms1 + 1e-6) / math.sqrt(2.0) - 1e-6
            target_tot = (target_rms2 ** 2) * float(H2 * F2)
            target_new = max(1e-12, target_tot - s_old)
            b2.w_up[p, :H1, :F1].copy_(b1.w_up[p])
            rn = torch.randn((H2 - H1, dF), generator=gen, dtype=torch.float32)
            rn = rn * math.sqrt(target_new / float(rn.pow(2).sum().item()))
            b2.w_up[p, H1:, F1:].copy_(rn.to(device=device, dtype=b2.w_up.dtype))

        # w_down: exact (rms + 1e-6) * sqrt(F) preservation to machine precision!
        b2.w_down.zero_()
        for p in range(4):
            s_old = float(b1.w_down[p].float().pow(2).sum().item())
            rms1 = math.sqrt(s_old / float(F1 * H1))
            target_rms2 = (rms1 + 1e-6) * math.sqrt(float(F1) / float(F2)) - 1e-6
            target_tot = (target_rms2 ** 2) * float(F2 * H2)
            target_new = max(1e-12, target_tot - s_old)
            b2.w_down[p, :F1, :H1].copy_(b1.w_down[p])
            rn = torch.randn((dF, H2 - H1), generator=gen, dtype=torch.float32)
            rn = rn * math.sqrt(target_new / float(rn.pow(2).sum().item()))
            b2.w_down[p, F1:, H1:].copy_(rn.to(device=device, dtype=b2.w_down.dtype))

    t2b.logit_scale.copy_(t1b.logit_scale)
    t2b.theta_read.fill_(0.0)

    # 3. Mount EXP2's frozen Tier 1 branches natively in t1_mounted_branches (0.000000 BWT!)
    import copy
    for i, br in enumerate(t1_engine.branches):
        br_cp = copy.deepcopy(br).to(device)
        for p in br_cp.parameters():
            p.requires_grad_(False)
        t2.t1_mounted_branches.append(br_cp)
        lbl = t1_engine.node_tags[i + 1] if (i + 1) < len(t1_engine.node_tags) else f"T1_N{i+1}"
        t2.t1_labels.append(lbl)

    t2.init_ddr5_pools(device)
    return t2


@torch.no_grad()
def activate_tier2_warmstart(base_mod: StemSeedBackboneT2, gamma_init: float = 0.10, seed: int = 42) -> None:
    """Break symmetry AFTER Stage 3A G1 audit: skew-symmetric cross-head coupling + theta_read."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
    std_b = float(gamma_init) / math.sqrt(128.0)
    for blk in base_mod.blocks:
        B = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * std_b).to(
            device=blk.head_mix.M.device, dtype=blk.head_mix.M.dtype
        )
        blk.head_mix.M[:128, 128:].add_(B)
        blk.head_mix.M[128:, :128].sub_(B.t())
        # Mild symmetry-breaking init on new light-cone heads [128:256]
        for attr, sc in (("kappas", 0.08), ("omega_a", 0.05), ("omega_b", 0.05), ("gammas", 0.03)):
            t = getattr(blk.core, attr)
            noise = (torch.randn((1, 128), generator=gen, dtype=torch.float32) * sc).to(device=t.device, dtype=t.dtype)
            t[:, 128:].copy_(noise)
    base_mod.theta_read.fill_(float(gamma_init))


def save_exp3_checkpoint(path: str, engine: SUPERNOVAUpscaledEngine, extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Wake all branches before saving clean CPU state dict
    for i in range(len(engine.t1_mounted_branches)):
        engine.ensure_t1_hot(i)
    for i in range(len(engine.t2_branches)):
        engine.ensure_t2_hot(i)
    payload = {
        "t1_labels": list(engine.t1_labels),
        "t2_labels": list(engine.t2_labels),
        "state_dict": engine.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_exp3_checkpoint(path: str, device: torch.device) -> Tuple[SUPERNOVAUpscaledEngine, dict]:
    from exp2_core_engine import FractalStemNode
    ck = torch.load(path, map_location=device, weights_only=False)
    eng = SUPERNOVAUpscaledEngine(use_triton=True).to(device)
    for lbl in ck.get("t1_labels", []):
        eng.t1_mounted_branches.append(FractalStemNode(use_triton=True).to(device))
        eng.t1_labels.append(lbl)
    for lbl in ck.get("t2_labels", []):
        eng.t2_branches.append(FractalStemNodeT2(use_triton=True).to(device))
        eng.t2_labels.append(lbl)
    eng.load_state_dict(ck["state_dict"], strict=True)
    eng.init_ddr5_pools(device)
    return eng, ck
