"""SUPERNOVA Core Architecture Library (Native Single-GPU & Dual-GPU TP=2).

Implements:
  - Arm 0: LlamaBaselineTransformer (modern Llama-grade: RoPE, RMSNorm, SwiGLU,
    Flash SDPA, weight-tied VocabParallelEmbedding 32K BPE, Megatron TP=2).
  - Arm 1 & Arm 2: SupernovaModel (0-vocab Fermat Prime-Hopping Harmonic Codec,
    exact trig de-rotation zero-head decoder, Three-Tier Z2 energy potential,
    ConjugatePhaseMirror with Dual-Temp switching, Theorem 13 Metabolic O(1)
    causal recurrence, Theorem 10B Normalized Dynamic Butterfly Controller,
    exact Krein-conserving & analytically reversible FractalCognitiveCluster,
    Cayley O(H) connectome, native fractal-node-sharded TP=2).

Maps 1-to-1 to SUPERNOVA/通用型ai設計.py and the 4 Lean 4 verification suites:
  1. CoreMinimalVerification.lean
  2. AdvancedMultiHeadAddressing.lean
  3. FractalNodeClusterVerification.lean
  4. FastButterflyVerification.lean
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_TRAINER_SCRIPTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "supernova-ascent-trainer", "scripts")
)
if _TRAINER_SCRIPTS not in sys.path:
    sys.path.insert(0, _TRAINER_SCRIPTS)

from tp2_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    copy_to_tp,
    count_unique_global_params,
    gather_from_tp,
    gather_from_tp_reduce_scatter,
    mark_sharded,
    mark_sum_grad,
    tp_all_gather_nograd,
    tp_all_reduce_sum,
    tp_all_reduce_sum_nograd,
    vocab_parallel_cross_entropy,
)
from triton_supernova_ops import (
    butterfly_forward,
    butterfly_inverse,
    derotate_wave,
    metabolic_scan,
)


def phi_max_for_depth(num_layers: int, phi_total: float = 0.96) -> float:
    """Scale per-layer Lorentz boost bound as O(1/L) to avoid FP64 cancellation wall."""
    return min(0.08, float(phi_total) / float(max(1, num_layers)))


# ==============================================================================
# Core Orthogonal & Harmonic Primitives (Modules I, III, VI, X, XI)
# ==============================================================================


class CayleyOrthogonalLinear(nn.Module):
    """Module VI: Exact orthogonal matrix via Cayley map W = (I + A)^(-1) (I - A).

    Always solves in FP32 to guarantee strict orthogonality W^T W = I.
    """

    def __init__(self, dim: int, init_scale: float = 0.05):
        super().__init__()
        self.dim = dim
        self.M = nn.Parameter(torch.randn(dim, dim) * init_scale)
        self.register_buffer("I", torch.eye(dim, dtype=torch.float32), persistent=False)

    def get_matrix(self) -> torch.Tensor:
        work_dtype = torch.float64 if self.M.dtype == torch.float64 else torch.float32
        M_f = self.M.to(dtype=work_dtype)
        A = 0.5 * (M_f - M_f.t())
        I = self.I.to(device=M_f.device, dtype=work_dtype)
        # Solve (I + A) W = (I - A)
        return torch.linalg.solve(I + A, I - A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.get_matrix().to(dtype=x.dtype)
        return F.linear(x, W)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        W = self.get_matrix().to(dtype=y.dtype)
        return F.linear(y, W.t())


class FastButterflyOrthogonal(nn.Module):
    """Exact Lean 4 FastButterflyVerification.lean O(d log d) orthogonal operator."""

    def __init__(self, dim: int, init_scale: float = 0.05, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        S = int(round(math.log2(dim)))
        assert (1 << S) == dim, f"FastButterflyOrthogonal dim={dim} must be power of 2"
        self.dim = dim
        self.S = S
        self.use_triton = use_triton
        p = nn.Parameter(torch.randn(S, dim // 2) * init_scale)
        if sharded:
            mark_sharded(p)
        self.thetas = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return butterfly_forward(x, self.thetas, use_triton=self.use_triton)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return butterfly_inverse(y, self.thetas, use_triton=self.use_triton)


class PerNodeFastButterfly(nn.Module):
    """Independent learnable FastButterflyOrthogonal per local cognitive node."""

    def __init__(self, num_nodes: int, dim: int, init_scale: float = 0.05, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        S = int(round(math.log2(dim)))
        assert (1 << S) == dim
        self.num_nodes = num_nodes
        self.dim = dim
        self.S = S
        self.use_triton = use_triton
        p = nn.Parameter(torch.randn(num_nodes, S, dim // 2) * init_scale)
        if sharded:
            mark_sharded(p)
        self.thetas = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D)
        B, H, T, D = x.shape
        th = self.thetas.unsqueeze(0).unsqueeze(2).expand(B, H, T, self.S, D // 2)
        return butterfly_forward(x, th, use_triton=self.use_triton)


class FermatHarmonicCodec(nn.Module):
    """Tokenizer-Free Fermat Prime-Hopping Harmonic Codec & Zero-Head Decoder.

    Uses the EXACT trigonometric angle-addition identity in decode_logits so we
    NEVER materialize a (B, T, 257, D) tensor (runs cleanly up to T=16K+!).
    """

    def __init__(
        self,
        half_d: int,
        use_z2_potential: bool = True,
        beta_noise: float = 0.08,
        beta_crisis: float = 0.35,
        use_triton: bool = True,
        init_logit_scale: float = 8.0,
    ):
        super().__init__()
        self.half_d = half_d
        self.dim = 2 * half_d
        self.use_z2_potential = use_z2_potential
        self.beta_noise = beta_noise
        self.beta_crisis = beta_crisis
        self.use_triton = use_triton

        m = torch.arange(1, half_d + 1, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (torch.arange(half_d, dtype=torch.float32) / half_d))
        self.register_buffer("m", m)
        self.register_buffer("freqs", freqs)

        # Fermat prime 257, coprime step 131 (bijective permutation mod 257)
        b_all = torch.arange(257, dtype=torch.long)
        hop = (131 * b_all) % 257
        base_phase = (2.0 * math.pi * hop.float()) / 257.0
        self.register_buffer("base_phase", base_phase)

        # Precompute fixed (257, D) static Fermat harmonic basis (0 trainable params!)
        static_angle = base_phase.unsqueeze(-1) * m.unsqueeze(0)  # (257, half_d)
        static_basis = torch.cat([torch.cos(static_angle), torch.sin(static_angle)], dim=-1)
        self.register_buffer("static_basis", static_basis)

        # Learnable orthogonal mixing P in O(D) via FastButterfly (only O(D log D) params)
        self.P_param = FastButterflyOrthogonal(self.dim, init_scale=0.05, use_triton=use_triton)
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale), dtype=torch.float32))
        # S4(a) destructive optical symmetry toggle (P / P^T tie)
        self.sym_codec_tie = True
        self.untied_dec_proj: Optional[nn.Linear] = None

    @staticmethod
    def compute_utf8_states_np(byte_arr):
        """Fast CPU NumPy UTF-8 FSM state tracker (0, 1, 2, 3)."""
        import numpy as np
        arr = np.asarray(byte_arr, dtype=np.int32)
        if arr.ndim == 1:
            out = np.zeros_like(arr)
            s = 0
            for t in range(arr.shape[0]):
                out[t] = s
                b = int(arr[t])
                if s == 0:
                    if b <= 191 or b == 256:
                        s = 0
                    elif b <= 223:
                        s = 1
                    elif b <= 239:
                        s = 2
                    else:
                        s = 3
                else:
                    s -= 1
            return out
        B, T = arr.shape
        out = np.zeros((B, T), dtype=np.int64)
        s = np.zeros(B, dtype=np.int64)
        for t in range(T):
            out[:, t] = s
            b = arr[:, t]
            next_s0 = np.where((b <= 191) | (b == 256), 0,
                      np.where(b <= 223, 1,
                      np.where(b <= 239, 2, 3)))
            s = np.where(s == 0, next_s0, s - 1)
        return out

    @staticmethod
    def compute_utf8_states(byte_ids: torch.Tensor) -> torch.Tensor:
        """Compute UTF-8 FSM states (prefer precomputed CPU states for training loops)."""
        B, T = byte_ids.shape
        states = torch.zeros_like(byte_ids)
        s = torch.zeros(B, dtype=torch.long, device=byte_ids.device)
        for t in range(T):
            states[:, t] = s
            b = byte_ids[:, t]
            next_s0 = torch.where((b <= 191) | (b == 256), 0,
                      torch.where(b <= 223, 1,
                      torch.where(b <= 239, 2, 3)))
            s = torch.where(s == 0, next_s0, s - 1)
        return states

    @staticmethod
    def get_utf8_valid_mask(utf8_s: torch.Tensor) -> torch.Tensor:
        """Theorem 8 deterministic UTF-8 FSM validity mask over 0..256."""
        b_grid = torch.arange(257, device=utf8_s.device).view(1, 1, 257)
        s_grid = utf8_s.unsqueeze(-1)
        valid_s0 = (b_grid <= 127) | ((b_grid >= 194) & (b_grid <= 244)) | (b_grid == 256)
        valid_cont = (b_grid >= 128) & (b_grid <= 191)
        return torch.where(s_grid == 0, valid_s0, valid_cont)

    def three_tier_z2_potential(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Theorem 2: Three-tier Z2 energy potential (noise / normal / Black Swan crisis)."""
        p = torch.zeros_like(byte_ids, dtype=torch.float32)
        p = torch.where(byte_ids <= 127, torch.full_like(p, -self.beta_noise), p)
        p = torch.where((byte_ids >= 245) & (byte_ids <= 255), torch.full_like(p, self.beta_crisis), p)
        return p

    def encode(
        self,
        byte_ids: torch.Tensor,
        utf8_s: Optional[torch.Tensor] = None,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = byte_ids.shape
        device = byte_ids.device
        if utf8_s is None:
            utf8_s = self.compute_utf8_states(byte_ids)
        if pos_ids is None:
            pos_t = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(0).expand(B, T)
        else:
            pos_t = pos_ids.float()

        phase = (
            self.base_phase[byte_ids].unsqueeze(-1) * self.m
            + utf8_s.unsqueeze(-1).float() * (2.0 * math.pi / 3.0)
        )
        wave = torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)
        return self.P_param.forward(wave)

    def set_sym_codec_tie(self, enabled: bool) -> None:
        self.sym_codec_tie = bool(enabled)
        if not self.sym_codec_tie and self.untied_dec_proj is None:
            proj = nn.Linear(self.dim, self.dim, bias=False)
            nn.init.normal_(proj.weight, std=1.0 / math.sqrt(self.dim))
            self.untied_dec_proj = proj.to(device=self.logit_scale.device, dtype=self.logit_scale.dtype)

    def decode_raw_resonance(
        self,
        out_wave: torch.Tensor,
        utf8_s: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact O(B * T * D * 257) translation-invariant zero-head decoding via trig identity.

        Relative positional modulation lives inside ConjugatePhaseMirror (RoPE) so
        the codec stays strictly translation-equivariant and extrapolates 1K -> 16K!
        """
        B, T, _ = out_wave.shape
        device = out_wave.device
        if self.sym_codec_tie or self.untied_dec_proj is None:
            u = self.P_param.inverse(out_wave.float())
        else:
            # S4(a) broken P / P^T symmetry: untied non-orthogonal decode linear map
            u = self.untied_dec_proj(out_wave.to(dtype=self.untied_dec_proj.weight.dtype)).float()
        psi = (utf8_s.unsqueeze(-1).float() * (2.0 * math.pi / 3.0)).expand(B, T, self.half_d).contiguous()
        u_tilde = derotate_wave(u, psi, use_triton=self.use_triton)
        basis = self.static_basis.to(dtype=u_tilde.dtype, device=device)
        return F.linear(u_tilde, basis) / float(self.half_d)

    def decode_logits(
        self,
        out_wave: torch.Tensor,
        utf8_s: torch.Tensor,
        pos_ids: Optional[torch.Tensor] = None,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (masked_or_raw_logits, raw_unscaled_resonance)."""
        raw_res = self.decode_raw_resonance(out_wave, utf8_s, pos_ids=pos_ids)
        logits = raw_res * self.logit_scale.clamp(min=0.5, max=100.0)
        if apply_utf8_mask:
            mask = self.get_utf8_valid_mask(utf8_s)
            if is_utf8_text is not None:
                # Gate mask per sequence: True -> enforce UTF-8 FSM; False -> raw 0..255 binary stream
                text_flag = is_utf8_text.view(B := out_wave.shape[0], 1, 1).bool()
                # For binary streams, allow 0..255 only (mask EOS 256)
                bin_mask = torch.ones_like(mask)
                bin_mask[:, :, 256] = False
                eff_mask = torch.where(text_flag, mask, bin_mask)
            else:
                eff_mask = mask
            logits = logits.masked_fill(~eff_mask, -1e4)
        return logits, raw_res


# ==============================================================================
# Resonance Mirror & Theorem 13 Metabolic O(1) Causal Recurrence
# ==============================================================================


class ConjugatePhaseMirror(nn.Module):
    """Parameter-light Conjugate Phase Resonance Mirror (single-stream K=V=x!).

    Uses norm-preserving orthogonal query phase-shift FastButterflyOrthogonal on Q
    with zero W_K / W_V projection matrices, obeying Lean 4 Theorem 3 energy bound.
    Supports runtime temp_override for Dual-Temp Switching (train=2.0 -> infer=10^2..10^5).
    """

    def __init__(self, node_dim: int, num_local_nodes: int, init_temp: float = 2.0, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        self.node_dim = node_dim
        self.num_local_nodes = num_local_nodes
        self.half_d = node_dim // 2
        self.init_temp = init_temp
        lt = nn.Parameter(torch.full((num_local_nodes,), math.log(init_temp), dtype=torch.float32))
        if sharded:
            mark_sharded(lt)
        self.log_temp = lt
        self.q_shift = PerNodeFastButterfly(num_local_nodes, node_dim, init_scale=0.1, use_triton=use_triton, sharded=sharded)
        # Norm-preserving relative position RoPE (single-stream K_pre = V = x!)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, node_dim, 2, dtype=torch.float32) / node_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, T: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        t = torch.arange(T, device=device, dtype=work_dt)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=work_dt))
        return torch.cos(freqs).view(1, 1, T, -1).to(dtype=dtype), torch.sin(freqs).view(1, 1, T, -1).to(dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        temp_override: Optional[float] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        # x: (B, H_local, T, D)
        B, H, T, D = x.shape
        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
        else:
            cos, sin = self._rope_cos_sin(T, x.device, x.dtype)
        q = apply_rope(self.q_shift(x), cos, sin)
        k = apply_rope(x, cos, sin)
        if temp_override is not None:
            temp = torch.full((1, H, 1, 1), float(temp_override), device=x.device, dtype=x.dtype)
        else:
            temp = self.log_temp.clamp(-1.0, 9.0).exp().view(1, H, 1, 1).to(dtype=x.dtype)
        # Flash SDPA divides by sqrt(D); cancel it and divide by half_d instead
        scale_factor = (math.sqrt(D) / float(self.half_d)) * temp
        q_scaled = (q * scale_factor).contiguous()
        k_c = k.contiguous()
        # K_pre = V = x (single shared KV stream, strictly causal, norm-preserving RoPE!)
        # Ensure stride(-1) == 1 so Blackwell FlashAttention / cuDNN SDPA always engages!
        v_c = x.contiguous()
        out = F.scaled_dot_product_attention(q_scaled, k_c, v_c, attn_mask=None, is_causal=True)
        return out


class MetabolicCausalRecurrence(nn.Module):
    """Lean 4 Theorem 13: Exponential-decay causal recurrence with O(1) inference state.

    Uses Blackwell sm_120 Triton fused 2-level scan (FP32 accumulators) when available,
    falling back cleanly to exact chunked matrix scan on CPU / FP64.
    """

    def __init__(self, num_local_nodes: int, chunk_size: int = 64, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        self.num_local_nodes = num_local_nodes
        self.chunk_size = chunk_size
        self.use_triton = use_triton
        # Init decay gamma ~ [0.70 .. 0.985] across heads
        init_gammas = torch.linspace(0.70, 0.985, num_local_nodes)
        init_u = ((init_gammas - 0.5) / 0.4999).clamp(1e-3, 1.0 - 1e-3)
        dl = nn.Parameter(torch.log(init_u / (1.0 - init_u)))
        if sharded:
            mark_sharded(dl)
        self.decay_logit = dl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H_local, T, D)
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        gamma = 0.5 + 0.4999 * torch.sigmoid(self.decay_logit.to(work_dt))
        return metabolic_scan(x, gamma, use_triton=self.use_triton, chunk_size=self.chunk_size)


# ==============================================================================
# Dynamic Butterfly Angle Controller & Exact Krein Fractal Cluster
# ==============================================================================


class DynamicButterflyAngleController(nn.Module):
    """Computes bounded Givens angles for dynamic FastButterfly rotation.

    Uses:
      - Theorem 10B Normalized Controller Guard (configurable for 320-layer ablation)
      - Causal depthwise Conv1d(k=4) for 3/4-byte UTF-8 boundary cohesion
      - ConjugatePhaseMirror on global resonance layers OR MetabolicCausalRecurrence on local layers
      - Full-width Megatron TP=2 SwiGLU MLP (ColumnParallelLinear + RowParallelLinear)
        for pure cuBLAS Tensor Core efficiency & exact TP=1 <-> TP=2 equivalence!
    """

    def __init__(
        self,
        num_local_nodes: int,
        node_dim: int,
        ffn_hidden: int,
        use_mirror: bool = False,
        init_temp: float = 2.0,
        theta_max: float = 1.2,
        causal_kernel: int = 4,
        use_norm_guard: bool = True,
        use_triton: bool = True,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        self.H = num_local_nodes
        self.num_global_nodes = num_local_nodes * tp_size
        self.D = node_dim
        self.d_model = self.num_global_nodes * node_dim
        self.S = int(round(math.log2(node_dim)))
        self.node_angles = self.S * (node_dim // 2)
        self.total_angles = self.num_global_nodes * self.node_angles
        # Ensure ffn_hidden is divisible by tp_size
        if ffn_hidden % tp_size != 0:
            ffn_hidden = ffn_hidden + (tp_size - (ffn_hidden % tp_size))
        self.ffn_hidden = ffn_hidden
        self.use_mirror = use_mirror
        self.theta_max = theta_max
        self.causal_kernel = causal_kernel
        self.use_norm_guard = use_norm_guard
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        sharded = tp_size > 1
        # Causal depthwise conv (per local node, per channel)
        cw = nn.Parameter(torch.randn(num_local_nodes * node_dim, 1, causal_kernel) * 0.02)
        cb = nn.Parameter(torch.zeros(num_local_nodes * node_dim))
        if sharded:
            mark_sharded(cw)
            mark_sharded(cb)
        self.dw_conv_w = cw
        self.dw_conv_b = cb

        if use_mirror:
            self.seq_mixer = ConjugatePhaseMirror(node_dim, num_local_nodes, init_temp=init_temp, use_triton=use_triton, sharded=sharded)
        else:
            self.seq_mixer = MetabolicCausalRecurrence(num_local_nodes, chunk_size=64, use_triton=use_triton, sharded=sharded)

        # Megatron TP=2 dense SwiGLU MLP (pure cuBLAS Tensor Cores, exact TP=1 <-> TP=2!)
        self.gate_proj = ColumnParallelLinear(
            self.d_model, ffn_hidden, bias=False, gather_output=False,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        self.up_proj = ColumnParallelLinear(
            self.d_model, ffn_hidden, bias=False, gather_output=False,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        self.down_proj = RowParallelLinear(
            ffn_hidden, self.total_angles, bias=False, input_is_parallel=True,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        # Small non-zero init so gate_proj, up_proj, conv, and seq_mixer receive step-1 gradients!
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.015)

    def forward(
        self,
        x_local: torch.Tensor,
        temp_override: Optional[float] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        # x_local: (B, T, H_local, D)
        B, T, H, D = x_local.shape
        if self.use_norm_guard:
            # Theorem 10B: bounded sensitivity guard against high-energy amplification
            work_dt = torch.float64 if x_local.dtype == torch.float64 else torch.float32
            norm = x_local.to(work_dt).norm(dim=-1, keepdim=True) / math.sqrt(D)
            z = x_local / (norm + 1.0).to(dtype=x_local.dtype)
        else:
            z = x_local

        # Local causal depthwise Conv1d (left-padded by causal_kernel - 1)
        z_conv_in = z.permute(0, 2, 3, 1).reshape(B, H * D, T)
        z_conv_in = F.pad(z_conv_in, (self.causal_kernel - 1, 0))
        z_conv = F.conv1d(z_conv_in, self.dw_conv_w, self.dw_conv_b, groups=H * D)
        # Keep last dim contiguous (stride(-1)==1) so Blackwell FlashAttention / cuDNN SDPA engages!
        z_conv = z_conv.view(B, H, D, T).permute(0, 1, 3, 2).contiguous()  # (B, H, T, D)

        # Residual local sequence mixing (either global ConjugatePhaseMirror or O(1) Metabolic recurrence)
        if self.use_mirror:
            mixed = self.seq_mixer(z_conv, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
        else:
            mixed = self.seq_mixer(z_conv)

        h_local = (z_conv + mixed).permute(0, 2, 1, 3)  # (B, T, H_local, D)
        if self.tp_size > 1:
            if torch.is_grad_enabled():
                h_full = gather_from_tp(h_local, dim=2, tp_group=self.tp_group)
            else:
                h_full = tp_all_gather_nograd(h_local, dim=2, tp_group=self.tp_group)
        else:
            h_full = h_local
        h_flat = h_full.reshape(B, T, self.d_model)

        # Dense Megatron SwiGLU Tensor Core projection -> bounded Givens angles
        hidden = F.silu(self.gate_proj(h_flat)) * self.up_proj(h_flat)
        ang_all = self.down_proj(hidden).view(B, T, self.num_global_nodes, self.S, D // 2)
        if self.tp_size > 1:
            # Exact adjoint: backward sums per-rank angle gradients so both ranks
            # receive the full gradient for down_proj, gate_proj, and up_proj!
            if torch.is_grad_enabled():
                ang_all = copy_to_tp(ang_all, self.tp_group)
            start = self.tp_rank * H
            ang_local = ang_all[:, :, start:start + H, :, :]
        else:
            ang_local = ang_all
        return self.theta_max * torch.tanh(ang_local)


class FractalCognitiveCluster(nn.Module):
    """Exact Krein-Conserving & Analytically Reversible Fractal Node Cluster.

    Native TP=2: each GPU owns H_local = H // 2 nodes (zero comm in controllers &
    butterflies!), executing only:
      - 1 tiny scalar-per-token all_reduce for global Krein invariant E_inv
      - 1 all_gather for cross-node Cayley orthogonal connectome R in O(H)
    """

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        ffn_hidden: int,
        use_mirror: bool = False,
        init_temp: float = 2.0,
        phi_max: float = 0.08,
        E_scale: float = 64.0,
        theta_max: float = 1.2,
        use_norm_guard: bool = True,
        use_triton: bool = True,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        assert num_nodes % tp_size == 0, f"num_nodes={num_nodes} not divisible by tp_size={tp_size}"
        self.num_nodes = num_nodes
        self.H_local = num_nodes // tp_size
        self.node_dim = node_dim
        self.phi_max = phi_max
        self.E_scale = E_scale
        self.use_triton = use_triton
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        self.ctrl_minus = DynamicButterflyAngleController(
            self.H_local, node_dim, ffn_hidden,
            use_mirror=use_mirror, init_temp=init_temp, theta_max=theta_max,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        self.ctrl_plus = DynamicButterflyAngleController(
            self.H_local, node_dim, ffn_hidden,
            use_mirror=use_mirror, init_temp=init_temp, theta_max=theta_max,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        # Tiny cross-node Cayley orthogonal connectome R in O(H) (replicated across TP ranks)
        self.route_R = CayleyOrthogonalLinear(num_nodes, init_scale=0.05)
        if tp_size > 1:
            mark_sum_grad(self.route_R.M)
        # S4 destructive symmetry-law ablation toggles (all True by default!)
        self.sym_dual_sector_z2 = True
        self.sym_bidirectional_time = True
        self.sym_butterfly_orth = True
        self.nonorth_mix_m: Optional[nn.Parameter] = None
        self.nonorth_mix_p: Optional[nn.Parameter] = None

    def set_sym_butterfly_orth(self, enabled: bool) -> None:
        self.sym_butterfly_orth = bool(enabled)
        if not self.sym_butterfly_orth and self.nonorth_mix_m is None:
            dev = self.route_R.M.device
            wm = nn.Parameter(torch.eye(self.node_dim, device=dev).unsqueeze(0).repeat(self.H_local, 1, 1) + torch.randn(self.H_local, self.node_dim, self.node_dim, device=dev) * 0.01)
            wp = nn.Parameter(torch.eye(self.node_dim, device=dev).unsqueeze(0).repeat(self.H_local, 1, 1) + torch.randn(self.H_local, self.node_dim, self.node_dim, device=dev) * 0.01)
            if self.tp_size > 1:
                mark_sharded(wm); mark_sharded(wp)
            self.nonorth_mix_m = wm
            self.nonorth_mix_p = wp

    def _compute_boost_params(
        self,
        z_p_local: torch.Tensor,
        z_m_local: torch.Tensor,
        differentiable: bool,
        cached_e_inv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Always compute Krein invariant in FP32 (or FP64 when model is FP64)!
        work_dtype = torch.float64 if z_p_local.dtype == torch.float64 else torch.float32
        if cached_e_inv is not None:
            e_inv = cached_e_inv.to(dtype=work_dtype, device=z_p_local.device)
        else:
            e_local = (z_p_local.to(work_dtype).pow(2).sum(dim=(2, 3)) - z_m_local.to(work_dtype).pow(2).sum(dim=(2, 3)))  # (B, T)
            if self.tp_size > 1:
                if differentiable and torch.is_grad_enabled():
                    e_inv = tp_all_reduce_sum(e_local, self.tp_group)
                else:
                    e_inv = tp_all_reduce_sum_nograd(e_local, self.tp_group)
            else:
                e_inv = e_local
        phi = self.phi_max * torch.tanh(e_inv / self.E_scale)
        return torch.cosh(phi).unsqueeze(-1).unsqueeze(-1), torch.sinh(phi).unsqueeze(-1).unsqueeze(-1)

    def _apply_route(
        self,
        u_local: torch.Tensor,
        transpose: bool = False,
        differentiable: bool = True,
        R_cached: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        R = R_cached if R_cached is not None else self.route_R.get_matrix().to(dtype=u_local.dtype)
        if transpose:
            R = R.t()
        B, T, _, D = u_local.shape
        if self.tp_size > 1:
            if differentiable and torch.is_grad_enabled():
                u_full = gather_from_tp_reduce_scatter(u_local, dim=2, tp_group=self.tp_group)
            else:
                u_full = tp_all_gather_nograd(u_local, dim=2, tp_group=self.tp_group)
            start = self.tp_rank * self.H_local
            R_slice = R[start:start + self.H_local, :].contiguous()
            return torch.matmul(R_slice, u_full.reshape(B * T, self.num_nodes, D)).view(B, T, self.H_local, D)
        return torch.matmul(R.contiguous(), u_local.reshape(B * T, self.num_nodes, D)).view(B, T, self.num_nodes, D)

    def forward(
        self,
        X_p_local: torch.Tensor,
        X_m_local: torch.Tensor,
        temp_override: Optional[float] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_e_inv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Alternating exact orthogonal dynamic butterfly steps (0 TP comms!)
        theta_m = self.ctrl_minus(X_p_local, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
        if self.sym_butterfly_orth or self.nonorth_mix_m is None:
            Z_m = butterfly_forward(X_m_local, theta_m, use_triton=self.use_triton)
        else:
            # S4(d) broken O(d) gauge symmetry: unconstrained non-orthogonal mixing
            Z_m = torch.einsum("bthd,hde->bthe", X_m_local, self.nonorth_mix_m.to(dtype=X_m_local.dtype)) + 0.1 * theta_m.mean(dim=(-2, -1)).unsqueeze(-1)

        theta_p = self.ctrl_plus(Z_m, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
        if self.sym_butterfly_orth or self.nonorth_mix_p is None:
            Z_p = butterfly_forward(X_p_local, theta_p, use_triton=self.use_triton)
        else:
            Z_p = torch.einsum("bthd,hde->bthe", X_p_local, self.nonorth_mix_p.to(dtype=X_p_local.dtype)) + 0.1 * theta_p.mean(dim=(-2, -1)).unsqueeze(-1)

        # 2. Exact Krein-conserving Lorentz hyperbolic boost (S4(b) zeros dark sector!)
        if self.sym_dual_sector_z2:
            c, s = self._compute_boost_params(Z_p, Z_m, differentiable=True, cached_e_inv=cached_e_inv)
            c_d, s_d = c.to(dtype=Z_p.dtype), s.to(dtype=Z_p.dtype)
            U_p = c_d * Z_p + s_d * Z_m
            U_m = s_d * Z_p + c_d * Z_m
        else:
            U_p = Z_p
            U_m = torch.zeros_like(Z_m)

        # 3. Cross-node Cayley orthogonal connectome R in O(H) (solved ONCE per cluster!)
        R_mat = self.route_R.get_matrix().to(dtype=U_p.dtype)
        Y_p = self._apply_route(U_p, transpose=False, differentiable=True, R_cached=R_mat)
        Y_m = self._apply_route(U_m, transpose=False, differentiable=True, R_cached=R_mat)
        if not self.sym_bidirectional_time:
            # S4(c) broken time-reversibility: non-invertible dissipative contraction
            Y_p = 0.85 * Y_p + 0.15 * torch.tanh(Y_p)
        return Y_p, Y_m

    @torch.no_grad()
    def inverse(
        self,
        Y_p_local: torch.Tensor,
        Y_m_local: torch.Tensor,
        temp_override: Optional[float] = None,
        use_amp_ctrl: bool = False,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_e_inv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact analytical inverse (boost/butterfly strictly FP32/FP64; optional BF16 ctrl MLP)."""
        work_dtype = torch.float64 if Y_p_local.dtype == torch.float64 or self.ctrl_plus.dw_conv_w.dtype == torch.float64 else torch.float32
        yp_f = Y_p_local.to(dtype=work_dtype)
        ym_f = Y_m_local.to(dtype=work_dtype)

        # 1. Undo cross-node connectome R^T (solved ONCE per cluster!)
        R_mat = self.route_R.get_matrix().to(dtype=work_dtype)
        U_p = self._apply_route(yp_f, transpose=True, differentiable=False, R_cached=R_mat)
        U_m = self._apply_route(ym_f, transpose=True, differentiable=False, R_cached=R_mat)

        # 2. Undo exact Krein-conserving boost (uses exact anchor E_inv when provided!)
        c, s = self._compute_boost_params(U_p, U_m, differentiable=False, cached_e_inv=cached_e_inv)
        Z_p = c * U_p - s * U_m
        Z_m = -s * U_p + c * U_m

        # 3. Undo alternating dynamic butterfly rotations in reverse order
        use_bf16 = use_amp_ctrl and (work_dtype == torch.float32) and Y_p_local.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            theta_p = self.ctrl_plus(Z_m, temp_override=temp_override, rope_cos_sin=rope_cos_sin).to(dtype=work_dtype)
        X_p = butterfly_inverse(Z_p, theta_p, use_triton=self.use_triton)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            theta_m = self.ctrl_minus(X_p, temp_override=temp_override, rope_cos_sin=rope_cos_sin).to(dtype=work_dtype)
        X_m = butterfly_inverse(Z_m, theta_m, use_triton=self.use_triton)
        return X_p, X_m


class _ReversibleSegmentFn(torch.autograd.Function):
    """Exact Reversible Backprop over a contiguous segment of FractalCognitiveCluster blocks.

    Forward runs under torch.no_grad(), saving ONLY the final segment output (Y_p, Y_m).
    Backward analytically inverts each layer in FP32/FP64 (zero forward recompute of earlier
    layers!) and computes exact 1-layer local VJP via torch.autograd.grad.
    """

    @staticmethod
    def forward(
        ctx,
        xp: torch.Tensor,
        xm: torch.Tensor,
        seg_clusters,
        temp_override: Optional[float],
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]],
        use_amp: bool,
        amp_dtype: torch.dtype,
        *seg_params,
    ):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            cp, cm = xp, xm
            for blk in seg_clusters:
                cp, cm = blk(cp, cm, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
        ctx.save_for_backward(cp.detach(), cm.detach())
        ctx.seg_clusters = seg_clusters
        ctx.temp_override = temp_override
        ctx.rope_cos_sin = rope_cos_sin
        ctx.use_amp = use_amp
        ctx.amp_dtype = amp_dtype
        ctx.param_counts = [len(list(b.parameters())) for b in seg_clusters]
        ctx.xp_dtype = xp.dtype
        ctx.xm_dtype = xm.dtype
        return cp, cm

    @staticmethod
    def backward(ctx, grad_yp: torch.Tensor, grad_ym: torch.Tensor):
        yp_cur, ym_cur = ctx.saved_tensors
        seg_clusters = ctx.seg_clusters
        temp_override = ctx.temp_override
        rope_cs = ctx.rope_cos_sin
        use_amp = ctx.use_amp
        amp_dtype = ctx.amp_dtype

        g_p = grad_yp.contiguous()
        g_m = grad_ym.contiguous()
        grads_per_blk: List[List[Optional[torch.Tensor]]] = []

        for blk in reversed(seg_clusters):
            # 1. Exact analytical inverse in no_grad (boost/butterfly FP32/FP64)
            with torch.no_grad():
                xp_prev, xm_prev = blk.inverse(
                    yp_cur, ym_cur, temp_override=temp_override,
                    use_amp_ctrl=use_amp, rope_cos_sin=rope_cs,
                )
            # 2. 1-layer local VJP under matching autocast context
            blk_params = list(blk.parameters())
            in_dtype = yp_cur.dtype
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                in_p = xp_prev.to(dtype=in_dtype).detach().requires_grad_(True)
                in_m = xm_prev.to(dtype=in_dtype).detach().requires_grad_(True)
                out_p, out_m = blk(in_p, in_m, temp_override=temp_override, rope_cos_sin=rope_cs)
                d_all = torch.autograd.grad(
                    (out_p, out_m),
                    (in_p, in_m, *blk_params),
                    (g_p.to(dtype=out_p.dtype), g_m.to(dtype=out_m.dtype)),
                    allow_unused=True,
                )
            g_p = d_all[0].detach() if d_all[0] is not None else torch.zeros_like(in_p)
            g_m = d_all[1].detach() if d_all[1] is not None else torch.zeros_like(in_m)
            grads_per_blk.append(list(d_all[2:]))
            yp_cur, ym_cur = xp_prev.to(dtype=in_dtype), xm_prev.to(dtype=in_dtype)

        # Reorder grads from reversed back to forward cluster order
        all_param_grads: List[Optional[torch.Tensor]] = []
        for g_blk in reversed(grads_per_blk):
            all_param_grads.extend(g_blk)
        return (g_p.to(dtype=ctx.xp_dtype), g_m.to(dtype=ctx.xm_dtype), None, None, None, None, None, *all_param_grads)


# ==============================================================================
# Arm 1 / Arm 2 Full Model: SupernovaModel
# ==============================================================================


@dataclass
class SupernovaConfig:
    name: str
    num_nodes: int = 8
    node_dim: int = 64
    num_layers: int = 12
    ffn_hidden: int = 128
    mirror_every: int = 3
    init_temp: float = 2.0
    phi_max: float = 0.08
    theta_max: float = 1.2
    use_norm_guard: bool = True
    use_z2_potential: bool = True
    use_triton: bool = True
    use_reversible: bool = False
    rev_num_segments: int = 4
    sym_codec_tie: bool = True
    sym_dual_sector_z2: bool = True
    sym_bidirectional_time: bool = True
    sym_butterfly_orth: bool = True
    tp_size: int = 1
    tp_rank: int = 0

    @property
    def d_model(self) -> int:
        return self.num_nodes * self.node_dim


class SupernovaModel(nn.Module):
    """Pure-blood SUPERNOVA: 0-vocab, 0-head, Krein-conserving, reversible."""

    def __init__(self, cfg: SupernovaConfig, tp_group: Optional[dist.ProcessGroup] = None):
        super().__init__()
        self.cfg = cfg
        self.tp_size = cfg.tp_size
        self.tp_rank = cfg.tp_rank
        self.tp_group = tp_group
        self.H_local = cfg.num_nodes // cfg.tp_size
        self.D = cfg.d_model
        self.half_d = self.D // 2

        self.codec = FermatHarmonicCodec(
            half_d=self.half_d,
            use_z2_potential=cfg.use_z2_potential,
            use_triton=cfg.use_triton,
        )
        self.clusters = nn.ModuleList([
            FractalCognitiveCluster(
                num_nodes=cfg.num_nodes,
                node_dim=cfg.node_dim,
                ffn_hidden=cfg.ffn_hidden,
                use_mirror=(l % cfg.mirror_every == 0),
                init_temp=cfg.init_temp,
                phi_max=cfg.phi_max,
                E_scale=float(self.half_d),
                theta_max=cfg.theta_max,
                use_norm_guard=cfg.use_norm_guard,
                use_triton=cfg.use_triton,
                tp_size=cfg.tp_size,
                tp_rank=cfg.tp_rank,
                tp_group=tp_group,
            )
            for l in range(cfg.num_layers)
        ])

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, cfg.node_dim, 2, dtype=torch.float32) / cfg.node_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        if not cfg.sym_codec_tie:
            self.set_sym_codec_tie(False)
        if not cfg.sym_dual_sector_z2:
            for blk in self.clusters:
                blk.sym_dual_sector_z2 = False
        if not cfg.sym_bidirectional_time:
            for blk in self.clusters:
                blk.sym_bidirectional_time = False
        if not cfg.sym_butterfly_orth:
            self.set_sym_butterfly_orth(False)

    def set_sym_codec_tie(self, enabled: bool) -> None:
        self.cfg.sym_codec_tie = bool(enabled)
        self.codec.set_sym_codec_tie(enabled)

    def set_sym_butterfly_orth(self, enabled: bool) -> None:
        self.cfg.sym_butterfly_orth = bool(enabled)
        for blk in self.clusters:
            blk.set_sym_butterfly_orth(enabled)

    def _get_rope_cos_sin(self, T: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        t = torch.arange(T, device=device, dtype=work_dt)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=work_dt))
        return torch.cos(freqs).view(1, 1, T, -1).to(dtype=dtype), torch.sin(freqs).view(1, 1, T, -1).to(dtype=dtype)

    def encode_to_sectors(
        self,
        byte_ids: torch.Tensor,
        utf8_s: Optional[torch.Tensor] = None,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = byte_ids.shape
        if utf8_s is None:
            utf8_s = self.codec.compute_utf8_states(byte_ids)
        base_wave = self.codec.encode(byte_ids, utf8_s=utf8_s, pos_ids=pos_ids)
        X_p_full = base_wave.view(B, T, self.cfg.num_nodes, self.cfg.node_dim)
        start = self.tp_rank * self.H_local
        X_p_local = X_p_full[:, :, start:start + self.H_local, :].contiguous()
        # Active dark sector initialized via parity reflection (non-zero well-conditioned Krein energy!)
        X_m_local = 0.5 * torch.flip(X_p_local, dims=[-1])
        if self.cfg.use_z2_potential:
            pot = self.codec.three_tier_z2_potential(byte_ids).view(B, T, 1, 1).to(dtype=X_p_local.dtype)
            # Modulate dark sector gently with Three-Tier Z2 energy potential (noise/normal/Black Swan)
            X_m_local = X_m_local * (1.0 + pot)
        return X_p_local, X_m_local, utf8_s

    def gather_visible_wave(self, X_p_local: torch.Tensor, differentiable: bool = True) -> torch.Tensor:
        if self.tp_size > 1:
            if differentiable and torch.is_grad_enabled():
                X_p_full = gather_from_tp(X_p_local, dim=2, tp_group=self.tp_group)
            else:
                X_p_full = tp_all_gather_nograd(X_p_local, dim=2, tp_group=self.tp_group)
        else:
            X_p_full = X_p_local
        return X_p_full.reshape(X_p_full.shape[0], X_p_full.shape[1], self.D)

    def forward_wave_only(
        self,
        X_p_local: torch.Tensor,
        X_m_local: torch.Tensor,
        temp_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[float, float, float]]]:
        """Run backbone clusters only (for 100x Black Swan SNR & 320-layer rewind tests)."""
        energies: List[Tuple[float, float, float]] = []

        def _measure(xp, xm):
            ep_l = xp.detach().float().pow(2).sum(dim=(2, 3)).mean()
            em_l = xm.detach().float().pow(2).sum(dim=(2, 3)).mean()
            if self.tp_size > 1 and dist.is_initialized():
                ep_l = tp_all_reduce_sum_nograd(ep_l, self.tp_group)
                em_l = tp_all_reduce_sum_nograd(em_l, self.tp_group)
            ep, em = float(ep_l.item()), float(em_l.item())
            return (ep, em, ep - em)

        energies.append(_measure(X_p_local, X_m_local))
        xp, xm = X_p_local, X_m_local
        rope_cs = self._get_rope_cos_sin(xp.shape[1], xp.device, xp.dtype)
        for cluster in self.clusters:
            xp, xm = cluster(xp, xm, temp_override=temp_override, rope_cos_sin=rope_cs)
            energies.append(_measure(xp, xm))
        return xp, xm, energies

    def forward(
        self,
        byte_ids: torch.Tensor,
        utf8_s_in: Optional[torch.Tensor] = None,
        utf8_s_target: Optional[torch.Tensor] = None,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        temp_override: Optional[float] = None,
        return_telemetry: bool = False,
    ):
        X_p, X_m, s_in = self.encode_to_sectors(byte_ids, utf8_s=utf8_s_in)
        if return_telemetry:
            X_p, X_m, energies = self.forward_wave_only(X_p, X_m, temp_override=temp_override)
        else:
            use_amp = torch.is_autocast_enabled("cuda") if hasattr(torch, "is_autocast_enabled") else False
            amp_dt = torch.get_autocast_dtype("cuda") if use_amp else X_p.dtype
            rope_dt = amp_dt if use_amp else X_p.dtype
            rope_cs = self._get_rope_cos_sin(X_p.shape[1], X_p.device, rope_dt)
            if self.cfg.use_reversible and self.training and torch.is_grad_enabled():
                L = len(self.clusters)
                n_seg = max(1, min(self.cfg.rev_num_segments, L))
                seg_sz = max(1, math.ceil(L / n_seg))
                for s_i in range(0, L, seg_sz):
                    seg = list(self.clusters[s_i:min(L, s_i + seg_sz)])
                    seg_params = [p for b in seg for p in b.parameters()]
                    X_p, X_m = _ReversibleSegmentFn.apply(
                        X_p, X_m, seg, temp_override, rope_cs, use_amp, amp_dt, *seg_params
                    )
            else:
                for cluster in self.clusters:
                    X_p, X_m = cluster(X_p, X_m, temp_override=temp_override, rope_cos_sin=rope_cs)
            energies = None

        out_wave = self.gather_visible_wave(X_p, differentiable=True)
        s_tgt = utf8_s_target if utf8_s_target is not None else s_in
        logits, raw_res = self.codec.decode_logits(
            out_wave,
            utf8_s=s_tgt,
            is_utf8_text=is_utf8_text,
            apply_utf8_mask=apply_utf8_mask,
        )
        if return_telemetry:
            return logits, {
                "raw_res": raw_res,
                "out_wave": out_wave,
                "energies": energies,
            }
        return logits

    def compute_loss(
        self,
        byte_ids: torch.Tensor,
        targets: torch.Tensor,
        utf8_s_in: torch.Tensor,
        utf8_s_target: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        temp_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(
            byte_ids,
            utf8_s_in=utf8_s_in,
            utf8_s_target=utf8_s_target,
            is_utf8_text=is_utf8_text,
            apply_utf8_mask=apply_utf8_mask,
            temp_override=temp_override,
        )
        loss = F.cross_entropy(logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        return loss, logits


# ==============================================================================
# Arm 0 Baseline: Modern Llama-Grade Transformer (Native Megatron TP=2)
# ==============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(dtype=x.dtype) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, head_dim), cos/sin: (1, 1, T, head_dim // 2)
    x1, x2 = x.chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


class LlamaAttentionTP(nn.Module):
    def __init__(self, d_model: int, n_heads: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        super().__init__()
        assert n_heads % tp_size == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.local_heads = n_heads // tp_size
        self.q_proj = ColumnParallelLinear(d_model, d_model, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.k_proj = ColumnParallelLinear(d_model, d_model, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.v_proj = ColumnParallelLinear(d_model, d_model, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.o_proj = RowParallelLinear(d_model, d_model, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.local_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.local_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.local_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, self.local_heads * self.head_dim)
        return self.o_proj(y)


class LlamaSwiGLUTP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(d_model, d_ff, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.up_proj = ColumnParallelLinear(d_model, d_ff, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.down_proj = RowParallelLinear(d_ff, d_model, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaBlockTP(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = LlamaAttentionTP(d_model, n_heads, tp_size, tp_rank, tp_group)
        self.norm2 = RMSNorm(d_model)
        self.mlp = LlamaSwiGLUTP(d_model, d_ff, tp_size, tp_rank, tp_group)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class LlamaConfig:
    name: str
    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 10
    d_ff: int = 1504
    rope_base: float = 10000.0
    tp_size: int = 1
    tp_rank: int = 0


class LlamaBaselineTransformer(nn.Module):
    """Arm 0: Modern Llama-grade decoder-only Transformer (weight-tied 32K BPE, Megatron TP=2)."""

    def __init__(self, cfg: LlamaConfig, tp_group: Optional[dist.ProcessGroup] = None):
        super().__init__()
        self.cfg = cfg
        self.tp_size = cfg.tp_size
        self.tp_rank = cfg.tp_rank
        self.tp_group = tp_group
        self.head_dim = cfg.d_model // cfg.n_heads

        self.tok_emb = VocabParallelEmbedding(
            cfg.vocab_size, cfg.d_model, tp_size=cfg.tp_size, tp_rank=cfg.tp_rank, tp_group=tp_group
        )
        self.blocks = nn.ModuleList([
            LlamaBlockTP(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.tp_size, cfg.tp_rank, tp_group)
            for _ in range(cfg.n_layers)
        ])
        self.norm_f = RMSNorm(cfg.d_model)

        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, T: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dt = torch.float64 if dtype == torch.float64 else torch.float32
        t = torch.arange(T, device=device, dtype=work_dt)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=work_dt))
        return torch.cos(freqs).view(1, 1, T, -1).to(dtype=dtype), torch.sin(freqs).view(1, 1, T, -1).to(dtype=dtype)

    def forward_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        T = hidden.shape[1]
        cos, sin = self._rope_cos_sin(T, hidden.device, hidden.dtype)
        h = hidden
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return self.norm_f(h)

    def forward(self, input_ids: torch.Tensor, return_hidden: bool = False):
        h = self.tok_emb(input_ids)
        h = self.forward_hidden(h)
        local_logits = self.tok_emb.project_logits(h)
        if return_hidden:
            return local_logits, h
        return local_logits

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        reduction: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        local_logits = self.forward(input_ids)
        loss = vocab_parallel_cross_entropy(
            local_logits,
            targets,
            vocab_start=self.tok_emb.vocab_start,
            vocab_end=self.tok_emb.vocab_end,
            ignore_index=-100,
            reduction=reduction,
            tp_group=self.tp_group,
            tp_size=self.tp_size,
        )
        return loss, local_logits


# ==============================================================================
# Strict Parameter Parity Solver (<= ±0.10%)
# ==============================================================================


def _solve_supernova_ffn_hidden(
    target_params: int,
    num_nodes: int,
    node_dim: int,
    num_layers: int,
    mirror_every: int = 3,
    use_triton: bool = True,
) -> int:
    """Solve integer ffn_hidden so global SupernovaModel params match target within <= 0.1%."""
    lo, hi = 16, 4096
    best_f, best_diff = lo, 10**18
    while lo <= hi:
        mid = ((lo + hi) // 2)
        mid = max(2, (mid // 2) * 2)  # Always even so TP=2 divides cleanly!
        cfg = SupernovaConfig(
            name="probe",
            num_nodes=num_nodes,
            node_dim=node_dim,
            num_layers=num_layers,
            ffn_hidden=mid,
            mirror_every=mirror_every,
            use_triton=use_triton,
            tp_size=1,
            tp_rank=0,
        )
        m = SupernovaModel(cfg)
        n = count_unique_global_params(m, tp_size=1)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_f = mid
        if n < target_params:
            lo = mid + 2
        elif n > target_params:
            hi = mid - 2
        else:
            return mid
    return best_f


def get_parity_configs(
    scale: str = "10m",
    use_triton: bool = True,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> Dict[str, dict]:
    """Return exact parameter-locked configs for 10m and 50m scales."""
    if scale == "10m":
        arm0_cfg = LlamaConfig(
            name="arm0_10m",
            vocab_size=32000,
            d_model=192,
            n_heads=6,
            n_layers=8,
            d_ff=580,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        m0 = LlamaBaselineTransformer(LlamaConfig(**{**asdict(arm0_cfg), "tp_size": 1, "tp_rank": 0}))
        n0_total = count_unique_global_params(m0, tp_size=1)
        n0_emb = m0.tok_emb.weight.numel()
        n0_backbone = n0_total - n0_emb

        ffn_total = _solve_supernova_ffn_hidden(n0_total, num_nodes=8, node_dim=32, num_layers=12, mirror_every=3, use_triton=use_triton)
        sn_total_cfg = SupernovaConfig(
            name="supernova_10m_total",
            num_nodes=8, node_dim=32, num_layers=12, ffn_hidden=ffn_total,
            mirror_every=3, use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank,
        )
        return {
            "arm0": {"cfg": arm0_cfg, "target_params": n0_total, "emb_params": n0_emb, "backbone_params": n0_backbone},
            "arm1": {"cfg": sn_total_cfg, "target_params": n0_total},
            "arm2": {"cfg": sn_total_cfg, "target_params": n0_total},
        }

    if scale == "50m":
        arm0_cfg = LlamaConfig(
            name="arm0_50m",
            vocab_size=32000,
            d_model=512,
            n_heads=8,
            n_layers=10,
            d_ff=1504,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        m0 = LlamaBaselineTransformer(LlamaConfig(**{**asdict(arm0_cfg), "tp_size": 1, "tp_rank": 0}))
        n0_total = count_unique_global_params(m0, tp_size=1)
        n0_emb = m0.tok_emb.weight.numel()
        n0_backbone = n0_total - n0_emb

        ffn_total = _solve_supernova_ffn_hidden(n0_total, num_nodes=8, node_dim=64, num_layers=12, mirror_every=3, use_triton=use_triton)
        ffn_bb = _solve_supernova_ffn_hidden(n0_backbone, num_nodes=8, node_dim=64, num_layers=12, mirror_every=3, use_triton=use_triton)
        sn_total_cfg = SupernovaConfig(
            name="supernova_50m_total",
            num_nodes=8, node_dim=64, num_layers=12, ffn_hidden=ffn_total,
            mirror_every=3, use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank,
        )
        sn_bb_cfg = SupernovaConfig(
            name="supernova_33m_backbone",
            num_nodes=8, node_dim=64, num_layers=12, ffn_hidden=ffn_bb,
            mirror_every=3, use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank,
        )
        return {
            "arm0": {"cfg": arm0_cfg, "target_params": n0_total, "emb_params": n0_emb, "backbone_params": n0_backbone},
            "arm1": {"cfg": sn_total_cfg, "target_params": n0_total},
            "arm2": {"cfg": sn_total_cfg, "target_params": n0_total},
            "arm1_backbone": {"cfg": sn_bb_cfg, "target_params": n0_backbone},
            "arm2_backbone": {"cfg": sn_bb_cfg, "target_params": n0_backbone},
        }

    if scale == "150m":
        arm0_cfg = LlamaConfig(
            name="arm0_150m",
            vocab_size=32000,
            d_model=1024,
            n_heads=16,
            n_layers=12,
            d_ff=2240,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        m0 = LlamaBaselineTransformer(LlamaConfig(**{**asdict(arm0_cfg), "tp_size": 1, "tp_rank": 0}))
        n0_total = count_unique_global_params(m0, tp_size=1)
        n0_emb = m0.tok_emb.weight.numel()
        n0_backbone = n0_total - n0_emb

        ffn_total = _solve_supernova_ffn_hidden(n0_total, num_nodes=16, node_dim=64, num_layers=16, mirror_every=4, use_triton=use_triton)
        ffn_bb = _solve_supernova_ffn_hidden(n0_backbone, num_nodes=16, node_dim=64, num_layers=16, mirror_every=4, use_triton=use_triton)
        sn_total_cfg = SupernovaConfig(
            name="supernova_150m_total",
            num_nodes=16, node_dim=64, num_layers=16, ffn_hidden=ffn_total,
            mirror_every=4, phi_max=phi_max_for_depth(16, 0.96),
            use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank,
        )
        sn_bb_cfg = SupernovaConfig(
            name="supernova_133m_backbone",
            num_nodes=16, node_dim=64, num_layers=16, ffn_hidden=ffn_bb,
            mirror_every=4, phi_max=phi_max_for_depth(16, 0.96),
            use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank,
        )
        return {
            "arm0": {"cfg": arm0_cfg, "target_params": n0_total, "emb_params": n0_emb, "backbone_params": n0_backbone},
            "arm1": {"cfg": sn_total_cfg, "target_params": n0_total},
            "arm2": {"cfg": sn_total_cfg, "target_params": n0_total},
            "arm1_backbone": {"cfg": sn_bb_cfg, "target_params": n0_backbone},
            "arm2_backbone": {"cfg": sn_bb_cfg, "target_params": n0_backbone},
        }

    raise ValueError(f"Unknown scale: {scale}")


def build_model(
    arm: str,
    scale: str = "10m",
    use_triton: bool = True,
    tp_size: int = 1,
    tp_rank: int = 0,
    tp_group: Optional[dist.ProcessGroup] = None,
    override_ffn_hidden: Optional[int] = None,
    override_num_layers: Optional[int] = None,
    use_norm_guard: bool = True,
    use_z2_potential: bool = True,
) -> nn.Module:
    configs = get_parity_configs(scale=scale, use_triton=use_triton, tp_size=tp_size, tp_rank=tp_rank)
    entry = configs[arm]
    cfg = entry["cfg"]
    if arm == "arm0":
        return LlamaBaselineTransformer(cfg, tp_group=tp_group)
    if override_ffn_hidden is not None:
        cfg.ffn_hidden = override_ffn_hidden
    if override_num_layers is not None:
        cfg.num_layers = override_num_layers
    cfg.use_norm_guard = use_norm_guard
    cfg.use_z2_potential = use_z2_potential
    return SupernovaModel(cfg, tp_group=tp_group)
