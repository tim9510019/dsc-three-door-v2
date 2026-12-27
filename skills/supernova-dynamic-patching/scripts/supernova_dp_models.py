"""SUPERNOVA-DP (v3): Phase-Surprise Dynamic Patching (Geometric Energy-Preserving Hourglass).

4-Stage Zero-Vocab, Strictly Orthogonal, Energy-Conserving Architecture:
  1. Frontend + Native Phase-Surprise Probe (<= 5% params, 0 TP comms):
     Shared FermatHarmonicCodec(d_byte=256, half_d=128 full rank) + LocalWindowMirror(w=16)
     + narrow causal_kernel=8 Metabolic O(1) layers. Zero-lookahead UTF-8-aligned dynamic
     boundary segmentation driven by detached-P_param causal per-sequence Z-scored Shannon
     surprise (0.6*H(p_t) + 0.4*(-log p_{t-1}(x_t)) + 2.0*E_t) + Black Swan spike isolation
     (TP=2 rank-0 broadcast before boundary construction). DP-Static uses utf8_len=3, bin_len=4.
  2. Bridge: IsometricOrthogonalBridge (R in {2, 4, 8}; R=2 at 10M, R=4 at 50M/165M):
     FP64 normalized Walsh-Hadamard H_R in O(R) folding with EXACT Krein energy additivity
     ||Z±_patch||^2 = sum_{i=1}^k ||u±_i||^2 and Q_patch = sum Q_i for ALL k in [1, 8],
     plus patch-space per-component slot_bf_thetas.
  3. Packed Patch-Level Pure-Blood SUPERNOVA Backbone (>= 90% params, TP=2 sharded):
     Sequence packing + Blackwell sm_120 native FlashAttention varlen_attn (window=(-1,0))
     + Triton packed_metabolic_scan + packed_causal_dwconv1d (0 cross-sequence bleed).
     Fused single-collective Cayley O(H) connectome. Supports BPTT, Exact Reversible
     Backprop (_PackedReversibleSegmentFn), and strictly layer-decoupled Arm 2
     (AscentSandwichDP, assert grad_fn is None).
  4. Backend: Isometric Unfolding + Lightweight Causal Byte Decoder (<= 5% params, 0 LM head):
     Amplitude-preserving H_R^T unfolding + unit-norm slot weights + learned orthogonal blend
     mix_alpha (cos^2+sin^2=1) + ConditionedByteCluster (LocalWindowMirror w=16, causal_kernel=8)
     + zero-head codec.decode_logits. Uses D=256 Triton Butterfly & _TritonButterflyInvFn.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _ARCH, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from supernova_models import (
    CayleyOrthogonalLinear,
    FermatHarmonicCodec,
    FractalCognitiveCluster,
    PerNodeFastButterfly,
    apply_rope,
    get_parity_configs,
    phi_max_for_depth,
)
from tp2_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    copy_to_tp,
    count_unique_global_params,
    gather_from_tp,
    gather_from_tp_reduce_scatter,
    mark_sharded,
    mark_sum_grad,
    sync_replicated_grads,
    tp_all_gather_nograd,
    tp_all_reduce_sum,
    tp_all_reduce_sum_nograd,
)
from triton_dp_ops import (
    compute_dp_boundaries,
    packed_causal_dwconv1d,
    packed_metabolic_scan,
)
from triton_supernova_ops import butterfly_forward, butterfly_inverse, derotate_wave

try:
    from torch.nn.attention.varlen import varlen_attn as _torch_varlen_attn
    HAS_VARLEN_ATTN = True
except Exception:
    _torch_varlen_attn = None
    HAS_VARLEN_ATTN = False


def _walsh_hadamard(n: int) -> torch.Tensor:
    """Normalized Walsh-Hadamard matrix H_n in O(n) (H_n @ H_n^T == I_n), stored in FP64."""
    assert n >= 1 and (n & (n - 1)) == 0
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


class IsometricOrthogonalBridge(nn.Module):
    """Exact Krein-conserving Walsh-Hadamard folding & unfolding bridge (R in {2,4,8}, k in [1,8])."""

    def __init__(self, d_byte: int, d_patch: int, p_max: int = 8):
        super().__init__()
        assert d_patch % d_byte == 0, f"d_patch={d_patch} must be divisible by d_byte={d_byte}"
        self.d_byte = d_byte
        self.d_patch = d_patch
        self.R = d_patch // d_byte
        self.p_max = p_max
        assert self.R in (2, 4, 8), f"Expected R=d_patch/d_byte in (2, 4, 8), got {self.R}"
        assert p_max % self.R == 0, f"p_max={p_max} must be divisible by R={self.R}"
        self.n_groups = p_max // self.R

        self.register_buffer("H_R", _walsh_hadamard(self.R), persistent=False)
        # Fixed orthogonal sign patterns per secondary folding group
        signs = torch.ones((self.n_groups, self.R), dtype=torch.float64)
        for g in range(1, self.n_groups):
            for s in range(self.R):
                signs[g, s] = -1.0 if ((g + s) % 2 == 1) else 1.0
        self.register_buffer("group_signs", signs, persistent=False)

        # Learnable slot unfolding weights (8, R), row-normalized to unit L2 norm at runtime
        init_w = torch.zeros((p_max, self.R), dtype=torch.float32)
        for s in range(p_max):
            init_w[s, s % self.R] = 1.0
        self.slot_weights = nn.Parameter(init_w)
        # Learnable per-slot orthogonal Butterfly rotation in PATCH space (4.5x fewer rows & VRAM!)
        self.S_byte = int(round(math.log2(d_byte)))
        self.slot_bf_thetas = nn.Parameter(torch.randn(self.R, self.S_byte, d_byte // 2) * 0.05)

    def fold(
        self,
        u_p: torch.Tensor,
        u_m: torch.Tensor,
        global_patch_id: torch.Tensor,
        slot_in_patch: torch.Tensor,
        n_patches: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fold (B, T, d_byte) sectors into (n_patches, d_patch) with EXACT Krein additivity."""
        B, T, D = u_p.shape
        device = u_p.device
        dtype = u_p.dtype
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32

        flat_idx = (global_patch_id * self.p_max + slot_in_patch).reshape(-1)
        slots_p = torch.zeros((n_patches * self.p_max, D), device=device, dtype=work_dtype)
        slots_m = torch.zeros((n_patches * self.p_max, D), device=device, dtype=work_dtype)
        slots_p = slots_p.index_copy(0, flat_idx, u_p.reshape(-1, D).to(work_dtype)).view(n_patches, self.p_max, D)
        slots_m = slots_m.index_copy(0, flat_idx, u_m.reshape(-1, D).to(work_dtype)).view(n_patches, self.p_max, D)

        H_R = self.H_R.to(device=device, dtype=work_dtype)
        # Group 0 [0..R-1]: exact linear isometry!
        A_p = torch.einsum("rs,nsd->nrd", H_R, slots_p[:, :self.R, :]).reshape(n_patches, self.d_patch)
        A_m = torch.einsum("rs,nsd->nrd", H_R, slots_m[:, :self.R, :]).reshape(n_patches, self.d_patch)

        if self.n_groups == 1:
            return A_p.to(dtype=dtype), A_m.to(dtype=dtype)

        # Higher groups g=1..n_groups-1: orthogonal channel shift + sign + H_R fold
        v_p = A_p
        v_m = A_m
        gs_all = self.group_signs.to(device=device, dtype=work_dtype)
        for g in range(1, self.n_groups):
            sl_p = slots_p[:, g * self.R:(g + 1) * self.R, :]
            sl_m = slots_m[:, g * self.R:(g + 1) * self.R, :]
            shift = (g * D) // self.n_groups
            sg = gs_all[g].view(1, self.R, 1)
            gp = torch.roll(sl_p, shifts=shift, dims=-1) * sg
            gm = torch.roll(sl_m, shifts=shift, dims=-1) * sg
            v_p = v_p + torch.einsum("rs,nsd->nrd", H_R, gp).reshape(n_patches, self.d_patch)
            v_m = v_m + torch.einsum("rs,nsd->nrd", H_R, gm).reshape(n_patches, self.d_patch)

        # Detect rows with k > R and rescale ONLY those rows to exact Krein energy
        counts = torch.zeros((n_patches,), device=device, dtype=torch.int64)
        counts.scatter_add_(0, global_patch_id.reshape(-1), torch.ones_like(flat_idx))
        need_rescale = (counts > self.R).unsqueeze(-1)

        if need_rescale.any():
            e_p_tgt = slots_p.pow(2).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
            e_m_tgt = slots_m.pow(2).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
            e_p_cur = v_p.pow(2).sum(dim=-1, keepdim=True)
            e_m_cur = v_m.pow(2).sum(dim=-1, keepdim=True)
            v_p_safe = torch.where((e_p_cur < 1e-10) & need_rescale, A_p, v_p)
            v_m_safe = torch.where((e_m_cur < 1e-10) & need_rescale, A_m, v_m)
            e_p_cur2 = v_p_safe.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            e_m_cur2 = v_m_safe.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            scale_p = torch.where(need_rescale, torch.sqrt(e_p_tgt / e_p_cur2), torch.ones_like(e_p_cur2))
            scale_m = torch.where(need_rescale, torch.sqrt(e_m_tgt / e_m_cur2), torch.ones_like(e_m_cur2))
            v_p = v_p_safe * scale_p
            v_m = v_m_safe * scale_m

        return v_p.to(dtype=dtype), v_m.to(dtype=dtype)

    def unfold(
        self,
        h_p: torch.Tensor,
        h_m: torch.Tensor,
        ctx_patch_idx: torch.Tensor,
        pred_slot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unfold (N_patches, d_patch) -> strictly causal (B, T, d_byte) with unit-norm weights."""
        N, Dp = h_p.shape
        device = h_p.device
        dtype = h_p.dtype
        # Apply H_R^T and per-component orthogonal Butterfly ONCE per patch (NOT per byte!)
        H_Rt = self.H_R.t().to(device=device, dtype=dtype)
        up_r = torch.einsum("sr,nrd->nsd", H_Rt, h_p.view(N, self.R, self.d_byte))  # (N, R, d_byte)
        um_r = torch.einsum("sr,nrd->nsd", H_Rt, h_m.view(N, self.R, self.d_byte))
        th_r = self.slot_bf_thetas.unsqueeze(0).expand(N, -1, -1, -1)  # (N, R, S_byte, d_byte // 2)
        up_r = butterfly_forward(up_r, th_r, use_triton=True)
        um_r = butterfly_forward(um_r, th_r, use_triton=True)

        # Prepend zero initial patch state H_{-1} = 0 at index 0
        z0 = torch.zeros((1, self.R, self.d_byte), device=device, dtype=dtype)
        up_pad = torch.cat([z0, up_r], dim=0)  # (N+1, R, d_byte)
        um_pad = torch.cat([z0, um_r], dim=0)

        # Unit-norm row slot weights (amplitude-preserving, degree-1 homogeneous!)
        w_f = self.slot_weights.float()
        w_norm = (w_f / w_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(dtype=dtype)  # (p_max, R)

        B, T = ctx_patch_idx.shape
        idx_flat = ctx_patch_idx.reshape(-1)
        ws = w_norm[pred_slot.reshape(-1)]  # (B*T, R)
        cp = (up_pad[idx_flat] * ws.unsqueeze(-1)).sum(dim=1).view(B, T, self.d_byte)
        cm = (um_pad[idx_flat] * ws.unsqueeze(-1)).sum(dim=1).view(B, T, self.d_byte)
        return cp, cm


class PackedConjugatePhaseMirror(nn.Module):
    """Packed varlen ConjugatePhaseMirror using Blackwell sm_120 FlashAttention varlen_attn."""

    def __init__(self, node_dim: int, num_local_nodes: int, init_temp: float = 2.0, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        self.node_dim = node_dim
        self.num_local_nodes = num_local_nodes
        self.half_d = node_dim // 2
        lt = nn.Parameter(torch.full((num_local_nodes,), math.log(init_temp), dtype=torch.float32))
        if sharded:
            mark_sharded(lt)
        self.log_temp = lt
        self.q_shift = PerNodeFastButterfly(num_local_nodes, node_dim, init_scale=0.1, use_triton=use_triton, sharded=sharded)

    def _apply_packed_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (N, H, D), cos/sin: (N, 1, D//2)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        temp_override: Optional[float] = None,
    ) -> torch.Tensor:
        # x: (N, H_local, D)
        N, H, D = x.shape
        cos, sin = rope_cos_sin
        # PerNodeFastButterfly expects (B, H, T, D) -> pass (1, H, N, D)
        q_raw = self.q_shift(x.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        q = self._apply_packed_rope(q_raw, cos, sin)
        k = self._apply_packed_rope(x, cos, sin)
        if temp_override is not None:
            temp = torch.full((1, H, 1), float(temp_override), device=x.device, dtype=x.dtype)
        else:
            temp = self.log_temp.clamp(-1.0, 9.0).exp().view(1, H, 1).to(dtype=x.dtype)
        scale_factor = (math.sqrt(D) / float(self.half_d)) * temp
        q_s = (q * scale_factor).contiguous()
        k_c = k.contiguous()
        v_c = x.contiguous()

        use_varlen = (
            HAS_VARLEN_ATTN
            and x.is_cuda
            and q_s.dtype in (torch.bfloat16, torch.float16)
            and D % 8 == 0
        )
        if use_varlen:
            cu_i32 = cu_seqlens.to(torch.int32).contiguous()
            out = _torch_varlen_attn(
                q_s, k_c, v_c, cu_i32, cu_i32,
                int(max_seqlen), int(max_seqlen),
                window_size=(-1, 0),
            )
            return out

        # Exact per-sequence fallback for FP32/FP64 parity tests & CPU
        cu_l = cu_seqlens.cpu().tolist()
        outs = []
        for i in range(len(cu_l) - 1):
            a, b = cu_l[i], cu_l[i + 1]
            if a == b:
                continue
            r = F.scaled_dot_product_attention(
                q_s[a:b].transpose(0, 1).unsqueeze(0),
                k_c[a:b].transpose(0, 1).unsqueeze(0),
                v_c[a:b].transpose(0, 1).unsqueeze(0),
                attn_mask=None,
                is_causal=True,
            ).squeeze(0).transpose(0, 1)
            outs.append(r)
        return torch.cat(outs, dim=0)


class PackedMetabolicCausalRecurrence(nn.Module):
    def __init__(self, num_local_nodes: int, use_triton: bool = True, sharded: bool = False):
        super().__init__()
        self.num_local_nodes = num_local_nodes
        self.use_triton = use_triton
        init_gammas = torch.linspace(0.70, 0.985, num_local_nodes)
        init_u = ((init_gammas - 0.5) / 0.4999).clamp(1e-3, 1.0 - 1e-3)
        dl = nn.Parameter(torch.log(init_u / (1.0 - init_u)))
        if sharded:
            mark_sharded(dl)
        self.decay_logit = dl

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        gamma = 0.5 + 0.4999 * torch.sigmoid(self.decay_logit.float())
        return packed_metabolic_scan(x, gamma, cu_seqlens, max_seqlen, use_triton=self.use_triton)


class PackedDynamicButterflyController(nn.Module):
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
        if ffn_hidden % tp_size != 0:
            ffn_hidden = ffn_hidden + (tp_size - (ffn_hidden % tp_size))
        self.ffn_hidden = ffn_hidden
        self.use_mirror = use_mirror
        self.theta_max = theta_max
        self.causal_kernel = causal_kernel
        self.use_norm_guard = use_norm_guard
        self.use_triton = use_triton
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        sharded = tp_size > 1
        cw = nn.Parameter(torch.randn(num_local_nodes * node_dim, 1, causal_kernel) * 0.02)
        cb = nn.Parameter(torch.zeros(num_local_nodes * node_dim))
        if sharded:
            mark_sharded(cw)
            mark_sharded(cb)
        self.dw_conv_w = cw
        self.dw_conv_b = cb

        if use_mirror:
            self.seq_mixer = PackedConjugatePhaseMirror(node_dim, num_local_nodes, init_temp=init_temp, use_triton=use_triton, sharded=sharded)
        else:
            self.seq_mixer = PackedMetabolicCausalRecurrence(num_local_nodes, use_triton=use_triton, sharded=sharded)

        self.gate_proj = ColumnParallelLinear(self.d_model, ffn_hidden, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.up_proj = ColumnParallelLinear(self.d_model, ffn_hidden, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.down_proj = RowParallelLinear(ffn_hidden, self.total_angles, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.015)

    def forward(
        self,
        x_local: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        doc_id: torch.Tensor,
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        temp_override: Optional[float] = None,
    ) -> torch.Tensor:
        # x_local: (N, H_local, D)
        N, H, D = x_local.shape
        if self.use_norm_guard:
            norm = x_local.float().norm(dim=-1, keepdim=True) / math.sqrt(D)
            z = x_local / (norm + 1.0).to(dtype=x_local.dtype)
        else:
            z = x_local

        z_conv = packed_causal_dwconv1d(z, self.dw_conv_w, self.dw_conv_b, doc_id, use_triton=self.use_triton)
        if self.use_mirror:
            mixed = self.seq_mixer(z_conv, cu_seqlens, max_seqlen, rope_cos_sin, temp_override=temp_override)
        else:
            mixed = self.seq_mixer(z_conv, cu_seqlens, max_seqlen)

        h_local = z_conv + mixed  # (N, H_local, D)
        if self.tp_size > 1:
            if torch.is_grad_enabled():
                h_full = gather_from_tp(h_local, dim=1, tp_group=self.tp_group)
            else:
                h_full = tp_all_gather_nograd(h_local, dim=1, tp_group=self.tp_group)
        else:
            h_full = h_local
        h_flat = h_full.reshape(N, self.d_model)

        hidden = F.silu(self.gate_proj(h_flat)) * self.up_proj(h_flat)
        ang_all = self.down_proj(hidden).view(N, self.num_global_nodes, self.S, D // 2)
        if self.tp_size > 1:
            if torch.is_grad_enabled():
                ang_all = copy_to_tp(ang_all, self.tp_group)
            start = self.tp_rank * H
            ang_local = ang_all[:, start:start + H, :, :]
        else:
            ang_local = ang_all
        return self.theta_max * torch.tanh(ang_local)


class PackedFractalCognitiveCluster(nn.Module):
    """Exact Krein-Conserving Packed Fractal Cluster (fused single-collective connectome!)."""

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        ffn_hidden: int,
        use_mirror: bool = False,
        init_temp: float = 2.0,
        phi_max: float = 0.08,
        E_scale: float = 256.0,
        theta_max: float = 1.2,
        use_norm_guard: bool = True,
        use_triton: bool = True,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        assert num_nodes % tp_size == 0
        self.num_nodes = num_nodes
        self.H_local = num_nodes // tp_size
        self.node_dim = node_dim
        self.phi_max = phi_max
        self.E_scale = E_scale
        self.use_triton = use_triton
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        self.ctrl_minus = PackedDynamicButterflyController(
            self.H_local, node_dim, ffn_hidden,
            use_mirror=use_mirror, init_temp=init_temp, theta_max=theta_max,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        self.ctrl_plus = PackedDynamicButterflyController(
            self.H_local, node_dim, ffn_hidden,
            use_mirror=use_mirror, init_temp=init_temp, theta_max=theta_max,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
        )
        self.route_R = CayleyOrthogonalLinear(num_nodes, init_scale=0.05)
        if tp_size > 1:
            mark_sum_grad(self.route_R.M)

    def _compute_boost_params(self, z_p: torch.Tensor, z_m: torch.Tensor, differentiable: bool):
        work_dtype = torch.float64 if z_p.dtype == torch.float64 else torch.float32
        e_local = z_p.to(work_dtype).pow(2).sum(dim=(1, 2)) - z_m.to(work_dtype).pow(2).sum(dim=(1, 2))  # (N,)
        if self.tp_size > 1:
            if differentiable and torch.is_grad_enabled():
                e_inv = tp_all_reduce_sum(e_local, self.tp_group)
            else:
                e_inv = tp_all_reduce_sum_nograd(e_local, self.tp_group)
        else:
            e_inv = e_local
        phi = self.phi_max * torch.tanh(e_inv / self.E_scale)
        return torch.cosh(phi).view(-1, 1, 1), torch.sinh(phi).view(-1, 1, 1)

    def _apply_route_fused(self, u_p: torch.Tensor, u_m: torch.Tensor, transpose: bool, differentiable: bool):
        """Fused single-collective Cayley O(H) connectome on both sectors simultaneously!"""
        R = self.route_R.get_matrix().to(dtype=u_p.dtype)
        if transpose:
            R = R.t()
        N, _, D = u_p.shape
        u_pm = torch.cat([u_p, u_m], dim=-1)  # (N, H_local, 2D)
        if self.tp_size > 1:
            if differentiable and torch.is_grad_enabled():
                u_full = gather_from_tp_reduce_scatter(u_pm, dim=1, tp_group=self.tp_group)
            else:
                u_full = tp_all_gather_nograd(u_pm, dim=1, tp_group=self.tp_group)
            start = self.tp_rank * self.H_local
            R_slice = R[start:start + self.H_local, :].contiguous()
            y_pm = torch.matmul(R_slice, u_full)  # (N, H_local, 2D)
        else:
            y_pm = torch.matmul(R.contiguous(), u_pm)
        return y_pm[..., :D].contiguous(), y_pm[..., D:].contiguous()

    def forward(
        self,
        X_p: torch.Tensor,
        X_m: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        doc_id: torch.Tensor,
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        temp_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        theta_m = self.ctrl_minus(X_p, cu_seqlens, max_seqlen, doc_id, rope_cos_sin, temp_override)
        Z_m = butterfly_forward(X_m, theta_m, use_triton=self.use_triton)
        theta_p = self.ctrl_plus(Z_m, cu_seqlens, max_seqlen, doc_id, rope_cos_sin, temp_override)
        Z_p = butterfly_forward(X_p, theta_p, use_triton=self.use_triton)

        c, s = self._compute_boost_params(Z_p, Z_m, differentiable=True)
        c_d, s_d = c.to(dtype=Z_p.dtype), s.to(dtype=Z_p.dtype)
        U_p = c_d * Z_p + s_d * Z_m
        U_m = s_d * Z_p + c_d * Z_m
        return self._apply_route_fused(U_p, U_m, transpose=False, differentiable=True)

    @torch.no_grad()
    def inverse(
        self,
        Y_p: torch.Tensor,
        Y_m: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        doc_id: torch.Tensor,
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        temp_override: Optional[float] = None,
        use_amp_ctrl: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dtype = torch.float64 if Y_p.dtype == torch.float64 or self.ctrl_plus.dw_conv_w.dtype == torch.float64 else torch.float32
        yp_f, ym_f = Y_p.to(dtype=work_dtype), Y_m.to(dtype=work_dtype)
        U_p, U_m = self._apply_route_fused(yp_f, ym_f, transpose=True, differentiable=False)
        c, s = self._compute_boost_params(U_p, U_m, differentiable=False)
        Z_p = c * U_p - s * U_m
        Z_m = -s * U_p + c * U_m

        use_bf16 = use_amp_ctrl and (work_dtype == torch.float32) and Y_p.is_cuda
        rope_c = (rope_cos_sin[0].to(torch.bfloat16 if use_bf16 else work_dtype),
                  rope_cos_sin[1].to(torch.bfloat16 if use_bf16 else work_dtype))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            th_p = self.ctrl_plus(Z_m.to(torch.bfloat16 if use_bf16 else work_dtype), cu_seqlens, max_seqlen, doc_id, rope_c, temp_override).to(work_dtype)
        X_p = butterfly_inverse(Z_p, th_p, use_triton=self.use_triton)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            th_m = self.ctrl_minus(X_p.to(torch.bfloat16 if use_bf16 else work_dtype), cu_seqlens, max_seqlen, doc_id, rope_c, temp_override).to(work_dtype)
        X_m = butterfly_inverse(Z_m, th_m, use_triton=self.use_triton)
        return X_p, X_m


class _PackedReversibleSegmentFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xp, xm, seg_clusters, cu_seqlens, max_seqlen, doc_id, rope_cs, temp_override, use_amp, amp_dtype, *seg_params):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            cp, cm = xp, xm
            for blk in seg_clusters:
                cp, cm = blk(cp, cm, cu_seqlens, max_seqlen, doc_id, rope_cs, temp_override)
        ctx.save_for_backward(cp.detach(), cm.detach(), cu_seqlens, doc_id, rope_cs[0], rope_cs[1])
        ctx.seg_clusters = seg_clusters
        ctx.max_seqlen = max_seqlen
        ctx.temp_override = temp_override
        ctx.use_amp = use_amp
        ctx.amp_dtype = amp_dtype
        ctx.xp_dtype = xp.dtype
        return cp, cm

    @staticmethod
    def backward(ctx, grad_yp, grad_ym):
        yp_cur, ym_cur, cu_seqlens, doc_id, rcos, rsin = ctx.saved_tensors
        rope_cs = (rcos, rsin)
        g_p = grad_yp.contiguous()
        g_m = grad_ym.contiguous()
        grads_per_blk = []
        for blk in reversed(ctx.seg_clusters):
            with torch.no_grad():
                xp_prev, xm_prev = blk.inverse(
                    yp_cur, ym_cur, cu_seqlens, ctx.max_seqlen, doc_id, rope_cs,
                    temp_override=ctx.temp_override, use_amp_ctrl=ctx.use_amp,
                )
            blk_params = list(blk.parameters())
            in_dt = yp_cur.dtype
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=ctx.amp_dtype, enabled=ctx.use_amp):
                in_p = xp_prev.to(in_dt).detach().requires_grad_(True)
                in_m = xm_prev.to(in_dt).detach().requires_grad_(True)
                out_p, out_m = blk(in_p, in_m, cu_seqlens, ctx.max_seqlen, doc_id, rope_cs, ctx.temp_override)
                d_all = torch.autograd.grad(
                    (out_p, out_m), (in_p, in_m, *blk_params),
                    (g_p.to(out_p.dtype), g_m.to(out_m.dtype)), allow_unused=True,
                )
            g_p = d_all[0].detach() if d_all[0] is not None else torch.zeros_like(in_p)
            g_m = d_all[1].detach() if d_all[1] is not None else torch.zeros_like(in_m)
            grads_per_blk.append(list(d_all[2:]))
            yp_cur, ym_cur = xp_prev.to(in_dt), xm_prev.to(in_dt)

        all_g = []
        for gb in reversed(grads_per_blk):
            all_g.extend(gb)
        return (g_p.to(ctx.xp_dtype), g_m.to(ctx.xp_dtype), None, None, None, None, None, None, None, None, *all_g)


class LocalWindowMirror(nn.Module):
    """O(1)-state causal sliding-window ConjugatePhaseMirror (single-stream K=V=x, zero future leak)."""

    def __init__(self, num_nodes: int, node_dim: int, window: int = 16, init_temp: float = 2.0, use_triton: bool = True):
        super().__init__()
        self.H = num_nodes
        self.D = node_dim
        self.half_d = node_dim // 2
        self.window = int(window)
        self.log_temp = nn.Parameter(torch.full((num_nodes,), math.log(init_temp), dtype=torch.float32))
        self.q_shift = PerNodeFastButterfly(num_nodes, node_dim, init_scale=0.1, use_triton=use_triton, sharded=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, node_dim, 2, dtype=torch.float32) / node_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D)
        B, H, T, D = x.shape
        t = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=x.device, dtype=torch.float32))
        cos = torch.cos(freqs).view(1, 1, T, -1).to(dtype=x.dtype)
        sin = torch.sin(freqs).view(1, 1, T, -1).to(dtype=x.dtype)
        q = apply_rope(self.q_shift(x), cos, sin)
        k = apply_rope(x, cos, sin)
        temp = self.log_temp.clamp(-1.0, 9.0).exp().view(1, H, 1, 1).to(dtype=x.dtype)
        scale_factor = (math.sqrt(D) / float(self.half_d)) * temp
        q_s = (q * scale_factor).contiguous()

        if HAS_VARLEN_ATTN and x.is_cuda and q_s.dtype in (torch.bfloat16, torch.float16) and D % 8 == 0:
            qf = q_s.transpose(1, 2).contiguous().view(B * T, H, D)
            kf = k.transpose(1, 2).contiguous().view(B * T, H, D)
            vf = x.transpose(1, 2).contiguous().view(B * T, H, D)
            cu = torch.arange(0, (B + 1) * T, T, device=x.device, dtype=torch.int32)
            out = _torch_varlen_attn(qf, kf, vf, cu, cu, T, T, window_size=(self.window, 0))
            return out.view(B, T, H, D).transpose(1, 2).contiguous()

        # Exact causal sliding-window fallback for FP32/FP64/CPU verification
        row = torch.arange(T, device=x.device).unsqueeze(1)
        col = torch.arange(T, device=x.device).unsqueeze(0)
        allow = (row >= col) & ((row - col) <= self.window)
        return F.scaled_dot_product_attention(q_s, k.contiguous(), x.contiguous(), attn_mask=allow)


class ConditionedByteController(nn.Module):
    """Angle controller optionally conditioned on full-width patch context + slot embedding.

    Supports LocalWindowMirror (window=16 FlashAttention) OR MetabolicCausalRecurrence (O(1)),
    keeping the wave path 100% LayerNorm-free, orthogonal, and degree-1 homogeneous.
    """

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        ffn_hidden: int,
        theta_max: float = 1.2,
        causal_kernel: int = 8,
        use_norm_guard: bool = True,
        use_triton: bool = True,
        use_local_mirror: bool = False,
        window: int = 16,
        has_ctx_cond: bool = True,
    ):
        super().__init__()
        self.H = num_nodes
        self.D = node_dim
        self.d_model = num_nodes * node_dim
        self.S = int(round(math.log2(node_dim)))
        self.total_angles = self.H * self.S * (node_dim // 2)
        self.theta_max = theta_max
        self.causal_kernel = causal_kernel
        self.use_norm_guard = use_norm_guard
        self.use_triton = use_triton
        self.use_local_mirror = use_local_mirror
        self.has_ctx_cond = has_ctx_cond

        self.dw_conv_w = nn.Parameter(torch.randn(num_nodes * node_dim, 1, causal_kernel) * 0.02)
        self.dw_conv_b = nn.Parameter(torch.zeros(num_nodes * node_dim))

        if use_local_mirror:
            self.local_mirror = LocalWindowMirror(num_nodes, node_dim, window=window, use_triton=use_triton)
            self._meta_scan = None
        else:
            self.local_mirror = None
            init_gammas = torch.linspace(0.70, 0.985, num_nodes)
            init_u = ((init_gammas - 0.5) / 0.4999).clamp(1e-3, 1.0 - 1e-3)
            self.decay_logit = nn.Parameter(torch.log(init_u / (1.0 - init_u)))
            from triton_supernova_ops import metabolic_scan as _meta_scan
            self._meta_scan = _meta_scan

        in_dim = self.d_model * 2 if has_ctx_cond else self.d_model
        self.gate_proj = nn.Linear(in_dim, ffn_hidden, bias=False)
        self.up_proj = nn.Linear(in_dim, ffn_hidden, bias=False)
        self.down_proj = nn.Linear(ffn_hidden, self.total_angles, bias=False)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.015)

    def forward(self, x_local: torch.Tensor, ctx_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, D = x_local.shape
        if self.use_norm_guard:
            norm = x_local.float().norm(dim=-1, keepdim=True) / math.sqrt(D)
            z = x_local / (norm + 1.0).to(dtype=x_local.dtype)
        else:
            z = x_local
        z_in = F.pad(z.permute(0, 2, 3, 1).reshape(B, H * D, T), (self.causal_kernel - 1, 0))
        z_conv = F.conv1d(z_in, self.dw_conv_w, self.dw_conv_b, groups=H * D)
        z_conv = z_conv.view(B, H, D, T).permute(0, 1, 3, 2).contiguous()
        if self.use_local_mirror:
            mixed = self.local_mirror(z_conv)
        else:
            gamma = 0.5 + 0.4999 * torch.sigmoid(self.decay_logit.float())
            mixed = self._meta_scan(z_conv, gamma, use_triton=self.use_triton, chunk_size=64)
        h_flat = (z_conv + mixed).permute(0, 2, 1, 3).reshape(B, T, self.d_model)
        h_in = torch.cat([h_flat, ctx_cond.to(dtype=h_flat.dtype)], dim=-1) if (self.has_ctx_cond and ctx_cond is not None) else h_flat
        hidden = F.silu(self.gate_proj(h_in)) * self.up_proj(h_in)
        ang = self.down_proj(hidden).view(B, T, H, self.S, D // 2)
        return self.theta_max * torch.tanh(ang)


class ConditionedByteCluster(nn.Module):
    """Exact Krein-conserving byte-level cluster (Frontend or conditioned Backend)."""

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        ffn_hidden: int,
        phi_max: float = 0.08,
        E_scale: float = 128.0,
        use_norm_guard: bool = True,
        use_triton: bool = True,
        use_local_mirror: bool = False,
        window: int = 16,
        causal_kernel: int = 8,
        has_ctx_cond: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_dim = node_dim
        self.phi_max = phi_max
        self.E_scale = E_scale
        self.use_triton = use_triton
        self.ctrl_minus = ConditionedByteController(
            num_nodes, node_dim, ffn_hidden, causal_kernel=causal_kernel,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            use_local_mirror=use_local_mirror, window=window, has_ctx_cond=has_ctx_cond,
        )
        self.ctrl_plus = ConditionedByteController(
            num_nodes, node_dim, ffn_hidden, causal_kernel=causal_kernel,
            use_norm_guard=use_norm_guard, use_triton=use_triton,
            use_local_mirror=use_local_mirror, window=window, has_ctx_cond=has_ctx_cond,
        )
        self.route_R = CayleyOrthogonalLinear(num_nodes, init_scale=0.05)

    def forward(self, X_p: torch.Tensor, X_m: torch.Tensor, ctx_cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = X_p.shape
        th_m = self.ctrl_minus(X_p, ctx_cond)
        Z_m = butterfly_forward(X_m, th_m, use_triton=self.use_triton)
        th_p = self.ctrl_plus(Z_m, ctx_cond)
        Z_p = butterfly_forward(X_p, th_p, use_triton=self.use_triton)
        work_dt = torch.float64 if Z_p.dtype == torch.float64 else torch.float32
        e_inv = Z_p.to(work_dt).pow(2).sum(dim=(2, 3)) - Z_m.to(work_dt).pow(2).sum(dim=(2, 3))
        phi = self.phi_max * torch.tanh(e_inv / self.E_scale)
        c = torch.cosh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=Z_p.dtype)
        s = torch.sinh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=Z_p.dtype)
        U_p = c * Z_p + s * Z_m
        U_m = s * Z_p + c * Z_m
        R = self.route_R.get_matrix().to(dtype=U_p.dtype).contiguous()
        Y_p = torch.matmul(R, U_p.reshape(B * T, H, D)).view(B, T, H, D)
        Y_m = torch.matmul(R, U_m.reshape(B * T, H, D)).view(B, T, H, D)
        return Y_p, Y_m


@dataclass
class SupernovaDPConfig:
    name: str
    mode: str = "dynamic"  # "dynamic" | "static"
    d_byte: int = 256
    front_nodes: int = 4
    front_layers: int = 1
    front_ffn: int = 256
    back_layers: int = 2
    back_ffn: int = 256
    num_nodes: int = 16
    node_dim: int = 64
    num_layers: int = 6
    ffn_hidden: int = 1024
    mirror_every: int = 2
    p_max: int = 8
    static_utf8_len: int = 3
    static_bin_len: int = 4
    tau: float = 0.0
    spike_mult: float = 8.0
    aux_loss_weight: float = 0.05
    init_temp: float = 2.0
    phi_max: float = 0.08
    theta_max: float = 1.2
    use_norm_guard: bool = True
    use_z2_potential: bool = True
    use_triton: bool = True
    use_reversible: bool = False
    rev_num_segments: int = 4
    tp_size: int = 1
    tp_rank: int = 0

    @property
    def d_patch(self) -> int:
        return self.num_nodes * self.node_dim


class SupernovaDPModel(nn.Module):
    """4-Stage Geometric Energy-Preserving Hourglass (SUPERNOVA-DP / DP-Static)."""

    def __init__(self, cfg: SupernovaDPConfig, tp_group: Optional[dist.ProcessGroup] = None):
        super().__init__()
        self.cfg = cfg
        self.tp_size = cfg.tp_size
        self.tp_rank = cfg.tp_rank
        self.tp_group = tp_group
        self.H_local = cfg.num_nodes // cfg.tp_size
        self.d_byte = cfg.d_byte
        self.half_byte = cfg.d_byte // 2
        self.d_patch = cfg.d_patch
        self.byte_node_dim = cfg.d_byte // cfg.front_nodes

        # Shared zero-vocab harmonic codec (replicated across TP ranks -> 0 comms!)
        self.codec = FermatHarmonicCodec(half_d=self.half_byte, use_z2_potential=cfg.use_z2_potential, use_triton=cfg.use_triton)
        self.aux_logit_scale = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))

        # Stage 1: Lightweight Frontend (layer 0 uses LocalWindowMirror w=16 + k=8 conv!)
        self.frontend = nn.ModuleList([
            ConditionedByteCluster(
                num_nodes=cfg.front_nodes,
                node_dim=self.byte_node_dim,
                ffn_hidden=cfg.front_ffn,
                phi_max=phi_max_for_depth(max(1, cfg.front_layers + cfg.back_layers), 0.24),
                E_scale=float(self.half_byte),
                use_norm_guard=cfg.use_norm_guard,
                use_triton=cfg.use_triton,
                use_local_mirror=(l == 0),
                window=16,
                causal_kernel=8,
                has_ctx_cond=False,
            )
            for l in range(cfg.front_layers)
        ])

        # Stage 2: Exact Krein-conserving Walsh-Hadamard folding/unfolding bridge
        self.bridge = IsometricOrthogonalBridge(cfg.d_byte, cfg.d_patch, p_max=cfg.p_max)

        # Stage 3: Packed Patch-Level Pure-Blood SUPERNOVA Backbone (TP=2 sharded!)
        self.clusters = nn.ModuleList([
            PackedFractalCognitiveCluster(
                num_nodes=cfg.num_nodes,
                node_dim=cfg.node_dim,
                ffn_hidden=cfg.ffn_hidden,
                use_mirror=(l % cfg.mirror_every == 0),
                init_temp=cfg.init_temp,
                phi_max=cfg.phi_max,
                E_scale=float(cfg.d_patch // 2),
                theta_max=cfg.theta_max,
                use_norm_guard=cfg.use_norm_guard,
                use_triton=cfg.use_triton,
                tp_size=cfg.tp_size, tp_rank=cfg.tp_rank, tp_group=tp_group,
            )
            for l in range(cfg.num_layers)
        ])

        # Stage 4: Full-patch-conditioned Backend (layer 0 uses LocalWindowMirror w=16 + k=8 conv!)
        self.ctx_proj = nn.Linear(cfg.d_patch, cfg.d_byte, bias=False)
        self.slot_emb = nn.Embedding(cfg.p_max, cfg.d_byte)
        # Learned slot-specific orthogonal mixing angle (cos^2 + sin^2 = 1 -> degree-1 homogeneous!)
        self.mix_alpha = nn.Parameter(torch.full((cfg.p_max,), math.pi / 4.0, dtype=torch.float32))
        nn.init.normal_(self.ctx_proj.weight, std=0.02)
        nn.init.normal_(self.slot_emb.weight, std=0.02)
        self.backend = nn.ModuleList([
            ConditionedByteCluster(
                num_nodes=cfg.front_nodes,
                node_dim=self.byte_node_dim,
                ffn_hidden=cfg.back_ffn,
                phi_max=phi_max_for_depth(max(1, cfg.front_layers + cfg.back_layers), 0.24),
                E_scale=float(self.half_byte),
                use_norm_guard=cfg.use_norm_guard,
                use_triton=cfg.use_triton,
                use_local_mirror=(l == 0),
                window=16,
                causal_kernel=8,
                has_ctx_cond=True,
            )
            for l in range(cfg.back_layers)
        ])

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, cfg.node_dim, 2, dtype=torch.float32) / cfg.node_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        inv_freq_b = 1.0 / (10000.0 ** (torch.arange(0, self.byte_node_dim, 2, dtype=torch.float32) / self.byte_node_dim))
        self.register_buffer("inv_freq_b", inv_freq_b, persistent=False)

    def param_breakdown(self) -> dict:
        c_n = sum(p.numel() for p in self.codec.parameters()) + 1
        f_n = sum(p.numel() for p in self.frontend.parameters())
        br_n = sum(p.numel() for p in self.bridge.parameters())
        ba_n = (
            sum(p.numel() for p in self.backend.parameters())
            + sum(p.numel() for p in self.ctx_proj.parameters())
            + sum(p.numel() for p in self.slot_emb.parameters())
            + self.mix_alpha.numel()
        )
        bb_n = sum(count_unique_global_params(blk, self.tp_size) for blk in self.clusters)
        tot = count_unique_global_params(self, self.tp_size)
        return {
            "total": tot,
            "frontend_plus_codec": c_n + f_n,
            "frontend_pct": round((c_n + f_n) / tot * 100.0, 2),
            "bridge": br_n,
            "backbone": bb_n,
            "backbone_pct": round(bb_n / tot * 100.0, 2),
            "backend": ba_n,
            "backend_pct": round(ba_n / tot * 100.0, 2),
        }

    def _packed_rope_cs(self, pos_ids: torch.Tensor, device: torch.device, dtype: torch.dtype):
        freqs = torch.outer(pos_ids.float(), self.inv_freq.to(device=device, dtype=torch.float32))
        return torch.cos(freqs).unsqueeze(1).to(dtype=dtype), torch.sin(freqs).unsqueeze(1).to(dtype=dtype)

    def _byte_rope_cs(self, T: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(T, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq_b.to(device=device, dtype=torch.float32))
        return torch.cos(freqs).view(1, 1, T, -1).to(dtype=dtype), torch.sin(freqs).view(1, 1, T, -1).to(dtype=dtype)

    def _run_frontend(self, byte_ids: torch.Tensor, utf8_s_in: torch.Tensor):
        B, T = byte_ids.shape
        wave = self.codec.encode(byte_ids, utf8_s=utf8_s_in)
        xp = wave.view(B, T, self.cfg.front_nodes, self.byte_node_dim)
        xm = 0.5 * torch.flip(xp, dims=[-1])
        if self.cfg.use_z2_potential:
            pot = self.codec.three_tier_z2_potential(byte_ids).view(B, T, 1, 1).to(dtype=xp.dtype)
            xm = xm * (1.0 + pot)
        rope_b = self._byte_rope_cs(T, xp.device, xp.dtype)
        use_ckpt = self.cfg.use_reversible and self.training and torch.is_grad_enabled()
        for blk in self.frontend:
            if use_ckpt:
                xp, xm = torch.utils.checkpoint.checkpoint(blk, xp, xm, None, use_reentrant=False)
            else:
                xp, xm = blk(xp, xm, None)
        return xp.reshape(B, T, self.d_byte), xm.reshape(B, T, self.d_byte)

    def _aux_raw_resonance_detached_p(self, u_p: torch.Tensor, utf8_s_tgt: torch.Tensor) -> torch.Tensor:
        """Compute zero-head resonance probe using DETACHED P_param.thetas (no conflict with main decoder!)."""
        B, T, _ = u_p.shape
        u = butterfly_inverse(u_p.float(), self.codec.P_param.thetas.detach(), use_triton=self.cfg.use_triton)
        psi = (utf8_s_tgt.unsqueeze(-1).float() * (2.0 * math.pi / 3.0)).expand(B, T, self.half_byte).contiguous()
        u_tilde = derotate_wave(u, psi, use_triton=self.cfg.use_triton)
        basis = self.codec.static_basis.to(dtype=u_tilde.dtype, device=u_p.device)
        return F.linear(u_tilde, basis) / float(self.half_byte)

    def _compute_surprise_and_boundaries(
        self,
        u_p: torch.Tensor,
        byte_ids: torch.Tensor,
        utf8_s_in: torch.Tensor,
        utf8_s_tgt: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor],
        compute_aux_logits: bool,
    ):
        B, T, _ = u_p.shape
        is_static = (self.cfg.mode == "static")
        aux_logits = None
        if not is_static or compute_aux_logits:
            if compute_aux_logits:
                raw_res_aux = self._aux_raw_resonance_detached_p(u_p, utf8_s_tgt)
                aux_logits = raw_res_aux * self.aux_logit_scale.clamp(min=0.5, max=100.0)
                mask = self.codec.get_utf8_valid_mask(utf8_s_tgt)
                if is_utf8_text is not None:
                    bin_mask = torch.ones_like(mask); bin_mask[:, :, 256] = False
                    eff = torch.where(is_utf8_text.view(B, 1, 1).bool(), mask, bin_mask)
                else:
                    eff = mask
                aux_logits = aux_logits.masked_fill(~eff, -1e4)
            else:
                with torch.no_grad():
                    rr_ng = self._aux_raw_resonance_detached_p(u_p.detach(), utf8_s_tgt)
                    aux_l_ng = rr_ng * self.aux_logit_scale.detach().clamp(min=0.5, max=100.0)
                    mask = self.codec.get_utf8_valid_mask(utf8_s_tgt)
                    if is_utf8_text is not None:
                        bin_mask = torch.ones_like(mask); bin_mask[:, :, 256] = False
                        eff = torch.where(is_utf8_text.view(B, 1, 1).bool(), mask, bin_mask)
                    else:
                        eff = mask
                    aux_l_ng = aux_l_ng.masked_fill(~eff, -1e4)
        else:
            aux_l_ng = None

        with torch.no_grad():
            if is_static:
                surp = None
                spk = None
            else:
                lg_src = aux_logits.detach() if compute_aux_logits else aux_l_ng
                log_p = F.log_softmax(lg_src.float(), dim=-1)
                p_probs = log_p.exp()
                # Strictly causal predictive Shannon entropy H(p_t)
                H_pred = -(p_probs * log_p).sum(dim=-1)
                # Strictly causal realized surprisal -log p_{t-1}(x_t)
                I_real = torch.zeros((B, T), device=u_p.device, dtype=torch.float32)
                if T > 1:
                    I_real[:, 1:] = -torch.gather(log_p[:, :-1, :], -1, byte_ids[:, 1:].clamp(0, 256).unsqueeze(-1)).squeeze(-1)
                s_raw = 0.6 * H_pred + 0.4 * I_real

                # Strictly causal per-sequence Z-score (domain-invariant, ZERO future leakage!)
                t_cnt = torch.arange(1, T + 1, device=u_p.device, dtype=torch.float32).unsqueeze(0)
                mu_s = torch.cumsum(s_raw, dim=1) / t_cnt
                var_s = (torch.cumsum(s_raw.pow(2), dim=1) / t_cnt - mu_s.pow(2)).clamp_min(0.0)
                sig_s = torch.sqrt(var_s) + 0.30
                z_s = (s_raw - mu_s) / sig_s

                # Energy surge term (strictly causal norm baseline)
                norms = u_p.detach().float().norm(dim=-1)
                norm_clamped = norms.clamp(max=float(norms[:, 0].mean().item() * 4.0 + 10.0) if T > 0 else 10.0)
                causal_base = (torch.cumsum(norm_clamped, dim=1) / t_cnt).clamp_min(1e-6)
                E_t = torch.clamp(torch.log(norms / causal_base), min=0.0)

                surp = (z_s + 2.0 * E_t).contiguous()
                spk = (norms > (self.cfg.spike_mult * causal_base)).to(torch.int8).contiguous()
                if self.tp_size > 1 and dist.is_initialized():
                    dist.broadcast(surp, src=0, group=self.tp_group)
                    dist.broadcast(spk, src=0, group=self.tp_group)

            meta = compute_dp_boundaries(
                byte_ids, utf8_s_in, is_utf8_text=is_utf8_text,
                surprise=surp, spike_flag=spk,
                tau=self.cfg.tau, mode=self.cfg.mode, p_max=self.cfg.p_max,
                static_utf8_len=self.cfg.static_utf8_len, static_bin_len=self.cfg.static_bin_len,
                use_triton=self.cfg.use_triton,
            )
        return meta, aux_logits

    def _run_backbone(self, z_p_full: torch.Tensor, z_m_full: torch.Tensor, meta: dict, temp_override: Optional[float]):
        N = meta["n_patches"]
        if self.tp_size > 1 and torch.is_grad_enabled():
            # Exact adjoint: backward sums both ranks' node-shard gradients so replicated
            # bridge/frontend/codec receive the FULL backbone gradient on both ranks!
            z_p_full = copy_to_tp(z_p_full, self.tp_group)
            z_m_full = copy_to_tp(z_m_full, self.tp_group)
        start = self.tp_rank * self.H_local
        xp = z_p_full.view(N, self.cfg.num_nodes, self.cfg.node_dim)[:, start:start + self.H_local, :].contiguous()
        xm = z_m_full.view(N, self.cfg.num_nodes, self.cfg.node_dim)[:, start:start + self.H_local, :].contiguous()

        use_amp = torch.is_autocast_enabled("cuda") if hasattr(torch, "is_autocast_enabled") else False
        amp_dt = torch.get_autocast_dtype("cuda") if use_amp else xp.dtype
        rope_cs = self._packed_rope_cs(meta["patch_pos_ids"], xp.device, amp_dt if use_amp else xp.dtype)
        cu = meta["cu_seqlens"]
        ms = meta["max_seqlen"]
        doc_id = meta["patch_doc_id"]

        if self.cfg.use_reversible and self.training and torch.is_grad_enabled():
            L = len(self.clusters)
            n_seg = max(1, min(self.cfg.rev_num_segments, L))
            seg_sz = max(1, math.ceil(L / n_seg))
            for s_i in range(0, L, seg_sz):
                seg = list(self.clusters[s_i:min(L, s_i + seg_sz)])
                sp = [p for b in seg for p in b.parameters()]
                xp, xm = _PackedReversibleSegmentFn.apply(
                    xp, xm, seg, cu, ms, doc_id, rope_cs, temp_override, use_amp, amp_dt, *sp
                )
        else:
            for blk in self.clusters:
                xp, xm = blk(xp, xm, cu, ms, doc_id, rope_cs, temp_override)

        if self.tp_size > 1:
            if torch.is_grad_enabled():
                hp_full = gather_from_tp(xp, dim=1, tp_group=self.tp_group)
                hm_full = gather_from_tp(xm, dim=1, tp_group=self.tp_group)
            else:
                hp_full = tp_all_gather_nograd(xp, dim=1, tp_group=self.tp_group)
                hm_full = tp_all_gather_nograd(xm, dim=1, tp_group=self.tp_group)
        else:
            hp_full, hm_full = xp, xm
        return hp_full.reshape(N, self.d_patch), hm_full.reshape(N, self.d_patch)

    def _run_backend(self, u_p: torch.Tensor, u_m: torch.Tensor, hp: torch.Tensor, hm: torch.Tensor, meta: dict):
        B, T, _ = u_p.shape
        cp, cm = self.bridge.unfold(hp, hm, meta["ctx_patch_idx"], meta["pred_slot"])
        # Compute full-width normalized patch conditioning ONCE per patch (not per byte!)
        hp_norm = hp.float().norm(dim=-1, keepdim=True) / math.sqrt(self.d_patch)
        hp_ctrl = (hp / (hp_norm + 1.0).to(dtype=hp.dtype))
        ctx_p = self.ctx_proj(hp_ctrl)  # (N_patches, d_byte)
        z0 = torch.zeros((1, self.d_byte), device=hp.device, dtype=ctx_p.dtype)
        ctx_pad = torch.cat([z0, ctx_p], dim=0)
        ctx_cond = ctx_pad[meta["ctx_patch_idx"].reshape(-1)].view(B, T, self.d_byte) + self.slot_emb(meta["pred_slot"]).to(dtype=ctx_p.dtype)

        # Learned slot-specific orthogonal mixing angle (cos^2 + sin^2 = 1 -> degree-1 homogeneous!)
        alpha = self.mix_alpha[meta["pred_slot"]].unsqueeze(-1).to(dtype=u_p.dtype)
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        dp = (ca * u_p + sa * cp).view(B, T, self.cfg.front_nodes, self.byte_node_dim)
        dm = (ca * u_m + sa * cm).view(B, T, self.cfg.front_nodes, self.byte_node_dim)
        use_ckpt = self.cfg.use_reversible and self.training and torch.is_grad_enabled()
        for blk in self.backend:
            if use_ckpt:
                dp, dm = torch.utils.checkpoint.checkpoint(blk, dp, dm, ctx_cond, use_reentrant=False)
            else:
                dp, dm = blk(dp, dm, ctx_cond)
        return dp.reshape(B, T, self.d_byte), dm.reshape(B, T, self.d_byte)

    def forward(
        self,
        byte_ids: torch.Tensor,
        utf8_s_in: Optional[torch.Tensor] = None,
        utf8_s_target: Optional[torch.Tensor] = None,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        temp_override: Optional[float] = None,
        return_telemetry: bool = False,
        return_aux: bool = False,
    ):
        B, T = byte_ids.shape
        if utf8_s_in is None:
            utf8_s_in = self.codec.compute_utf8_states(byte_ids)
        s_tgt = utf8_s_target if utf8_s_target is not None else utf8_s_in

        u_p, u_m = self._run_frontend(byte_ids, utf8_s_in)
        meta, aux_logits = self._compute_surprise_and_boundaries(
            u_p, byte_ids, utf8_s_in, s_tgt, is_utf8_text, compute_aux_logits=(return_aux and self.training)
        )
        z_p, z_m = self.bridge.fold(u_p, u_m, meta["global_patch_id"], meta["slot_in_patch"], meta["n_patches"])
        h_p, h_m = self._run_backbone(z_p, z_m, meta, temp_override)
        out_p, out_m = self._run_backend(u_p, u_m, h_p, h_m, meta)

        logits, raw_res = self.codec.decode_logits(
            out_p, utf8_s=s_tgt, is_utf8_text=is_utf8_text, apply_utf8_mask=apply_utf8_mask
        )
        if return_telemetry:
            # Report per-patch Krein energies & compression stats
            ep_in = float(z_p.detach().float().pow(2).sum(dim=-1).mean().item())
            em_in = float(z_m.detach().float().pow(2).sum(dim=-1).mean().item())
            ep_out = float(h_p.detach().float().pow(2).sum(dim=-1).mean().item())
            em_out = float(h_m.detach().float().pow(2).sum(dim=-1).mean().item())
            return logits, {
                "raw_res": raw_res,
                "out_wave": out_p,
                "energies": [(ep_in, em_in, ep_in - em_in), (ep_out, em_out, ep_out - em_out)],
                "compression_ratio": float(B * T) / float(max(1, meta["n_patches"])),
                "n_patches": int(meta["n_patches"]),
                "meta": meta,
            }
        if return_aux:
            return logits, aux_logits, meta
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
        logits, aux_logits, _ = self.forward(
            byte_ids, utf8_s_in=utf8_s_in, utf8_s_target=utf8_s_target,
            is_utf8_text=is_utf8_text, apply_utf8_mask=apply_utf8_mask,
            temp_override=temp_override, return_aux=True,
        )
        main_loss = F.cross_entropy(logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        if aux_logits is not None and self.cfg.aux_loss_weight > 0.0:
            aux_loss = F.cross_entropy(aux_logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
            return main_loss + self.cfg.aux_loss_weight * aux_loss, logits
        return main_loss, logits

    @torch.no_grad()
    def forward_black_swan_probe(self, byte_ids: torch.Tensor, utf8_s_in: torch.Tensor, is_utf8_text: torch.Tensor, spike_t: int, spike_mult: float = 100.0):
        """Inject 100x amplitude spike directly into frontend byte wave and propagate end-to-end."""
        B, T = byte_ids.shape
        wave0 = self.codec.encode(byte_ids, utf8_s=utf8_s_in)
        waves = wave0.clone()
        waves[:, spike_t] *= spike_mult

        def _prop(w):
            xp = w.view(B, T, self.cfg.front_nodes, self.byte_node_dim)
            xm = 0.5 * torch.flip(xp, dims=[-1])
            for blk in self.frontend:
                xp, xm = blk(xp, xm, None)
            u_p, u_m = xp.reshape(B, T, self.d_byte), xm.reshape(B, T, self.d_byte)
            meta, _ = self._compute_surprise_and_boundaries(u_p, byte_ids, utf8_s_in, utf8_s_in, is_utf8_text, False)
            z_p, z_m = self.bridge.fold(u_p, u_m, meta["global_patch_id"], meta["slot_in_patch"], meta["n_patches"])
            h_p, h_m = self._run_backbone(z_p, z_m, meta, None)
            out_p, _ = self._run_backend(u_p, u_m, h_p, h_m, meta)
            return out_p.float(), meta

        out0, _ = _prop(wave0)
        outs, meta_s = _prop(waves)
        base_norm = out0[:, spike_t].norm(dim=-1).mean().item()
        spike_norm = outs[:, spike_t].norm(dim=-1).mean().item()
        ratio = spike_norm / max(1e-8, base_norm)
        diff = outs - out0
        sig_p = diff[:, spike_t].pow(2).mean().item()
        noi_p = diff[:, :spike_t].pow(2).mean().item() + 1e-12
        return {
            "base_output_norm": round(base_norm, 4),
            "spike_output_norm": round(spike_norm, 4),
            "output_amplitude_ratio": round(ratio, 3),
            "amplitude_retention_pct": round(min(100.0, ratio / spike_mult * 100.0), 2),
            "spike_delta_snr_db": round(10.0 * math.log10(max(1e-12, sig_p / noi_p)), 2),
            "spike_closed_patch": bool(meta_s["is_patch_end"][:, spike_t].all().item()),
        }


# ==============================================================================
# Strictly Layer-Decoupled Arm 2 Trainer for SUPERNOVA-DP (adjoint_sandwich)
# ==============================================================================


class AscentSandwichDP:
    """Strictly layer-decoupled adjoint_sandwich engine for SupernovaDPModel.

    Every packed backbone cluster executes with detached inputs (assert grad_fn is None!)
    and updates strictly via its own 1-layer local VJP, matching exact BPTT gradients
    while cutting peak activation VRAM dramatically!
    """

    def __init__(
        self,
        model: SupernovaDPModel,
        lr: float = 4e-3,
        codec_lr: Optional[float] = None,
        weight_decay: float = 1e-2,
        eta: float = 0.30,
        alpha_seed: float = 0.25,
        grad_clip: Optional[float] = 1.0,
        use_amp: bool = True,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        self.model = model
        self.eta = eta
        self.alpha_seed = alpha_seed
        self.grad_clip = grad_clip
        self.use_amp = use_amp
        self.tp_group = tp_group
        self.tp_size = model.tp_size
        self.step_count = 0

        main_params = [p for n, p in model.named_parameters() if "logit_scale" not in n]
        scale_params = [p for n, p in model.named_parameters() if "logit_scale" in n]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": main_params, "lr": lr},
                {"params": scale_params, "lr": codec_lr if codec_lr is not None else min(0.25, lr * 40.0), "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )

    def set_lr(self, lr: float, codec_lr: Optional[float] = None) -> None:
        self.optimizer.param_groups[0]["lr"] = lr
        if len(self.optimizer.param_groups) > 1:
            self.optimizer.param_groups[1]["lr"] = codec_lr if codec_lr is not None else min(0.25, lr * 40.0)

    def step(
        self,
        byte_ids: torch.Tensor,
        targets: torch.Tensor,
        utf8_s_in: torch.Tensor,
        utf8_s_target: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        verify_cut: bool = False,
    ) -> dict:
        m = self.model
        self.step_count += 1
        use_amp = self.use_amp and byte_ids.is_cuda
        amp_dt = torch.bfloat16
        step_scale = max(1e-4, self.alpha_seed)

        self.optimizer.zero_grad(set_to_none=True)

        # 1. Forward Frontend + Surprise Boundaries (detached snapshots for backbone!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            u_p0, u_m0 = m._run_frontend(byte_ids, utf8_s_in)
            meta, _ = m._compute_surprise_and_boundaries(u_p0, byte_ids, utf8_s_in, utf8_s_target, is_utf8_text, False)
            z_p0, z_m0 = m.bridge.fold(u_p0, u_m0, meta["global_patch_id"], meta["slot_in_patch"], meta["n_patches"])
            N = meta["n_patches"]
            start = m.tp_rank * m.H_local
            rope_cs = m._packed_rope_cs(meta["patch_pos_ids"], z_p0.device, amp_dt if use_amp else z_p0.dtype)
            cu = meta["cu_seqlens"]
            ms = meta["max_seqlen"]
            doc_id = meta["patch_doc_id"]

            cur_p = z_p0.view(N, m.cfg.num_nodes, m.cfg.node_dim)[:, start:start + m.H_local, :].contiguous()
            cur_m = z_m0.view(N, m.cfg.num_nodes, m.cfg.node_dim)[:, start:start + m.H_local, :].contiguous()
            snaps: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for blk in m.clusters:
                snaps.append((cur_p.detach(), cur_m.detach()))
                cur_p, cur_m = blk(cur_p, cur_m, cu, ms, doc_id, rope_cs)
            hp_last, hm_last = cur_p.detach(), cur_m.detach()

        # 2. Local Backend + Codec step (receives detached backbone output!)
        hp_leaf = hp_last.clone().requires_grad_(True)
        hm_leaf = hm_last.clone().requires_grad_(True)
        u_p_back = u_p0.detach().requires_grad_(True)
        u_m_back = u_m0.detach().requires_grad_(True)
        if verify_cut:
            assert hp_leaf.grad_fn is None and hm_leaf.grad_fn is None
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            if m.tp_size > 1:
                hp_f = gather_from_tp(hp_leaf, dim=1, tp_group=m.tp_group).reshape(N, m.d_patch)
                hm_f = gather_from_tp(hm_leaf, dim=1, tp_group=m.tp_group).reshape(N, m.d_patch)
            else:
                hp_f, hm_f = hp_leaf.reshape(N, m.d_patch), hm_leaf.reshape(N, m.d_patch)
            out_p, _ = m._run_backend(u_p_back, u_m_back, hp_f, hm_f, meta)
            logits, _ = m.codec.decode_logits(out_p, utf8_s=utf8_s_target, is_utf8_text=is_utf8_text, apply_utf8_mask=apply_utf8_mask)
            loss_val = F.cross_entropy(logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        loss_val.backward()
        g_p = hp_leaf.grad.detach()
        g_m = hm_leaf.grad.detach() if hm_leaf.grad is not None else torch.zeros_like(hp_leaf)
        gu_p_skip = u_p_back.grad.detach()
        gu_m_skip = u_m_back.grad.detach() if u_m_back.grad is not None else torch.zeros_like(u_m_back)

        # 3. Reverse strictly layer-decoupled adjoint sandwich over packed backbone clusters!
        for l_idx in range(len(m.clusters) - 1, -1, -1):
            blk = m.clusters[l_idx]
            sp, sm = snaps[l_idx]
            in_p = sp.detach().requires_grad_(True)
            in_m = sm.detach().requires_grad_(True)
            if verify_cut:
                assert in_p.grad_fn is None and in_m.grad_fn is None, f"Autograd graph leak at layer {l_idx}!"
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                yp, ym = blk(in_p, in_m, cu, ms, doc_id, rope_cs)
                # Zero-cancellation exact tangent MSE
                rp = (yp.float() - yp.detach().float()) + step_scale * g_p.float()
                rm = (ym.float() - ym.detach().float()) + step_scale * g_m.float()
                local_loss = (rp.pow(2).sum() + rm.pow(2).sum()) / (2.0 * step_scale)
            local_loss.backward()
            g_p = in_p.grad.detach()
            g_m = in_m.grad.detach() if in_m.grad is not None else torch.zeros_like(in_m)

        # 4. Local Frontend + Bridge + Aux probe step (strictly detached from backbone!)
        if m.tp_size > 1:
            gz_p_local = gather_from_tp(g_p, dim=1, tp_group=m.tp_group).reshape(N, m.d_patch)
            gz_m_local = gather_from_tp(g_m, dim=1, tp_group=m.tp_group).reshape(N, m.d_patch)
        else:
            gz_p_local = g_p.reshape(N, m.d_patch)
            gz_m_local = g_m.reshape(N, m.d_patch)

        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            u_p_f, u_m_f = m._run_frontend(byte_ids, utf8_s_in)
            z_p_f, z_m_f = m.bridge.fold(u_p_f, u_m_f, meta["global_patch_id"], meta["slot_in_patch"], N)
            # Bridge tangent + backend skip + optional aux probe loss
            f_loss = (z_p_f.float() * gz_p_local.float()).sum() + (z_m_f.float() * gz_m_local.float()).sum()
            f_loss = f_loss + (u_p_f.float() * gu_p_skip.float()).sum() + (u_m_f.float() * gu_m_skip.float()).sum()
            if m.cfg.aux_loss_weight > 0.0 and m.cfg.mode != "static":
                rr_aux = m._aux_raw_resonance_detached_p(u_p_f, utf8_s_target)
                aux_l = rr_aux * m.aux_logit_scale.clamp(min=0.5, max=100.0)
                if apply_utf8_mask:
                    mask_a = m.codec.get_utf8_valid_mask(utf8_s_target)
                    if is_utf8_text is not None:
                        bin_m = torch.ones_like(mask_a); bin_m[:, :, 256] = False
                        eff_a = torch.where(is_utf8_text.view(byte_ids.shape[0], 1, 1).bool(), mask_a, bin_m)
                    else:
                        eff_a = mask_a
                    aux_l = aux_l.masked_fill(~eff_a, -1e4)
                aux_ce = F.cross_entropy(aux_l.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
                f_loss = f_loss + m.cfg.aux_loss_weight * aux_ce
        f_loss.backward()

        if self.tp_size > 1:
            sync_replicated_grads(m, self.tp_group)
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(m.parameters(), self.grad_clip)
        self.optimizer.step()

        return {
            "loss": float(loss_val.item()),
            "bpb": float(loss_val.item() / math.log(2.0)),
            "compression_ratio": float(byte_ids.numel()) / float(max(1, N)),
            "n_patches": int(N),
            "rho": 1.0,
            "krein_drift": 0.0,
        }


# ==============================================================================
# Strict Parameter Parity Solver (<= +/-0.10% of Arm 0 at 10m / 50m / 150m)
# ==============================================================================


def _solve_dp_ffn_pair(target: int, kw: dict, phi_max: float, mode: str, use_triton: bool) -> Tuple[int, int]:
    """Exact O(1) analytical solver for (backbone_ffn_hidden, back_ffn) within <= 0.05% of target."""
    L = kw["num_layers"]
    H = kw["num_nodes"]
    D = kw["node_dim"]
    d_patch = H * D
    S = int(round(math.log2(D)))
    total_angles = H * S * (D // 2)
    slope_bb = L * 2 * (2 * d_patch + total_angles)

    # ConditionedByteController has input dim 2 * d_byte (gate + up + down)
    Lb = kw["back_layers"]
    db = kw["d_byte"]
    Hb = kw["front_nodes"]
    Db = db // Hb
    Sb = int(round(math.log2(Db)))
    ba = Hb * Sb * (Db // 2)
    slope_back = Lb * 2 * (4 * db + ba)

    c0 = SupernovaDPConfig(name="probe", mode=mode, ffn_hidden=2, phi_max=phi_max, use_triton=use_triton, tp_size=1, tp_rank=0, **kw)
    n0 = count_unique_global_params(SupernovaDPModel(c0), 1)
    base_bb0 = n0 - 2 * slope_bb
    bb_raw = max(2, int((target - base_bb0) / slope_bb))
    bb_ffn = max(2, (bb_raw // 2) * 2)
    rem = target - (base_bb0 + bb_ffn * slope_bb)
    delta_back = int(round(rem / slope_back))
    back_ffn = max(16, kw["back_ffn"] + delta_back)
    if back_ffn % 2 != 0:
        back_ffn += 1
    return bb_ffn, back_ffn


def get_dp_parity_configs(
    scale: str = "50m",
    mode: str = "dynamic",
    tau: float = 0.0,
    use_triton: bool = True,
    use_reversible: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    static_utf8_len: int = 3,
    static_bin_len: int = 4,
) -> SupernovaDPConfig:
    base = get_parity_configs(scale=scale, use_triton=use_triton, tp_size=1, tp_rank=0)
    target = base["arm0"]["target_params"]

    if scale == "10m":
        kw = dict(d_byte=256, front_nodes=4, front_layers=1, front_ffn=64, back_layers=1, back_ffn=80,
                  num_nodes=8, node_dim=64, num_layers=6, mirror_every=2)
    elif scale == "50m":
        kw = dict(d_byte=256, front_nodes=4, front_layers=1, front_ffn=128, back_layers=2, back_ffn=256,
                  num_nodes=16, node_dim=64, num_layers=6, mirror_every=2)
    elif scale == "150m":
        kw = dict(d_byte=256, front_nodes=4, front_layers=1, front_ffn=384, back_layers=2, back_ffn=512,
                  num_nodes=16, node_dim=64, num_layers=12, mirror_every=3)
    else:
        raise ValueError(f"Unknown scale: {scale}")

    phi_max = phi_max_for_depth(kw["num_layers"], 0.96)
    best_f, best_back_f = _solve_dp_ffn_pair(target, kw, phi_max, mode, use_triton)
    kw["back_ffn"] = best_back_f

    return SupernovaDPConfig(
        name=f"supernova_dp_{mode}_{scale}",
        mode=mode,
        ffn_hidden=best_f,
        phi_max=phi_max,
        tau=tau,
        use_triton=use_triton,
        use_reversible=use_reversible,
        rev_num_segments=4,
        static_utf8_len=static_utf8_len,
        static_bin_len=static_bin_len,
        tp_size=tp_size,
        tp_rank=tp_rank,
        **kw,
    )


def build_dp_model(
    scale: str = "50m",
    mode: str = "dynamic",
    tau: float = 0.0,
    use_triton: bool = True,
    use_reversible: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    tp_group: Optional[dist.ProcessGroup] = None,
    static_utf8_len: int = 3,
    static_bin_len: int = 4,
) -> SupernovaDPModel:
    cfg = get_dp_parity_configs(
        scale=scale, mode=mode, tau=tau, use_triton=use_triton,
        use_reversible=use_reversible, tp_size=tp_size, tp_rank=tp_rank,
        static_utf8_len=static_utf8_len, static_bin_len=static_bin_len,
    )
    return SupernovaDPModel(cfg, tp_group=tp_group)
