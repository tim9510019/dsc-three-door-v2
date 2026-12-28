"""Phase 5 Continual Learning Engines, Drift Tracker, Crosstalk Monitor & +10% Expansion.

Implements:
  1. EWCController             : TP=2-exact normalized diagonal Fisher EWC for Arm 0-EWC.
  2. AscentSandwichCLEngine    : Strictly layer-decoupled adjoint_sandwich (assert grad_fn is None)
                                 for Arm 2-Base (cl_enabled=False) & Arm 2-CL (cl_enabled=True):
                                   - OOD conjugate resonance margin eta_t gating (zero extra fwd)
                                   - Depth-stratified 1-layer local tangent anchor Omega_l
                                   - Top-layer ascent_unfold RMS angular velocity damping dtheta_max
  3. LayerDriftTracker         : TP=2-exact per-layer relative L2 parameter drift ΔW_l.
  4. ManifoldCrosstalkTracker  : Measures r_xtalk = ((K-1)*eps_static + dt*delta_step) / (E_sig/2).
  5. DynamicFractalNodeExpansion (Arm 2-CL-Grow)   : Exact +10% orthogonal Givens+Cayley bank.
  6. MatchedLlamaAdapterExpansion (Arm 0-Adapter)  : Exact parameter-matched +10% LoRA/Adapter bank.
     Both Stage 5C expansions use ZERO task-ID oracle (input-driven cosine prototype router).
"""
from __future__ import annotations

import math
import os
import sys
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

from ascent_sandwich_engine import AscentSandwichEngine
from supernova_models import CayleyOrthogonalLinear, LlamaBaselineTransformer, SupernovaModel
from tp2_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    copy_to_tp,
    count_unique_global_params,
    gather_from_tp,
    is_sharded,
    mark_sum_grad,
    sync_replicated_grads,
    tp_all_gather_nograd,
    tp_all_reduce_sum_nograd,
)
from triton_supernova_ops import butterfly_forward


def _global_param_sum_sq(tensors: List[Tuple[nn.Parameter, torch.Tensor]], tp_size: int, tp_group) -> float:
    """TP=2-exact sum of squared norms over unique global parameters."""
    sharded_sq = 0.0
    rep_sq = 0.0
    for p, t in tensors:
        s = float(t.float().pow(2).sum().item())
        if tp_size > 1 and is_sharded(p):
            sharded_sq += s
        else:
            rep_sq += s
    if tp_size > 1 and dist.is_initialized():
        st = torch.tensor([sharded_sq], device=tensors[0][1].device, dtype=torch.float64)
        st = tp_all_reduce_sum_nograd(st, tp_group)
        sharded_sq = float(st.item())
    return sharded_sq + rep_sq


def _global_param_mean_and_count(
    tensors: List[Tuple[nn.Parameter, torch.Tensor]], tp_size: int, tp_group
) -> Tuple[float, int]:
    sharded_sum = 0.0
    sharded_cnt = 0
    rep_sum = 0.0
    rep_cnt = 0
    device = None
    for p, t in tensors:
        device = t.device
        s = float(t.float().sum().item())
        c = int(t.numel())
        if tp_size > 1 and is_sharded(p):
            sharded_sum += s
            sharded_cnt += c
        else:
            rep_sum += s
            rep_cnt += c
    if tp_size > 1 and dist.is_initialized() and device is not None:
        st = torch.tensor([sharded_sum, float(sharded_cnt)], device=device, dtype=torch.float64)
        st = tp_all_reduce_sum_nograd(st, tp_group)
        sharded_sum = float(st[0].item())
        sharded_cnt = int(round(st[1].item()))
    tot_cnt = max(1, sharded_cnt + rep_cnt)
    return (sharded_sum + rep_sum) / float(tot_cnt), tot_cnt


def reset_optimizer_state(opt: torch.optim.Optimizer) -> None:
    """Cleanly reset AdamW moment buffers at task boundaries (fair CL protocol)."""
    opt.state.clear()


# ==============================================================================
# 1. TP=2-Exact Normalized Diagonal Fisher EWC (for Arm 0-EWC)
# ==============================================================================


class EWCController:
    """Online normalized diagonal Fisher Elastic Weight Consolidation (TP=2 exact)."""

    def __init__(
        self,
        model: nn.Module,
        ewc_lambda: float = 25.0,
        fisher_decay: float = 1.0,
        tp_size: int = 1,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        self.model = model
        self.ewc_lambda = float(ewc_lambda)
        self.fisher_decay = float(fisher_decay)
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.fisher_cum: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}
        self.num_tasks = 0

    def consolidate(
        self,
        loader,
        device: torch.device,
        n_batches: int = 32,
        batch_size: int = 32,
        use_amp: bool = True,
    ) -> dict:
        """Estimate normalized diagonal Fisher on current task & accumulate online EWC state."""
        was_train = self.model.training
        self.model.eval()
        named_p = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        f_acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named_p}

        for _ in range(n_batches):
            self.model.zero_grad(set_to_none=True)
            b = loader.get_bpe_batch(device, batch_size=batch_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
                loss, _ = self.model.compute_loss(b["input_ids"], b["targets"])
            loss.backward()
            if self.tp_size > 1:
                sync_replicated_grads(self.model, self.tp_group)
            with torch.no_grad():
                for n, p in named_p:
                    if p.grad is not None and torch.isfinite(p.grad).all():
                        f_acc[n].add_(p.grad.float().pow(2))

        self.model.zero_grad(set_to_none=True)
        for n in f_acc:
            f_acc[n].div_(float(max(1, n_batches)))

        # Scale-invariant global Fisher normalization (TP=2 exact!)
        f_mean, _ = _global_param_mean_and_count([(p, f_acc[n]) for n, p in named_p], self.tp_size, self.tp_group)
        scale = 1.0 / (f_mean + 1e-8)

        with torch.no_grad():
            for n, p in named_p:
                f_norm = (f_acc[n] * scale).clamp(max=100.0)
                if n not in self.fisher_cum:
                    self.fisher_cum[n] = f_norm.to(dtype=torch.bfloat16)
                    self.anchor[n] = p.detach().to(dtype=torch.bfloat16).clone()
                else:
                    # Online EWC accumulation with weighted anchor average
                    f_old = self.fisher_cum[n].float() * self.fisher_decay
                    f_new = f_old + f_norm
                    theta_old = self.anchor[n].float()
                    theta_new = (f_old * theta_old + f_norm * p.detach().float()) / (f_new + 1e-8)
                    self.fisher_cum[n] = f_new.clamp(max=200.0).to(dtype=torch.bfloat16)
                    self.anchor[n] = theta_new.to(dtype=torch.bfloat16)

        self.num_tasks += 1
        if was_train:
            self.model.train()
        return {"num_tasks": self.num_tasks, "raw_fisher_mean": f_mean, "ewc_lambda": self.ewc_lambda}

    @torch.no_grad()
    def apply_grad_penalty(self) -> float:
        """Directly add exact EWC gradient lambda * F_cum * (theta - theta*) (O(params), zero extra graph!)."""
        if self.num_tasks == 0 or self.ewc_lambda <= 0.0:
            return 0.0
        pen_sq = 0.0
        for n, p in self.model.named_parameters():
            if not p.requires_grad or n not in self.fisher_cum:
                continue
            diff = p.detach().float() - self.anchor[n].float()
            f = self.fisher_cum[n].float()
            g_ewc = (self.ewc_lambda * f * diff).to(dtype=p.dtype)
            if p.grad is None:
                p.grad = g_ewc.clone()
            else:
                p.grad.add_(g_ewc)
            pen_sq += float((f * diff.pow(2)).sum().item())
        return 0.5 * self.ewc_lambda * pen_sq


# ==============================================================================
# 2. Layer-Wise Weight Drift Tracker (TP=2 exact, Reviewer Defense #3)
# ==============================================================================


class LayerDriftTracker:
    """Snapshots per-layer weights after T1 and computes exact TP=2 relative L2 drift."""

    def __init__(self, model: nn.Module, tp_size: int = 1, tp_group=None):
        self.model = model
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.is_llama = isinstance(model, LlamaBaselineTransformer)
        self.base_snap: Dict[str, torch.Tensor] = {}

    def _layer_groups(self) -> List[Tuple[str, List[Tuple[str, nn.Parameter]]]]:
        groups: List[Tuple[str, List[Tuple[str, nn.Parameter]]]] = []
        if self.is_llama:
            emb_ps = [(f"tok_emb.{n}", p) for n, p in self.model.tok_emb.named_parameters()]
            groups.append(("embed", emb_ps))
            for idx, blk in enumerate(self.model.blocks):
                ps = [(f"blocks.{idx}.{n}", p) for n, p in blk.named_parameters()]
                groups.append((f"L{idx+1}", ps))
            nf_ps = [(f"norm_f.{n}", p) for n, p in self.model.norm_f.named_parameters()]
            groups.append(("head_norm", nf_ps))
        else:
            c_ps = [(f"codec.{n}", p) for n, p in self.model.codec.named_parameters()]
            groups.append(("codec", c_ps))
            for idx, blk in enumerate(self.model.clusters):
                ps = [(f"clusters.{idx}.{n}", p) for n, p in blk.named_parameters()]
                groups.append((f"L{idx+1}", ps))
        return groups

    @torch.no_grad()
    def snapshot_base(self) -> None:
        self.base_snap = {}
        for _, ps in self._layer_groups():
            for name, p in ps:
                self.base_snap[name] = p.detach().to(dtype=torch.float32, device="cpu").clone()

    @torch.no_grad()
    def compute_drift(self) -> Dict[str, float]:
        assert self.base_snap, "Call snapshot_base() after T1 first!"
        out: Dict[str, float] = {}
        for label, ps in self._layer_groups():
            diff_pairs = []
            base_pairs = []
            for name, p in ps:
                if name not in self.base_snap:
                    continue
                b = self.base_snap[name].to(device=p.device, dtype=torch.float32)
                diff_pairs.append((p, p.detach().float() - b))
                base_pairs.append((p, b))
            if not diff_pairs:
                continue
            d_sq = _global_param_sum_sq(diff_pairs, self.tp_size, self.tp_group)
            b_sq = _global_param_sum_sq(base_pairs, self.tp_size, self.tp_group)
            out[label] = round(math.sqrt(d_sq) / (math.sqrt(b_sq) + 1e-12), 5)
        return out


# ==============================================================================
# 3. Stage 5C Orthogonal Fractal Sub-Node Bank (+10%) & Matched Llama Adapter
# ==============================================================================


class FractalSubNodeBank(nn.Module):
    """Orthogonal Givens angle delta + Cayley O(H) connectome bank (exact Krein conservation!)."""

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        rank: int,
        theta_max: float = 1.2,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.H_local = num_nodes // tp_size
        self.D = node_dim
        self.d_model = num_nodes * node_dim
        self.S = int(round(math.log2(node_dim)))
        self.total_angles = num_nodes * self.S * (node_dim // 2)
        self.rank = rank
        self.theta_max = theta_max
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        # Low-rank orthogonal Givens delta controllers (zero-initialized out_proj -> 0 jump at mount!)
        self.m_in = ColumnParallelLinear(self.d_model, rank, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.m_out = RowParallelLinear(rank, self.total_angles, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.p_in = ColumnParallelLinear(self.d_model, rank, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.p_out = RowParallelLinear(rank, self.total_angles, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        nn.init.zeros_(self.m_out.weight)
        nn.init.zeros_(self.p_out.weight)

        # Orthogonal Cayley connectome factor R_g in O(H), initialized to exact I_H
        self.route_R_g = CayleyOrthogonalLinear(num_nodes, init_scale=0.0)
        if tp_size > 1:
            mark_sum_grad(self.route_R_g.M)

        # Zero task-ID oracle input-driven cosine prototype router (replicated!)
        self.register_buffer("proto_old", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("proto_new", torch.zeros(self.d_model, dtype=torch.float32))
        self.router_kappa = 6.0

    def set_prototypes(self, p_old: torch.Tensor, p_new: torch.Tensor) -> None:
        self.proto_old.copy_(F.normalize(p_old.float(), dim=0))
        self.proto_new.copy_(F.normalize(p_new.float(), dim=0))

    def gate(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Input-driven soft gate g in (0, 1) from cosine resonance (ZERO task-ID oracle!)."""
        if float(self.proto_new.norm().item()) < 1e-6:
            return torch.ones((x_flat.shape[0], x_flat.shape[1], 1), device=x_flat.device, dtype=x_flat.dtype)
        xn = F.normalize(x_flat.float(), dim=-1)
        s_old = torch.matmul(xn, self.proto_old)
        s_new = torch.matmul(xn, self.proto_new)
        g = torch.sigmoid(self.router_kappa * (s_new - s_old))
        return g.unsqueeze(-1).to(dtype=x_flat.dtype)

    def _gather_flat(self, x_local: torch.Tensor) -> torch.Tensor:
        B, T, H, D = x_local.shape
        if self.tp_size > 1:
            xf = gather_from_tp(x_local, dim=2, tp_group=self.tp_group) if torch.is_grad_enabled() else tp_all_gather_nograd(x_local, dim=2, tp_group=self.tp_group)
        else:
            xf = x_local
        return xf.reshape(B, T, self.d_model)

    def delta_theta(self, x_local: torch.Tensor, side: str) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D = x_local.shape
        xf = self._gather_flat(x_local)
        g = self.gate(xf)
        if side == "m":
            d_all = self.m_out(F.silu(self.m_in(xf)))
        else:
            d_all = self.p_out(F.silu(self.p_in(xf)))
        d_all = d_all.view(B, T, self.num_nodes, self.S, D // 2)
        if self.tp_size > 1:
            if torch.is_grad_enabled():
                d_all = copy_to_tp(d_all, self.tp_group)
            st = self.tp_rank * H
            d_loc = d_all[:, :, st : st + H, :, :]
        else:
            d_loc = d_all
        return g.unsqueeze(-1).unsqueeze(-1) * d_loc, g

    def apply_route_g(self, u_local: torch.Tensor, g_mean: torch.Tensor) -> torch.Tensor:
        # Orthogonal Cayley blend (always exact O(H) since R_g(M) is skew-symmetric Cayley!)
        R_g = self.route_R_g.get_matrix().to(dtype=u_local.dtype)
        B, T, H, D = u_local.shape
        if self.tp_size > 1:
            from tp2_parallel import gather_from_tp_reduce_scatter
            uf = gather_from_tp_reduce_scatter(u_local, dim=2, tp_group=self.tp_group) if torch.is_grad_enabled() else tp_all_gather_nograd(u_local, dim=2, tp_group=self.tp_group)
            st = self.tp_rank * self.H_local
            Rs = R_g[st : st + self.H_local, :].contiguous()
            yr = torch.matmul(Rs, uf.reshape(B * T, self.num_nodes, D)).view(B, T, self.H_local, D)
        else:
            yr = torch.matmul(R_g.contiguous(), u_local.reshape(B * T, self.num_nodes, D)).view(B, T, self.num_nodes, D)
        # At mount (M=0), R_g = I so yr == u_local identically!
        return yr


def forward_cluster_with_banks(
    blk,
    X_p_local: torch.Tensor,
    X_m_local: torch.Tensor,
    banks: Optional[List[FractalSubNodeBank]] = None,
    temp_override: Optional[float] = None,
    rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    cached_e_inv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Krein-conserving cluster forward supporting mounted orthogonal sub-node banks."""
    base_fn = getattr(blk, "_base_forward", blk.forward)
    if not banks:
        return base_fn(X_p_local, X_m_local, temp_override=temp_override, rope_cos_sin=rope_cos_sin, cached_e_inv=cached_e_inv)

    # 1. Base angles + routed orthogonal Givens delta angles -> ALWAYS exact O(d) butterfly!
    theta_m = blk.ctrl_minus(X_p_local, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
    g_list = []
    for bk in banks:
        dm, gm = bk.delta_theta(X_p_local, "m")
        theta_m = theta_m + dm
        g_list.append(gm)
    theta_m = blk.ctrl_minus.theta_max * torch.tanh(theta_m / max(1e-6, blk.ctrl_minus.theta_max))
    Z_m = butterfly_forward(X_m_local, theta_m, use_triton=blk.use_triton)

    theta_p = blk.ctrl_plus(Z_m, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
    for bk in banks:
        dp, _ = bk.delta_theta(Z_m, "p")
        theta_p = theta_p + dp
    theta_p = blk.ctrl_plus.theta_max * torch.tanh(theta_p / max(1e-6, blk.ctrl_plus.theta_max))
    Z_p = butterfly_forward(X_p_local, theta_p, use_triton=blk.use_triton)

    # 2. Exact Krein-conserving Lorentz hyperbolic boost
    c, s = blk._compute_boost_params(Z_p, Z_m, differentiable=True, cached_e_inv=cached_e_inv)
    c_d, s_d = c.to(dtype=Z_p.dtype), s.to(dtype=Z_p.dtype)
    U_p = c_d * Z_p + s_d * Z_m
    U_m = s_d * Z_p + c_d * Z_m

    # 3. Base Cayley O(H) connectome followed by mounted orthogonal O(H) factors
    R_mat = blk.route_R.get_matrix().to(dtype=U_p.dtype)
    Y_p = blk._apply_route(U_p, transpose=False, differentiable=True, R_cached=R_mat)
    Y_m = blk._apply_route(U_m, transpose=False, differentiable=True, R_cached=R_mat)
    for bk, gm in zip(banks, g_list):
        Y_p = bk.apply_route_g(Y_p, gm)
        Y_m = bk.apply_route_g(Y_m, gm)
    return Y_p, Y_m


def _solve_fractal_bank_ranks(target_add: int, num_layers: int, num_nodes: int, node_dim: int, tp_size: int = 2) -> List[int]:
    """Solve even per-layer ranks hitting target_add within <= 0.05%."""
    d_model = num_nodes * node_dim
    S = int(round(math.log2(node_dim)))
    total_angles = num_nodes * S * (node_dim // 2)
    per_r = 2 * (d_model + total_angles)  # minus + plus low-rank bottlenecks
    fixed_per_l = num_nodes * num_nodes + 2 * d_model  # Cayley R_g + 2 prototypes (buffers not params)
    # Note proto_old/proto_new are buffers (0 trainable params)
    fixed_per_l = num_nodes * num_nodes
    rem = max(0, target_add - num_layers * fixed_per_l)
    r_base = max(2, int(round(rem / (num_layers * per_r) / tp_size)) * tp_size)
    ranks = [r_base] * num_layers
    cur = sum(fixed_per_l + per_r * r for r in ranks)
    step = tp_size * per_r
    idx = num_layers - 1
    while abs(cur - target_add) > step // 2 and idx >= 0:
        if cur < target_add:
            ranks[idx] += tp_size
            cur += step
        elif ranks[idx] > tp_size:
            ranks[idx] -= tp_size
            cur -= step
        idx -= 1
    return ranks


def mount_fractal_subnode_bank(
    model: SupernovaModel,
    add_fraction: float = 0.10,
    p_old_per_layer: Optional[List[torch.Tensor]] = None,
    p_new_per_layer: Optional[List[torch.Tensor]] = None,
    freeze_base: bool = True,
) -> Tuple[List[FractalSubNodeBank], int]:
    """Freeze prior params & mount exact +add_fraction orthogonal sub-node banks."""
    base_params = count_unique_global_params(model, model.tp_size)
    target_add = int(round(add_fraction * 49_966_273)) if base_params >= 45_000_000 else int(round(add_fraction * base_params))
    L = len(model.clusters)
    ranks = _solve_fractal_bank_ranks(target_add, L, model.cfg.num_nodes, model.cfg.node_dim, tp_size=max(2, model.tp_size))
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    if not hasattr(model, "_cl_banks"):
        model._cl_banks = [[] for _ in range(L)]  # type: ignore[attr-defined]
        model._cl_bank_modules = nn.ModuleList()  # type: ignore[attr-defined]
        # Auto-hook each cluster forward ONCE so ANY model(...) call uses mounted banks!
        for l_i, blk in enumerate(model.clusters):
            if not hasattr(blk, "_base_forward"):
                blk._base_forward = blk.forward  # type: ignore[attr-defined]
            def _make_bank_fwd(idx, b_ref, m_ref):
                def _fwd(X_p_local, X_m_local, temp_override=None, rope_cos_sin=None, cached_e_inv=None):
                    return forward_cluster_with_banks(
                        b_ref, X_p_local, X_m_local,
                        banks=m_ref._cl_banks[idx],
                        temp_override=temp_override,
                        rope_cos_sin=rope_cos_sin,
                        cached_e_inv=cached_e_inv,
                    )
                return _fwd
            blk.forward = _make_bank_fwd(l_i, blk, model)  # type: ignore[method-assign]

    new_banks: List[FractalSubNodeBank] = []
    for l_i, r in enumerate(ranks):
        bk = FractalSubNodeBank(
            num_nodes=model.cfg.num_nodes,
            node_dim=model.cfg.node_dim,
            rank=r,
            theta_max=model.cfg.theta_max,
            tp_size=model.tp_size,
            tp_rank=model.tp_rank,
            tp_group=model.tp_group,
        ).to(device=device, dtype=dtype)
        if p_old_per_layer is not None and p_new_per_layer is not None:
            bk.set_prototypes(p_old_per_layer[l_i], p_new_per_layer[l_i])
        model._cl_banks[l_i].append(bk)  # type: ignore[attr-defined]
        model._cl_bank_modules.append(bk)  # type: ignore[attr-defined]
        new_banks.append(bk)

    added = sum(count_unique_global_params(bk, model.tp_size) for bk in new_banks)
    return new_banks, added


class LlamaLoRAAdapterBank(nn.Module):
    """Exact parameter-matched LoRA/Adapter bank for LlamaBlockTP (ZERO task-ID oracle!)."""

    def __init__(self, d_model: int, d_ff: int, rank: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.rank = rank
        self.alpha_scale = 1.0 / math.sqrt(float(max(1, rank)))
        # Attention + MLP bottleneck residual adapter (zero-init out -> 0 jump at mount!)
        self.a_in = ColumnParallelLinear(d_model, rank, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.a_out = RowParallelLinear(rank, d_model, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.m_in = ColumnParallelLinear(d_model, rank, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.m_out = RowParallelLinear(rank, d_ff, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.d_in = ColumnParallelLinear(d_ff, rank, bias=False, gather_output=False, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        self.d_out = RowParallelLinear(rank, d_model, bias=False, input_is_parallel=True, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        nn.init.zeros_(self.a_out.weight)
        nn.init.zeros_(self.m_out.weight)
        nn.init.zeros_(self.d_out.weight)

        self.register_buffer("proto_old", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("proto_new", torch.zeros(d_model, dtype=torch.float32))
        self.router_kappa = 6.0

    def set_prototypes(self, p_old: torch.Tensor, p_new: torch.Tensor) -> None:
        self.proto_old.copy_(F.normalize(p_old.float(), dim=0))
        self.proto_new.copy_(F.normalize(p_new.float(), dim=0))

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        if float(self.proto_new.norm().item()) < 1e-6:
            return torch.ones((x.shape[0], x.shape[1], 1), device=x.device, dtype=x.dtype)
        xn = F.normalize(x.float(), dim=-1)
        s_old = torch.matmul(xn, self.proto_old)
        s_new = torch.matmul(xn, self.proto_new)
        return torch.sigmoid(self.router_kappa * (s_new - s_old)).unsqueeze(-1).to(dtype=x.dtype)


def _solve_llama_adapter_ranks(target_add: int, num_layers: int, d_model: int, d_ff: int, tp_size: int = 2) -> List[int]:
    # Per rank r per layer: (d+d) + (d+d_ff) + (d_ff+d) = 4*d + 2*d_ff
    per_r = 4 * d_model + 2 * d_ff
    r_base = max(2, int(round(target_add / (num_layers * per_r) / tp_size)) * tp_size)
    ranks = [r_base] * num_layers
    cur = sum(per_r * r for r in ranks)
    step = tp_size * per_r
    idx = num_layers - 1
    while abs(cur - target_add) > step // 2 and idx >= 0:
        if cur < target_add:
            ranks[idx] += tp_size
            cur += step
        elif ranks[idx] > tp_size:
            ranks[idx] -= tp_size
            cur -= step
        idx -= 1
    return ranks


def mount_llama_adapter_bank(
    model: LlamaBaselineTransformer,
    target_add: int,
    p_old_per_layer: Optional[List[torch.Tensor]] = None,
    p_new_per_layer: Optional[List[torch.Tensor]] = None,
    freeze_base: bool = True,
) -> Tuple[List[LlamaLoRAAdapterBank], int]:
    """Freeze prior weights & attach parameter-matched +10% LoRA/Adapter banks (zero Task-ID oracle!)."""
    L = len(model.blocks)
    ranks = _solve_llama_adapter_ranks(target_add, L, model.cfg.d_model, model.cfg.d_ff, tp_size=max(2, model.tp_size))
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    if not hasattr(model, "_cl_adapters"):
        model._cl_adapters = [[] for _ in range(L)]  # type: ignore[attr-defined]
        model._cl_adapter_modules = nn.ModuleList()  # type: ignore[attr-defined]
        # Wrap each block forward ONCE to inject active adapter banks cleanly
        for l_i, blk in enumerate(model.blocks):
            orig_fwd = blk.forward
            def _make_fwd(idx, base_fn, m_ref):
                def _fwd(x, cos, sin):
                    h = x + blk.attn(blk.norm1(x), cos, sin) if False else base_fn(x, cos, sin)
                    for ad in m_ref._cl_adapters[idx]:
                        g = ad.gate(x)
                        delta = ad.a_out(F.silu(ad.a_in(x))) + ad.d_out(F.silu(ad.d_in(F.silu(ad.m_out(F.silu(ad.m_in(x)))))))
                        h = h + g * ad.alpha_scale * delta
                    return h
                return _fwd
            blk.forward = _make_fwd(l_i, orig_fwd, model)  # type: ignore[method-assign]

    new_ads: List[LlamaLoRAAdapterBank] = []
    for l_i, r in enumerate(ranks):
        ad = LlamaLoRAAdapterBank(
            model.cfg.d_model, model.cfg.d_ff, r,
            tp_size=model.tp_size, tp_rank=model.tp_rank, tp_group=model.tp_group,
        ).to(device=device, dtype=dtype)
        if p_old_per_layer is not None and p_new_per_layer is not None:
            ad.set_prototypes(p_old_per_layer[l_i], p_new_per_layer[l_i])
        model._cl_adapters[l_i].append(ad)  # type: ignore[attr-defined]
        model._cl_adapter_modules.append(ad)  # type: ignore[attr-defined]
        new_ads.append(ad)

    added = sum(count_unique_global_params(ad, model.tp_size) for ad in new_ads)
    return new_ads, added


# ==============================================================================
# 4. Manifold Crosstalk Redline Monitor (Stage 5C)
# ==============================================================================


class ManifoldCrosstalkTracker:
    """Computes r_xtalk = ((K-1)*eps_static + dt*delta_step) / (E_sig/2) vs 0.80 redline."""

    def __init__(self, redline_ratio: float = 0.80):
        self.redline_ratio = float(redline_ratio)
        self.task_protos: Dict[str, torch.Tensor] = {}
        self.task_energies: Dict[str, float] = {}
        self.prev_proto: Optional[torch.Tensor] = None

    @torch.no_grad()
    def measure_representation(
        self, model: nn.Module, is_byte: bool, loader, device: torch.device, n_batches: int = 4
    ) -> Tuple[torch.Tensor, float]:
        was_train = model.training
        model.eval()
        vecs = []
        energies = []
        for _ in range(n_batches):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_byte:
                    b = loader.get_byte_batch(device, batch_size=8)
                    xp, xm, s_in = model.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
                    rope_cs = model._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
                    banks_all = getattr(model, "_cl_banks", None)
                    for l_i, blk in enumerate(model.clusters):
                        bks = banks_all[l_i] if banks_all is not None else None
                        xp, xm = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope_cs)
                    h = model.gather_visible_wave(xp, differentiable=False).float()
                else:
                    b = loader.get_bpe_batch(device, batch_size=8)
                    _, h = model(b["input_ids"], return_hidden=True)
                    h = h.float()
            vecs.append(h.mean(dim=(0, 1)).cpu())
            energies.append(float(h.pow(2).sum(dim=-1).mean().item()))
        if was_train:
            model.train()
        proto = torch.stack(vecs).mean(dim=0)
        return F.normalize(proto, dim=0), float(sum(energies) / max(1, len(energies)))

    def update_and_score(self, task_id: str, proto: torch.Tensor, e_sig: float, steps_taken: int) -> dict:
        eps_vals = []
        for tid, p_old in self.task_protos.items():
            eps_vals.append(abs(float(torch.dot(proto, p_old).item())) * e_sig * 0.25)
        eps_static = float(sum(eps_vals) / max(1, len(eps_vals))) if eps_vals else 0.0
        delta_step = 0.0
        if self.prev_proto is not None:
            drift_cos = float((1.0 - torch.dot(proto, self.prev_proto).item()))
            delta_step = max(0.0, drift_cos) * e_sig / max(1.0, float(steps_taken))
        K = len(self.task_protos) + 1
        num = (K - 1) * eps_static + float(steps_taken) * delta_step
        denom = max(1e-6, 0.5 * e_sig)
        r_xtalk = num / denom
        self.task_protos[task_id] = proto
        self.task_energies[task_id] = e_sig
        self.prev_proto = proto
        return {
            "task_id": task_id,
            "K": K,
            "E_sig": round(e_sig, 4),
            "eps_static": round(eps_static, 4),
            "delta_step_term": round(float(steps_taken) * delta_step, 4),
            "r_xtalk": round(r_xtalk, 4),
            "trigger_growth": bool(r_xtalk >= self.redline_ratio),
        }


# ==============================================================================
# 5. Strictly Layer-Decoupled Arm 2-Base / Arm 2-CL Engine (adjoint_sandwich)
# ==============================================================================


class AscentSandwichCLEngine(AscentSandwichEngine):
    """Arm 2-Base (cl_enabled=False) & Arm 2-CL (cl_enabled=True) strictly decoupled CL engine."""

    def __init__(
        self,
        model: SupernovaModel,
        lr: float = 3e-3,
        codec_lr: Optional[float] = None,
        weight_decay: float = 1e-2,
        eta: float = 0.30,
        alpha_seed: float = 0.15,
        num_segments: int = 4,
        grad_clip: Optional[float] = 1.0,
        use_amp: bool = True,
        tp_group: Optional[dist.ProcessGroup] = None,
        diag_interval: int = 25,
        cl_enabled: bool = False,
        tau_q: float = 0.70,
        eta_min: float = 0.10,
        lambda_cl: float = 15.0,
        gamma_depth: float = 2.0,
        dtheta_max: float = 0.015,
        alpha_bot: float = 0.15,
        top_lambda_scale: float = 0.0,
    ):
        super().__init__(
            model=model, lr=lr, codec_lr=codec_lr, weight_decay=weight_decay,
            eta=eta, alpha_seed=alpha_seed, num_segments=num_segments,
            grad_clip=grad_clip, use_amp=use_amp, tp_group=tp_group,
            diag_interval=diag_interval, mode="adjoint_sandwich",
        )
        self.cl_enabled = bool(cl_enabled)
        self.tau_q = float(tau_q)
        self.eta_min = float(eta_min)
        self.lambda_cl = float(lambda_cl)
        self.gamma_depth = float(gamma_depth)
        self.dtheta_max = float(dtheta_max)
        self.alpha_bot = float(alpha_bot)
        self.top_lambda_scale = float(top_lambda_scale)
        self.base_lr = float(lr)
        self.base_codec_lr = float(codec_lr if codec_lr is not None else lr)

        # CL state (zero extra cross-layer graphs!)
        self.cl_num_tasks = 0
        self.tau_M: float = 0.5
        self.s_M: float = 0.25
        self.omega_cum: Dict[str, torch.Tensor] = {}
        self.anchor_p: Dict[str, torch.Tensor] = {}
        self.codec_omega: Dict[str, torch.Tensor] = {}
        self.codec_anchor: Dict[str, torch.Tensor] = {}
        self.last_eta_mean: float = 1.0
        self.last_damp_events: int = 0
        self.bank_opts: List[torch.optim.Optimizer] = []

    def attach_new_bank_optimizers(self, banks: List[FractalSubNodeBank], lr: float) -> None:
        self.bank_opts = [
            torch.optim.AdamW(bk.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)
            for bk in banks
        ]

    def set_lr(self, lr: float, codec_lr: Optional[float] = None) -> None:
        self.base_lr = float(lr)
        self.base_codec_lr = float(codec_lr if codec_lr is not None else lr)
        super().set_lr(lr, codec_lr=codec_lr)

    def reset_for_new_task(self, lr: float, codec_lr: Optional[float] = None) -> None:
        for opt in self.all_opts:
            reset_optimizer_state(opt)
        for opt in self.bank_opts:
            reset_optimizer_state(opt)
        self.set_lr(lr, codec_lr=codec_lr)

    def _depth_weight(self, l_idx: int) -> float:
        if self.L <= 1:
            return 1.0
        frac = 1.0 - float(l_idx) / float(self.L - 1)
        return 1.0 + self.gamma_depth * (frac ** 2)

    def _apply_angular_velocity_damping(self, l_idx: int, prev_snapshot: Dict[int, torch.Tensor]) -> int:
        if not self.cl_enabled or self.cl_num_tasks == 0 or self.dtheta_max <= 0.0:
            return 0
        if l_idx < self.L // 2:
            return 0
        blk = self.model.clusters[l_idx]
        damps = 0
        with torch.no_grad():
            for name, p in blk.named_parameters():
                if not p.requires_grad:
                    continue
                if any(k in name for k in ("down_proj.weight", "q_shift.thetas", "route_R.M")):
                    key = id(p)
                    if key not in prev_snapshot:
                        continue
                    old = prev_snapshot[key]
                    delta = p.detach().float() - old
                    rms = float(delta.pow(2).mean().sqrt().item())
                    if rms > self.dtheta_max:
                        scale = self.dtheta_max / max(1e-12, rms)
                        p.copy_((old + delta * scale).to(dtype=p.dtype))
                        damps += 1
        return damps

    def _apply_codec_damping(self, prev_p: Dict[int, torch.Tensor]) -> int:
        if not self.cl_enabled or self.cl_num_tasks == 0 or self.dtheta_max <= 0.0:
            return 0
        damps = 0
        with torch.no_grad():
            for p in self.model.codec.P_param.parameters():
                if not p.requires_grad or id(p) not in prev_p:
                    continue
                old = prev_p[id(p)]
                delta = p.detach().float() - old
                rms = float(delta.pow(2).mean().sqrt().item())
                if rms > self.dtheta_max:
                    p.copy_((old + delta * (self.dtheta_max / max(1e-12, rms))).to(dtype=p.dtype))
                    damps += 1
        return damps

    def _add_local_anchor_grad(self, blk: nn.Module, l_idx: int) -> None:
        if not self.cl_enabled or self.cl_num_tasks == 0 or self.lambda_cl <= 0.0:
            return
        # Depth-split Arm 2-CL: upper half uses top_lambda_scale (default 0.0 = spring-free!)
        scale_top = self.top_lambda_scale if l_idx >= self.L // 2 else 1.0
        if scale_top <= 0.0:
            return
        w_d = self._depth_weight(l_idx) * self.lambda_cl * scale_top
        with torch.no_grad():
            for name, p in blk.named_parameters():
                key = f"L{l_idx}.{name}"
                if not p.requires_grad or key not in self.omega_cum:
                    continue
                diff = p.detach().float() - self.anchor_p[key].float()
                g_anc = (w_d * self.omega_cum[key].float() * diff).to(dtype=p.dtype)
                if p.grad is None:
                    p.grad = g_anc
                else:
                    p.grad.add_(g_anc)

    def _add_codec_anchor_grad(self) -> None:
        if not self.cl_enabled or self.cl_num_tasks == 0 or self.lambda_cl <= 0.0:
            return
        # Gentle codec stiffness (exclude logit_scale!) so byte decoding stays crisp on T4
        w_c = 0.15 * self.lambda_cl
        with torch.no_grad():
            for name, p in self.model.codec.named_parameters():
                if not p.requires_grad or "logit_scale" in name or name not in self.codec_omega:
                    continue
                diff = p.detach().float() - self.codec_anchor[name].float()
                g_anc = (w_c * self.codec_omega[name].float() * diff).to(dtype=p.dtype)
                if p.grad is None:
                    p.grad = g_anc
                else:
                    p.grad.add_(g_anc)

    def consolidate_task(
        self,
        loader,
        device: torch.device,
        n_batches: int = 24,
        batch_size: int = 32,
    ) -> dict:
        """Strictly layer-decoupled margin calibration + 1-layer local tangent anchor."""
        if not self.cl_enabled:
            return {"cl_enabled": False}
        model = self.model
        was_train = model.training
        model.eval()
        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        banks_all = getattr(model, "_cl_banks", None)

        margins_all: List[torch.Tensor] = []
        c_acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.codec.named_parameters() if p.requires_grad}
        l_acc: Dict[str, torch.Tensor] = {}
        for l_i, blk in enumerate(model.clusters):
            for n, p in blk.named_parameters():
                if p.requires_grad:
                    l_acc[f"L{l_i}.{n}"] = torch.zeros_like(p, dtype=torch.float32)

        for _ in range(n_batches):
            b = loader.get_byte_batch(device, batch_size=batch_size)
            snaps: List[Tuple[torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                xp, xm, _ = model.encode_to_sectors(b["input_ids"], utf8_s=b["utf8_s_in"])
                rope_cs = model._get_rope_cos_sin(xp.shape[1], device, amp_dtype if self.use_amp else xp.dtype)
                xp, xm = xp.float(), xm.float()
                for l_i, blk in enumerate(model.clusters):
                    snaps.append((xp.detach().clone(), xm.detach().clone()))
                    bks = banks_all[l_i] if banks_all is not None else None
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                        xp_n, xm_n = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope_cs)
                    xp, xm = xp_n.float(), xm_n.float()

            # Codec local importance & resonance margin calibration
            self.codec_opt.zero_grad(set_to_none=True)
            sp_leaf = xp.detach().requires_grad_(True)
            assert sp_leaf.grad_fn is None
            ow = model.gather_visible_wave(sp_leaf, differentiable=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                lg, raw_res = model.codec.decode_logits(ow, utf8_s=b["utf8_s_target"], is_utf8_text=b["is_utf8_text"], apply_utf8_mask=True)
            loss_t = F.cross_entropy(lg.float().reshape(-1, 257), b["targets"].reshape(-1), ignore_index=-100)
            loss_t.backward()
            g_p = sp_leaf.grad.detach().float()
            g_m = torch.zeros_like(g_p)
            if model.tp_size > 1:
                sync_replicated_grads(model.codec, self.tp_group)
            with torch.no_grad():
                t2 = torch.topk(raw_res.detach().float(), k=2, dim=-1).values
                margins_all.append((t2[..., 0] - t2[..., 1]).reshape(-1).cpu())
                for n, p in model.codec.named_parameters():
                    if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all():
                        c_acc[n].add_(p.grad.float().pow(2))
            self.codec_opt.zero_grad(set_to_none=True)

            # Strictly detached 1-layer local VJP anchor accumulation
            step_scale = max(1e-4, self.alpha_seed)
            for l_i in reversed(range(self.L)):
                blk = model.clusters[l_i]
                bks = banks_all[l_i] if banks_all is not None else None
                in_p = snaps[l_i][0].detach().requires_grad_(True)
                in_m = snaps[l_i][1].detach().requires_grad_(True)
                assert in_p.grad_fn is None and in_m.grad_fn is None
                self.layer_opts[l_i].zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                    pp, pm = forward_cluster_with_banks(blk, in_p, in_m, banks=bks, rope_cos_sin=rope_cs)
                    rp = (pp.float() - pp.detach().float()) + step_scale * g_p
                    rm = (pm.float() - pm.detach().float()) + step_scale * g_m
                    ll = 0.5 * (rp.pow(2).sum() + rm.pow(2).sum()) / step_scale
                ll.backward()
                g_p = in_p.grad.detach().float() if in_p.grad is not None else torch.zeros_like(in_p)
                g_m = in_m.grad.detach().float() if in_m.grad is not None else torch.zeros_like(in_m)
                if model.tp_size > 1:
                    sync_replicated_grads(blk, self.tp_group)
                with torch.no_grad():
                    for n, p in blk.named_parameters():
                        key = f"L{l_i}.{n}"
                        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all():
                            l_acc[key].add_(p.grad.float().pow(2))
                self.layer_opts[l_i].zero_grad(set_to_none=True)

        # Normalize margin threshold tau_M & scale s_M via running mean (prevents creeping too high!)
        m_cat = torch.cat(margins_all).float()
        tau_new = float(torch.quantile(m_cat, self.tau_q).item())
        s_new = max(0.05, float(m_cat.std().item()) * 0.5)
        if self.cl_num_tasks == 0:
            self.tau_M = tau_new
            self.s_M = s_new
        else:
            self.tau_M = 0.5 * (self.tau_M + tau_new)
            self.s_M = 0.5 * (self.s_M + s_new)

        # Divide by n_batches FIRST, then normalize codec (P_param only) and EACH cluster l
        # independently to unit mean (clamp max=10.0) so codec/bottom layers don't hog Fisher!
        inv_nb = 1.0 / float(max(1, n_batches))
        for n in c_acc:
            c_acc[n].mul_(inv_nb)
        for k in l_acc:
            l_acc[k].mul_(inv_nb)

        codec_pairs = [(p, c_acc[n]) for n, p in model.codec.named_parameters() if p.requires_grad and "logit_scale" not in n]
        c_mean, _ = _global_param_mean_and_count(codec_pairs, model.tp_size, self.tp_group)
        c_scale = 1.0 / (c_mean + 1e-8)

        with torch.no_grad():
            for n, p in model.codec.named_parameters():
                if not p.requires_grad or "logit_scale" in n:
                    continue
                om = (c_acc[n] * c_scale).clamp(max=10.0)
                if n not in self.codec_omega:
                    self.codec_omega[n] = om.to(dtype=torch.bfloat16)
                    self.codec_anchor[n] = p.detach().to(dtype=torch.bfloat16).clone()
                else:
                    old = self.codec_omega[n].float()
                    tot = old + om
                    anc = (old * self.codec_anchor[n].float() + om * p.detach().float()) / (tot + 1e-8)
                    self.codec_omega[n] = tot.clamp(max=30.0).to(dtype=torch.bfloat16)
                    self.codec_anchor[n] = anc.to(dtype=torch.bfloat16)
            for l_i, blk in enumerate(model.clusters):
                l_pairs = [(p, l_acc[f"L{l_i}.{n}"]) for n, p in blk.named_parameters() if p.requires_grad]
                if not l_pairs:
                    continue
                l_mean, _ = _global_param_mean_and_count(l_pairs, model.tp_size, self.tp_group)
                l_scale = 1.0 / (l_mean + 1e-8)
                for n, p in blk.named_parameters():
                    if not p.requires_grad:
                        continue
                    key = f"L{l_i}.{n}"
                    om = (l_acc[key] * l_scale).clamp(max=10.0)
                    if key not in self.omega_cum:
                        self.omega_cum[key] = om.to(dtype=torch.bfloat16)
                        self.anchor_p[key] = p.detach().to(dtype=torch.bfloat16).clone()
                    else:
                        old = self.omega_cum[key].float()
                        tot = old + om
                        anc = (old * self.anchor_p[key].float() + om * p.detach().float()) / (tot + 1e-8)
                        self.omega_cum[key] = tot.clamp(max=30.0).to(dtype=torch.bfloat16)
                        self.anchor_p[key] = anc.to(dtype=torch.bfloat16)

        self.cl_num_tasks += 1
        if was_train:
            model.train()
        return {"cl_num_tasks": self.cl_num_tasks, "tau_M": round(self.tau_M, 4), "s_M": round(self.s_M, 4)}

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
        self.step_count += 1
        model = self.model
        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        banks_all = getattr(model, "_cl_banks", None)
        use_banks = banks_all is not None and any(len(x) > 0 for x in banks_all)
        compute_diag = (self.step_count == 1 or self.step_count % self.diag_interval == 0)

        # Stage 1: Full forward in no_grad() saving segment/layer snapshots
        snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            xp, xm, _ = model.encode_to_sectors(byte_ids, utf8_s=utf8_s_in)
            rope_cs = model._get_rope_cos_sin(xp.shape[1], xp.device, amp_dtype if self.use_amp else xp.dtype)
            xp, xm = xp.float(), xm.float()
            e_init = (xp.pow(2) - xm.pow(2)).sum(dim=(2, 3))
            if model.tp_size > 1 and dist.is_initialized():
                e_init = tp_all_reduce_sum_nograd(e_init, self.tp_group)
            for l_i, blk in enumerate(model.clusters):
                if use_banks or l_i in self.seg_boundaries:
                    snapshots[l_i] = (xp.detach().clone(), xm.detach().clone())
                bks = banks_all[l_i] if use_banks else None
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                    xp_n, xm_n = forward_cluster_with_banks(blk, xp, xm, banks=bks, rope_cos_sin=rope_cs)
                xp, xm = xp_n.float(), xm_n.float()
            S_p_curr, S_m_curr = xp.detach(), xm.detach()
            e_final = (S_p_curr.pow(2) - S_m_curr.pow(2)).sum(dim=(2, 3))
            if model.tp_size > 1 and dist.is_initialized():
                e_final = tp_all_reduce_sum_nograd(e_final, self.tp_group)
            krein_drift = float((e_final - e_init).abs().mean().item())

        # Stage 2: Top anchor step + zero-cost OOD margin eta_t gating
        prev_codec = {}
        if self.cl_enabled and self.cl_num_tasks > 0 and self.dtheta_max > 0.0:
            prev_codec = {id(p): p.detach().float().clone() for p in model.codec.P_param.parameters() if p.requires_grad}
        self.codec_opt.zero_grad(set_to_none=True)
        S_p_leaf = S_p_curr.detach().requires_grad_(True)
        if verify_cut:
            assert S_p_leaf.grad_fn is None
        ow = model.gather_visible_wave(S_p_leaf, differentiable=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
            lg, raw_res = model.codec.decode_logits(ow, utf8_s=utf8_s_target, is_utf8_text=is_utf8_text, apply_utf8_mask=apply_utf8_mask)
        loss_top = F.cross_entropy(lg.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        top_loss_val = float(loss_top.detach().item())
        if not torch.isfinite(loss_top).item():
            return {"loss": top_loss_val, "nan_detected": True, "autograd_cut_verified": True, "eta_mean": 1.0, "damps": 0, "krein_drift": krein_drift}
        loss_top.backward()
        g_p_curr = S_p_leaf.grad.detach().float()
        g_m_curr = torch.zeros_like(g_p_curr)

        # Apply OOD conjugate resonance margin gate eta_t (only for k >= 2 when CL active)
        eta_mean = 1.0
        if self.cl_enabled and self.cl_num_tasks > 0:
            with torch.no_grad():
                t2 = torch.topk(raw_res.detach().float(), k=2, dim=-1).values
                margin = t2[..., 0] - t2[..., 1]  # (B, T)
                eta_t = self.eta_min + (1.0 - self.eta_min) * torch.sigmoid((self.tau_M - margin) / max(1e-4, self.s_M))
                eta_mean = float(eta_t.mean().item())
                g_p_curr = g_p_curr * eta_t.unsqueeze(-1).unsqueeze(-1)
        self.last_eta_mean = eta_mean

        has_trainable_codec = any(p.requires_grad for p in model.codec.parameters())
        damps_tot = 0
        if has_trainable_codec:
            if model.tp_size > 1:
                sync_replicated_grads(model.codec, self.tp_group)
            self._add_codec_anchor_grad()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_([p for p in model.codec.parameters() if p.requires_grad], self.grad_clip)
            # Post-AdamW OOD margin & depth step scaling (prevents AdamW m/sqrt(v) canceling eta_t!)
            if self.cl_enabled and self.cl_num_tasks > 0:
                eff_c_lr = self.base_codec_lr * eta_mean * max(0.25, self.alpha_bot)
                self.codec_opt.param_groups[0]["lr"] = eff_c_lr
                self.codec_opt.param_groups[1]["lr"] = min(0.25, self.base_lr * 40.0 * eta_mean)
            self.codec_opt.step()
            damps_tot += self._apply_codec_damping(prev_codec)
            self.codec_opt.zero_grad(set_to_none=True)

        # Stage 3: Strictly decoupled 1-layer local VJP backward
        step_scale = max(1e-4, self.alpha_seed)
        cut_ok = True
        nan_detected = False
        rhos: List[float] = []
        for l_i in reversed(range(self.L)):
            blk = model.clusters[l_i]
            bks = banks_all[l_i] if use_banks else None
            with torch.no_grad():
                if l_i in snapshots:
                    S_p_prev, S_m_prev = snapshots.pop(l_i)
                else:
                    S_p_prev, S_m_prev = blk.inverse(S_p_curr, S_m_curr, use_amp_ctrl=self.use_amp, rope_cos_sin=rope_cs)

            in_p = S_p_prev.detach().requires_grad_(True)
            in_m = S_m_prev.detach().requires_grad_(True)
            gp_l = g_p_curr.detach()
            gm_l = g_m_curr.detach()
            if verify_cut:
                assert in_p.grad_fn is None and in_m.grad_fn is None, f"Autograd leaked at layer {l_i}!"
                assert gp_l.grad_fn is None and gm_l.grad_fn is None
            cut_ok = cut_ok and (in_p.grad_fn is None and in_m.grad_fn is None)

            prev_blk = {}
            if self.cl_enabled and self.cl_num_tasks > 0 and self.dtheta_max > 0.0 and l_i >= self.L // 2:
                prev_blk = {
                    id(p): p.detach().float().clone()
                    for n, p in blk.named_parameters()
                    if p.requires_grad and any(k in n for k in ("down_proj.weight", "q_shift.thetas", "route_R.M"))
                }

            self.layer_opts[l_i].zero_grad(set_to_none=True)
            if use_banks and self.bank_opts:
                for bo in self.bank_opts:
                    bo.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                pp, pm = forward_cluster_with_banks(blk, in_p, in_m, banks=bks, rope_cos_sin=rope_cs)
                rp = (pp.float() - pp.detach().float()) + step_scale * gp_l
                rm = (pm.float() - pm.detach().float()) + step_scale * gm_l
                ll = 0.5 * (rp.pow(2).sum() + rm.pow(2).sum()) / step_scale

            if not torch.isfinite(ll).item():
                nan_detected = True
                g_p_prev = torch.zeros_like(in_p, dtype=torch.float32)
                g_m_prev = torch.zeros_like(in_m, dtype=torch.float32)
            else:
                ll.backward()
                g_p_prev = in_p.grad.detach().float() if in_p.grad is not None else torch.zeros_like(in_p)
                g_m_prev = in_m.grad.detach().float() if in_m.grad is not None else torch.zeros_like(in_m)

                blk_tr = [p for p in blk.parameters() if p.requires_grad]
                if blk_tr:
                    if model.tp_size > 1:
                        sync_replicated_grads(blk, self.tp_group)
                    self._add_local_anchor_grad(blk, l_i)
                    if self.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(blk_tr, self.grad_clip)
                    # Post-AdamW OOD margin & depth step scaling (survives AdamW normalization!)
                    if self.cl_enabled and self.cl_num_tasks > 0:
                        d_scale = self.alpha_bot + (1.0 - self.alpha_bot) * (float(l_i) / float(max(1, self.L - 1)))
                        eff_lr = self.base_lr * eta_mean * d_scale
                        for pg in self.layer_opts[l_i].param_groups:
                            pg["lr"] = eff_lr
                    self.layer_opts[l_i].step()
                    damps_tot += self._apply_angular_velocity_damping(l_i, prev_blk)
                    self.layer_opts[l_i].zero_grad(set_to_none=True)

                if use_banks and self.bank_opts and bks:
                    # Step only the newly mounted bank for this layer
                    bk_new = bks[-1]
                    if model.tp_size > 1:
                        sync_replicated_grads(bk_new, self.tp_group)
                    if self.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(bk_new.parameters(), self.grad_clip)
                    self.bank_opts[l_i].step()
                    self.bank_opts[l_i].zero_grad(set_to_none=True)

            S_p_curr, S_m_curr = S_p_prev.detach(), S_m_prev.detach()
            g_p_curr, g_m_curr = g_p_prev.detach(), g_m_prev.detach()

        self.last_damp_events = damps_tot
        return {
            "loss": top_loss_val,
            "bpb": top_loss_val / math.log(2.0),
            "rho_mean": float(sum(rhos) / len(rhos)) if rhos else float("nan"),
            "eta_mean": round(eta_mean, 4),
            "damps": damps_tot,
            "krein_drift": krein_drift,
            "nan_detected": nan_detected,
            "autograd_cut_verified": cut_ok,
        }
