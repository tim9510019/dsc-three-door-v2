"""Dual-GPU Tensor Parallelism (TP=2) primitives for SUPERNOVA experiments.

Supports both tp_size=1 (single GPU) and tp_size=2 (two GPUs via NCCL).
Includes:
  - Autograd-aware collectives (copy, reduce, gather)
  - ColumnParallelLinear & RowParallelLinear (Megatron-style)
  - VocabParallelEmbedding & exact global vocab_parallel_cross_entropy
  - Accurate unique global parameter counting across TP ranks
  - Replicated gradient synchronization
  - Unified TP checkpoint save / load helpers

Designed with a 30-minute NCCL timeout to safely tolerate active thermal
cooldown pauses without collective timeouts.
"""
from __future__ import annotations

import datetime
import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def init_tp(
    requested_tp_size: Optional[int] = None,
    timeout_minutes: int = 30,
) -> Tuple[int, int, int, torch.device, Optional[dist.ProcessGroup]]:
    """Initialize distributed TP process group if launched via torchrun."""
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if requested_tp_size is not None and requested_tp_size == 1 and env_world == 1:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return 0, 1, 1, device, None

    if env_world > 1:
        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(
                backend=backend,
                timeout=datetime.timedelta(minutes=timeout_minutes),
            )
        torch.cuda.set_device(env_local_rank)
        device = torch.device(f"cuda:{env_local_rank}")
        tp_size = env_world if requested_tp_size is None else requested_tp_size
        assert tp_size == env_world, (
            f"Requested tp_size={tp_size} does not match WORLD_SIZE={env_world}"
        )
        return env_rank, tp_size, env_world, device, dist.group.WORLD

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return 0, 1, 1, device, None


def cleanup_tp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def mark_sharded(param: nn.Parameter) -> nn.Parameter:
    """Tag a parameter as partitioned across TP ranks."""
    param._tp_sharded = True  # type: ignore[attr-defined]
    return param


def mark_sum_grad(param: nn.Parameter) -> nn.Parameter:
    """Tag a replicated parameter whose local grads must be SUMMED (not averaged) across TP ranks."""
    param._tp_sum_grad = True  # type: ignore[attr-defined]
    return param


def is_sharded(param: nn.Parameter) -> bool:
    return bool(getattr(param, "_tp_sharded", False))


def count_unique_global_params(model: nn.Module, tp_size: int = 1) -> int:
    """Count unique global trainable parameters across TP ranks.

    Parameters tagged with `_tp_sharded=True` are multiplied by `tp_size`;
    replicated parameters are counted once.
    """
    total = 0
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        if tp_size > 1 and is_sharded(p):
            total += n * tp_size
        else:
            total += n
    return total


def sync_replicated_grads(model: nn.Module, tp_group: Optional[dist.ProcessGroup] = None) -> None:
    """Coalesced sync of replicated parameter gradients across TP ranks (1 all_reduce per bucket)."""
    if not dist.is_initialized():
        return
    world = dist.get_world_size(tp_group)
    if world <= 1:
        return
    buckets: dict = {}  # (is_sum, dtype) -> list[Tensor]
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        if not is_sharded(p):
            key = (bool(getattr(p, "_tp_sum_grad", False)), p.grad.dtype)
            buckets.setdefault(key, []).append(p.grad)
    for (is_sum, _dt), grads in buckets.items():
        if len(grads) == 1:
            dist.all_reduce(grads[0], op=dist.ReduceOp.SUM, group=tp_group)
            if not is_sum:
                grads[0].div_(world)
            continue
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=tp_group)
        if not is_sum:
            flat.div_(world)
        offset = 0
        for g in grads:
            n = g.numel()
            g.copy_(flat[offset:offset + n].view_as(g))
            offset += n


class _CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group: Optional[dist.ProcessGroup]):
        ctx.tp_group = tp_group
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if dist.is_initialized() and dist.get_world_size(ctx.tp_group) > 1:
            g = grad_out.contiguous().clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.tp_group)
            return g, None
        return grad_out, None


class _ReduceFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group: Optional[dist.ProcessGroup]):
        ctx.tp_group = tp_group
        if dist.is_initialized() and dist.get_world_size(tp_group) > 1:
            out = x.contiguous().clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
            return out
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


class _GatherFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, tp_group: Optional[dist.ProcessGroup]):
        ctx.dim = dim
        ctx.tp_group = tp_group
        if not dist.is_initialized() or dist.get_world_size(tp_group) == 1:
            ctx.tp_size = 1
            ctx.tp_rank = 0
            return x
        tp_size = dist.get_world_size(tp_group)
        tp_rank = dist.get_rank(tp_group)
        ctx.tp_size = tp_size
        ctx.tp_rank = tp_rank
        ctx.local_size = x.size(dim)
        chunks = [torch.empty_like(x) for _ in range(tp_size)]
        dist.all_gather(chunks, x.contiguous(), group=tp_group)
        return torch.cat(chunks, dim=dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.tp_size == 1:
            return grad_out, None, None
        start = ctx.tp_rank * ctx.local_size
        return grad_out.narrow(ctx.dim, start, ctx.local_size).contiguous(), None, None


class _AllReduceSumDifferentiable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group: Optional[dist.ProcessGroup]):
        ctx.tp_group = tp_group
        if dist.is_initialized() and dist.get_world_size(tp_group) > 1:
            out = x.contiguous().clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
            return out
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if dist.is_initialized() and dist.get_world_size(ctx.tp_group) > 1:
            g = grad_out.contiguous().clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.tp_group)
            return g, None
        return grad_out, None


def copy_to_tp(x: torch.Tensor, tp_group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    return _CopyToTP.apply(x, tp_group)


def reduce_from_tp(x: torch.Tensor, tp_group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    return _ReduceFromTP.apply(x, tp_group)


class _GatherFromTPReduceScatter(torch.autograd.Function):
    """Exact adjoint pair: forward=all_gather, backward=reduce_scatter (SUM + narrow)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, tp_group: Optional[dist.ProcessGroup]):
        ctx.dim = dim
        ctx.tp_group = tp_group
        if not dist.is_initialized() or dist.get_world_size(tp_group) == 1:
            ctx.tp_size = 1
            ctx.tp_rank = 0
            return x
        tp_size = dist.get_world_size(tp_group)
        tp_rank = dist.get_rank(tp_group)
        ctx.tp_size = tp_size
        ctx.tp_rank = tp_rank
        ctx.local_size = x.size(dim)
        chunks = [torch.empty_like(x) for _ in range(tp_size)]
        dist.all_gather(chunks, x.contiguous(), group=tp_group)
        return torch.cat(chunks, dim=dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.tp_size == 1:
            return grad_out, None, None
        g = grad_out.contiguous().clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        start = ctx.tp_rank * ctx.local_size
        return g.narrow(ctx.dim, start, ctx.local_size).contiguous(), None, None


def gather_from_tp(
    x: torch.Tensor,
    dim: int = -1,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    return _GatherFromTP.apply(x, dim, tp_group)


def gather_from_tp_reduce_scatter(
    x: torch.Tensor,
    dim: int = -1,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    """Exact adjoint all_gather (forward=all_gather, backward=all_reduce SUM + narrow)."""
    return _GatherFromTPReduceScatter.apply(x, dim, tp_group)


def tp_all_reduce_sum(x: torch.Tensor, tp_group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
    """Differentiable all-reduce sum (self-adjoint in forward and backward)."""
    return _AllReduceSumDifferentiable.apply(x, tp_group)


def tp_all_gather_nograd(
    x: torch.Tensor,
    dim: int = -1,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    if not dist.is_initialized() or dist.get_world_size(tp_group) == 1:
        return x
    tp_size = dist.get_world_size(tp_group)
    chunks = [torch.empty_like(x) for _ in range(tp_size)]
    dist.all_gather(chunks, x.contiguous(), group=tp_group)
    return torch.cat(chunks, dim=dim)


def tp_all_reduce_sum_nograd(
    x: torch.Tensor,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    if not dist.is_initialized() or dist.get_world_size(tp_group) == 1:
        return x
    out = x.contiguous().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
    return out


class ColumnParallelLinear(nn.Module):
    """Linear layer sharded along output features (Megatron-style)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gather_output: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        assert out_features % tp_size == 0, f"{out_features} not divisible by tp_size={tp_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.out_local = out_features // tp_size
        self.gather_output = gather_output
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        w = nn.Parameter(torch.empty(self.out_local, in_features))
        if tp_size > 1:
            mark_sharded(w)
        self.weight = w
        if bias:
            b = nn.Parameter(torch.zeros(self.out_local))
            if tp_size > 1:
                mark_sharded(b)
            self.bias = b
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            x = copy_to_tp(x, self.tp_group)
        out = F.linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = gather_from_tp(out, dim=-1, tp_group=self.tp_group)
        return out


class RowParallelLinear(nn.Module):
    """Linear layer sharded along input features with all-reduce output."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        input_is_parallel: bool = True,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        assert in_features % tp_size == 0, f"{in_features} not divisible by tp_size={tp_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.in_local = in_features // tp_size
        self.input_is_parallel = input_is_parallel
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group

        w = nn.Parameter(torch.empty(out_features, self.in_local))
        if tp_size > 1:
            mark_sharded(w)
        self.weight = w
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not self.input_is_parallel:
            start = self.tp_rank * self.in_local
            x = x.narrow(-1, start, self.in_local)
        out = F.linear(x, self.weight)
        if self.tp_size > 1:
            out = reduce_from_tp(out, self.tp_group)
        if self.bias is not None:
            out = out + self.bias
        return out


class VocabParallelEmbedding(nn.Module):
    """Embedding sharded along vocabulary dimension (weight-tying compatible)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Optional[dist.ProcessGroup] = None,
    ):
        super().__init__()
        assert num_embeddings % tp_size == 0, (
            f"num_embeddings={num_embeddings} not divisible by tp_size={tp_size}"
        )
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.tp_group = tp_group
        self.local_vocab = num_embeddings // tp_size
        self.vocab_start = tp_rank * self.local_vocab
        self.vocab_end = self.vocab_start + self.local_vocab

        w = nn.Parameter(torch.empty(self.local_vocab, embedding_dim))
        if tp_size > 1:
            mark_sharded(w)
        self.weight = w
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return F.embedding(input_ids, self.weight)
        mask = (input_ids < self.vocab_start) | (input_ids >= self.vocab_end)
        local_ids = (input_ids - self.vocab_start).clamp(0, self.local_vocab - 1)
        out = F.embedding(local_ids, self.weight)
        out = out.masked_fill(mask.unsqueeze(-1), 0.0)
        return reduce_from_tp(out, self.tp_group)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Weight-tied projection returning local vocab shard logits."""
        if self.tp_size > 1:
            hidden = copy_to_tp(hidden, self.tp_group)
        return F.linear(hidden, self.weight)


class _VocabParallelCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        ignore_index: int,
        tp_group: Optional[dist.ProcessGroup],
        tp_size: int = 1,
    ):
        # Compute in FP32 for numerical stability
        logits_f = local_logits.float()
        use_dist = (tp_size > 1) and dist.is_initialized() and dist.get_world_size(tp_group) > 1
        if use_dist:
            logits_max = logits_f.max(dim=-1, keepdim=True).values
            dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=tp_group)
        else:
            logits_max = logits_f.max(dim=-1, keepdim=True).values

        shifted = logits_f - logits_max
        exp_logits = torch.exp(shifted)
        sum_exp = exp_logits.sum(dim=-1, keepdim=True)
        if use_dist:
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)

        valid_mask = targets != ignore_index
        in_shard = valid_mask & (targets >= vocab_start) & (targets < vocab_end)
        local_targets = (targets - vocab_start).clamp(0, local_logits.size(-1) - 1)

        pred_logit = torch.gather(shifted, dim=-1, index=local_targets.unsqueeze(-1)).squeeze(-1)
        pred_logit = torch.where(in_shard, pred_logit, torch.zeros_like(pred_logit))
        if use_dist:
            dist.all_reduce(pred_logit, op=dist.ReduceOp.SUM, group=tp_group)

        log_sum_exp = torch.log(sum_exp.squeeze(-1).clamp_min(1e-30))
        loss_per_tok = (log_sum_exp - pred_logit) * valid_mask.float()

        softmax = exp_logits / sum_exp.clamp_min(1e-30)
        ctx.save_for_backward(softmax, local_targets, in_shard, valid_mask)
        ctx.orig_dtype = local_logits.dtype
        return loss_per_tok

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        softmax, local_targets, in_shard, valid_mask = ctx.saved_tensors
        grad = softmax
        # Subtract 1 at true target index for the owning shard
        one_hot = torch.zeros_like(grad)
        one_hot.scatter_(-1, local_targets.unsqueeze(-1), in_shard.unsqueeze(-1).float())
        grad = (grad - one_hot) * (grad_out * valid_mask.float()).unsqueeze(-1)
        return grad.to(ctx.orig_dtype), None, None, None, None, None, None


def vocab_parallel_cross_entropy(
    local_logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_start: int = 0,
    vocab_end: Optional[int] = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    tp_group: Optional[dist.ProcessGroup] = None,
    tp_size: int = 1,
) -> torch.Tensor:
    """Exact cross-entropy across vocab-sharded logits without gathering full logits."""
    if vocab_end is None:
        vocab_end = vocab_start + local_logits.size(-1)
    loss_per_tok = _VocabParallelCrossEntropyFn.apply(
        local_logits, targets, vocab_start, vocab_end, ignore_index, tp_group, tp_size
    )
    if reduction == "none":
        return loss_per_tok
    if reduction == "sum":
        return loss_per_tok.sum()
    denom = (targets != ignore_index).float().sum().clamp_min(1.0)
    return loss_per_tok.sum() / denom


def compute_tp_grad_norm(model: nn.Module, tp_group: Optional[dist.ProcessGroup] = None) -> float:
    """Compute exact global L2 gradient norm across TP ranks."""
    sharded_sq = 0.0
    replicated_sq = 0.0
    seen = set()
    for p in model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        g_sq = float(p.grad.detach().float().pow(2).sum().item())
        if is_sharded(p):
            sharded_sq += g_sq
        else:
            replicated_sq += g_sq
    if dist.is_initialized() and dist.get_world_size(tp_group) > 1:
        t = torch.tensor([sharded_sq], dtype=torch.float64, device=next(model.parameters()).device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=tp_group)
        sharded_sq = float(t.item())
    return (sharded_sq + replicated_sq) ** 0.5


def save_tp_checkpoint(
    path: str,
    model: nn.Module,
    meta: dict,
    tp_rank: int = 0,
    tp_size: int = 1,
    optimizer_state: Optional[dict] = None,
) -> None:
    """Save rank-aware checkpoint so both TP=2 and single-GPU eval can load cleanly."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tp_size == 1:
        ckpt = {
            "meta": meta,
            "tp_size": 1,
            "tp_rank": 0,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        if optimizer_state is not None:
            ckpt["optimizer"] = optimizer_state
        torch.save(ckpt, path)
    else:
        rank_path = path.replace(".pt", f".rank{tp_rank}.pt")
        ckpt = {
            "meta": meta,
            "tp_size": tp_size,
            "tp_rank": tp_rank,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        if optimizer_state is not None:
            ckpt["optimizer"] = optimizer_state
        torch.save(ckpt, rank_path)


def load_tp_checkpoint(
    path: str,
    model: nn.Module,
    tp_rank: int = 0,
    tp_size: int = 1,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load checkpoint saved with matching tp_size."""
    target = path if tp_size == 1 else path.replace(".pt", f".rank{tp_rank}.pt")
    if not os.path.exists(target) and tp_size == 1:
        # Attempt to merge rank0/rank1 checkpoints automatically
        r0 = path.replace(".pt", ".rank0.pt")
        r1 = path.replace(".pt", ".rank1.pt")
        if os.path.exists(r0) and os.path.exists(r1):
            merged = merge_tp2_checkpoints(r0, r1)
            model.load_state_dict(merged["state_dict"], strict=True)
            return merged["meta"]
    ckpt = torch.load(target, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return ckpt.get("meta", {})


def merge_tp2_checkpoints(rank0_path: str, rank1_path: str) -> dict:
    """Merge two TP=2 rank checkpoints into a single unified tp_size=1 state_dict."""
    c0 = torch.load(rank0_path, map_location="cpu", weights_only=False)
    c1 = torch.load(rank1_path, map_location="cpu", weights_only=False)
    sd0, sd1 = c0["state_dict"], c1["state_dict"]
    merged = {}
    for k in sd0:
        v0, v1 = sd0[k], sd1[k]
        if v0.shape != v1.shape:
            merged[k] = v0
            continue
        # Detect sharded params by key convention used in Arm 0 and Arm 1/2
        if k == "tok_emb.weight" or any(tag in k for tag in (".q_proj.weight", ".k_proj.weight",
                                     ".v_proj.weight", ".gate_proj.weight", ".up_proj.weight")):
            merged[k] = torch.cat([v0, v1], dim=0)
        elif any(tag in k for tag in (".o_proj.weight", ".down_proj.weight")):
            merged[k] = torch.cat([v0, v1], dim=1)
        elif any(tag in k for tag in (".ctrl_minus.", ".ctrl_plus.")):
            # Node-sharded controllers: dim 0 is local nodes for per-node params
            if "log_temp" in k or "decay_logit" in k or "dw_conv" in k or "q_shift.thetas" in k:
                merged[k] = torch.cat([v0, v1], dim=0)
            elif "mlp_w1" in k or "mlp_w2" in k or "mlp_w3" in k or "mlp_b" in k or "mlp_out" in k:
                merged[k] = torch.cat([v0, v1], dim=0)
            else:
                merged[k] = v0
        else:
            merged[k] = v0
    meta = dict(c0.get("meta", {}))
    meta["merged_from_tp2"] = True
    return {"meta": meta, "state_dict": merged}
