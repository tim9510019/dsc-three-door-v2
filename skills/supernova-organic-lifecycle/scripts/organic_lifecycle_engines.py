"""Phase 8 Organic Dynamic-Capacity Lifecycle Engines (30M -> 75M, <= +-0.10% parity).

Four native closed-loop mechanisms:
  1. Immutable Base Codec (P_param = I, zero coordinate drift)
  2. TriStateLifecycleRouter (KNOWN / GROW / REFUSE_NOISE, < 64 KB/node fingerprints)
  3. SleepOrthogonalMerge (so(H) Cayley generator merge + replay-free self-distillation, 75M -> <= 60M)
  4. TieredColdHotOffloadManager (top-K_hot=2 in GPU HBM, cold nodes pinned in Host DDR5 BF16, < 2ms wake)

Six strictly budget-locked arms:
  - arm0_ewc            : fixed 50.00M Llama + EWC
  - arm0_overprov       : fixed 100.00M Llama (over-provisioned baseline)
  - arm0_adapter_oracle : 50.00M -> 75.00M Llama + Task-ID adapters (ceiling)
  - arm0_adapter_blind  : 50.00M -> 75.00M Llama + external Entropy/Prototype router
  - arm1_ood_lifecycle  : 30.00M -> 75.00M SUPERNOVA lifecycle + Global BPTT
  - arm2_ood_lifecycle  : 30.00M -> 75.00M SUPERNOVA lifecycle + Phase 6 Super-Batch Ascent
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _P7):
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_routing_engines import (
    ConjugatePhaseExtractor,
    ConjugatePhaseFingerprint,
    DESC_DIM,
    FractalStructuralBranch,
    LlamaAdaptiveAdapterModel,
    LlamaTaskAdapterBank,
    SUBSPACE_RANK,
    SuperBatchOODAscentTrainer,
    TaskFreePhaseRouter,
    _solve_branch_ffn_hidden,
    count_total_budget_params,
    freeze_base_codec_identity,
)
from phase7_task_streams import compute_utf8_states_from_ids, infer_utf8_validity_flag
from supernova_models import (
    LlamaBaselineTransformer,
    LlamaConfig,
    SupernovaConfig,
    SupernovaModel,
    _solve_supernova_ffn_hidden,
    get_parity_configs,
    phi_max_for_depth,
)


def _solve_llama_d_ff(target_params: int, d_model: int = 768, n_heads: int = 12, n_layers: int = 10, vocab_size: int = 32000) -> int:
    lo, hi = 256, 8192
    best_f, best_d = lo, 10**18
    while lo <= hi:
        mid = ((lo + hi) // 2)
        mid = max(64, (mid // 8) * 8)
        m = LlamaBaselineTransformer(LlamaConfig("probe", vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=mid))
        n = sum(p.numel() for p in m.parameters())
        d = abs(n - target_params)
        if d < best_d:
            best_d = d; best_f = mid
        if n < target_params:
            lo = mid + 8
        elif n > target_params:
            hi = mid - 8
        else:
            return mid
    return best_f


def build_llama_overprov_100m(target_params: int = 100_000_000) -> LlamaBaselineTransformer:
    d_ff = _solve_llama_d_ff(target_params, d_model=768, n_heads=12, n_layers=10, vocab_size=32000)
    return LlamaBaselineTransformer(LlamaConfig("arm0_overprov_100m", vocab_size=32000, d_model=768, n_heads=12, n_layers=10, d_ff=d_ff))


# ==============================================================================
# 1. Tri-State Anti-Explosion Router (KNOWN / GROW / REFUSE_NOISE)
# ==============================================================================


class TriStateLifecycleRouter(TaskFreePhaseRouter):
    """Extends Phase 7 TaskFreePhaseRouter with explicit KNOWN/GROW/REFUSE_NOISE
    tri-state gating, < 64 KB/node fingerprints, and multi-window composite resonance.
    """

    def __init__(
        self,
        max_nodes: int = 8,
        tau_known: float = 0.35,
        tau_ood: float = 0.30,
        tau_struct: float = 0.20,
        hyst_window: int = 3,
        temp_soft: float = 0.25,
    ):
        super().__init__(
            max_nodes=max_nodes, tau_ood=tau_ood, tau_coh=tau_struct,
            hyst_window=hyst_window, temp_soft=temp_soft,
        )
        self.tau_known = float(tau_known)
        self.tau_struct = float(tau_struct)
        self.merged_union_fps: Dict[int, List[ConjugatePhaseFingerprint]] = {}

    def fingerprint_bytes_per_node(self) -> int:
        if len(self.fingerprints) == 0:
            fp = ConjugatePhaseFingerprint()
            return sum(b.numel() * b.element_size() for b in fp.buffers())
        return sum(b.numel() * b.element_size() for b in self.fingerprints[0].buffers())

    @torch.no_grad()
    def decide_tristate(self, byte_ids: torch.Tensor, update_hysteresis: bool = True) -> dict:
        """Returns state in {'KNOWN', 'GROW', 'OOD_PENDING', 'REFUSE_NOISE'}."""
        margins, s_struct = self.score_all_nodes(byte_ids)
        s_val = float(s_struct.mean().item())
        if len(self.fingerprints) == 0:
            return {"state": "GROW", "selected_node": 0, "max_margin": 0.0, "s_struct": s_val, "margins": margins}
        m_mean = margins.mean(dim=0)
        best_val, best_idx = m_mean.max(dim=0)
        best_m = float(best_val.item())
        best_k = int(best_idx.item())

        if s_val < self.tau_struct:
            if update_hysteresis:
                self.hyst_count = 0
            return {"state": "REFUSE_NOISE", "selected_node": -1, "max_margin": best_m, "s_struct": s_val, "margins": margins}
        if best_m >= self.tau_known:
            if update_hysteresis:
                self.hyst_count = 0
            return {"state": "KNOWN", "selected_node": best_k, "max_margin": best_m, "s_struct": s_val, "margins": margins}
        if best_m < self.tau_ood:
            if update_hysteresis:
                self.hyst_count += 1
                if self.hyst_count >= self.hyst_window and len(self.fingerprints) < self.max_nodes:
                    self.hyst_count = 0
                    return {"state": "GROW", "selected_node": len(self.fingerprints), "max_margin": best_m, "s_struct": s_val, "margins": margins}
            return {"state": "OOD_PENDING", "selected_node": best_k, "max_margin": best_m, "s_struct": s_val, "margins": margins}
        if update_hysteresis:
            self.hyst_count = 0
        return {"state": "KNOWN", "selected_node": best_k, "max_margin": best_m, "s_struct": s_val, "margins": margins}

    @torch.no_grad()
    def get_composite_soft_weights(self, byte_ids: torch.Tensor, active_k: int, sub_win: int = 96) -> torch.Tensor:
        """Multi-sub-window conjugate phase resonance (lights up N1+N2+N4 simultaneously on T9!)."""
        if active_k <= 0:
            return torch.zeros((byte_ids.shape[0], 0), device=byte_ids.device)
        B, T = byte_ids.shape
        if T < 2 * sub_win:
            return self.get_soft_prior_weights(byte_ids, active_k=active_k, tau_res=0.03)
        acc = torch.zeros((B, active_k), device=byte_ids.device)
        n_w = 0
        for s0 in range(0, T - sub_win + 1, sub_win // 2):
            m_s, _ = self.score_all_nodes(byte_ids[:, s0 : s0 + sub_win])
            acc += m_s[:, :active_k]
            n_w += 1
        mp = acc / float(max(1, n_w))
        gated = torch.where(mp >= 0.025, mp, torch.zeros_like(mp))
        denom = gated.sum(dim=-1, keepdim=True)
        return torch.where(denom > 0.0, gated / denom.clamp_min(1e-6), torch.zeros_like(gated))

    def compute_pairwise_subspace_overlap(self) -> np.ndarray:
        """Exact pairwise Grassmannian/principal-angle overlap cos(U_i, U_j) in [0, 1]."""
        K = len(self.fingerprints)
        ov = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            Vi = self.fingerprints[i].V[0].float()  # (D, R)
            for j in range(i, K):
                Vj = self.fingerprints[j].V[0].float()
                val = float((Vi.t() @ Vj).pow(2).sum().sqrt().item() / math.sqrt(float(Vi.shape[1])))
                ov[i, j] = ov[j, i] = min(1.0, val)
        return ov

    @torch.no_grad()
    def merge_fingerprints_pair(self, i: int, j: int, keep_idx: int) -> None:
        """Merge fingerprint j into keep_idx=i as an exact M_sub=2 union prototype."""
        fp_i = self.fingerprints[i]
        fp_j = self.fingerprints[j]
        # Keep cluster 0 of i and cluster 0 of j -> union preserves BOTH task signatures!
        fp_i.mu[1].copy_(fp_j.mu[0])
        fp_i.V[1].copy_(fp_j.V[0])
        fp_i.reg_eigs[1].copy_(fp_j.reg_eigs[0])
        fp_i.sigma_perp[1].copy_(fp_j.sigma_perp[0])
        fp_i.d_med[1].copy_(fp_j.d_med[0])
        fp_i.d_scale[1].copy_(fp_j.d_scale[0])
        del self.fingerprints[j]
        self._invalidate_cache()


# ==============================================================================
# 2. Tiered Cold/Hot Host DDR5 Offload Manager (< 2.0 ms Wake Latency)
# ==============================================================================


class TieredColdHotOffloadManager:
    """Keeps top-K_hot=2 active nodes in GPU HBM; cold nodes reside in ONE contiguous
    pinned Host DDR5 (BF16) slab per branch for single-DMA < 2.0 ms PCIe wake latency.
    """

    def __init__(self, max_hot_branches: int = 2, device: torch.device = torch.device("cuda:0")):
        self.max_hot_branches = int(max_hot_branches)
        self.device = device
        self.hot_lru: OrderedDict[int, bool] = OrderedDict()  # branch_idx -> True
        # branch_idx -> {"slab": pinned BF16 1D CPU tensor, "meta": [(name, shape, offset, numel), ...]}
        self.cold_cpu_blobs: Dict[int, dict] = {}
        self.wake_latencies_ms: List[float] = []

    def offload_branch_to_ddr5(self, branch_idx: int, branch_module: nn.Module) -> float:
        """Pack branch parameters into ONE contiguous pinned Host DDR5 BF16 slab."""
        t0 = time.perf_counter()
        meta = []
        total_elems = 0
        named_ps = list(branch_module.named_parameters())
        for name, p in named_ps:
            n = int(p.numel())
            meta.append((name, tuple(p.shape), total_elems, n))
            total_elems += n
        slab = torch.empty((total_elems,), dtype=torch.bfloat16, device="cpu")
        if self.device.type == "cuda":
            try:
                slab = slab.pin_memory()
            except Exception:
                pass
        with torch.no_grad():
            offset = 0
            for _name, p in named_ps:
                n = int(p.numel())
                slab[offset : offset + n].copy_(p.detach().reshape(-1).to(dtype=torch.bfloat16), non_blocking=False)
                # Shrink GPU parameter tensor to 1-element stub (frees HBM!)
                p.data = torch.empty((1,), device=self.device, dtype=p.dtype)
                offset += n
        self.cold_cpu_blobs[branch_idx] = {"slab": slab, "meta": meta}
        self.hot_lru.pop(branch_idx, None)
        return (time.perf_counter() - t0) * 1000.0

    def wake_branch_to_gpu(self, branch_idx: int, branch_module: nn.Module, all_branches: nn.ModuleList) -> float:
        """Wake cold branch via ONE coalesced H2D DMA copy + GPU-side slice/cast (< 2 ms)."""
        if branch_idx in self.hot_lru:
            self.hot_lru.move_to_end(branch_idx)
            return 0.0
        while len(self.hot_lru) >= self.max_hot_branches:
            evict_idx, _ = self.hot_lru.popitem(last=False)
            if evict_idx < len(all_branches):
                self.offload_branch_to_ddr5(evict_idx, all_branches[evict_idx])

        entry = self.cold_cpu_blobs.pop(branch_idx, None)
        if entry is None:
            self.hot_lru[branch_idx] = True
            return 0.0
        slab = entry["slab"]
        meta = entry["meta"]
        param_map = dict(branch_module.named_parameters())

        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
        e0.record()
        with torch.no_grad():
            gpu_bf16 = slab.to(device=self.device, non_blocking=True)
            gpu_f32 = gpu_bf16.float()
            for name, shape, offset, numel in meta:
                param_map[name].data = gpu_f32[offset : offset + numel].view(shape)
        e1.record()
        torch.cuda.synchronize()
        ms = float(e0.elapsed_time(e1))
        self.wake_latencies_ms.append(ms)
        self.hot_lru[branch_idx] = True
        return ms

    def get_stats(self) -> dict:
        if not self.wake_latencies_ms:
            return {"n_wakes": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        arr = np.asarray(self.wake_latencies_ms, dtype=np.float64)
        return {
            "n_wakes": len(arr),
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "max_ms": round(float(np.max(arr)), 4),
        }


# ==============================================================================
# 3. OrganicLifecycleSupernova (30.00M Seed -> 75.00M Cap)
# ==============================================================================


class OrganicLifecycleSupernova(nn.Module):
    """30.00M seed + up to 7 Krein zero-jump branches (~6.42M each) -> 75.00M cap."""

    def __init__(
        self,
        seed_scale: str = "30m",
        cap_params: int = 75_000_000,
        max_nodes: int = 8,
        tau_known: float = 0.35,
        tau_ood: float = 0.30,
        tau_struct: float = 0.20,
        hyst_window: int = 3,
        soft_resonance_enabled: bool = True,
        use_triton: bool = True,
    ):
        super().__init__()
        self.seed_scale = seed_scale
        self.cap_params = int(cap_params)
        self.max_nodes = int(max_nodes)
        self.soft_resonance_enabled = bool(soft_resonance_enabled)
        self.use_triton = use_triton

        if seed_scale == "10m":
            base_target = 10_000_000
            num_nodes, node_dim, num_layers, mirror_every = 8, 32, 12, 3
        else:
            base_target = 30_000_000
            num_nodes, node_dim, num_layers, mirror_every = 8, 64, 12, 3

        ffn_seed = _solve_supernova_ffn_hidden(base_target, num_nodes, node_dim, num_layers, mirror_every, use_triton)
        self.sn_cfg = SupernovaConfig(
            name=f"supernova_{seed_scale}_seed",
            num_nodes=num_nodes, node_dim=node_dim, num_layers=num_layers,
            ffn_hidden=ffn_seed, mirror_every=mirror_every,
            phi_max=phi_max_for_depth(num_layers, 0.96), use_triton=use_triton,
        )
        self.base = SupernovaModel(self.sn_cfg)
        freeze_base_codec_identity(self.base, "frozen")

        self.base_total = sum(p.numel() for p in self.base.parameters())
        n_spawn_slots = max(1, max_nodes - 1)
        self.target_branch_params = int((cap_params - self.base_total) / n_spawn_slots) - 6572
        self.branch_ffn_hidden = _solve_branch_ffn_hidden(
            self.target_branch_params, num_nodes, node_dim, num_layers, mirror_every, use_triton
        )
        probe = FractalStructuralBranch(num_nodes, node_dim, num_layers, self.branch_ffn_hidden, num_prior_nodes=3, mirror_every=mirror_every, use_triton=use_triton)
        while self.branch_ffn_hidden > 4 and (self.base_total + n_spawn_slots * (sum(p.numel() for p in probe.parameters()) + 6569)) > cap_params:
            self.branch_ffn_hidden -= 1
            probe = FractalStructuralBranch(num_nodes, node_dim, num_layers, self.branch_ffn_hidden, num_prior_nodes=3, mirror_every=mirror_every, use_triton=use_triton)
        self.actual_branch_budget = sum(p.numel() for p in probe.parameters()) + 6569
        del probe

        self.router = TriStateLifecycleRouter(
            max_nodes=max_nodes, tau_known=tau_known, tau_ood=tau_ood,
            tau_struct=tau_struct, hyst_window=hyst_window,
        )
        self.branches = nn.ModuleList()
        self.last_spawn_krein_jump_fp32 = 0.0

    @property
    def num_nodes_mounted(self) -> int:
        return 1 + len(self.branches)

    def freeze_all_nodes(self) -> None:
        for p in self.base.parameters():
            p.requires_grad_(False)
        for br in self.branches:
            for p in br.parameters():
                p.requires_grad_(False)

    def get_node_logit_scale(self, node_idx: int) -> torch.Tensor:
        return self.base.codec.logit_scale if node_idx == 0 else self.branches[node_idx - 1].logit_scale

    def _get_prior_ctrls_for_layer(self, active_k: int, l_idx: int) -> Tuple[List[nn.Module], List[nn.Module]]:
        cm, cp = [], []
        for j in range(active_k):
            blk_j = self.base.clusters[l_idx] if j == 0 else self.branches[j - 1].clusters[l_idx]
            cm.append(blk_j.ctrl_minus); cp.append(blk_j.ctrl_plus)
        return cm, cp

    def spawn_branch(self, device: torch.device, probe_bytes: Optional[torch.Tensor] = None) -> int:
        self.freeze_all_nodes()
        prior_k = self.num_nodes_mounted
        br = FractalStructuralBranch(
            num_nodes=self.sn_cfg.num_nodes, node_dim=self.sn_cfg.node_dim,
            num_layers=self.sn_cfg.num_layers, ffn_hidden=self.branch_ffn_hidden,
            num_prior_nodes=prior_k, mirror_every=self.sn_cfg.mirror_every,
            init_temp=self.sn_cfg.init_temp, theta_max=self.sn_cfg.theta_max,
            use_triton=self.use_triton,
        ).to(device)
        if probe_bytes is not None:
            with torch.no_grad():
                xp, xm, _ = self.base.encode_to_sectors(probe_bytes)
                e0 = xp.double().pow(2).sum((2, 3)) - xm.double().pow(2).sum((2, 3))
                rope = self.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
                yp, ym = xp, xm
                for blk in br.clusters:
                    yp, ym = blk(yp, ym, soft_enabled=False, rope_cos_sin=rope)
                e1 = yp.double().pow(2).sum((2, 3)) - ym.double().pow(2).sum((2, 3))
                self.last_spawn_krein_jump_fp32 = float((e1 - e0).abs().max().item())
        self.branches.append(br)
        return prior_k

    def forward_node_logits(
        self,
        node_idx: int,
        byte_ids: torch.Tensor,
        utf8_s_in: Optional[torch.Tensor] = None,
        utf8_s_target: Optional[torch.Tensor] = None,
        is_utf8_text: Optional[torch.Tensor] = None,
        apply_utf8_mask: bool = True,
        soft_enabled: Optional[bool] = None,
        return_raw_res: bool = False,
        use_composite_resonance: bool = False,
    ):
        use_soft = self.soft_resonance_enabled if soft_enabled is None else bool(soft_enabled)
        fl = infer_utf8_validity_flag(byte_ids) if is_utf8_text is None else is_utf8_text
        s_in = compute_utf8_states_from_ids(byte_ids, fl) if utf8_s_in is None else utf8_s_in
        s_tgt = s_in if utf8_s_target is None else utf8_s_target

        xp, xm, _ = self.base.encode_to_sectors(byte_ids, utf8_s=s_in)
        rope = self.base._get_rope_cos_sin(xp.shape[1], byte_ids.device, xp.dtype)

        if node_idx == 0:
            for blk in self.base.clusters:
                xp, xm = blk(xp, xm, rope_cos_sin=rope)
        else:
            br = self.branches[node_idx - 1]
            soft_w = None
            if use_soft and len(self.router.fingerprints) >= node_idx:
                if use_composite_resonance:
                    soft_w = self.router.get_composite_soft_weights(byte_ids, active_k=node_idx)
                else:
                    soft_w = self.router.get_soft_prior_weights(byte_ids, active_k=node_idx, tau_res=0.03)
            for l_i, blk in enumerate(br.clusters):
                cm, cp = self._get_prior_ctrls_for_layer(node_idx, l_i) if (use_soft and soft_w is not None) else (None, None)
                xp, xm = blk(xp, xm, prior_ctrls_m=cm, prior_ctrls_p=cp, soft_weights=soft_w, soft_enabled=use_soft, rope_cos_sin=rope)

        ow = self.base.gather_visible_wave(xp, differentiable=True)
        rr = self.base.codec.decode_raw_resonance(ow, s_tgt)
        logits = rr * self.get_node_logit_scale(node_idx).clamp(min=0.5, max=30.0)
        if apply_utf8_mask:
            mask = self.base.codec.get_utf8_valid_mask(s_tgt)
            bin_m = torch.ones_like(mask); bin_m[:, :, 256] = False
            eff = torch.where(fl.view(byte_ids.shape[0], 1, 1).bool(), mask, bin_m)
            logits = logits.masked_fill(~eff, -1e4)
        return (logits, rr) if return_raw_res else logits

    @torch.no_grad()
    def forward_task_free(self, byte_ids: torch.Tensor, utf8_s_in=None, utf8_s_target=None, return_raw_res: bool = False, soft_enabled: Optional[bool] = None):
        B, T = byte_ids.shape
        pk, max_m, is_ref = self.router.route_segments(byte_ids)
        fl = infer_utf8_validity_flag(byte_ids)
        s_in = compute_utf8_states_from_ids(byte_ids, fl) if utf8_s_in is None else utf8_s_in
        s_tgt = s_in if utf8_s_target is None else utf8_s_target
        lg_out = torch.zeros((B, T, 257), device=byte_ids.device, dtype=torch.float32)
        rr_out = torch.zeros((B, T, 257), device=byte_ids.device, dtype=torch.float32) if return_raw_res else None
        for k in pk.unique().tolist():
            idx = (pk == k).nonzero(as_tuple=True)[0]
            kk = min(int(k), self.num_nodes_mounted - 1)
            res = self.forward_node_logits(kk, byte_ids[idx], utf8_s_in=s_in[idx], utf8_s_target=s_tgt[idx], is_utf8_text=fl[idx], soft_enabled=soft_enabled, return_raw_res=return_raw_res)
            if return_raw_res:
                lg_out[idx] = res[0].float(); rr_out[idx] = res[1].float()
            else:
                lg_out[idx] = res.float()
        return (lg_out, rr_out, pk, max_m, is_ref) if return_raw_res else (lg_out, pk, max_m, is_ref)

    def get_total_budget(self) -> dict:
        return count_total_budget_params(self)


# ==============================================================================
# 4. Sleep Orthogonal Subspace Merge (75M -> <= 60M, Exact Krein Conservation)
# ==============================================================================


@torch.no_grad()
def generate_teacher_dream_batches(
    model: OrganicLifecycleSupernova,
    teacher_branch: nn.Module,
    teacher_scale: torch.Tensor,
    seed_prefixes: List[bytes],
    is_utf8: bool,
    device: torch.device,
    n_batches: int = 4,
    batch_size: int = 8,
    seq_len: int = 128,
    temperature: float = 0.85,
) -> List[torch.Tensor]:
    """Replay-free autoregressive dream synthesis from a frozen teacher branch.

    Seeds each sequence with a short 8-byte valid domain prefix and rolls out
    autoregressively under the frozen teacher itself (zero stored task replay!).
    """
    was_t = teacher_branch.training
    teacher_branch.eval()
    batches: List[torch.Tensor] = []
    p_len = 8
    rng = np.random.default_rng(7711)
    for _ in range(n_batches):
        seqs = []
        for b in range(batch_size):
            pref = seed_prefixes[int(rng.integers(0, len(seed_prefixes)))]
            arr = list(pref[:p_len])
            if len(arr) < p_len:
                arr.extend([32] * (p_len - len(arr)))
            seqs.append(arr)
        cur = torch.tensor(seqs, dtype=torch.long, device=device)
        fl = torch.full((batch_size,), bool(is_utf8), dtype=torch.bool, device=device)
        for _t in range(seq_len - p_len):
            si = compute_utf8_states_from_ids(cur, fl) if is_utf8 else torch.zeros_like(cur)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xp, xm, _ = model.base.encode_to_sectors(cur, utf8_s=si)
                rope = model.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
                for cl in teacher_branch.clusters:
                    xp, xm = cl(xp, xm, soft_enabled=False, rope_cos_sin=rope)
                ow = model.base.gather_visible_wave(xp, False)
                lg = model.base.codec.decode_raw_resonance(ow, si)[:, -1, :256].float() * teacher_scale.clamp(0.5, 30.0)
                if is_utf8:
                    mask = model.base.codec.get_utf8_valid_mask(si)[:, -1, :256]
                    lg = lg.masked_fill(~mask, -1e4)
                probs = F.softmax(lg / max(0.1, temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, nxt], dim=1)
        batches.append(cur.detach())
    if was_t:
        teacher_branch.train()
    return batches


def sleep_orthogonal_merge_pair(
    model: OrganicLifecycleSupernova,
    branch_idx_i: int,
    branch_idx_j: int,
    synth_batches_i: Optional[List[torch.Tensor]],
    synth_batches_j: Optional[List[torch.Tensor]],
    device: torch.device,
    distill_steps: int = 200,
    lr: float = 2e-3,
    is_utf8_i: Optional[bool] = None,
    is_utf8_j: Optional[bool] = None,
    seed_prefixes_i: Optional[List[bytes]] = None,
    seed_prefixes_j: Optional[List[bytes]] = None,
    dream_batches: int = 4,
    dream_batch_size: int = 8,
    dream_seq_len: int = 128,
) -> dict:
    """Merge two frozen branches (1-based node indices: br_i=branches[i-1], br_j=branches[j-1])
    into a single Krein-conserving orthogonal branch via Lie-algebra so(H) averaging +
    replay-free autoregressive teacher-dream KL sleep self-distillation, then free br_hi!
    """
    assert branch_idx_i >= 1 and branch_idx_j >= 1 and branch_idx_i != branch_idx_j
    lo, hi = min(branch_idx_i, branch_idx_j), max(branch_idx_i, branch_idx_j)
    br_lo = model.branches[lo - 1]
    br_hi = model.branches[hi - 1]

    # Snapshot frozen teacher branches BEFORE merging
    t_lo = copy.deepcopy(br_lo).to(device).eval()
    t_hi = copy.deepcopy(br_hi).to(device).eval()
    for p in t_lo.parameters(): p.requires_grad_(False)
    for p in t_hi.parameters(): p.requires_grad_(False)

    # Replay-free autoregressive dream synthesis directly from frozen teachers (if not supplied)
    used_dream = False
    if synth_batches_i is None and seed_prefixes_i is not None:
        flag_i = True if is_utf8_i is None else bool(is_utf8_i)
        synth_batches_i = generate_teacher_dream_batches(
            model, t_lo, t_lo.logit_scale, seed_prefixes_i, flag_i, device,
            n_batches=dream_batches, batch_size=dream_batch_size, seq_len=dream_seq_len,
        )
        used_dream = True
    if synth_batches_j is None and seed_prefixes_j is not None:
        flag_j = True if is_utf8_j is None else bool(is_utf8_j)
        synth_batches_j = generate_teacher_dream_batches(
            model, t_hi, t_hi.logit_scale, seed_prefixes_j, flag_j, device,
            n_batches=dream_batches, batch_size=dream_batch_size, seq_len=dream_seq_len,
        )
        used_dream = True
    assert synth_batches_i is not None and synth_batches_j is not None

    # Lie-algebra so(H) exact Cayley generator averaging (keeps R strictly orthogonal!)
    with torch.no_grad():
        for cl_m, cl_h in zip(br_lo.clusters, br_hi.clusters):
            # Average skew-symmetric generator A = 0.5*(M - M^T) -> Cayley map always in O(H)!
            A_lo = 0.5 * (cl_m.route_R.M - cl_m.route_R.M.t())
            A_hi = 0.5 * (cl_h.route_R.M - cl_h.route_R.M.t())
            cl_m.route_R.M.copy_(0.5 * (A_lo + A_hi))
            cl_m.boost_gate.copy_(0.5 * (cl_m.boost_gate + cl_h.boost_gate))
            cl_m.ctrl_minus.down_proj.weight.copy_(0.5 * (cl_m.ctrl_minus.down_proj.weight + cl_h.ctrl_minus.down_proj.weight))
            cl_m.ctrl_plus.down_proj.weight.copy_(0.5 * (cl_m.ctrl_plus.down_proj.weight + cl_h.ctrl_plus.down_proj.weight))
        br_lo.logit_scale.copy_(0.5 * (br_lo.logit_scale + br_hi.logit_scale))

    # Measure exact Krein conservation error of merged branch in FP64
    probe = synth_batches_i[0][:2, :128].to(device)
    with torch.no_grad():
        xp, xm, _ = model.base.encode_to_sectors(probe)
        e0 = xp.double().pow(2).sum((2, 3)) - xm.double().pow(2).sum((2, 3))
        rope = model.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
        yp, ym = xp, xm
        for cl in br_lo.clusters:
            yp, ym = cl(yp, ym, soft_enabled=False, rope_cos_sin=rope)
        e1 = yp.double().pow(2).sum((2, 3)) - ym.double().pow(2).sum((2, 3))
        krein_dE = float((e1 - e0).abs().max().item())

    # Replay-free Sleep Self-Distillation (cosine-decayed KL matching frozen teacher logits of lo & hi)
    for p in br_lo.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(br_lo.parameters(), lr=lr, betas=(0.9, 0.95))
    kl_losses = []
    for st in range(distill_steps):
        prog = float(st) / float(max(1, distill_steps - 1))
        lr_cur = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        use_hi = (st % 2 == 1)
        cur_list = synth_batches_j if use_hi else synth_batches_i
        xb = cur_list[st % len(cur_list)].to(device)
        cur_flag = is_utf8_j if use_hi else is_utf8_i
        if cur_flag is None:
            fl = infer_utf8_validity_flag(xb)
        else:
            fl = torch.full((xb.shape[0],), bool(cur_flag), dtype=torch.bool, device=device)
        si = compute_utf8_states_from_ids(xb, fl)
        with torch.no_grad():
            xp_t, xm_t, _ = model.base.encode_to_sectors(xb, utf8_s=si)
            rope_t = model.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
            tch = t_hi if use_hi else t_lo
            for cl in tch.clusters:
                xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rope_t)
            ow_t = model.base.gather_visible_wave(xp_t, False)
            lg_t = model.base.codec.decode_raw_resonance(ow_t, si) * tch.logit_scale.clamp(0.5, 30.0)
            p_t = F.softmax(lg_t.float(), dim=-1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg_s = model.forward_node_logits(lo, xb, utf8_s_in=si, utf8_s_target=si, is_utf8_text=fl, apply_utf8_mask=False, soft_enabled=False)
            loss = F.kl_div(F.log_softmax(lg_s.float(), dim=-1), p_t, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(br_lo.parameters(), 1.0)
        opt.step()
        kl_losses.append(float(loss.detach().item()))

    for p in br_lo.parameters():
        p.requires_grad_(False)
    del t_lo, t_hi

    # Measure POST-distillation Krein conservation & Cayley orthogonality error max|R^T R - I|
    with torch.no_grad():
        xp, xm, _ = model.base.encode_to_sectors(probe)
        e0 = xp.double().pow(2).sum((2, 3)) - xm.double().pow(2).sum((2, 3))
        rope = model.base._get_rope_cos_sin(xp.shape[1], device, xp.dtype)
        yp, ym = xp, xm
        max_ortho_err = 0.0
        for cl in br_lo.clusters:
            R = cl.route_R.get_matrix().double()
            eye = torch.eye(R.shape[0], device=R.device, dtype=torch.float64)
            max_ortho_err = max(max_ortho_err, float((R.t() @ R - eye).abs().max().item()))
            yp, ym = cl(yp, ym, soft_enabled=False, rope_cos_sin=rope)
        e1 = yp.double().pow(2).sum((2, 3)) - ym.double().pow(2).sum((2, 3))
        krein_dE_post = float((e1 - e0).abs().max().item())

    # Remove redundant branch, slice index hi out of surviving bridge_gamma_m/p, & merge fingerprints!
    params_freed = sum(p.numel() for p in br_hi.parameters())
    del model.branches[hi - 1]
    for b_idx in range(hi - 1, len(model.branches)):
        br_s = model.branches[b_idx]
        br_s.num_prior_nodes = max(0, br_s.num_prior_nodes - 1)
        for cl_s in br_s.clusters:
            if hasattr(cl_s, "bridge_gamma_m") and cl_s.bridge_gamma_m.numel() > hi:
                gm = cl_s.bridge_gamma_m.detach()
                cl_s.bridge_gamma_m = nn.Parameter(torch.cat([gm[:hi], gm[hi + 1 :]], dim=0), requires_grad=False)
            if hasattr(cl_s, "bridge_gamma_p") and cl_s.bridge_gamma_p.numel() > hi:
                gp = cl_s.bridge_gamma_p.detach()
                cl_s.bridge_gamma_p = nn.Parameter(torch.cat([gp[:hi], gp[hi + 1 :]], dim=0), requires_grad=False)
    model.router.merge_fingerprints_pair(lo, hi, keep_idx=lo)
    return {
        "merged_pair_nodes": [lo, hi],
        "params_freed": int(params_freed),
        "new_num_nodes": model.num_nodes_mounted,
        "new_budget_total": model.get_total_budget()["budget_total"],
        "krein_dE_after_merge": krein_dE_post,
        "krein_dE_pre_distill": krein_dE,
        "cayley_ortho_err": max_ortho_err,
        "distill_steps": int(distill_steps),
        "used_teacher_dreams": bool(used_dream),
        "kl_start": round(kl_losses[0], 5),
        "kl_end": round(kl_losses[-1], 5),
    }


def build_phase8_llama_adapter(cap_params: int = 75_000_000, max_nodes: int = 8) -> LlamaAdaptiveAdapterModel:
    """50M Llama base + 7 matched adapters -> exact 75M cap (<= +-0.10% parity!)."""
    cfgs = get_parity_configs(scale="50m", use_triton=True, tp_size=1, tp_rank=0)
    base_n = sum(p.numel() for p in LlamaBaselineTransformer(cfgs["arm0"]["cfg"]).parameters())
    n_slots = max(1, max_nodes - 1)
    tgt_ad = int((cap_params - base_n) / n_slots)
    return LlamaAdaptiveAdapterModel(scale="50m", target_branch_params=tgt_ad, max_nodes=max_nodes)
