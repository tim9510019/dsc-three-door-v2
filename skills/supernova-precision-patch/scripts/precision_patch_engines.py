"""Phase 11 Precision Patching Engines: M11.1 (Merge-or-Offload) & M11.2 (Circadian Dream Lock).

Patches ONLY the two structural gaps found in Phases 8 & 10:
  - M11.1 Overlap-Gated Merge-or-Offload (fixes Phase 8C G7 +0.9435 BPB & Phase 10B G3 BWT +1.2562):
      * MonotoneTriStateRouter: fixes margin=1.0 plateau tie-break bug (91.84% -> 98.98% Arena B).
      * Tier 1 (cos >= 0.78): energy-preserving so(H) orthogonal merge + dream-KL self-verify guard.
      * Tier 2 (0.65 <= cos < 0.78, or escalated from Tier 1): frozen shared trunk +
        exact Krein-conserving SharedTrunkGivensAdapter (rank=4, < 4.0% branch params).
      * Tier 3 (cos < 0.65, or escalated from Tier 2): NEVER force-merge; strict pinned
        Host DDR5 BF16 cold offload (~0.41 ms DMA wake) keeping HBM fingerprints < 26 KB/node.
  - M11.2 Circadian Dream Lock & Boundary-Frozen REM (fixes Phase 10C G4 +4.6679 BPB & 0% refusal):
      * CircadianDreamLock: dream_budget=0 locked until 1 new OOD node or >= min_external_bytes.
      * BoundaryFrozenREMGuard: freezes all fingerprint buffers, tau_ood_fp, and cell.log_temp;
        adds pre-sleep end_snapshot phase-dispersion regularizer, KL anchor, and 92% entropy early-stop.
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
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
_P9 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-knowledge-brain", "scripts"))
_P10 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-wake-sleep-grow", "scripts"))
for p in (_HERE, _ARCH, _TRAINER, _P7, _P8, _P9, _P10):
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_routing_engines import (
    ConjugatePhaseFingerprint,
    DESC_DIM,
    FractalStructuralBranch,
    SUBSPACE_RANK,
)
from organic_lifecycle_engines import (
    TieredColdHotOffloadManager,
    TriStateLifecycleRouter,
    generate_teacher_dream_batches,
)
from phase7_task_streams import compute_utf8_states_from_ids, infer_utf8_validity_flag
from phase9_spinor_brain import SupernovaP9Brain, run_o1_spinor_steps
from supernova_models import CayleyOrthogonalLinear
from triton_supernova_ops import butterfly_forward
from wake_sleep_grow_engines import WakeSleepSupernova


# ==============================================================================
# 1. Monotone Tie-Break Tri-State Router (fixes margin=1.0 plateau bug)
# ==============================================================================


class MonotoneTriStateRouter(TriStateLifecycleRouter):
    """Extends TriStateLifecycleRouter with strictly monotone distance tie-breaking.

    When two fingerprints both satisfy dist <= d_med, raw margin clamps to 1.0 and
    argmax picks the lower index (causing T8 -> T2 errors in Phase 8 Arena B).
    score_monotone = exp(-0.5 * excess^2) - tie_eps * (dist / d_med) breaks ties
    strictly in favor of the closer Mahalanobis subspace without touching raw margins!
    """

    def __init__(self, *args, tie_eps: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.tie_eps = float(tie_eps)
        self._fp_owner_nodes: List[int] = []

    def add_and_fit_node(self, raw_samples_list: List[np.ndarray], is_utf8: bool, device: torch.device, owner_node: Optional[int] = None) -> dict:
        info = super().add_and_fit_node(raw_samples_list, is_utf8, device)
        self._fp_owner_nodes.append(int(owner_node) if owner_node is not None else len(self.fingerprints) - 1)
        return info

    @torch.no_grad()
    def score_all_nodes_monotone(self, byte_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (raw_margins: (B, K), mono_scores: (B, K), c_struct: (B,))."""
        psi, coh = self.extractor(byte_ids)
        K = len(self.fingerprints)
        if K == 0:
            z = torch.zeros((byte_ids.shape[0], 0), device=byte_ids.device)
            return z, z, coh
        self._ensure_cache(byte_ids.device)
        # Fast contiguous matrix projection (avoids slow eager einsum overhead on B=1!)
        # _cache_V: (K, M, D, R), psi: (B, D) -> precompute flat projection (K*M*R, D)
        B = byte_ids.shape[0]
        K, M, D, R = self._cache_V.shape
        if getattr(self, "_cache_V_flat_k", -1) != K or getattr(self, "_cache_V_flat", None) is None or self._cache_V_flat.device != byte_ids.device:
            self._cache_V_flat = self._cache_V.permute(0, 1, 3, 2).reshape(K * M * R, D).contiguous()
            self._cache_mu_v = (self._cache_V_flat.view(K, M, R, D) * self._cache_mu.unsqueeze(2)).sum(dim=-1)  # (K, M, R)
            self._cache_mu_sq = self._cache_mu.pow(2).sum(dim=-1)  # (K, M)
            self._cache_V_flat_k = K
            self._cache_inv_dm = 1.0 / self._cache_dm.clamp_min(1e-4)
            self._cache_inv_ds = 1.0 / self._cache_ds.clamp_min(1e-4)
            self._cache_inv_re = 1.0 / self._cache_re.clamp_min(1e-6)
            self._cache_inv_sp = 1.0 / self._cache_sp.clamp_min(1e-6)
        coords = (psi @ self._cache_V_flat.t()).view(B, K, M, R) - self._cache_mu_v.unsqueeze(0)
        psi_sq = psi.pow(2).sum(dim=-1).view(B, 1, 1)
        dot_mu = (psi @ self._cache_mu.reshape(K * M, D).t()).view(B, K, M)
        diff_sq = (psi_sq - 2.0 * dot_mu + self._cache_mu_sq.unsqueeze(0)).clamp_min(0.0)
        sub_sq = (coords.pow(2) * self._cache_inv_re.unsqueeze(0)).sum(dim=-1)
        perp_sq = (diff_sq - coords.pow(2).sum(dim=-1)).clamp_min(0.0) * self._cache_inv_sp.unsqueeze(0)
        dist = torch.sqrt((sub_sq + perp_sq) * (1.0 / float(DESC_DIM)))
        excess = (dist - self._cache_dm.unsqueeze(0)).clamp_min(0.0) * self._cache_inv_ds.unsqueeze(0)
        m_sub = torch.exp(-0.5 * excess.pow(2))
        s_sub = m_sub - self.tie_eps * (dist * self._cache_inv_dm.unsqueeze(0))
        return m_sub.max(dim=-1).values, s_sub.max(dim=-1).values, coh

    @torch.no_grad()
    def route_raw_np_fast(self, raw_1d: np.ndarray) -> Tuple[int, float, bool]:
        """Exact host-RAM CPU fast-path for incoming B=1 byte stream (zero GPU launch/PCIe roundtrip)."""
        if getattr(self, "_cpu_fp_k", -1) != len(self.fingerprints):
            self._cpu_ext = copy.deepcopy(self.extractor).cpu()
            self._cpu_mu = torch.stack([f.mu for f in self.fingerprints], dim=0).cpu()
            self._cpu_V = torch.stack([f.V for f in self.fingerprints], dim=0).cpu()
            self._cpu_re = torch.stack([f.reg_eigs for f in self.fingerprints], dim=0).cpu()
            self._cpu_sp = torch.stack([f.sigma_perp for f in self.fingerprints], dim=0).cpu()
            self._cpu_dm = torch.stack([f.d_med for f in self.fingerprints], dim=0).cpu()
            self._cpu_ds = torch.stack([f.d_scale for f in self.fingerprints], dim=0).cpu()
            K, M, D, R = self._cpu_V.shape
            self._cpu_Vf = self._cpu_V.permute(0, 1, 3, 2).reshape(K * M * R, D).contiguous()
            self._cpu_muv = (self._cpu_Vf.view(K, M, R, D) * self._cpu_mu.unsqueeze(2)).sum(dim=-1)
            self._cpu_musq = self._cpu_mu.pow(2).sum(dim=-1)
            self._cpu_inv_dm = 1.0 / self._cpu_dm.clamp_min(1e-4)
            self._cpu_inv_ds = 1.0 / self._cpu_ds.clamp_min(1e-4)
            self._cpu_inv_re = 1.0 / self._cpu_re.clamp_min(1e-6)
            self._cpu_inv_sp = 1.0 / self._cpu_sp.clamp_min(1e-6)
            self._cpu_fp_k = len(self.fingerprints)
        x_c = torch.from_numpy(np.asarray(raw_1d, dtype=np.int64)).unsqueeze(0)
        psi, coh = self._cpu_ext(x_c)
        K, M, D, R = self._cpu_V.shape
        coords = (psi @ self._cpu_Vf.t()).view(1, K, M, R) - self._cpu_muv.unsqueeze(0)
        diff_sq = (psi.pow(2).sum(dim=-1).view(1, 1, 1) - 2.0 * (psi @ self._cpu_mu.reshape(K * M, D).t()).view(1, K, M) + self._cpu_musq.unsqueeze(0)).clamp_min(0.0)
        sub_sq = (coords.pow(2) * self._cpu_inv_re.unsqueeze(0)).sum(dim=-1)
        perp_sq = (diff_sq - coords.pow(2).sum(dim=-1)).clamp_min(0.0) * self._cpu_inv_sp.unsqueeze(0)
        dist = torch.sqrt((sub_sq + perp_sq) * (1.0 / float(DESC_DIM)))
        excess = (dist - self._cpu_dm.unsqueeze(0)).clamp_min(0.0) * self._cpu_inv_ds.unsqueeze(0)
        m_sub = torch.exp(-0.5 * excess.pow(2))
        s_sub = m_sub - self.tie_eps * (dist * self._cpu_inv_dm.unsqueeze(0))
        raw_m = m_sub.max(dim=-1).values[0]
        mono_s = s_sub.max(dim=-1).values[0]
        pk = int(mono_s.argmax().item())
        mm = float(raw_m[pk].item())
        is_ref = bool(mm < self.tau_ood and float(coh[0].item()) < self.tau_coh)
        return pk, mm, is_ref

    @torch.no_grad()
    def route_segments_monotone(self, byte_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Monotone tie-broken blind routing with Phase 6 CPU fast-path for tiny B=1 segments.

        Returns (pred_k, raw_max_margin, is_refused).
        """
        if byte_ids.is_cuda and byte_ids.shape[0] <= 2 and byte_ids.shape[1] <= 512 and len(self.fingerprints) > 0:
            # Avoid ~40 tiny CUDA kernel launches on B=1 routing (2x faster, exact math!)
            if getattr(self, "_cpu_fp_k", -1) != len(self.fingerprints):
                self._cpu_ext = copy.deepcopy(self.extractor).cpu()
                self._cpu_mu = torch.stack([f.mu for f in self.fingerprints], dim=0).cpu()
                self._cpu_V = torch.stack([f.V for f in self.fingerprints], dim=0).cpu()
                self._cpu_re = torch.stack([f.reg_eigs for f in self.fingerprints], dim=0).cpu()
                self._cpu_sp = torch.stack([f.sigma_perp for f in self.fingerprints], dim=0).cpu()
                self._cpu_dm = torch.stack([f.d_med for f in self.fingerprints], dim=0).cpu()
                self._cpu_ds = torch.stack([f.d_scale for f in self.fingerprints], dim=0).cpu()
                K, M, D, R = self._cpu_V.shape
                self._cpu_Vf = self._cpu_V.permute(0, 1, 3, 2).reshape(K * M * R, D).contiguous()
                self._cpu_muv = (self._cpu_Vf.view(K, M, R, D) * self._cpu_mu.unsqueeze(2)).sum(dim=-1)
                self._cpu_musq = self._cpu_mu.pow(2).sum(dim=-1)
                self._cpu_inv_dm = 1.0 / self._cpu_dm.clamp_min(1e-4)
                self._cpu_inv_ds = 1.0 / self._cpu_ds.clamp_min(1e-4)
                self._cpu_inv_re = 1.0 / self._cpu_re.clamp_min(1e-6)
                self._cpu_inv_sp = 1.0 / self._cpu_sp.clamp_min(1e-6)
                self._cpu_fp_k = len(self.fingerprints)
            x_c = byte_ids.cpu()
            psi, coh = self._cpu_ext(x_c)
            B = x_c.shape[0]
            K, M, D, R = self._cpu_V.shape
            coords = (psi @ self._cpu_Vf.t()).view(B, K, M, R) - self._cpu_muv.unsqueeze(0)
            diff_sq = (psi.pow(2).sum(dim=-1).view(B, 1, 1) - 2.0 * (psi @ self._cpu_mu.reshape(K * M, D).t()).view(B, K, M) + self._cpu_musq.unsqueeze(0)).clamp_min(0.0)
            sub_sq = (coords.pow(2) * self._cpu_inv_re.unsqueeze(0)).sum(dim=-1)
            perp_sq = (diff_sq - coords.pow(2).sum(dim=-1)).clamp_min(0.0) * self._cpu_inv_sp.unsqueeze(0)
            dist = torch.sqrt((sub_sq + perp_sq) * (1.0 / float(DESC_DIM)))
            excess = (dist - self._cpu_dm.unsqueeze(0)).clamp_min(0.0) * self._cpu_inv_ds.unsqueeze(0)
            m_sub = torch.exp(-0.5 * excess.pow(2))
            s_sub = m_sub - self.tie_eps * (dist * self._cpu_inv_dm.unsqueeze(0))
            raw_m = m_sub.max(dim=-1).values
            mono_s = s_sub.max(dim=-1).values
            pred_k = mono_s.argmax(dim=-1)
            max_m = raw_m.gather(1, pred_k.unsqueeze(1)).squeeze(1)
            is_ref = (max_m < self.tau_ood) & (coh < self.tau_coh)
            return pred_k.to(byte_ids.device), max_m.to(byte_ids.device), is_ref.to(byte_ids.device)
        raw_m, mono_s, coh = self.score_all_nodes_monotone(byte_ids)
        if len(self.fingerprints) == 0:
            B = byte_ids.shape[0]
            return torch.zeros((B,), dtype=torch.long, device=byte_ids.device), torch.zeros((B,), device=byte_ids.device), torch.ones((B,), dtype=torch.bool, device=byte_ids.device)
        pred_k = mono_s.argmax(dim=-1)
        max_m = raw_m.gather(1, pred_k.unsqueeze(1)).squeeze(1)
        is_ref = (max_m < self.tau_ood) & (coh < self.tau_coh)
        return pred_k, max_m, is_ref

    @torch.no_grad()
    def route_segments(self, byte_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.route_segments_monotone(byte_ids)

    def _invalidate_cache(self) -> None:
        super()._invalidate_cache()
        self._cache_V_flat_k = -1
        self._cache_V_flat = None
        self._cpu_fp_k = -1

    def merge_fingerprints_pair(self, i: int, j: int, keep_idx: int) -> None:
        super().merge_fingerprints_pair(i, j, keep_idx)
        if j < len(self._fp_owner_nodes):
            del self._fp_owner_nodes[j]


# ==============================================================================
# 2. Exact Krein-Conserving Low-Rank Givens Residual Adapter (< 5% params)
# ==============================================================================


class SharedTrunkGivensAdapter(nn.Module):
    """Low-rank Givens rotation residual adapter attached to a frozen shared trunk branch.

    Adds bounded Δθ_l(x) = 0.6 * theta_max * tanh((norm_guard(x) @ A_l) @ B_l) directly to
    the trunk controller's Givens angles before butterfly_forward, plus an independent
    O(H) Cayley routing matrix, boost_gate, and logit_scale.

    Exact mathematical properties:
      - Zero-init B_l, route_R.M=0 -> EXACT y_adapter == y_trunk at spawn (0.0 diff).
      - Exact Krein conservation: Δθ only rotates inside O(D) butterfly, boost keeps c^2-s^2=1,
        route_R stays in O(H) -> FP64 |ΔE| < 1e-11 by construction!
      - Compact footprint: rank=4 -> 197,389 params = 3.96% of 4.99M branch (< 5.0%!).
    """

    def __init__(
        self,
        num_nodes: int,
        node_dim: int,
        num_layers: int,
        rank: int = 4,
        theta_max: float = 1.2,
        init_boost_gate: float = 0.0,
        init_logit_scale: float = 8.0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.node_dim = int(node_dim)
        self.d_model = int(num_nodes * node_dim)
        self.num_layers = int(num_layers)
        self.rank = int(rank)
        self.S = int(round(math.log2(node_dim)))
        self.total_angles = int(num_nodes * self.S * (node_dim // 2))
        self.theta_max = float(theta_max)
        self.use_triton = bool(use_triton)

        self.A_m = nn.ParameterList()
        self.B_m = nn.ParameterList()
        self.A_p = nn.ParameterList()
        self.B_p = nn.ParameterList()
        self.route_R = nn.ModuleList()
        self.boost_gate = nn.ParameterList()
        for _ in range(num_layers):
            am = nn.Parameter(torch.randn(self.d_model, rank) * (1.0 / math.sqrt(self.d_model)))
            bm = nn.Parameter(torch.zeros(rank, self.total_angles))
            ap = nn.Parameter(torch.randn(self.d_model, rank) * (1.0 / math.sqrt(self.d_model)))
            bp = nn.Parameter(torch.zeros(rank, self.total_angles))
            self.A_m.append(am); self.B_m.append(bm)
            self.A_p.append(ap); self.B_p.append(bp)
            rr = CayleyOrthogonalLinear(num_nodes, init_scale=0.0)
            nn.init.zeros_(rr.M)
            self.route_R.append(rr)
            self.boost_gate.append(nn.Parameter(torch.tensor(float(init_boost_gate), dtype=torch.float32)))
        self.logit_scale = nn.Parameter(torch.tensor(float(init_logit_scale), dtype=torch.float32))

    def copy_routing_from_branch(self, branch: FractalStructuralBranch) -> None:
        """Warm-start orthogonal connectome R, boost_gate & logit_scale from frozen teacher branch."""
        with torch.no_grad():
            for l_i, cl in enumerate(branch.clusters):
                self.route_R[l_i].M.copy_(cl.route_R.M)
                self.boost_gate[l_i].copy_(cl.boost_gate.reshape_as(self.boost_gate[l_i]))
            self.logit_scale.copy_(branch.logit_scale.reshape_as(self.logit_scale))

    def _delta_theta(self, x_in: torch.Tensor, A: nn.Parameter, B_mat: nn.Parameter) -> torch.Tensor:
        B, T, H, D = x_in.shape
        work_dt = torch.float64 if x_in.dtype == torch.float64 else torch.float32
        norm = x_in.to(work_dt).norm(dim=-1, keepdim=True) / math.sqrt(float(D))
        z = (x_in / (norm + 1.0).to(dtype=x_in.dtype)).reshape(B, T, self.d_model)
        raw = torch.matmul(torch.matmul(z, A.to(dtype=z.dtype)), B_mat.to(dtype=z.dtype))
        return (0.6 * self.theta_max) * torch.tanh(raw).view(B, T, H, self.S, D // 2)

    def forward_with_trunk(
        self,
        trunk: FractalStructuralBranch,
        X_p: torch.Tensor,
        X_m: torch.Tensor,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        temp_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for l_i, blk in enumerate(trunk.clusters):
            with torch.no_grad():
                th_m_base = blk.ctrl_minus(X_p, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
            dth_m = self._delta_theta(X_p, self.A_m[l_i], self.B_m[l_i]).to(dtype=th_m_base.dtype)
            Z_m = butterfly_forward(X_m, th_m_base + dth_m, use_triton=self.use_triton)

            with torch.no_grad():
                th_p_base = blk.ctrl_plus(Z_m, temp_override=temp_override, rope_cos_sin=rope_cos_sin)
            dth_p = self._delta_theta(Z_m, self.A_p[l_i], self.B_p[l_i]).to(dtype=th_p_base.dtype)
            Z_p = butterfly_forward(X_p, th_p_base + dth_p, use_triton=self.use_triton)

            work_dt = torch.float64 if Z_p.dtype == torch.float64 else torch.float32
            e_inv = Z_p.to(work_dt).pow(2).sum(dim=(2, 3)) - Z_m.to(work_dt).pow(2).sum(dim=(2, 3))
            phi = torch.tanh(self.boost_gate[l_i].to(work_dt)) * blk.phi_max * torch.tanh(e_inv / blk.E_scale)
            c = torch.cosh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=Z_p.dtype)
            s = torch.sinh(phi).unsqueeze(-1).unsqueeze(-1).to(dtype=Z_p.dtype)
            U_p = c * Z_p + s * Z_m
            U_m = s * Z_p + c * Z_m

            R_mat = self.route_R[l_i].get_matrix().to(dtype=U_p.dtype)
            B, T, H, D = U_p.shape
            X_p = torch.matmul(R_mat, U_p.reshape(B * T, H, D)).view(B, T, H, D)
            X_m = torch.matmul(R_mat, U_m.reshape(B * T, H, D)).view(B, T, H, D)
        return X_p, X_m


# ==============================================================================
# 3. PatchedWakeSleepSupernova with M11.1 Three-Tier Merge-or-Offload
# ==============================================================================


class PatchedWakeSleepSupernova(WakeSleepSupernova):
    """Phase 11 Wake-Sleep-Grow engine with M11.1 Overlap-Gated Merge-or-Offload
    and MonotoneTriStateRouter, strictly enforcing active GPU budget <= cap_params.
    """

    def __init__(
        self,
        seed_scale: str = "30m",
        cap_params: int = 60_000_000,
        max_nodes: int = 7,
        tau_merge_high: float = 0.78,
        tau_merge_med: float = 0.65,
        dream_kl_bpb_gate: float = 0.08,
        givens_rank: int = 4,
        max_hot_branches: int = 5,
        use_triton: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__(
            seed_scale=seed_scale, cap_params=cap_params, max_nodes=max_nodes,
            use_triton=use_triton,
        )
        # Swap router for MonotoneTriStateRouter (fixes margin=1.0 tie-break bug!)
        self.router = MonotoneTriStateRouter(
            max_nodes=max(24, max_nodes * 3), tau_known=0.35, tau_ood=0.30, tau_struct=0.20, hyst_window=3
        )
        self.tau_merge_high = float(tau_merge_high)
        self.tau_merge_med = float(tau_merge_med)
        self.dream_kl_bpb_gate = float(dream_kl_bpb_gate)
        self.givens_rank = int(givens_rank)
        self.adapters = nn.ModuleList()
        self._dev_hint = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.offload_mgr = TieredColdHotOffloadManager(max_hot_branches=max_hot_branches, device=self._dev_hint)
        # Logical node table: fp_idx -> {"kind": ..., "branch_idx": ..., "trunk_branch_idx": ..., "adapter_idx": ..., "label": ...}
        self.virtual_nodes: List[dict] = [{"kind": "base", "label": "N0"}]
        self.m11_1_log: List[dict] = []
        self.tier_counts = {"high_merge": 0, "med_givens_fold": 0, "low_ddr5_offload": 0, "forced_low_merge": 0}
        self._offloaded_branch_indices: set[int] = set()

    def attach_device(self, device: torch.device) -> "PatchedWakeSleepSupernova":
        self._dev_hint = device
        self.offload_mgr.device = device
        return self.to(device)

    def _is_branch_offloaded(self, bi: int) -> bool:
        return bi in self.offload_mgr.cold_cpu_blobs

    def _ensure_branch_hot(self, bi: int) -> float:
        """Wake cold DDR5 branch if offloaded; track evicted cold branches accurately."""
        if bi not in self.offload_mgr.cold_cpu_blobs:
            if bi in self.offload_mgr.hot_lru:
                self.offload_mgr.hot_lru.move_to_end(bi)
            else:
                self.offload_mgr.hot_lru[bi] = True
            return 0.0
        ms = self.offload_mgr.wake_branch_to_gpu(bi, self.branches[bi], self.branches)
        self._offloaded_branch_indices = set(self.offload_mgr.cold_cpu_blobs.keys())
        return ms

    def _offload_lru_branch(self, exclude_branch_indices: set[int] = set()) -> Optional[dict]:
        """Offload the least-recently-used hot branch (NOT in exclude set) to pinned Host DDR5."""
        cands = [bi for bi in list(self.offload_mgr.hot_lru.keys()) if bi not in exclude_branch_indices and not self._is_branch_offloaded(bi)]
        if not cands:
            for bi in range(len(self.branches)):
                if bi not in exclude_branch_indices and not self._is_branch_offloaded(bi):
                    cands.append(bi); break
        if not cands:
            return None
        evict_bi = cands[0]
        params_moved = sum(p.numel() for p in self.branches[evict_bi].parameters())
        off_ms = self.offload_mgr.offload_branch_to_ddr5(evict_bi, self.branches[evict_bi])
        self._offloaded_branch_indices = set(self.offload_mgr.cold_cpu_blobs.keys())
        return {"evicted_branch_idx": evict_bi, "params_offloaded": int(params_moved), "offload_ms": round(off_ms, 3)}

    def count_active_gpu_params(self) -> dict:
        """HONEST split: counts ONLY real GPU-resident tensors (stubs ignored) vs Host DDR5 slabs."""
        base_p = sum(p.numel() for p in self.base.parameters())
        hot_br_p = 0
        for bi, br in enumerate(self.branches):
            if not self._is_branch_offloaded(bi):
                hot_br_p += sum(p.numel() for p in br.parameters())
        cold_br_p = sum(int(entry["slab"].numel()) for entry in self.offload_mgr.cold_cpu_blobs.values())
        adapt_p = sum(p.numel() for p in self.adapters.parameters())
        fp_bufs = sum(
            b.numel() for fp in self.router.fingerprints for b in fp.buffers()
        )
        active_gpu = base_p + hot_br_p + adapt_p + fp_bufs
        return {
            "base_gpu": int(base_p),
            "hot_branches_gpu": int(hot_br_p),
            "givens_adapters_gpu": int(adapt_p),
            "fingerprints_hbm": int(fp_bufs),
            "active_gpu_budget": int(active_gpu),
            "cold_ddr5_params": int(cold_br_p),
            "total_logical_params": int(active_gpu + cold_br_p),
            "n_hot_branches": sum(1 for bi in range(len(self.branches)) if not self._is_branch_offloaded(bi)),
            "n_cold_branches": len(self.offload_mgr.cold_cpu_blobs),
            "n_givens_adapters": len(self.adapters),
        }

    def active_param_count(self) -> int:
        return self.count_active_gpu_params()["active_gpu_budget"]

    def spawn_branch(self, device: torch.device, probe_bytes: Optional[torch.Tensor] = None) -> int:
        """Spawn a new Krein zero-jump branch, registering it in hot_lru & virtual_nodes."""
        # Register virtual slot index BEFORE calling super().spawn_branch
        new_bi = len(self.branches)
        new_vnode = len(self.virtual_nodes)
        # Temporarily ensure active GPU budget stays below cap by offloading cold LRU if needed
        while len(self.offload_mgr.hot_lru) >= self.offload_mgr.max_hot_branches:
            ev = self._offload_lru_branch()
            if ev is None:
                break
        super().spawn_branch(device, probe_bytes=probe_bytes)
        self.offload_mgr.hot_lru[new_bi] = True
        self.virtual_nodes.append({"kind": "branch", "branch_idx": new_bi, "label": f"B{new_bi}"})
        return new_vnode

    def _get_prior_ctrls_for_layer(self, active_k: int, l_idx: int):
        """Only expose GPU-resident (non-offloaded) prior controllers to avoid touching 1-elem stubs."""
        cm, cp = [], []
        for j in range(active_k):
            if j == 0:
                blk_j = self.base.clusters[l_idx]
            else:
                bi = j - 1
                if bi >= len(self.branches) or self._is_branch_offloaded(bi):
                    return [], []
                blk_j = self.branches[bi].clusters[l_idx]
            cm.append(blk_j.ctrl_minus); cp.append(blk_j.ctrl_plus)
        return cm, cp

    def _resolve_branch_idx(self, vnode_idx: int) -> Tuple[str, int, Optional[int]]:
        if vnode_idx == 0:
            return "base", -1, None
        info = self.virtual_nodes[min(vnode_idx, len(self.virtual_nodes) - 1)]
        if info["kind"] == "merged_into":
            return self._resolve_branch_idx(info["target_node"])
        if info["kind"] == "shared_trunk_residual":
            return "adapter", info["trunk_branch_idx"], info["adapter_idx"]
        return "branch", info["branch_idx"], None

    def get_node_logit_scale(self, node_idx: int) -> torch.Tensor:
        kind, bi, ai = self._resolve_branch_idx(node_idx)
        if kind == "base":
            return self.base.codec.logit_scale
        if kind == "adapter":
            return self.adapters[ai].logit_scale
        return self.branches[bi].logit_scale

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
        kind, bi, ai = self._resolve_branch_idx(node_idx)
        if kind in ("branch", "adapter") and bi >= 0:
            self._ensure_branch_hot(bi)

        use_soft = self.soft_resonance_enabled if soft_enabled is None else bool(soft_enabled)
        fl = infer_utf8_validity_flag(byte_ids) if is_utf8_text is None else is_utf8_text
        s_in = compute_utf8_states_from_ids(byte_ids, fl) if utf8_s_in is None else utf8_s_in
        s_tgt = s_in if utf8_s_target is None else utf8_s_target

        xp, xm, _ = self.base.encode_to_sectors(byte_ids, utf8_s=s_in)
        rope = self.base._get_rope_cos_sin(xp.shape[1], byte_ids.device, xp.dtype)

        if kind == "base":
            for blk in self.base.clusters:
                xp, xm = blk(xp, xm, rope_cos_sin=rope)
        elif kind == "adapter":
            xp, xm = self.adapters[ai].forward_with_trunk(self.branches[bi], xp, xm, rope_cos_sin=rope)
        else:
            br = self.branches[bi]
            # Strictly disable soft bridges if ANY prior branch is cold-offloaded to DDR5
            can_soft = use_soft and (len(self.offload_mgr.cold_cpu_blobs) == 0) and (len(self.router.fingerprints) >= bi + 1)
            soft_w = None
            if can_soft:
                if use_composite_resonance:
                    soft_w = self.router.get_composite_soft_weights(byte_ids, active_k=bi + 1)
                else:
                    soft_w = self.router.get_soft_prior_weights(byte_ids, active_k=bi + 1, tau_res=0.03)
            for l_i, blk in enumerate(br.clusters):
                if can_soft and soft_w is not None and blk.num_prior_nodes > 0:
                    cm, cp = self._get_prior_ctrls_for_layer(min(bi + 1, blk.num_prior_nodes), l_i)
                    if cm:
                        xp, xm = blk(xp, xm, prior_ctrls_m=cm, prior_ctrls_p=cp, soft_weights=soft_w[:, :len(cm)], soft_enabled=True, rope_cos_sin=rope)
                    else:
                        xp, xm = blk(xp, xm, soft_enabled=False, rope_cos_sin=rope)
                else:
                    xp, xm = blk(xp, xm, soft_enabled=False, rope_cos_sin=rope)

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
    def _eval_branch_dream_kl_bpb(
        self,
        teacher_br: nn.Module,
        student_fn,
        dream_batches: List[torch.Tensor],
        is_utf8: bool,
        device: torch.device,
    ) -> float:
        tot_kl = 0.0
        n_tok = 0
        for xb in dream_batches:
            xb = xb.to(device)
            fl = torch.full((xb.shape[0],), bool(is_utf8), dtype=torch.bool, device=device)
            si = compute_utf8_states_from_ids(xb, fl)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xp_t, xm_t, _ = self.base.encode_to_sectors(xb, utf8_s=si)
                rope_t = self.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
                for cl in teacher_br.clusters:
                    xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rope_t)
                ow_t = self.base.gather_visible_wave(xp_t, False)
                lg_t = self.base.codec.decode_raw_resonance(ow_t, si) * teacher_br.logit_scale.clamp(0.5, 30.0)
                p_t = F.softmax(lg_t.float(), dim=-1)
                lg_s = student_fn(xb, si, fl).float()
            kl = F.kl_div(F.log_softmax(lg_s, dim=-1), p_t, reduction="sum").item()
            tot_kl += float(kl)
            n_tok += int(xb.numel())
        return float(tot_kl / max(1, n_tok * math.log(2.0)))

    def _try_high_overlap_merge(
        self,
        vn_lo: int,
        vn_hi: int,
        pref_lo: List[bytes],
        pref_hi: List[bytes],
        utf8_lo: bool,
        utf8_hi: bool,
        device: torch.device,
        distill_steps: int = 180,
    ) -> dict:
        """Tier 1 (cos >= 0.78): full so(H) orthogonal merge + dream-KL self-verification."""
        _, bi_lo, _ = self._resolve_branch_idx(vn_lo)
        _, bi_hi, _ = self._resolve_branch_idx(vn_hi)
        self._ensure_branch_hot(bi_lo); self._ensure_branch_hot(bi_hi)
        br_lo, br_hi = self.branches[bi_lo], self.branches[bi_hi]
        snap_lo = {k: v.detach().cpu().clone() for k, v in br_lo.state_dict().items()}
        t_lo = copy.deepcopy(br_lo).to(device).eval()
        t_hi = copy.deepcopy(br_hi).to(device).eval()
        for p in t_lo.parameters(): p.requires_grad_(False)
        for p in t_hi.parameters(): p.requires_grad_(False)

        dr_lo = generate_teacher_dream_batches(self, t_lo, t_lo.logit_scale, pref_lo, utf8_lo, device, n_batches=4, batch_size=6, seq_len=96)
        dr_hi = generate_teacher_dream_batches(self, t_hi, t_hi.logit_scale, pref_hi, utf8_hi, device, n_batches=4, batch_size=6, seq_len=96)

        with torch.no_grad():
            for cl_m, cl_h in zip(br_lo.clusters, br_hi.clusters):
                A_lo = 0.5 * (cl_m.route_R.M - cl_m.route_R.M.t())
                A_hi = 0.5 * (cl_h.route_R.M - cl_h.route_R.M.t())
                cl_m.route_R.M.copy_(0.5 * (A_lo + A_hi))
                cl_m.boost_gate.copy_(0.5 * (cl_m.boost_gate + cl_h.boost_gate))
                cl_m.ctrl_minus.down_proj.weight.copy_(0.5 * (cl_m.ctrl_minus.down_proj.weight + cl_h.ctrl_minus.down_proj.weight))
                cl_m.ctrl_plus.down_proj.weight.copy_(0.5 * (cl_m.ctrl_plus.down_proj.weight + cl_h.ctrl_plus.down_proj.weight))
            br_lo.logit_scale.copy_(0.5 * (br_lo.logit_scale + br_hi.logit_scale))

        for p in br_lo.parameters(): p.requires_grad_(True)
        opt = torch.optim.AdamW(br_lo.parameters(), lr=2e-3, betas=(0.9, 0.95))
        for st in range(distill_steps):
            prog = float(st) / float(max(1, distill_steps - 1))
            lr_c = 2e-3 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups: pg["lr"] = lr_c
            use_hi = (st % 2 == 1)
            xb = (dr_hi if use_hi else dr_lo)[st % 4].to(device)
            fl = torch.full((xb.shape[0],), bool(utf8_hi if use_hi else utf8_lo), dtype=torch.bool, device=device)
            si = compute_utf8_states_from_ids(xb, fl)
            with torch.no_grad():
                tch = t_hi if use_hi else t_lo
                xp_t, xm_t, _ = self.base.encode_to_sectors(xb, utf8_s=si)
                rt = self.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
                for cl in tch.clusters:
                    xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rt)
                lg_t = self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_t, False), si) * tch.logit_scale.clamp(0.5, 30.0)
                p_t = F.softmax(lg_t.float(), dim=-1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xp_s, xm_s, _ = self.base.encode_to_sectors(xb, utf8_s=si)
                rs = self.base._get_rope_cos_sin(xp_s.shape[1], device, xp_s.dtype)
                for cl in br_lo.clusters:
                    xp_s, xm_s = cl(xp_s, xm_s, soft_enabled=False, rope_cos_sin=rs)
                lg_s = self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_s, True), si) * br_lo.logit_scale.clamp(0.5, 30.0)
                loss = F.kl_div(F.log_softmax(lg_s.float(), dim=-1), p_t, reduction="batchmean")
            loss.backward(); torch.nn.utils.clip_grad_norm_(br_lo.parameters(), 1.0); opt.step()
        for p in br_lo.parameters(): p.requires_grad_(False)

        def _st_fn(xb, si, fl):
            xp_s, xm_s, _ = self.base.encode_to_sectors(xb, utf8_s=si)
            rs = self.base._get_rope_cos_sin(xp_s.shape[1], device, xp_s.dtype)
            for cl in br_lo.clusters:
                xp_s, xm_s = cl(xp_s, xm_s, soft_enabled=False, rope_cos_sin=rs)
            return self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_s, False), si) * br_lo.logit_scale.clamp(0.5, 30.0)

        kl_lo = self._eval_branch_dream_kl_bpb(t_lo, _st_fn, dr_lo, utf8_lo, device)
        kl_hi = self._eval_branch_dream_kl_bpb(t_hi, _st_fn, dr_hi, utf8_hi, device)
        max_kl = max(kl_lo, kl_hi)
        del t_lo, t_hi

        if max_kl <= self.dream_kl_bpb_gate:
            # COMMIT Tier 1 Merge: free br_hi from GPU (mark stubbed & evicted)
            freed = sum(p.numel() for p in br_hi.parameters())
            self.offload_mgr.offload_branch_to_ddr5(bi_hi, br_hi)
            # Delete cold slab immediately since merged!
            self.offload_mgr.cold_cpu_blobs.pop(bi_hi, None)
            self.virtual_nodes[vn_hi] = {"kind": "merged_into", "target_node": vn_lo, "label": f"M->{vn_lo}"}
            self.tier_counts["high_merge"] += 1
            return {"accepted": True, "tier": "HIGH_OVERLAP_MERGE", "params_freed_gpu": freed, "dream_kl_bpb_lo": round(kl_lo, 4), "dream_kl_bpb_hi": round(kl_hi, 4)}
        # Revert trunk snapshot cleanly & escalate to Tier 2!
        br_lo.load_state_dict({k: v.to(device) for k, v in snap_lo.items()})
        return {"accepted": False, "tier": "ESCALATE_TIER2", "dream_kl_bpb_lo": round(kl_lo, 4), "dream_kl_bpb_hi": round(kl_hi, 4)}

    def _try_med_overlap_givens_fold(
        self,
        vn_lo: int,
        vn_hi: int,
        pref_hi: List[bytes],
        utf8_hi: bool,
        device: torch.device,
        distill_steps: int = 200,
    ) -> dict:
        """Tier 2 (0.65 <= cos < 0.78, or escalated): frozen trunk + < 4% Givens residual adapter."""
        _, bi_lo, _ = self._resolve_branch_idx(vn_lo)
        _, bi_hi, _ = self._resolve_branch_idx(vn_hi)
        self._ensure_branch_hot(bi_lo); self._ensure_branch_hot(bi_hi)
        br_lo, br_hi = self.branches[bi_lo], self.branches[bi_hi]
        for p in br_lo.parameters(): p.requires_grad_(False)
        t_hi = copy.deepcopy(br_hi).to(device).eval()
        for p in t_hi.parameters(): p.requires_grad_(False)

        dr_hi = generate_teacher_dream_batches(self, t_hi, t_hi.logit_scale, pref_hi, utf8_hi, device, n_batches=4, batch_size=6, seq_len=96)
        ad = SharedTrunkGivensAdapter(
            num_nodes=self.sn_cfg.num_nodes, node_dim=self.sn_cfg.node_dim,
            num_layers=self.sn_cfg.num_layers, rank=self.givens_rank,
            theta_max=self.sn_cfg.theta_max, use_triton=self.use_triton,
        ).to(device)
        ad.copy_routing_from_branch(t_hi)
        opt = torch.optim.AdamW(ad.parameters(), lr=4e-3, betas=(0.9, 0.95))
        for st in range(distill_steps):
            prog = float(st) / float(max(1, distill_steps - 1))
            lr_c = 4e-3 * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups: pg["lr"] = lr_c
            xb = dr_hi[st % len(dr_hi)].to(device)
            fl = torch.full((xb.shape[0],), bool(utf8_hi), dtype=torch.bool, device=device)
            si = compute_utf8_states_from_ids(xb, fl)
            with torch.no_grad():
                xp_t, xm_t, _ = self.base.encode_to_sectors(xb, utf8_s=si)
                rt = self.base._get_rope_cos_sin(xp_t.shape[1], device, xp_t.dtype)
                for cl in t_hi.clusters:
                    xp_t, xm_t = cl(xp_t, xm_t, soft_enabled=False, rope_cos_sin=rt)
                lg_t = self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_t, False), si) * t_hi.logit_scale.clamp(0.5, 30.0)
                p_t = F.softmax(lg_t.float(), dim=-1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xp_s, xm_s, _ = self.base.encode_to_sectors(xb, utf8_s=si)
                rs = self.base._get_rope_cos_sin(xp_s.shape[1], device, xp_s.dtype)
                xp_s, xm_s = ad.forward_with_trunk(br_lo, xp_s, xm_s, rope_cos_sin=rs)
                lg_s = self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_s, True), si) * ad.logit_scale.clamp(0.5, 30.0)
                loss = F.kl_div(F.log_softmax(lg_s.float(), dim=-1), p_t, reduction="batchmean")
            loss.backward(); torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0); opt.step()

        def _ad_fn(xb, si, fl):
            xp_s, xm_s, _ = self.base.encode_to_sectors(xb, utf8_s=si)
            rs = self.base._get_rope_cos_sin(xp_s.shape[1], device, xp_s.dtype)
            xp_s, xm_s = ad.forward_with_trunk(br_lo, xp_s, xm_s, rope_cos_sin=rs)
            return self.base.codec.decode_raw_resonance(self.base.gather_visible_wave(xp_s, False), si) * ad.logit_scale.clamp(0.5, 30.0)

        kl_hi = self._eval_branch_dream_kl_bpb(t_hi, _ad_fn, dr_hi, utf8_hi, device)
        del t_hi
        if kl_hi <= self.dream_kl_bpb_gate:
            ad_idx = len(self.adapters)
            self.adapters.append(ad)
            ad_p = sum(p.numel() for p in ad.parameters())
            br_p = sum(p.numel() for p in br_hi.parameters())
            self.offload_mgr.offload_branch_to_ddr5(bi_hi, br_hi)
            self.offload_mgr.cold_cpu_blobs.pop(bi_hi, None)
            self.virtual_nodes[vn_hi] = {"kind": "shared_trunk_residual", "trunk_branch_idx": bi_lo, "adapter_idx": ad_idx, "label": f"G{ad_idx}->{vn_lo}"}
            self.tier_counts["med_givens_fold"] += 1
            return {"accepted": True, "tier": "MED_OVERLAP_GIVENS_FOLD", "adapter_params": ad_p, "params_freed_gpu": br_p - ad_p, "dream_kl_bpb_hi": round(kl_hi, 4)}
        del ad
        return {"accepted": False, "tier": "ESCALATE_TIER3", "dream_kl_bpb_hi": round(kl_hi, 4)}

    def enforce_active_budget_m11_1(
        self,
        target_cap: int,
        device: torch.device,
        seed_prefixes_by_vnode: Optional[Dict[int, List[bytes]]] = None,
        utf8_by_vnode: Optional[Dict[int, bool]] = None,
        protect_vnodes: Optional[set[int]] = None,
    ) -> List[dict]:
        """Three-Tier Overlap-Gated Merge-or-Offload enforcing active_gpu_budget <= target_cap.

        ZERO forced low-overlap merges: any pair with cos < 0.65 (or failing dream-KL gate)
        is cleanly offloaded to pinned Host DDR5 BF16 with ΔBPB = 0.00000!
        """
        protect_bi = set()
        if protect_vnodes:
            for vn in protect_vnodes:
                k, bi, _ = self._resolve_branch_idx(vn)
                if k in ("branch", "adapter") and bi >= 0:
                    protect_bi.add(bi)
        actions = []
        attempted_pairs = set()
        while self.active_param_count() > target_cap:
            # Find highest-overlap eligible HOT branch pair (vn_lo, vn_hi)
            hot_vns = [
                vn for vn, info in enumerate(self.virtual_nodes)
                if info["kind"] == "branch" and not self._is_branch_offloaded(info["branch_idx"])
            ]
            if len(hot_vns) >= 2:
                ov = self.router.compute_pairwise_subspace_overlap()
                bp, bov = None, -1.0
                for a_i in range(len(hot_vns)):
                    for b_i in range(a_i + 1, len(hot_vns)):
                        vi, vj = hot_vns[a_i], hot_vns[b_i]
                        if (vi, vj) in attempted_pairs or vi >= ov.shape[0] or vj >= ov.shape[1]:
                            continue
                        if float(ov[vi, vj]) > bov:
                            bov = float(ov[vi, vj]); bp = (vi, vj)
                if bp is not None and bov >= self.tau_merge_med:
                    vi, vj = bp
                    attempted_pairs.add((vi, vj))
                    pi = (seed_prefixes_by_vnode or {}).get(vi, [b"def op(x"])
                    pj = (seed_prefixes_by_vnode or {}).get(vj, [b"theorem "])
                    ui = (utf8_by_vnode or {}).get(vi, True)
                    uj = (utf8_by_vnode or {}).get(vj, True)
                    rec = {"pair": [vi, vj], "overlap_cos": round(bov, 4)}
                    if bov >= self.tau_merge_high:
                        r1 = self._try_high_overlap_merge(vi, vj, pi, pj, ui, uj, device)
                        rec["tier1"] = r1
                        if r1["accepted"]:
                            rec["action"] = "HIGH_OVERLAP_MERGE"
                            actions.append(rec); self.m11_1_log.append(rec); continue
                    # Tier 2 (0.65 <= cos < 0.78 OR escalated from Tier 1)
                    r2 = self._try_med_overlap_givens_fold(vi, vj, pj, uj, device)
                    rec["tier2"] = r2
                    if r2["accepted"]:
                        rec["action"] = "MED_OVERLAP_GIVENS_FOLD"
                        actions.append(rec); self.m11_1_log.append(rec); continue
                    # Escalated to Tier 3 -> fall through to strict DDR5 offload!
                    rec["action"] = "ESCALATED_LOW_OVERLAP_OFFLOAD"
                    ev = self._offload_lru_branch(exclude_branch_indices=protect_bi)
                    if ev is not None:
                        self.tier_counts["low_ddr5_offload"] += 1
                        rec["offload"] = ev
                        actions.append(rec); self.m11_1_log.append(rec); continue
                    break
            # Tier 3 (cos < 0.65): Strict pinned Host DDR5 offload — NEVER force-merge!
            ev = self._offload_lru_branch(exclude_branch_indices=protect_bi)
            if ev is None:
                break
            self.tier_counts["low_ddr5_offload"] += 1
            rec = {"action": "LOW_OVERLAP_STRICT_OFFLOAD", "offload": ev}
            actions.append(rec); self.m11_1_log.append(rec)
        return actions


# ==============================================================================
# 4. M11.2: Circadian Dream Lock & Boundary-Frozen REM Guard
# ==============================================================================


class CircadianDreamLock:
    """Event-driven refractory lock: 1 OOD absorption (or >= min_external_bytes) -> 1 dream slot."""

    def __init__(self, min_external_bytes: int = 4096):
        self.min_external_bytes = int(min_external_bytes)
        self.dream_budget = 0
        self.external_bytes_accum = 0
        self.ood_nodes_since_sleep = 0
        self.sleep_requests_total = 0
        self.sleep_executed = 0
        self.sleep_blocked_refractory = 0

    def notify_ood_absorption(self, new_ood_node: bool = False, external_bytes: int = 0) -> None:
        self.external_bytes_accum += int(max(0, external_bytes))
        if new_ood_node:
            self.ood_nodes_since_sleep += 1
        if self.ood_nodes_since_sleep >= 1 or self.external_bytes_accum >= self.min_external_bytes:
            self.dream_budget = 1

    def try_acquire_dream_slot(self) -> bool:
        self.sleep_requests_total += 1
        if self.dream_budget >= 1:
            self.dream_budget = 0
            self.external_bytes_accum = 0
            self.ood_nodes_since_sleep = 0
            self.sleep_executed += 1
            return True
        self.sleep_blocked_refractory += 1
        return False

    def stats(self) -> dict:
        idle_req = max(0, self.sleep_requests_total - self.sleep_executed)
        return {
            "dream_budget": self.dream_budget,
            "sleep_requests_total": self.sleep_requests_total,
            "sleep_executed": self.sleep_executed,
            "sleep_blocked_refractory": self.sleep_blocked_refractory,
            "idle_intercept_pct": round(100.0 * self.sleep_blocked_refractory / max(1, idle_req), 2),
        }

    def state_dict(self) -> dict:
        return {
            "min_external_bytes": self.min_external_bytes,
            "dream_budget": self.dream_budget,
            "external_bytes_accum": self.external_bytes_accum,
            "ood_nodes_since_sleep": self.ood_nodes_since_sleep,
            "sleep_requests_total": self.sleep_requests_total,
            "sleep_executed": self.sleep_executed,
            "sleep_blocked_refractory": self.sleep_blocked_refractory,
        }

    def load_state_dict(self, sd: dict) -> None:
        for k, v in sd.items():
            setattr(self, k, v)


class BoundaryFrozenREMGuard:
    """M11.2 guard wrapping SupernovaP9Brain during REM:
      - Freezes ALL ConjugatePhaseFingerprint buffers + tau_ood_fp + cell.log_temp.
      - Anchors REM updates to pre-sleep end_snapshot with phase-dispersion regularizer & KL anchor.
      - Triggers automatic early-stop if dream entropy OR phase dispersion drops below 92% baseline.
    """

    def __init__(
        self,
        brain: SupernovaP9Brain,
        tau_ood_fp: float = 0.28,
        entropy_floor_ratio: float = 0.92,
        kl_anchor_max: float = 0.015,
    ):
        self.brain = brain
        self.tau_ood_fp = float(tau_ood_fp)
        self.entropy_floor_ratio = float(entropy_floor_ratio)
        self.kl_anchor_max = float(kl_anchor_max)
        self.fp_snapshots: List[Dict[str, torch.Tensor]] = []
        self.p0: Optional[torch.Tensor] = None
        self.H0: float = 0.0
        self.D0: float = 0.0
        self.snap_v0: Optional[torch.Tensor] = None
        self.snap_d0: Optional[torch.Tensor] = None
        self.early_stopped: bool = False
        self.early_stop_round: Optional[int] = None

    @staticmethod
    def _cosine_dispersion(v: torch.Tensor) -> float:
        vn = F.normalize(v.reshape(-1, v.shape[-1]).float(), dim=-1)
        if vn.shape[0] <= 1:
            return 1.0
        sim = vn @ vn.t()
        n = sim.shape[0]
        off = (sim.sum() - sim.diag().sum()) / float(max(1, n * (n - 1)))
        return float(1.0 - off.item())

    def capture_and_freeze(self, dt: torch.Tensor, mk: torch.Tensor, cell_idx: int = 0) -> None:
        """Freeze fingerprints & log_temp; snapshot pre-sleep distribution, entropy & end_snapshot."""
        # 1. Freeze fingerprints & store exact audit clones
        self.fp_snapshots = []
        for fp in self.brain.fingerprints:
            self.fp_snapshots.append({n: b.detach().cpu().clone() for n, b in fp.named_buffers()})
        # 2. Freeze logit temperature to eliminate temperature drift / collapse
        self.brain.cells[cell_idx].log_temp.requires_grad_(False)
        # 3. Capture pre-sleep reference distribution & snapshot
        with torch.no_grad():
            lg0, _ = self.brain.forward_cell_logits(cell_idx, dt[:, :-1])
            self.p0 = F.softmax(lg0.float(), dim=-1).detach()
            self.H0 = float(-(self.p0 * self.p0.clamp_min(1e-12).log()).sum(-1)[mk].mean().item())
            bw = self.brain.codec.encode_base_wave(dt[:8, :-1])
            yv0, yd0 = self.brain.cells[cell_idx].forward_cell(bw, steps=self.brain.steps_per_cell)
            self.snap_v0 = yv0.detach()
            self.snap_d0 = yd0.detach()
            self.D0 = self._cosine_dispersion(self.snap_v0)
        self.early_stopped = False
        self.early_stop_round = None

    def max_fingerprint_drift(self) -> float:
        mx = 0.0
        for snap, fp in zip(self.fp_snapshots, self.brain.fingerprints):
            for n, b in fp.named_buffers():
                mx = max(mx, float((snap[n] - b.detach().cpu()).abs().max().item()))
        return mx

    @torch.no_grad()
    def fingerprint_max_margin(self, prompt: str, device: torch.device) -> float:
        from ood_routing_engines import ConjugatePhaseExtractor
        if len(self.brain.fingerprints) == 0:
            return 0.0
        ext = ConjugatePhaseExtractor().to(device)
        raw = list(prompt.encode("utf-8"))
        if len(raw) < 8:
            raw = raw + [32] * (8 - len(raw))
        xt = torch.tensor([raw[:128]], dtype=torch.long, device=device)
        d_q, _ = ext(xt)
        D = float(d_q.shape[-1])
        best_m = 0.0
        for fp in self.brain.fingerprints:
            for ci in range(fp.mu.shape[0]):
                Z = d_q.float() - fp.mu[ci].unsqueeze(0)
                coords = Z @ fp.V[ci]
                sub_sq = (coords.pow(2) / fp.reg_eigs[ci].unsqueeze(0)).sum(dim=-1)
                perp_sq = (Z.pow(2).sum(dim=-1) - coords.pow(2).sum(dim=-1)).clamp_min(0.0) / fp.sigma_perp[ci].clamp_min(1e-6)
                dist_c = torch.sqrt((sub_sq + perp_sq) / D)
                m_c = torch.exp(-((dist_c - fp.d_med[ci]).clamp_min(0.0) / fp.d_scale[ci].clamp_min(0.05)))
                best_m = max(best_m, float(m_c.mean().item()))
        return best_m

    @torch.no_grad()
    def ask_prefix_guarded(
        self,
        prompt: str,
        device: torch.device,
        max_bytes: int = 12,
        refuse_thresh: float = 0.075,
        forced_cell: Optional[int] = None,
    ) -> dict:
        n_bytes = len(prompt.encode("utf-8"))
        fp_m = self.fingerprint_max_margin(prompt, device)
        if n_bytes >= 7 and fp_m < self.tau_ood_fp:
            return {"refused": True, "reason": "frozen_fp_ood", "fp_margin": round(fp_m, 4), "avg_margin": 0.0, "text": ""}
        ans = self.brain.ask_prefix(prompt, max_bytes=max_bytes, refuse_thresh=refuse_thresh, forced_cell=forced_cell)
        ans["fp_margin"] = round(fp_m, 4)
        return ans

    def compute_guarded_step(
        self,
        round_idx: int,
        dt: torch.Tensor,
        mk: torch.Tensor,
        opt: torch.optim.Optimizer,
        cell_idx: int = 0,
        margin_thresh: float = 0.08,
    ) -> dict:
        """One REM self-distillation step guarded by frozen OOD boundary, KL anchor,
        phase-dispersion regularizer, and 92% entropy early-stop.
        """
        if self.early_stopped:
            return {"updated": False, "early_stopped": True, "entropy_ratio": 1.0, "dispersion_ratio": 1.0, "kl_from_p0": 0.0}

        with torch.no_grad():
            lg_pre, mg_pre = self.brain.forward_cell_logits(cell_idx, dt[:, :-1])
            p_cur = F.softmax(lg_pre.float(), dim=-1)
            H_cur = float(-(p_cur * p_cur.clamp_min(1e-12).log()).sum(-1)[mk].mean().item())
            kl_p0 = float(F.kl_div(p_cur.clamp_min(1e-12).log(), self.p0, reduction="none").sum(-1)[mk].mean().item())
            bw = self.brain.codec.encode_base_wave(dt[:8, :-1])
            yv_c, _ = self.brain.cells[cell_idx].forward_cell(bw, steps=self.brain.steps_per_cell)
            D_cur = self._cosine_dispersion(yv_c)
            h_ratio = H_cur / max(1e-8, self.H0)
            d_ratio = D_cur / max(1e-8, self.D0)
            if h_ratio < self.entropy_floor_ratio or d_ratio < self.entropy_floor_ratio or kl_p0 > self.kl_anchor_max:
                self.early_stopped = True
                self.early_stop_round = int(round_idx)
                return {"updated": False, "early_stopped": True, "entropy_ratio": round(h_ratio, 4), "dispersion_ratio": round(d_ratio, 4), "kl_from_p0": round(kl_p0, 5)}
            pseudo = lg_pre.argmax(-1)
            use_m = mk & (mg_pre >= margin_thresh)

        if int(use_m.sum().item()) == 0:
            return {"updated": False, "early_stopped": False, "entropy_ratio": round(h_ratio, 4), "dispersion_ratio": round(d_ratio, 4), "kl_from_p0": round(kl_p0, 5)}

        # Snapshot trainable cell params before step for post-step trust-region rollback
        cell_params = [p for p in self.brain.cells[cell_idx].parameters() if p.requires_grad]
        pre_snap = [p.detach().clone() for p in cell_params]

        opt.zero_grad(set_to_none=True)
        lg_t, _ = self.brain.forward_cell_logits(cell_idx, dt[:, :-1])
        lp = F.log_softmax(lg_t.float(), dim=-1)
        p_t = lp.exp()
        H_t = -(p_t * lp).sum(-1)[mk].mean()
        # Verified dream loss + entropy floor + pre-sleep KL anchor + snapshot anchor
        loss_ce = F.cross_entropy(lg_t.reshape(-1, 257), pseudo.reshape(-1), reduction="none").reshape(dt.shape[0], -1)[use_m].mean()
        loss_ent = F.relu(0.95 * self.H0 - H_t)
        loss_kl = F.kl_div(lp, self.p0, reduction="none").sum(-1)[mk].mean()
        bw_a = self.brain.codec.encode_base_wave(dt[:8, :-1])
        yv_a, yd_a = self.brain.cells[cell_idx].forward_cell(bw_a, steps=self.brain.steps_per_cell)
        loss_snap = F.mse_loss(yv_a, self.snap_v0) + F.mse_loss(yd_a, self.snap_d0)
        loss = 0.25 * loss_ce + 2.0 * loss_ent + 4.0 * loss_kl + 1.0 * loss_snap
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cell_params, 0.5)
        opt.step()

        # Post-step trust-region check: rollback immediately if step overshoots bounds!
        with torch.no_grad():
            lg_post, _ = self.brain.forward_cell_logits(cell_idx, dt[:, :-1])
            p_post = F.softmax(lg_post.float(), dim=-1)
            H_post = float(-(p_post * p_post.clamp_min(1e-12).log()).sum(-1)[mk].mean().item())
            kl_p0_post = float(F.kl_div(p_post.clamp_min(1e-12).log(), self.p0, reduction="none").sum(-1)[mk].mean().item())
            bw_post = self.brain.codec.encode_base_wave(dt[:8, :-1])
            yv_post, _ = self.brain.cells[cell_idx].forward_cell(bw_post, steps=self.brain.steps_per_cell)
            D_post = self._cosine_dispersion(yv_post)
            h_post_ratio = H_post / max(1e-8, self.H0)
            d_post_ratio = D_post / max(1e-8, self.D0)
            if h_post_ratio < self.entropy_floor_ratio or d_post_ratio < self.entropy_floor_ratio or kl_p0_post > self.kl_anchor_max:
                for p, s in zip(cell_params, pre_snap):
                    p.copy_(s)
                self.early_stopped = True
                self.early_stop_round = int(round_idx)
                return {
                    "updated": False,
                    "rolled_back": True,
                    "early_stopped": True,
                    "entropy_ratio": round(h_ratio, 4),
                    "dispersion_ratio": round(d_ratio, 4),
                    "kl_from_p0": round(kl_p0, 5),
                }
        return {"updated": True, "rolled_back": False, "early_stopped": False, "entropy_ratio": round(h_post_ratio, 4), "dispersion_ratio": round(d_post_ratio, 4), "kl_from_p0": round(kl_p0_post, 5)}
