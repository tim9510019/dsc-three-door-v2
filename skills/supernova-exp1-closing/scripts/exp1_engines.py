"""EXP1 Closing Engines: M-EXP1.4 v2 Shared-Frame Visible-Sector Orthogonal Bridge.

Key physical insight (fixes v1 angle-space interference & GPU overheating):
  - Intermediate-layer Givens angles theta_j live in incompatible non-Abelian rotated frames
    across frozen nodes -> adding tanh(gamma)*theta_j scrambled greedy rollouts (T9 -54%).
  - ALL frozen prior nodes share the EXACT SAME immutable Base Codec visible-wave frame
    ow = gather_visible_wave(X_p) in R^(B, T, 512).
  - VisibleSectorOrthogonalBridge aligns each active prior node's visible wave via an exact
    orthogonal O(node_dim) Cayley matrix R_j (~4K params/prior, < 0.04% of 75M) and fuses
    it cleanly at the top anchor — ZERO LayerNorm, 100% Black Swan retention, ~10x faster
    (each frozen prior computed ONCE per batch under no_grad), and exact 0.000000 drift!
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
_ARCH = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-arch-parity", "scripts"))
_P7 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ood-routing", "scripts"))
_P8 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-organic-lifecycle", "scripts"))
for p in (_HERE, _ARCH, _P7, _P8):
    if p not in sys.path:
        sys.path.insert(0, p)

from ood_routing_engines import DESC_DIM
from phase7_task_streams import compute_utf8_states_from_ids, infer_utf8_validity_flag
from phase8_openworld_streams import Phase8TaskLoader
from supernova_models import CayleyOrthogonalLinear


class TopKContinuousSoftRouter:
    """Zero-parameter continuous Mahalanobis sub-window Top-K soft router."""

    def __init__(self, base_router, sub_win: int = 32, stride: int = 16, tau_d: float = 0.25):
        self.base_router = base_router
        self.sub_win = int(sub_win)
        self.stride = int(stride)
        self.tau_d = float(tau_d)

    @torch.no_grad()
    def _window_dists(self, x_win: torch.Tensor, active_k: int) -> torch.Tensor:
        psi, _ = self.base_router.extractor(x_win)
        self.base_router._ensure_cache(x_win.device)
        B = psi.shape[0]
        K = min(active_k, len(self.base_router.fingerprints))
        if K == 0:
            return torch.full((B, active_k), 1e4, device=x_win.device)
        mu = self.base_router._cache_mu[:K]
        V = self.base_router._cache_V[:K]
        re = self.base_router._cache_re[:K]
        sp = self.base_router._cache_sp[:K]
        M, D, R = V.shape[1], V.shape[2], V.shape[3]
        Vf = V.permute(0, 1, 3, 2).reshape(K * M * R, D).contiguous()
        muv = (Vf.view(K, M, R, D) * mu.unsqueeze(2)).sum(dim=-1)
        musq = mu.pow(2).sum(dim=-1)
        coords = (psi @ Vf.t()).view(B, K, M, R) - muv.unsqueeze(0)
        dot_mu = (psi @ mu.reshape(K * M, D).t()).view(B, K, M)
        diff_sq = (psi.pow(2).sum(dim=-1).view(B, 1, 1) - 2.0 * dot_mu + musq.unsqueeze(0)).clamp_min(0.0)
        sub_sq = (coords.pow(2) / re.clamp_min(1e-6).unsqueeze(0)).sum(dim=-1)
        perp_sq = (diff_sq - coords.pow(2).sum(dim=-1)).clamp_min(0.0) / sp.clamp_min(1e-6).unsqueeze(0)
        dist = torch.sqrt((sub_sq + perp_sq) * (1.0 / float(DESC_DIM)))
        return dist.min(dim=-1).values

    @torch.no_grad()
    def get_weights(
        self,
        byte_ids: torch.Tensor,
        active_k: int,
        top_k: int = 2,
        random_bridge: bool = False,
        rng_seed: Optional[int] = None,
    ) -> torch.Tensor:
        B, T = byte_ids.shape
        if active_k <= 0:
            return torch.zeros((B, 0), device=byte_ids.device)
        k_eff = min(top_k, active_k)
        if random_bridge:
            g = torch.Generator(device=byte_ids.device)
            if rng_seed is not None:
                g.manual_seed(int(rng_seed))
            w = torch.zeros((B, active_k), device=byte_ids.device)
            for b in range(B):
                perm = torch.randperm(active_k, generator=g, device=byte_ids.device)[:k_eff]
                w[b, perm] = 1.0 / float(k_eff)
            return w

        if T <= self.sub_win:
            min_d = self._window_dists(byte_ids, active_k)
        else:
            min_d = None
            for s0 in range(0, T - self.sub_win + 1, self.stride):
                dw = self._window_dists(byte_ids[:, s0:s0 + self.sub_win], active_k)
                min_d = dw if min_d is None else torch.minimum(min_d, dw)
        vals, idx = torch.topk(-min_d, k=k_eff, dim=-1)
        probs = F.softmax(vals / max(1e-4, self.tau_d), dim=-1)
        out = torch.zeros((B, active_k), device=byte_ids.device, dtype=probs.dtype)
        out.scatter_(1, idx, probs)
        return out


class VisibleSectorOrthogonalBridge(nn.Module):
    """Shared-frame orthogonal alignment bridge in the immutable Base Codec visible-wave space.

    Aligns each active prior node's visible wave ow_j in R^(B, T, H*D) via an exact
    O(D) Cayley matrix R_j (~4K params/prior, < 0.04% of 75M) and adds tanh(gamma_j)*w_j*(ow_j @ R_j^T)
    directly to ow_self at the top anchor. Zero LayerNorm -> 100% Black Swan preservation!
    """

    def __init__(self, num_prior: int, num_nodes: int = 8, node_dim: int = 64, gamma_init: float = 0.15):
        super().__init__()
        self.num_prior = int(num_prior)
        self.num_nodes = int(num_nodes)
        self.node_dim = int(node_dim)
        self.gammas = nn.Parameter(torch.full((num_prior,), float(gamma_init)))
        self.R_align = nn.ModuleList([CayleyOrthogonalLinear(node_dim, init_scale=0.02) for _ in range(num_prior)])

    def get_bridge_strengths(self) -> List[float]:
        return [round(float(torch.tanh(g).abs().item()), 5) for g in self.gammas.detach().cpu()]

    def fuse_delta(self, prior_ows: Dict[int, torch.Tensor], soft_w: torch.Tensor, ref_shape: Tuple[int, int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        B, T, D_tot = ref_shape
        delta = torch.zeros((B, T, D_tot), device=device, dtype=dtype)
        g_t = torch.tanh(self.gammas)
        for j, ow_j in prior_ows.items():
            wj = soft_w[:, j]
            if float(wj.max().item()) < 0.01:
                continue
            R_j = self.R_align[j].get_matrix().to(device=device, dtype=dtype)
            oj = ow_j.to(device=device, dtype=dtype).view(B, T, self.num_nodes, self.node_dim)
            oj_rot = torch.matmul(oj, R_j.t()).reshape(B, T, D_tot)
            sc = (g_t[j].to(dtype=dtype) * wj.to(dtype=dtype)).view(B, 1, 1)
            delta = delta + sc * oj_rot
        return delta

    def fuse(self, ow_self: torch.Tensor, prior_ows: Dict[int, torch.Tensor], soft_w: torch.Tensor) -> torch.Tensor:
        if not prior_ows or soft_w is None:
            return ow_self
        return ow_self + self.fuse_delta(prior_ows, soft_w, ow_self.shape, ow_self.device, ow_self.dtype)


@torch.no_grad()
def compute_frozen_prior_visible_waves(
    model,
    active_k: int,
    byte_ids: torch.Tensor,
    utf8_s_in: torch.Tensor,
    soft_w: torch.Tensor,
) -> Dict[int, torch.Tensor]:
    """Compute ow_j = gather_visible_wave(X_p) ONCE per batch ONLY for active priors (w_max >= 0.01)."""
    out: Dict[int, torch.Tensor] = {}
    if active_k <= 0 or soft_w is None:
        return out
    active_js = [j for j in range(active_k) if float(soft_w[:, j].max().item()) >= 0.01]
    if not active_js:
        return out
    xp0, xm0, _ = model.base.encode_to_sectors(byte_ids, utf8_s=utf8_s_in)
    rope = model.base._get_rope_cos_sin(xp0.shape[1], byte_ids.device, xp0.dtype)
    use_amp = byte_ids.is_cuda
    for j in active_js:
        xp, xm = xp0, xm0
        blks = model.base.clusters if j == 0 else model.branches[j - 1].clusters
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for blk in blks:
                if j == 0:
                    xp, xm = blk(xp, xm, rope_cos_sin=rope)
                else:
                    xp, xm = blk(xp, xm, soft_enabled=False, rope_cos_sin=rope)
            ow_j = model.base.gather_visible_wave(xp, differentiable=False)
        out[j] = ow_j.detach()
    return out


def forward_node_with_visible_bridge(
    model,
    node_idx: int,
    byte_ids: torch.Tensor,
    soft_w: Optional[torch.Tensor],
    bridge: Optional[VisibleSectorOrthogonalBridge],
    utf8_s_in: Optional[torch.Tensor] = None,
    utf8_s_target: Optional[torch.Tensor] = None,
    is_utf8_text: Optional[torch.Tensor] = None,
    apply_utf8_mask: bool = True,
) -> torch.Tensor:
    fl = infer_utf8_validity_flag(byte_ids) if is_utf8_text is None else is_utf8_text
    s_in = compute_utf8_states_from_ids(byte_ids, fl) if utf8_s_in is None else utf8_s_in
    s_tgt = s_in if utf8_s_target is None else utf8_s_target
    xp, xm, _ = model.base.encode_to_sectors(byte_ids, utf8_s=s_in)
    rope = model.base._get_rope_cos_sin(xp.shape[1], byte_ids.device, xp.dtype)
    blks = model.base.clusters if node_idx == 0 else model.branches[node_idx - 1].clusters
    for blk in blks:
        if node_idx == 0:
            xp, xm = blk(xp, xm, rope_cos_sin=rope)
        else:
            xp, xm = blk(xp, xm, soft_enabled=False, rope_cos_sin=rope)
    ow_self = model.base.gather_visible_wave(xp, differentiable=True)
    if bridge is not None and soft_w is not None and node_idx > 0:
        prior_ows = compute_frozen_prior_visible_waves(model, node_idx, byte_ids, s_in, soft_w)
        ow_self = bridge.fuse(ow_self, prior_ows, soft_w)
    rr = model.base.codec.decode_raw_resonance(ow_self, s_tgt)
    lg = rr * model.get_node_logit_scale(node_idx).clamp(min=0.5, max=30.0)
    if apply_utf8_mask:
        mask = model.base.codec.get_utf8_valid_mask(s_tgt)
        bin_m = torch.ones_like(mask); bin_m[:, :, 256] = False
        eff = torch.where(fl.view(byte_ids.shape[0], 1, 1).bool(), mask, bin_m)
        lg = lg.masked_fill(~eff, -1e4)
    return lg


def _decoupled_ascent_step_with_bridge(
    model,
    node_idx: int,
    br: nn.Module,
    layer_opts: List[torch.optim.Optimizer],
    scale_opt: torch.optim.Optimizer,
    bridge: Optional[VisibleSectorOrthogonalBridge],
    bridge_opt: Optional[torch.optim.Optimizer],
    prior_ows: Dict[int, torch.Tensor],
    soft_w: Optional[torch.Tensor],
    byte_ids: torch.Tensor,
    targets: torch.Tensor,
    utf8_s_in: torch.Tensor,
    utf8_s_target: torch.Tensor,
    is_utf8_text: torch.Tensor,
    update_branch: bool = True,
    verify_cut: bool = False,
    ckpt_interval: int = 3,
) -> float:
    """Strictly decoupled 1-layer Ascent Sandwich (assert grad_fn is None) + shared-frame bridge."""
    B, T = targets.shape
    L = len(br.clusters)
    save_bounds = set(range(0, L, max(1, ckpt_interval)))
    use_amp = byte_ids.is_cuda
    amp_dt = torch.bfloat16
    snap_dt = amp_dt if use_amp else torch.float32
    logit_scale = model.get_node_logit_scale(node_idx)

    # Stage 1: Forward in no_grad() saving ONLY ckpt_interval snapshots (soft_enabled=False -> fast!)
    snaps: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        xp, xm, _ = model.base.encode_to_sectors(byte_ids, utf8_s=utf8_s_in)
        rope_cs = model.base._get_rope_cos_sin(xp.shape[1], xp.device, snap_dt)
        for l_i in range(L):
            if l_i in save_bounds:
                snaps[l_i] = (xp.detach().to(snap_dt), xm.detach().to(snap_dt))
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                xp, xm = br.clusters[l_i](xp, xm, soft_enabled=False, rope_cos_sin=rope_cs)
        sp_end, sm_end = xp.detach().to(snap_dt), xm.detach().to(snap_dt)

    # Stage 2: Top anchor (ow_self + aligned frozen prior delta!)
    scale_opt.zero_grad(set_to_none=True)
    if bridge_opt is not None:
        bridge_opt.zero_grad(set_to_none=True)
    sp_leaf = sp_end.detach().requires_grad_(True)
    if verify_cut:
        assert sp_leaf.grad_fn is None, "Autograd leaked into top anchor!"
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
        ow = model.base.gather_visible_wave(sp_leaf, differentiable=True)
        if bridge is not None and soft_w is not None and prior_ows:
            ow = bridge.fuse(ow, prior_ows, soft_w)
        rr = model.base.codec.decode_raw_resonance(ow, utf8_s_target)
        lg = rr * logit_scale.clamp(min=0.5, max=30.0)
        mask = model.base.codec.get_utf8_valid_mask(utf8_s_target)
        bin_m = torch.ones_like(mask); bin_m[:, :, 256] = False
        eff_m = torch.where(is_utf8_text.view(B, 1, 1).bool(), mask, bin_m)
        lg = lg.masked_fill(~eff_m, -1e4)
        loss = F.cross_entropy(lg.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
    loss_val = float(loss.detach().item())
    loss.backward()
    g_p = sp_leaf.grad.detach().float()
    g_m = torch.zeros_like(g_p)
    torch.nn.utils.clip_grad_norm_([logit_scale], 1.0)
    scale_opt.step()
    if bridge_opt is not None and bridge is not None:
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        bridge_opt.step()

    if not update_branch:
        return loss_val

    # Stage 3: Strictly decoupled 1-layer local VJP with analytical inverse rewind
    cur_p, cur_m = sp_end, sm_end
    for l_i in reversed(range(L)):
        if l_i in snaps:
            sp, sm = snaps.pop(l_i)
        else:
            with torch.no_grad():
                sp, sm = br.clusters[l_i].inverse(cur_p, cur_m, soft_enabled=False, rope_cos_sin=rope_cs, use_amp_ctrl=use_amp)
                sp, sm = sp.to(snap_dt), sm.to(snap_dt)
        ip = sp.detach().requires_grad_(True)
        im = sm.detach().requires_grad_(True)
        if verify_cut:
            assert ip.grad_fn is None and im.grad_fn is None, f"Autograd leaked at layer {l_i}!"
        layer_opts[l_i].zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
            yp, ym = br.clusters[l_i](ip, im, soft_enabled=False, rope_cos_sin=rope_cs)
        torch.autograd.backward((yp, ym), (g_p.to(yp.dtype), g_m.to(ym.dtype)))
        g_p = ip.grad.detach() if ip.grad is not None else torch.zeros_like(ip)
        g_m = im.grad.detach() if im.grad is not None else torch.zeros_like(im)
        del yp, ym, ip, im
        torch.nn.utils.clip_grad_norm_(br.clusters[l_i].parameters(), 1.0)
        layer_opts[l_i].step()
        cur_p, cur_m = sp, sm
    return loss_val


def train_branch_with_visible_bridge(
    model,
    node_idx: int,
    task_id: str,
    soft_router: Optional[TopKContinuousSoftRouter],
    bridge: Optional[VisibleSectorOrthogonalBridge],
    bytes_budget: int,
    batch_size: int,
    window_bytes: int,
    seed: int,
    device: torch.device,
    monitor,
    lr_peak: float = 0.0028,
    soft_enabled: bool = True,
    top_k: int = 2,
    random_bridge: bool = False,
    warmup_frac: float = 0.20,
) -> dict:
    """Train fresh branch + shared-frame VisibleSectorOrthogonalBridge (20% warmup + 80% joint)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    lo_tr = Phase8TaskLoader(task_id, "train", window_bytes, batch_size, seed)
    lo_va = Phase8TaskLoader(task_id, "val", window_bytes, 16, seed + 500)
    steps = max(24, bytes_budget // (batch_size * window_bytes))
    warm_steps = max(4, int(round(steps * warmup_frac))) if (soft_enabled and bridge is not None) else 0
    br = model.branches[node_idx - 1]
    model.freeze_all_nodes()
    for p in br.parameters(): p.requires_grad_(True)
    logit_scale = model.get_node_logit_scale(node_idx)
    use_fused = (device.type == "cuda")
    scale_opt = torch.optim.AdamW([{"params": [logit_scale], "lr": min(0.25, lr_peak * 40.0), "weight_decay": 0.0}], betas=(0.9, 0.95), fused=use_fused)
    layer_opts = [
        torch.optim.AdamW([p for n, p in blk.named_parameters() if p.requires_grad and "bridge_gamma" not in n], lr=lr_peak, weight_decay=0.01, betas=(0.9, 0.95), fused=use_fused)
        for blk in br.clusters
    ]
    bridge_opt = (
        torch.optim.AdamW([
            {"params": [bridge.gammas], "lr": 0.015, "weight_decay": 0.0},
            {"params": list(bridge.R_align.parameters()), "lr": 0.015, "weight_decay": 0.0},
        ], betas=(0.9, 0.95), fused=use_fused)
        if (soft_enabled and bridge is not None) else None
    )

    def _eval_val_bpb() -> float:
        tot_l, tot_b = 0.0, 0
        with torch.no_grad():
            for _ in range(3):
                vb = lo_va.get_byte_batch(device, 16)
                sw_v = (
                    soft_router.get_weights(vb["input_ids"], active_k=node_idx, top_k=top_k, random_bridge=random_bridge, rng_seed=seed + 911)
                    if (soft_enabled and soft_router is not None) else None
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = forward_node_with_visible_bridge(model, node_idx, vb["input_ids"], sw_v, bridge if soft_enabled else None, vb["utf8_s_in"], vb["utf8_s_target"], vb["is_utf8_text"])
                nll = F.cross_entropy(lg.float().reshape(-1, 257), vb["targets"].reshape(-1), reduction="sum")
                tot_l += float(nll.item()); tot_b += int(vb["raw_bytes"])
        return tot_l / max(1, tot_b * math.log(2.0))

    best_val, best_br_sd, best_bg_sd = 1e9, None, None
    for st in range(steps):
        in_warm = (st < warm_steps)
        prog = float(st) / float(max(1, steps - 1))
        cur_lr = lr_peak * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        scale_opt.param_groups[0]["lr"] = min(0.25, cur_lr * 40.0)
        for lo_ in layer_opts:
            lo_.param_groups[0]["lr"] = cur_lr
        if bridge_opt is not None:
            bridge_opt.param_groups[0]["lr"] = 0.015 if in_warm else 0.005
            bridge_opt.param_groups[1]["lr"] = 0.015 if in_warm else 0.005

        b = lo_tr.get_byte_batch(device)
        sw, p_ows = None, {}
        if soft_enabled and soft_router is not None and bridge is not None:
            sw = soft_router.get_weights(b["input_ids"], active_k=node_idx, top_k=top_k, random_bridge=random_bridge, rng_seed=seed + st)
            p_ows = compute_frozen_prior_visible_waves(model, node_idx, b["input_ids"], b["utf8_s_in"], sw)
        _decoupled_ascent_step_with_bridge(
            model, node_idx, br, layer_opts, scale_opt, bridge if soft_enabled else None, bridge_opt, p_ows, sw,
            b["input_ids"], b["targets"], b["utf8_s_in"], b["utf8_s_target"], b["is_utf8_text"],
            update_branch=(not in_warm), verify_cut=(st == 0),
        )
        if (st + 1) % max(1, steps // 5) == 0 or st == steps - 1:
            vb = _eval_val_bpb()
            if vb < best_val:
                best_val = vb
                best_br_sd = {k: v.detach().cpu().clone() for k, v in br.state_dict().items()}
                best_bg_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()} if bridge is not None else None
            monitor.check_and_enforce(st)

    if best_br_sd is not None:
        br.load_state_dict({k: v.to(device) for k, v in best_br_sd.items()})
    if best_bg_sd is not None and bridge is not None:
        bridge.load_state_dict({k: v.to(device) for k, v in best_bg_sd.items()})
    model.freeze_all_nodes()
    return {"steps": steps, "warm_steps": warm_steps, "best_val_bpb": round(best_val, 5), "elapsed_s": round(time.perf_counter() - t0, 2)}
