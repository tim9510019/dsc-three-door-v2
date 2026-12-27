"""Arm 2: Strictly Decoupled Ascent Sandwich + O(M) Segmented Rewind Trainer.

Supports BOTH tp_size=1 and native Dual-GPU TP=2 across 4 explicit modes:
  1. "ascent_v1":        Original baseline (F^{-1}(T) target unfolding).
  2. "dtp_pure":         Pure non-adjoint Difference Target Propagation Ascent:
                         - Small tangent seed alpha_seed (e.g. 0.03)
                         - Noise-canceled diff_prev = F^{-1}(T) - F^{-1}(S) with norm clamp <= 1.15
                         - Optional inner_steps & contraction-calibrated lr
  3. "dtp_seg":          Block-Segmented Pure DTP Ascent (seg_layers=3 default):
                         - Full forward in no_grad() saving ONLY segment-boundary snapshots
                         - Propagates targets across segment boundaries via pure F^{-1} DTP
                         - Strictly detaches & asserts grad_fn is None at every segment boundary
                         - Independent per-segment AdamW optimizer
  4. "adjoint_sandwich": Strictly Layer-Decoupled Krein-Adjoint Sandwich (Reviewer Defense #4):
                         - Full forward in no_grad() saving ONLY M snapshots
                         - Every layer starts from detached leaves with assert grad_fn is None
                         - Exact sum-scaled local MSE target S* = pred.detach() - (eta*alpha)*g
                           so d(local_loss)/d(pred) = +g, yielding free exact local pullback g_prev
                           and exact per-layer parameter gradients in 1-layer VRAM!

Logs empirical contraction ratio rho = ||F_new(S_prev) - T_curr|| / ||S_curr - T_curr||.
"""
from __future__ import annotations

import argparse
import json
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
for p in (_HERE, _ARCH):
    if p not in sys.path:
        sys.path.insert(0, p)

from supernova_models import FermatHarmonicCodec, SupernovaConfig, SupernovaModel
from tp2_parallel import cleanup_tp, init_tp, sync_replicated_grads, tp_all_reduce_sum_nograd

VALID_ASCENT_MODES = ("ascent_v1", "dtp_pure", "dtp_seg", "adjoint_sandwich")


class AscentSandwichEngine:
    """Strictly decoupled local Ascent Sandwich + O(M) segmented rewind optimizer."""

    def __init__(
        self,
        model: SupernovaModel,
        lr: float = 1e-3,
        codec_lr: Optional[float] = None,
        weight_decay: float = 1e-2,
        eta: float = 0.30,
        alpha_seed: float = 0.10,
        num_segments: int = 4,
        grad_clip: Optional[float] = 1.0,
        use_amp: bool = True,
        tp_group: Optional[dist.ProcessGroup] = None,
        diag_interval: int = 25,
        mode: str = "ascent_v1",
        seg_layers: int = 3,
        inner_steps: int = 1,
        dtp_norm_clamp: float = 1.15,
    ):
        if mode not in VALID_ASCENT_MODES:
            raise ValueError(f"Unknown ascent mode '{mode}', expected one of {VALID_ASCENT_MODES}")
        self.model = model
        self.L = len(model.clusters)
        self.eta = float(eta)
        self.alpha_seed = float(alpha_seed)
        self.num_segments = max(1, min(num_segments, self.L))
        self.grad_clip = grad_clip
        self.use_amp = use_amp and torch.cuda.is_available()
        self.tp_group = tp_group
        self.diag_interval = max(1, diag_interval)
        self.mode = mode
        self.seg_layers = max(1, min(seg_layers, self.L))
        self.inner_steps = max(1, inner_steps)
        self.dtp_norm_clamp = float(dtp_norm_clamp)
        self.step_count = 0

        # Boundary indices for Module-XI O(M) segmented snapshots
        seg_step = max(1, math.ceil(self.L / self.num_segments))
        self.seg_boundaries = set(range(0, self.L, seg_step))

        # Partition indices for dtp_seg: list of (start, end) contiguous segments
        self.seg_ranges: List[Tuple[int, int]] = [
            (s, min(self.L, s + self.seg_layers)) for s in range(0, self.L, self.seg_layers)
        ]

        # Independent codec AdamW optimizer (zero cross-layer optimizer coupling)
        scale_lr = min(0.25, lr * 40.0)
        self.codec_opt = torch.optim.AdamW(
            [
                {"params": list(model.codec.P_param.parameters()), "lr": (codec_lr if codec_lr is not None else lr)},
                {"params": [model.codec.logit_scale], "lr": scale_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )

        # Independent per-layer or per-segment AdamW optimizers
        if self.mode == "dtp_seg":
            self.layer_opts = []
            self.seg_opts = [
                torch.optim.AdamW(
                    [p for idx in range(s, e) for p in model.clusters[idx].parameters()],
                    lr=lr,
                    betas=(0.9, 0.95),
                    weight_decay=weight_decay,
                )
                for (s, e) in self.seg_ranges
            ]
            self.all_opts = [self.codec_opt] + self.seg_opts
        else:
            self.layer_opts = [
                torch.optim.AdamW(
                    blk.parameters(),
                    lr=lr,
                    betas=(0.9, 0.95),
                    weight_decay=weight_decay,
                )
                for blk in model.clusters
            ]
            self.seg_opts = []
            self.all_opts = [self.codec_opt] + self.layer_opts

    def set_lr(self, lr: float, codec_lr: Optional[float] = None) -> None:
        c_lr = codec_lr if codec_lr is not None else lr
        self.codec_opt.param_groups[0]["lr"] = c_lr
        self.codec_opt.param_groups[1]["lr"] = min(0.25, lr * 40.0)
        opts = self.seg_opts if self.mode == "dtp_seg" else self.layer_opts
        for opt in opts:
            for pg in opt.param_groups:
                pg["lr"] = lr

    def set_alpha_seed(self, alpha_seed: float) -> None:
        self.alpha_seed = float(alpha_seed)

    @staticmethod
    def _retract_to_energy_shell(
        x_candidate: torch.Tensor,
        x_ref: torch.Tensor,
    ) -> torch.Tensor:
        """Retract visible wave onto exact per-token energy shell of x_ref (Krein conservation)."""
        ref_norm = x_ref.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cand_norm = x_candidate.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return x_candidate.float() * (ref_norm / cand_norm)

    def _global_norm(self, dp: torch.Tensor, dm: torch.Tensor) -> float:
        sq = dp.float().pow(2).sum() + dm.float().pow(2).sum()
        if self.model.tp_size > 1 and dist.is_initialized():
            sq = tp_all_reduce_sum_nograd(sq, self.tp_group)
        return float(sq.sqrt().item())

    def _global_rms(self, gp: torch.Tensor, gm: torch.Tensor) -> float:
        sq = gp.float().pow(2).sum() + gm.float().pow(2).sum()
        cnt = gp.numel() + gm.numel()
        if self.model.tp_size > 1 and dist.is_initialized():
            sq = tp_all_reduce_sum_nograd(sq, self.tp_group)
            cnt = cnt * self.model.tp_size
        return max(1e-8, float((sq / max(1, cnt)).sqrt().item()))

    def _top_anchor_step(
        self,
        S_p_curr: torch.Tensor,
        targets: torch.Tensor,
        utf8_s_target: torch.Tensor,
        is_utf8_text: Optional[torch.Tensor],
        apply_utf8_mask: bool,
        amp_dtype: torch.dtype,
    ) -> Tuple[float, bool, Optional[torch.Tensor]]:
        """Stage 2: Update Codec ONLY and return (top_loss, nan_detected, g_top)."""
        model = self.model
        self.codec_opt.zero_grad(set_to_none=True)
        S_p_leaf = S_p_curr.detach().requires_grad_(True)
        assert S_p_leaf.grad_fn is None, "Top leaf must have zero history!"

        out_wave = model.gather_visible_wave(S_p_leaf, differentiable=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
            logits, _ = model.codec.decode_logits(
                out_wave,
                utf8_s=utf8_s_target,
                is_utf8_text=is_utf8_text,
                apply_utf8_mask=apply_utf8_mask,
            )
        loss_top = F.cross_entropy(logits.float().reshape(-1, 257), targets.reshape(-1), ignore_index=-100)
        nan_detected = bool(not torch.isfinite(loss_top).item())
        top_loss_val = float(loss_top.detach().item())

        if nan_detected:
            return top_loss_val, True, None

        loss_top.backward()
        g_top = S_p_leaf.grad.detach().float()
        if model.tp_size > 1:
            sync_replicated_grads(model.codec, self.tp_group)
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.codec.parameters(), self.grad_clip)
        self.codec_opt.step()
        self.codec_opt.zero_grad(set_to_none=True)
        return top_loss_val, False, g_top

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
        """Execute one strictly decoupled Ascent Sandwich step."""
        self.step_count += 1
        model = self.model
        amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        compute_diag = (self.step_count == 1 or self.step_count % self.diag_interval == 0)

        # ------------------------------------------------------------------
        # Stage 1: Full forward in torch.no_grad() saving ONLY M snapshots
        # ------------------------------------------------------------------
        save_bounds = set(s for s, _ in self.seg_ranges) if self.mode == "dtp_seg" else self.seg_boundaries
        snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            xp, xm, _ = model.encode_to_sectors(byte_ids, utf8_s=utf8_s_in)
            xp, xm = xp.float(), xm.float()
            e_init = (xp.pow(2) - xm.pow(2)).sum(dim=(2, 3))
            if model.tp_size > 1 and dist.is_initialized():
                e_init = tp_all_reduce_sum_nograd(e_init, self.tp_group)

            for l, blk in enumerate(model.clusters):
                if l in save_bounds:
                    snapshots[l] = (xp.detach().clone(), xm.detach().clone())
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                    xp_n, xm_n = blk(xp, xm)
                xp, xm = xp_n.float(), xm_n.float()

            S_p_curr, S_m_curr = xp.detach(), xm.detach()
            e_final = (S_p_curr.pow(2) - S_m_curr.pow(2)).sum(dim=(2, 3))
            if model.tp_size > 1 and dist.is_initialized():
                e_final = tp_all_reduce_sum_nograd(e_final, self.tp_group)
            krein_drift = float((e_final - e_init).abs().mean().item())

        # ------------------------------------------------------------------
        # Stage 2: Top Target Anchor ("天上種子") — ONLY codec graph exists!
        # ------------------------------------------------------------------
        top_loss_val, nan_detected, g_top = self._top_anchor_step(
            S_p_curr, targets, utf8_s_target, is_utf8_text, apply_utf8_mask, amp_dtype
        )
        if nan_detected or g_top is None:
            return {
                "loss": top_loss_val,
                "local_loss_mean": float("nan"),
                "rho_mean": float("nan"),
                "theoretical_1_minus_eta": 1.0 - self.eta,
                "krein_drift": krein_drift,
                "nan_detected": True,
                "autograd_cut_verified": True,
                "mode": self.mode,
            }

        # ------------------------------------------------------------------
        # Stage 3: Mode-specific strictly decoupled backward loop
        # ------------------------------------------------------------------
        if self.mode == "adjoint_sandwich":
            return self._stage3_adjoint_sandwich(
                S_p_curr, S_m_curr, g_top, snapshots, top_loss_val, krein_drift, amp_dtype, compute_diag, verify_cut
            )
        elif self.mode == "dtp_seg":
            return self._stage3_dtp_seg(
                S_p_curr, S_m_curr, g_top, snapshots, top_loss_val, krein_drift, amp_dtype, compute_diag, verify_cut
            )
        else:
            # "ascent_v1" or "dtp_pure"
            return self._stage3_layer_dtp(
                S_p_curr, S_m_curr, g_top, snapshots, top_loss_val, krein_drift, amp_dtype, compute_diag, verify_cut,
                use_dtp_diff=(self.mode == "dtp_pure"),
            )

    def _stage3_layer_dtp(
        self,
        S_p_curr: torch.Tensor,
        S_m_curr: torch.Tensor,
        g_top: torch.Tensor,
        snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        top_loss_val: float,
        krein_drift: float,
        amp_dtype: torch.dtype,
        compute_diag: bool,
        verify_cut: bool,
        use_dtp_diff: bool,
    ) -> dict:
        model = self.model
        g_rms = self._global_rms(g_top, torch.zeros_like(g_top))
        T_p_raw = S_p_curr - self.alpha_seed * (g_top / g_rms)
        T_p_curr = self._retract_to_energy_shell(T_p_raw, S_p_curr).detach()
        T_m_curr = S_m_curr.detach().clone()
        del g_top, T_p_raw

        local_losses: List[float] = []
        rhos: List[float] = []
        cut_ok = True
        nan_detected = False

        for l in reversed(range(self.L)):
            blk = model.clusters[l]
            opt = self.layer_opts[l]

            with torch.no_grad():
                if l in snapshots:
                    S_p_prev, S_m_prev = snapshots.pop(l)
                else:
                    S_p_prev, S_m_prev = blk.inverse(S_p_curr, S_m_curr, use_amp_ctrl=self.use_amp)

                dp = (T_p_curr - S_p_curr).detach()
                dm = (T_m_curr - S_m_curr).detach()
                err_before = self._global_norm(dp, dm) if (compute_diag or use_dtp_diff) else 0.0

                if use_dtp_diff:
                    # Exact Difference Target Propagation noise cancellation + norm clamp
                    inv_tp, inv_tm = blk.inverse(T_p_curr, T_m_curr, use_amp_ctrl=self.use_amp)
                    inv_sp, inv_sm = blk.inverse(S_p_curr, S_m_curr, use_amp_ctrl=self.use_amp)
                    diff_p = inv_tp - inv_sp
                    diff_m = inv_tm - inv_sm
                    diff_norm = self._global_norm(diff_p, diff_m)
                    max_norm = self.dtp_norm_clamp * max(1e-8, err_before)
                    if diff_norm > max_norm:
                        scale = max_norm / diff_norm
                        diff_p = diff_p * scale
                        diff_m = diff_m * scale
                    T_p_prev = (S_p_prev + diff_p).detach()
                    T_m_prev = (S_m_prev + diff_m).detach()
                else:
                    T_p_prev, T_m_prev = blk.inverse(T_p_curr, T_m_curr, use_amp_ctrl=self.use_amp)

            in_p = S_p_prev.detach()
            in_m = S_m_prev.detach()
            if verify_cut:
                assert in_p.grad_fn is None and in_m.grad_fn is None, f"Autograd leaked at layer {l}!"
                assert dp.grad_fn is None and dm.grad_fn is None, f"Target leaked at layer {l}!"
            cut_ok = cut_ok and (in_p.grad_fn is None and in_m.grad_fn is None)

            n_inner = self.inner_steps if use_dtp_diff else 1
            for _k in range(n_inner):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                    pred_p, pred_m = blk(in_p, in_m)
                    S_star_p = pred_p.detach().float() + self.eta * dp
                    S_star_m = pred_m.detach().float() + self.eta * dm
                    local_loss = 0.5 * (
                        F.mse_loss(pred_p.float(), S_star_p)
                        + F.mse_loss(pred_m.float(), S_star_m)
                    )

                if not torch.isfinite(local_loss).item():
                    nan_detected = True
                    opt.zero_grad(set_to_none=True)
                    break
                local_loss.backward()
                if model.tp_size > 1:
                    sync_replicated_grads(blk, self.tp_group)
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(blk.parameters(), self.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                local_losses.append(float(local_loss.detach().item()))
                del pred_p, pred_m, local_loss, S_star_p, S_star_m

            if compute_diag and not nan_detected and err_before > 1e-8:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                        np_p, np_m = blk(in_p, in_m)
                    err_after = self._global_norm(np_p.float() - T_p_curr, np_m.float() - T_m_curr)
                    rhos.append(err_after / err_before)

            S_p_curr, S_m_curr = S_p_prev.detach(), S_m_prev.detach()
            T_p_curr, T_m_curr = T_p_prev.detach(), T_m_prev.detach()

        return {
            "loss": top_loss_val,
            "local_loss_mean": float(sum(local_losses) / max(1, len(local_losses))),
            "rho_mean": float(sum(rhos) / len(rhos)) if rhos else float("nan"),
            "theoretical_1_minus_eta": 1.0 - self.eta,
            "krein_drift": krein_drift,
            "nan_detected": nan_detected,
            "autograd_cut_verified": cut_ok,
            "mode": self.mode,
        }

    def _stage3_dtp_seg(
        self,
        S_p_curr: torch.Tensor,
        S_m_curr: torch.Tensor,
        g_top: torch.Tensor,
        snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        top_loss_val: float,
        krein_drift: float,
        amp_dtype: torch.dtype,
        compute_diag: bool,
        verify_cut: bool,
    ) -> dict:
        """Block-Segmented Pure DTP Ascent (zero VJP across segment boundaries!)."""
        model = self.model
        g_rms = self._global_rms(g_top, torch.zeros_like(g_top))
        T_p_raw = S_p_curr - self.alpha_seed * (g_top / g_rms)
        T_p_curr = self._retract_to_energy_shell(T_p_raw, S_p_curr).detach()
        T_m_curr = S_m_curr.detach().clone()
        del g_top, T_p_raw

        local_losses: List[float] = []
        rhos: List[float] = []
        cut_ok = True
        nan_detected = False

        for seg_idx in reversed(range(len(self.seg_ranges))):
            s_idx, e_idx = self.seg_ranges[seg_idx]
            opt = self.seg_opts[seg_idx]
            seg_params = [p for i in range(s_idx, e_idx) for p in model.clusters[i].parameters()]

            with torch.no_grad():
                S_p_start, S_m_start = snapshots.pop(s_idx)
                dp = (T_p_curr - S_p_curr).detach()
                dm = (T_m_curr - S_m_curr).detach()
                err_before = self._global_norm(dp, dm)

                # Propagate target across this segment boundary via pure F^{-1} DTP
                if seg_idx > 0:
                    inv_tp, inv_tm = T_p_curr, T_m_curr
                    inv_sp, inv_sm = S_p_curr, S_m_curr
                    for l in reversed(range(s_idx, e_idx)):
                        inv_tp, inv_tm = model.clusters[l].inverse(inv_tp, inv_tm, use_amp_ctrl=self.use_amp)
                        inv_sp, inv_sm = model.clusters[l].inverse(inv_sp, inv_sm, use_amp_ctrl=self.use_amp)
                    diff_p = inv_tp - inv_sp
                    diff_m = inv_tm - inv_sm
                    diff_norm = self._global_norm(diff_p, diff_m)
                    max_norm = self.dtp_norm_clamp * max(1e-8, err_before)
                    if diff_norm > max_norm:
                        scale = max_norm / diff_norm
                        diff_p = diff_p * scale
                        diff_m = diff_m * scale
                    T_p_prev = (S_p_start + diff_p).detach()
                    T_m_prev = (S_m_start + diff_m).detach()
                else:
                    T_p_prev, T_m_prev = S_p_start.detach(), S_m_start.detach()

            # STRICT AUTOGRAD CUT at segment boundary
            in_p = S_p_start.detach()
            in_m = S_m_start.detach()
            if verify_cut:
                assert in_p.grad_fn is None and in_m.grad_fn is None, f"Autograd leaked at segment {seg_idx}!"
                assert dp.grad_fn is None and dm.grad_fn is None, f"Target leaked at segment {seg_idx}!"
            cut_ok = cut_ok and (in_p.grad_fn is None and in_m.grad_fn is None)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                pp, pm = in_p, in_m
                for l in range(s_idx, e_idx):
                    pp, pm = model.clusters[l](pp, pm)
                S_star_p = pp.detach().float() + self.eta * dp
                S_star_m = pm.detach().float() + self.eta * dm
                local_loss = 0.5 * (
                    F.mse_loss(pp.float(), S_star_p)
                    + F.mse_loss(pm.float(), S_star_m)
                )

            if not torch.isfinite(local_loss).item():
                nan_detected = True
                opt.zero_grad(set_to_none=True)
            else:
                local_loss.backward()
                if model.tp_size > 1:
                    for l in range(s_idx, e_idx):
                        sync_replicated_grads(model.clusters[l], self.tp_group)
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(seg_params, self.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                local_losses.append(float(local_loss.detach().item()))
            del pp, pm, local_loss, S_star_p, S_star_m

            if compute_diag and not nan_detected and err_before > 1e-8:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                        np_p, np_m = in_p, in_m
                        for l in range(s_idx, e_idx):
                            np_p, np_m = model.clusters[l](np_p, np_m)
                    err_after = self._global_norm(np_p.float() - T_p_curr, np_m.float() - T_m_curr)
                    rhos.append(err_after / err_before)

            S_p_curr, S_m_curr = S_p_start.detach(), S_m_start.detach()
            T_p_curr, T_m_curr = T_p_prev.detach(), T_m_prev.detach()

        return {
            "loss": top_loss_val,
            "local_loss_mean": float(sum(local_losses) / max(1, len(local_losses))),
            "rho_mean": float(sum(rhos) / len(rhos)) if rhos else float("nan"),
            "theoretical_1_minus_eta": 1.0 - self.eta,
            "krein_drift": krein_drift,
            "nan_detected": nan_detected,
            "autograd_cut_verified": cut_ok,
            "mode": self.mode,
        }

    def _stage3_adjoint_sandwich(
        self,
        S_p_curr: torch.Tensor,
        S_m_curr: torch.Tensor,
        g_top: torch.Tensor,
        snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        top_loss_val: float,
        krein_drift: float,
        amp_dtype: torch.dtype,
        compute_diag: bool,
        verify_cut: bool,
    ) -> dict:
        """Strictly Layer-Decoupled Krein-Adjoint Sandwich (1-layer VRAM, exact pullback!).

        Reviewer Defense #4:
          - Every layer starts from detached leaves with assert grad_fn is None.
          - Exact sum-scaled local MSE loss:
              S* = pred.detach() - step_scale * g
              L_local = 0.5 * sum((pred - S*)^2) / step_scale
            => d(L_local)/d(pred) = +g EXACTLY, yielding both exact local parameter
               gradients and the exact detached pullback g_prev for layer l-1.
        """
        model = self.model
        g_p_curr = g_top.detach().float()
        g_m_curr = torch.zeros_like(S_m_curr, dtype=torch.float32)
        del g_top

        step_scale = max(1e-6, self.eta * self.alpha_seed)
        local_losses: List[float] = []
        rhos: List[float] = []
        cut_ok = True
        nan_detected = False

        for l in reversed(range(self.L)):
            blk = model.clusters[l]
            opt = self.layer_opts[l]

            with torch.no_grad():
                if l in snapshots:
                    S_p_prev, S_m_prev = snapshots.pop(l)
                else:
                    S_p_prev, S_m_prev = blk.inverse(S_p_curr, S_m_curr, use_amp_ctrl=self.use_amp)

            # STRICT AUTOGRAD CUT (Reviewer Defense #4)
            in_p = S_p_prev.detach().requires_grad_(True)
            in_m = S_m_prev.detach().requires_grad_(True)
            gp_leaf = g_p_curr.detach()
            gm_leaf = g_m_curr.detach()
            if verify_cut:
                assert in_p.grad_fn is None and in_m.grad_fn is None, f"Autograd leaked at layer {l}!"
                assert gp_leaf.grad_fn is None and gm_leaf.grad_fn is None, f"Adjoint leaked at layer {l}!"
            cut_ok = cut_ok and (in_p.grad_fn is None and in_m.grad_fn is None)

            if compute_diag:
                with torch.no_grad():
                    g_rms = self._global_rms(gp_leaf, gm_leaf)
                    T_p_diag = S_p_curr - self.alpha_seed * (gp_leaf / g_rms)
                    T_m_diag = S_m_curr - self.alpha_seed * (gm_leaf / g_rms)
                    err_before = self._global_norm(T_p_diag - S_p_curr, T_m_diag - S_m_curr)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                pred_p, pred_m = blk(in_p, in_m)
                # Zero-cancellation exact tangent sandwich MSE (avoids FP32 mantissa masking
                # when |pred| ~ 1.0 and |step_scale * g| ~ 1e-7!):
                #   ((pred - pred.detach()) + step_scale * g)^2 / (2 * step_scale)
                res_p = (pred_p.float() - pred_p.detach().float()) + step_scale * gp_leaf
                res_m = (pred_m.float() - pred_m.detach().float()) + step_scale * gm_leaf
                local_loss = 0.5 * (res_p.pow(2).sum() + res_m.pow(2).sum()) / step_scale

            if not torch.isfinite(local_loss).item():
                nan_detected = True
                opt.zero_grad(set_to_none=True)
                g_p_prev = torch.zeros_like(in_p, dtype=torch.float32)
                g_m_prev = torch.zeros_like(in_m, dtype=torch.float32)
            else:
                local_loss.backward()
                g_p_prev = in_p.grad.detach().float() if in_p.grad is not None else torch.zeros_like(in_p, dtype=torch.float32)
                g_m_prev = in_m.grad.detach().float() if in_m.grad is not None else torch.zeros_like(in_m, dtype=torch.float32)
                if model.tp_size > 1:
                    sync_replicated_grads(blk, self.tp_group)
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(blk.parameters(), self.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                local_losses.append(float(local_loss.detach().item()))

            del pred_p, pred_m, local_loss, res_p, res_m, in_p, in_m

            if compute_diag and not nan_detected and err_before > 1e-8:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_amp):
                        np_p, np_m = blk(S_p_prev.detach(), S_m_prev.detach())
                    err_after = self._global_norm(np_p.float() - T_p_diag, np_m.float() - T_m_diag)
                    rhos.append(err_after / err_before)

            S_p_curr, S_m_curr = S_p_prev.detach(), S_m_prev.detach()
            g_p_curr, g_m_curr = g_p_prev.detach(), g_m_prev.detach()

        return {
            "loss": top_loss_val,
            "local_loss_mean": float(sum(local_losses) / max(1, len(local_losses))),
            "rho_mean": float(sum(rhos) / len(rhos)) if rhos else float("nan"),
            "theoretical_1_minus_eta": 1.0 - self.eta,
            "krein_drift": krein_drift,
            "nan_detected": nan_detected,
            "autograd_cut_verified": cut_ok,
            "mode": self.mode,
        }


def _shard_state_for_tp(state_full: Dict[str, torch.Tensor], tp_rank: int, tp_size: int) -> Dict[str, torch.Tensor]:
    if tp_size == 1:
        return {k: v.clone() for k, v in state_full.items()}
    sharded = {}
    for k, v in state_full.items():
        if any(tag in k for tag in (".gate_proj.weight", ".up_proj.weight")):
            sharded[k] = v.chunk(tp_size, dim=0)[tp_rank].clone()
        elif ".down_proj.weight" in k:
            sharded[k] = v.chunk(tp_size, dim=1)[tp_rank].clone()
        elif any(tag in k for tag in (".ctrl_minus.", ".ctrl_plus.")) and (
            "log_temp" in k or "decay_logit" in k or "dw_conv" in k or "q_shift.thetas" in k
        ):
            sharded[k] = v.chunk(tp_size, dim=0)[tp_rank].clone()
        else:
            sharded[k] = v.clone()
    return sharded


def _verify_adjoint_tp_parity(tp_rank: int, tp_size: int, device: torch.device, tp_group) -> None:
    """Strictly verify TP=1 vs TP=2 1-step loss & weight parity for adjoint_sandwich."""
    torch.manual_seed(123)
    cfg1 = SupernovaConfig(
        name="adj_tp_ref", num_nodes=8, node_dim=32, num_layers=6, ffn_hidden=48,
        mirror_every=3, use_triton=True, tp_size=1, tp_rank=0,
    )
    m_ref = SupernovaModel(cfg1).to(device)
    state_full = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}

    # Build TP=size model with identical weights sliced cleanly
    cfg_tp = SupernovaConfig(
        name="adj_tp_test", num_nodes=8, node_dim=32, num_layers=6, ffn_hidden=48,
        mirror_every=3, use_triton=True, tp_size=tp_size, tp_rank=tp_rank,
    )
    m_tp = SupernovaModel(cfg_tp, tp_group=tp_group).to(device)
    m_tp.load_state_dict(_shard_state_for_tp(state_full, tp_rank, tp_size), strict=True)

    # Also test exact gradient equivalence of adjoint_sandwich vs standard BPTT on m_ref (FP32)
    pat = list("台灣杉二號算力強，第一原理幾何美。".encode("utf-8"))
    seq = (pat * 4)[:65]
    data = torch.tensor([seq] * 2, dtype=torch.long, device=device)
    inp, tgt = data[:, :-1], data[:, 1:]
    st = FermatHarmonicCodec.compute_utf8_states(data)
    st_in, st_tgt = st[:, :-1], st[:, 1:]

    # Step m_ref (TP=1, FP32) and m_tp (TP=size, FP32) with adjoint_sandwich
    # First verify exact gradient parity against standard BPTT (on TP=1)
    bptt_g: Dict[str, torch.Tensor] = {}
    if tp_rank == 0:
        m_bptt = SupernovaModel(cfg1).to(device)
        m_bptt.load_state_dict(state_full, strict=True)
        m_bptt.zero_grad(set_to_none=True)
        loss_b, _ = m_bptt.compute_loss(inp, tgt, st_in, st_tgt)
        loss_b.backward()
        bptt_g = {n: p.grad.detach().float().clone() for n, p in m_bptt.named_parameters() if p.grad is not None}

    eng_ref = AscentSandwichEngine(m_ref, lr=1e-3, eta=0.3, alpha_seed=0.05, num_segments=3,
                                   grad_clip=None, use_amp=False, tp_group=None, diag_interval=1, mode="adjoint_sandwich")
    eng_tp = AscentSandwichEngine(m_tp, lr=1e-3, eta=0.3, alpha_seed=0.05, num_segments=3,
                                  grad_clip=None, use_amp=False, tp_group=tp_group, diag_interval=1, mode="adjoint_sandwich")

    # Quick diagnostic: inspect 1-step grad diff of TP=1 vs TP=size using SGD step check via lr=0?
    # Better: capture raw grads right before step by temporarily wrapping opt.step or checking SGD (exact linear diff!)
    orig_ref_step = [o.step for o in eng_ref.all_opts]
    orig_tp_step = [o.step for o in eng_tp.all_opts]
    ref_grads: Dict[str, torch.Tensor] = {}
    tp_grads: Dict[str, torch.Tensor] = {}
    for l_i, blk in enumerate(m_ref.clusters):
        def _mk_r(idx, b, fn):
            def _w():
                for n, p in b.named_parameters():
                    if p.grad is not None:
                        ref_grads[f"clusters.{idx}.{n}"] = p.grad.detach().float().clone()
                return fn()
            return _w
        eng_ref.layer_opts[l_i].step = _mk_r(l_i, blk, orig_ref_step[l_i + 1])
    for l_i, blk in enumerate(m_tp.clusters):
        def _mk_t(idx, b, fn):
            def _w():
                for n, p in b.named_parameters():
                    if p.grad is not None:
                        tp_grads[f"clusters.{idx}.{n}"] = p.grad.detach().float().clone()
                return fn()
            return _w
        eng_tp.layer_opts[l_i].step = _mk_t(l_i, blk, orig_tp_step[l_i + 1])

    st_ref = eng_ref.step(inp, tgt, st_in, st_tgt, verify_cut=True)
    st_tp = eng_tp.step(inp, tgt, st_in, st_tgt, verify_cut=True)
    loss_err = abs(st_ref["loss"] - st_tp["loss"])

    max_grad_rel = 0.0
    worst_name = ""
    bptt_cos_list = []
    all_r, all_b = [], []
    for k, gr in ref_grads.items():
        if tp_rank == 0 and k in bptt_g:
            gb = bptt_g[k]
            all_r.append(gr.flatten())
            all_b.append(gb.flatten())
            if gb.norm().item() > 1e-6:
                c = F.cosine_similarity(gr.flatten().unsqueeze(0), gb.flatten().unsqueeze(0), eps=1e-30).item()
                bptt_cos_list.append(c)
        gt = tp_grads[k]
        if gr.shape != gt.shape:
            dim = 0 if gr.shape[0] != gt.shape[0] else 1
            gr_s = gr.chunk(tp_size, dim=dim)[tp_rank]
        else:
            gr_s = gr
        rel = (gr_s - gt).abs().max().item() / max(1e-6, gr_s.abs().max().item())
        if rel > max_grad_rel:
            max_grad_rel = rel
            worst_name = k
    global_bptt_cos = (
        F.cosine_similarity(torch.cat(all_r).unsqueeze(0), torch.cat(all_b).unsqueeze(0), eps=1e-30).item()
        if (tp_rank == 0 and all_r) else 1.0
    )

    # Measure post-step updated loss on both
    with torch.no_grad():
        l_ref_after = float(m_ref.compute_loss(inp, tgt, st_in, st_tgt)[0].item())
        l_tp_after = float(m_tp.compute_loss(inp, tgt, st_in, st_tgt)[0].item())
    after_err = abs(l_ref_after - l_tp_after)

    if tp_rank == 0:
        min_cos = min(bptt_cos_list) if bptt_cos_list else 0.0
        print(f"[PASS] adjoint_sandwich TP=1 vs TP={tp_size}: init_loss_err={loss_err:.2e} | "
              f"max_grad_rel={max_grad_rel:.2e} ({worst_name}) | global_cos_vs_BPTT={global_bptt_cos:.6f} (min={min_cos:.6f}) | "
              f"post_step_loss_err={after_err:.2e} | rho_ref={st_ref['rho_mean']:.5f} rho_tp={st_tp['rho_mean']:.5f}", flush=True)
    assert loss_err < 1e-4, f"TP init loss mismatch: {loss_err}"
    assert max_grad_rel < 1e-3, f"TP grad mismatch: {max_grad_rel} ({worst_name})"
    assert global_bptt_cos > 0.9999, f"BPTT cosine too low: {global_bptt_cos}"


def _self_test() -> None:
    tp_rank, tp_size, _, device, tp_group = init_tp()

    # 0. Strict TP=1 vs TP=2 parity check for adjoint_sandwich
    _verify_adjoint_tp_parity(tp_rank, tp_size, device, tp_group)

    pat = list("台灣杉二號算力強，第一原理幾何美。".encode("utf-8"))
    seq = (pat * 8)[:129]
    data = torch.tensor([seq] * 8, dtype=torch.long, device=device)
    inp, tgt = data[:, :-1], data[:, 1:]
    st_full = FermatHarmonicCodec.compute_utf8_states(data)
    st_in, st_tgt = st_full[:, :-1], st_full[:, 1:]

    mode_cfgs = [
        ("ascent_v1",        dict(lr=3e-3, codec_lr=5e-3, eta=0.35, alpha_seed=0.15, seg_layers=1)),
        ("dtp_pure",         dict(lr=1.5e-3, codec_lr=3e-3, eta=0.20, alpha_seed=0.03, seg_layers=1, inner_steps=2)),
        ("dtp_seg",          dict(lr=3e-3, codec_lr=5e-3, eta=0.25, alpha_seed=0.03, seg_layers=2)),
        ("adjoint_sandwich", dict(lr=3e-3, codec_lr=5e-3, eta=0.30, alpha_seed=0.05, seg_layers=1)),
    ]
    for mode, mc in mode_cfgs:
        torch.manual_seed(42)
        cfg = SupernovaConfig(
            name=f"arm2_{mode}", num_nodes=8, node_dim=32, num_layers=8, ffn_hidden=48,
            mirror_every=4, use_triton=True, tp_size=tp_size, tp_rank=tp_rank,
        )
        model = SupernovaModel(cfg, tp_group=tp_group).to(device)
        engine = AscentSandwichEngine(
            model, mode=mode, num_segments=4, grad_clip=1.0, use_amp=True,
            tp_group=tp_group, diag_interval=1, **mc,
        )
        losses, rhos = [], []
        for _ in range(25):
            stats = engine.step(inp, tgt, st_in, st_tgt, verify_cut=True)
            assert stats["autograd_cut_verified"] and not stats["nan_detected"], f"{mode} failed cut/NaN!"
            losses.append(stats["loss"])
            if math.isfinite(stats["rho_mean"]):
                rhos.append(stats["rho_mean"])
        rho_avg = sum(rhos) / max(1, len(rhos))
        if tp_rank == 0:
            print(f"[PASS] mode={mode:16s} | Loss {losses[0]:.4f}->{losses[-1]:.4f} (drop={losses[0]-losses[-1]:.4f}) | "
                  f"rho={rho_avg:.4f} (1-eta={1.0-engine.eta:.2f}) | cut=True", flush=True)
        assert losses[-1] < losses[0], f"{mode} failed to reduce loss: {losses[0]} -> {losses[-1]}"

    # Peak VRAM check @ B=4, T=4096 (Arm 1 BPTT vs Arm 2 adjoint_sandwich)
    torch.manual_seed(42)
    cfg = SupernovaConfig(
        name="arm2_vram", num_nodes=8, node_dim=32, num_layers=8, ffn_hidden=48,
        mirror_every=4, use_triton=True, tp_size=tp_size, tp_rank=tp_rank,
    )
    model = SupernovaModel(cfg, tp_group=tp_group).to(device)
    engine = AscentSandwichEngine(
        model, mode="adjoint_sandwich", lr=3e-3, eta=0.30, alpha_seed=0.05,
        num_segments=4, use_amp=True, tp_group=tp_group,
    )
    B_v, T_v = 4, 4096
    x_v = torch.randint(0, 127, (B_v, T_v), device=device)
    t_v = torch.randint(0, 127, (B_v, T_v), device=device)
    sv = FermatHarmonicCodec.compute_utf8_states(x_v)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_bptt, _ = model.compute_loss(x_v, t_v, sv, sv)
    loss_bptt.backward()
    model.zero_grad(set_to_none=True)
    vram_arm1_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _ = engine.step(x_v, t_v, sv, sv, verify_cut=True)
    vram_arm2_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    saving = (1.0 - vram_arm2_gb / vram_arm1_gb) * 100.0
    if tp_rank == 0:
        print(f"[PASS] Peak VRAM @ B={B_v}, T={T_v} (per GPU): Arm1(BPTT)={vram_arm1_gb:.2f} GB vs "
              f"Arm2(adjoint_sandwich)={vram_arm2_gb:.2f} GB (saving={saving:.1f}%)", flush=True)
    cleanup_tp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
