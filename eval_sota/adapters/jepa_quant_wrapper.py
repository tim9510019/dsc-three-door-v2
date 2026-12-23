#!/usr/bin/env python3
"""Exp1 Stage 3 Adapter: Faithful External Quantization Baselines (AWQ W4A16 g128 &
QuaRot W4A16 Hadamard) for 4D World Model `kkt94/Llama-V-JEPA-LM-Qwen3-8B`.

Strictly aligned at ~6.0–6.2 GB total weight footprint to compare head-to-head against
`Uniform INT4 (6.21 GB)` and `ThreeDoor-Spectral / Ultra (6.01 GB)` on the exact heavy-tailed
V-JEPA 2.1 ViT-g (alpha=1.977) + Spectral Bridge + Qwen3-8B backbone.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "skills" / "dsc-llm-translate" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dir11b_s5_calib import get_disjoint_unlabeled_clips  # noqa: E402
from jepa_video_loader import (  # noqa: E402
    VIS_TOKEN,
    build_generation_prompt,
    encode_evidence,
    load_video_pyav,
)
from jepa_weight_split_ops import EmbeddingU8  # noqa: E402


# =============================================================================
# 1. Exact Orthogonal Randomized Walsh-Hadamard Matrix Builder (QuaRot Faithful)
# =============================================================================
def _sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact Sylvester Walsh-Hadamard matrix H_n (n power of 2): H_n @ H_n^T == I."""
    assert n > 0 and (n & (n - 1)) == 0, f"n={n} must be power of 2"
    H = torch.ones((1, 1), device=device, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def _largest_pow2_divisor(k: int, cap: int = 128) -> int:
    """Return largest power-of-2 dividing k (capped at `cap`)."""
    d = k & -k
    return min(d, cap)


_HAD_CACHE: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_randomized_block_hadamard(K: int, device: torch.device, seed: int = 1337, max_block: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return exact orthogonal randomized block-Hadamard factor (H_b [b,b], signs [K]).

    Supports ANY K divisible by b = min(lowbit(K), max_block):
      - 4096 -> b=128 (32 blocks)
      - 12288 -> b=128 (96 blocks)
      - 1408 (ViT-g = 11 * 128) -> b=128 (11 blocks)
      - 6144 (ViT-g = 48 * 128) -> b=128 (48 blocks)
      - 14336 (Llama-3.1 = 7 * 2048) -> b=128 (112 blocks)
    Guaranteed: exact H_b @ H_b^T == I (max_err < 1e-6) and signs in {+1, -1}!
    """
    blk = _largest_pow2_divisor(K, cap=max_block)
    assert blk >= 16 and K % blk == 0, f"Cannot factor K={K} with block={blk}"
    key = (K, blk, str(device))
    if key not in _HAD_CACHE:
        g = torch.Generator(device="cpu").manual_seed(seed + K)
        signs = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).to(device=device, dtype=torch.float32)
        Hb = _sylvester_hadamard(blk, device=device, dtype=torch.float32)
        # Verify orthogonality exactness
        err = float((Hb @ Hb.T - torch.eye(blk, device=device)).abs().max().item())
        assert err < 1e-5, f"Hadamard orthogonality failed: {err}"
        _HAD_CACHE[key] = (Hb, signs)
    return _HAD_CACHE[key]


def apply_block_hadamard(x: torch.Tensor, Hb: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Compute exact orthogonal transform (x * signs) @ block_diag(Hb) along last dim."""
    orig = x.shape
    K = int(orig[-1])
    blk = int(Hb.shape[0])
    xf = x.to(torch.float32) * signs.view(*([1] * (x.ndim - 1)), K)
    xr = xf.view(-1, K // blk, blk)
    out = xr @ Hb
    return out.view(orig)


# =============================================================================
# 2. Asymmetric Group-g Packed INT4 Helpers (g=128 default matching AWQ/QuaRot)
# =============================================================================
def _pack_int4_asym(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = int(w.shape[0]), int(w.shape[1])
    gs = group_size if (K % group_size == 0) else 64
    ng = K // gs
    hg = gs // 2
    wf = w.detach().float().view(N, ng, gs)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    sc = ((mx - mn) / 15.0).clamp_min(1e-8)
    bi = mn
    q = torch.clamp(torch.round((wf - bi) / sc), 0, 15).to(torch.uint8)
    pk = (q[:, :, :hg] | (q[:, :, hg:] << 4)).contiguous().view(N, K // 2)
    return pk, sc.squeeze(-1).to(torch.bfloat16).contiguous(), bi.squeeze(-1).to(torch.bfloat16).contiguous()


def _unpack_int4_asym(qw: torch.Tensor, sc: torch.Tensor, bi: torch.Tensor, group_size: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    N = int(qw.shape[0])
    K = int(qw.shape[1]) * 2
    gs = group_size if (K % group_size == 0) else 64
    ng = K // gs
    hg = gs // 2
    pk = qw.view(N, ng, hg)
    scf = sc.to(dtype).unsqueeze(-1)
    bif = bi.to(dtype).unsqueeze(-1)
    lo = (pk & 0x0F).to(dtype) * scf + bif
    hi = ((pk >> 4) & 0x0F).to(dtype) * scf + bif
    return torch.cat([lo, hi], dim=-1).reshape(N, K)


_WS_BF16: Dict[int, torch.Tensor] = {}


def _get_bf16_ws(device: torch.device, min_numel: int) -> torch.Tensor:
    idx = int(device.index or 0)
    buf = _WS_BF16.get(idx)
    if buf is None or buf.numel() < min_numel:
        alloc = max(int(min_numel), 12288 * 4096)
        buf = torch.empty((alloc,), device=device, dtype=torch.bfloat16)
        _WS_BF16[idx] = buf
    return buf


class PackedINT4LinearRef(nn.Module):
    """Exact packed asymmetric INT4 (g=128) linear supporting AWQ `inv_s` OR QuaRot Hadamard rotation."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 128,
        inv_s: Optional[torch.Tensor] = None,
        had_block: Optional[int] = None,
        had_seed: int = 1337,
    ) -> None:
        super().__init__()
        N, K = int(weight.shape[0]), int(weight.shape[1])
        self.in_features = K
        self.out_features = N
        self.group_size = group_size if (K % group_size == 0) else 64
        self.had_block = had_block
        self.had_seed = int(had_seed)

        wf = weight.detach().float()
        if inv_s is not None:
            s_vec = (1.0 / inv_s.detach().float().clamp_min(1e-8)).view(1, K)
            wf = wf * s_vec
            self.register_buffer("inv_s", inv_s.detach().to(torch.bfloat16).contiguous())
        else:
            self.inv_s = None

        if had_block is not None:
            Hb, signs = get_randomized_block_hadamard(K, wf.device, seed=had_seed, max_block=had_block)
            wf = apply_block_hadamard(wf, Hb, signs)
            self.register_buffer("had_b", Hb.to(torch.bfloat16).contiguous())
            self.register_buffer("had_signs", signs.to(torch.bfloat16).contiguous())
        else:
            self.had_b = None
            self.had_signs = None

        qw, sc, bi = _pack_int4_asym(wf, group_size=self.group_size)
        self.register_buffer("qw", qw)
        self.register_buffer("sc", sc)
        self.register_buffer("bi", bi)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        nb = self.qw.numel() * 1 + self.sc.numel() * 2 + self.bi.numel() * 2
        if self.inv_s is not None:
            nb += self.inv_s.numel() * 2
        if self.had_signs is not None:
            nb += self.had_signs.numel() * 2
        if self.bias is not None:
            nb += self.bias.numel() * 2
        return int(nb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.to(torch.bfloat16)
        if self.inv_s is not None:
            xd = xd * self.inv_s
        if self.had_b is not None:
            orig = xd.shape
            blk = int(self.had_b.shape[0])
            xr = (xd * self.had_signs).view(-1, self.in_features // blk, blk)
            xd = (xr @ self.had_b).view(orig)
        w = _unpack_int4_asym(self.qw, self.sc, self.bi, group_size=self.group_size, dtype=torch.bfloat16)
        y = F.linear(xd, w, self.bias)
        return y.to(x.dtype)


class PackedFP8LinearRef(nn.Module):
    """Row-wise FP8 E4M3 linear for matched lm_head size (~0.58 GB)."""

    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        w = orig.weight.detach().float()
        sw = (w.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        wq = torch.clamp(w / sw, -448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", wq)
        self.register_buffer("w_scale", sw.t().contiguous().to(torch.float32))
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(self.w_fp8.numel() * 1 + self.w_scale.numel() * 4 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_s = x.shape
        x2 = x.reshape(-1, self.in_features).float()
        sx = (x2.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        xq = torch.clamp(x2 / sx, -448.0, 448.0).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(xq, self.w_fp8.t(), scale_a=sx, scale_b=self.w_scale, bias=self.bias, out_dtype=torch.bfloat16, use_fast_accum=True)
        return y.reshape(*orig_s[:-1], self.out_features).to(x.dtype)


# =============================================================================
# 3. AWQ Calibration (Strictly Disjoint 64 Unlabeled Clips) + Model Builders
# =============================================================================
def _set_sub(root: nn.Module, dotted: str, new_m: nn.Module) -> None:
    parts = dotted.split(".")
    p = root
    for x in parts[:-1]:
        p = getattr(p, x)
    setattr(p, parts[-1], new_m)


@torch.no_grad()
def _search_awq_alpha(
    w: torch.Tensor,
    act_rms: torch.Tensor,
    x_samp: torch.Tensor,
    group_size: int = 128,
    alphas: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
) -> torch.Tensor:
    dev = w.device
    K = int(w.shape[1])
    ar = act_rms.to(dev, dtype=torch.float32).clamp_min(1e-6)
    xf = x_samp.to(dev, dtype=torch.float32)
    step = max(1, w.shape[0] // 1024)
    w_sub = w[::step].detach().float()
    y_ref = xf @ w_sub.t()
    best_err = float("inf")
    best_s = torch.ones((K,), device=dev, dtype=torch.float32)
    for a in alphas:
        if a == 0.0:
            s = torch.ones((K,), device=dev, dtype=torch.float32)
        else:
            s = ar.pow(a)
            s = s / s.mean().clamp_min(1e-6)
            s = s.clamp(0.1, 10.0)
        ws = w_sub * s.view(1, K)
        qw, sc, bi = _pack_int4_asym(ws, group_size=group_size)
        w_hat = _unpack_int4_asym(qw, sc, bi, group_size=group_size, dtype=torch.float32)
        y_hat = (xf / s.view(1, K)) @ w_hat.t()
        err = float((y_hat - y_ref).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_s = s
    return (1.0 / best_s).to(torch.bfloat16).contiguous()


@torch.no_grad()
def collect_ve_awq_stats(model: nn.Module, n_clips: int = 64) -> Tuple[Dict[str, Dict[str, torch.Tensor]], List[str]]:
    """Collect V-JEPA ViT-g activation RMS + 256 token samples per linear on 64 disjoint clips."""
    clips = get_disjoint_unlabeled_clips(n_clips=n_clips, seed=42)
    sq_map: Dict[str, torch.Tensor] = {}
    cnt_map: Dict[str, int] = {}
    samp_map: Dict[str, List[torch.Tensor]] = {}
    rng = torch.Generator(device="cpu").manual_seed(2026)

    handles = []
    for nm, m in model.vision_encoder.named_modules():
        if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 128:
            def _h(mod, inp, _nm=nm):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                if _nm not in sq_map:
                    sq_map[_nm] = torch.zeros((x.shape[-1],), device=x.device, dtype=torch.float64)
                    cnt_map[_nm] = 0
                    samp_map[_nm] = []
                sq_map[_nm] += x.pow(2).sum(dim=0).double()
                cnt_map[_nm] += x.shape[0]
                idx = torch.randint(0, x.shape[0], (4,), generator=rng).to(x.device)
                samp_map[_nm].append(x[idx].to(torch.bfloat16).cpu())
            handles.append(m.register_forward_pre_hook(_h))

    for vp in clips:
        fr, ts = load_video_pyav(str(vp), num_frames=32, size=384)
        _ = encode_evidence(model, fr, ts)
    for h in handles:
        h.remove()

    out = {}
    for nm in sq_map:
        out[nm] = {
            "act_rms": (sq_map[nm] / max(1, cnt_map[nm])).sqrt().float().cpu(),
            "x_samples": torch.cat(samp_map[nm], dim=0).contiguous(),
        }
    return out, [p.stem for p in clips]


@torch.no_grad()
def _model_weight_summary(model: nn.Module) -> Dict[str, Any]:
    seen = set()
    conv_b = 0
    for m in model.modules():
        if id(m) in seen:
            continue
        if isinstance(m, (PackedINT4LinearRef, PackedFP8LinearRef, EmbeddingU8)):
            seen.add(id(m))
            conv_b += m.nbytes_weight()
    other_b = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_b = 0
    if hasattr(model, "bridge") and hasattr(model.bridge, "spectral"):
        buf_b = sum(b.numel() * b.element_size() for b in model.bridge.spectral.buffers())
    return {
        "converted_gb": round(conv_b / 1024**3, 3),
        "other_gb": round((other_b + buf_b) / 1024**3, 3),
        "total_weight_gb": round((conv_b + other_b + buf_b) / 1024**3, 3),
    }


@torch.no_grad()
def convert_jepa_to_awq_w4a16(
    model: nn.Module,
    qwen_calib: Dict[str, Any],
    ve_calib: Dict[str, Dict[str, torch.Tensor]],
    group_size: int = 128,
) -> Dict[str, Any]:
    """Convert ALL 160 V-JEPA ViT-g + 252 Qwen3-8B linears to AWQ W4A16 (g=128) + FP8 head/U8 emb."""
    dev = next(model.parameters()).device
    t0 = time.perf_counter()

    # 1. V-JEPA 2.1 ViT-g (160 linears) -> AWQ W4A16 g=128
    ve_targets = [(nm, m) for nm, m in list(model.vision_encoder.named_modules()) if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 128]
    for nm, lin in ve_targets:
        sd = ve_calib[nm]
        inv_s = _search_awq_alpha(lin.weight, sd["act_rms"], sd["x_samples"], group_size=group_size)
        _set_sub(model.vision_encoder, nm, PackedINT4LinearRef(lin.weight, lin.bias, group_size=group_size, inv_s=inv_s).to(dev))

    # 2. Qwen3-8B (36L, 252 linears) -> AWQ W4A16 g=128
    for li, layer in enumerate(model.language_model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        groups = [
            ("qkv", [attn.q_proj, attn.k_proj, attn.v_proj], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            ("o", [attn.o_proj], ["self_attn.o_proj"]),
            ("gu", [mlp.gate_proj, mlp.up_proj], ["mlp.gate_proj", "mlp.up_proj"]),
            ("down", [mlp.down_proj], ["mlp.down_proj"]),
        ]
        for s_name, mods, paths in groups:
            sd = qwen_calib["sites"][f"{li}:{s_name}"]
            w_cat = torch.cat([m.weight.detach() for m in mods], dim=0)
            inv_s = _search_awq_alpha(w_cat, sd["act_rms"], sd["x_samples"], group_size=group_size)
            for m_orig, ap in zip(mods, paths):
                _set_sub(layer, ap, PackedINT4LinearRef(m_orig.weight, m_orig.bias, group_size=group_size, inv_s=inv_s).to(dev))

    # 3. Match head/emb budget (~6.0 GB total!)
    if isinstance(model.language_model.lm_head, nn.Linear):
        model.language_model.lm_head = PackedFP8LinearRef(model.language_model.lm_head).to(dev)
    if isinstance(model.language_model.model.embed_tokens, nn.Embedding):
        model.language_model.model.embed_tokens = EmbeddingU8(model.language_model.model.embed_tokens).to(dev)

    torch.cuda.empty_cache()
    info = _model_weight_summary(model)
    info.update({"method": "awq_w4a16_g128", "group_size": group_size, "build_s": round(time.perf_counter() - t0, 1)})
    return info


@torch.no_grad()
def convert_jepa_to_quarot_w4a16(
    model: nn.Module,
    group_size: int = 128,
    had_block: int = 128,
) -> Dict[str, Any]:
    """Convert ALL 160 V-JEPA ViT-g + 252 Qwen3-8B linears to QuaRot W4A16 (Hadamard rotation + INT4 g=128)."""
    dev = next(model.parameters()).device
    t0 = time.perf_counter()

    ve_targets = [(nm, m) for nm, m in list(model.vision_encoder.named_modules()) if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= 128]
    for nm, lin in ve_targets:
        _set_sub(model.vision_encoder, nm, PackedINT4LinearRef(lin.weight, lin.bias, group_size=group_size, had_block=had_block).to(dev))

    for layer in model.language_model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        for ap, m_orig in [
            ("self_attn.q_proj", attn.q_proj),
            ("self_attn.k_proj", attn.k_proj),
            ("self_attn.v_proj", attn.v_proj),
            ("self_attn.o_proj", attn.o_proj),
            ("mlp.gate_proj", mlp.gate_proj),
            ("mlp.up_proj", mlp.up_proj),
            ("mlp.down_proj", mlp.down_proj),
        ]:
            _set_sub(layer, ap, PackedINT4LinearRef(m_orig.weight, m_orig.bias, group_size=group_size, had_block=had_block).to(dev))

    if isinstance(model.language_model.lm_head, nn.Linear):
        model.language_model.lm_head = PackedFP8LinearRef(model.language_model.lm_head).to(dev)
    if isinstance(model.language_model.model.embed_tokens, nn.Embedding):
        model.language_model.model.embed_tokens = EmbeddingU8(model.language_model.model.embed_tokens).to(dev)

    torch.cuda.empty_cache()
    info = _model_weight_summary(model)
    info.update({"method": "quarot_w4a16_hadamard", "group_size": group_size, "had_block": had_block, "build_s": round(time.perf_counter() - t0, 1)})
    return info
