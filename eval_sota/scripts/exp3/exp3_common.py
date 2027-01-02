#!/usr/bin/env python3
"""EXP3 Common Utilities: HTSR Spectral Audit, 8-Stripe Rust GF(2^61-1) ECC,
Generic Door 1 Dual-Sector J_pi*-GPTQ & Uniform INT4 g128 Converters,
MHA Projection Wrapper (for OccWorld), Paired Statistics, and Atomic JSON I/O.

Strictly non-invasive: reuses `dir12_jpi_kernels.py` and `rust_holographic_guard.py`
read-only; NEVER modifies any Dir 1-12 or Exp1/Exp2 script/JSON.
"""
from __future__ import annotations

import ctypes
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

EXP3_SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP3_SCRIPTS_DIR.parents[2]
DSC_SCRIPTS_DIR = REPO_ROOT / "skills" / "dsc-llm-translate" / "scripts"
SPECIAL_RESULTS_DIR = REPO_ROOT.parent / "results"
EXP3_OUT_DIR = REPO_ROOT / "results" / "exp3_hynomas_occworld"

if str(DSC_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(DSC_SCRIPTS_DIR))

from dir12_jpi_kernels import (  # noqa: E402
    Dir12UniformInt4Linear,
    build_dual_sector_gptq_linear,
    patch_dual_sector_fast_gemv,
    prepare_gptq_desc_act,
)
from fused_dual_sector_kernel import (  # noqa: E402
    FusedDualSectorLinearSM120,
    pack_int4_asym_split_half,
    unpack_int4_asym_split_half,
)
from rust_holographic_guard import (  # noqa: E402
    load_rust_lib,
    pack_u16_to_u64_48bit,
    unpack_u64_48bit_to_u16,
)


def set_sub(root: nn.Module, dotted: str, new_m: nn.Module) -> None:
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], new_m)


def get_sub(root: nn.Module, dotted: str) -> nn.Module:
    obj = root
    for p in dotted.split("."):
        obj = getattr(obj, p)
    return obj


def save_json_atomic(path: Path, data: Any, mirror: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    if mirror:
        SPECIAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        dst = SPECIAL_RESULTS_DIR / path.name
        shutil.copy2(path, dst)
    return path


def assert_no_bad_values(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_bad_values(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_bad_values(v, f"{path}[{i}]")


# =============================================================================
# 1. HTSR Spectral Exponent (alpha) Auditor — Clauset Hill Estimator
# =============================================================================
@torch.no_grad()
def _hill_alpha(evals: np.ndarray, min_tail: int = 16) -> Tuple[float, float]:
    """Compute power-law exponent alpha of ESD tail using Hill MLE on top eigenvalues."""
    ev = np.sort(evals[evals > 1e-12])
    n = len(ev)
    if n < max(min_tail, 8):
        return float("nan"), float("nan")
    # Search xmin over lower 60% of spectrum (keeping >= min_tail points) using KS distance
    hi = max(1, n - min_tail)
    best_ks = float("inf")
    best_a = float("nan")
    best_xmin = float(ev[0])
    # Subsample candidate cutoffs for speed
    cand_idx = np.unique(np.linspace(0, hi - 1, min(40, hi), dtype=int))
    for i in cand_idx:
        tail = ev[i:]
        if len(tail) < min_tail:
            continue
        xmin = tail[0]
        denom = float(np.sum(np.log(tail / xmin)))
        if denom <= 1e-12:
            continue
        a = 1.0 + len(tail) / denom
        # Empirical vs theoretical CDF KS distance
        ecdf = np.arange(1, len(tail) + 1) / len(tail)
        tcdf = 1.0 - (tail / xmin) ** (-(a - 1.0))
        ks = float(np.max(np.abs(ecdf - tcdf)))
        if ks < best_ks:
            best_ks = ks
            best_a = a
            best_xmin = float(xmin)
    return float(best_a), float(best_xmin)


@torch.no_grad()
def audit_htsr_alpha(
    model: nn.Module,
    target_filter: Callable[[str, nn.Module], bool],
    max_layers: int = 0,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Audit HTSR power-law spectral exponent alpha across selected Linear layers."""
    rows: List[Dict[str, Any]] = []
    dev = torch.device(device)
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not target_filter(name, mod):
            continue
        if min(mod.in_features, mod.out_features) < 64:
            continue
        w = mod.weight.detach().to(device=dev, dtype=torch.float32)
        s = torch.linalg.svdvals(w).cpu().numpy()
        evals = s ** 2
        alpha, xmin = _hill_alpha(evals, min_tail=min(32, max(8, len(evals) // 4)))
        if math.isfinite(alpha):
            rows.append({
                "name": name,
                "shape": [int(mod.out_features), int(mod.in_features)],
                "alpha": round(alpha, 4),
                "lambda_max": round(float(evals[0]), 6),
                "xmin": round(xmin, 6),
                "stable_rank": round(float(evals.sum() / max(evals[0], 1e-12)), 2),
            })
        del w
        if max_layers > 0 and len(rows) >= max_layers:
            break
    alphas = np.array([r["alpha"] for r in rows], dtype=np.float64)
    summary = {
        "n_layers_audited": len(rows),
        "alpha_min": round(float(alphas.min()), 4) if len(alphas) else 0.0,
        "alpha_p25": round(float(np.percentile(alphas, 25)), 4) if len(alphas) else 0.0,
        "alpha_median": round(float(np.median(alphas)), 4) if len(alphas) else 0.0,
        "alpha_mean": round(float(alphas.mean()), 4) if len(alphas) else 0.0,
        "alpha_p75": round(float(np.percentile(alphas, 75)), 4) if len(alphas) else 0.0,
        "alpha_max": round(float(alphas.max()), 4) if len(alphas) else 0.0,
        "heavy_tail_frac_lt_2p5": round(float((alphas < 2.5).mean()), 4) if len(alphas) else 0.0,
        "heavy_tail_frac_lt_3p0": round(float((alphas < 3.0).mean()), 4) if len(alphas) else 0.0,
        "layers": rows,
    }
    return summary


# =============================================================================
# 2. Rust 8-Stripe GF(2^61-1) Host DDR5 ECC Verification
# =============================================================================
def verify_8stripe_ddr5_ecc(
    cpu_tensors: Sequence[torch.Tensor],
    n_stripes: int = 8,
    stripe_words: int = 64,
    total_archive_bytes: int = 0,
) -> Dict[str, Any]:
    """Seal 8 Host DDR5 stripes with Rust GF(2^61-1) RS ECC, inject 1 fault per stripe
    (8 multi-stripe bit-flips), verify 100% lossless healing (0 residual bit errors).
    """
    assert len(cpu_tensors) > 0, "Need at least 1 CPU KV tensor for ECC verification"
    lib = load_rust_lib()
    need_u16 = stripe_words * 3  # 3x uint16 -> 1x 48-bit uint64 word (< 2^61 - 1)

    healed_total = 0
    corrupted_words_total = 0
    residual_bit_errors = 0
    t_seal = 0.0
    t_verify = 0.0
    stripe_details: List[Dict[str, Any]] = []

    for si in range(n_stripes):
        src_t = cpu_tensors[si % len(cpu_tensors)].detach().cpu().contiguous()
        raw_bytes = src_t.view(torch.uint8).reshape(-1).numpy()
        # Pad deterministically only if tensor is tiny
        need_bytes = need_u16 * 2
        if raw_bytes.size < need_bytes:
            reps = (need_bytes + raw_bytes.size - 1) // raw_bytes.size
            raw_bytes = np.tile(raw_bytes, reps)
        off = (si * need_bytes) % max(1, raw_bytes.size - need_bytes + 1)
        seg = np.ascontiguousarray(raw_bytes[off : off + need_bytes], dtype=np.uint8)
        orig_u16 = np.ascontiguousarray(seg.view(np.uint16).copy(), dtype=np.uint16)
        packed = np.ascontiguousarray(pack_u16_to_u64_48bit(orig_u16), dtype=np.uint64)

        gp = lib.rust_page_guard_create(ctypes.c_size_t(stripe_words))
        assert gp, "Failed to allocate Rust page guard"
        try:
            t0 = time.perf_counter()
            rc_seal = lib.rust_page_guard_seal_u64(
                gp,
                packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_size_t(stripe_words),
            )
            t_seal += (time.perf_counter() - t0) * 1000.0
            assert rc_seal == 0, f"ECC seal failed on stripe {si}: rc={rc_seal}"

            # Inject deterministic bit-flip fault into a unique position per stripe
            inj_idx = (si * 7 + 3) % need_u16
            tampered_u16 = orig_u16.copy()
            tampered_u16[inj_idx] ^= np.uint16(0xA55A ^ (si + 1))
            n_diff_before = int((tampered_u16 != orig_u16).sum())
            corrupted_words_total += n_diff_before
            tampered = np.ascontiguousarray(pack_u16_to_u64_48bit(tampered_u16), dtype=np.uint64)

            t1 = time.perf_counter()
            rc_heal = lib.rust_page_guard_verify_heal_u64(
                gp,
                tampered.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_size_t(stripe_words),
            )
            t_verify += (time.perf_counter() - t1) * 1000.0
            restored_u16 = unpack_u64_48bit_to_u16(tampered)
            n_err_after = int(np.unpackbits(np.bitwise_xor(restored_u16, orig_u16).view(np.uint8)).sum())
            healed_total += max(0, int(rc_heal))
            residual_bit_errors += n_err_after
            stripe_details.append({
                "stripe": si,
                "injected_u16_idx": inj_idx,
                "healed_words": int(rc_heal),
                "residual_bit_errors": n_err_after,
            })
        finally:
            lib.rust_page_guard_free(gp)

    # Parity storage overhead for t=2 RS over GF(2^61-1): 4 parity u64 words per stripe (32B / stripe)
    parity_bytes = n_stripes * 4 * 8
    overhead_pct = (parity_bytes / max(1, n_stripes * stripe_words * 8)) * 100.0
    passed = (
        healed_total == n_stripes
        and residual_bit_errors == 0
        and corrupted_words_total == n_stripes
    )
    return {
        "n_stripes": n_stripes,
        "stripe_words_u64": stripe_words,
        "corrupted_words_injected": corrupted_words_total,
        "healed_words": healed_total,
        "recovery_rate_pct": round(100.0 * healed_total / max(1, n_stripes), 2),
        "residual_bit_errors": residual_bit_errors,
        "seal_ms": round(t_seal, 3),
        "verify_heal_ms": round(t_verify, 3),
        "parity_overhead_pct_of_stripe": round(overhead_pct, 3),
        "total_archive_mb": round(total_archive_bytes / (1024 ** 2), 2),
        "pass": bool(passed),
        "stripes": stripe_details,
    }


# =============================================================================
# 3. Clean MHA Wrapper (Exposes nn.MultiheadAttention as Linear qkv/out for J_pi*)
# =============================================================================
class LinearizedMHA(nn.Module):
    """Drop-in replacement for nn.MultiheadAttention(batch_first=True) exposing
    `qkv_proj` and `out_proj` as standard nn.Linear layers for Door 1 quantization.
    """

    def __init__(self, orig: nn.MultiheadAttention):
        super().__init__()
        assert orig.batch_first, "LinearizedMHA expects batch_first=True"
        assert orig._qkv_same_embed_dim, "LinearizedMHA expects same embed dim"
        d = int(orig.embed_dim)
        self.embed_dim = d
        self.num_heads = int(orig.num_heads)
        self.head_dim = d // self.num_heads
        self.batch_first = True

        has_bias = orig.in_proj_bias is not None
        self.qkv_proj = nn.Linear(d, 3 * d, bias=has_bias)
        self.qkv_proj.weight.data.copy_(orig.in_proj_weight.data)
        if has_bias:
            self.qkv_proj.bias.data.copy_(orig.in_proj_bias.data)

        self.out_proj = nn.Linear(d, d, bias=(orig.out_proj.bias is not None))
        self.out_proj.weight.data.copy_(orig.out_proj.weight.data)
        if orig.out_proj.bias is not None:
            self.out_proj.bias.data.copy_(orig.out_proj.bias.data)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, Lq, D = query.shape
        Lk = key.shape[1]
        H, hd = self.num_heads, self.head_dim
        w = self.qkv_proj.weight if isinstance(self.qkv_proj, nn.Linear) else None
        if query is key and key is value:
            qkv = self.qkv_proj(query)
            q, k, v = qkv.chunk(3, dim=-1)
        elif w is not None:
            b = self.qkv_proj.bias
            wq, wk, wv = w.chunk(3, dim=0)
            bq, bk, bv = (b.chunk(3, dim=0) if b is not None else (None, None, None))
            q = F.linear(query, wq, bq)
            k = F.linear(key, wk, bk)
            v = F.linear(value, wv, bv)
        else:
            # Quantized linear path (FusedDualSectorLinearSM120 / UniformINT4): split via full qkv
            q = self.qkv_proj(query)[..., :D]
            k = self.qkv_proj(key)[..., D : 2 * D]
            v = self.qkv_proj(value)[..., 2 * D :]

        q = q.view(B, Lq, H, hd).transpose(1, 2)
        k = k.view(B, Lk, H, hd).transpose(1, 2)
        v = v.view(B, Lk, H, hd).transpose(1, 2)

        sdpa_mask = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                # PyTorch MHA convention: True = MASKED OUT -> SDPA float mask -inf where True
                sdpa_mask = ~attn_mask
            else:
                sdpa_mask = attn_mask.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=is_causal
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_proj(out), None


def linearize_mha_modules(model: nn.Module, include_fn: Callable[[str], bool]) -> int:
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.MultiheadAttention) and include_fn(n)]
    for n, m in targets:
        dev = m.in_proj_weight.device
        dt = m.in_proj_weight.dtype
        set_sub(model, n, LinearizedMHA(m).to(device=dev, dtype=dt))
    return len(targets)


# =============================================================================
# 4. Generic Door 1 Uniform INT4 g128 & Dual-Sector J_pi*-GPTQ Converters
# =============================================================================
class GenericUniformInt4Linear(nn.Module):
    """Uniform asymmetric INT4 (group=128 fallback 64) for any Linear (incl. small OccWorld dims)."""

    def __init__(self, orig: nn.Linear, group_size: int = 128):
        super().__init__()
        N, K = int(orig.out_features), int(orig.in_features)
        gs = group_size if (K % group_size == 0) else 64
        assert K % gs == 0, f"in_features={K} not divisible by 64 or 128"
        self.in_features = K
        self.out_features = N
        self.group_size = gs
        qw, sc, bi = pack_int4_asym_split_half(orig.weight.detach().float(), group_size=gs)
        self.register_buffer("qw_u4", qw)
        self.register_buffer("sc", sc)
        self.register_buffer("bi", bi)
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(
            self.qw_u4.numel()
            + self.sc.numel() * 2
            + self.bi.numel() * 2
            + (self.bias.numel() * 2 if self.bias is not None else 0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = unpack_int4_asym_split_half(self.qw_u4, self.sc, self.bi, group_size=self.group_size, dtype=torch.bfloat16)
        b = self.bias
        return F.linear(x.to(torch.bfloat16), w, b).to(x.dtype)


def measure_model_weight_bytes(model: nn.Module) -> Dict[str, Any]:
    seen = set()
    hot_b = cold_b = bf16_b = other_b = 0
    n_jpi = n_u4 = n_lin = 0
    for _, m in model.named_modules():
        if id(m) in seen:
            continue
        if isinstance(m, FusedDualSectorLinearSM120):
            seen.add(id(m))
            hot_b += m.nbytes_hot()
            cold_b += m.nbytes_cold()
            n_jpi += 1
        elif isinstance(m, (Dir12UniformInt4Linear, GenericUniformInt4Linear)):
            seen.add(id(m))
            cold_b += m.nbytes_weight()
            n_u4 += 1
        elif hasattr(m, "weight_q") and hasattr(m, "weight_scale"):
            seen.add(id(m))
            cold_b += int(m.weight_q.numel() * m.weight_q.element_size() + m.weight_scale.numel() * m.weight_scale.element_size())
            if getattr(m, "bias", None) is not None:
                hot_b += int(m.bias.numel() * m.bias.element_size())
        elif isinstance(m, nn.Linear):
            seen.add(id(m))
            bf16_b += int(m.weight.numel() * m.weight.element_size() + (m.bias.numel() * m.bias.element_size() if m.bias is not None else 0))
            n_lin += 1
    for p in model.parameters(recurse=True):
        # Skip params already counted inside nn.Linear above
        other_b += p.numel() * p.element_size()
    # Subtract linear param bytes to avoid double count
    other_b = max(0, other_b - bf16_b)
    tot = hot_b + cold_b + bf16_b + other_b
    return {
        "n_jpi_layers": n_jpi,
        "n_uniform_int4_layers": n_u4,
        "n_unquant_linear_layers": n_lin,
        "hot_gb": round(hot_b / 1024**3, 4),
        "cold_gb": round(cold_b / 1024**3, 4),
        "unquant_linear_gb": round(bf16_b / 1024**3, 4),
        "other_gb": round(other_b / 1024**3, 4),
        "total_gb": round(tot / 1024**3, 4),
        "total_mb": round(tot / 1024**2, 2),
    }


@torch.no_grad()
def apply_uniform_int4_g128_generic(
    model: nn.Module,
    include_fn: Callable[[str, nn.Linear], bool],
    use_fast_dir12: bool = False,
) -> int:
    targets = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and include_fn(n, m) and m.in_features % 64 == 0
    ]
    for n, m in targets:
        dev = m.weight.device
        if use_fast_dir12 and m.in_features % 128 == 0:
            qm = Dir12UniformInt4Linear.from_linear(m.to(torch.bfloat16)).to(dev)
        else:
            qm = GenericUniformInt4Linear(m, group_size=128).to(dev)
        set_sub(model, n, qm)
    return len(targets)


@torch.no_grad()
def apply_door1_jpi_gptq_generic(
    model: nn.Module,
    run_calib_fn: Callable[[], None],
    include_fn: Callable[[str, nn.Linear], bool],
    k_hot: int = 64,
    group_size: int = 64,
    damp_pct: float = 0.05,
    use_opt_clip: bool = True,
    scale_k_hot_for_small_k: bool = True,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Collect activation Hessians H = X^T X via `run_calib_fn()` and convert all matching
    nn.Linear layers to exact Dual-Sector J_pi*-GPTQ (`FusedDualSectorLinearSM120`).
    """
    targets = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and include_fn(n, m) and m.in_features % group_size == 0
    ]
    if not targets:
        return 0, []

    H_acc: Dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(nm: str):
        def _hook(_mod, inp):
            x = inp[0]
            if x is None or x.numel() == 0:
                return
            xf = x.reshape(-1, x.shape[-1]).detach().float()
            # Subsample extreme token counts (keep Hessian crisp & fast)
            if xf.shape[0] > 4096:
                idx = torch.linspace(0, xf.shape[0] - 1, 4096, device=xf.device, dtype=torch.long)
                xf = xf.index_select(0, idx)
            if nm not in H_acc:
                H_acc[nm] = torch.zeros((xf.shape[-1], xf.shape[-1]), device=xf.device, dtype=torch.float32)
            H_acc[nm].addmm_(xf.T, xf)
        return _hook

    for nm, mod in targets:
        hooks.append(mod.register_forward_pre_hook(_make_hook(nm)))
    try:
        run_calib_fn()
    finally:
        for h in hooks:
            h.remove()

    converted_meta: List[Dict[str, Any]] = []
    for nm, mod in targets:
        K = int(mod.in_features)
        dev = mod.weight.device
        H = H_acc.pop(nm, None)
        if H is None or not torch.isfinite(H).all():
            H = torch.eye(K, device=dev, dtype=torch.float32)
        Hinv_p, diag_h, perm, invperm = prepare_gptq_desc_act(H, damp_pct=damp_pct)
        del H
        kh = min(k_hot, max(4, K // 16)) if scale_k_hot_for_small_k else min(k_hot, K // 4)
        ar = diag_h.sqrt()
        sens = ar * mod.weight.detach().float().norm(dim=0)
        _, top_i = torch.topk(sens, k=kh, largest=True, sorted=True)
        hot_idx = top_i.sort().values.to(torch.int32).contiguous()
        del ar, sens
        mod_bf = mod.to(torch.bfloat16) if mod.weight.dtype != torch.bfloat16 else mod
        ds = build_dual_sector_gptq_linear(
            mod_bf,
            Hinv_p,
            hot_idx=hot_idx,
            inv_s=None,
            group_size=group_size,
            diag_h=diag_h,
            perm=perm,
            invperm=invperm,
            use_opt_clip=use_opt_clip,
        )
        del Hinv_p, diag_h, perm, invperm
        set_sub(model, nm, ds)
        converted_meta.append({
            "name": nm,
            "shape": [int(mod.out_features), K],
            "k_hot": int(kh),
            "hot_pct": round(100.0 * kh / K, 2),
            "hot_bytes": ds.nbytes_hot(),
            "cold_bytes": ds.nbytes_cold(),
        })
    patch_dual_sector_fast_gemv(model, exact_bf16_prefill=True)
    return len(converted_meta), converted_meta


# =============================================================================
# 5. Paired Statistical Significance (Wilcoxon Signed-Rank + 5,000x Bootstrap CI)
# =============================================================================
def paired_wilcoxon_and_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired comparison of `a` minus `b`: mean diff, 5000x bootstrap 95% CI, exact Wilcoxon p."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert xa.shape == xb.shape and xa.size > 0
    diff = xa - xb
    mean_d = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boots = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    nz = diff[diff != 0.0]
    if nz.size == 0:
        p_val = 1.0
    else:
        try:
            res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(res.pvalue)
        except Exception:
            p_val = 1.0
    return {
        "n": int(diff.size),
        "mean_a": round(float(xa.mean()), 5),
        "mean_b": round(float(xb.mean()), 5),
        "mean_diff_a_minus_b": round(mean_d, 5),
        "ci95_lo": round(lo, 5),
        "ci95_hi": round(hi, 5),
        "wilcoxon_p": float(f"{p_val:.6g}"),
        "win_rate_a_gt_b": round(float((diff > 0).mean()), 4),
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running_max = max(running_max, adj)
        out[k] = float(f"{running_max:.6g}")
    return out
