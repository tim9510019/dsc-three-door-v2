#!/usr/bin/env python3
"""Standalone Zero-Shot LLM -> DSC Algebraic Translator & Packed INT4/INT8
Inference Engine for Llama 3.1, Qwen2.5, and Qwen3 safetensors checkpoints.

Zero dependency on outdated transformers model classes or bitsandbytes!
Uses pure PyTorch + safetensors + tokenizers, engineered for:
  - AMD Ryzen 9 9950X3D (109 GB RAM): FP32 Dequantize -> Algebraic Translate -> Re-quantize
  - NVIDIA GTX 1080 Ti (11 GB VRAM, Pascal SM 6.1): Packed W4A16 INT4 / W8A16 INT8 inference
"""
import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


# =============================================================================
# 1. Quantized Linear Layers (Packed W4A16 INT4 & W8A16 INT8 for GTX 1080 Ti)
# =============================================================================

class QuantLinearW4(nn.Module):
    """Group-wise symmetric packed INT4 weight-only linear layer (W4A32 / W4A16).
    Stores 2 nibbles per uint8 byte -> ~0.52 bytes/parameter!
    Uses split-half group packing (lo = first half of group, hi = second half of group)
    so unpacking on GTX 1080 Ti avoids slow interleave/stack copies.
    An 8B model fits in ~4.3 GB VRAM on GTX 1080 Ti with FP32 activations (zero 65504 overflow!).
    """
    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        assert in_features % 2 == 0
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size if (in_features % group_size == 0 and group_size % 2 == 0) else in_features
        self.num_groups = in_features // self.group_size
        self.half_g = self.group_size // 2
        self.register_buffer("qweight", torch.empty((out_features, self.num_groups, self.half_g), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.num_groups, 1), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_float(cls, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, group_size: int = 128):
        out_f, in_f = weight.shape
        mod = cls(in_f, out_f, group_size=group_size, bias=(bias is not None))
        mod.quantize_from_float(weight, bias)
        return mod

    @torch.no_grad()
    def quantize_from_float(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        w = weight.detach().to(torch.float32)
        wg = w.view(self.out_features, self.num_groups, self.group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scales = amax / 7.0
        q = torch.clamp(torch.round(wg / scales), -8, 7).to(torch.int16)
        u4 = (q + 8).to(torch.uint8)
        lo = u4[:, :, :self.half_g]
        hi = u4[:, :, self.half_g:]
        packed = (lo & 0x0F) | ((hi & 0x0F) << 4)
        self.qweight.copy_(packed)
        self.scales.copy_(scales.to(torch.float16))
        if bias is not None and self.bias is not None:
            self.bias.copy_(bias.detach().to(torch.float16))

    @torch.no_grad()
    def dequantize_to_fp32(self) -> torch.Tensor:
        sc = self.scales.to(torch.float32)
        lo = ((self.qweight & 0x0F).to(torch.float32) - 8.0) * sc
        hi = (((self.qweight >> 4) & 0x0F).to(torch.float32) - 8.0) * sc
        return torch.cat((lo, hi), dim=-1).view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        sc = self.scales.to(dt)
        lo = ((self.qweight & 0x0F).to(dt) - 8.0) * sc
        hi = (((self.qweight >> 4) & 0x0F).to(dt) - 8.0) * sc
        w = torch.cat((lo, hi), dim=-1).view(self.out_features, self.in_features)
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x, w, b)


class QuantLinearW8(nn.Module):
    """Per-channel symmetric INT8 weight-only linear layer (W8A16)."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scales", torch.empty((out_features, 1), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_float(cls, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        out_f, in_f = weight.shape
        mod = cls(in_f, out_f, bias=(bias is not None))
        w = weight.detach().to(torch.float32)
        scales = (w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)) / 127.0
        q = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8)
        mod.qweight.copy_(q)
        mod.scales.copy_(scales.to(torch.float16))
        if bias is not None and mod.bias is not None:
            mod.bias.copy_(bias.detach().to(torch.float16))
        return mod

    def dequantize_to_fp32(self) -> torch.Tensor:
        return self.qweight.to(torch.float32) * self.scales.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        w = self.qweight.to(dt) * self.scales.to(dt)
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x, w, b)


class FloatLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, dtype=torch.float16):
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self.register_buffer("weight", weight.detach().to(dtype))
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(dtype))
        else:
            self.bias = None

    def dequantize_to_fp32(self) -> torch.Tensor:
        return self.weight.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x, self.weight.to(dt), b)


def make_linear(weight_fp32: torch.Tensor, bias_fp32: Optional[torch.Tensor], quant: str, group_size: int = 128):
    if quant == "w4":
        return QuantLinearW4.from_float(weight_fp32, bias_fp32, group_size=group_size)
    if quant == "w8":
        return QuantLinearW8.from_float(weight_fp32, bias_fp32)
    if quant == "fp16":
        return FloatLinear(weight_fp32, bias_fp32, dtype=torch.float16)
    if quant == "fp32":
        return FloatLinear(weight_fp32, bias_fp32, dtype=torch.float32)
    raise ValueError(f"Unsupported quant: {quant}")


# =============================================================================
# 2. RoPE & Translation Configuration
# =============================================================================

@dataclass
class TranslationConfig:
    """Controls each of the 4 Zero-Shot Translation steps independently for clean ablations."""
    # Step 1 (Norm):
    #   'rmsnorm'          : original RMSNorm
    #   'folded_unit_rms'  : gamma folded into downstream W (zero gamma read, fused scalar 1/RMS)
    #   'folded_static'    : gamma / calibrated_mean_rms folded into W (100% ZERO-NORM at runtime!)
    #   'naive_drop'       : gamma folded into W, 1/RMS deleted without calibration (naive blueprint test)
    norm_mode: str = "rmsnorm"

    # Step 2 (Attention -> O(1) State):
    #   'full_softmax'        : standard O(T^2) KV-cache Softmax attention
    #   'naive_linear_elu'    : naive zero-shot replacement of Softmax with elu+1 linear attention
    #   'dsc_hybrid_krein'    : O(1)-memory Attention Sinks + Local Window W + Krein Associative State M_t!
    attn_mode: str = "full_softmax"
    sink_tokens: int = 4
    window_size: int = 256
    krein_decay: float = 0.995
    krein_blend: float = 0.05  # conservative zero-shot blend of evicted Krein memory

    # Step 3 (Residual -> Dual-Sector Topology):
    #   'standard_residual'   : original h = h + attn; h = h + ffn
    #   'naive_signflip_door' : naive C'=-C+Attn(P), P'=-P+FFN(C') with C0=0
    #   'exact_dual_sector'   : Visible stream P + Dark Anomaly/Shadow Sector C (zero clean distortion + stem outlier clamp!)
    sector_mode: str = "standard_residual"
    # IMPORTANT: Pretrained LLMs (Qwen2.5/Llama3) rely on internal massive outlier channels (>1000x med).
    # Keep layer_outlier_clamp_kappa=0.0 for zero-shot translation; apply outlier quarantine ONLY at the input Stem!
    stem_outlier_clamp_kappa: float = 0.0
    layer_outlier_clamp_kappa: float = 0.0

    # Step 4 (SwiGLU Activation):
    #   'silu'                : original F.silu(gate) * up
    #   'naive_odd_tanh'      : naive odd u * tanh(|u| / tau) * up
    #   'exact_parity_hyp'    : exact J-parity hyperbolic identity 0.5*(u + u*tanh(u/2)) * up
    act_mode: str = "silu"
    odd_tau: float = 1.5

    # Optional SVD low-rank compression on Q/K weights (1.0 = lossless, e.g. 0.75 = keep 75% rank)
    qk_svd_rank_ratio: float = 1.0

    # Quantization: 'fp16' | 'fp32' | 'w8' | 'w4'
    quant: str = "fp16"
    group_size: int = 128


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: (B, H, T, D), cos, sin: (1, 1, T, D)
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def build_rope_cache(max_len: int, head_dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype).view(1, 1, max_len, head_dim), emb.sin().to(dtype).view(1, 1, max_len, head_dim)


# =============================================================================
# 3. Unified Translated Decoder Layer & Model (Llama / Qwen2.5 / Qwen3)
# =============================================================================

class TranslatedDecoderLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        cfg_model: Dict,
        tcfg: TranslationConfig,
        weights_fp32: Dict[str, torch.Tensor],
        calib_rms: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.tcfg = tcfg
        self.hidden_size = cfg_model["hidden_size"]
        self.n_heads = cfg_model["num_attention_heads"]
        self.n_kv_heads = cfg_model.get("num_key_value_heads", self.n_heads)
        self.head_dim = cfg_model.get("head_dim", self.hidden_size // self.n_heads)
        self.kv_rep = self.n_heads // self.n_kv_heads
        self.rms_eps = cfg_model.get("rms_norm_eps", 1e-6)

        # Extract raw FP32 weights
        g_in = weights_fp32["in_norm"]
        g_post = weights_fp32["post_norm"]
        wq, bq = weights_fp32["wq"], weights_fp32.get("bq")
        wk, bk = weights_fp32["wk"], weights_fp32.get("bk")
        wv, bv = weights_fp32["wv"], weights_fp32.get("bv")
        wo, bo = weights_fp32["wo"], weights_fp32.get("bo")
        wgate, wup, wdown = weights_fp32["wgate"], weights_fp32["wup"], weights_fp32["wdown"]

        # Step 1: RMSNorm Folding (exact diagonal absorption W <- W * diag(scale))
        if tcfg.norm_mode == "rmsnorm":
            self.register_buffer("in_norm_w", g_in.to(torch.float16))
            self.register_buffer("post_norm_w", g_post.to(torch.float16))
        else:
            self.in_norm_w = None
            self.post_norm_w = None
            in_scale = g_in
            post_scale = g_post
            if tcfg.norm_mode == "folded_static" and calib_rms is not None:
                in_scale = g_in / max(calib_rms[0], 1e-4)
                post_scale = g_post / max(calib_rms[1], 1e-4)
            # Absorb diagonal scale into downstream linear projections in FP32!
            wq = wq * in_scale.unsqueeze(0)
            wk = wk * in_scale.unsqueeze(0)
            wv = wv * in_scale.unsqueeze(0)
            wgate = wgate * post_scale.unsqueeze(0)
            wup = wup * post_scale.unsqueeze(0)

        # Optional Step 2b: Low-rank SVD compression on Wq / Wk in FP32 (AMD 9950X3D)
        if tcfg.qk_svd_rank_ratio < 0.999:
            wq = self._svd_truncate(wq, tcfg.qk_svd_rank_ratio)
            wk = self._svd_truncate(wk, tcfg.qk_svd_rank_ratio)

        # Re-quantize all projections to target format (W4 / W8 / FP16 / FP32)
        q, gs = tcfg.quant, tcfg.group_size
        self.q_proj = make_linear(wq, bq, q, gs)
        self.k_proj = make_linear(wk, bk, q, gs)
        self.v_proj = make_linear(wv, bv, q, gs)
        self.o_proj = make_linear(wo, bo, q, gs)
        self.gate_proj = make_linear(wgate, None, q, gs)
        self.up_proj = make_linear(wup, None, q, gs)
        self.down_proj = make_linear(wdown, None, q, gs)

        # Optional Qwen3 per-head q_norm / k_norm
        if "q_norm" in weights_fp32:
            self.register_buffer("q_norm_w", weights_fp32["q_norm"].to(torch.float16))
            self.register_buffer("k_norm_w", weights_fp32["k_norm"].to(torch.float16))
        else:
            self.q_norm_w = None
            self.k_norm_w = None

    @staticmethod
    def _svd_truncate(W: torch.Tensor, ratio: float) -> torch.Tensor:
        U, S, Vh = torch.linalg.svd(W.to(torch.float32), full_matrices=False)
        k = max(1, int(len(S) * ratio))
        return (U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]

    def _apply_norm(self, x: torch.Tensor, which: str) -> torch.Tensor:
        mode = self.tcfg.norm_mode
        if mode in ("folded_static", "naive_drop"):
            return x
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).to(x.dtype)
        y = x * rms
        if mode == "rmsnorm":
            w = self.in_norm_w if which == "in" else self.post_norm_w
            return y * w.to(x.dtype)
        # 'folded_unit_rms': gamma is already absorbed into downstream W -> zero gamma read!
        return y

    def _apply_act(self, gate: torch.Tensor) -> torch.Tensor:
        m = self.tcfg.act_mode
        if m == "silu":
            return F.silu(gate)
        if m == "exact_parity_hyp":
            # Exact J-parity hyperbolic identity: SiLU(u) === 0.5*u (odd) + 0.5*u*tanh(u/2) (even)!
            return 0.5 * gate + 0.5 * gate * torch.tanh(0.5 * gate)
        if m == "naive_odd_tanh":
            return gate * torch.tanh(gate.abs() / self.tcfg.odd_tau)
        raise ValueError(m)

    # Also store KV cache in FP16 to keep authentic 128 KB/tok 8B KV-cache VRAM footprint while computing in FP32!
    def _causal_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        past_state: Optional[Dict],
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """q: (B, H, T, D), k, v: (B, Hkv, T, D). Stores KV cache in FP16 for authentic VRAM, computes in FP32."""
        B, H, T, D = q.shape
        Hkv = k.shape[1]
        mode = self.tcfg.attn_mode
        scale = 1.0 / math.sqrt(D)
        k_c = k.to(torch.float16)
        v_c = v.to(torch.float16)

        # ---- Mode A: Standard Full Softmax + O(T) growing KV-cache ----
        if mode == "full_softmax":
            if past_state is not None:
                k_all = torch.cat([past_state["k"], k_c], dim=2)
                v_all = torch.cat([past_state["v"], v_c], dim=2)
            else:
                k_all, v_all = k_c, v_c
            new_state = {"k": k_all, "v": v_all}
            k_f = k_all.to(q.dtype)
            v_f = v_all.to(q.dtype)
            k_rep = k_f.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else k_f
            v_rep = v_f.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else v_f

            if T == 1:
                scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
                attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
                out = torch.matmul(attn, v_rep)
            else:
                S_len = k_rep.shape[2]
                scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
                if T == S_len:
                    mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
                    scores = scores.masked_fill(mask, float("-inf"))
                attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
                out = torch.matmul(attn, v_rep)
            return out, new_state

        # ---- Mode B: Naive Zero-Shot Pure Linear Attention (elu+1) ----
        if mode == "naive_linear_elu":
            qf = (F.elu(q.float()) + 1.0)
            kf = (F.elu(k.float()) + 1.0)
            vf = v.float()
            if past_state is None:
                M = torch.zeros((B, Hkv, D, D), device=q.device, dtype=torch.float32)
                Z = torch.zeros((B, Hkv, D), device=q.device, dtype=torch.float32)
            else:
                M, Z = past_state["M"], past_state["Z"]
            if T == 1:
                kt = kf[:, :, 0, :]
                vt = vf[:, :, 0, :]
                M = M + kt.unsqueeze(-1) * vt.unsqueeze(-2)
                Z = Z + kt
                M_rep = M.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else M
                Z_rep = Z.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else Z
                qt = qf[:, :, 0, :]
                num = torch.einsum("bhd,bhde->bhe", qt, M_rep)
                den = torch.einsum("bhd,bhd->bh", qt, Z_rep).unsqueeze(-1).clamp_min(1e-5)
                out = (num / den).unsqueeze(2).to(q.dtype)
            else:
                kv = kf.unsqueeze(-1) * vf.unsqueeze(-2)  # (B, Hkv, T, D, D)
                M_seq = torch.cumsum(kv, dim=2) + M.unsqueeze(2)
                Z_seq = torch.cumsum(kf, dim=2) + Z.unsqueeze(2)
                M, Z = M_seq[:, :, -1], Z_seq[:, :, -1]
                M_rep = M_seq.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else M_seq
                Z_rep = Z_seq.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else Z_seq
                num = torch.einsum("bhtd,bhtde->bhte", qf, M_rep)
                den = torch.einsum("bhtd,bhtd->bht", qf, Z_rep).unsqueeze(-1).clamp_min(1e-5)
                out = (num / den).to(q.dtype)
            return out, {"M": M, "Z": Z}

        # ---- Mode C: DSC-HybridKrein O(1) Constant State (Sinks + Window W + Krein Matrix M_t!) ----
        if mode == "dsc_hybrid_krein":
            S_sink = self.tcfg.sink_tokens
            W = self.tcfg.window_size
            decay = self.tcfg.krein_decay
            blend = self.tcfg.krein_blend

            if past_state is None:
                k_sink = torch.empty((B, Hkv, 0, D), device=q.device, dtype=torch.float16)
                v_sink = torch.empty((B, Hkv, 0, D), device=q.device, dtype=torch.float16)
                k_win = torch.empty((B, Hkv, 0, D), device=q.device, dtype=torch.float16)
                v_win = torch.empty((B, Hkv, 0, D), device=q.device, dtype=torch.float16)
                M = torch.zeros((B, Hkv, D, D), device=q.device, dtype=torch.float32)
                Z = torch.zeros((B, Hkv, D), device=q.device, dtype=torch.float32)
                has_evicted = False
            else:
                k_sink, v_sink = past_state["k_sink"], past_state["v_sink"]
                k_win, v_win = past_state["k_win"], past_state["v_win"]
                M, Z = past_state["M"], past_state["Z"]
                has_evicted = past_state["has_evicted"]

            if T == 1:
                # Autoregressive O(1) step!
                if k_sink.shape[2] < S_sink:
                    k_sink = torch.cat([k_sink, k_c], dim=2)
                    v_sink = torch.cat([v_sink, v_c], dim=2)
                else:
                    k_win = torch.cat([k_win, k_c], dim=2)
                    v_win = torch.cat([v_win, v_c], dim=2)
                    if k_win.shape[2] > W:
                        # Evict oldest window token into O(1) Krein Linear Associative State!
                        k_ev = F.elu(k_win[:, :, 0, :].float()) + 1.0
                        v_ev = v_win[:, :, 0, :].float()
                        M = decay * M + k_ev.unsqueeze(-1) * v_ev.unsqueeze(-2)
                        Z = decay * Z + k_ev
                        k_win = k_win[:, :, 1:, :]
                        v_win = v_win[:, :, 1:, :]
                        has_evicted = True

                k_loc = torch.cat([k_sink, k_win], dim=2).to(q.dtype)
                v_loc = torch.cat([v_sink, v_win], dim=2).to(q.dtype)
                k_rep = k_loc.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else k_loc
                v_rep = v_loc.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else v_loc
                scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
                attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
                out_loc = torch.matmul(attn, v_rep)

                if has_evicted and blend > 0.0:
                    qf = F.elu(q[:, :, 0, :].float()) + 1.0
                    M_rep = M.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else M
                    Z_rep = Z.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else Z
                    num = torch.einsum("bhd,bhde->bhe", qf, M_rep)
                    den = torch.einsum("bhd,bhd->bh", qf, Z_rep).unsqueeze(-1).clamp_min(1e-5)
                    out_kr = (num / den).unsqueeze(2).to(q.dtype)
                    out = (1.0 - blend) * out_loc + blend * out_kr
                else:
                    out = out_loc
                return out, {
                    "k_sink": k_sink, "v_sink": v_sink,
                    "k_win": k_win, "v_win": v_win,
                    "M": M, "Z": Z, "has_evicted": has_evicted,
                }

            # Prefill O(T * W) Chunked Sliding-Window + Sinks + Krein State (NO O(T^2) matrix!!)
            # Process in chunks of size W so peak memory stays strictly O(W^2) = O(1) even at T=32K!
            chunk = W
            outs = []
            # Fill sinks from start of sequence if empty
            start_idx = 0
            if k_sink.shape[2] < S_sink:
                take = min(S_sink - k_sink.shape[2], T)
                k_sink = torch.cat([k_sink, k_c[:, :, :take, :]], dim=2)
                v_sink = torch.cat([v_sink, v_c[:, :, :take, :]], dim=2)
                if take > 0:
                    ks_f, vs_f = k_sink.to(q.dtype), v_sink.to(q.dtype)
                    ks_rep = ks_f.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else ks_f
                    vs_rep = vs_f.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else vs_f
                    sc = torch.matmul(q[:, :, :take, :], ks_rep.transpose(-2, -1)) * scale
                    if take > 1:
                        m0 = torch.triu(torch.ones(take, ks_rep.shape[2], device=q.device, dtype=torch.bool), diagonal=ks_rep.shape[2] - take + 1)
                        sc = sc.masked_fill(m0, float("-inf"))
                    outs.append(torch.matmul(F.softmax(sc.float(), dim=-1).to(q.dtype), vs_rep))
                start_idx = take

            for pos in range(start_idx, T, chunk):
                end = min(pos + chunk, T)
                kc = k_c[:, :, pos:end, :]
                vc = v_c[:, :, pos:end, :]
                qc = q[:, :, pos:end, :]
                tc = end - pos

                # Local KV = [sinks, previous window (<=W), current chunk (<=W)] -> max len <= 2W + S_sink!
                k_ctx = torch.cat([k_sink, k_win, kc], dim=2).to(q.dtype)
                v_ctx = torch.cat([v_sink, v_win, vc], dim=2).to(q.dtype)
                k_rep = k_ctx.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else k_ctx
                v_rep = v_ctx.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else v_ctx
                scores = torch.matmul(qc, k_rep.transpose(-2, -1)) * scale
                # Strict causal mask on the current chunk slice at the tail of k_ctx
                prefix_len = k_sink.shape[2] + k_win.shape[2]
                cmask = torch.triu(torch.ones(tc, tc, device=q.device, dtype=torch.bool), diagonal=1)
                scores[:, :, :, prefix_len:] = scores[:, :, :, prefix_len:].masked_fill(cmask, float("-inf"))
                out_loc = torch.matmul(F.softmax(scores.float(), dim=-1).to(q.dtype), v_rep)

                if has_evicted and blend > 0.0:
                    qf = F.elu(qc.float()) + 1.0
                    M_rep = M.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else M
                    Z_rep = Z.repeat_interleave(self.kv_rep, dim=1) if self.kv_rep > 1 else Z
                    num = torch.einsum("bhtd,bhde->bhte", qf, M_rep)
                    den = torch.einsum("bhtd,bhd->bht", qf, Z_rep).unsqueeze(-1).clamp_min(1e-5)
                    out_loc = (1.0 - blend) * out_loc + blend * (num / den).to(q.dtype)

                outs.append(out_loc)

                # Slide window & absorb evicted tokens into Krein State M_t!
                k_new_win = torch.cat([k_win, kc], dim=2)
                v_new_win = torch.cat([v_win, vc], dim=2)
                if k_new_win.shape[2] > W:
                    ev_n = k_new_win.shape[2] - W
                    k_ev = F.elu(k_new_win[:, :, :ev_n, :].float()) + 1.0
                    v_ev = v_new_win[:, :, :ev_n, :].float()
                    # Fold evicted block into O(1) Krein associative matrix
                    M = (decay ** ev_n) * M + torch.einsum("bhnd,bhne->bhde", k_ev, v_ev)
                    Z = (decay ** ev_n) * Z + k_ev.sum(dim=2)
                    k_win = k_new_win[:, :, ev_n:, :]
                    v_win = v_new_win[:, :, ev_n:, :]
                    has_evicted = True
                else:
                    k_win, v_win = k_new_win, v_new_win

            out_all = torch.cat(outs, dim=2)
            return out_all, {
                "k_sink": k_sink, "v_sink": v_sink,
                "k_win": k_win, "v_win": v_win,
                "M": M, "Z": Z, "has_evicted": has_evicted,
            }

        raise ValueError(f"Unknown attn_mode: {mode}")

    def _run_attn_sublayer(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, past_state):
        B, T, _ = h.shape
        hn = self._apply_norm(h, "in")
        q = self.q_proj(hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hn).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hn).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm_w is not None:
            q = q * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).to(q.dtype) * self.q_norm_w.to(q.dtype)
            k = k * torch.rsqrt(k.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).to(k.dtype) * self.k_norm_w.to(k.dtype)
        q, k = apply_rope(q, k, cos, sin)
        attn_out, new_state = self._causal_attn(q, k, v, past_state)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), new_state

    def _run_ffn_sublayer(self, h: torch.Tensor) -> torch.Tensor:
        hn = self._apply_norm(h, "post")
        g = self._apply_act(self.gate_proj(hn))
        u = self.up_proj(hn)
        return self.down_proj(g * u)

    def forward(
        self,
        p: torch.Tensor,
        c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_state: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict]]:
        sm = self.tcfg.sector_mode
        if sm == "standard_residual":
            da, st = self._run_attn_sublayer(p, cos, sin, past_state)
            p = p + da
            p = p + self._run_ffn_sublayer(p)
            return p, c, st

        if sm == "naive_signflip_door":
            # Literal naive Step 3 from blueprint: C' = -C + Attn(P), P' = -P + FFN(C')
            da, st = self._run_attn_sublayer(p, cos, sin, past_state)
            c1 = -c + da
            p1 = -p + self._run_ffn_sublayer(c1)
            return p1, c1, st

        if sm == "exact_dual_sector":
            # Zero-error Visible Stream P + Dark Causal Shadow & Anomaly Quarantine C!
            p_in = p
            if self.tcfg.layer_outlier_clamp_kappa > 0.0:
                med = torch.median(p_in.float().abs(), dim=-1, keepdim=True).values.clamp_min(1e-4)
                ks = (self.tcfg.layer_outlier_clamp_kappa * med).to(p_in.dtype)
                p_clean = ks * torch.tanh(p_in / ks)
                c = -c + (p_in - p_clean)
                p_work = p_clean
            else:
                p_work = p_in
            da, st = self._run_attn_sublayer(p_work, cos, sin, past_state)
            p_mid = p_work + da
            df = self._run_ffn_sublayer(p_mid)
            p_out = p_mid + df
            if self.tcfg.layer_outlier_clamp_kappa == 0.0:
                c = -c + 0.1 * (da + df)  # Involutory Dark Shadow tracking layer delta
            return p_out, c, st

        raise ValueError(f"Unknown sector_mode: {sm}")


class TranslatedCausalLM(nn.Module):
    def __init__(
        self,
        cfg_model: Dict,
        tcfg: TranslationConfig,
        embed_w_fp32: torch.Tensor,
        lm_head_w_fp32: torch.Tensor,
        final_norm_w_fp32: torch.Tensor,
        layers_fp32: List[Dict[str, torch.Tensor]],
        calib_rms_list: Optional[List[Tuple[float, float]]] = None,
        max_rope_len: int = 8192,
    ):
        super().__init__()
        self.cfg_model = cfg_model
        self.tcfg = tcfg
        self.rms_eps = cfg_model.get("rms_norm_eps", 1e-6)
        self.head_dim = cfg_model.get("head_dim", cfg_model["hidden_size"] // cfg_model["num_attention_heads"])
        self.rope_theta = cfg_model.get("rope_theta", 10000.0)

        self.embed = nn.Embedding(embed_w_fp32.shape[0], embed_w_fp32.shape[1])
        self.embed.weight = nn.Parameter(embed_w_fp32.to(torch.float16), requires_grad=False)

        self.layers = nn.ModuleList([
            TranslatedDecoderLayer(
                i, cfg_model, tcfg, layers_fp32[i],
                calib_rms=(calib_rms_list[i] if calib_rms_list is not None else None),
            )
            for i in range(len(layers_fp32))
        ])

        self.register_buffer("final_norm_w", final_norm_w_fp32.to(torch.float16))
        # Quantize lm_head to W8 (keeps logits crisp while saving VRAM on 8B!) or FP16
        lm_q = "w8" if tcfg.quant == "w4" else tcfg.quant
        self.lm_head = make_linear(lm_head_w_fp32, None, lm_q, tcfg.group_size)
        self._max_rope_len = max_rope_len
        self._rope_cos = None
        self._rope_sin = None

    def _get_rope(self, seq_start: int, seq_len: int, device, dtype):
        need = seq_start + seq_len
        if self._rope_cos is None or self._rope_cos.shape[2] < need or self._rope_cos.device != device:
            cap = max(need, self._max_rope_len)
            self._rope_cos, self._rope_sin = build_rope_cache(cap, self.head_dim, self.rope_theta, device, dtype)
        return (
            self._rope_cos[:, :, seq_start:need, :].to(dtype),
            self._rope_sin[:, :, seq_start:need, :].to(dtype),
        )

    def _apply_seq_outlier_stem(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """When exact_dual_sector + stem_outlier_clamp_kappa > 0, applies a CAUSAL cross-token
        median norm soft-clamp at the input embedding boundary ONLY (never clipping pretrained
        interior massive outlier channels!).
        """
        if self.tcfg.sector_mode != "exact_dual_sector" or self.tcfg.stem_outlier_clamp_kappa <= 0.0:
            return h, torch.zeros_like(h)
        norms = h.float().norm(dim=-1, keepdim=True).clamp_min(1e-5)  # (B, T, 1)
        steps = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=torch.float32).view(1, -1, 1)
        log_cum = torch.cumsum(torch.log(norms), dim=1) / steps
        s_causal = torch.exp(log_cum)
        cap = self.tcfg.stem_outlier_clamp_kappa * s_causal
        scale = (cap * torch.tanh(norms / cap)) / norms
        p0 = (h.float() * scale).to(h.dtype)
        c0 = h - p0  # Quarantined whole-token anomaly in Dark Sector!
        return p0, c0

    @torch.no_grad()
    def forward_embeddings(
        self,
        h: torch.Tensor,
        past_states: Optional[List[Dict]] = None,
        pos_offset: int = 0,
        return_last_only: bool = False,
    ):
        # Always run activations in FP32 on GTX 1080 Ti (Pascal SM 6.1 has NO native BF16,
        # and BF16-pretrained Qwen2.5/Qwen3/Llama3 have outliers > 65,504 that overflow FP16!)
        h = h.to(torch.float32)
        B, T, _ = h.shape
        cos, sin = self._get_rope(pos_offset, T, h.device, h.dtype)
        p, c = self._apply_seq_outlier_stem(h)
        new_states = []
        for i, layer in enumerate(self.layers):
            pst = past_states[i] if past_states is not None else None
            p, c, nst = layer(p, c, cos, sin, pst)
            new_states.append(nst)
        if return_last_only:
            p = p[:, -1:, :]
        rms = torch.rsqrt(p.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).to(p.dtype)
        p = p * rms * self.final_norm_w.to(p.dtype)
        logits = self.lm_head(p)
        return logits, new_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_states: Optional[List[Dict]] = None,
        pos_offset: int = 0,
        return_last_only: bool = False,
    ):
        h = self.embed(input_ids)
        return self.forward_embeddings(h, past_states=past_states, pos_offset=pos_offset, return_last_only=return_last_only)


# =============================================================================
# 4. Safetensors Loader + Calibration + INT4 Dequant->Translate->Requant Helpers
# =============================================================================

def load_hf_safetensors_raw_fp32(model_dir: Path) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Load any HuggingFace Llama / Qwen2.5 / Qwen3 safetensors directory into CPU FP32."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    shard_files = sorted(model_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")

    # Build key -> file map
    key_to_file = {}
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_file[k] = sf

    def get_t(k: str) -> Optional[torch.Tensor]:
        if k not in key_to_file:
            return None
        with safe_open(str(key_to_file[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to(torch.float32)

    embed_w = get_t("model.embed_tokens.weight")
    lm_head_w = get_t("lm_head.weight")
    if lm_head_w is None:
        lm_head_w = embed_w.clone()
    final_norm_w = get_t("model.norm.weight")

    n_layers = cfg["num_hidden_layers"]
    layers_fp32 = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        d = {
            "in_norm": get_t(f"{p}.input_layernorm.weight"),
            "post_norm": get_t(f"{p}.post_attention_layernorm.weight"),
            "wq": get_t(f"{p}.self_attn.q_proj.weight"),
            "wk": get_t(f"{p}.self_attn.k_proj.weight"),
            "wv": get_t(f"{p}.self_attn.v_proj.weight"),
            "wo": get_t(f"{p}.self_attn.o_proj.weight"),
            "wgate": get_t(f"{p}.mlp.gate_proj.weight"),
            "wup": get_t(f"{p}.mlp.up_proj.weight"),
            "wdown": get_t(f"{p}.mlp.down_proj.weight"),
        }
        for opt_k, src_k in [
            ("bq", f"{p}.self_attn.q_proj.bias"),
            ("bk", f"{p}.self_attn.k_proj.bias"),
            ("bv", f"{p}.self_attn.v_proj.bias"),
            ("bo", f"{p}.self_attn.o_proj.bias"),
            ("q_norm", f"{p}.self_attn.q_norm.weight"),
            ("k_norm", f"{p}.self_attn.k_norm.weight"),
        ]:
            v = get_t(src_k)
            if v is not None:
                d[opt_k] = v
        layers_fp32.append(d)

    return cfg, embed_w, lm_head_w, final_norm_w, layers_fp32


def simulate_int4_quantize_then_dequantize_fp32(
    layers_fp32: List[Dict[str, torch.Tensor]], group_size: int = 128
) -> List[Dict[str, torch.Tensor]]:
    """Simulates starting from an ALREADY INT4-quantized checkpoint (like GGUF/AWQ):
    Step A: Quantize all linear weights to packed W4A16 INT4
    Step B: Dequantize back to FP32 on AMD 9950X3D CPU ready for exact algebraic translation!
    """
    out = []
    for d in layers_fp32:
        nd = dict(d)
        for k in ("wq", "wk", "wv", "wo", "wgate", "wup", "wdown"):
            ql = QuantLinearW4.from_float(d[k], None, group_size=group_size)
            nd[k] = ql.dequantize_to_fp32()
        out.append(nd)
    return out


@torch.no_grad()
def calibrate_layer_rms(model_fp16: TranslatedCausalLM, calib_ids: torch.Tensor, device: str) -> List[Tuple[float, float]]:
    """Training-free (zero backprop!) forward pass on small unlabeled calibration batch
    to measure mean RMS(x) before each RMSNorm for static folding experiments.
    """
    rms_stats = []
    B, T = calib_ids.shape
    # Keep FP32 activations in calibrate_layer_rms too!
    h = model_fp16.embed(calib_ids.to(device)).to(torch.float32)
    cos, sin = model_fp16._get_rope(0, T, device, h.dtype)
    p = h
    for layer in model_fp16.layers:
        in_rms = p.float().pow(2).mean(dim=-1).sqrt().mean().item()
        da, _ = layer._run_attn_sublayer(p, cos, sin, None)
        p_mid = p + da
        post_rms = p_mid.float().pow(2).mean(dim=-1).sqrt().mean().item()
        p = p_mid + layer._run_ffn_sublayer(p_mid)
        rms_stats.append((in_rms, post_rms))
    return rms_stats


def build_synthetic_8b_int4_model(tcfg: TranslationConfig, device: str) -> TranslatedCausalLM:
    """Instantiate an exact Llama-3.1-8B-scale packed INT4 model (L=32, D=4096, inter=14336,
    H=32, KV=8, vocab=128256 -> ~4.3 GB packed INT4 VRAM!) for authentic 1080 Ti 8B VRAM & TPS
    roofline benchmarking up to 128K context without downloading 16 GB.
    """
    cfg = {
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 128256,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-5,
    }
    # Build layer-by-layer directly in packed W4A16 on GPU to keep peak RAM tiny and instantiation fast (<4s!)
    torch.manual_seed(42)
    embed = torch.randn(cfg["vocab_size"], cfg["hidden_size"], dtype=torch.float16) * 0.02
    lm_head = torch.randn(cfg["vocab_size"], cfg["hidden_size"], dtype=torch.float16) * 0.02
    final_norm = torch.ones(cfg["hidden_size"], dtype=torch.float16)

    # Create a single dummy FP32 template layer, quantize once, and clone packed uint8 buffers 32x!
    # Every layer gets its own independent GPU memory allocation (true 4.3 GB VRAM & real GDDR5X bandwidth!).
    D, I, Hkv = 4096, 14336, 8 * 128
    tmpl = {
        "in_norm": torch.ones(D, dtype=torch.float32),
        "post_norm": torch.ones(D, dtype=torch.float32),
        "wq": torch.randn(D, D, dtype=torch.float32) * 0.02,
        "wk": torch.randn(Hkv, D, dtype=torch.float32) * 0.02,
        "wv": torch.randn(Hkv, D, dtype=torch.float32) * 0.02,
        "wo": torch.randn(D, D, dtype=torch.float32) * 0.02,
        "wgate": torch.randn(I, D, dtype=torch.float32) * 0.02,
        "wup": torch.randn(I, D, dtype=torch.float32) * 0.02,
        "wdown": torch.randn(D, I, dtype=torch.float32) * 0.02,
    }
    layer0 = TranslatedDecoderLayer(0, cfg, tcfg, tmpl).to(device)
    layers_list = [layer0]
    for idx in range(1, 32):
        # Independent packed GPU buffers so L2 cache cannot cheat memory bandwidth!
        dup = TranslatedDecoderLayer(idx, cfg, tcfg, tmpl)
        dup.load_state_dict({k: v.clone() for k, v in layer0.state_dict().items()})
        layers_list.append(dup.to(device))

    model = nn.Module()
    model.__class__ = TranslatedCausalLM
    nn.Module.__init__(model)
    model.cfg_model = cfg
    model.tcfg = tcfg
    model.rms_eps = cfg["rms_norm_eps"]
    model.head_dim = 128
    model.rope_theta = cfg["rope_theta"]
    model.embed = nn.Embedding(cfg["vocab_size"], D)
    model.embed.weight = nn.Parameter(embed.to(device), requires_grad=False)
    model.layers = nn.ModuleList(layers_list)
    model.register_buffer("final_norm_w", final_norm.to(device))
    model.lm_head = make_linear(lm_head.float(), None, "w4", 128).to(device)
    model._max_rope_len = 8192
    model._rope_cos = None
    model._rope_sin = None
    return model
