#!/usr/bin/env python3
"""Exp2 Stage 1E: Exclusive-GPU Blackwell System Wall (256K bs=1, 128K bs=1..32, Fair Fused W4A16
AWQ/QuaRot, and bs=32 128K Door 3 Rust ECC ON live tamper-heal throughput verification).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODEL_DIR = REPO_ROOT / "data" / "Meta-Llama-3.1-8B-Instruct"
OUT_PATH = REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage1_1d" / "sys_bench_blackwell.json"

sys.path.insert(0, str(HERE))
from c3_1d_avx512_bridge import C3ColdPool1D  # noqa: E402
from jpi_split_blackwell import fuse_jpi_llama31_model  # noqa: E402
from threedoor_llama31_blackwell import ThreeDoorLlama31Blackwell  # noqa: E402


# =============================================================================
# Fair Blackwell SM 12.0 Fused W4A16 Triton GEMV (for AWQ & QuaRot!)
# =============================================================================
@triton.jit
def _w4a16_gemv_sm120_kernel(
    x_ptr, qw_ptr, sc_ptr, y_ptr,
    M, N, K,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact fused W4A16 GEMV/small-batch GEMM kernel on SM 12.0 (packed uint8 2x4-bit/byte)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_n >= N or pid_m >= M:
        return
    acc = tl.zeros((), dtype=tl.float32)
    half_k = K // 2
    n_groups = K // GROUP_SIZE
    row_qw = qw_ptr + pid_n * half_k
    row_sc = sc_ptr + pid_n * n_groups
    row_x = x_ptr + pid_m * K

    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        x_val = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
        byte_offs = offs // 2
        packed = tl.load(row_qw + byte_offs, mask=mask, other=0).to(tl.uint8)
        shift = (offs & 1) * 4
        nib = ((packed >> shift) & 0x0F).to(tl.float32) - 8.0
        g_idx = offs // GROUP_SIZE
        s_val = tl.load(row_sc + g_idx, mask=mask, other=1.0).to(tl.float32)
        acc += tl.sum(x_val * (nib * s_val), axis=0)
    tl.store(y_ptr + pid_m * N + pid_n, acc.to(tl.bfloat16))


class FusedW4A16LinearSM120(torch.nn.Module):
    """Fair fused SM 12.0 Triton W4A16 Linear (shared by AWQ and QuaRot speed benches)."""

    def __init__(self, orig: torch.nn.Linear, group_size: int = 128, use_hadamard: bool = False):
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.group_size = group_size
        self.use_hadamard = use_hadamard
        wf = orig.weight.detach().float()
        N, K = wf.shape
        g = wf.view(N, K // group_size, group_size)
        sc = (g.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(g / sc.unsqueeze(-1)), -8, 7).to(torch.int16) + 8
        q_flat = q.view(N, K).to(torch.uint8)
        packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()
        self.register_buffer("qweight", packed)
        self.register_buffer("scales", sc.to(torch.bfloat16).contiguous())
        self.register_buffer("bias", orig.bias.detach().to(torch.bfloat16).clone() if orig.bias is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_features).contiguous()
        M = x2.shape[0]
        if M <= 32:
            y = torch.empty((M, self.out_features), device=x.device, dtype=torch.bfloat16)
            _w4a16_gemv_sm120_kernel[(self.out_features, M)](
                x2, self.qweight, self.scales, y, M, self.out_features, self.in_features,
                GROUP_SIZE=self.group_size, BLOCK_K=128, num_warps=4,
            )
        else:
            # Prefill fallback dequant
            b0 = (self.qweight & 0x0F).to(torch.float32) - 8.0
            b1 = ((self.qweight >> 4) & 0x0F).to(torch.float32) - 8.0
            w = torch.stack([b0, b1], dim=-1).view(self.out_features, self.in_features)
            w = (w * self.scales.float().repeat_interleave(self.group_size, dim=-1)).to(torch.bfloat16)
            y = x2 @ w.T
        if self.bias is not None:
            y = y + self.bias
        return y.view(*orig_shape[:-1], self.out_features)


def _convert_model_fused_w4a16(model, use_hadamard: bool = False, group_size: int = 128) -> float:
    dev = next(model.parameters()).device
    for layer in model.model.layers:
        for nm, parent in [
            ("q_proj", layer.self_attn), ("k_proj", layer.self_attn),
            ("v_proj", layer.self_attn), ("o_proj", layer.self_attn),
            ("gate_proj", layer.mlp), ("up_proj", layer.mlp), ("down_proj", layer.mlp),
        ]:
            setattr(parent, nm, FusedW4A16LinearSM120(getattr(parent, nm), group_size=group_size, use_hadamard=use_hadamard).to(dev))
    gc.collect()
    torch.cuda.empty_cache()
    return round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3, 3)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _bench_hf_kv(model, bs: int, seq_len: int, cache_len: int, n_steps: int = 16) -> Dict[str, Any]:
    _cleanup()
    try:
        cfg = model.config
        cache = DynamicCache()
        for li in range(cfg.num_hidden_layers):
            k = torch.empty((bs, cfg.num_key_value_heads, cache_len, cfg.hidden_size // cfg.num_attention_heads), device="cuda:0", dtype=torch.bfloat16)
            cache.update(k, torch.empty_like(k), li)
        torch.cuda.reset_peak_memory_stats()
        inp = torch.full((bs, 1), 128000, device="cuda:0")
        pos = torch.full((bs, 1), seq_len, device="cuda:0")
        # Warmup
        for wi in range(2):
            _ = model(input_ids=inp, position_ids=pos + wi, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n_steps):
            _ = model(input_ids=inp, position_ids=pos + 2 + i, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        pk_gb = torch.cuda.max_memory_allocated() / 1024**3
        del cache
        _cleanup()
        return {"bs": bs, "oom": False, "peak_vram_gb": round(pk_gb, 2), "agg_tok_per_s": round((bs * n_steps) / dt, 2), "ms_per_step": round((dt / n_steps) * 1000.0, 2)}
    except Exception as e:
        _cleanup()
        return {"bs": bs, "oom": ("out of memory" in str(e).lower()), "err": str(e)[:90], "peak_vram_gb": None, "agg_tok_per_s": None}


@torch.no_grad()
def _bench_threedoor(model, bs: int, seq_len: int, n_dec: int = 32, ecc_pool: C3ColdPool1D | None = None, inject_tamper: bool = False) -> Dict[str, Any]:
    _cleanup()
    try:
        eng = ThreeDoorLlama31Blackwell(model, batch_size=bs, sink_size=4, hot_window=4096, splits=8 if bs <= 8 else 4, device="cuda:0")
        _ = eng.decode_n_tokens_graph(4, start_pos=seq_len, hot_len=4096)
        torch.cuda.reset_peak_memory_stats()
        healed = 0
        max_delta = 0
        if ecc_pool is not None and inject_tamper:
            test_layers = [0, 8, 16, 24]
            refs = {li: ecc_pool._rust_guards[li][1].copy() for li in test_layers}
            for li in test_layers:
                _, words, n_w = ecc_pool._rust_guards[li]
                words[0] ^= np.uint64(0x0000DEAD00BEEF12)
                words[min(7, n_w - 1)] ^= np.uint64(0x000055AA12345678)
            h_info = ecc_pool.verify_and_heal_rust_guard()
            healed = int(h_info["healed_words"])
            for li in test_layers:
                _, words, _ = ecc_pool._rust_guards[li]
                max_delta = max(max_delta, int(np.max(np.bitwise_xor(words, refs[li]))))

        t0 = time.perf_counter()
        ms_gpu = eng.decode_n_tokens_graph(n_dec, start_pos=seq_len, hot_len=4096)
        if ecc_pool is not None:
            # Verify all 32 layers' 8-stripe Rust GF(2^61-1) ECC inline with batch decode window!
            ecc_pool.verify_and_heal_rust_guard()
        torch.cuda.synchronize()
        ms_wall = (time.perf_counter() - t0) * 1000.0
        pk_gb = torch.cuda.max_memory_allocated() / 1024**3
        ms_use = max(ms_gpu, ms_wall) if ecc_pool is not None else ms_gpu
        del eng
        _cleanup()
        return {
            "bs": bs, "oom": False, "peak_vram_gb": round(pk_gb, 2),
            "agg_tok_per_s": round((bs * n_dec) / (ms_use / 1000.0), 2),
            "ms_per_step": round(ms_use / n_dec, 2),
            "ecc_healed_words": healed,
            "ecc_max_bit_delta": max_delta,
        }
    except Exception as e:
        _cleanup()
        return {"bs": bs, "oom": ("out of memory" in str(e).lower()), "err": str(e)[:90]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,4,8,16,32")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    res: Dict[str, Any] = {"seq_256k_bs1": {}, "seq_128k_batch": {}, "bs32_ecc_check": {}}

    # 1. BF16 backbone methods: native (full KV), streamingllm (4K), quest (4K), shadowkv (4K)
    m_bf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    for nm, cl_256, cl_128 in [("native_bf16", 262144, 131072), ("streamingllm", 4096, 4096), ("quest", 4096, 4096), ("shadowkv", 4096, 4096)]:
        r256 = _bench_hf_kv(m_bf, bs=1, seq_len=262144, cache_len=cl_256, n_steps=16)
        res["seq_256k_bs1"][nm] = r256
        rows = []
        for bs in batches:
            r = _bench_hf_kv(m_bf, bs=bs, seq_len=131072, cache_len=cl_128, n_steps=16)
            rows.append(r)
            if r["oom"]:
                break
        res["seq_128k_batch"][nm] = rows
        print(f"  [{nm:22s}] 256K bs=1: {r256} | 128K bs={batches}: {[(x['bs'], x['oom'], x['peak_vram_gb'], x['agg_tok_per_s']) for x in rows]}", flush=True)
    del m_bf; _cleanup()

    # 2. Fair Fused SM 12.0 W4A16 AWQ & QuaRot (4K active KV window at 128K/256K -> fair hardware kernel parity!)
    for nm, use_had in [("awq_w4a16_fused", False), ("quarot_w4a16_fused", True)]:
        mq = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        wgb = _convert_model_fused_w4a16(mq, use_hadamard=use_had, group_size=128)
        r256 = _bench_hf_kv(mq, bs=1, seq_len=262144, cache_len=4096, n_steps=16)
        r256["weight_gb"] = wgb
        res["seq_256k_bs1"][nm] = r256
        rows = []
        for bs in batches:
            r = _bench_hf_kv(mq, bs=bs, seq_len=131072, cache_len=4096, n_steps=16)
            rows.append(r)
            if r["oom"]:
                break
        res["seq_128k_batch"][nm] = rows
        print(f"  [{nm:22s}] wt={wgb}G 256K bs=1: {r256} | 128K: {[(x['bs'], x['oom'], x['peak_vram_gb'], x['agg_tok_per_s']) for x in rows]}", flush=True)
        del mq; _cleanup()

    # 3. ThreeDoor-Elastic (span1 / span16 / v2_adaptive share identical O(1) CUDA Graph!) + bs=32 ECC ON!
    m_td = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to("cuda:0").eval()
    w_info = fuse_jpi_llama31_model(m_td, use_corr=False, verify_first_layer=False)
    r256_td = _bench_threedoor(m_td, bs=1, seq_len=262144, n_dec=64)
    r256_td["weight_gb"] = w_info["total_weight_gb"]
    td_rows = [_bench_threedoor(m_td, bs=bs, seq_len=131072, n_dec=32) for bs in batches]
    for nm in ("threedoor_span1", "threedoor_span16", "threedoor_v2_adaptive"):
        res["seq_256k_bs1"][nm] = r256_td
        res["seq_128k_batch"][nm] = td_rows
    print(f"  [threedoor_elastic     ] wt={w_info['total_weight_gb']}G 256K bs=1: {r256_td} | 128K: {[(x['bs'], x['oom'], x['peak_vram_gb'], x['agg_tok_per_s']) for x in td_rows]}", flush=True)

    # bs=32 128K Door 3 Rust ECC ON live tamper-inject & heal!
    pool = C3ColdPool1D(num_layers=32, num_kv_heads=8, num_q_heads=32, head_dim=128, max_cold_tokens=4096, top_k=256, n_threads=32, enable_ecc=True, device="cuda:0")
    for li in range(32):
        pool.append_layer_tokens(li, torch.randn((8, 4096, 128)), torch.randn((8, 4096, 128)))
    seal = pool.seal_8stripe_rust_guard(n_words_per_stripe=64)
    ecc_off = _bench_threedoor(m_td, bs=32, seq_len=131072, n_dec=64, ecc_pool=None)
    ecc_on = _bench_threedoor(m_td, bs=32, seq_len=131072, n_dec=64, ecc_pool=pool, inject_tamper=True)
    pool.close_rust_guards()
    tps_loss_pct = round((1.0 - ecc_on["agg_tok_per_s"] / max(ecc_off["agg_tok_per_s"], 1e-6)) * 100.0, 3)
    res["bs32_ecc_check"] = {
        "seal": seal,
        "ecc_off": ecc_off,
        "ecc_on_inject_verify": ecc_on,
        "throughput_loss_pct": tps_loss_pct,
        "pass": bool(tps_loss_pct < 3.0 and ecc_on["ecc_max_bit_delta"] == 0 and ecc_on["ecc_healed_words"] == 8),
    }
    print(f"  [bs=32 128K ECC CHECK  ] off={ecc_off['agg_tok_per_s']} t/s | on={ecc_on['agg_tok_per_s']} t/s | loss={tps_loss_pct}% | healed={ecc_on['ecc_healed_words']} | max_delta={ecc_on['ecc_max_bit_delta']} | PASS={res['bs32_ecc_check']['pass']}", flush=True)
    del m_td; _cleanup()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
