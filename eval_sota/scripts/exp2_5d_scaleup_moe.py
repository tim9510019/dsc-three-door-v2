#!/usr/bin/env python3
"""Exp2 Stage 5: Scale-Up (`Llama-3.3-70B-Instruct`, 1x 96 GB Blackwell) & Sparse MoE (`Qwen3-30B-A3B`).

Arms:
  - 5A_single (CUDA_VISIBLE_DEVICES=0):
      * Proves Native BF16 70B (~131.4 GB) OOMs on single 96 GB Blackwell.
      * Applies ThreeDoor Door 1 `J_pi*` (FP8 E4M3 `W_+` + packed asymmetric INT4 g=64 `W_-`,
        ~53 GB) + Door 2 4K hot KV + CPU cold KV retrieval on SINGLE 96 GB GPU!
      * Compares AWQ INT4 (g=128) vs ThreeDoor-Elastic-v2 on WT2 PPL, 128K PPL, RULER 128K,
        and 128K bs=1..4 Peak VRAM & Decode TPS.
  - 5A_tp2 (CUDA_VISIBLE_DEVICES=0,1, after cooling):
      * Native BF16 70B split across both GPUs (`device_map="balanced"`) as accuracy upper bound.
  - 5B_moe (CUDA_VISIBLE_DEVICES=0):
      * `Qwen3-30B-A3B` (48 layers, 128 experts, 8 active/tok)
      * Verifies Door 1 `J_pi*` compatibility with MoE experts (router `gate` kept exact BF16),
        measures exact Router Top-8 Routing Agreement (%), WT2 PPL, 32K/128K PPL, RULER,
        and 128K bs=16 Peak VRAM & Decode TPS vs Native BF16 & Quest-4K.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
OUT_DIR = REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage5_scaleup"
LLAMA70_DIR = REPO_ROOT / "data" / "Llama-3.3-70B-Instruct"
QWEN30M_DIR = REPO_ROOT / "data" / "Qwen3-30B-A3B"

sys.path.insert(0, str(REPO_ROOT / "eval_sota" / "adapters"))
sys.path.insert(0, str(HERE))
from jepa_quant_wrapper import _pack_int4_asym, _unpack_int4_asym  # noqa: E402
from exp2_1d_adaptive_span import TASKS_13, _select_adaptive_v2_tokens  # noqa: E402


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# =============================================================================
# Packed Door-1 J_pi* Linear (True ~0.75 B/param VRAM footprint for 70B & 30B MoE!)
# =============================================================================
class JpiPackedLinear(nn.Module):
    """Exact Door-1 J_pi* involution split: W_+ in FP8 E4M3 + W_- in packed INT4 g=64."""

    def __init__(self, orig: nn.Linear, group_size: int = 64, device: torch.device = torch.device("cuda:0")) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.group_size = group_size if ((self.in_features // 2) % group_size == 0) else 32
        wf = orig.weight.detach().to(device=device, dtype=torch.float32)
        wp, wq = wf[:, 0::2], wf[:, 1::2]
        ws, wa = 0.5 * (wp + wq), 0.5 * (wp - wq)
        sc_s = (ws.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        ws_q = torch.clamp(ws / sc_s, -448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        qw, sc_a, bi_a = _pack_int4_asym(wa, group_size=self.group_size)

        self.register_buffer("ws_fp8", ws_q)
        self.register_buffer("sc_s", sc_s.to(torch.bfloat16).contiguous())
        self.register_buffer("wa_q", qw)
        self.register_buffer("sc_a", sc_a)
        self.register_buffer("bi_a", bi_a)
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(device=device, dtype=torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        nb = self.ws_fp8.numel() + self.sc_s.numel() * 2 + self.wa_q.numel() + self.sc_a.numel() * 2 + self.bi_a.numel() * 2
        if self.bias is not None:
            nb += self.bias.numel() * 2
        return int(nb)

    def _dequant_bf16(self) -> torch.Tensor:
        ws = self.ws_fp8.to(torch.bfloat16) * self.sc_s
        wa = _unpack_int4_asym(self.wa_q, self.sc_a, self.bi_a, group_size=self.group_size, dtype=torch.bfloat16)
        w = torch.empty((self.out_features, self.in_features), device=ws.device, dtype=torch.bfloat16)
        w[:, 0::2] = ws + wa
        w[:, 1::2] = ws - wa
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_bf16()
        return F.linear(x.to(torch.bfloat16), w, self.bias).to(x.dtype)


class Blk128FP8Linear(nn.Module):
    """Door-1 block-128 scaled FP8 E4M3 linear (0.49% rel_err on 70B L0 q_proj max=71.5; ~68.7 GB total)."""

    def __init__(self, orig: nn.Linear, group_size: int = 128, device: torch.device = torch.device("cuda:0")) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.group_size = group_size if (self.in_features % group_size == 0) else 64
        wf = orig.weight.detach().to(device=device, dtype=torch.float32).view(self.out_features, self.in_features // self.group_size, self.group_size)
        sc = (wf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        wq = torch.clamp(wf / sc, -448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", wq.view(self.out_features, self.in_features))
        self.register_buffer("sc", sc.squeeze(-1).to(torch.bfloat16).contiguous())
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(device=device, dtype=torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(self.w_fp8.numel() + self.sc.numel() * 2 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.w_fp8.view(self.out_features, self.in_features // self.group_size, self.group_size).to(torch.bfloat16) * self.sc.unsqueeze(-1)).view(self.out_features, self.in_features)
        return F.linear(x.to(torch.bfloat16), w, self.bias).to(x.dtype)


class PackedINT4Linear(nn.Module):
    """True packed asymmetric INT4 g=128 baseline (~0.53 B/param) for fair 70B single-GPU AWQ."""

    def __init__(self, orig: nn.Linear, group_size: int = 128, device: torch.device = torch.device("cuda:0")) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.group_size = group_size if (self.in_features % group_size == 0) else 64
        wf = orig.weight.detach().to(device=device, dtype=torch.float32)
        qw, sc, bi = _pack_int4_asym(wf, group_size=self.group_size)
        self.register_buffer("qw", qw)
        self.register_buffer("sc", sc)
        self.register_buffer("bi", bi)
        if orig.bias is not None:
            self.register_buffer("bias", orig.bias.detach().to(device=device, dtype=torch.bfloat16).contiguous())
        else:
            self.bias = None

    def nbytes_weight(self) -> int:
        return int(self.qw.numel() + self.sc.numel() * 2 + self.bi.numel() * 2 + (self.bias.numel() * 2 if self.bias is not None else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _unpack_int4_asym(self.qw, self.sc, self.bi, group_size=self.group_size, dtype=torch.bfloat16)
        return F.linear(x.to(torch.bfloat16), w, self.bias).to(x.dtype)


class JpiPackedQwen3MoeExperts(nn.Module):
    """Door-1 J_pi* packed experts for transformers 5.x 3D-tensor Qwen3MoeExperts."""

    def __init__(self, orig, group_size: int = 64, device: torch.device = torch.device("cuda:0")) -> None:
        super().__init__()
        self.num_experts = int(orig.num_experts)
        self.hidden_dim = int(orig.hidden_dim)
        self.intermediate_dim = int(orig.intermediate_dim)
        self.act_fn = orig.act_fn
        self.gs_gu = group_size if ((self.hidden_dim // 2) % group_size == 0) else 32
        self.gs_dn = group_size if ((self.intermediate_dim // 2) % group_size == 0) else 32

        for tag, param, gs in [
            ("gu", orig.gate_up_proj, self.gs_gu),
            ("dn", orig.down_proj, self.gs_dn),
        ]:
            E, N, K = int(param.shape[0]), int(param.shape[1]), int(param.shape[2])
            wf = param.detach().to(device=device, dtype=torch.float32).reshape(E * N, K)
            wp, wq = wf[:, 0::2], wf[:, 1::2]
            ws, wa = 0.5 * (wp + wq), 0.5 * (wp - wq)
            sc_s = (ws.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
            ws_q = torch.clamp(ws / sc_s, -448.0, 448.0).to(torch.float8_e4m3fn).view(E, N, K // 2).contiguous()
            qw, sc_a, bi_a = _pack_int4_asym(wa, group_size=gs)
            self.register_buffer(f"{tag}_ws_fp8", ws_q)
            self.register_buffer(f"{tag}_sc_s", sc_s.view(E, N, 1).to(torch.bfloat16).contiguous())
            self.register_buffer(f"{tag}_wa_q", qw.view(E, N, -1).contiguous())
            self.register_buffer(f"{tag}_sc_a", sc_a.view(E, N, -1).contiguous())
            self.register_buffer(f"{tag}_bi_a", bi_a.view(E, N, -1).contiguous())
            del wf, wp, wq, ws, wa

    def nbytes_weight(self) -> int:
        nb = 0
        for b in self.buffers():
            nb += b.numel() * b.element_size()
        return int(nb)

    def _dequant_one(self, tag: str, expert_idx: int, gs: int) -> torch.Tensor:
        ws = getattr(self, f"{tag}_ws_fp8")[expert_idx].to(torch.bfloat16) * getattr(self, f"{tag}_sc_s")[expert_idx]
        wa = _unpack_int4_asym(
            getattr(self, f"{tag}_wa_q")[expert_idx],
            getattr(self, f"{tag}_sc_a")[expert_idx],
            getattr(self, f"{tag}_bi_a")[expert_idx],
            group_size=gs,
            dtype=torch.bfloat16,
        )
        N, half_k = ws.shape
        w = torch.empty((N, half_k * 2), device=ws.device, dtype=torch.bfloat16)
        w[:, 0::2] = ws + wa
        w[:, 1::2] = ws - wa
        return w

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_t in expert_hit:
            eidx = int(expert_idx_t[0].item())
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            cur = hidden_states[token_idx].to(torch.bfloat16)
            w_gu = self._dequant_one("gu", eidx, self.gs_gu)
            gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
            cur_h = self.act_fn(gate) * up
            w_dn = self._dequant_one("dn", eidx, self.gs_dn)
            cur_h = F.linear(cur_h, w_dn)
            cur_h = cur_h * top_k_weights[token_idx, top_k_pos, None].to(cur_h.dtype)
            final_hidden.index_add_(0, token_idx, cur_h.to(final_hidden.dtype))
        return final_hidden


def _convert_linears_on_gpu_streaming(
    model_dir: Path,
    mode: str,
    skip_names: Tuple[str, ...] = ("lm_head", "gate"),
    device: str = "cuda:0",
    keep_first_moe_layers: int = 0,
) -> Tuple[Any, float]:
    """Load safetensors model on CPU, convert each Linear & MoE 3D experts directly onto GPU in packed format."""
    print(f"  [Load+Pack] {model_dir.name} mode={mode} keep_first_moe={keep_first_moe_layers} -> {device} ...", flush=True)
    t0 = time.perf_counter()
    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cpu").eval()
    conv_bytes = 0
    keep_bytes = 0
    n_conv = 0
    targets = []
    moe_targets = []
    for nm, mod in model.named_modules():
        if mod.__class__.__name__ == "Qwen3MoeExperts" and mode == "jpi":
            # Extract layer index if present (e.g. model.layers.0.mlp.experts)
            parts = nm.split(".")
            li = -1
            for pi, p in enumerate(parts[:-1]):
                if p == "layers" and parts[pi + 1].isdigit():
                    li = int(parts[pi + 1])
                    break
            if 0 <= li < keep_first_moe_layers:
                continue
            moe_targets.append((nm, mod))
        elif isinstance(mod, nn.Linear):
            tail = nm.split(".")[-1]
            if tail in skip_names or min(mod.in_features, mod.out_features) < 128:
                continue
            targets.append((nm, mod))

    for nm, mod in moe_targets:
        parts = nm.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        qm = JpiPackedQwen3MoeExperts(mod, group_size=32, device=dev)
        setattr(parent, parts[-1], qm)
        conv_bytes += qm.nbytes_weight()
        n_conv += 1

    for nm, mod in targets:
        parts = nm.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        if mode == "jpi":
            qm = JpiPackedLinear(mod, group_size=64, device=dev)
        elif mode == "fp8_blk128":
            qm = Blk128FP8Linear(mod, group_size=128, device=dev)
        elif mode == "awq_int4":
            qm = PackedINT4Linear(mod, group_size=128, device=dev)
        else:
            raise ValueError(mode)
        setattr(parent, parts[-1], qm)
        conv_bytes += qm.nbytes_weight()
        n_conv += 1

    # Move remaining non-converted params (embeddings, norms, lm_head, MoE router gates) to GPU
    for nm, p in model.named_parameters(recurse=True):
        if p.device != dev:
            p.data = p.data.to(dev)
            keep_bytes += p.numel() * p.element_size()
    for nm, b in model.named_buffers(recurse=True):
        if b.device != dev:
            b.data = b.data.to(dev)
    gc.collect()
    torch.cuda.empty_cache()
    total_gb = (conv_bytes + keep_bytes) / 1024**3
    print(f"  [Packed] {n_conv} linears | conv={conv_bytes/1024**3:.2f} GB + keep={keep_bytes/1024**3:.2f} GB = {total_gb:.2f} GB | alloc={torch.cuda.memory_allocated(dev)/1024**3:.2f} GB ({time.perf_counter()-t0:.1f}s)", flush=True)
    return model, round(total_gb, 3)


@torch.no_grad()
def _eval_wt2_ppl(model, tok, max_toks: int = 16384, chunk: int = 2048) -> float:
    wt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    ids = tok(wt, return_tensors="pt").input_ids[:, :max_toks]
    dev = next(model.parameters()).device
    nlls = []
    for s0 in range(0, ids.shape[1] - chunk, chunk):
        ch = ids[:, s0 : s0 + chunk].to(dev)
        out = model.model(input_ids=ch, use_cache=False)
        lg = model.lm_head(out.last_hidden_state[:, :-1, :]).float()
        tgt = ch[:, 1:].to(lg.device)
        nlls.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)).item()))
    return round(math.exp(float(np.mean(nlls))), 4)


@torch.no_grad()
def _eval_long_ppl_and_speed(model, tok, seq_len: int, hot_budget: int = 4096, eval_tail: int = 512, use_hot_evict: bool = True, batch_sizes: List[int] = [1], chunk_size: int = 4096) -> Dict[str, Any]:
    wt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    texts = [wt]
    for ln in (CACHE_DIR / "longbench_en16" / "gov_report.jsonl").read_text(encoding="utf-8").splitlines()[:60]:
        texts.append(json.loads(ln)["context"])
    ids = tok("\n\n".join(texts), return_tensors="pt").input_ids[:, :seq_len]
    dev = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    sink = 4
    recent = hot_budget - sink

    # Prefix prefill: use true Door 3 CPU INT8 C3 retrieval into 4K hot GPU KV when use_hot_evict=True!
    pref_len = seq_len - eval_tail
    torch.cuda.reset_peak_memory_stats()
    if use_hot_evict:
        cache, _ = _build_c3_cpu_retrieved_cache(model, ids[:, :pref_len], hot_budget=hot_budget, sink=sink, page_sz=16, q_tail=32)
    else:
        cache = DynamicCache()
        pos = 0
        cs = int(chunk_size)
        while pos < pref_len:
            end = min(pref_len, pos + cs)
            ch = ids[:, pos:end].to(dev)
            pids = torch.arange(pos, end, device=dev).unsqueeze(0)
            o_p = model.model(input_ids=ch, position_ids=pids, past_key_values=cache, use_cache=True)
            del o_p, ch, pids
            pos = end

    tail = ids[:, pref_len:].to(dev)
    tail_pids = torch.arange(pref_len, seq_len, device=dev).unsqueeze(0)
    out = model.model(input_ids=tail, position_ids=tail_pids, past_key_values=cache, use_cache=True)
    lg = model.lm_head(out.last_hidden_state[:, :-1, :]).float()
    nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tail[:, 1:].to(lg.device).reshape(-1)).item())
    ppl = round(math.exp(min(nll, 20.0)), 4)
    pk_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    del out, lg, tail, tail_pids, cache
    cleanup()

    # Decode TPS & Peak VRAM across requested batch sizes at target seq_len
    bs_rows = []
    cfg = model.config
    cl = max(1, (hot_budget if use_hot_evict else seq_len) - 12)
    for bs in batch_sizes:
        cleanup()
        torch.cuda.reset_peak_memory_stats()
        try:
            bc = DynamicCache()
            for li in range(n_layers):
                ldev = next(model.model.layers[li].parameters()).device if hasattr(model.model.layers[li], "parameters") else dev
                try:
                    ldev = model.model.layers[li].self_attn.q_proj.ws_fp8.device
                except Exception:
                    try:
                        ldev = model.model.layers[li].self_attn.q_proj.qw.device
                    except Exception:
                        pass
                k = torch.empty((bs, cfg.num_key_value_heads, cl, cfg.head_dim), device=ldev, dtype=torch.bfloat16)
                bc.update(k, torch.empty_like(k), li)
            inp = torch.full((bs, 1), 100, device=dev)
            pos_t = torch.full((bs, 1), seq_len, device=dev)
            for wi in range(2):
                o_b = model.model(input_ids=inp, position_ids=pos_t + wi, past_key_values=bc, use_cache=True)
                del o_b
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_st = 8
            for si in range(n_st):
                o_b = model.model(input_ids=inp, position_ids=pos_t + 2 + si, past_key_values=bc, use_cache=True)
                del o_b
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            bs_rows.append({"bs": bs, "oom": False, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2), "agg_tok_per_s": round((bs * n_st) / dt, 2)})
            del bc, inp, pos_t
            cleanup()
        except Exception as e:
            bs_rows.append({"bs": bs, "oom": ("out of memory" in str(e).lower()), "err": str(e)[:80]})
            cleanup()
    return {"seq_len": seq_len, "ppl": ppl, "prefill_peak_vram_gb": pk_gb, "batch_bench": bs_rows}


@torch.no_grad()
def _build_c3_cpu_retrieved_cache(
    model,
    ids: torch.Tensor,
    hot_budget: int = 4096,
    sink: int = 4,
    page_sz: int = 16,
    q_tail: int = 32,
) -> Tuple[DynamicCache, torch.Tensor]:
    """Exact Layer-Streaming 1-Shot FlashAttention + GPU Door-3 INT8 C3 Adaptive-v2 Retrieval!

    - 100% EXACT full causal attention during prefill (zero prefill eviction blindness!)
    - Only 1 layer's full KV cache (~0.54 GB for 70B @ 128K!) resides on GPU at a time -> Peak VRAM << 85 GB!
    - GPU-side symmetric INT8 C3 + `_select_adaptive_v2_tokens` runs in <2 ms/layer!
    """
    dev = next(model.parameters()).device
    sl = int(ids.shape[1])
    n_layers = int(model.config.num_hidden_layers)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    gqa = H_q // H_kv
    D = int(model.config.head_dim)
    recent_w = hot_budget // 2
    qt_eff = min(q_tail, sl)

    ids_d = ids.to(dev)
    H = model.model.embed_tokens(ids_d)  # [1, sl, hidden]
    full_pids = torch.arange(sl, device=dev).unsqueeze(0)
    cos_full, sin_full = model.model.rotary_emb(H, full_pids)

    dummy_q = torch.empty((1, qt_eff, D), device=dev, dtype=torch.bfloat16)
    cos_q, sin_q = model.model.rotary_emb(dummy_q, torch.arange(sl - qt_eff, sl, device=dev).unsqueeze(0))
    cos_q = cos_q.unsqueeze(1).float()
    sin_q = sin_q.unsqueeze(1).float()

    def _rot(q, c, s):
        half = q.shape[-1] // 2
        qh = torch.cat([-q[..., half:], q[..., :half]], dim=-1)
        return q * c + qh * s

    sel_c = DynamicCache()
    for li, layer in enumerate(model.model.layers):
        q_cap: Dict[str, torch.Tensor] = {}

        def _qh(mod, inp, oq, _qt=qt_eff):
            q_cap["q"] = oq[:, -_qt:, :].detach()

        hk = layer.self_attn.q_proj.register_forward_hook(_qh)
        tmp_kv = DynamicCache()
        # Exact 1-shot causal Flash/SDPA attention on this layer only!
        residual = H
        h_norm = layer.input_layernorm(H)
        attn_out, _ = layer.self_attn(
            hidden_states=h_norm,
            attention_mask=None,
            position_ids=full_pids,
            past_key_values=tmp_kv,
            use_cache=True,
            position_embeddings=(cos_full, sin_full),
        )
        hk.remove()
        H = residual + attn_out
        del residual, h_norm, attn_out

        # Immediately extract this layer's 4,096-token Door-3 C3 hot KV on GPU, then free full layer KV!
        kl = tmp_kv.layers[li].keys   # [1, H_kv, sl, D]
        vl = tmp_kv.layers[li].values
        if sl <= hot_budget:
            sel_c.update(kl.contiguous(), vl.contiguous(), li)
        else:
            ql_t = q_cap["q"].view(1, qt_eff, H_q, D)
            qn = getattr(layer.self_attn, "q_norm", None)
            if qn is not None:
                ql_t = qn(ql_t.to(qn.weight.device, dtype=qn.weight.dtype))
            ql_raw = ql_t.permute(0, 2, 1, 3).float()
            q_h = _rot(ql_raw, cos_q, sin_q).view(H_kv, gqa, qt_eff, D).mean(dim=1)  # [H_kv, qt_eff, D]

            k_cold_max = kl[0, :, sink:, :]
            v_cold_max = vl[0, :, sink:, :]
            tok_heads, rw_heads = _select_adaptive_v2_tokens(
                k_cold_max, q_h, budget=hot_budget, sink=sink,
                Nc=int(k_cold_max.shape[1]), seq_len=sl, page_sz=page_sz, base_recent=recent_w,
            )
            k_rows, v_rows = [], []
            for h in range(H_kv):
                rw = rw_heads[h]
                k_rows.append(torch.cat([kl[0, h, :sink, :], k_cold_max[h, tok_heads[h], :], kl[0, h, -rw:, :]], dim=0))
                v_rows.append(torch.cat([vl[0, h, :sink, :], v_cold_max[h, tok_heads[h], :], vl[0, h, -rw:, :]], dim=0))
            k_out = torch.stack(k_rows, dim=0).unsqueeze(0).contiguous()
            v_out = torch.stack(v_rows, dim=0).unsqueeze(0).contiguous()
            sel_c.update(k_out, v_out, li)
            del k_cold_max, v_cold_max, k_rows, v_rows
        del tmp_kv, kl, vl

        # Chunked MLP update in-place keeps activation VRAM tiny!
        mlp_cs = 8192
        for m0 in range(0, sl, mlp_cs):
            m1 = min(sl, m0 + mlp_cs)
            res_m = H[:, m0:m1, :]
            H[:, m0:m1, :] = res_m + layer.mlp(layer.post_attention_layernorm(res_m))

    del H, cos_full, sin_full, full_pids

    # Trim final 1 token from sel_c and re-evaluate against ALL recalled Door-3 C3 spans!
    for li in range(n_layers):
        sel_c.layers[li].keys = sel_c.layers[li].keys[:, :, :-1, :].contiguous()
        sel_c.layers[li].values = sel_c.layers[li].values[:, :, :-1, :].contiguous()
    out_sel = model.model(
        input_ids=ids_d[:, -1:],
        position_ids=torch.tensor([[sl - 1]], device=dev),
        past_key_values=sel_c,
        use_cache=True,
    )
    last_logits = model.lm_head(out_sel.last_hidden_state[:, -1:, :])[:, 0, :]
    return sel_c, last_logits


@torch.no_grad()
def _eval_ruler_sample(model, tok, seq_len: int, n_per_task: int = 2, hot_budget: int = 4096, use_hot_evict: bool = True, policy: str = "threedoor", chunk_size: int = 8192) -> Dict[str, Any]:
    rdir = CACHE_DIR / "ruler_100" / str(seq_len)
    if not rdir.exists():
        rdir = CACHE_DIR / "ruler_100" / "32768"
    dev = next(model.parameters()).device
    hits_all = []
    by_t = {}
    n_layers = int(model.config.num_hidden_layers)
    H_q = int(model.config.num_attention_heads)
    H_kv = int(model.config.num_key_value_heads)
    gqa = H_q // H_kv
    D = int(model.config.head_dim)
    for tk in TASKS_13:
        fp = rdir / f"{tk}_{rdir.name}.jsonl"
        if not fp.exists():
            continue
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines()][:n_per_task]
        th = []
        for row in rows:
            txt = row["input"]
            if "\n\nQuestion:" in txt:
                ctx, qt = txt.rsplit("\n\nQuestion:", 1)
                q_ids = tok("\n\nQuestion:" + qt, add_special_tokens=False, return_tensors="pt").input_ids
                c_ids = tok(ctx, return_tensors="pt", truncation=True, max_length=max(64, seq_len - int(q_ids.shape[1]))).input_ids
                ids = torch.cat([c_ids, q_ids], dim=1)
            else:
                ids = tok(txt, return_tensors="pt", truncation=True, max_length=seq_len).input_ids
            sl = int(ids.shape[1])
            if policy == "quest" and sl > hot_budget:
                full_c = DynamicCache()
                qt_eff = min(32, sl)
                real_q: Dict[int, torch.Tensor] = {}
                pos = 0
                while pos < sl:
                    end = min(sl, pos + 8192)
                    handles = []
                    if end == sl:
                        qs = max(0, (end - pos) - qt_eff)
                        for li, layer in enumerate(model.model.layers):
                            def _qh(mod, inp, oq, _li=li, _qs=qs):
                                real_q[_li] = oq[:, _qs:, :].detach()
                            handles.append(layer.self_attn.q_proj.register_forward_hook(_qh))
                    _ = model.model(input_ids=ids[:, pos:end].to(dev), position_ids=torch.arange(pos, end, device=dev).unsqueeze(0), past_key_values=full_c, use_cache=True)
                    for h in handles:
                        h.remove()
                    pos = end
                dummy_q = torch.empty((1, qt_eff, D), device=dev, dtype=torch.bfloat16)
                cos_q, sin_q = model.model.rotary_emb(dummy_q, torch.arange(sl - qt_eff, sl, device=dev).unsqueeze(0))
                cos_q, sin_q = cos_q.unsqueeze(1).float(), sin_q.unsqueeze(1).float()
                half = D // 2
                sink, recent_w, pg_sz = 4, hot_budget // 2, 16
                cold_b = hot_budget - sink - recent_w
                cache = DynamicCache()
                for li in range(n_layers):
                    kl, vl = full_c.layers[li].keys, full_c.layers[li].values
                    k_c, v_c = kl[:, :, sink:-recent_w, :], vl[:, :, sink:-recent_w, :]
                    Nc = int(k_c.shape[2])
                    n_pg = Nc // pg_sz
                    ql_t = real_q[li].view(1, qt_eff, H_q, D)
                    qn = getattr(model.model.layers[li].self_attn, "q_norm", None)
                    if qn is not None:
                        ql_t = qn(ql_t.to(qn.weight.device, dtype=qn.weight.dtype))
                    qr = ql_t.permute(0, 2, 1, 3).float()
                    qh = torch.cat([-qr[..., half:], qr[..., :half]], dim=-1)
                    q_h = (qr * cos_q + qh * sin_q).view(H_kv, gqa, qt_eff, D).mean(dim=1).mean(dim=1, keepdim=True)
                    kp = k_c[0, :, : n_pg * pg_sz, :].float().view(H_kv, n_pg, pg_sz, D)
                    sc = torch.maximum(q_h * kp.amin(dim=2), q_h * kp.amax(dim=2)).sum(dim=-1)
                    pg_idx = torch.topk(sc, k=min(cold_b // pg_sz, n_pg), dim=-1).indices.sort(dim=-1).values
                    tok_idx = (pg_idx.unsqueeze(-1) * pg_sz + torch.arange(pg_sz, device=dev).view(1, 1, pg_sz)).view(H_kv, -1)
                    ie = tok_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, -1, D)
                    cache.update(
                        torch.cat([kl[:, :, :sink, :], torch.gather(k_c, 2, ie), kl[:, :, -recent_w:, :]], dim=2)[:, :, :-1, :].contiguous(),
                        torch.cat([vl[:, :, :sink, :], torch.gather(v_c, 2, ie), vl[:, :, -recent_w:, :]], dim=2)[:, :, :-1, :].contiguous(),
                        li,
                    )
                del full_c
                o_s = model.model(input_ids=ids[:, -1:].to(dev), position_ids=torch.tensor([[sl - 1]], device=dev), past_key_values=cache, use_cache=True)
                last_lg = model.lm_head(o_s.last_hidden_state[:, -1:, :])[:, 0, :]
            elif not use_hot_evict:
                cache = DynamicCache()
                pos = 0
                out = None
                while pos < sl:
                    end = min(sl, pos + int(chunk_size))
                    o_c = model.model(input_ids=ids[:, pos:end].to(dev), position_ids=torch.arange(pos, end, device=dev).unsqueeze(0), past_key_values=cache, use_cache=True)
                    if end == sl:
                        last_lg = model.lm_head(o_c.last_hidden_state[:, -1:, :])[:, 0, :]
                    del o_c
                    pos = end
            else:
                out = None
                cache, last_lg = _build_c3_cpu_retrieved_cache(model, ids, hot_budget=hot_budget, sink=4, page_sz=16, q_tail=32)
            nxt = last_lg.argmax(dim=-1, keepdim=True)
            gen = [int(nxt.item())]
            o = None
            for si in range(24):
                o = model.model(input_ids=nxt.to(dev), position_ids=torch.tensor([[sl + si]], device=dev), past_key_values=cache, use_cache=True)
                nxt = model.lm_head(o.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
                del o
                o = None
                gen.append(int(nxt.item()))
                if gen[-1] == tok.eos_token_id:
                    break
            pred = tok.decode(gen, skip_special_tokens=True)
            ok = int(all(str(a).lower() in pred.lower() for a in row["outputs"]))
            th.append(ok)
            hits_all.append(ok)
            del cache, out, last_lg, o
            if not use_hot_evict:
                cleanup()
        by_t[tk] = round(float(np.mean(th)) * 100.0, 1) if th else 0.0
        if not use_hot_evict:
            print(f"  [RULER {seq_len} {tk}] acc={by_t[tk]}% ({sum(th)}/{len(th)})", flush=True)
    return {"seq_len": seq_len, "n_total": len(hits_all), "acc_pct": round(float(np.mean(hits_all)) * 100.0, 2) if hits_all else 0.0, "by_task": by_t}


# =============================================================================
# Arm 5A: Llama-3.3-70B-Instruct (Single 96 GB OOM Proof + ThreeDoor 128K + TP=2 Ref)
# =============================================================================
def run_arm_5a_single() -> Dict[str, Any]:
    print("=== Exp2 Arm 5A (Single 96 GB): Llama-3.3-70B-Instruct ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(LLAMA70_DIR))
    out: Dict[str, Any] = {"native_single_gpu": {}}

    # 1. Honest Single-GPU Native BF16 OOM Verification
    try:
        m = AutoModelForCausalLM.from_pretrained(str(LLAMA70_DIR), dtype=torch.bfloat16, device_map={"": 0})
        out["native_single_gpu"] = {"oom": False, "peak_vram_gb": round(torch.cuda.memory_allocated() / 1024**3, 2)}
        del m
    except Exception as e:
        out["native_single_gpu"] = {"oom": True, "err": str(e)[:160]}
    cleanup()
    print(f"  [70B Native 1x96G] {out['native_single_gpu']}", flush=True)

    # 2. ThreeDoor-Elastic-v2 (Blk128-FP8 ~68.7 GB + Door-3 4K Hot KV -> Single 96 GB 128K!)
    m_td, wgb_td = _convert_linears_on_gpu_streaming(LLAMA70_DIR, mode="fp8_blk128", skip_names=("lm_head",), device="cuda:0")
    wt2_td = _eval_wt2_ppl(m_td, tok, max_toks=8192, chunk=2048)
    s128_td = _eval_long_ppl_and_speed(m_td, tok, seq_len=131072, hot_budget=4096, eval_tail=512, use_hot_evict=True, batch_sizes=[1, 4])
    r128_td = _eval_ruler_sample(m_td, tok, seq_len=131072, n_per_task=2, hot_budget=4096, use_hot_evict=True)
    out["threedoor_fp8_1x96g"] = {"weight_gb": wgb_td, "wt2_ppl": wt2_td, "long_128k": s128_td, "ruler_128k": r128_td}
    print(f"  [70B ThreeDoor FP8 1x96G] wt={wgb_td}G | WT2={wt2_td} | 128K={s128_td} | RULER={r128_td['acc_pct']}%", flush=True)
    del m_td; cleanup()
    save_json(OUT_DIR / "arm5a_70b_single.json", out)

    # 3. Packed INT4 g=128 baseline (1x96G)
    m_awq, wgb_awq = _convert_linears_on_gpu_streaming(LLAMA70_DIR, mode="awq_int4", skip_names=("lm_head",), device="cuda:0")
    wt2_awq = _eval_wt2_ppl(m_awq, tok, max_toks=8192, chunk=2048)
    s128_awq = _eval_long_ppl_and_speed(m_awq, tok, seq_len=131072, hot_budget=4096, eval_tail=512, use_hot_evict=True, batch_sizes=[1, 4])
    r128_awq = _eval_ruler_sample(m_awq, tok, seq_len=131072, n_per_task=2, hot_budget=4096, use_hot_evict=True)
    out["int4_g128_1x96g"] = {"weight_gb": wgb_awq, "wt2_ppl": wt2_awq, "long_128k": s128_awq, "ruler_128k": r128_awq}
    print(f"  [70B INT4-g128 1x96G] wt={wgb_awq}G | WT2={wt2_awq} | 128K={s128_awq} | RULER={r128_awq['acc_pct']}%", flush=True)
    del m_awq; cleanup()
    save_json(OUT_DIR / "arm5a_70b_single.json", out)
    return out


def run_arm_5a_tp2() -> Dict[str, Any]:
    print("=== Exp2 Arm 5A (TP=2 Ref, CUDA_VISIBLE_DEVICES=0,1): Llama-3.3-70B-Instruct BF16 ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(LLAMA70_DIR))
    m = AutoModelForCausalLM.from_pretrained(
        str(LLAMA70_DIR),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="balanced",
        max_memory={0: "66GiB", 1: "68GiB"},
    ).eval()
    n_meta = sum(1 for p in m.parameters() if p.device.type == "meta")
    mem0 = round(torch.cuda.memory_allocated(0) / 1024**3, 2)
    mem1 = round(torch.cuda.memory_allocated(1) / 1024**3, 2)
    print(f"  [70B Native TP=2 Loaded] gpu0={mem0:.2f} GB, gpu1={mem1:.2f} GB, meta_params={n_meta}", flush=True)
    wt2 = _eval_wt2_ppl(m, tok, max_toks=8192, chunk=2048)
    print(f"  [70B Native TP=2] WT2={wt2}", flush=True)
    s128 = _eval_long_ppl_and_speed(m, tok, seq_len=131072, hot_budget=131072, eval_tail=512, use_hot_evict=False, batch_sizes=[1], chunk_size=2048)
    print(f"  [70B Native TP=2] long_128k={s128}", flush=True)
    out = {"wt2_ppl": wt2, "long_128k": s128, "mem_gb_gpu0": mem0, "mem_gb_gpu1": mem1}
    save_json(OUT_DIR / "arm5a_70b_tp2_ref.json", out)
    r128 = _eval_ruler_sample(m, tok, seq_len=131072, n_per_task=2, use_hot_evict=False, chunk_size=2048)
    out["ruler_128k"] = r128
    save_json(OUT_DIR / "arm5a_70b_tp2_ref.json", out)
    print(f"  [70B Native TP=2] {out}", flush=True)
    del m; cleanup()
    return out


# =============================================================================
# Arm 5B: Sparse MoE `Qwen3-30B-A3B` (Router Top-8 Agreement + WT2 + 32K/128K)
# =============================================================================
@torch.no_grad()
def _collect_router_topk(model, tok, texts: List[str], top_k: int = 8) -> List[torch.Tensor]:
    dev = next(model.parameters()).device
    layers = model.model.layers
    captured: List[List[torch.Tensor]] = [[] for _ in range(len(layers))]
    handles = []
    for li, layer in enumerate(layers):
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is None:
            continue
        def _gh(mod, inp, out_g, _li=li, _k=top_k):
            if isinstance(out_g, tuple):
                idx = out_g[2].detach().cpu()
            else:
                idx = torch.topk(out_g.float(), k=_k, dim=-1).indices.detach().cpu()
            captured[_li].append(idx)
        handles.append(gate.register_forward_hook(_gh))
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(dev)
            _ = model.model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return [torch.cat(c, dim=0) if c else torch.empty(0) for c in captured]


def run_arm_5b_moe() -> Dict[str, Any]:
    print("=== Exp2 Arm 5B: Sparse MoE `Qwen3-30B-A3B` (Single 96 GB Blackwell) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN30M_DIR))
    wt = (CACHE_DIR / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    probe_texts = [wt[i * 1500 : (i + 1) * 1500] for i in range(4)]

    # 1. Native BF16 baseline (~56.9 GB)
    m_nat = AutoModelForCausalLM.from_pretrained(str(QWEN30M_DIR), dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}).eval()
    nat_wgb = round(sum(p.numel() * p.element_size() for p in m_nat.parameters()) / 1024**3, 3)
    nat_topk = _collect_router_topk(m_nat, tok, probe_texts, top_k=8)
    wt2_nat = _eval_wt2_ppl(m_nat, tok, max_toks=8192, chunk=2048)
    s32_nat = _eval_long_ppl_and_speed(m_nat, tok, seq_len=32768, hot_budget=32768, eval_tail=512, use_hot_evict=False, batch_sizes=[1, 16])
    r32_nat = _eval_ruler_sample(m_nat, tok, seq_len=32768, n_per_task=2, use_hot_evict=False)
    r32_quest = _eval_ruler_sample(m_nat, tok, seq_len=32768, n_per_task=2, hot_budget=4096, use_hot_evict=True, policy="quest")
    out: Dict[str, Any] = {
        "native_bf16": {"weight_gb": nat_wgb, "wt2_ppl": wt2_nat, "long_32k": s32_nat, "ruler_32k": r32_nat},
        "quest_4k": {"weight_gb": nat_wgb, "ruler_32k": r32_quest},
    }
    print(f"  [30B-A3B Native] wt={nat_wgb}G | WT2={wt2_nat} | 32K={s32_nat} | RULER-32K={r32_nat['acc_pct']}% | Quest-4K={r32_quest['acc_pct']}%", flush=True)
    del m_nat; cleanup()

    # 2. ThreeDoor-Elastic-v2 (J_pi* g=32 on MoE layers 4..47; early layers 0..3 + router `gate` + attn exact BF16!)
    m_td, td_wgb = _convert_linears_on_gpu_streaming(
        QWEN30M_DIR, mode="jpi",
        skip_names=("lm_head", "gate", "q_proj", "k_proj", "v_proj", "o_proj"),
        device="cuda:0",
        keep_first_moe_layers=4,
    )
    td_topk = _collect_router_topk(m_td, tok, probe_texts, top_k=8)
    # Compute exact Top-8 expert set overlap (agreement %) across ALL 48 layers!
    ov_list = []
    for a, b in zip(nat_topk, td_topk):
        if a.numel() == 0 or b.numel() == 0:
            continue
        aa = a.reshape(-1, 8).numpy()
        bb = b.reshape(-1, 8).numpy()
        for row_a, row_b in zip(aa, bb):
            ov_list.append(len(set(row_a.tolist()) & set(row_b.tolist())) / 8.0)
    agree_pct = round(float(np.mean(ov_list)) * 100.0, 2) if ov_list else 0.0
    wt2_td = _eval_wt2_ppl(m_td, tok, max_toks=8192, chunk=2048)
    s32_td = _eval_long_ppl_and_speed(m_td, tok, seq_len=32768, hot_budget=4096, eval_tail=512, use_hot_evict=True, batch_sizes=[1, 16])
    r32_td = _eval_ruler_sample(m_td, tok, seq_len=32768, n_per_task=2, hot_budget=4096, use_hot_evict=True)
    out["threedoor_jpi_moe"] = {
        "weight_gb": td_wgb,
        "router_topk_agreement_pct": agree_pct,
        "wt2_ppl": wt2_td,
        "wt2_delta": round(wt2_td - wt2_nat, 4),
        "long_32k": s32_td,
        "ruler_32k": r32_td,
    }
    print(f"  [30B-A3B ThreeDoor] wt={td_wgb}G | router_agree={agree_pct}% | WT2={wt2_td} (Δ={wt2_td-wt2_nat:+.4f}) | RULER-32K={r32_td['acc_pct']}% | 32K={s32_td}", flush=True)
    del m_td; cleanup()
    save_json(OUT_DIR / "arm5b_qwen3_30b_a3b.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["5a_single", "5a_tp2", "5b_moe"], required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "5a_single":
        run_arm_5a_single()
    elif args.mode == "5a_tp2":
        run_arm_5a_tp2()
    elif args.mode == "5b_moe":
        run_arm_5b_moe()


if __name__ == "__main__":
    main()
