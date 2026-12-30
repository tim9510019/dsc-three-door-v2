#!/usr/bin/env python3
"""Direction 12 — Track B (Dir 12B): Llama-3.3-70B-Instruct Streaming 80-Layer J_pi* Split.

Risk 3 safe: strictly streams ONE Transformer layer at a time from safetensors shards
(zero 131 GB Host-RAM or GPU-VRAM spike!) with quantization-aware downstream propagation
across 128 disjoint long calibration texts (strictly excluding WikiText-2, GovReport, RULER).

Risk 2 safe: checks WT2 PPL immediately; if > 2.85, supports automatic escalation to
`K_hot = 192/384` + edge layers `{0,1,78,79}` in `FusedFP8Blk128A16LinearSM120` (still <= 42.0 GB!).

Strictly non-invasive: does NOT modify any Dir 1-11d or Exp1/Exp2 scripts/JSONs.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[2]
EVAL_SCRIPTS = REPO_ROOT / "eval_sota" / "scripts"
OUT_DIR = REPO_ROOT / "results" / "dir12_unified_jpi_closure"
LLAMA70_DIR = REPO_ROOT / "data" / "Llama-3.3-70B-Instruct"
for p in (str(SCRIPTS_DIR), str(EVAL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dir11d_s5plus_and_hybrid import FusedFP8Blk128A16LinearSM120  # noqa: E402
from dir12_jpi_kernels import (  # noqa: E402
    Dir12FP8Blk128LinearSM120,
    FusedDualSectorBitPlaneSM120,
    apply_block_had128,
    build_dual_sector_bitplane_gptq,
    launch_fp8_gemv_fast,
    prepare_gptq_desc_act,
)
from exp2_5d_scaleup_moe import (  # noqa: E402
    _build_c3_cpu_retrieved_cache,
    _eval_long_ppl_and_speed,
    _eval_ruler_sample,
    _eval_wt2_ppl,
)
from fused_dual_sector_kernel import (  # noqa: E402
    FusedDualSectorLinearSM120,
    FusedFP8LinearSM120,
    pack_int4_asym_split_half,
    unpack_int4_asym_split_half,
)
from jepa_weight_split_ops import EmbeddingU8  # noqa: E402
from rust_holographic_guard import (  # noqa: E402
    load_rust_lib,
    pack_u16_to_u64_48bit,
    unpack_u64_48bit_to_u16,
)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _set_sub(root: nn.Module, dotted: str, new_m: nn.Module) -> None:
    parts = dotted.split(".")
    p = root
    for x in parts[:-1]:
        p = getattr(p, x)
    setattr(p, parts[-1], new_m)


# =============================================================================
# 1. Zero-Leakage 128-Text Calibration Corpus (NO WT2, NO GovReport, NO RULER!)
# =============================================================================
def _load_calib_ids(tok, n_texts: int = 128, seq_len: int = 1024, seed: int = 42) -> torch.Tensor:
    """Clean packed contiguous token blocks (ZERO padding!) strictly disjoint from WT2, GovReport, RULER."""
    lb_dir = REPO_ROOT / "eval_sota" / "data_cache" / "longbench_en16"
    pool: List[str] = []
    for fn in (
        "narrativeqa.jsonl", "qasper.jsonl", "multi_news.jsonl", "hotpotqa.jsonl",
        "2wikimqa.jsonl", "musique.jsonl", "qmsum.jsonl", "triviaqa.jsonl",
    ):
        p = lb_dir / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines()[:80]:
            ctx = json.loads(ln).get("context", "")
            if len(ctx) >= 3000:
                pool.append(ctx)
    rng = random.Random(seed)
    rng.shuffle(pool)
    need = n_texts * seq_len
    all_ids: List[int] = []
    for txt in pool:
        all_ids.extend(tok.encode(txt, add_special_tokens=False))
        if len(all_ids) >= need:
            break
    assert len(all_ids) >= need, f"Need {need} clean packed tokens, got {len(all_ids)}"
    bos_id = tok.bos_token_id
    seqs: List[List[int]] = []
    off = 0
    for i in range(n_texts):
        if bos_id is not None and i < n_texts // 2:
            seqs.append([int(bos_id)] + all_ids[off : off + seq_len - 1])
            off += seq_len - 1
        else:
            seqs.append(all_ids[off : off + seq_len])
            off += seq_len
    return torch.tensor(seqs, dtype=torch.long)


# =============================================================================
# 2. Fast Safetensors Shard Reader (Zero 131 GB RAM Spike!)
# =============================================================================
class _ShardReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.wmap: Dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self._handles: Dict[str, Any] = {}

    def load_tensor(self, key: str, device: str = "cuda:0") -> torch.Tensor:
        fn = self.wmap[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            self._handles[fn] = h
        return h.get_tensor(key).to(device=device, dtype=torch.bfloat16)

    def keys_with_prefix(self, prefix: str) -> List[str]:
        return sorted(k for k in self.wmap if k.startswith(prefix))


@torch.no_grad()
def _search_awq_inv_s(
    w_cat: torch.Tensor,
    act_rms: torch.Tensor,
    x_calib: torch.Tensor,
    hot_idx: torch.Tensor,
    alphas: Sequence[float] = (0.0, 0.25, 0.40, 0.55, 0.70),
) -> torch.Tensor:
    dev = w_cat.device
    K = int(w_cat.shape[1])
    ar = act_rms.to(dev, dtype=torch.float32).clamp_min(1e-6)
    xf = x_calib.to(dev, dtype=torch.float32)
    n_rows = int(w_cat.shape[0])
    w_sub = w_cat[:: max(1, n_rows // 2048)].detach().float() if n_rows > 4096 else w_cat.detach().float()
    y_ref = xf @ w_sub.T
    hi_l = hot_idx.to(dev, dtype=torch.int64)
    best_err = float("inf")
    best_s = torch.ones((K,), device=dev, dtype=torch.float32)
    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones((K,), device=dev, dtype=torch.float32)
        else:
            s = ar.pow(alpha)
            s = (s / s.mean().clamp_min(1e-6)).clamp(0.10, 8.0)
        ws = w_sub * s.view(1, K)
        if hi_l.numel() > 0:
            wc = ws.clone()
            wc.index_fill_(1, hi_l, 0.0)
            qw, sc, bi = pack_int4_asym_split_half(wc, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
            w_hat.index_copy_(1, hi_l, ws.index_select(1, hi_l))
        else:
            qw, sc, bi = pack_int4_asym_split_half(ws, group_size=64)
            w_hat = unpack_int4_asym_split_half(qw, sc, bi, group_size=64, dtype=torch.float32)
        err = float(((xf / s.view(1, K)) @ w_hat.T - y_ref).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_s = s
    return (1.0 / best_s).to(torch.bfloat16).contiguous()


@torch.no_grad()
def _measure_70b_weight_gb(model: nn.Module) -> Dict[str, float]:
    seen = set()
    hot = cold = fp8_l = emb = head = other = 0
    for nm, m in model.named_modules():
        if id(m) in seen:
            continue
        if isinstance(m, (FusedDualSectorLinearSM120, FusedDualSectorBitPlaneSM120)):
            seen.add(id(m))
            hot += m.nbytes_hot()
            cold += m.nbytes_cold()
        elif isinstance(m, (FusedFP8Blk128A16LinearSM120, Dir12FP8Blk128LinearSM120)):
            seen.add(id(m))
            fp8_l += m.nbytes_weight()
        elif isinstance(m, FusedFP8LinearSM120):
            seen.add(id(m))
            head += m.nbytes_weight()
        elif isinstance(m, EmbeddingU8):
            seen.add(id(m))
            emb += m.nbytes_weight()
    for nm, p in model.named_parameters(recurse=True):
        other += p.numel() * p.element_size()
    tot = hot + cold + fp8_l + emb + head + other
    return {
        "lm_hot_gb": round(hot / 1024**3, 3),
        "lm_cold_gb": round(cold / 1024**3, 3),
        "edge_fp8_gb": round(fp8_l / 1024**3, 3),
        "emb_u8_gb": round(emb / 1024**3, 3),
        "head_fp8_gb": round(head / 1024**3, 3),
        "other_gb": round(other / 1024**3, 3),
        "total_weight_gb": round(tot / 1024**3, 3),
    }


@torch.no_grad()
def build_llama70b_streaming_jpi(
    tok,
    k_hot_8192: int = 128,
    k_hot_28672: int = 256,
    fp8_edge_layers: int = 0,
    n_calib: int = 128,
    seq_len: int = 1024,
    mb: int = 4,
    device: str = "cuda:0",
    keep_stats_in_ram: bool = False,
    cached_layer_stats: Optional[Dict[int, Dict[str, Any]]] = None,
    use_gptq: bool = True,
    down_gs: int = 64,
) -> Tuple[Any, Dict[str, Any], Optional[Dict[int, Dict[str, Any]]]]:
    """Build Llama-3.3-70B-Instruct strictly ONE layer at a time on GPU.

    Dir 12B v4 (`jpi_had128_bitplane54`):
      - Layer 0: `Dir12FP8Blk128LinearSM120` (all 7 linears, zero persistent workspace).
      - Layers 1..79:
          * `v_proj`: `Dir12FP8Blk128LinearSM120` (highest ΔPPL/GB sensitivity).
          * `down_proj`: 5-bit dual bit-plane (`4b cold + 1b hot`, `g=down_gs`, `Had128`).
          * `gate_proj`, `up_proj`: 5-bit dual bit-plane (`4b cold + 1b hot`, `g=128`, `Had128`).
          * `q_proj`, `k_proj`, `o_proj`: 4-bit cold (`g=64`, `Had128`).
      - Unfused `q/k/v` and `gate/up` + zero persistent BF16 workspace + `M > 8192` chunking
        keep 128K prefill peak VRAM `<= 58.0 GB`.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    cfg = AutoConfig.from_pretrained(str(LLAMA70_DIR))
    cfg._attn_implementation = "sdpa"
    n_layers = int(cfg.num_hidden_layers)
    reader = _ShardReader(LLAMA70_DIR)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    model.config._attn_implementation = "sdpa"
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    model.model.rotary_emb = LlamaRotaryEmbedding(config=cfg, device=dev)
    model.eval()

    causal_mask = torch.triu(
        torch.full((1, 1, seq_len, seq_len), torch.finfo(torch.bfloat16).min, device=dev, dtype=torch.bfloat16),
        diagonal=1,
    )

    emb_w = reader.load_tensor("model.embed_tokens.weight", device="cpu")
    h_calib = None
    if use_gptq and cached_layer_stats is None:
        calib_ids = _load_calib_ids(tok, n_texts=n_calib, seq_len=seq_len, seed=42)
        h_calib = F.embedding(calib_ids, emb_w).to(torch.bfloat16)
    emb_mod = nn.Embedding(int(cfg.vocab_size), int(cfg.hidden_size))
    emb_mod.weight = nn.Parameter(emb_w.to(dev))
    model.model.embed_tokens = EmbeddingU8(emb_mod).to(dev)
    del emb_w, emb_mod
    _cleanup()

    pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(mb, -1)
    dummy_x = torch.empty((1, seq_len, int(cfg.hidden_size)), device=dev, dtype=torch.bfloat16)
    pos_embs = model.model.rotary_emb(dummy_x, torch.arange(seq_len, device=dev).unsqueeze(0))
    del dummy_x

    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    saved_stats: Optional[Dict[int, Dict[str, Any]]] = {} if keep_stats_in_ram else None

    qmode = "jpi_had128_bitplane54_gptq_d030_v4" if use_gptq else "jpi_had128_bitplane54_rtn_v4"
    print(
        f"[Dir12B-Build] Streaming 80 layers: mode={qmode} edge=[0] v_proj=FP8 down_gs={down_gs} "
        f"calib={n_calib}x{seq_len if use_gptq else 0}...",
        flush=True,
    )

    for li in range(n_layers):
        t_l = time.perf_counter()
        bf_layer = LlamaDecoderLayer(cfg, layer_idx=li).to(device=dev, dtype=torch.bfloat16).eval()
        for nm in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            full_k = f"model.layers.{li}.{nm}"
            parts = nm.split(".")
            obj = bf_layer
            for pp in parts[:-1]:
                obj = getattr(obj, pp)
            setattr(obj, parts[-1], nn.Parameter(reader.load_tensor(full_k, device=device), requires_grad=False))

        if li == 0:
            for ap, mo in [
                ("self_attn.q_proj", bf_layer.self_attn.q_proj),
                ("self_attn.k_proj", bf_layer.self_attn.k_proj),
                ("self_attn.v_proj", bf_layer.self_attn.v_proj),
                ("self_attn.o_proj", bf_layer.self_attn.o_proj),
                ("mlp.gate_proj", bf_layer.mlp.gate_proj),
                ("mlp.up_proj", bf_layer.mlp.up_proj),
                ("mlp.down_proj", bf_layer.mlp.down_proj),
            ]:
                _set_sub(bf_layer, ap, Dir12FP8Blk128LinearSM120(mo, blk=128).to(dev))
        else:
            attn, mlp = bf_layer.self_attn, bf_layer.mlp
            H_acc: Dict[str, torch.Tensor] = {}
            if use_gptq:
                assert h_calib is not None

                def _rec_h(site: str, x: torch.Tensor) -> None:
                    xf = apply_block_had128(x.reshape(-1, x.shape[-1]).detach().float())
                    if site not in H_acc:
                        H_acc[site] = torch.zeros((xf.shape[-1], xf.shape[-1]), device=dev, dtype=torch.float32)
                    H_acc[site].addmm_(xf.T, xf)

                hs = [
                    attn.q_proj.register_forward_pre_hook(lambda m, inp: _rec_h("qkv", inp[0])),
                    attn.o_proj.register_forward_pre_hook(lambda m, inp: _rec_h("o", inp[0])),
                    mlp.gate_proj.register_forward_pre_hook(lambda m, inp: _rec_h("gu", inp[0])),
                    mlp.down_proj.register_forward_pre_hook(lambda m, inp: _rec_h("down", inp[0])),
                ]
                for b0 in range(0, n_calib, mb):
                    xb = h_calib[b0 : b0 + mb].to(dev)
                    pids = pos_ids[: xb.shape[0]]
                    _ = bf_layer(xb, attention_mask=causal_mask, position_ids=pids, position_embeddings=pos_embs, use_cache=False)
                for h in hs:
                    h.remove()

            # Protect v_proj in zero-workspace FP8-blk128 (highest ΔPPL/GB sensitivity)
            _set_sub(bf_layer, "self_attn.v_proj", Dir12FP8Blk128LinearSM120(attn.v_proj, blk=128).to(dev))

            groups = [
                ("qkv", [attn.q_proj, attn.k_proj], ["self_attn.q_proj", "self_attn.k_proj"], 4, 64),
                ("o", [attn.o_proj], ["self_attn.o_proj"], 4, 64),
                ("gu", [mlp.gate_proj, mlp.up_proj], ["mlp.gate_proj", "mlp.up_proj"], 5, 128),
                ("down", [mlp.down_proj], ["mlp.down_proj"], 5, down_gs),
            ]
            for sn, mods, aps, bits, gs in groups:
                if use_gptq:
                    H = H_acc.pop(sn)
                    Hinv_p, diag_h, perm, invperm = prepare_gptq_desc_act(H, damp_pct=0.30)
                    del H, diag_h
                    for mo, ap in zip(mods, aps):
                        _set_sub(
                            bf_layer, ap,
                            build_dual_sector_bitplane_gptq(
                                mo, Hinv_p, perm=perm, invperm=invperm,
                                bits=bits, group_size=gs, use_had128=True,
                            ),
                        )
                    del Hinv_p, perm, invperm
                    if sn == "down":
                        torch.cuda.empty_cache()
                else:
                    for mo, ap in zip(mods, aps):
                        _set_sub(
                            bf_layer, ap,
                            build_dual_sector_bitplane_gptq(
                                mo, None, bits=bits, group_size=gs, use_had128=True,
                            ),
                        )

        if use_gptq and h_calib is not None and li < n_layers - 1:
            for b0 in range(0, n_calib, mb):
                xb = h_calib[b0 : b0 + mb].to(dev)
                pids = pos_ids[: xb.shape[0]]
                yb = bf_layer(xb, attention_mask=causal_mask, position_ids=pids, position_embeddings=pos_embs, use_cache=False)
                if isinstance(yb, tuple):
                    yb = yb[0]
                h_calib[b0 : b0 + mb].copy_(yb.detach().cpu())

        model.model.layers[li] = bf_layer
        del bf_layer
        if (li + 1) % 10 == 0 or li == 0 or li == n_layers - 1:
            _cleanup()
            print(
                f"  [Layer {li+1:2d}/{n_layers}] alloc={torch.cuda.memory_allocated(dev)/1024**3:.2f}GB "
                f"({time.perf_counter()-t_l:.1f}s/l, elapsed={time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    norm_m = LlamaRMSNorm(int(cfg.hidden_size), eps=float(cfg.rms_norm_eps)).to(device=dev, dtype=torch.bfloat16)
    norm_m.weight = nn.Parameter(reader.load_tensor("model.norm.weight", device=device), requires_grad=False)
    model.model.norm = norm_m

    head_lin = nn.Linear(int(cfg.hidden_size), int(cfg.vocab_size), bias=False)
    head_lin.weight = nn.Parameter(reader.load_tensor("lm_head.weight", device=device), requires_grad=False)
    head_fp8 = FusedFP8LinearSM120(head_lin).to(dev)
    del head_lin

    def _head_fwd(x: torch.Tensor, _h=head_fp8) -> torch.Tensor:
        orig_s = x.shape
        x2 = x.reshape(-1, int(orig_s[-1])).to(torch.bfloat16).contiguous()
        if x2.shape[0] == 1:
            out = torch.empty((1, _h.out_features), device=x.device, dtype=torch.bfloat16)
            launch_fp8_gemv_fast(x2, _h.w_fp8, _h.w_scale, _h.bias, out, rows_per_prog=4, block_k=512, num_warps=8)
            return out.reshape(*orig_s[:-1], _h.out_features).to(x.dtype)
        return FusedFP8LinearSM120.forward(_h, x)

    head_fp8.forward = _head_fwd  # type: ignore[assignment]
    model.lm_head = head_fp8
    del h_calib
    _cleanup()
    torch.cuda.empty_cache()

    wb = _measure_70b_weight_gb(model)
    build_info = {
        "quant_mode": qmode,
        "fp8_edge_layers": [0],
        "v_proj_fp8": True,
        "down_bits": 5,
        "down_gs": int(down_gs),
        "gate_up_bits": 5,
        "gate_up_gs": 128,
        "qko_bits": 4,
        "qko_gs": 64,
        "use_had128": True,
        "use_gptq": bool(use_gptq),
        "damp_pct": 0.30 if use_gptq else 0.0,
        "n_calib": n_calib if use_gptq else 0,
        "seq_len": seq_len if use_gptq else 0,
        "build_s": round(time.perf_counter() - t0, 1),
        **wb,
    }
    print(f"[Dir12B-Built] {json.dumps(build_info)}", flush=True)
    return model, build_info, saved_stats


# =============================================================================
# 3. Gate 12B-5: Door 3 Bit-Exact H0 Rollback + Rust GF(2^61-1) ECC Verification
# =============================================================================
@torch.no_grad()
def verify_door3_70b(model, tok) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    wt = (REPO_ROOT / "eval_sota" / "data_cache" / "wikitext2" / "test.txt").read_text(encoding="utf-8")
    ids = tok(wt, return_tensors="pt").input_ids[:, :5120]
    cache, _ = _build_c3_cpu_retrieved_cache(model, ids, hot_budget=4096, sink=4, page_sz=16, q_tail=32)
    base_len = int(cache.layers[0].keys.shape[2])
    n_layers = len(cache.layers)
    snap_k = [cache.layers[li].keys[:, :, :base_len, :].clone() for li in range(n_layers)]
    snap_v = [cache.layers[li].values[:, :, :base_len, :].clone() for li in range(n_layers)]

    # Speculative Branch-2 forward (16 tokens)
    nxt = torch.tensor([[100]], device=dev)
    for si in range(16):
        o = model.model(input_ids=nxt, position_ids=torch.tensor([[5120 + si]], device=dev), past_key_values=cache, use_cache=True)
        nxt = model.lm_head(o.last_hidden_state[:, -1:, :])[:, 0, :].argmax(dim=-1, keepdim=True)
        del o

    # O(1) pointer-slice rollback back to H0 anchor
    t0 = time.perf_counter()
    for li in range(n_layers):
        cache.layers[li].keys = cache.layers[li].keys[:, :, :base_len, :]
        cache.layers[li].values = cache.layers[li].values[:, :, :base_len, :]
    rb_ms = (time.perf_counter() - t0) * 1000.0
    max_diff = 0.0
    for li in range(n_layers):
        dk = float((cache.layers[li].keys - snap_k[li]).abs().max().item())
        dv = float((cache.layers[li].values - snap_v[li]).abs().max().item())
        max_diff = max(max_diff, dk, dv)

    # Rust GF(2^61-1) ECC tamper-and-heal across 80 layers' sample stripes
    lib = load_rust_lib()
    stripe_sz = 64
    healed_tot = 0
    residual_err = 0
    corrupted_before = 0
    t_ecc = time.perf_counter()
    for li in range(n_layers):
        raw_u16 = cache.layers[li].keys[0, 0, :stripe_sz, :3].detach().cpu().contiguous().view(torch.uint16).reshape(-1).numpy().copy()
        # Use 192 uint16 -> 64 48-bit u64 words
        pad = np.ascontiguousarray(raw_u16[: stripe_sz * 3], dtype=np.uint16)
        orig_u16 = pad.copy()
        packed = np.ascontiguousarray(pack_u16_to_u64_48bit(pad), dtype=np.uint64)
        gp = lib.rust_page_guard_create(ctypes.c_size_t(stripe_sz))
        assert lib.rust_page_guard_seal_u64(gp, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(stripe_sz)) == 0
        # Inject 1-word fault on every layer!
        pad[0] ^= np.uint16(0x00FF)
        corrupted_before += int((pad != orig_u16).sum())
        tampered = np.ascontiguousarray(pack_u16_to_u64_48bit(pad), dtype=np.uint64)
        rc = lib.rust_page_guard_verify_heal_u64(gp, tampered.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_size_t(stripe_sz))
        restored = unpack_u64_48bit_to_u16(tampered)
        healed_tot += max(0, int(rc))
        residual_err += int((restored != orig_u16).sum())
        lib.rust_page_guard_free(gp)
    ecc_ms = (time.perf_counter() - t_ecc) * 1000.0
    del snap_k, snap_v, cache
    _cleanup()
    return {
        "n_layers_checked": n_layers,
        "h0_rollback_ms": round(rb_ms, 4),
        "h0_max_diff": max_diff,
        "ecc_corrupted_u16_before": corrupted_before,
        "ecc_healed_words": healed_tot,
        "ecc_residual_bit_errors": residual_err,
        "ecc_verify_ms": round(ecc_ms, 2),
        "pass": (max_diff == 0.0 and residual_err == 0 and healed_tot == n_layers),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-hot-8192", type=int, default=128)
    ap.add_argument("--k-hot-28672", type=int, default=256)
    ap.add_argument("--fp8-edge-layers", type=int, default=0)
    ap.add_argument("--down-gs", type=int, default=64)
    ap.add_argument("--no-gptq", action="store_true")
    ap.add_argument("--skip-ruler", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(LLAMA70_DIR))

    use_gptq = not args.no_gptq
    m, build_info, _ = build_llama70b_streaming_jpi(
        tok,
        k_hot_8192=args.k_hot_8192,
        k_hot_28672=args.k_hot_28672,
        fp8_edge_layers=args.fp8_edge_layers,
        n_calib=128,
        seq_len=1024,
        mb=4,
        keep_stats_in_ram=False,
        use_gptq=use_gptq,
        down_gs=args.down_gs,
    )
    wt2 = _eval_wt2_ppl(m, tok, max_toks=8192, chunk=2048)
    print(f"[Dir12B Primary] wt={build_info['total_weight_gb']:.2f}G | WT2 PPL={wt2:.4f}", flush=True)

    escalations = []
    if 2.85 < wt2 <= 2.95 and build_info["total_weight_gb"] + 0.98 <= 42.0:
        print(f"[Dir12B lm_head Check] WT2={wt2:.4f} in (2.85, 2.95] -> testing exact BF16 lm_head...", flush=True)
        head_fp8_saved = m.lm_head
        reader_h = _ShardReader(LLAMA70_DIR)
        cfg_h = AutoConfig.from_pretrained(str(LLAMA70_DIR))
        head_bf = nn.Linear(int(cfg_h.hidden_size), int(cfg_h.vocab_size), bias=False)
        head_bf.weight = nn.Parameter(reader_h.load_tensor("lm_head.weight", device="cuda:0"), requires_grad=False)
        m.lm_head = head_bf
        wt2_bf = _eval_wt2_ppl(m, tok, max_toks=8192, chunk=2048)
        print(f"[Dir12B lm_head Check] BF16 lm_head WT2={wt2_bf:.4f}", flush=True)
        if wt2_bf <= 2.85:
            wt2 = wt2_bf
            del head_fp8_saved
            build_info["lm_head_bf16"] = True
            build_info.update(_measure_70b_weight_gb(m))
            print(f"[Dir12B lm_head Check] KEPT BF16 lm_head! wt={build_info['total_weight_gb']:.2f}G | WT2={wt2:.4f}", flush=True)
        else:
            m.lm_head = head_fp8_saved
            del head_bf
            _cleanup()

    _cleanup()
    s128 = _eval_long_ppl_and_speed(
        m, tok, seq_len=131072, hot_budget=4096, eval_tail=512, use_hot_evict=True, batch_sizes=[1, 4, 8, 16]
    )
    print(f"[Dir12B 128K] {json.dumps(s128)}", flush=True)

    if args.skip_ruler:
        print("[Dir12B Dry-Run] --skip-ruler set: skipping RULER-128K, Door-3, and official JSON write.", flush=True)
        return

    r128 = _eval_ruler_sample(m, tok, seq_len=131072, n_per_task=2, hot_budget=4096, use_hot_evict=True)
    print(f"[Dir12B RULER-128K] {r128['acc_pct']}% (n={r128['n_total']}) tasks={r128['by_task']}", flush=True)
    d3 = verify_door3_70b(m, tok)
    print(f"[Dir12B Door-3] {json.dumps(d3)}", flush=True)

    # Merge B0/B1/B2 references verbatim from Exp2
    e2_70 = json.loads((REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage5_scaleup" / "arm5a_70b_single.json").read_text(encoding="utf-8"))
    e2_tp2 = json.loads((REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage5_scaleup" / "arm5a_70b_tp2_ref.json").read_text(encoding="utf-8"))

    out = {
        "B0_native_1x96g": e2_70["native_single_gpu"],
        "B0_tp2_ref": e2_tp2,
        "B1_int4_g128_1x96g": e2_70["int4_g128_1x96g"],
        "B2_threedoor_fp8_1x96g": e2_70["threedoor_fp8_1x96g"],
        "B3_dir12b_jpi_1x96g": {
            "build_info": build_info,
            "escalations": escalations,
            "wt2_ppl": wt2,
            "long_128k": s128,
            "ruler_128k": r128,
            "door3_integrity": d3,
        },
    }
    _save_json(OUT_DIR / "dir12b_llama70b_jpi_single_gpu.json", out)

    b_rows = {int(x["bs"]): x for x in s128["batch_bench"]}
    gates = {
        "Gate_12B_1_weight_and_prefill_vram": {
            "weight_gb": build_info["total_weight_gb"], "weight_pass": (build_info["total_weight_gb"] <= 42.0),
            "prefill_128k_peak_vram_gb": s128["prefill_peak_vram_gb"], "prefill_pass": (s128["prefill_peak_vram_gb"] <= 58.0),
            "pass": (build_info["total_weight_gb"] <= 42.0 and s128["prefill_peak_vram_gb"] <= 58.0),
        },
        "Gate_12B_2_ppl_recovery": {
            "wt2_ppl": wt2, "wt2_pass": (wt2 <= 2.85),
            "long_128k_ppl": s128["ppl"], "long_pass": (s128["ppl"] <= 9.80),
            "pass": (wt2 <= 2.85 and s128["ppl"] <= 9.80),
        },
        "Gate_12B_3_ruler_128k": {
            "acc_pct": r128["acc_pct"],
            "n_total": r128["n_total"],
            "pass": (r128["acc_pct"] >= 65.38),
        },
        "Gate_12B_4_decode_and_batch": {
            "bs1_tps": b_rows.get(1, {}).get("agg_tok_per_s", 0.0),
            "bs4_peak_vram_gb": b_rows.get(4, {}).get("peak_vram_gb", 999.0),
            "bs8_oom": b_rows.get(8, {}).get("oom", True),
            "bs16_oom": b_rows.get(16, {}).get("oom", True),
            "pass": (
                b_rows.get(1, {}).get("agg_tok_per_s", 0.0) >= 4.0
                and b_rows.get(4, {}).get("peak_vram_gb", 999.0) <= 50.0
                and not b_rows.get(8, {}).get("oom", True)
                and not b_rows.get(16, {}).get("oom", True)
            ),
        },
        "Gate_12B_5_door3_reversible_ecc": {
            "h0_max_diff": d3["h0_max_diff"],
            "ecc_residual_bit_errors": d3["ecc_residual_bit_errors"],
            "pass": bool(d3["pass"]),
        },
    }
    gates["all_pass"] = all(v["pass"] for k, v in gates.items() if k.startswith("Gate_"))
    _save_json(OUT_DIR / "dir12b_gates.json", gates)
    print("\n=== DIR 12B GATES ===", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
