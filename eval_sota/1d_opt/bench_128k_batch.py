#!/usr/bin/env python3
"""Gate S1.4: 128K Batching Wall on 96 GB Blackwell (bs=1, 4, 8, 16, 32 ZERO OOM vs Native BF16 OOM@8)."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jpi_split_blackwell import fuse_jpi_llama31_model
from threedoor_llama31_blackwell import ThreeDoorLlama31Blackwell

OUT = HERE.parent / "results" / "s1_batch_wall.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
MODEL_DIR = HERE.parents[1] / "data" / "Meta-Llama-3.1-8B-Instruct"


@torch.no_grad()
def test_native_bf16_bs(bs: int, seq_len: int = 131072) -> dict:
    from transformers.cache_utils import DynamicCache
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        cfg = m.config
        cache = DynamicCache()
        for li in range(cfg.num_hidden_layers):
            k = torch.empty((bs, cfg.num_key_value_heads, seq_len, cfg.hidden_size // cfg.num_attention_heads), device="cuda:0", dtype=torch.bfloat16)
            v = torch.empty_like(k)
            cache.update(k, v, li)
        inp = torch.full((bs, 1), 128000, device="cuda:0")
        pos = torch.full((bs, 1), seq_len, device="cuda:0")
        _ = m(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        pk_gb = torch.cuda.max_memory_allocated() / (1024**3)
        del cache, m
        gc.collect()
        torch.cuda.empty_cache()
        return {"bs": bs, "oom": False, "peak_vram_gb": round(pk_gb, 2)}
    except torch.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"bs": bs, "oom": True, "peak_vram_gb": None}
    except RuntimeError as e:
        gc.collect()
        torch.cuda.empty_cache()
        return {"bs": bs, "oom": "out of memory" in str(e).lower(), "error": str(e)[:120]}


@torch.no_grad()
def test_threedoor_bs(model, bs: int, n_dec: int = 32) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    eng = ThreeDoorLlama31Blackwell(model, batch_size=bs, sink_size=4, hot_window=4096, splits=8 if bs <= 8 else 4, device="cuda:0")
    _ = eng.decode_n_tokens_graph(4, start_pos=131072, hot_len=4096)
    ms = eng.decode_n_tokens_graph(n_dec, start_pos=131072, hot_len=4096)
    pk_gb = torch.cuda.max_memory_allocated() / (1024**3)
    kv_gb = eng.kv_vram_gb()
    agg_tps = (bs * n_dec) / (ms / 1000.0)
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "bs": bs, "oom": False,
        "peak_vram_gb": round(pk_gb, 2),
        "kv_hot_vram_gb": round(kv_gb, 2),
        "ms_per_step": round(ms / n_dec, 2),
        "agg_tok_per_s": round(agg_tps, 1),
    }


def main() -> None:
    nat_rows = []
    for bs in (1, 4, 8):
        r = test_native_bf16_bs(bs)
        nat_rows.append(r)
        print(f"  [Native BF16 128K bs={bs:2d}] {r}", flush=True)
        if r["oom"]:
            break

    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to("cuda:0").eval()
    w_info = fuse_jpi_llama31_model(m, use_corr=False, verify_first_layer=False)
    td_rows = []
    for bs in (1, 4, 8, 16, 32):
        r = test_threedoor_bs(m, bs, n_dec=32)
        td_rows.append(r)
        print(f"  [ThreeDoor   128K bs={bs:2d}] {r}", flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()

    nat_oom_at_8 = any(r["bs"] == 8 and r["oom"] for r in nat_rows) or any(r["bs"] < 8 and r["oom"] for r in nat_rows)
    td_all_ok = all(not r["oom"] for r in td_rows) and len(td_rows) == 5
    passed = bool(td_all_ok and nat_oom_at_8)
    res = {
        "gate": "Gate S1.4",
        "pass": passed,
        "threedoor_weight_gb": w_info["total_weight_gb"],
        "native_bf16_128k": nat_rows,
        "threedoor_elastic_128k": td_rows,
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Gate S1.4] {'PASS' if passed else 'FAIL'} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
