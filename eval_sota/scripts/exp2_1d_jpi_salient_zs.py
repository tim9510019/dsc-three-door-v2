#!/usr/bin/env python3
"""Exp2 Stage 1D Polish: Zero-shot activation-salient `J_pi*` (`k_hot=64` salient channels).

Calibrates strictly on 32 unlabeled WikiText-2 TRAIN chunks (zero overlap with test sets!)
and evaluates `threedoor_jpi_salient` on ALL 6/6 Zero-Shot QA official splits (30,737 items),
appending results directly into `eval_sota/results/exp2/stage1_1d/zeroshot_6_summary.json`.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CACHE_DIR = REPO_ROOT / "eval_sota" / "data_cache"
OUT_DIR = REPO_ROOT / "eval_sota" / "results" / "exp2" / "stage1_1d"
MODEL_DIR = REPO_ROOT / "data" / "Meta-Llama-3.1-8B-Instruct"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "eval_sota" / "adapters"))
from exp2_1d_adaptive_span import _score_mc_batch, append_jsonl, save_json  # noqa: E402
from jepa_quant_wrapper import _pack_int4_asym, _unpack_int4_asym  # noqa: E402


@torch.no_grad()
def _collect_wt2_train_rms(model, tok, n_chunks: int = 32, seq_len: int = 512) -> Dict[str, torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tok(txt, return_tensors="pt").input_ids[:, : n_chunks * seq_len]
    dev = next(model.parameters()).device

    sq_map: Dict[str, torch.Tensor] = {}
    cnt_map: Dict[str, int] = {}
    handles = []
    for li, layer in enumerate(model.model.layers):
        for nm, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj),
        ]:
            key = f"L{li}.{nm}"
            def _h(m, inp, _k=key):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                if _k not in sq_map:
                    sq_map[_k] = torch.zeros((x.shape[-1],), device=x.device, dtype=torch.float64)
                    cnt_map[_k] = 0
                sq_map[_k] += x.pow(2).sum(dim=0).double()
                cnt_map[_k] += int(x.shape[0])
            handles.append(mod.register_forward_pre_hook(_h))

    for ci in range(n_chunks):
        ch = ids[:, ci * seq_len : (ci + 1) * seq_len].to(dev)
        _ = model.model(input_ids=ch, use_cache=False)
    for h in handles:
        h.remove()

    rms = {k: (v / max(1, cnt_map[k])).sqrt().float().cpu() for k, v in sq_map.items()}
    return rms


@torch.no_grad()
def _apply_jpi_salient(model, rms_map: Dict[str, torch.Tensor], k_hot: int = 64) -> None:
    """Keep top `k_hot` activation-salient input columns exact BF16; rest J_pi* (FP8 W_+ + INT4 g=64 W_-)."""
    for li, layer in enumerate(model.model.layers):
        for nm, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj), ("down_proj", layer.mlp.down_proj),
        ]:
            wf = mod.weight.detach().float()
            rms = rms_map[f"L{li}.{nm}"].to(wf.device)
            # Identify top-k_hot salient input columns (matching paired J_pi* columns!)
            hot_cols = torch.topk(rms, k=min(k_hot, wf.shape[1])).indices
            hot_vals = wf[:, hot_cols].clone()

            wp, wq = wf[:, 0::2], wf[:, 1::2]
            ws, wa = 0.5 * (wp + wq), 0.5 * (wp - wq)
            sc_s = (ws.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
            ws_q = torch.clamp(ws / sc_s, -448, 448).to(torch.float8_e4m3fn).float() * sc_s
            qw, sc, bi = _pack_int4_asym(wa, group_size=64)
            wa_q = _unpack_int4_asym(qw, sc, bi, group_size=64, dtype=torch.float32)
            w_rec = torch.empty_like(wf)
            w_rec[:, 0::2] = ws_q + wa_q
            w_rec[:, 1::2] = ws_q - wa_q
            w_rec[:, hot_cols] = hot_vals  # exact BF16 hot outlier sector!
            mod.weight.data.copy_(w_rec.to(torch.bfloat16))


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    print("[Jpi-Salient] Collecting 32-chunk WikiText-2 TRAIN activation RMS ...", flush=True)
    rms = _collect_wt2_train_rms(m, tok, n_chunks=32, seq_len=512)
    _apply_jpi_salient(m, rms, k_hot=64)
    print("[Jpi-Salient] Applied k_hot=64 salient channel protection + J_pi* (FP8 + INT4 g=64).", flush=True)

    qa_sets: Dict[str, List[Tuple[str, List[str], int]]] = {}
    piqa_rows = [json.loads(ln) for ln in (CACHE_DIR / "piqa" / "piqa_val.jsonl").read_text(encoding="utf-8").splitlines()]
    qa_sets["piqa"] = [(r["goal"], [r["sol1"], r["sol2"]], int(r["label"])) for r in piqa_rows]
    loaders = [
        ("hellaswag", "Rowan/hellaswag", None, "validation", lambda r: (r["ctx"], list(r["endings"]), int(r["label"]))),
        ("winogrande", "allenai/winogrande", "winogrande_xl", "validation", lambda r: (r["sentence"].split("_")[0], [r["option1"] + r["sentence"].split("_")[1], r["option2"] + r["sentence"].split("_")[1]], int(r["answer"]) - 1)),
        ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", lambda r: (r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))),
        ("mmlu", "cais/mmlu", "all", "test", lambda r: (f"{r['question']}\nAnswer:", list(r["choices"]), int(r["answer"]))),
    ]
    for nm, repo, cfg, sp, fn in loaders:
        ds = load_dataset(repo, cfg, split=sp)
        rows = []
        for r in ds:
            try:
                rows.append(fn(r))
            except Exception:
                continue
        qa_sets[nm] = rows

    pred_p = OUT_DIR / "zeroshot_threedoor_jpi_salient_preds.jsonl"
    if pred_p.exists():
        pred_p.unlink()
    by_t = {}
    all_h = []
    for tk, rows in qa_sets.items():
        preds = _score_mc_batch(m, tok, rows, batch_size=32)
        h = []
        for ri, ((_, _, g), pr) in enumerate(zip(rows, preds)):
            ok = int(pr == g)
            h.append(ok)
            append_jsonl(pred_p, {"sample_id": f"{tk}_{ri}", "task": tk, "pred": pr, "gold": g, "correct": ok})
        by_t[tk] = {"n": len(h), "acc_pct": round(float(np.mean(h)) * 100.0, 2)}
        all_h.extend(h)

    mean_qa = round(float(np.mean(all_h)) * 100.0, 2)
    macro_qa = round(float(np.mean([v["acc_pct"] for v in by_t.values()])), 2)
    summary_p = OUT_DIR / "zeroshot_6_summary.json"
    out = json.loads(summary_p.read_text(encoding="utf-8"))
    out["configs"]["threedoor_jpi_salient"] = {"qa_mean_pct": mean_qa, "qa_macro_pct": macro_qa, "total_n": len(all_h), "k_hot": 64, "by_task": by_t}
    save_json(summary_p, out)
    print(f"[ZS6 threedoor_jpi_salient] micro={mean_qa:.2f}% macro={macro_qa:.2f}% (n={len(all_h)}) | " + " ".join(f"{k}={v['acc_pct']:.1f}" for k, v in by_t.items()), flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
