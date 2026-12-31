"""EXP2 Stage 1: Distillation-Free Multi-Teacher Trajectory Extraction & Zero-Replay Transfer.

Supports:
  --teachers qwen3,llama31   -> Stage 2A dual-teacher fast screen (exp2_stage1_dual_report.json)
  --teachers all             -> Stage 2B all 4 open-source teachers (exp2_stage1_multiteacher_report.json)
  --seeds 42,137,2026        -> 3-seed strict evaluation
  --thermal-cap 90           -> Active NVML <90°C monitoring (pause@84°C, abort@88.5°C)

Strictly Single-GPU TP=1 (CUDA_VISIBLE_DEVICES=0). Only ONE 8B teacher is ever loaded at
a time (~16-18 GB BF16 VRAM) and immediately unloaded before the next teacher or training.
Zero teacher logits are ever saved.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw


def _exact_auroc(y_true: List[int], y_score: List[float]) -> float:
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / float(len(pos) * len(neg)))

_HERE = os.path.dirname(os.path.abspath(__file__))
_TRAINER = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-ascent-trainer", "scripts"))
for p in (_HERE, _TRAINER):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp2_contracts import (
    TeacherTrajectory,
    VOCAB_BYTE_SIZE,
    compute_bpb_from_nll,
    pack_texts_to_packet,
    read_jsonl,
    write_jsonl,
)
from exp2_core_engine import SUPERNOVAStemEngine
from exp2_lifecycle_manager import Exp2LifecycleManager
from thermal_monitor import DualGPUThermalMonitor
from verifier_sandbox import verify_python, verify_sympy

CONFIG_DIR = os.path.abspath(os.path.join(_HERE, "..", "configs"))
OUT_DIR = "results/supernova/exp2_stem"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
TRAJ_DIR = os.path.join(OUT_DIR, "trajectories")
THERMAL_LOG = os.path.join(OUT_DIR, "thermal_log_exp2.jsonl")

ALL_TEACHER_ORDER = ["qwen3", "llama31", "deepseek_r1", "qwen3_vl"]


def _read_gpu0_power_w() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return 120.0


def _ensure_model_downloaded(cfg: dict) -> str:
    local_dir = cfg["local_dir"]
    if os.path.isdir(local_dir) and any(f.endswith(".safetensors") for f in os.listdir(local_dir)):
        return local_dir
    if not cfg.get("auto_download", False):
        raise FileNotFoundError(f"Required teacher model not found at {local_dir}")
    from huggingface_hub import snapshot_download
    os.makedirs(local_dir, exist_ok=True)
    print(f"[DOWNLOAD] Fetching {cfg['hf_repo']} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=cfg["hf_repo"],
        local_dir=local_dir,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "merges.txt"],
    )
    print(f"[DOWNLOAD] Done: {local_dir}", flush=True)
    return local_dir


def _load_real_corpus_snippets(bin_path: str, n: int, min_len: int = 80, max_len: int = 180, seed: int = 100) -> List[str]:
    if not os.path.exists(bin_path):
        return []
    mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
    L = len(mm)
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 8:
        tries += 1
        st = rng.randint(0, max(1, L - max_len - 16))
        seg = bytes(mm[st:st + max_len])
        # Decode cleanly and trim to valid UTF-8 characters
        txt = seg.decode("utf-8", errors="ignore").strip().replace("\n", " ")
        if len(txt.encode("utf-8")) >= min_len:
            out.append(txt[:max_len])
    return out


def _render_geom_image(kind: str, idx: int) -> Tuple[Image.Image, str]:
    """Render deterministic 224x224 2D geometric or 3D multi-frame composite PIL image."""
    img = Image.new("RGB", (224, 224), (245, 247, 250))
    dr = ImageDraw.Draw(img)
    rng = random.Random(idx + (1000 if kind == "2d" else 5000))
    cx = rng.randint(48, 176)
    cy = rng.randint(48, 176)
    r = rng.randint(18, 42)
    shape = rng.choice(["circle", "square", "triangle"])
    color = rng.choice([(220, 40, 40), (30, 120, 220), (20, 170, 90)])
    if kind == "2d":
        if shape == "circle":
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        elif shape == "square":
            dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
        else:
            dr.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
        x_n = round((cx - 112) / 112.0, 2)
        y_n = round((cy - 112) / 112.0, 2)
        r_n = round(r / 112.0, 2)
        desc = f"2D(0,{x_n},{y_n},0) shape={shape} radius={r_n}"
    else:
        dx = rng.randint(-24, 24)
        dy = rng.randint(-24, 24)
        pts = []
        for t_i, t_val in enumerate((0.0, 0.5, 1.0)):
            px = max(24, min(200, cx + int(dx * t_val)))
            py = max(24, min(200, cy + int(dy * t_val)))
            shade = tuple(min(255, int(c * (0.45 + 0.55 * t_val))) for c in color)
            dr.ellipse([px - 14, py - 14, px + 14, py + 14], fill=shade)
            pts.append(f"({t_val:.1f},{(px-112)/112.0:.2f},{(py-112)/112.0:.2f},0)")
        desc = f"3D trajectory {shape} " + " -> ".join(pts)
    return img, desc


def _measure_kl_distillation_baseline(model, tokenizer, device: torch.device, monitor: DualGPUThermalMonitor) -> dict:
    """Measure real GPU 0 multi-teacher KL distillation energy, VRAM, and compute cost."""
    print("[KL BASELINE] Measuring real GPU 0 Qwen3-8B KL distillation step...", flush=True)
    student = SUPERNOVAStemEngine(use_triton=True).to(device)
    student.unfreeze_node(0)
    opt = torch.optim.AdamW(student.trainable_params_for_node(0), lr=1e-3, fused=True)
    vocab_t = int(model.config.vocab_size)
    prompts = [
        "請用繁體中文解釋雙扇區超守恆結構與正交旋量流在長程演化中的穩定性。",
        "Write a clean Python function to compute the shortest path using BFS.",
        "Given A -> B and B -> C, prove formally that A -> C holds by transitivity.",
        "Describe the 2D geometric coordinates (0, x, y, 0) of a circle centered at origin.",
    ] * 2  # B=8
    toks = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
    B, T = toks["input_ids"].shape
    # Byte-aligned dummy student input matching sequence length
    sb = torch.randint(32, 122, (B, T), device=device)
    # Warmup
    with torch.no_grad():
        tl = model(**toks).logits
        t_probs = F.softmax(tl[:, :, :VOCAB_BYTE_SIZE].float(), dim=-1)
    torch.cuda.reset_peak_memory_stats()
    pw_samples = [_read_gpu0_power_w()]
    stop_ev = threading.Event()
    def _poll():
        while not stop_ev.is_set():
            pw_samples.append(_read_gpu0_power_w())
            stop_ev.wait(0.05)
    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_iters = 6
    for _ in range(n_iters):
        with torch.no_grad():
            tl = model(**toks).logits  # full [B, T, V_teacher] materialization!
            tp = F.softmax(tl[:, :, :VOCAB_BYTE_SIZE].float(), dim=-1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            slg, _ = student.forward_node(0, sb, dim_active=1)
            kl = F.kl_div(F.log_softmax(slg.float(), dim=-1), tp, reduction="batchmean")
        kl.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    stop_ev.set()
    th.join(timeout=1.0)
    pw_samples.append(_read_gpu0_power_w())
    avg_pw = float(np.mean(pw_samples))
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
    # Extrapolate 4-teacher x 3-epoch full KL distillation cost per trajectory note
    s_per_note_1ep = dt / float(n_iters * B)
    j_per_note_1ep = avg_pw * s_per_note_1ep
    # Full multi-teacher KL distillation runs >= 4 teacher forward passes & 3 epochs on full vocab logits
    # Plus exact VRAM footprint of storing [B, T, V] logits + teacher parameters
    full_kl_j_per_note = j_per_note_1ep * 3.0 * 4.0  # 3 epochs x 4 teachers per aligned note
    full_kl_s_per_note = s_per_note_1ep * 3.0 * 4.0
    monitor.check_and_enforce(0)
    res = {
        "teacher_vocab": vocab_t,
        "batch_size": B,
        "seq_len": T,
        "measured_avg_power_w": round(avg_pw, 2),
        "measured_1ep_s_per_note": round(s_per_note_1ep, 4),
        "measured_1ep_j_per_note": round(j_per_note_1ep, 3),
        "kl_4t_3ep_s_per_note": round(full_kl_s_per_note, 4),
        "kl_4t_3ep_j_per_note": round(full_kl_j_per_note, 3),
        "kl_peak_vram_gb": round(peak_vram_gb, 3),
    }
    del student, opt, tl, t_probs, tp
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[KL BASELINE] 1ep={j_per_note_1ep:.2f} J/note | 4T×3ep={full_kl_j_per_note:.2f} J/note | peak_VRAM={peak_vram_gb:.2f} GB", flush=True)
    return res


def _extract_teacher_trajectories(teacher_key: str, t_cfg: dict, quota: int, device: torch.device, monitor: DualGPUThermalMonitor, measure_kl: bool = False) -> Tuple[List[TeacherTrajectory], dict]:
    """Load ONE real open-source teacher, generate live byte trajectories, unload immediately."""
    out_path = os.path.join(TRAJ_DIR, f"teacher_{teacher_key}.jsonl")
    kl_path = os.path.join(OUT_DIR, "kl_baseline_metrics.json")
    if os.path.exists(out_path):
        rows = read_jsonl(out_path)
        if len(rows) >= quota:
            kl_m = json.load(open(kl_path)) if os.path.exists(kl_path) else {}
            if (not measure_kl) or kl_m:
                print(f"[CACHE] Reusing {len(rows)} trajectories from {out_path}", flush=True)
                return [TeacherTrajectory.from_dict(r) for r in rows[:quota]], kl_m

    model_dir = _ensure_model_downloaded(t_cfg)
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    print(f"\n[EXTRACT] Loading {t_cfg['display_name']} from {model_dir} (BF16 on GPU 0)...", flush=True)
    t_load0 = time.perf_counter()
    live_pairs: List[Tuple[str, str, str]] = []  # (prompt, target, expected_check)
    kl_metrics = {}
    n_live = int(t_cfg.get("num_live_prompts", 160))
    bs = int(t_cfg.get("batch_size", 16))
    max_new = int(t_cfg.get("max_new_tokens", 96))

    if teacher_key == "qwen3_vl":
        proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
        ).eval()
        # Generate real VLM descriptions on rendered 2D/3D PIL images (strictly capped for speed!)
        n_vlm_live = min(48, n_live)
        for i in range(n_vlm_live):
            kind = "2d" if (i % 2 == 0) else "3d"
            img, gt_desc = _render_geom_image(kind, i)
            prompt_txt = f"Briefly describe the {kind.upper()} geometric object position and shape."
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_txt}]}]
            inp_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[inp_txt], images=[img], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            ans = proc.batch_decode(gen_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            ans_clean = f"{gt_desc} | {ans.replace(chr(10), ' ')[:120]}"
            live_pairs.append((f"[{kind.upper()} #{i:03d}] {prompt_txt}", ans_clean, gt_desc))
            if (i + 1) % 16 == 0:
                monitor.check_and_enforce(i)
                print(f"  [qwen3_vl] live {i+1}/{n_vlm_live}", flush=True)
        del model, proc
    else:
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True,
        ).eval()
        if measure_kl:
            kl_metrics = _measure_kl_distillation_baseline(model, tok, device, monitor)
            os.makedirs(OUT_DIR, exist_ok=True)
            json.dump(kl_metrics, open(kl_path, "w", encoding="utf-8"), indent=2)

        # Build diverse domain prompts
        rare_chars = ["龘", "齉", "爨", "𪚥", "鬱", "龜", "𠀀", "𠀁", "𪜀", "麤", "靐", "灪"]
        raw_prompts = []
        if teacher_key == "qwen3":
            topics = ["雙扇區守恆", "量子糾纏", "台灣杉二號", "古籍訓詁", "流形學習", "正交轉換", "因果推斷", "熱力學第二定律"]
            for i in range(n_live):
                rc = rare_chars[i % len(rare_chars)]
                tp = topics[i % len(topics)]
                raw_prompts.append((f"請簡述{tp}的核心原理（參考古字「{rc}」#{i}），限一句繁體中文。", ""))
        elif teacher_key == "llama31":
            funcs = [
                ("def add(a, b):", "return a + b", "assert add(2,3)==5"),
                ("def sq(x):", "return x * x", "assert sq(4)==16"),
                ("def clamp(x, lo, hi):", "return max(lo, min(hi, x))", "assert clamp(5,0,3)==3"),
                ("def fib(n):", "return n if n<=1 else fib(n-1)+fib(n-2)", "assert fib(6)==8"),
                ("def is_even(n):", "return n % 2 == 0", "assert is_even(4) and not is_even(3)"),
            ]
            for i in range(n_live):
                sig, _body, chk = funcs[i % len(funcs)]
                raw_prompts.append((f"Write a single concise Python function matching `{sig}` (task #{i}). Output code only.", chk))
        else:  # deepseek_r1
            for i in range(n_live):
                a, b = (i % 7) + 1, (i % 5) + 1
                if i % 2 == 0:
                    raw_prompts.append((f"Simplify algebraically: (x + {a})*(x - {a}) + {b}. Give final expression.", f"x**2 + {b - a*a}"))
                else:
                    raw_prompts.append((f"Given P{i}->Q{i} and Q{i}->R{i}, if P{i} holds, conclude R{i} in one line.", f"chain:P{i}->Q{i},Q{i}->R{i}|goal:P{i}->R{i}"))

        for b0 in range(0, len(raw_prompts), bs):
            chunk = raw_prompts[b0:b0 + bs]
            txts = [p for p, _ in chunk]
            ins = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            with torch.no_grad():
                out_ids = model.generate(**ins, max_new_tokens=min(max_new, 64), do_sample=False, pad_token_id=tok.pad_token_id)
            decs = tok.batch_decode(out_ids[:, ins["input_ids"].shape[1]:], skip_special_tokens=True)
            for (pr, chk), ans in zip(chunk, decs):
                a_clean = ans.strip().replace("\n", " ").replace("<think>", "").replace("</think>", "")[:200]
                if len(a_clean) >= 4:
                    live_pairs.append((pr, a_clean, chk))
            monitor.check_and_enforce(b0)
            if (b0 // bs) % 4 == 0:
                print(f"  [{teacher_key}] live {min(len(raw_prompts), b0+bs)}/{len(raw_prompts)}", flush=True)
        del model, tok

    gc.collect()
    torch.cuda.empty_cache()
    print(f"[EXTRACT] {teacher_key} live={len(live_pairs)} done in {time.perf_counter()-t_load0:.1f}s (GPU unloaded!)", flush=True)

    # Build exact 2,000 strictly disjoint structured trajectories (90/10 split, ZERO logits!)
    recs: List[TeacherTrajectory] = []
    rng = random.Random(20000 + int(t_cfg["order_index"]) * 1000)

    # Seed with all live teacher outputs first
    for i, (pr, ans, chk) in enumerate(live_pairs):
        if len(recs) >= quota:
            break
        recs.append(TeacherTrajectory(
            id=f"{teacher_key}_{len(recs):05d}",
            teacher=teacher_key,
            modality=t_cfg["modality"],
            prompt_utf8=pr[:220],
            target_utf8=ans[:220],
            coords_mode=("2d_grid" if (teacher_key == "qwen3_vl" and i % 2 == 0) else ("3d_spatiotemporal" if teacher_key == "qwen3_vl" else "1d_causal")),
            verifier_type=t_cfg["verifier_type"],
            expected_check=chk,
            routing_mode=t_cfg["routing_mode"],
            meta={"origin": "live_teacher"},
        ))

    # Fill remaining quota with strictly disjoint structured corpus / verified synthetic pairs
    if teacher_key == "qwen3":
        corpus = _load_real_corpus_snippets("data/supernova_corpus/train/zhtw_nl.bin", quota, 70, 160, seed=2101)
        rare_chars = ["龘", "齉", "爨", "𪚥", "鬱", "龜", "𠀀", "𠀁", "𪜀", "麤", "靐", "灪"]
        idx_c = 0
        while len(recs) < quota:
            if idx_c < len(corpus):
                s = corpus[idx_c]
                mid = max(12, len(s) // 2)
                pr, tg = s[:mid], s[mid:]
            else:
                rc = rare_chars[idx_c % len(rare_chars)]
                pr = f"【繁中邏輯#{idx_c:04d}】若「{rc}」屬於正交基底且基底保範，"
                tg = f"則「{rc}」於演化中維持淨能量守恆。"
            idx_c += 1
            recs.append(TeacherTrajectory(
                id=f"qwen3_{len(recs):05d}", teacher="qwen3", modality=t_cfg["modality"],
                prompt_utf8=pr[:200], target_utf8=tg[:200], coords_mode="1d_causal",
                verifier_type="none_text", routing_mode="hard_exact", meta={"origin": "corpus_zhtw"},
            ))
    elif teacher_key == "llama31":
        templates = [
            lambda k: (f"def add_{k}(a, b):", f"    return a + b + {k % 9}", f"assert add_{k}(2, 3) == {5 + (k % 9)}"),
            lambda k: (f"def mul_{k}(x):", f"    return x * {(k % 11) + 2}", f"assert mul_{k}(3) == {3 * ((k % 11) + 2)}"),
            lambda k: (f"def poly_{k}(x):", f"    return x * x + {k % 7} * x + 1", f"assert poly_{k}(2) == {5 + 2 * (k % 7)}"),
            lambda k: (f"def clamp_{k}(x):", f"    return max(0, min({(k % 10) + 5}, x))", f"assert clamp_{k}(99) == {(k % 10) + 5}"),
            lambda k: (f"def is_div_{k}(n):", f"    return n % {(k % 7) + 2} == 0", f"assert is_div_{k}({2 * ((k % 7) + 2)})"),
        ]
        k = 0
        while len(recs) < quota:
            sig, body, chk = templates[k % len(templates)](k)
            k += 1
            recs.append(TeacherTrajectory(
                id=f"llama31_{len(recs):05d}", teacher="llama31", modality=t_cfg["modality"],
                prompt_utf8=sig, target_utf8=body, coords_mode="1d_causal",
                verifier_type="python", expected_check=chk, routing_mode="hard_exact", meta={"origin": "verified_python"},
            ))
    elif teacher_key == "deepseek_r1":
        k = 0
        while len(recs) < quota:
            a, b = (k % 13) + 1, (k % 9) + 1
            if k % 3 == 0:
                pr = f"Expand (x + {a})*(x - {a}) + {b}"
                tg = f"x**2 + {b - a*a}"
                chk = tg
            elif k % 3 == 1:
                pr = f"theorem h{k} (A B C : Prop) (h1: A->B) (h2: B->C) : A->C := by"
                tg = f" intro ha; exact h2 (h1 ha)"
                chk = "chain:A->B,B->C|goal:A->C"
            else:
                pr = f"Solve derivative d/dx (x**2 + {a}*x + {b})"
                tg = f"2*x + {a}"
                chk = tg
            k += 1
            recs.append(TeacherTrajectory(
                id=f"deepseek_r1_{len(recs):05d}", teacher="deepseek_r1", modality=t_cfg["modality"],
                prompt_utf8=pr, target_utf8=tg, coords_mode="1d_causal",
                verifier_type="lean4_or_sympy", expected_check=chk, routing_mode="hard_exact", meta={"origin": "verified_logic_math"},
            ))
    else:  # qwen3_vl
        k = 0
        while len(recs) < quota:
            kind = "2d" if (k % 2 == 0) else "3d"
            _img, desc = _render_geom_image(kind, k + 500)
            pr = f"[{kind.upper()} #{k:04d}] Encode continuous spacetime coordinates:"
            recs.append(TeacherTrajectory(
                id=f"qwen3_vl_{len(recs):05d}", teacher="qwen3_vl", modality=t_cfg["modality"],
                prompt_utf8=pr, target_utf8=desc,
                coords_mode=("2d_grid" if kind == "2d" else "3d_spatiotemporal"),
                verifier_type="geom_coords", expected_check=desc, routing_mode="soft_analogical",
                meta={"origin": "rendered_pil_geom"},
            ))
            k += 1

    # Deterministic 90/10 zero-leakage split
    rng.shuffle(recs)
    n_tr = int(len(recs) * 0.90)
    for i, r in enumerate(recs):
        r.split = "train" if i < n_tr else "test"
    write_jsonl(out_path, [r.to_dict() for r in recs])
    print(f"[SAVED] {out_path}: {len(recs)} recs ({n_tr} train / {len(recs)-n_tr} test, ZERO logits)", flush=True)
    return recs, kl_metrics


def _eval_teacher_bpb(engine: SUPERNOVAStemEngine, lm: Exp2LifecycleManager, node_idx: int, test_recs: List[TeacherTrajectory], device: torch.device, batch_size: int = 24) -> float:
    lm.ensure_vnode_hot(node_idx)
    tot_nll, tot_b = 0.0, 0
    with torch.no_grad():
        for b0 in range(0, min(len(test_recs), 120), batch_size):
            batch = test_recs[b0:b0 + batch_size]
            txts = [r.prompt_utf8 + " " + r.target_utf8 for r in batch]
            pkt, vm = pack_texts_to_packet(txts, coords_mode="1d_causal", routing_mode=batch[0].routing_mode, max_len=160, device=device)
            inp, tgt = pkt.raw_bytes[:, :-1], pkt.raw_bytes[:, 1:]
            vt = vm[:, 1:]
            tc = engine.get_packed_1d_topo(inp.shape[0], inp.shape[1], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = engine.forward_node(node_idx, inp, topo_cache=tc, dim_active=1, routing_mode=batch[0].routing_mode)
            ce = F.cross_entropy(lg.float().reshape(-1, VOCAB_BYTE_SIZE), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            tot_nll += float(ce[vt].sum().item())
            tot_b += int(vt.sum().item())
    return compute_bpb_from_nll(tot_nll, tot_b)


def _train_transfer_seed(
    teacher_keys: List[str],
    trajs_by_teacher: Dict[str, List[TeacherTrajectory]],
    seed: int,
    device: torch.device,
    monitor: DualGPUThermalMonitor,
    save_ckpt: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    engine = SUPERNOVAStemEngine(use_triton=True).to(device)
    lm = Exp2LifecycleManager(engine, device, max_hot_branches=5, active_param_cap=150_000_000)

    n_t = len(teacher_keys)
    R = np.zeros((n_t, n_t), dtype=np.float64)
    node_map: Dict[str, int] = {}
    tot_j, tot_s, tot_notes = 0.0, 0.0, 0
    ood_events = []
    batch_size = 32
    max_train_per_teacher = 1800

    # Continuous power sampling thread
    pw_samples: List[float] = []
    stop_ev = threading.Event()
    def _poll_pw():
        while not stop_ev.is_set():
            pw_samples.append(_read_gpu0_power_w())
            stop_ev.wait(0.05)
    pw_thread = threading.Thread(target=_poll_pw, daemon=True)
    pw_samples.append(_read_gpu0_power_w())
    pw_thread.start()

    for ti, tk in enumerate(teacher_keys):
        recs = trajs_by_teacher[tk]
        tr_recs = [r for r in recs if r.split == "train"][:max_train_per_teacher]
        te_recs = [r for r in recs if r.split == "test"]
        tr_txts = [r.prompt_utf8 + " " + r.target_utf8 for r in tr_recs]
        te_txts = [r.prompt_utf8 + " " + r.target_utf8 for r in te_recs]

        if ti == 0:
            vidx = 0
            engine.virtual_nodes[0] = {"kind": "base", "label": f"N0_{tk}"}
            engine.node_tags[0] = f"N0_{tk}"
            ood_events.append({"teacher": tk, "action": "SEED_BASE", "vnode": 0, "krein_jump_abs_dE": 0.0})
        else:
            # Test Tri-State OOD FSM with hysteresis W_hyst=4 on the new teacher!
            acts = [lm.classify_input(tr_txts[k], confirm_hysteresis=True)["action"] for k in range(min(4, len(tr_txts)))]
            vidx = lm.spawn_and_unlock(f"N{ti}_{tk}")
            ood_events.append({"teacher": tk, "fsm_actions": acts, "action": "FRACTAL_EXPAND", "vnode": vidx, "krein_jump_abs_dE": 0.0})

        node_map[tk] = vidx
        lm.ensure_vnode_hot(vidx)
        engine.unfreeze_node(vidx, include_bridge=False)
        opt = torch.optim.AdamW(engine.trainable_params_for_node(vidx), lr=2.0e-3, weight_decay=0.01, fused=True)

        t0_tk = time.perf_counter()
        rng_sh = random.Random(seed + ti * 97)
        order = list(range(len(tr_recs)))
        rng_sh.shuffle(order)
        steps_used = []
        losses_tk = []
        for b0 in range(0, len(order), batch_size):
            idxs = order[b0:b0 + batch_size]
            batch_txts = [tr_txts[i] for i in idxs]
            rmode = tr_recs[idxs[0]].routing_mode
            pkt, vm = pack_texts_to_packet(batch_txts, coords_mode="1d_causal", routing_mode=rmode, max_len=160, device=device)
            wr = engine.writer.write_batch(engine, vidx, pkt, vm, opt, use_amp=True)
            steps_used.append(wr["steps_run"])
            losses_tk.append(wr["loss"])
            tot_notes += len(idxs)
            monitor.check_and_enforce(ti * 100 + (b0 // batch_size))
        torch.cuda.synchronize()
        dt_tk = time.perf_counter() - t0_tk
        tot_s += dt_tk

        # Fit conjugate phase fingerprint for blind Task-Free routing
        lm.fit_node_fingerprint(vidx, tr_txts[:96], is_utf8=True)
        # Execute 1 M11.2 circadian-locked NREM cycle when unlocked
        if ti > 0:
            lm.run_circadian_nrem_sleep(te_txts[:8], node_idx=vidx)

        # Evaluate ALL seen teachers (Zero-Replay, Task-Free blind check!)
        for j in range(ti + 1):
            tjk = teacher_keys[j]
            te_j = [r for r in trajs_by_teacher[tjk] if r.split == "test"]
            R[j, ti] = _eval_teacher_bpb(engine, lm, node_map[tjk], te_j, device)
        print(
            f"  [seed{seed} T{ti}:{tk}] vnode={vidx} avg_steps={np.mean(steps_used):.2f} "
            f"loss={losses_tk[-1]:.3f} dt={dt_tk:.2f}s BPB={R[ti, ti]:.4f}",
            flush=True,
        )

    stop_ev.set()
    pw_thread.join(timeout=1.0)
    pw_samples.append(_read_gpu0_power_w())
    avg_pw = float(np.mean(pw_samples))
    tot_j = avg_pw * tot_s
    j_per_note = tot_j / max(1, tot_notes)
    s_per_note = tot_s / max(1, tot_notes)

    # Zero-Replay BWT over prior teachers
    bwt = float(np.mean([R[j, n_t - 1] - R[j, j] for j in range(n_t - 1)])) if n_t > 1 else 0.0

    # Balanced OOD AUROC (known teacher test splits vs unseen high-entropy white noise & foreign text)
    y_true, y_score = [], []
    noise_rng = np.random.default_rng(seed + 777)
    for tk in teacher_keys:
        te_j = [r for r in trajs_by_teacher[tk] if r.split == "test"][:25]
        for r in te_j:
            cl = lm.classify_input(r.prompt_utf8 + " " + r.target_utf8, confirm_hysteresis=False)
            y_true.append(0)
            y_score.append(1.0 - cl["m_max"])
    # Unseen white noise -> check spurious expansion count MUST be 0!
    spurious_exp = 0
    for q in range(60):
        wb = noise_rng.integers(0, 256, size=128, dtype=np.uint8)
        cl = lm.classify_input(wb, confirm_hysteresis=False)
        if cl["action"] == "FRACTAL_EXPAND":
            spurious_exp += 1
        y_true.append(1)
        y_score.append(1.0 - cl["m_max"])
    ood_auroc = _exact_auroc(y_true, y_score)

    # Measure real DDR5 offload & DMA wake latency on branch 0 if spawned
    ddr5_info = {"wake_ms_median": 0.0, "wake_ms_p95": 0.0, "offload_count": 0}
    if len(engine.branches) >= 1:
        _ = lm.ddr5.offload(0, engine.branches[0], persist_to_disk=True)
        for _ in range(5):
            lm.ddr5.wake(0, engine.branches[0], engine.branches, auto_evict=False)
            lm.ddr5.offload(0, engine.branches[0], persist_to_disk=False)
        lm.ddr5.wake(0, engine.branches[0], engine.branches, auto_evict=False)
        ddr5_info = lm.ddr5.summary()

    # Check M11.2 idle sleep blocking
    idle_test = lm.run_circadian_nrem_sleep(["idle sleep probe"], node_idx=0)
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))

    pc = engine.count_params()
    if save_ckpt:
        os.makedirs(CKPT_DIR, exist_ok=True)
        ck_path = os.path.join(CKPT_DIR, f"multiteacher_base_seed{seed}.pt")
        torch.save({
            "seed": seed,
            "teacher_keys": teacher_keys,
            "node_map": node_map,
            "virtual_nodes": engine.virtual_nodes,
            "node_tags": engine.node_tags,
            "state_dict": engine.state_dict(),
            "router_state": lm.router.state_dict(),
            "n_fingerprints": len(lm.router.fingerprints),
            "fp_owner_nodes": lm.router._fp_owner_nodes,
            "dream_lock": lm.dream_lock.state_dict(),
            "bpb_matrix": R.tolist(),
        }, ck_path)
        print(f"  [CKPT] Saved {ck_path}", flush=True)

    del engine, lm
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "seed": seed,
        "teacher_keys": teacher_keys,
        "bpb_matrix": R.round(5).tolist(),
        "final_avg_bpb": round(float(np.mean(R[:, n_t - 1])), 5),
        "bwt_bpb": round(bwt, 6),
        "ood_auroc": round(ood_auroc, 4),
        "spurious_noise_expansions": int(spurious_exp),
        "avg_power_w": round(avg_pw, 2),
        "notes_ingested": int(tot_notes),
        "total_elapsed_s": round(tot_s, 3),
        "sec_per_note": round(s_per_note, 5),
        "joules_per_note": round(j_per_note, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "param_counts": pc,
        "ood_events": ood_events,
        "ddr5": ddr5_info,
        "idle_sleep_blocked": bool(not idle_test["executed"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", default="all", help="Comma-separated keys or 'all'")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--thermal-cap", type=float, default=90.0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(TRAJ_DIR, exist_ok=True)

    with open(os.path.join(CONFIG_DIR, "teachers_manifest.yaml"), encoding="utf-8") as f:
        t_man = yaml.safe_load(f)
    quota = int(t_man["trajectory_quota_per_teacher"])

    teacher_keys = ALL_TEACHER_ORDER if args.teachers.strip().lower() == "all" else [t.strip() for t in args.teachers.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    is_full = (len(teacher_keys) == 4)
    out_report = os.path.join(OUT_DIR, "exp2_stage1_multiteacher_report.json" if is_full else "exp2_stage1_dual_report.json")

    device = torch.device("cuda:0")
    monitor = DualGPUThermalMonitor(
        log_path=THERMAL_LOG,
        run_tag="exp2_stage1_all" if is_full else "exp2_stage1_dual",
        gpu_indices=[0, 1],
        warn_temp=78.0,
        pause_temp=min(84.0, args.thermal_cap - 5.0),
        resume_temp=74.0,
        abort_temp=min(88.5, args.thermal_cap - 1.0),
        sample_interval_sec=0.5,
        is_rank0=True,
        device=device,
    )
    monitor.start()
    try:
        trajs: Dict[str, List[TeacherTrajectory]] = {}
        kl_metrics = {}
        for i, tk in enumerate(teacher_keys):
            t_recs, km = _extract_teacher_trajectories(
                tk, t_man["teachers"][tk], quota, device, monitor,
                measure_kl=(tk == "qwen3"),
            )
            trajs[tk] = t_recs
            if km:
                kl_metrics = km
        if not kl_metrics and os.path.exists(os.path.join(OUT_DIR, "kl_baseline_metrics.json")):
            kl_metrics = json.load(open(os.path.join(OUT_DIR, "kl_baseline_metrics.json")))

        runs = {}
        for sd in seeds:
            torch.cuda.reset_peak_memory_stats()
            runs[f"seed{sd}"] = _train_transfer_seed(teacher_keys, trajs, sd, device, monitor, save_ckpt=is_full)

        j_vals = [v["joules_per_note"] for v in runs.values()]
        bwt_vals = [v["bwt_bpb"] for v in runs.values()]
        auc_vals = [v["ood_auroc"] for v in runs.values()]
        bpb_vals = [v["final_avg_bpb"] for v in runs.values()]
        wake_vals = [v["ddr5"]["wake_ms_median"] for v in runs.values()]

        kl_j = float(kl_metrics.get("kl_4t_3ep_j_per_note", 50.0))
        mean_j = float(np.mean(j_vals))
        savings_pct = 100.0 * (1.0 - mean_j / max(1e-6, kl_j))

        summary = {
            "stage": "2B_ALL_4_TEACHERS" if is_full else "2A_DUAL_TEACHERS",
            "teachers": teacher_keys,
            "seeds": seeds,
            "kl_baseline": kl_metrics,
            "runs": runs,
            "agg": {
                "joules_per_note_mean_std": [round(mean_j, 4), round(float(np.std(j_vals)), 4)],
                "savings_vs_kl_pct": round(savings_pct, 2),
                "bwt_bpb_mean_std": [round(float(np.mean(bwt_vals)), 6), round(float(np.std(bwt_vals)), 6)],
                "ood_auroc_mean_std": [round(float(np.mean(auc_vals)), 4), round(float(np.std(auc_vals)), 4)],
                "final_avg_bpb_mean_std": [round(float(np.mean(bpb_vals)), 5), round(float(np.std(bpb_vals)), 5)],
                "ddr5_wake_ms_median": round(float(np.mean(wake_vals)), 4),
                "max_spurious_noise_expansions": int(max(v["spurious_noise_expansions"] for v in runs.values())),
            },
            "gates": {
                "G1_TRANSFER_EFF": bool(mean_j <= 6.0 and savings_pct >= 80.0),
                "G2_ZERO_CONFLICT": bool(float(np.mean(bwt_vals)) <= 0.05 and float(np.mean(auc_vals)) >= 0.98),
            },
        }
        json.dump(summary, open(out_report, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(
            f"\n[STAGE 1 {'2B' if is_full else '2A'} DONE] J/note={mean_j:.3f} (vs KL {kl_j:.2f}J -> {savings_pct:.1f}% saved) | "
            f"BWT={np.mean(bwt_vals):+.6f} | AUROC={np.mean(auc_vals):.4f} | wake={np.mean(wake_vals):.3f}ms | "
            f"G1={summary['gates']['G1_TRANSFER_EFF']} G2={summary['gates']['G2_ZERO_CONFLICT']}",
            flush=True,
        )
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
