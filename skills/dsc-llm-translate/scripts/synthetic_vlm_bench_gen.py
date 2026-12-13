#!/usr/bin/env python3
"""Controllable Synthetic 2D High-Res Document & 3D Long-Video Multi-NIAH Generator.

Designed for exact token-budget alignment with Qwen3-VL (patch_size=16, spatial_merge=2,
temporal_patch_size=2 -> 32x32 px = 1 visual token):
  - Document pages: 1024x1024 px = 32x32 = 1024 visual tokens / page.
  - Video frames  :  512x512  px = 16x16 =  256 visual tokens / 2-frame temporal pair (128 tok/frame).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_KEYS = [
    "ALPHA",
    "BRAVO",
    "CHARLIE",
    "DELTA",
    "ECHO",
    "FOXTROT",
    "GOLF",
    "HOTEL",
]

TECH_WORDS = [
    "aperture", "bandwidth", "calibration", "dispersion", "entropy", "flux",
    "gradient", "harmonic", "invariant", "jacobian", "kinetic", "lattice",
    "manifold", "normalization", "orthogonal", "parity", "quantum", "resonance",
    "spectral", "topology", "unitary", "vector", "waveform", "xenon",
    "yield", "zenith", "telemetry", "subspace", "actuator", "photonic",
    "buffer", "protocol", "circuit", "chamber", "beacon", "sector",
]

SCENE_PALETTES = [
    ("CONTROL_DECK", (22, 30, 46), (48, 72, 108), (95, 165, 220)),
    ("OPTICS_LAB", (28, 36, 32), (54, 86, 72), (110, 210, 165)),
    ("WAREHOUSE_BAY", (40, 32, 24), (84, 66, 48), (225, 165, 85)),
    ("SERVER_VAULT", (32, 24, 42), (72, 52, 98), (185, 130, 235)),
    ("HARBOR_DOCK", (20, 38, 48), (44, 88, 108), (90, 200, 220)),
    ("HIGHWAY_CAM", (34, 34, 38), (74, 74, 82), (220, 205, 110)),
]


def _load_fonts() -> Dict[str, ImageFont.FreeTypeFont]:
    sans_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    sans_reg = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    mono_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    mono_reg = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    if not Path(sans_bold).exists():
        sans_bold = "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"
        sans_reg = "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"
        mono_bold = "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf"
        mono_reg = "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Regular.otf"
    return {
        "h1": ImageFont.truetype(sans_bold, 28),
        "h2": ImageFont.truetype(sans_bold, 20),
        "body": ImageFont.truetype(sans_reg, 16),
        "small": ImageFont.truetype(mono_reg, 14),
        "needle_title": ImageFont.truetype(sans_bold, 22),
        "needle_code": ImageFont.truetype(mono_bold, 30),
        "hud": ImageFont.truetype(mono_bold, 16),
        "vid_title": ImageFont.truetype(sans_bold, 20),
        "vid_code": ImageFont.truetype(mono_bold, 26),
    }


_FONTS: Optional[Dict[str, ImageFont.FreeTypeFont]] = None


def get_fonts() -> Dict[str, ImageFont.FreeTypeFont]:
    global _FONTS
    if _FONTS is None:
        _FONTS = _load_fonts()
    return _FONTS


@dataclass
class NeedleSpec:
    key: str
    code: str
    depth: float
    location_idx: int  # page_idx for Doc, pair_idx (frame_idx // 2) for Video
    quadrant: int      # 0..5 spatial slot


def _sample_needles(
    k_needles: int,
    num_slots: int,
    seed: int,
    single_depth: Optional[float] = None,
) -> List[NeedleSpec]:
    rng = random.Random(seed)
    keys = DEFAULT_KEYS[:k_needles]
    if k_needles == 1:
        depths = [0.10 if single_depth is None else float(single_depth)]
    else:
        depths = np.linspace(0.10, 0.88, k_needles).tolist()

    used_slots = set()
    used_codes = set()
    specs: List[NeedleSpec] = []
    for i, (key, d) in enumerate(zip(keys, depths)):
        slot = min(num_slots - 1, max(0, int(round(d * (num_slots - 1)))))
        if len(used_slots) < num_slots:
            # Find nearest unused slot
            if slot in used_slots:
                for offset in range(1, num_slots):
                    if slot + offset < num_slots and (slot + offset) not in used_slots:
                        slot = slot + offset
                        break
                    if slot - offset >= 0 and (slot - offset) not in used_slots:
                        slot = slot - offset
                        break
        used_slots.add(slot)
        code = str(rng.randint(100000, 999999))
        while code in used_codes:
            code = str(rng.randint(100000, 999999))
        used_codes.add(code)
        specs.append(NeedleSpec(key=key, code=code, depth=float(d), location_idx=slot, quadrant=(i * 2 + seed) % 6))
    return specs


def doc_pages_for_target_tokens(target_tokens: int) -> int:
    """1024x1024 page = 1024 visual tokens + 2 boundary tokens = 1026 tok/page."""
    mapping = {
        4096: 4,     # ~4.1K visual tokens (4 distinct pages for K=4)
        8192: 7,     # ~7.2K visual tokens (safely inside Phase A c2_exact_cap=8192)
        16384: 15,   # ~15.4K
        32768: 31,   # ~31.8K
        65536: 62,   # ~63.6K
        131072: 124, # ~127.2K
    }
    if target_tokens in mapping:
        return mapping[target_tokens]
    return max(4, (target_tokens - 256) // 1026)


def video_frames_for_target_tokens(target_tokens: int) -> int:
    """512x512 video = 256 visual tokens per 2-frame temporal pair (~128 tok/frame + ~4 text timestamp tok/pair)."""
    mapping = {
        4096: 28,     # 14 pairs -> ~3.7K
        8192: 56,     # 28 pairs -> ~7.3K (safely inside Phase A c2_exact_cap=8192)
        16384: 120,   # 60 pairs -> ~15.7K
        32768: 240,   # 120 pairs -> ~31.4K
        65536: 496,   # 248 pairs -> ~64.8K
        131072: 992,  # 496 pairs -> ~129.6K
        262144: 1900, # 950 pairs -> ~248.5K (comfortably under 262,144 max_pos)
    }
    if target_tokens in mapping:
        return mapping[target_tokens]
    pairs = max(2, (target_tokens - 256) // 262)
    return pairs * 2


def generate_doc_multiniah(
    target_tokens: int,
    k_needles: int = 4,
    seed: int = 42,
    page_size: int = 1024,
    single_depth: Optional[float] = None,
) -> Tuple[List[Image.Image], List[NeedleSpec]]:
    """Render high-entropy synthetic multi-page corporate/technical report images."""
    fonts = get_fonts()
    num_pages = doc_pages_for_target_tokens(target_tokens)
    specs = _sample_needles(k_needles, num_pages, seed, single_depth=single_depth)
    needle_by_page = {sp.location_idx: sp for sp in specs}

    pages: List[Image.Image] = []
    header_colors = [
        (24, 52, 92), (32, 74, 62), (76, 44, 88), (94, 52, 30), (38, 68, 86),
    ]

    # 6 non-overlapping 2D slots on 1024x1024 page (left/right x upper/mid/lower)
    slot_boxes = [
        (48, 220, 448, 345),
        (548, 220, 948, 345),
        (48, 430, 448, 555),
        (548, 430, 948, 555),
        (48, 780, 448, 905),
        (548, 780, 948, 905),
    ]

    for p_idx in range(num_pages):
        rng = random.Random(seed * 1009 + p_idx * 97)
        bg = (248 - (p_idx % 3) * 2, 249 - ((p_idx + 1) % 3) * 2, 252)
        img = Image.new("RGB", (page_size, page_size), bg)
        draw = ImageDraw.Draw(img)

        hc = header_colors[(p_idx // 4) % len(header_colors)]
        draw.rectangle([0, 0, page_size, 84], fill=hc)
        doc_tag = hashlib.md5(f"{seed}-{p_idx}".encode()).hexdigest()[:6].upper()
        draw.text((36, 22), f"TECHNICAL DOSSIER // SEC-{p_idx+1:03d} [{doc_tag}]", fill=(255, 255, 255), font=fonts["h1"])

        # Top summary strip
        draw.line([(36, 108), (page_size - 36, 108)], fill=(180, 190, 205), width=2)
        draw.text(
            (36, 120),
            f"Division: {TECH_WORDS[p_idx % len(TECH_WORDS)].upper()}  |  Batch Rev: R{p_idx+10}  |  Page {p_idx+1}/{num_pages}",
            fill=(55, 65, 80),
            font=fonts["h2"],
        )

        # Two-column dense text filler (upper & mid sections, clean spacing)
        for col_i, x0 in enumerate((40, 540)):
            y = 175
            for para in range(3):
                draw.text(
                    (x0, y),
                    f"{p_idx+1}.{col_i+1}.{para+1} {TECH_WORDS[(p_idx*3 + col_i + para) % len(TECH_WORDS)].title()} Analysis",
                    fill=hc,
                    font=fonts["h2"],
                )
                y += 28
                for line_i in range(4):
                    w1 = rng.choice(TECH_WORDS)
                    w2 = rng.choice(TECH_WORDS)
                    w3 = rng.choice(TECH_WORDS)
                    val_pct = f"{rng.randint(10, 99)}.{rng.randint(1, 9)}%"
                    draw.text(
                        (x0, y),
                        f"The {w1} scales {w2} by {val_pct} ({w3}).",
                        fill=(45, 52, 62),
                        font=fonts["body"],
                    )
                    y += 22
                y += 22

        # Mini KPI table + mini bar chart cleanly separated below prose
        draw.rectangle([40, 620, 480, 725], fill=(238, 242, 248), outline=(170, 182, 198), width=2)
        draw.text((54, 628), "Metric        Nominal     Drift      Margin", fill=(20, 30, 50), font=fonts["small"])
        for r_i in range(3):
            nm = TECH_WORDS[(p_idx + r_i * 5) % len(TECH_WORDS)][:8].ljust(8)
            v_a = f"{rng.uniform(1.0, 9.9):.2f}x"
            v_b = f"{rng.uniform(0.1, 4.9):.2f}%"
            v_c = f"+{rng.randint(12, 88)}dB"
            draw.text((54, 654 + r_i * 21), f"{nm}      {v_a}       {v_b}      {v_c}", fill=(40, 50, 65), font=fonts["small"])

        # Mini bar chart
        draw.rectangle([540, 620, 976, 725], fill=(242, 245, 249), outline=(170, 182, 198), width=2)
        for b_i in range(8):
            bh = rng.randint(18, 76)
            bx0 = 562 + b_i * 50
            draw.rectangle([bx0, 715 - bh, bx0 + 32, 715], fill=hc)

        # Lower notes row
        for col_i, x0 in enumerate((40, 540)):
            w1, w2 = rng.choice(TECH_WORDS), rng.choice(TECH_WORDS)
            draw.text((x0, 790), f"Note: {w1} variance remains within nominal {w2} bounds.", fill=(75, 85, 98), font=fonts["body"])
            draw.text((x0, 822), f"Audit check: nominal baseline verified at sector {p_idx+1}.", fill=(75, 85, 98), font=fonts["body"])

        # Footer
        draw.text((40, 970), f"CONFIDENTIAL ARCHIVE  |  INDEX {p_idx:04d}  |  HASH {doc_tag}", fill=(120, 130, 145), font=fonts["small"])

        # Inject crisp 2D needle callout box if this is a target page
        if p_idx in needle_by_page:
            sp = needle_by_page[p_idx]
            x1, y1, x2, y2 = slot_boxes[sp.quadrant]
            draw.rectangle([x1, y1, x2, y2], fill=(255, 250, 228), outline=(190, 40, 40), width=4)
            draw.rectangle([x1, y1, x2, y1 + 40], fill=(190, 40, 40))
            draw.text((x1 + 16, y1 + 8), f"AUDIT CHANNEL {sp.key}", fill=(255, 255, 255), font=fonts["needle_title"])
            draw.text((x1 + 18, y1 + 58), f"CODE: {sp.code}", fill=(15, 20, 30), font=fonts["needle_code"])

        pages.append(img)

    return pages, specs


def _render_video_frame(
    f_idx: int,
    num_frames: int,
    frame_size: int,
    needle: Optional[NeedleSpec],
    split_phase: Optional[str],  # None | "key_part" | "code_part"
) -> Image.Image:
    fonts = get_fonts()
    scene_len = max(20, num_frames // 6)
    sc_id = (f_idx // scene_len) % len(SCENE_PALETTES)
    sc_name, bg, mid, hi = SCENE_PALETTES[sc_id]

    img = Image.new("RGB", (frame_size, frame_size), bg)
    draw = ImageDraw.Draw(img)

    # Smooth subtle parallax grid (high temporal redundancy within a scene)
    shift = (f_idx * 4) % 64
    for gx in range(-64 + shift, frame_size, 64):
        draw.line([(gx, 60), (gx, frame_size - 40)], fill=mid, width=1)
    for gy in range(80, frame_size - 40, 64):
        draw.line([(0, gy), (frame_size, gy)], fill=mid, width=1)

    # Smoothly moving target object across scene
    obj_x = 40 + ((f_idx * 7) % (frame_size - 120))
    obj_y = 140 + int(60 * np.sin(f_idx * 0.15 + sc_id))
    draw.rounded_rectangle([obj_x, obj_y, obj_x + 70, obj_y + 48], radius=8, fill=hi, outline=(240, 245, 255), width=2)

    # Top HUD bar
    draw.rectangle([0, 0, frame_size, 44], fill=(12, 16, 24))
    draw.text((14, 12), f"CAM-{sc_id+1} {sc_name}  |  T={f_idx//2:04d}s", fill=(220, 235, 250), font=fonts["hud"])

    # Bottom status bar
    draw.rectangle([0, frame_size - 34, frame_size, frame_size], fill=(12, 16, 24))
    draw.text((14, frame_size - 26), f"FRAME {f_idx:04d}/{num_frames:04d}", fill=(170, 185, 205), font=fonts["small"])

    if needle is not None:
        # 6 spatial quadrants inside 512x512 safe central zone
        q_coords = [
            (28, 70), (242, 70),
            (28, 200), (242, 200),
            (28, 330), (242, 330),
        ]
        bx, by = q_coords[needle.quadrant]
        bw, bh = 242, 108
        draw.rectangle([bx, by, bx + bw, by + bh], fill=(255, 252, 232), outline=(225, 45, 45), width=4)
        draw.rectangle([bx, by, bx + bw, by + 34], fill=(210, 40, 40))
        if split_phase == "key_part":
            draw.text((bx + 12, by + 6), f"GATEWAY {needle.key}", fill=(255, 255, 255), font=fonts["vid_title"])
            draw.text((bx + 12, by + 52), "STATUS: NEXT FRAME", fill=(20, 25, 35), font=fonts["vid_title"])
        elif split_phase == "code_part":
            draw.text((bx + 12, by + 6), f"GATEWAY {needle.key} CODE", fill=(255, 255, 255), font=fonts["vid_title"])
            draw.text((bx + 12, by + 50), f"PASS: {needle.code}", fill=(15, 20, 30), font=fonts["vid_code"])
        else:
            draw.text((bx + 12, by + 6), f"GATEWAY {needle.key}", fill=(255, 255, 255), font=fonts["vid_title"])
            draw.text((bx + 12, by + 50), f"PASS: {needle.code}", fill=(15, 20, 30), font=fonts["vid_code"])

    return img


def generate_video_multiniah(
    target_tokens: int,
    k_needles: int = 4,
    seed: int = 42,
    frame_size: int = 512,
    cross_frame_3d: bool = False,
    single_depth: Optional[float] = None,
) -> Tuple[List[Image.Image], List[NeedleSpec]]:
    """Render deterministic synthetic long-video frames (even count, paired by temporal_patch_size=2)."""
    num_frames = video_frames_for_target_tokens(target_tokens)
    num_pairs = num_frames // 2
    # Keep last 2 pairs free if cross_frame_3d splits across pair p and p+1
    max_slot = max(1, num_pairs - 2) if cross_frame_3d else num_pairs
    specs = _sample_needles(k_needles, max_slot, seed, single_depth=single_depth)

    needle_by_pair: Dict[int, Tuple[NeedleSpec, Optional[str]]] = {}
    for sp in specs:
        if cross_frame_3d:
            needle_by_pair[sp.location_idx] = (sp, "key_part")
            needle_by_pair[sp.location_idx + 1] = (sp, "code_part")
        else:
            needle_by_pair[sp.location_idx] = (sp, None)

    frames: List[Image.Image] = []
    for f_idx in range(num_frames):
        p_idx = f_idx // 2
        sp, phase = needle_by_pair.get(p_idx, (None, None))
        frames.append(_render_video_frame(f_idx, num_frames, frame_size, sp, phase))
    return frames, specs


def build_doc_prompts(specs: Sequence[NeedleSpec]) -> Tuple[List[Tuple[str, str, str]], str]:
    """Return per-key (key, code, question) list + joint multi-needle question."""
    per_key = []
    for sp in specs:
        q = (
            f"Examine all document pages carefully. What is the exact 6-digit CODE listed inside the "
            f"AUDIT CHANNEL {sp.key} callout box? Reply with ONLY the 6-digit code."
        )
        per_key.append((sp.key, sp.code, q))
    keys_str = ", ".join(sp.key for sp in specs)
    joint_q = (
        f"List the exact 6-digit CODE for each AUDIT CHANNEL ({keys_str}) shown in the document pages. "
        f"Format one per line as KEY: CODE."
    )
    return per_key, joint_q


def build_video_prompts(specs: Sequence[NeedleSpec]) -> Tuple[List[Tuple[str, str, str]], str]:
    """Return per-key (key, code, question) list + joint multi-needle question."""
    per_key = []
    for sp in specs:
        q = (
            f"Watch the entire video carefully. What is the exact 6-digit PASS code displayed on the "
            f"GATEWAY {sp.key} sign? Reply with ONLY the 6-digit code."
        )
        per_key.append((sp.key, sp.code, q))
    keys_str = ", ".join(sp.key for sp in specs)
    joint_q = (
        f"List the exact 6-digit PASS code for each GATEWAY ({keys_str}) shown in the video. "
        f"Format one per line as KEY: CODE."
    )
    return per_key, joint_q


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/dir10_vlm_qwen3_8b/samples")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_pages, doc_specs = generate_doc_multiniah(4096, k_needles=4, seed=42)
    vid_frames, vid_specs = generate_video_multiniah(4096, k_needles=4, seed=42)
    doc_pages[doc_specs[0].location_idx].save(out_dir / "sample_doc_needle.png")
    vid_frames[vid_specs[0].location_idx * 2].save(out_dir / "sample_video_needle.png")
    print(f"Saved sample previews to {out_dir}")
    print("Doc specs:", doc_specs)
    print("Video specs:", vid_specs)
