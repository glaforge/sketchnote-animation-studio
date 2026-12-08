#!/usr/bin/env python3

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Semantic sketchnote section planner, cumulative state rasterizer, and 16:9 cropper.

Pure stdlib python3 + ffmpeg + ffprobe + gemini-api (no PIL/cv2/numpy).
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

PRESETS = {
    "01_dss_okrs": {
        "target": "inputs/01_dss_okrs_16x9.jpg",
        "blank": "inputs/blank_01_dss_okrs_16x9.jpg",
        "bw": "inputs/bw_01_dss_okrs_16x9.jpg",
        "out_dir": "sections/01_dss_okrs",
        "hint": (
            "Expected logical order (4 sections):\n"
            "1: Central 'DSS OKRs' cloud (center cloud + speech bubbles + robot on cloud).\n"
            "2: O1 Activate Agents & Developers (top-left banner, speech bubble, laptop/gears, "
            "KR 1.1-1.4 with icons, AND the incoming curved arrow from the central cloud up to O1).\n"
            "3: O2 Retain Agents & Developers (top-right speech cloud, banner, KR 2.1-2.3 with icons, "
            "AND the incoming curved arrows from the central cloud to O2 / KR 2.3).\n"
            "4: O3 Human + AI Accelerated Operations (center-bottom banner, bottom-left callout bubble "
            "with robot/human handshake & gears/laptop/cloud, KR 3.1-3.4 with icons, AND the incoming "
            "arrows from the central cloud down to O3 and bottom-left)."
        ),
    },
    "02_ax_imperative": {
        "target": "inputs/02_ax_imperative.jpg",
        "blank": "inputs/blank_02_ax_imperative.jpg",
        "bw": "inputs/bw_02_ax_imperative.jpg",
        "out_dir": "sections/02_ax_imperative",
        "hint": (
            "Expected logical order (5 sections):\n"
            "1: Top Header ('THE AGENT EXPERIENCE (AX) IMPERATIVE' banner + subtitle + 'UX -> DX -> AX' + robot).\n"
            "2: Left Column ('THE INFLECTION POINT' stats + 'Warning: Winner-Takes-All! 2 big pressures' + "
            "Training-Data Monoculture + 'Own Code' Substitution & broken bridge robots).\n"
            "3: Center Column ('THE 5-STAGE AGENT LIFECYCLE' + quote + '6 RULES OF AgX DESIGN' 1-6).\n"
            "4: Right Column ('CONCRETE ROADMAP' 90 Days + 'DevAx Continuous Evaluation Loop' + Project Scope / lightsage / AXIS / AXRank bubbles + robot/human).\n"
            "5: Bottom Banner ('The Ultimate Takeaway: Developers choose the API their AI agents don't choke on!')."
        ),
    },
    "03_engaging_builder": {
        "target": "inputs/03_engaging_builder.jpg",
        "blank": "inputs/blank_03_engaging_builder.jpg",
        "bw": "inputs/bw_03_engaging_builder.jpg",
        "out_dir": "sections/03_engaging_builder",
        "hint": (
            "Expected logical order (5 sections):\n"
            "1: Central Hub ('ENGAGING THE \"BUILDER\"' rectangle box + builder & robot holding lightbulb below it).\n"
            "2: Top-Left ('THE BUILDER PERSONA' banner + Diverse People, Problem-Solvers First, Domain Experts, Speed & Autonomy, AI is their 'Digital Coworker').\n"
            "3: Bottom-Left ('THE HURDLES TO GRADUATION' banner + jumping person + Technical Limitations + Psychological Barriers + arrow pointing to center).\n"
            "4: Top-Right ('THE \"BUILDER-FRIENDLY\" CLOUD' cloud + Intent-Based & Conversational UI, Guaranteed Hard Spending Caps, Graceful Degradation, Agentic AI Workflows + incoming curved arrow from central hub).\n"
            "5: Bottom-Right ('THE DevReL STRATEGY' megaphone/banner + bridge + 'SOLUTIONS!' curved arrow from central hub + Builder Relations Team, Delicious vs Nutritious, Focus on Outcomes, Strategic Partnerships, Confidence & Psychological Safety)."
        ),
    },
}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "order": {"type": "integer"},
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "polygon_1000": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "minItems": 4,
                    },
                },
                "required": ["order", "id", "title", "description", "polygon_1000"],
            },
            "minItems": 3,
        }
    },
    "required": ["sections"],
}

OVERLAY_COLORS = [
    (220, 38, 38),    # 1: red
    (37, 99, 235),    # 2: blue
    (22, 163, 74),    # 3: green
    (217, 119, 6),    # 4: amber
    (147, 51, 234),   # 5: purple
    (13, 148, 136),   # 6: teal
    (219, 39, 119),   # 7: magenta
    (79, 70, 229),    # 8: indigo
    (120, 53, 15),    # 9: brown
]


def probe_image(path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(path)]
    )
    info = json.loads(out)
    stream = next(s for s in info["streams"] if s.get("codec_type") == "video")
    return int(stream["width"]), int(stream["height"])


def decode_rgb24(path: Path, target_w: int | None = None, target_h: int | None = None) -> bytes:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if target_w is not None and target_h is not None:
        cmd.extend(["-vf", f"scale={target_w}:{target_h}:flags=lanczos"])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return subprocess.check_output(cmd)


def encode_jpeg(rgb_bytes: bytes | bytearray, w: int, h: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
        "-pix_fmt", "yuvj420p", "-frames:v", "1", "-q:v", "2",
        str(out_path),
    ]
    subprocess.run(cmd, input=bytes(rgb_bytes), check=True)


def crop_and_scale_1080p(
    in_path: Path, cx: int, cy: int, cw: int, ch: int, out_path: Path, out_w: int = 1920, out_h: int = 1080
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"crop={cw}:{ch}:{cx}:{cy},scale={out_w}:{out_h}:flags=lanczos"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(in_path),
        "-vf", vf,
        "-pix_fmt", "yuvj420p", "-frames:v", "1", "-q:v", "2",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def call_gemini_plan(image_path: Path, hint_text: str, model: str = "gemini-4-neon", portrait: bool = False) -> dict:
    prompt = (
        "Analyze this sketchnote image and divide it into its logical reading/drawing sections.\n"
        "For each section, produce:\n"
        "- order: 1-based integer drawing order\n"
        "- id: short snake_case identifier (e.g. 'sec_01_central_hub')\n"
        "- title: concise section title\n"
        "- description: short summary of the visual elements and text in this section\n"
        "- polygon_1000: a clean non-self-intersecting polygon of [x, y] vertices in normalized 0..1000 "
        "coordinates (x=0 left to 1000 right, y=0 top to 1000 bottom).\n\n"
        "CRITICAL POLYGON RULES:\n"
        "1. Route polygon edges carefully through blank paper gutters between sections so NO text, "
        "letter, icon, doodle, speech bubble, banner border, or connecting arrow is sliced in half.\n"
        "2. Use 8 to 24 vertices per polygon so boundaries hug curved shapes, clouds, and diagonal "
        "gutters cleanly.\n"
        "3. Every incoming connecting arrow from the central hub (or earlier section) to section k "
        "MUST be enclosed inside section k's polygon.\n"
        "4. Polygons must be mutually disjoint (do not overlap neighboring sections' ink) while "
        "covering all content of the sketchnote.\n\n"
    )
    if portrait:
        prompt += (
            "PORTRAIT LAYOUT NOTE: This is a vertical portrait sketchnote. Divide vertically stacked bands "
            "or cards cleanly top-to-bottom in reading order (3 to 8 sections) without slicing full-width "
            "containers horizontally unless side-by-side columns are clearly separate.\n\n"
        )
    if hint_text:
        prompt += f"Section structure guidance:\n{hint_text}\n"

    body = {
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": RESPONSE_SCHEMA,
        },
        "store": False,
    }
    cmd = [
        "gemini-api", "generate", prompt,
        "-m", model,
        "-i", str(image_path),
        "--stream=false",
        "--body", json.dumps(body),
        "--jq", '[.steps[]? | select(.type=="model_output") | .content[]? | select(.type=="text") | .text] | join("")',
    ]
    raw = subprocess.check_output(cmd, text=True).strip()
    return json.loads(raw)


def poly_1000_to_px(poly_1000: list[list[float]], w: int, h: int) -> list[tuple[float, float]]:
    return [
        (max(0.0, min(float(w), x * w / 1000.0)), max(0.0, min(float(h), y * h / 1000.0)))
        for x, y in poly_1000
    ]


def rasterize_polygon(w: int, h: int, poly_px: list[tuple[float, float]]) -> bytearray:
    """Scanline fill polygon into an alpha mask bytearray of size w * h (values 0 or 255)."""
    mask = bytearray(w * h)
    n = len(poly_px)
    if n < 3:
        return mask

    edges = []
    min_y = h
    max_y = 0
    for i in range(n):
        x1, y1 = poly_px[i]
        x2, y2 = poly_px[(i + 1) % n]
        if y1 == y2:
            continue
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        inv_dy = (x2 - x1) / (y2 - y1)
        edges.append((y1, y2, x1, inv_dy))
        if y1 < min_y:
            min_y = y1
        if y2 > max_y:
            max_y = y2

    y_start = max(0, int(math.floor(min_y)))
    y_end = min(h, int(math.ceil(max_y)) + 1)

    for y in range(y_start, y_end):
        py = y + 0.5
        xs = []
        for y1, y2, x1, inv_dy in edges:
            if y1 <= py < y2:
                xs.append(x1 + (py - y1) * inv_dy)
        if not xs:
            continue
        xs.sort()
        row_off = y * w
        for i in range(0, len(xs) - 1, 2):
            x0 = max(0, min(w, int(math.ceil(xs[i] - 0.5))))
            x1 = max(0, min(w, int(math.floor(xs[i + 1] + 0.5))))
            if x1 > x0:
                mask[row_off + x0 : row_off + x1] = b"\xff" * (x1 - x0)
    return mask


def box_blur_alpha(mask: bytearray, w: int, h: int, radius: int = 2) -> bytearray:
    """Separable 2D box blur on a 1-channel 0..255 mask (radius=2 -> 5x5, radius=1 -> 3x3)."""
    if radius <= 0:
        return bytearray(mask)

    win = 2 * radius + 1
    half = win // 2
    horiz = bytearray(w * h)

    # Horizontal pass
    for y in range(h):
        off = y * w
        row = mask[off : off + w]
        if b"\xff" not in row:
            continue
        if b"\x00" not in row:
            horiz[off : off + w] = b"\xff" * w
            continue

        # Initial window [-radius .. +radius] clamped at 0
        s = row[0] * (radius + 1)
        for dx in range(1, radius + 1):
            s += row[dx if dx < w else w - 1]
        for x in range(w):
            horiz[off + x] = (s + half) // win
            left_idx = x - radius
            right_idx = x + radius + 1
            s -= row[left_idx if left_idx >= 0 else 0]
            s += row[right_idx if right_idx < w else w - 1]

    # Vertical pass
    out = bytearray(w * h)
    for x in range(w):
        # Quick check if column is uniform
        col_nonzero = False
        for y in range(h):
            if horiz[y * w + x]:
                col_nonzero = True
                break
        if not col_nonzero:
            continue

        s = horiz[x] * (radius + 1)
        for dy in range(1, radius + 1):
            ry = dy if dy < h else h - 1
            s += horiz[ry * w + x]
        for y in range(h):
            out[y * w + x] = (s + half) // win
            top_y = y - radius
            bot_y = y + radius + 1
            s -= horiz[(top_y if top_y >= 0 else 0) * w + x]
            s += horiz[(bot_y if bot_y < h else h - 1) * w + x]

    return out


def composite_layer(
    base_rgb: bytearray,
    top_rgb: bytes,
    poly_alpha: bytearray,
    cum_alpha: bytearray,
    assign_remaining: bool = False,
    blank_rgb: bytes | None = None,
) -> tuple[bytearray, bytearray]:
    """Composite top_rgb onto base_rgb where cum_alpha isn't already covered.

    When blank_rgb is provided, preserves existing non-paper ink strokes in base_rgb
    across soft polygon feather borders when top_rgb at that pixel is clean blank paper.
    Returns (new_rgb, new_cum_alpha). Does not mutate inputs.
    """
    out_rgb = bytearray(base_rgb)
    new_cum = bytearray(cum_alpha)
    n_px = len(poly_alpha)

    for i in range(n_px):
        ca = cum_alpha[i]
        if ca >= 255:
            continue
        rem = 255 - ca
        a = rem if assign_remaining else min(poly_alpha[i], rem)
        if a <= 0:
            continue
        p = i * 3
        if ca == 0 and a == 255:
            out_rgb[p] = top_rgb[p]
            out_rgb[p + 1] = top_rgb[p + 1]
            out_rgb[p + 2] = top_rgb[p + 2]
            new_cum[i] = 255
        else:
            if blank_rgb is not None and not assign_remaining:
                base_diff = max(
                    abs(out_rgb[p] - blank_rgb[p]),
                    abs(out_rgb[p + 1] - blank_rgb[p + 1]),
                    abs(out_rgb[p + 2] - blank_rgb[p + 2]),
                )
                top_diff = max(
                    abs(top_rgb[p] - blank_rgb[p]),
                    abs(top_rgb[p + 1] - blank_rgb[p + 1]),
                    abs(top_rgb[p + 2] - blank_rgb[p + 2]),
                )
                if base_diff > 28 and top_diff <= 20:
                    nc = ca + a
                    new_cum[i] = 255 if nc > 255 else nc
                    continue
            # Normalize effective blend weight against remaining alpha or raw alpha
            inv = 255 - a
            out_rgb[p] = (out_rgb[p] * inv + top_rgb[p] * a + 127) // 255
            out_rgb[p + 1] = (out_rgb[p + 1] * inv + top_rgb[p + 1] * a + 127) // 255
            out_rgb[p + 2] = (out_rgb[p + 2] * inv + top_rgb[p + 2] * a + 127) // 255
            nc = ca + a
            new_cum[i] = 255 if nc > 255 else nc

    return out_rgb, new_cum


def measure_ink_bbox(
    target_rgb: bytes,
    blank_rgb: bytes,
    mask: bytearray,
    w: int,
    h: int,
    diff_thresh: int = 32,
) -> tuple[int, int, int, int]:
    """Find tight bounding box of non-paper ink pixels inside mask."""
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if mask[i] < 128:
                continue
            p = i * 3
            if (
                abs(target_rgb[p] - blank_rgb[p]) > diff_thresh
                or abs(target_rgb[p + 1] - blank_rgb[p + 1]) > diff_thresh
                or abs(target_rgb[p + 2] - blank_rgb[p + 2]) > diff_thresh
            ):
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < min_x or max_y < min_y:
        return 0, 0, w, h
    return min_x, min_y, max_x + 1, max_y + 1


def compute_crop_aspect(
    ink_bbox: tuple[int, int, int, int],
    w: int,
    h: int,
    pad_frac: float = 0.14,
    min_w_frac: float = 0.42,
    max_w_frac: float = 0.72,
    target_ar: float = 16.0 / 9.0,
) -> list[int]:
    """Compute [cx, cy, cw, ch] crop with aspect ratio target_ar centered on ink_bbox."""
    bx0, by0, bx1, by1 = ink_bbox
    bw = bx1 - bx0
    bh = by1 - by0
    center_x = (bx0 + bx1) / 2.0
    center_y = (by0 + by1) / 2.0

    # Padded dimensions (pad_frac on each side => 1 + 2 * pad_frac)
    pw = bw * (1.0 + 2.0 * pad_frac)
    ph = bh * (1.0 + 2.0 * pad_frac)

    cw_need = max(pw, ph * target_ar)
    if max_w_frac < 0.72:
        min_ink_cw = max(bw + 12.0, (bh + 12.0) * target_ar)
    else:
        min_ink_cw = max(bw * 1.05, bh * 1.05 * target_ar)

    # On portrait canvases where stacked cards span full width, allow full-width fit without clipping.
    eff_min_w_frac = min_w_frac
    eff_max_w_frac = max_w_frac
    if target_ar < 1.0 and bw > 0.58 * w:
        eff_max_w_frac = max(max_w_frac, min(1.0, (bw * 1.06) / max(1, w)))
        eff_min_w_frac = min(min_w_frac, 0.55)

    min_cw = eff_min_w_frac * w
    max_cw = max(eff_max_w_frac * w, min_ink_cw)

    cw_float = max(min_cw, min(max_cw, cw_need))
    ch_float = cw_float / target_ar
    if ch_float > h:
        ch_float = float(h)
        cw_float = ch_float * target_ar

    cw = max(16, min(w, int(round(cw_float))))
    ch = max(9, min(h, int(round(cw / target_ar))))
    if ch > h:
        ch = h
        cw = min(w, int(round(ch * target_ar)))

    cx = int(round(center_x - cw / 2.0))
    cy = int(round(center_y - ch / 2.0))
    cx = max(0, min(w - cw, cx))
    cy = max(0, min(h - ch, cy))

    # Ensure edge clamping never clips ink on the opposite side
    margin_x = min(6, max(0, (cw - bw) // 2))
    margin_y = min(6, max(0, (ch - bh) // 2))
    if cx > bx0 - margin_x:
        cx = max(0, bx0 - margin_x)
    if cx + cw < bx1 + margin_x:
        cx = min(w - cw, bx1 + margin_x - cw)
    if cy > by0 - margin_y:
        cy = max(0, by0 - margin_y)
    if cy + ch < by1 + margin_y:
        cy = min(h - ch, by1 + margin_y - ch)
    cx = max(0, min(w - cw, cx))
    cy = max(0, min(h - ch, cy))

    return [cx, cy, cw, ch]


def compute_crop_16x9(
    ink_bbox: tuple[int, int, int, int],
    w: int,
    h: int,
    pad_frac: float = 0.14,
    min_w_frac: float = 0.42,
    max_w_frac: float = 0.72,
) -> list[int]:
    """Compute [cx, cy, cw, ch] 16:9 crop centered on ink_bbox with configurable padding & zoom caps."""
    return compute_crop_aspect(
        ink_bbox, w, h, pad_frac=pad_frac, min_w_frac=min_w_frac, max_w_frac=max_w_frac, target_ar=16.0 / 9.0
    )


def _draw_pixel(buf: bytearray, w: int, h: int, x: int, y: int, color: tuple[int, int, int]) -> None:
    if 0 <= x < w and 0 <= y < h:
        p = (y * w + x) * 3
        buf[p] = color[0]
        buf[p + 1] = color[1]
        buf[p + 2] = color[2]


def _draw_line(
    buf: bytearray,
    w: int,
    h: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
    thickness: int = 3,
    dashed: bool = False,
) -> None:
    dx = x1 - x0
    dy = y1 - y0
    steps = max(1, int(math.hypot(dx, dy) * 1.5))
    r = thickness // 2
    for s in range(steps + 1):
        if dashed and (s // 10) % 2 == 1:
            continue
        t = s / steps
        px = int(round(x0 + dx * t))
        py = int(round(y0 + dy * t))
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                _draw_pixel(buf, w, h, px + ox, py + oy, color)


# Minimal 3x5 bitmap font for digits 0-9
FONT_3X5 = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "001", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
}


def _draw_badge(
    buf: bytearray, w: int, h: int, cx: int, cy: int, text: str, bg_color: tuple[int, int, int]
) -> None:
    scale = 4
    pad = 6
    char_w = 3 * scale
    char_h = 5 * scale
    gap = scale
    total_w = len(text) * char_w + max(0, len(text) - 1) * gap
    bw = total_w + 2 * pad
    bh = char_h + 2 * pad
    x0 = max(0, min(w - bw, cx - bw // 2))
    y0 = max(0, min(h - bh, cy - bh // 2))

    for py in range(y0, y0 + bh):
        for px in range(x0, x0 + bw):
            is_border = px in (x0, x0 + 1, x0 + bw - 2, x0 + bw - 1) or py in (y0, y0 + 1, y0 + bh - 2, y0 + bh - 1)
            c = (255, 255, 255) if is_border else bg_color
            _draw_pixel(buf, w, h, px, py, c)

    tx = x0 + pad
    ty = y0 + pad
    for ch in text:
        glyph = FONT_3X5.get(ch)
        if glyph:
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                _draw_pixel(buf, w, h, tx + gx * scale + sx, ty + gy * scale + sy, (255, 255, 255))
        tx += char_w + gap


def render_overlay(target_rgb: bytes, w: int, h: int, sections: list[dict], out_path: Path) -> None:
    buf = bytearray(target_rgb)
    for sec in sections:
        idx = (sec["order"] - 1) % len(OVERLAY_COLORS)
        color = OVERLAY_COLORS[idx]
        poly = poly_1000_to_px(sec["polygon_1000"], w, h)
        # Draw polygon edges (solid, 3px)
        for i in range(len(poly)):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % len(poly)]
            _draw_line(buf, w, h, x0, y0, x1, y1, color, thickness=3, dashed=False)
        # Draw 16:9 crop box (dashed, 3px)
        cx, cy, cw, ch = sec["crop_px"]
        _draw_line(buf, w, h, cx, cy, cx + cw - 1, cy, color, thickness=3, dashed=True)
        _draw_line(buf, w, h, cx + cw - 1, cy, cx + cw - 1, cy + ch - 1, color, thickness=3, dashed=True)
        _draw_line(buf, w, h, cx + cw - 1, cy + ch - 1, cx, cy + ch - 1, color, thickness=3, dashed=True)
        _draw_line(buf, w, h, cx, cy + ch - 1, cx, cy, color, thickness=3, dashed=True)

        # Draw order badge at polygon centroid
        pcx = int(sum(p[0] for p in poly) / len(poly))
        pcy = int(sum(p[1] for p in poly) / len(poly))
        _draw_badge(buf, w, h, pcx, pcy, str(sec["order"]), color)

    encode_jpeg(buf, w, h, out_path)


def process_sketchnote(
    name: str,
    target_path: Path,
    blank_path: Path,
    bw_path: Path,
    out_dir: Path,
    hint: str = "",
    render_only: bool = False,
    pad_frac: float = 0.14,
    min_w_frac: float = 0.42,
    max_w_frac: float = 0.72,
    model: str = "gemini-4-neon",
    aspect_ratio: str = "auto",
) -> None:
    print(f"=== Processing {name} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "sections_plan.json"

    w, h = probe_image(target_path)
    bw_w, bw_h = probe_image(bw_path)
    bl_w, bl_h = probe_image(blank_path)
    if (bl_w, bl_h) != (w, h):
        raise ValueError(f"Blank dimensions {(bl_w, bl_h)} != target {(w, h)}")

    resolved_aspect = ("9:16" if h > w else "16:9") if aspect_ratio == "auto" else aspect_ratio
    out_w, out_h = (1080, 1920) if resolved_aspect == "9:16" else (1920, 1080)
    target_ar = out_w / float(out_h)

    if render_only:
        if not plan_path.exists():
            raise FileNotFoundError(f"--render-only requires existing {plan_path}")
        plan = json.loads(plan_path.read_text())
    else:
        print(f"Calling {model} for {target_path} ({w}x{h}, aspect={resolved_aspect})...")
        plan = call_gemini_plan(target_path, hint, model=model, portrait=(resolved_aspect == "9:16"))

    sections = sorted(plan["sections"], key=lambda s: s["order"])
    n_sec = len(sections)
    print(f"Planned {n_sec} sections for {name}.")

    target_rgb = decode_rgb24(target_path)
    blank_rgb = decode_rgb24(blank_path)
    bw_rgb = decode_rgb24(bw_path, target_w=w, target_h=h)

    # state_00.jpg = exact copy of blank
    state_00_path = out_dir / "state_00.jpg"
    shutil.copy2(blank_path, state_00_path)

    state_rgb = bytearray(blank_rgb)
    cum_alpha = bytearray(w * h)

    for idx, sec in enumerate(sections, start=1):
        sec["order"] = idx
        poly_px = poly_1000_to_px(sec["polygon_1000"], w, h)
        hard_mask = rasterize_polygon(w, h, poly_px)
        feathered = box_blur_alpha(hard_mask, w, h, radius=2)

        # Ink bounding box inside hard_mask for tight, accurate zoom crop
        ink_bbox = measure_ink_bbox(target_rgb, blank_rgb, hard_mask, w, h)
        sec["ink_bbox_px"] = list(ink_bbox)
        sec_pad = float(sec.get("pad_frac", pad_frac))
        sec_min_w = float(sec.get("min_w_frac", min_w_frac))
        sec_max_w = float(sec.get("max_w_frac", max_w_frac))
        crop_px = compute_crop_aspect(
            ink_bbox, w, h, pad_frac=sec_pad, min_w_frac=sec_min_w, max_w_frac=sec_max_w, target_ar=target_ar
        )
        sec["crop_px"] = crop_px

        is_last = idx == n_sec

        # state_0k_bw: sections 1..k-1 in color from state_{k-1}, section k in B&W
        bw_state_rgb, _ = composite_layer(
            state_rgb, bw_rgb, feathered, cum_alpha, assign_remaining=is_last, blank_rgb=blank_rgb
        )
        state_bw_path = out_dir / f"state_{idx:02d}_bw.jpg"
        encode_jpeg(bw_state_rgb, w, h, state_bw_path)

        # state_0k: cumulative color composite
        state_end_path = out_dir / f"state_{idx:02d}.jpg"
        if is_last:
            # Assign all remaining pixels so state_0N.jpg is 100% identical to target
            shutil.copy2(target_path, state_end_path)
            state_rgb = bytearray(target_rgb)
        else:
            state_rgb, cum_alpha = composite_layer(
                state_rgb, target_rgb, feathered, cum_alpha, assign_remaining=False, blank_rgb=blank_rgb
            )
            encode_jpeg(state_rgb, w, h, state_end_path)

        # Export cropped triplets scaled to target out_w x out_h for section k
        cx, cy, cw, ch = crop_px
        prev_state_path = out_dir / f"state_{idx - 1:02d}.jpg"
        crop_and_scale_1080p(prev_state_path, cx, cy, cw, ch, out_dir / f"sec_{idx:02d}_start.jpg", out_w, out_h)
        crop_and_scale_1080p(state_bw_path, cx, cy, cw, ch, out_dir / f"sec_{idx:02d}_bw.jpg", out_w, out_h)
        crop_and_scale_1080p(state_end_path, cx, cy, cw, ch, out_dir / f"sec_{idx:02d}_end.jpg", out_w, out_h)

        print(
            f"  [{idx}/{n_sec}] {sec['id']} | ink_bbox={ink_bbox} | "
            f"crop_px={crop_px} ({cw/w:.2f}W)"
        )

    plan_out = {
        "name": name,
        "width": w,
        "height": h,
        "aspect_ratio": resolved_aspect,
        "out_width": out_w,
        "out_height": out_h,
        "target_image": str(target_path),
        "blank_image": str(blank_path),
        "bw_image": str(bw_path),
        "bw_native_size": [bw_w, bw_h],
        "sections": sections,
    }
    plan_path.write_text(json.dumps(plan_out, indent=2) + "\n")

    overlay_path = out_dir / "sections_overlay.jpg"
    render_overlay(target_rgb, w, h, sections, overlay_path)
    print(f"Saved {plan_path} and {overlay_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan and render cumulative sketchnote sections.")
    parser.add_argument("--name", choices=list(PRESETS.keys()), help="Preset sketchnote name")
    parser.add_argument("--all", action="store_true", help="Process all 3 preset sketchnotes")
    parser.add_argument("--target", type=Path, help="Custom target sketchnote image")
    parser.add_argument("--blank", type=Path, help="Custom blank canvas image")
    parser.add_argument("--bw", type=Path, help="Custom B&W ink image")
    parser.add_argument("--out-dir", type=Path, help="Custom output directory")
    parser.add_argument("--hint", default="", help="Optional section guidance text")
    parser.add_argument("--render-only", action="store_true", help="Re-render from existing sections_plan.json")
    parser.add_argument("--pad-frac", type=float, default=0.14, help="Padding fraction per side for crop")
    parser.add_argument("--min-w-frac", type=float, default=0.42, help="Minimum crop width fraction of canvas width")
    parser.add_argument("--max-w-frac", type=float, default=0.72, help="Maximum crop width fraction of canvas width")
    parser.add_argument("--aspect-ratio", choices=["auto", "16:9", "9:16"], default="auto",
                        help="Output aspect ratio (default: auto from image dimensions)")
    parser.add_argument("--model", default="gemini-4-neon", help="Gemini model ID (default: gemini-4-neon)")
    args = parser.parse_args()

    if args.all:
        for name, cfg in PRESETS.items():
            process_sketchnote(
                name=name,
                target_path=ROOT_DIR / cfg["target"],
                blank_path=ROOT_DIR / cfg["blank"],
                bw_path=ROOT_DIR / cfg["bw"],
                out_dir=ROOT_DIR / cfg["out_dir"],
                hint=cfg["hint"],
                render_only=args.render_only,
                pad_frac=args.pad_frac,
                min_w_frac=args.min_w_frac,
                max_w_frac=args.max_w_frac,
                model=args.model,
                aspect_ratio=args.aspect_ratio,
            )
    elif args.name:
        cfg = PRESETS[args.name]
        process_sketchnote(
            name=args.name,
            target_path=ROOT_DIR / cfg["target"],
            blank_path=ROOT_DIR / cfg["blank"],
            bw_path=ROOT_DIR / cfg["bw"],
            out_dir=ROOT_DIR / cfg["out_dir"],
            hint=args.hint or cfg["hint"],
            render_only=args.render_only,
            pad_frac=args.pad_frac,
            min_w_frac=args.min_w_frac,
            max_w_frac=args.max_w_frac,
            model=args.model,
            aspect_ratio=args.aspect_ratio,
        )
    elif args.target and args.blank and args.bw and args.out_dir:
        process_sketchnote(
            name=args.out_dir.name,
            target_path=args.target,
            blank_path=args.blank,
            bw_path=args.bw,
            out_dir=args.out_dir,
            hint=args.hint,
            render_only=args.render_only,
            pad_frac=args.pad_frac,
            min_w_frac=args.min_w_frac,
            max_w_frac=args.max_w_frac,
            model=args.model,
            aspect_ratio=args.aspect_ratio,
        )
    else:
        parser.error("Provide --all, --name <preset>, or --target/--blank/--bw/--out-dir")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
