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

"""Vector artist hand rig, stroke polyline/color extraction, and pen-swap trajectory planning."""

from __future__ import annotations

import base64
import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
    import resvg_py
except Exception:  # pragma: no cover - optional fallback if raster libs unavailable
    cv2 = None
    resvg_py = None

SVG_NS = "http://www.w3.org/2000/svg"
TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

DEFAULT_INK_HEX = "#1a1d24"
DEFAULT_FILL_HEX = "#9aa4b2"


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    s = hx.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (26, 29, 36)
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, int(r))):02x}{max(0, min(255, int(g))):02x}{max(0, min(255, int(b))):02x}"


def color_distance(hex_a: str, hex_b: str) -> float:
    """Weighted perceptual RGB distance (0..~255 scale)."""
    r1, g1, b1 = _hex_to_rgb(hex_a)
    r2, g2, b2 = _hex_to_rgb(hex_b)
    rm = 0.5 * (r1 + r2)
    dr = r1 - r2
    dg = g1 - g2
    db = b1 - b2
    return math.sqrt((2.0 + rm / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - rm) / 256.0) * db * db) / 3.0


def _color_chroma(rgb: tuple[int, int, int]) -> float:
    return float(max(rgb) - min(rgb))


def _color_luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _vivid_marker_hex(hex_color: str) -> str:
    """Nudge ultra-pale pastel/washed tints gently into clear recognizable marker barrel colors."""
    r, g, b = _hex_to_rgb(hex_color)
    mx, mn = max(r, g, b), min(r, g, b)
    chroma = mx - mn
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    # Collapse genuinely neutral near-white greys to light cool grey; keep chromatic pastels vivid
    if luma > 200 and chroma < 14:
        return "#9aa4b2"  # light cool grey marker
    if luma > 210 and chroma >= 14:
        # Boost chroma while preserving exact hue so pastel barrels read clearly
        mean = (r + g + b) / 3.0
        r = int(round(max(0, min(255, mean + (r - mean) * 1.60 - 16))))
        g = int(round(max(0, min(255, mean + (g - mean) * 1.60 - 16))))
        b = int(round(max(0, min(255, mean + (b - mean) * 1.60 - 16))))
        return _rgb_to_hex(r, g, b)
    return _rgb_to_hex(r, g, b)


# ---------------------------------------------------------------------------
# SVG Path Polyline Sampler
# ---------------------------------------------------------------------------

def sample_svg_path_polyline(d: str, curve_steps: int = 8) -> tuple[list[float], list[float], list[float]]:
    """Sample an SVG path d into parallel arrays (cum_s, xs, ys)."""
    if not d:
        return [0.0], [0.0], [0.0]
    tokens = TOKEN_RE.findall(d)
    if not tokens:
        return [0.0], [0.0], [0.0]

    idx = 0
    n = len(tokens)
    cmd = ""
    cur = 0j
    start = 0j
    last_ctrl: complex | None = None
    last_cmd = ""

    cum_s: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    total_s = 0.0

    def push_pt(pt: complex, move_only: bool = False) -> None:
        nonlocal total_s
        if not xs:
            cum_s.append(0.0)
            xs.append(pt.real)
            ys.append(pt.imag)
            return
        dx = pt.real - xs[-1]
        dy = pt.imag - ys[-1]
        seg = math.hypot(dx, dy)
        if seg < 1e-4:
            return
        if not move_only:
            total_s += seg
        else:
            # Tiny epsilon move continuity for subpath jumps
            total_s += seg
        cum_s.append(total_s)
        xs.append(pt.real)
        ys.append(pt.imag)

    def is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    def cubic_pt(p0: complex, p1: complex, p2: complex, p3: complex, t: float) -> complex:
        mt = 1.0 - t
        return (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3

    def quad_pt(p0: complex, p1: complex, p2: complex, t: float) -> complex:
        mt = 1.0 - t
        return (mt ** 2) * p0 + 2.0 * mt * t * p1 + (t ** 2) * p2

    while idx < n:
        if is_cmd(tokens[idx]):
            cmd = tokens[idx]
            idx += 1
            if cmd in ("Z", "z"):
                push_pt(start)
                cur = start
                last_ctrl = None
                last_cmd = cmd
                continue
        elif cmd == "":
            break

        if cmd in ("M", "m"):
            first = True
            while idx < n and not is_cmd(tokens[idx]):
                x, y = next_float(), next_float()
                pt = complex(x, y) if cmd == "M" else cur + complex(x, y)
                push_pt(pt, move_only=first)
                if first:
                    start = pt
                    first = False
                cur = pt
                last_ctrl = None
                last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            while idx < n and not is_cmd(tokens[idx]):
                x, y = next_float(), next_float()
                pt = complex(x, y) if cmd == "L" else cur + complex(x, y)
                push_pt(pt)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("H", "h"):
            while idx < n and not is_cmd(tokens[idx]):
                x = next_float()
                pt = complex(x, cur.imag) if cmd == "H" else complex(cur.real + x, cur.imag)
                push_pt(pt)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("V", "v"):
            while idx < n and not is_cmd(tokens[idx]):
                y = next_float()
                pt = complex(cur.real, y) if cmd == "V" else complex(cur.real, cur.imag + y)
                push_pt(pt)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("C", "c"):
            while idx < n and not is_cmd(tokens[idx]):
                x1, y1 = next_float(), next_float()
                x2, y2 = next_float(), next_float()
                x3, y3 = next_float(), next_float()
                if cmd == "C":
                    p1, p2, p3 = complex(x1, y1), complex(x2, y2), complex(x3, y3)
                else:
                    p1, p2, p3 = cur + complex(x1, y1), cur + complex(x2, y2), cur + complex(x3, y3)
                for s in range(1, curve_steps + 1):
                    push_pt(cubic_pt(cur, p1, p2, p3, s / curve_steps))
                last_ctrl = p2
                cur = p3
                last_cmd = cmd
        elif cmd in ("S", "s"):
            while idx < n and not is_cmd(tokens[idx]):
                x2, y2 = next_float(), next_float()
                x3, y3 = next_float(), next_float()
                p1 = (2.0 * cur - last_ctrl) if (last_cmd in ("C", "c", "S", "s") and last_ctrl is not None) else cur
                if cmd == "S":
                    p2, p3 = complex(x2, y2), complex(x3, y3)
                else:
                    p2, p3 = cur + complex(x2, y2), cur + complex(x3, y3)
                for s in range(1, curve_steps + 1):
                    push_pt(cubic_pt(cur, p1, p2, p3, s / curve_steps))
                last_ctrl = p2
                cur = p3
                last_cmd = cmd
        elif cmd in ("Q", "q"):
            while idx < n and not is_cmd(tokens[idx]):
                x1, y1 = next_float(), next_float()
                x2, y2 = next_float(), next_float()
                if cmd == "Q":
                    p1, p2 = complex(x1, y1), complex(x2, y2)
                else:
                    p1, p2 = cur + complex(x1, y1), cur + complex(x2, y2)
                for s in range(1, curve_steps + 1):
                    push_pt(quad_pt(cur, p1, p2, s / curve_steps))
                last_ctrl = p1
                cur = p2
                last_cmd = cmd
        elif cmd in ("T", "t"):
            while idx < n and not is_cmd(tokens[idx]):
                x2, y2 = next_float(), next_float()
                p1 = (2.0 * cur - last_ctrl) if (last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None) else cur
                p2 = complex(x2, y2) if cmd == "T" else cur + complex(x2, y2)
                for s in range(1, curve_steps + 1):
                    push_pt(quad_pt(cur, p1, p2, s / curve_steps))
                last_ctrl = p1
                cur = p2
                last_cmd = cmd
        elif cmd in ("A", "a"):
            while idx < n and not is_cmd(tokens[idx]):
                _rx, _ry, _rot, _laf, _sf = next_float(), next_float(), next_float(), next_float(), next_float()
                x, y = next_float(), next_float()
                pt = complex(x, y) if cmd == "A" else cur + complex(x, y)
                push_pt(pt)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        else:
            break

    if not cum_s:
        return [0.0], [0.0], [0.0]
    return cum_s, xs, ys


def eval_polyline_point(poly: tuple[list[float], list[float], list[float]], u: float) -> tuple[float, float]:
    cum_s, xs, ys = poly
    if len(xs) == 1 or cum_s[-1] <= 1e-6:
        return xs[0], ys[0]
    u = max(0.0, min(1.0, u))
    target = u * cum_s[-1]
    lo, hi = 0, len(cum_s) - 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if cum_s[mid] <= target:
            lo = mid
        else:
            hi = mid
    span = cum_s[hi] - cum_s[lo]
    if span <= 1e-9:
        return xs[hi], ys[hi]
    frac = max(0.0, min(1.0, (target - cum_s[lo]) / span))
    return xs[lo] + (xs[hi] - xs[lo]) * frac, ys[lo] + (ys[hi] - ys[lo]) * frac


# ---------------------------------------------------------------------------
# Artwork Color Extraction & Pen-Swap Segmentation
# ---------------------------------------------------------------------------

def _parse_canvas_size(root: ET.Element) -> tuple[int, int]:
    vb = (root.get("viewBox") or "").replace(",", " ").split()
    if len(vb) == 4:
        try:
            w = max(1, int(round(float(vb[2]))))
            h = max(1, int(round(float(vb[3]))))
            return w, h
        except ValueError:
            pass
    try:
        w = int(round(float(root.get("width") or "1920")))
        h = int(round(float(root.get("height") or "1080")))
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    return 1920, 1080


def _hand_screen_scale(out_w: float, out_h: float) -> float:
    """Base screen-relative hand scale (smaller on 9:16 / 1:1 so hand doesn't dominate narrower frames)."""
    if out_h > out_w:
        return 0.62
    if 0.85 <= (out_w / max(1.0, out_h)) <= 1.15:
        return 0.72
    return 0.90


def _render_layer_rgba(root: ET.Element, keep_suffix: str) -> np.ndarray | None:
    if resvg_py is None or cv2 is None:
        return None
    canvas_w, canvas_h = _parse_canvas_size(root)
    clone = copy.deepcopy(root)
    clone.set("viewBox", f"0 0 {canvas_w} {canvas_h}")
    clone.set("width", str(canvas_w))
    clone.set("height", str(canvas_h))
    for el in clone.iter():
        if el.get("mask"):
            del el.attrib["mask"]
        eid = el.get("id", "")
        if eid == "bg_layer" or eid == "hand_rig" or eid.endswith("_white_overlays"):
            el.set("display", "none")
        elif (eid.endswith("_ink") or eid.endswith("_fills")) and not eid.endswith(keep_suffix):
            el.set("display", "none")
    png_bytes = resvg_py.svg_to_bytes(
        ET.tostring(clone, encoding="unicode"), width=canvas_w, height=canvas_h, skip_system_fonts=True
    )
    arr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.shape[2] < 4:
        return None
    return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)


def _sample_patch_color(
    rgba: np.ndarray | None,
    poly: tuple[list[float], list[float], list[float]],
    stage: str,
    stroke_width: float = 8.0,
) -> str | None:
    if rgba is None:
        return DEFAULT_INK_HEX if stage == "ink" else None
    h, w = rgba.shape[:2]
    pts: list[tuple[int, int]] = []
    for u in (0.05, 0.16, 0.27, 0.39, 0.50, 0.61, 0.73, 0.84, 0.95):
        px, py = eval_polyline_point(poly, u)
        pts.append((max(0, min(w - 1, int(round(px)))), max(0, min(h - 1, int(round(py))))))

    rad = max(3, int(round(stroke_width * 0.5)))
    samples: list[np.ndarray] = []
    for r_try in (rad, rad + 4):
        samples = []
        for cx, cy in pts:
            patch = rgba[max(0, cy - r_try) : min(h, cy + r_try + 1), max(0, cx - r_try) : min(w, cx + r_try + 1)]
            alpha = patch[:, :, 3] >= 40
            if np.any(alpha):
                samples.append(patch[alpha][:, :3])
        if samples:
            break
    if not samples:
        return DEFAULT_INK_HEX if stage == "ink" else None

    rgb = np.vstack(samples)
    chroma = np.max(rgb, axis=1).astype(np.int16) - np.min(rgb, axis=1).astype(np.int16)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    if stage == "ink":
        # Dark ink strokes usually look black; only pick colored ink if strongly saturated
        dark = rgb[(luma < 95) & (chroma < 35)]
        if len(dark) >= max(3, int(0.45 * len(rgb))):
            return DEFAULT_INK_HEX
        sat = rgb[chroma >= 35]
        pick = sat if len(sat) >= 3 else rgb
        med = np.median(pick, axis=0)
        return _rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))

    # For color fill: prefer colorful non-near-white pixels so outline borders don't wash out fills
    vibrant = rgb[(chroma >= 16) & (luma < 242)]
    if len(vibrant) >= 3:
        med = np.median(vibrant, axis=0)
        return _rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))
    non_white = rgb[luma < 238]
    pick = non_white if len(non_white) >= 2 else rgb
    med = np.median(pick, axis=0)
    return _rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))


def enrich_strokes_geometry_and_color(
    root: ET.Element,
    ink_by_sec: dict[str, list[dict[str, Any]]],
    fill_by_sec: dict[str, list[dict[str, Any]]],
) -> dict[str, tuple[list[float], list[float], list[float]]]:
    """Attach stroke polylines and sampled RGB colors directly to stroke dicts."""
    fills_rgba: np.ndarray | None = None
    ink_rgba = _render_layer_rgba(root, "_ink")
    polylines: dict[str, tuple[list[float], list[float], list[float]]] = {}

    for stage, by_sec in (("ink", ink_by_sec), ("fill", fill_by_sec)):
        for _sec_id, strokes in by_sec.items():
            for s in strokes:
                d_attr = s["element"].get("d", "")
                poly = sample_svg_path_polyline(d_attr, curve_steps=8)
                polylines[s["id"]] = poly
                if stage == "fill":
                    df = (s["element"].get("data-fill") or "").strip()
                    if re.fullmatch(r"#[0-9a-fA-F]{6}", df) or re.fullmatch(r"#[0-9a-fA-F]{3}", df):
                        s["pen_color"] = df.lower()
                        continue
                    if fills_rgba is None:
                        fills_rgba = _render_layer_rgba(root, "_fills")
                    rgba = fills_rgba
                else:
                    rgba = ink_rgba
                try:
                    sw = float(s["element"].get("stroke-width", "8") or 8.0)
                except ValueError:
                    sw = 8.0
                s["pen_color"] = _sample_patch_color(rgba, poly, stage, stroke_width=sw)

    return polylines


def _rgb_hue_deg(rgb: tuple[int, int, int]) -> float:
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        return 0.0
    if mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return (h * 60.0) % 360.0


def colors_compatible_for_same_marker(hex_a: str, hex_b: str) -> bool:
    """Return True only if two colors belong to the same marker hue/luma family."""
    rgb_a = _hex_to_rgb(hex_a)
    rgb_b = _hex_to_rgb(hex_b)
    ch_a, ch_b = _color_chroma(rgb_a), _color_chroma(rgb_b)
    lu_a, lu_b = _color_luma(rgb_a), _color_luma(rgb_b)
    if (ch_a < 14.0 and ch_b >= 18.0) or (ch_b < 14.0 and ch_a >= 18.0):
        return False
    if ch_a < 16.0 and ch_b < 16.0:
        return abs(lu_a - lu_b) <= 70.0
    ha = _rgb_hue_deg(rgb_a)
    hb = _rgb_hue_deg(rgb_b)
    dh = abs(ha - hb)
    dh = min(dh, 360.0 - dh)
    return (dh <= 30.0) and (abs(lu_a - lu_b) <= 75.0)


def _hue_pair_cost(hex_a: str, hex_b: str) -> tuple[float, float]:
    rgb_a = _hex_to_rgb(hex_a)
    rgb_b = _hex_to_rgb(hex_b)
    ch_a, ch_b = _color_chroma(rgb_a), _color_chroma(rgb_b)
    if ch_a < 16.0 and ch_b < 16.0:
        dh = abs(_color_luma(rgb_a) - _color_luma(rgb_b)) * 0.5
    elif ch_a < 14.0 or ch_b < 14.0:
        dh = 120.0
    else:
        ha = _rgb_hue_deg(rgb_a)
        hb = _rgb_hue_deg(rgb_b)
        dh = abs(ha - hb)
        dh = min(dh, 360.0 - dh)
    return (dh, color_distance(hex_a, hex_b))


def _pick_cluster_color(strokes: list[dict[str, Any]], stage: str) -> str:
    if stage == "ink":
        # Majority ink color weighted by length; default fineliner black unless majority strongly colored
        col_weights: dict[str, float] = {}
        tot_w = 0.0
        for s in strokes:
            c = s.get("pen_color") or DEFAULT_INK_HEX
            w = max(1.0, float(s.get("data_len", 1.0)))
            col_weights[c] = col_weights.get(c, 0.0) + w
            tot_w += w
        black_w = sum(w for c, w in col_weights.items() if _color_luma(_hex_to_rgb(c)) < 90 and _color_chroma(_hex_to_rgb(c)) < 38)
        if black_w >= 0.45 * max(1.0, tot_w):
            return DEFAULT_INK_HEX
        best_c = max(col_weights.items(), key=lambda kv: kv[1])[0]
        return best_c

    # Fill: bin by 30-degree hue family + neutral bin so opposite hues never average into grey mud
    bins: dict[int, list[tuple[float, tuple[int, int, int]]]] = {}
    for s in strokes:
        c = s.get("pen_color")
        if not c:
            continue
        rgb = _hex_to_rgb(c)
        chroma = _color_chroma(rgb)
        luma = _color_luma(rgb)
        len_w = max(1.0, float(s.get("data_len", 1.0)))
        if chroma < 16 or (luma > 242 and chroma < 20):
            b_idx = -1
            w = len_w * (0.45 if luma > 232 else 0.85)
        else:
            b_idx = int(_rgb_hue_deg(rgb) // 30.0) % 12
            w = len_w * (1.0 + (chroma / 18.0) ** 1.5)
        bins.setdefault(b_idx, []).append((w, rgb))

    if not bins:
        return DEFAULT_FILL_HEX

    # Prefer chromatic hue bins over neutral grey whenever chromatic strokes are meaningful
    chrom_bins = {k: v for k, v in bins.items() if k >= 0}
    if chrom_bins:
        chrom_tot = sum(w for lst in chrom_bins.values() for w, _ in lst)
        neut_tot = sum(w for w, _ in bins.get(-1, []))
        use_bins = chrom_bins if chrom_tot >= 0.30 * (chrom_tot + neut_tot) else bins
    else:
        use_bins = bins

    win_bin = max(use_bins.values(), key=lambda lst: sum(w for w, _ in lst))
    tot = sum(w for w, _ in win_bin)
    r = sum(w * rgb[0] for w, rgb in win_bin) / tot
    g = sum(w * rgb[1] for w, rgb in win_bin) / tot
    b = sum(w * rgb[2] for w, rgb in win_bin) / tot
    return _vivid_marker_hex(_rgb_to_hex(int(round(r)), int(round(g)), int(round(b))))


def group_pen_runs(
    strokes: list[dict[str, Any]],
    stage: str,
    total_dur: float,
    max_swaps: int = 5,
    swap_gap: float = 0.34,
    dist_thresh: float = 48.0,
) -> list[dict[str, Any]]:
    """Cluster ordered strokes into cohesive pen-color runs with hue-aware off-screen swaps."""
    if not strokes:
        return []

    tot_len = max(1.0, sum(max(1.5, float(s["data_len"])) for s in strokes))
    if stage == "ink":
        ink_col = _pick_cluster_color(strokes, "ink")
        for s in strokes:
            s["pen_color"] = ink_col
        return [{"tool": "ink", "color": ink_col, "strokes": strokes, "weight": tot_len}]

    # Group fill strokes by hue-compatible color family in order of first appearance,
    # keeping each color family's strokes in their original spatial/sub-item order.
    buckets: list[dict[str, Any]] = []
    pending_none: list[dict[str, Any]] = []
    for s in strokes:
        col = s.get("pen_color")
        if not col:
            if buckets:
                buckets[-1]["strokes"].append(s)
            else:
                pending_none.append(s)
            continue

        matches = [
            (idx, _hue_pair_cost(b["rep_color"], col))
            for idx, b in enumerate(buckets)
            if colors_compatible_for_same_marker(b["rep_color"], col)
        ]
        if matches:
            best_idx = min(matches, key=lambda item: item[1])[0]
            buckets[best_idx]["strokes"].append(s)
        else:
            new_strokes = pending_none + [s] if pending_none else [s]
            pending_none = []
            buckets.append({"rep_color": col, "strokes": new_strokes})

    if not buckets:
        buckets.append({"rep_color": DEFAULT_FILL_HEX, "strokes": pending_none})

    for b in buckets:
        b["color"] = _pick_cluster_color(b["strokes"], stage)
        b["weight"] = sum(max(1.5, float(s["data_len"])) for s in b["strokes"])

    def _merge_buckets(i: int, j: int) -> None:
        buckets[i]["strokes"].extend(buckets[j]["strokes"])
        buckets[i]["color"] = _pick_cluster_color(buckets[i]["strokes"], stage)
        buckets[i]["weight"] += buckets[j]["weight"]
        buckets.pop(j)

    # Pass 1: merge any buckets whose canonical marker colors are hue/luma compatible
    merged_any = True
    while merged_any and len(buckets) > 1:
        merged_any = False
        best_pair: tuple[tuple[float, float], int, int] | None = None
        for i in range(len(buckets)):
            for j in range(i + 1, len(buckets)):
                if colors_compatible_for_same_marker(buckets[i]["color"], buckets[j]["color"]):
                    cost = _hue_pair_cost(buckets[i]["color"], buckets[j]["color"])
                    if best_pair is None or cost < best_pair[0]:
                        best_pair = (cost, i, j)
        if best_pair is not None:
            _merge_buckets(best_pair[1], best_pair[2])
            merged_any = True

    # Pass 2: cap swaps cleanly when a section has unusually many distinct colors
    allowed_swaps = max_swaps
    while allowed_swaps > 0 and (allowed_swaps * swap_gap) > 0.55 * (total_dur + allowed_swaps * swap_gap):
        allowed_swaps -= 1
    while len(buckets) - 1 > allowed_swaps and len(buckets) > 1:
        best_pair = None
        for i in range(len(buckets)):
            for j in range(i + 1, len(buckets)):
                cost = _hue_pair_cost(buckets[i]["color"], buckets[j]["color"])
                if best_pair is None or cost < best_pair[0]:
                    best_pair = (cost, i, j)
        assert best_pair is not None
        _merge_buckets(best_pair[1], best_pair[2])

    for b in buckets:
        b["tool"] = "fill"
        for s in b["strokes"]:
            s["pen_color"] = b["color"]
    return buckets


# ---------------------------------------------------------------------------
# Hand Trajectory Builder (Single Source of Truth for SVG, HTML, MP4)
# ---------------------------------------------------------------------------

def _ease_in_out(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _ease_out(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 2.4


def _ease_in(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u ** 2.2


def _eval_camera_box(camera_segments: list[dict[str, Any]], t: float) -> tuple[float, float, float, float]:
    last_idx = len(camera_segments) - 1
    for i, seg in enumerate(camera_segments):
        if t <= seg["t1"] or i == last_idx:
            span = max(1e-6, seg["t1"] - seg["t0"])
            u = max(0.0, min(1.0, (t - seg["t0"]) / span))
            p1x, p1y, p2x, p2y = seg["spline"]
            if not (p1x == 0.0 and p1y == 0.0 and p2x == 1.0 and p2y == 1.0):
                st = u
                for _ in range(8):
                    mt = 1.0 - st
                    x = 3.0 * mt * mt * st * p1x + 3.0 * mt * st * st * p2x + st * st * st
                    dx = 3.0 * mt * mt * p1x + 6.0 * mt * st * (p2x - p1x) + 3.0 * st * st * (1.0 - p2x)
                    if abs(dx) < 1e-6:
                        break
                    st = max(0.0, min(1.0, st - (x - u) / dx))
                mt = 1.0 - st
                a = 3.0 * mt * mt * st * p1y + 3.0 * mt * st * st * p2y + st * st * st
            else:
                a = u
            f, to = seg["from"], seg["to"]
            return (
                f[0] + (to[0] - f[0]) * a,
                f[1] + (to[1] - f[1]) * a,
                f[2] + (to[2] - f[2]) * a,
                f[3] + (to[3] - f[3]) * a,
            )
    return (0.0, 0.0, 1920.0, 1080.0)


def _offscreen_park(
    cam_box: tuple[float, float, float, float],
    out_w: float = 1920.0,
    out_h: float = 1080.0,
    target_xy: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return nib anchor cleanly past right / bottom-right edge of the active camera viewBox."""
    vx, vy, vw, vh = cam_box
    hs = max(0.22, _hand_screen_scale(out_w, out_h) * (vw / max(1.0, out_w)))
    if out_h > out_w:
        park_x = vx + vw + 170.0 * hs
        if target_xy is not None:
            tx, ty = target_xy
            diag_y = ty + max(0.0, park_x - tx) * 0.85
            park_y = max(vy + 0.12 * vh, min(vy + vh + 175.0 * hs, diag_y))
        else:
            park_y = vy + vh + 175.0 * hs
        return park_x, park_y
    return vx + vw + 155.0 * hs, vy + vh + 175.0 * hs


def build_hand_track(
    timeline: dict[str, Any],
    polylines: dict[str, tuple[list[float], list[float], list[float]]],
    sample_hz: int = 48,
) -> dict[str, Any]:
    """Build deterministic hand trajectory with off-screen pen swaps & smooth stroke tracking."""
    duration = float(timeline["duration"])
    cam_segs = timeline["camera_segments"]
    out_meta = timeline.get("output") or timeline.get("canvas") or {}
    out_w = float(out_meta.get("width", 1920.0))
    out_h = float(out_meta.get("height", 1080.0))
    canvas_meta = timeline.get("canvas") or {}
    fallback_cx = float(canvas_meta.get("width", out_w)) * 0.5
    fallback_cy = float(canvas_meta.get("height", out_h)) * 0.5
    hand_screen_scale = _hand_screen_scale(out_w, out_h)
    is_portrait = out_h > out_w
    base_rot = -42.0 if is_portrait else 0.0
    rot_lim = 6.0 if is_portrait else 9.0
    strokes = sorted(timeline["strokes"], key=lambda s: float(s["begin"]))

    # Build contiguous pen episodes from strokes (splitting whenever tool/color changes or gap >= 0.28s)
    episodes: list[dict[str, Any]] = []
    for s in strokes:
        tool = s.get("stage", "ink")
        col = s.get("pen_color") or (DEFAULT_INK_HEX if tool == "ink" else DEFAULT_FILL_HEX)
        sec_id = s.get("sec_id", "")
        sb, se = float(s["begin"]), float(s["end"])
        if (
            not episodes
            or episodes[-1]["tool"] != tool
            or episodes[-1]["color"] != col
            or episodes[-1]["sec_id"] != sec_id
            or (sb - episodes[-1]["t_end"]) >= 0.28
        ):
            episodes.append(
                {
                    "sec_id": sec_id,
                    "tool": tool,
                    "color": col,
                    "t_start": sb,
                    "t_end": se,
                    "strokes": [s],
                }
            )
        else:
            episodes[-1]["t_end"] = max(episodes[-1]["t_end"], se)
            episodes[-1]["strokes"].append(s)

    pens: list[dict[str, Any]] = []
    pen_idx_map: dict[tuple[str, str], int] = {}
    for ep in episodes:
        key = (ep["tool"], ep["color"])
        if key not in pen_idx_map:
            pen_idx_map[key] = len(pens)
            pens.append({"tool": ep["tool"], "color": ep["color"]})
        ep["pen_idx"] = pen_idx_map[key]

    # Attach non-overlapping enter/exit intervals around each episode
    for i, ep in enumerate(episodes):
        prev_end = episodes[i - 1]["t_end"] if i > 0 else 0.0
        next_start = episodes[i + 1]["t_start"] if i + 1 < len(episodes) else duration
        gap_before = max(0.0, ep["t_start"] - prev_end)
        gap_after = max(0.0, next_start - ep["t_end"])

        # Allocate clean enter & exit travel without overlapping adjacent episodes
        enter_dur = min(0.26, 0.42 * gap_before if i > 0 else min(0.30, 0.85 * ep["t_start"]))
        exit_dur = min(0.24, 0.40 * gap_after if i + 1 < len(episodes) else min(0.28, 0.85 * (duration - ep["t_end"])))

        ep["t_enter"] = max(0.0, ep["t_start"] - enter_dur)
        ep["t_exit"] = min(duration, ep["t_end"] + exit_dur)

        first_poly = polylines.get(ep["strokes"][0]["id"])
        last_poly = polylines.get(ep["strokes"][-1]["id"])
        ep["start_xy"] = eval_polyline_point(first_poly, 0.0) if first_poly else (fallback_cx, fallback_cy)
        ep["end_xy"] = eval_polyline_point(last_poly, 1.0) if last_poly else (fallback_cx, fallback_cy)

    def _raw_pose(t: float) -> tuple[int, int, float, float, float, float]:
        # Returns (vis, pen_idx, x, y, rot_bias, lift)
        cam_box = _eval_camera_box(cam_segs, t)
        for ep in episodes:
            if t < ep["t_enter"]:
                break
            if t <= ep["t_exit"]:
                pen_idx = ep["pen_idx"]
                if t < ep["t_start"]:
                    u = (t - ep["t_enter"]) / max(1e-5, ep["t_start"] - ep["t_enter"])
                    ox, oy = _offscreen_park(cam_box, out_w, out_h, target_xy=ep["start_xy"])
                    sx, sy = ep["start_xy"]
                    a = _ease_out(u)
                    # Gentle curved arc entry from right / bottom-right
                    arc_y = -28.0 * (cam_box[2] / max(1.0, out_w)) * math.sin(math.pi * u)
                    enter_rb = (-4.0 if is_portrait else 10.0) * (1.0 - a)
                    return 1, pen_idx, ox + (sx - ox) * a, oy + (sy - oy) * a + arc_y, enter_rb, 1.0 - a
                if t > ep["t_end"]:
                    u = (t - ep["t_end"]) / max(1e-5, ep["t_exit"] - ep["t_end"])
                    ox, oy = _offscreen_park(cam_box, out_w, out_h, target_xy=ep["end_xy"])
                    ex, ey = ep["end_xy"]
                    a = _ease_in(u)
                    arc_y = -22.0 * (cam_box[2] / max(1.0, out_w)) * math.sin(math.pi * u)
                    exit_rb = (-5.0 if is_portrait else 12.0) * a
                    return 1, pen_idx, ex + (ox - ex) * a, ey + (oy - ey) * a + arc_y, exit_rb, a

                # Active drawing inside episode
                ep_s = ep["strokes"]
                # Binary search stroke at time t
                lo, hi = 0, len(ep_s) - 1
                chosen = ep_s[0]
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    st = ep_s[mid]
                    if t < float(st["begin"]):
                        hi = mid - 1
                    elif t > float(st["end"]):
                        lo = mid + 1
                    else:
                        chosen = st
                        break
                else:
                    # Inside micro-gap between consecutive strokes in same episode
                    idx_a = max(0, min(len(ep_s) - 1, hi))
                    idx_b = max(0, min(len(ep_s) - 1, lo))
                    sa, sb = ep_s[idx_a], ep_s[idx_b]
                    pa = polylines.get(sa["id"])
                    pb = polylines.get(sb["id"])
                    xa, ya = eval_polyline_point(pa, 1.0) if pa else ep["start_xy"]
                    xb, yb = eval_polyline_point(pb, 0.0) if pb else ep["end_xy"]
                    gu = (t - float(sa["end"])) / max(1e-5, float(sb["begin"]) - float(sa["end"]))
                    ga = _ease_in_out(gu)
                    hop = math.hypot(xb - xa, yb - ya)
                    lift = min(0.75, hop / 140.0) * math.sin(math.pi * gu)
                    arc = -min(18.0, 0.16 * hop) * math.sin(math.pi * gu)
                    return 1, pen_idx, xa + (xb - xa) * ga, ya + (yb - ya) * ga + arc, 0.0, lift

                poly = polylines.get(chosen["id"])
                u = (t - float(chosen["begin"])) / max(1e-6, float(chosen["end"]) - float(chosen["begin"]))
                x, y = eval_polyline_point(poly, u) if poly else ep["start_xy"]
                return 1, pen_idx, x, y, 0.0, 0.0

        ox, oy = _offscreen_park(cam_box, out_w, out_h)
        idle_rb = -5.0 if is_portrait else 10.0
        return 0, 0, ox, oy, idle_rb, 1.0

    n_samples = int(math.ceil(duration * sample_hz)) + 1
    raw_rows = []
    for k in range(n_samples):
        tk = min(duration, k / float(sample_hz))
        vis, pen_idx, x, y, rb, lift = _raw_pose(tk)
        raw_rows.append([tk, vis, pen_idx, x, y, rb, lift])

    # Smooth micro-jitter during active strokes inside the same episode while keeping long strokes dead-locked
    smoothed = [list(r) for r in raw_rows]
    # Exponential lowpass only within contiguous active drawing windows (lift == 0) so nib doesn't jitter on tiny serifs
    for k in range(1, len(raw_rows)):
        vis_c, pen_c = raw_rows[k][1], raw_rows[k][2]
        vis_p, pen_p = raw_rows[k - 1][1], raw_rows[k - 1][2]
        if vis_c == 1 and vis_p == 1 and pen_c == pen_p and raw_rows[k][6] < 0.05 and raw_rows[k - 1][6] < 0.05:
            dist = math.hypot(raw_rows[k][3] - smoothed[k - 1][3], raw_rows[k][4] - smoothed[k - 1][4])
            # Fast catch-up on large sweeps, gentle smoothing on rapid micro-hops
            alpha = 0.86 if dist > 30.0 else (0.72 if dist > 10.0 else 0.58)
            smoothed[k][3] = smoothed[k - 1][3] + alpha * (raw_rows[k][3] - smoothed[k - 1][3])
            smoothed[k][4] = smoothed[k - 1][4] + alpha * (raw_rows[k][4] - smoothed[k - 1][4])

    # Compute smooth velocity-based wrist rotation (degrees)
    samples: list[list[Any]] = []
    prev_rot = base_rot
    for k, row in enumerate(smoothed):
        tk, vis, pen_idx, x, y, rb, lift = row
        if vis == 1 and 0 < k < len(smoothed) - 1 and smoothed[k - 1][1] == 1 and smoothed[k + 1][1] == 1:
            dt = max(1e-4, smoothed[k + 1][0] - smoothed[k - 1][0])
            vx = (smoothed[k + 1][3] - smoothed[k - 1][3]) / dt
            target_rot = base_rot + max(-rot_lim, min(rot_lim, vx * 0.012)) + rb
        else:
            target_rot = base_rot + rb
        rot = prev_rot + 0.35 * (target_rot - prev_rot)
        prev_rot = rot
        samples.append([
            round(tk, 4),
            int(vis),
            int(pen_idx),
            round(x, 1),
            round(y, 1),
            round(rot, 2),
            round(lift, 2),
        ])

    return {
        "sample_hz": sample_hz,
        "out_w": int(round(out_w)),
        "out_h": int(round(out_h)),
        "hand_screen_scale": hand_screen_scale,
        "base_rot": base_rot,
        "pens": pens,
        "episodes": [
            {
                "sec_id": ep["sec_id"],
                "tool": ep["tool"],
                "color": ep["color"],
                "pen_idx": ep["pen_idx"],
                "t_enter": round(ep["t_enter"], 4),
                "t_start": round(ep["t_start"], 4),
                "t_end": round(ep["t_end"], 4),
                "t_exit": round(ep["t_exit"], 4),
            }
            for ep in episodes
        ],
        "samples": samples,
    }


def eval_hand_at(
    hand_track: dict[str, Any] | None,
    cam_box: tuple[float, float, float, float],
    t: float,
) -> dict[str, Any]:
    """Evaluate hand visibility, tool, color, transform, and lift at time t."""
    vx, vy, vw, vh = cam_box
    out_w = float((hand_track or {}).get("out_w") or 1920.0)
    s_scr = float((hand_track or {}).get("hand_screen_scale") or 0.90)
    hand_scale = max(0.22, s_scr * (vw / max(1.0, out_w)))
    if not hand_track or not hand_track.get("samples"):
        return {
            "vis": False,
            "tool": "ink",
            "color": DEFAULT_INK_HEX,
            "x": vx + vw + 155.0 * hand_scale,
            "y": vy + vh + 175.0 * hand_scale,
            "scale": hand_scale,
            "rot": float((hand_track or {}).get("base_rot", 0.0)),
            "lift": 1.0,
        }

    samples = hand_track["samples"]
    pens = hand_track.get("pens") or [{"tool": "ink", "color": DEFAULT_INK_HEX}]
    hz = float(hand_track.get("sample_hz") or 48.0)

    if t <= samples[0][0]:
        s = samples[0]
        pen = pens[min(len(pens) - 1, int(s[2]))]
        return {
            "vis": bool(s[1]),
            "tool": pen["tool"],
            "color": pen["color"],
            "x": float(s[3]),
            "y": float(s[4]),
            "scale": hand_scale,
            "rot": float(s[5]),
            "lift": float(s[6]),
        }
    if t >= samples[-1][0]:
        s = samples[-1]
        pen = pens[min(len(pens) - 1, int(s[2]))]
        return {
            "vis": bool(s[1]),
            "tool": pen["tool"],
            "color": pen["color"],
            "x": float(s[3]),
            "y": float(s[4]),
            "scale": hand_scale,
            "rot": float(s[5]),
            "lift": float(s[6]),
        }

    idx = max(0, min(len(samples) - 2, int(t * hz)))
    while idx > 0 and samples[idx][0] > t:
        idx -= 1
    while idx < len(samples) - 2 and samples[idx + 1][0] < t:
        idx += 1

    s0 = samples[idx]
    s1 = samples[idx + 1]
    pen = pens[min(len(pens) - 1, int(s0[2]))]
    if s0[1] == 0 or s1[1] == 0 or s0[2] != s1[2]:
        pick = s0 if (t - s0[0]) <= (s1[0] - t) else s1
        pen = pens[min(len(pens) - 1, int(pick[2]))]
        return {
            "vis": bool(pick[1]),
            "tool": pen["tool"],
            "color": pen["color"],
            "x": float(pick[3]),
            "y": float(pick[4]),
            "scale": hand_scale,
            "rot": float(pick[5]),
            "lift": float(pick[6]),
        }

    span = max(1e-6, s1[0] - s0[0])
    u = max(0.0, min(1.0, (t - s0[0]) / span))
    return {
        "vis": True,
        "tool": pen["tool"],
        "color": pen["color"],
        "x": s0[3] + (s1[3] - s0[3]) * u,
        "y": s0[4] + (s1[4] - s0[4]) * u,
        "scale": hand_scale,
        "rot": s0[5] + (s1[5] - s0[5]) * u,
        "lift": s0[6] + (s1[6] - s0[6]) * u,
    }


# ---------------------------------------------------------------------------
# Photorealistic Option #3 Hand Rig (Origin 0,0 = Exact Pen/Marker Tip)
# ---------------------------------------------------------------------------

_HAND_OPT3_DIR = Path(__file__).resolve().parent / "assets" / "hand_opt3"
_OPT3_SVG_CACHE: dict[str, Any] | None = None
_OPT3_CV_CACHE: dict[str, Any] | None = None
_OPT3_TINT_PM_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}


def _load_opt3_svg_assets() -> dict[str, Any]:
    global _OPT3_SVG_CACHE
    if _OPT3_SVG_CACHE is not None:
        return _OPT3_SVG_CACHE
    meta = json.loads((_HAND_OPT3_DIR / "hand_meta.json").read_text(encoding="utf-8"))
    brush_ov = _HAND_OPT3_DIR / "brush_hand_overlay.png"
    brush_sh = _HAND_OPT3_DIR / "brush_shadow.png"
    has_brush = ("brush" in meta) and brush_ov.exists() and brush_sh.exists()
    _OPT3_SVG_CACHE = {
        "meta": meta,
        "ink_b64": base64.b64encode((_HAND_OPT3_DIR / "ink_hand.png").read_bytes()).decode("ascii"),
        "ink_shad_b64": base64.b64encode((_HAND_OPT3_DIR / "ink_shadow.png").read_bytes()).decode("ascii"),
        "mkr_b64": base64.b64encode((_HAND_OPT3_DIR / "marker_hand_overlay.png").read_bytes()).decode("ascii"),
        "mkr_shad_b64": base64.b64encode((_HAND_OPT3_DIR / "marker_shadow.png").read_bytes()).decode("ascii"),
        "has_brush": has_brush,
        "brush_b64": base64.b64encode(brush_ov.read_bytes()).decode("ascii") if has_brush else "",
        "brush_shad_b64": base64.b64encode(brush_sh.read_bytes()).decode("ascii") if has_brush else "",
    }
    return _OPT3_SVG_CACHE


def _load_opt3_cv_assets() -> dict[str, Any]:
    global _OPT3_CV_CACHE
    if _OPT3_CV_CACHE is not None:
        return _OPT3_CV_CACHE
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for composite_hand_rgba")
    meta = json.loads((_HAND_OPT3_DIR / "hand_meta.json").read_text(encoding="utf-8"))

    def _read_bgra(fn: str) -> np.ndarray:
        arr = cv2.imread(str(_HAND_OPT3_DIR / fn), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.shape[2] != 4:
            raise RuntimeError(f"Failed to load RGBA asset: {_HAND_OPT3_DIR / fn}")
        return arr

    ink_bgra = _read_bgra("ink_hand.png")
    ink_rgba = cv2.cvtColor(ink_bgra, cv2.COLOR_BGRA2RGBA)
    ink_a = ink_rgba[:, :, 3:4].astype(np.float32) / 255.0
    ink_pm = ink_rgba[:, :, :3].astype(np.float32) * ink_a

    ink_shad_a = _read_bgra("ink_shadow.png")[:, :, 3].astype(np.float32) / 255.0

    mkr_bgra = _read_bgra("marker_hand_overlay.png")
    mkr_rgba = cv2.cvtColor(mkr_bgra, cv2.COLOR_BGRA2RGBA)
    mkr_tint_u8 = cv2.imread(str(_HAND_OPT3_DIR / "marker_tint_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mkr_tint_u8 is None:
        raise RuntimeError("Failed to load marker_tint_mask.png")
    mkr_shad_a = _read_bgra("marker_shadow.png")[:, :, 3].astype(np.float32) / 255.0

    cache: dict[str, Any] = {
        "meta": meta,
        "ink_pm": ink_pm,
        "ink_a": ink_a[:, :, 0],
        "ink_shad_a": ink_shad_a,
        "mkr_overlay_rgb": mkr_rgba[:, :, :3].astype(np.float32),
        "mkr_overlay_a": mkr_rgba[:, :, 3:4].astype(np.float32) / 255.0,
        "mkr_tint_a": mkr_tint_u8.astype(np.float32)[:, :, None] / 255.0,
        "mkr_shad_a": mkr_shad_a,
        "has_brush": False,
    }

    if ("brush" in meta) and (_HAND_OPT3_DIR / "brush_hand_overlay.png").exists():
        br_bgra = _read_bgra("brush_hand_overlay.png")
        br_rgba = cv2.cvtColor(br_bgra, cv2.COLOR_BGRA2RGBA)
        br_tint_u8 = cv2.imread(str(_HAND_OPT3_DIR / "brush_tint_mask.png"), cv2.IMREAD_GRAYSCALE)
        if br_tint_u8 is not None:
            cache["has_brush"] = True
            cache["brush_overlay_rgb"] = br_rgba[:, :, :3].astype(np.float32)
            cache["brush_overlay_a"] = br_rgba[:, :, 3:4].astype(np.float32) / 255.0
            cache["brush_tint_a"] = br_tint_u8.astype(np.float32)[:, :, None] / 255.0
            cache["brush_shad_a"] = _read_bgra("brush_shadow.png")[:, :, 3].astype(np.float32) / 255.0

    _OPT3_CV_CACHE = cache
    return _OPT3_CV_CACHE


def _get_tinted_tool_pm(hex_color: str, tool_key: str = "marker") -> tuple[np.ndarray, np.ndarray]:
    """Return premultiplied RGB and straight Alpha (H,W) for tintable marker or brush in hex_color."""
    assets = _load_opt3_cv_assets()
    tk = "brush" if (tool_key == "brush" and assets.get("has_brush")) else "marker"
    key = (tk, hex_color.strip().lower())
    cached = _OPT3_TINT_PM_CACHE.get(key)
    if cached is not None:
        return cached
    r, g, b = _hex_to_rgb(key[1])
    prefix = "brush" if tk == "brush" else "mkr"
    bg_a = assets[f"{prefix}_tint_a"]
    fg_rgb = assets[f"{prefix}_overlay_rgb"]
    fg_a = assets[f"{prefix}_overlay_a"]
    base_rgb = np.array([[[float(r), float(g), float(b)]]], dtype=np.float32)
    # Porter-Duff SrcOver onto solid tinted base -> directly premultiplied RGB + combined alpha
    out_pm = fg_rgb * fg_a + base_rgb * (bg_a * (1.0 - fg_a))
    out_a = np.clip(fg_a[:, :, 0] + bg_a[:, :, 0] * (1.0 - fg_a[:, :, 0]), 0.0, 1.0)
    _OPT3_TINT_PM_CACHE[key] = (out_pm, out_a)
    return out_pm, out_a


def composite_hand_rgba(
    frame_rgba: np.ndarray,
    ev: dict[str, Any],
    cam_box: tuple[float, float, float, float],
    fill_tool: str | None = None,
) -> np.ndarray:
    """Composite Option #3 photorealistic hand + shadow onto 1080p RGBA frame matching SVG transforms."""
    if not ev.get("vis"):
        return frame_rgba
    assets = _load_opt3_cv_assets()
    meta = assets["meta"]
    h, w = frame_rgba.shape[:2]
    vx, vy, vw, vh = cam_box
    if vw <= 1e-6 or vh <= 1e-6:
        return frame_rgba

    sx_cam = w / vw
    sy_cam = h / vh
    tip_px = (float(ev["x"]) - vx) * sx_cam
    tip_py = (float(ev["y"]) - vy) * sy_cam
    s_px = float(ev["scale"]) * sx_cam
    rot_deg = float(ev.get("rot", 0.0))
    lift = float(ev.get("lift", 0.0))
    is_ink = ev.get("tool", "ink") == "ink"
    active_fill_tool = fill_tool or ev.get("fill_tool") or "marker"
    use_brush = (not is_ink) and (active_fill_tool == "brush") and bool(assets.get("has_brush")) and ("brush" in meta)

    spec = meta["ink"] if is_ink else (meta["brush"] if use_brush else meta["marker"])
    ox = float(spec["x"])
    oy = float(spec["y"])
    aw = int(spec["w"])
    ah = int(spec["h"])

    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)

    def _rig_to_screen(rx: float, ry: float) -> tuple[float, float]:
        dx = (rx * c - ry * s) * s_px
        dy = (rx * s + ry * c) * s_px
        return tip_px + dx, tip_py + dy

    # Compute screen ROI bounds from rotated asset corners (expanded slightly for lift shadow)
    corners = [
        _rig_to_screen(ox, oy),
        _rig_to_screen(ox + aw, oy),
        _rig_to_screen(ox + aw, oy + ah),
        _rig_to_screen(ox, oy + ah),
    ]
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    pad_sh = int(math.ceil(28.0 * s_px)) + 8
    x0 = max(0, int(math.floor(min(xs))) - pad_sh)
    y0 = max(0, int(math.floor(min(ys))) - pad_sh)
    x1 = min(w, int(math.ceil(max(xs))) + pad_sh)
    y1 = min(h, int(math.ceil(max(ys))) + pad_sh)
    if x1 <= x0 or y1 <= y0:
        return frame_rgba
    rw, rh = x1 - x0, y1 - y0

    out = frame_rgba
    roi_rgb = out[y0:y1, x0:x1, :3].astype(np.float32)

    # 1. Soft drop shadow (half-res asset, lifted offset in rig units)
    shad_a_src = assets["ink_shad_a"] if is_ink else (assets["brush_shad_a"] if use_brush else assets["mkr_shad_a"])
    sh_h, sh_w = shad_a_src.shape[:2]
    sh_sx = aw / float(sh_w)
    sh_sy = ah / float(sh_h)
    sh_lift_x = 14.0 * lift
    sh_lift_y = 18.0 * lift
    sh_op = max(0.45, 1.0 - 0.45 * lift)

    # Map pixel (u, v) in shadow asset -> rig (ox + u*sh_sx + sh_lift_x, oy + v*sh_sy + sh_lift_y) -> screen - (x0, y0)
    a00 = c * s_px * sh_sx
    a01 = -s * s_px * sh_sy
    a10 = s * s_px * sh_sx
    a11 = c * s_px * sh_sy
    rx_sh = ox + sh_lift_x
    ry_sh = oy + sh_lift_y
    m_sh = np.array(
        [
            [a00, a01, tip_px + (rx_sh * c - ry_sh * s) * s_px - x0],
            [a10, a11, tip_py + (rx_sh * s + ry_sh * c) * s_px - y0],
        ],
        dtype=np.float32,
    )
    warped_sh = cv2.warpAffine(
        shad_a_src, m_sh, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    roi_rgb *= 1.0 - (warped_sh * sh_op)[:, :, None]

    # 2. Crisp premultiplied foreground hand + pen/marker/brush
    if is_ink:
        fg_pm, fg_a = assets["ink_pm"], assets["ink_a"]
    else:
        fg_pm, fg_a = _get_tinted_tool_pm(ev.get("color", DEFAULT_FILL_HEX), "brush" if use_brush else "marker")

    m_fg = np.array(
        [
            [c * s_px, -s * s_px, tip_px + (ox * c - oy * s) * s_px - x0],
            [s * s_px, c * s_px, tip_py + (ox * s + oy * c) * s_px - y0],
        ],
        dtype=np.float32,
    )
    pm_a_src = np.dstack([fg_pm, fg_a])
    warped_fg = cv2.warpAffine(
        pm_a_src, m_fg, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0, 0.0)
    )
    wa = np.clip(warped_fg[:, :, 3:4], 0.0, 1.0)
    roi_rgb = roi_rgb * (1.0 - wa) + warped_fg[:, :, :3]
    out[y0:y1, x0:x1, :3] = np.clip(roi_rgb, 0.0, 255.0).astype(np.uint8)
    return out


def build_hand_rig_element(
    pen_color: str = DEFAULT_INK_HEX,
    template_mode: bool = False,
    fill_tool: str = "marker",
    include_both_fill_tools: bool = False,
) -> ET.Element:
    """Build photorealistic Option #3 right-hand + fineliner / tintable marker / watercolor brush SVG group."""
    c_val = "__HAND_COLOR__" if template_mode else pen_color
    assets = _load_opt3_svg_assets()
    meta = assets["meta"]
    ink_m = meta["ink"]
    mkr_m = meta["marker"]
    has_brush = bool(assets.get("has_brush")) and ("brush" in meta)
    use_brush_primary = (fill_tool == "brush") and has_brush

    outer = ET.Element(f"{{{SVG_NS}}}g")
    outer.set("id", "hand_rig")
    outer.set("pointer-events", "none")
    if template_mode:
        outer.set("display", "__HAND_DISP__")
        outer.set("transform", "__HAND_TRANSFORM__")
    else:
        outer.set("display", "none")

    pos_g = ET.SubElement(outer, f"{{{SVG_NS}}}g", {"id": "hand_pos"})
    scale_g = ET.SubElement(pos_g, f"{{{SVG_NS}}}g", {"id": "hand_scale"})
    rot_g = ET.SubElement(scale_g, f"{{{SVG_NS}}}g", {"id": "hand_rot"})

    shad_tf = "__HAND_SHADOW_TF__" if template_mode else "translate(0, 0)"
    shad_op = "__HAND_SHADOW_OP__" if template_mode else "1"

    def _append_tintable_group(
        gid: str,
        disp: str,
        spec: dict[str, Any],
        shad_b64: str,
        fg_b64: str,
    ) -> None:
        grp = ET.SubElement(rot_g, f"{{{SVG_NS}}}g", {"id": gid, "display": disp})
        ET.SubElement(
            grp,
            f"{{{SVG_NS}}}image",
            {
                "class": "hand-shadow-layer",
                "x": f"{spec['x']:.2f}",
                "y": f"{spec['y']:.2f}",
                "width": str(spec["w"]),
                "height": str(spec["h"]),
                "preserveAspectRatio": "none",
                "transform": shad_tf,
                "opacity": shad_op,
                "href": f"data:image/png;base64,{shad_b64}",
            },
        )
        ET.SubElement(
            grp,
            f"{{{SVG_NS}}}path",
            {
                "d": spec["tint_path_d"],
                "fill": c_val,
                "class": "hand-pen-color",
            },
        )
        ET.SubElement(
            grp,
            f"{{{SVG_NS}}}image",
            {
                "x": f"{spec['x']:.2f}",
                "y": f"{spec['y']:.2f}",
                "width": str(spec["w"]),
                "height": str(spec["h"]),
                "preserveAspectRatio": "none",
                "href": f"data:image/png;base64,{fg_b64}",
            },
        )

    # 3A. Dark-Graphite Fineliner Hand (Stage A - ink)
    ink_pen = ET.SubElement(
        rot_g,
        f"{{{SVG_NS}}}g",
        {
            "id": "hand_pen_ink",
            "display": "__HAND_INK_DISP__" if template_mode else "inline",
        },
    )
    ET.SubElement(
        ink_pen,
        f"{{{SVG_NS}}}image",
        {
            "class": "hand-shadow-layer",
            "x": f"{ink_m['x']:.2f}",
            "y": f"{ink_m['y']:.2f}",
            "width": str(ink_m["w"]),
            "height": str(ink_m["h"]),
            "preserveAspectRatio": "none",
            "transform": shad_tf,
            "opacity": shad_op,
            "href": f"data:image/png;base64,{assets['ink_shad_b64']}",
        },
    )
    ET.SubElement(
        ink_pen,
        f"{{{SVG_NS}}}image",
        {
            "x": f"{ink_m['x']:.2f}",
            "y": f"{ink_m['y']:.2f}",
            "width": str(ink_m["w"]),
            "height": str(ink_m["h"]),
            "preserveAspectRatio": "none",
            "href": f"data:image/png;base64,{assets['ink_b64']}",
        },
    )

    # 3B. Stage B Fill Hand (Marker and/or Watercolor Brush)
    fill_disp = "__HAND_FILL_DISP__" if template_mode else "none"
    if include_both_fill_tools and has_brush:
        _append_tintable_group("hand_pen_fill", fill_disp, mkr_m, assets["mkr_shad_b64"], assets["mkr_b64"])
        _append_tintable_group("hand_pen_brush", "none", meta["brush"], assets["brush_shad_b64"], assets["brush_b64"])
    elif use_brush_primary:
        _append_tintable_group("hand_pen_fill", fill_disp, meta["brush"], assets["brush_shad_b64"], assets["brush_b64"])
    else:
        _append_tintable_group("hand_pen_fill", fill_disp, mkr_m, assets["mkr_shad_b64"], assets["mkr_b64"])

    return outer


# ---------------------------------------------------------------------------
# SMIL Keyframe Attachment for Standalone <slug>_animated.svg
# ---------------------------------------------------------------------------

def attach_hand_smil(
    root: ET.Element,
    timeline: dict[str, Any],
    smil_hz: int = 12,
) -> None:
    """Attach #hand_rig with synchronized SMIL animations into standalone SVG."""
    hand_track = timeline.get("hand_track")
    if not hand_track or not hand_track.get("samples"):
        return

    # Remove stale hand_rig if re-running
    for child in list(root):
        if child.get("id") == "hand_rig":
            root.remove(child)

    fill_style_cfg = timeline.get("fill_style") or {}
    fill_tool = hand_track.get("fill_tool") or ("brush" if fill_style_cfg.get("style") == "watercolor" else "marker")
    rig = build_hand_rig_element(pen_color=DEFAULT_INK_HEX, template_mode=False, fill_tool=fill_tool)
    root.append(rig)

    duration = max(0.1, float(timeline["duration"]))
    cam_segs = timeline["camera_segments"]
    samples = hand_track["samples"]
    pens = hand_track.get("pens") or [{"tool": "ink", "color": DEFAULT_INK_HEX}]

    # Downsample to ~smil_hz while always preserving episode boundaries (enter/start/end/exit)
    key_ts: set[float] = {0.0, duration}
    step = 1.0 / max(4, smil_hz)
    t = 0.0
    while t < duration:
        key_ts.add(round(t, 4))
        t += step
    for ep in hand_track.get("episodes", []):
        for kname in ("t_enter", "t_start", "t_end", "t_exit"):
            kv = float(ep[kname])
            key_ts.add(round(max(0.0, min(duration, kv)), 4))
            if kv > 0.01:
                key_ts.add(round(max(0.0, kv - 0.005), 4))
            if kv + 0.01 < duration:
                key_ts.add(round(min(duration, kv + 0.005), 4))

    sorted_ts = sorted(key_ts)
    # Filter overly dense timestamps (< 1e-4s apart) to keep SMIL keyTimes strictly monotonic
    clean_ts: list[float] = [0.0]
    for ts in sorted_ts[1:]:
        if ts - clean_ts[-1] >= 0.001:
            clean_ts.append(ts)
    if clean_ts[-1] < duration - 1e-4:
        clean_ts.append(duration)
    else:
        clean_ts[-1] = duration

    kt_strs: list[str] = []
    pos_vals: list[str] = []
    scale_vals: list[str] = []
    rot_vals: list[str] = []
    disp_vals: list[str] = []
    ink_disp_vals: list[str] = []
    fill_disp_vals: list[str] = []
    col_vals: list[str] = []

    for ts in clean_ts:
        cam_box = _eval_camera_box(cam_segs, ts)
        ev = eval_hand_at(hand_track, cam_box, ts)
        kt = max(0.0, min(1.0, ts / duration))
        if kt_strs and kt <= float(kt_strs[-1]) + 1e-6:
            kt = min(1.0, float(kt_strs[-1]) + 1e-6)
        kt_strs.append(f"{kt:.6f}")
        pos_vals.append(f"{ev['x']:.1f} {ev['y']:.1f}")
        scale_vals.append(f"{ev['scale']:.3f}")
        rot_vals.append(f"{ev['rot']:.2f} 0 0")
        disp_vals.append("inline" if ev["vis"] else "none")
        ink_disp_vals.append("inline" if ev["tool"] == "ink" else "none")
        fill_disp_vals.append("inline" if ev["tool"] == "fill" else "none")
        col_vals.append(ev["color"])

    kt_strs[0] = "0.000000"
    kt_strs[-1] = "1.000000"
    kt_attr = ";".join(kt_strs)
    dur_attr = f"{duration:.4f}s"

    def _add_anim(parent: ET.Element, tag_name: str, attrs: dict[str, str]) -> None:
        el = ET.Element(f"{{{SVG_NS}}}{tag_name}", attrs)
        parent.append(el)

    _add_anim(
        rig,
        "animate",
        {
            "attributeName": "display",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "discrete",
            "values": ";".join(disp_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )

    pos_g = next(c for c in rig if c.get("id") == "hand_pos")
    scale_g = next(c for c in pos_g if c.get("id") == "hand_scale")
    rot_g = next(c for c in scale_g if c.get("id") == "hand_rot")

    _add_anim(
        pos_g,
        "animateTransform",
        {
            "attributeName": "transform",
            "type": "translate",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "linear",
            "values": ";".join(pos_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )
    _add_anim(
        scale_g,
        "animateTransform",
        {
            "attributeName": "transform",
            "type": "scale",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "linear",
            "values": ";".join(scale_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )
    _add_anim(
        rot_g,
        "animateTransform",
        {
            "attributeName": "transform",
            "type": "rotate",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "linear",
            "values": ";".join(rot_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )

    ink_g = next(c for c in rot_g if c.get("id") == "hand_pen_ink")
    fill_g = next(c for c in rot_g if c.get("id") == "hand_pen_fill")

    _add_anim(
        ink_g,
        "animate",
        {
            "attributeName": "display",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "discrete",
            "values": ";".join(ink_disp_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )
    _add_anim(
        fill_g,
        "animate",
        {
            "attributeName": "display",
            "begin": "0s",
            "dur": dur_attr,
            "calcMode": "discrete",
            "values": ";".join(fill_disp_vals),
            "keyTimes": kt_attr,
            "fill": "freeze",
        },
    )

    col_attr = ";".join(col_vals)
    for sub in rot_g.iter():
        if "hand-pen-color" in (sub.get("class") or ""):
            _add_anim(
                sub,
                "animate",
                {
                    "attributeName": "fill",
                    "begin": "0s",
                    "dur": dur_attr,
                    "calcMode": "discrete",
                    "values": col_attr,
                    "keyTimes": kt_attr,
                    "fill": "freeze",
                },
            )
