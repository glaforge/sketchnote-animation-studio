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

"""Build a deterministic animation timeline (timeline.json) and standalone SMIL animated SVG."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from hand_rig import (  # noqa: E402
    attach_hand_smil,
    build_hand_track,
    enrich_strokes_geometry_and_color,
    group_pen_runs,
)
from watercolor import (  # noqa: E402
    DEFAULT_FILL_STYLE,
    add_fill_style_args,
    apply_fill_style_to_svg,
    resolve_fill_config,
)

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

EASE_IN_OUT = [0.42, 0.0, 0.58, 1.0]
EASE_OUT_MID = [0.42, 0.0, 0.65, 1.0]
EASE_IN_MID = [0.35, 0.0, 0.58, 1.0]
LINEAR = [0.0, 0.0, 1.0, 1.0]
DEFAULT_VO_LEAD_IN_S = 0.50

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _sec_prefix(sec_id: str) -> str:
    m = re.match(r"^(sec_\d+)", sec_id.strip())
    return m.group(1) if m else sec_id.strip()


def _cubic_point(p0: complex, p1: complex, p2: complex, p3: complex, t: float) -> complex:
    mt = 1.0 - t
    return (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3


def _quad_point(p0: complex, p1: complex, p2: complex, t: float) -> complex:
    mt = 1.0 - t
    return (mt ** 2) * p0 + 2.0 * mt * t * p1 + (t ** 2) * p2


def estimate_svg_path_length(d: str) -> float:
    """Compute accurate polyline-subdivided length of an SVG path d string (M/L/H/V/C/S/Q/T/Z)."""
    if not d:
        return 0.0
    tokens = TOKEN_RE.findall(d)
    if not tokens:
        return 0.0

    idx = 0
    n = len(tokens)
    cmd = ""
    cur = 0j
    start = 0j
    last_ctrl: complex | None = None
    last_cmd = ""
    total = 0.0

    def is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < n:
        if is_cmd(tokens[idx]):
            cmd = tokens[idx]
            idx += 1
            if cmd in ("Z", "z"):
                total += abs(start - cur)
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
                if first:
                    start = pt
                    first = False
                else:
                    total += abs(pt - cur)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            while idx < n and not is_cmd(tokens[idx]):
                x, y = next_float(), next_float()
                pt = complex(x, y) if cmd == "L" else cur + complex(x, y)
                total += abs(pt - cur)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("H", "h"):
            while idx < n and not is_cmd(tokens[idx]):
                x = next_float()
                pt = complex(x, cur.imag) if cmd == "H" else complex(cur.real + x, cur.imag)
                total += abs(pt - cur)
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        elif cmd in ("V", "v"):
            while idx < n and not is_cmd(tokens[idx]):
                y = next_float()
                pt = complex(cur.real, y) if cmd == "V" else complex(cur.real, cur.imag + y)
                total += abs(pt - cur)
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
                prev = cur
                steps = 12
                for s in range(1, steps + 1):
                    pt = _cubic_point(cur, p1, p2, p3, s / steps)
                    total += abs(pt - prev)
                    prev = pt
                last_ctrl = p2
                cur = p3
                last_cmd = cmd
        elif cmd in ("S", "s"):
            while idx < n and not is_cmd(tokens[idx]):
                x2, y2 = next_float(), next_float()
                x3, y3 = next_float(), next_float()
                if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                    p1 = 2.0 * cur - last_ctrl
                else:
                    p1 = cur
                if cmd == "S":
                    p2, p3 = complex(x2, y2), complex(x3, y3)
                else:
                    p2, p3 = cur + complex(x2, y2), cur + complex(x3, y3)
                prev = cur
                steps = 12
                for s in range(1, steps + 1):
                    pt = _cubic_point(cur, p1, p2, p3, s / steps)
                    total += abs(pt - prev)
                    prev = pt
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
                prev = cur
                steps = 10
                for s in range(1, steps + 1):
                    pt = _quad_point(cur, p1, p2, s / steps)
                    total += abs(pt - prev)
                    prev = pt
                last_ctrl = p1
                cur = p2
                last_cmd = cmd
        elif cmd in ("T", "t"):
            while idx < n and not is_cmd(tokens[idx]):
                x2, y2 = next_float(), next_float()
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                    p1 = 2.0 * cur - last_ctrl
                else:
                    p1 = cur
                p2 = complex(x2, y2) if cmd == "T" else cur + complex(x2, y2)
                prev = cur
                steps = 10
                for s in range(1, steps + 1):
                    pt = _quad_point(cur, p1, p2, s / steps)
                    total += abs(pt - prev)
                    prev = pt
                last_ctrl = p1
                cur = p2
                last_cmd = cmd
        elif cmd in ("A", "a"):
            while idx < n and not is_cmd(tokens[idx]):
                _rx, _ry, _rot, _laf, _sf = (
                    next_float(),
                    next_float(),
                    next_float(),
                    next_float(),
                    next_float(),
                )
                x, y = next_float(), next_float()
                pt = complex(x, y) if cmd == "A" else cur + complex(x, y)
                total += abs(pt - cur) * 1.15
                cur = pt
                last_ctrl = None
                last_cmd = cmd
        else:
            break

    return total


def compute_overview_box(canvas_w: float, canvas_h: float, out_ar: float) -> list[float]:
    """Compute centered overview viewBox with aspect ratio out_ar enclosing the full artwork canvas."""
    canvas_ar = canvas_w / max(1.0, canvas_h)
    if abs(canvas_ar - out_ar) < 0.01:
        return [0.0, 0.0, float(canvas_w), float(canvas_h)]
    if canvas_ar > out_ar:
        # Landscape artwork inside portrait viewport: full width, padded top/bottom
        vw = float(canvas_w)
        vh = vw / out_ar
        vx = 0.0
        vy = 0.5 * (canvas_h - vh)
    else:
        # Portrait artwork inside landscape viewport: full height, padded left/right
        vh = float(canvas_h)
        vw = vh * out_ar
        vx = 0.5 * (canvas_w - vw)
        vy = 0.0
    return [round(vx, 2), round(vy, 2), round(vw, 2), round(vh, 2)]


def normalize_zoom_box(
    box: list[float] | tuple[float, ...],
    canvas_w: float = 1920.0,
    canvas_h: float = 1080.0,
    out_ar: float | None = None,
) -> list[float]:
    """Ensure a zoom_box with aspect ratio out_ar fits cleanly inside [0, 0, canvas_w, canvas_h] when compatible."""
    x, y, w, h = [float(v) for v in box[:4]]
    target_ar = out_ar if out_ar is not None else (canvas_w / canvas_h)
    w = max(64.0, min(canvas_w, w))
    h = max(36.0, min(canvas_h, h))
    if abs((w / h) - target_ar) > 0.01:
        cx = x + w * 0.5
        cy = y + h * 0.5
        if w / h > target_ar:
            h = w / target_ar
        else:
            w = h * target_ar
        if w > canvas_w:
            w = canvas_w
            h = w / target_ar
        if h > canvas_h:
            h = canvas_h
            w = h * target_ar
        x = cx - w * 0.5
        y = cy - h * 0.5
    x = max(0.0, min(canvas_w - w, x))
    y = max(0.0, min(canvas_h - h, y))
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]


def extract_cull_bbox(
    sec: dict[str, Any], pad: float = 80.0, canvas_w: float = 1920.0, canvas_h: float = 1080.0
) -> list[float]:
    """Compute a generous [x0, y0, x1, y1] bounding box in canvas coords for safe offscreen culling."""
    xs: list[float] = []
    ys: list[float] = []
    if "ink_bbox_1920" in sec and len(sec["ink_bbox_1920"]) == 4:
        bx, by, bw, bh = [float(v) for v in sec["ink_bbox_1920"]]
        xs.extend([bx, bx + bw])
        ys.extend([by, by + bh])
    if "polygon_1920" in sec and sec["polygon_1920"]:
        for pt in sec["polygon_1920"]:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
    if not xs or not ys:
        return [0.0, 0.0, float(canvas_w), float(canvas_h)]
    return [
        round(max(0.0, min(xs) - pad), 1),
        round(max(0.0, min(ys) - pad), 1),
        round(min(float(canvas_w), max(xs) + pad), 1),
        round(min(float(canvas_h), max(ys) + pad), 1),
    ]


def extract_zoom_box(
    sec: dict[str, Any],
    canvas_w: float = 1920.0,
    canvas_h: float = 1080.0,
    out_ar: float | None = None,
    overview_box: list[float] | None = None,
) -> list[float]:
    canvas_ar = canvas_w / max(1.0, canvas_h)
    target_ar = out_ar if out_ar is not None else canvas_ar
    same_ar = abs(canvas_ar - target_ar) < 0.01

    if same_ar:
        if "zoom_box" in sec and len(sec["zoom_box"]) == 4:
            return normalize_zoom_box(sec["zoom_box"], canvas_w, canvas_h, target_ar)
        if "crop_px" in sec and len(sec["crop_px"]) == 4:
            return normalize_zoom_box([float(v) * 0.5 for v in sec["crop_px"]], canvas_w, canvas_h, target_ar)
        if "ink_bbox_1920" in sec and len(sec["ink_bbox_1920"]) == 4:
            bx, by, bw, bh = [float(v) for v in sec["ink_bbox_1920"]]
            return normalize_zoom_box([bx - 40, by - 40, bw + 80, bh + 80], canvas_w, canvas_h, target_ar)
        return [0.0, 0.0, float(canvas_w), float(canvas_h)]

    # Retargeted aspect ratio (e.g., 16:9 artwork -> 9:16 vertical Shorts/TikTok):
    # frame tightly around the section's ink_bbox_1920 with target_ar.
    ov = overview_box or compute_overview_box(canvas_w, canvas_h, target_ar)
    if "ink_bbox_1920" in sec and len(sec["ink_bbox_1920"]) == 4:
        bx, by, bw, bh = [float(v) for v in sec["ink_bbox_1920"]]
    elif "zoom_box" in sec and len(sec["zoom_box"]) == 4:
        bx, by, bw, bh = [float(v) for v in sec["zoom_box"]]
    else:
        return list(ov)

    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    pw = bw * 1.14
    ph = bh * 1.14
    min_w = min(ov[2], 780.0 if target_ar < 1.0 else (620.0 if target_ar <= 1.15 else 640.0))
    vw = min(ov[2], max(pw, ph * target_ar, min_w))
    vh = vw / target_ar
    if vh > ov[3]:
        vh = ov[3]
        vw = vh * target_ar

    if vw <= canvas_w:
        vx = max(0.0, min(canvas_w - vw, cx - 0.5 * vw))
    else:
        vx = ov[0]

    if vh <= canvas_h:
        vy = max(0.0, min(canvas_h - vh, cy - 0.5 * vh))
    else:
        # Center vertically on the active section ink so it sits squarely inside the vertical safe zone.
        vy = cy - 0.5 * vh
        vy = max(ov[1], min(ov[1] + ov[3] - vh, vy))
        # Clamp only if it would push the section ink out of frame; otherwise keep centered on cy.
        vy = min(vy, by - 20.0)
        vy = max(vy, (by + bh + 20.0) - vh)

    return [round(vx, 2), round(vy, 2), round(vw, 2), round(vh, 2)]


def compute_mid_arc_box(
    box_a: list[float],
    box_b: list[float],
    canvas_w: float = 1920.0,
    canvas_h: float = 1080.0,
    out_ar: float | None = None,
    overview_box: list[float] | None = None,
) -> list[float]:
    """Compute a smooth pull-back camera frame with aspect out_ar bridging section A and section B."""
    target_ar = out_ar if out_ar is not None else (canvas_w / max(1.0, canvas_h))
    ov = overview_box or compute_overview_box(canvas_w, canvas_h, target_ar)
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ux0 = min(ax, bx)
    uy0 = min(ay, by)
    ux1 = max(ax + aw, bx + bw)
    uy1 = max(ay + ah, by + bh)
    uw = ux1 - ux0
    uh = uy1 - uy0
    cx = 0.5 * (ux0 + ux1)
    cy = 0.5 * (uy0 + uy1)

    target_w = max(uw * 1.06, uh * target_ar * 1.06, max(aw, bw) * 1.28)
    target_w = min(ov[2], target_w)
    target_h = target_w / target_ar
    if target_h > ov[3]:
        target_h = ov[3]
        target_w = target_h * target_ar

    if target_w <= canvas_w:
        mx = max(0.0, min(canvas_w - target_w, cx - 0.5 * target_w))
    else:
        mx = ov[0]
    if target_h <= canvas_h:
        my = max(0.0, min(canvas_h - target_h, cy - 0.5 * target_h))
    else:
        my = max(ov[1], min(ov[1] + ov[3] - target_h, cy - 0.5 * target_h))
    return [round(mx, 2), round(my, 2), round(target_w, 2), round(target_h, 2)]


def map_duration_range(val: float, min_v: float, max_v: float, out_min: float, out_max: float) -> float:
    if max_v <= min_v + 1e-6:
        return 0.5 * (out_min + out_max)
    alpha = max(0.0, min(1.0, (val - min_v) / (max_v - min_v)))
    return out_min + alpha * (out_max - out_min)


def allocate_stroke_timings(
    strokes: list[dict[str, Any]],
    t_start: float,
    total_dur: float,
    min_weight: float = 1.5,
) -> float:
    """Assign deterministic begin/dur/end to ordered strokes inside [t_start, t_start + total_dur]."""
    if not strokes or total_dur <= 0.0:
        return t_start
    weights = [max(float(s["data_len"]), min_weight) for s in strokes]
    w_sum = sum(weights)
    min_dur = min(0.0005, (0.45 * total_dur) / max(1, len(strokes)))
    raw_durs = [max(min_dur, total_dur * (w / w_sum)) for w in weights]
    raw_sum = sum(raw_durs)
    if raw_sum > total_dur + 1e-6:
        scale = total_dur / raw_sum
        raw_durs = [d * scale for d in raw_durs]

    cursor = t_start
    target_end = t_start + total_dur
    last_idx = len(strokes) - 1
    for i, (s, d) in enumerate(zip(strokes, raw_durs)):
        if i == last_idx:
            dur = max(1e-4, target_end - cursor)
        else:
            dur = max(1e-4, min(d, target_end - cursor))
        s["begin"] = round(cursor, 4)
        s["dur"] = round(dur, 4)
        s["end"] = round(min(target_end, cursor + dur), 4)
        cursor = min(target_end, cursor + dur)
    return round(target_end, 4)


def collect_reveal_strokes(
    root: ET.Element,
    sections: list[dict[str, Any]],
    manifest_data: dict[str, Any] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Collect reveal-ink and reveal-fill paths from SVG masks and map them to sections."""
    sec_by_id = {s["id"]: s for s in sections}
    sec_by_prefix = {_sec_prefix(s["id"]): s for s in sections}
    sec_by_order = {f"sec_{int(s['order']):02d}": s for s in sections}

    def resolve_sec_id(raw_sec: str, mask_id: str) -> str:
        for candidate in (raw_sec, mask_id):
            if not candidate:
                continue
            cleaned = candidate
            if cleaned.startswith("mask_"):
                cleaned = cleaned[len("mask_") :]
            for suffix in ("_ink", "_fill", "_fills"):
                if cleaned.endswith(suffix):
                    cleaned = cleaned[: -len(suffix)]
            if cleaned in sec_by_id:
                return cleaned
            pref = _sec_prefix(cleaned)
            if pref in sec_by_prefix:
                return sec_by_prefix[pref]["id"]
            if pref in sec_by_order:
                return sec_by_order[pref]["id"]
        return sections[0]["id"] if sections else "sec_01"

    manifest_lens: dict[str, float] = {}
    if manifest_data:
        for sec_entry in manifest_data.get("sections", []):
            for key in ("ink_strokes", "fill_strokes", "strokes"):
                for item in sec_entry.get(key, []):
                    sid = item.get("id") or item.get("stroke_id")
                    slen = item.get("len") or item.get("data_len") or item.get("length")
                    if sid and slen:
                        manifest_lens[str(sid)] = float(slen)

    ink_by_sec: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in sections}
    fill_by_sec: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in sections}

    stroke_counter = 0
    for elem in root.iter():
        if _local_tag(elem.tag) != "mask":
            continue
        mask_id = elem.get("id", "")
        is_fill_mask = "fill" in mask_id.lower()
        is_ink_mask = "ink" in mask_id.lower()
        if not (is_fill_mask or is_ink_mask):
            continue

        for child in elem.iter():
            if _local_tag(child.tag) != "path":
                continue
            cls = child.get("class", "")
            if "reveal-fill" in cls or (is_fill_mask and "reveal-ink" not in cls):
                stage = "fill"
            else:
                stage = "ink"

            raw_sec = child.get("data-sec", "")
            sec_id = resolve_sec_id(raw_sec, mask_id)
            sub_id = child.get("data-sub", "")

            stroke_counter += 1
            path_id = child.get("id")
            if not path_id:
                path_id = f"{sec_id}_{stage}_{stroke_counter:05d}"
                child.set("id", path_id)

            d_attr = child.get("d", "")
            geom_len = estimate_svg_path_length(d_attr)
            data_len_str = child.get("data-len")
            if data_len_str is not None:
                try:
                    data_len = float(data_len_str)
                except ValueError:
                    data_len = 0.0
            else:
                data_len = manifest_lens.get(path_id, 0.0)

            # Pad by a tiny safety margin over max(data_len, geom_len) so round caps never show
            # a trailing stub at offset == L before stroke begin, while staying >99% true to L.
            base_len = max(data_len, geom_len, 1.0)
            dash_len = round(base_len + 0.75, 2)

            entry = {
                "id": path_id,
                "sec_id": sec_id,
                "sub_id": sub_id,
                "stage": stage,
                "len": dash_len,
                "data_len": round(base_len, 2),
                "element": child,
            }
            if stage == "ink":
                ink_by_sec.setdefault(sec_id, []).append(entry)
            else:
                fill_by_sec.setdefault(sec_id, []).append(entry)

    return ink_by_sec, fill_by_sec


def _find_by_id(root: ET.Element, target_id: str) -> ET.Element | None:
    for elem in root.iter():
        if elem.get("id") == target_id:
            return elem
    return None


def _encode_image_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        ext = image_path.suffix.lower()
        mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".svg": "image/svg+xml",
        }.get(ext, "image/png")
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def apply_background_overrides(
    root: ET.Element,
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    orig_paper_hex: str | None = None,
    bg_box: tuple[float, float, float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Apply custom background color, background image, and multiply blend mode cleanly inside SVG."""
    bg_layer = _find_by_id(root, "bg_layer")
    paper_bg = _find_by_id(root, "paper_bg")

    bx, by, bw, bh = [float(v) for v in bg_box] if (bg_box and len(bg_box) == 4) else (0.0, 0.0, 1920.0, 1080.0)
    bx_s, by_s, bw_s, bh_s = f"{bx:g}", f"{by:g}", f"{bw:g}", f"{bh:g}"

    if paper_bg is None:
        # Fallback for SVGs without explicit id="paper_bg"
        for child in list(root):
            if _local_tag(child.tag) == "rect":
                paper_bg = child
                paper_bg.set("id", "paper_bg")
                break
        if paper_bg is None:
            paper_bg = ET.Element(f"{{{SVG_NS}}}rect")
            paper_bg.set("id", "paper_bg")
            paper_bg.set("fill", "#ffffff")
            insert_idx = 1 if len(root) > 0 and _local_tag(root[0].tag) == "defs" else 0
            root.insert(insert_idx, paper_bg)

    if bg_box is not None:
        paper_bg.set("x", bx_s)
        paper_bg.set("y", by_s)
        paper_bg.set("width", bw_s)
        paper_bg.set("height", bh_s)
    else:
        if not paper_bg.get("width"):
            paper_bg.set("width", "1920")
        if not paper_bg.get("height"):
            paper_bg.set("height", "1080")

    if bg_layer is None:
        bg_layer = ET.Element(f"{{{SVG_NS}}}g")
        bg_layer.set("id", "bg_layer")
        # Move paper_bg into bg_layer at its original position
        root_children = list(root)
        if paper_bg in root_children:
            idx = root_children.index(paper_bg)
            root.remove(paper_bg)
            root.insert(idx, bg_layer)
        else:
            insert_idx = 1 if len(root) > 0 and _local_tag(root[0].tag) == "defs" else 0
            root.insert(insert_idx, bg_layer)
        bg_layer.append(paper_bg)

    # Also resize any secondary paper_tone overlay rect inside bg_layer when bg_box expands past artwork canvas
    if bg_box is not None:
        for ch in list(bg_layer):
            if _local_tag(ch.tag) == "rect" and ch is not paper_bg:
                ch.set("x", bx_s)
                ch.set("y", by_s)
                ch.set("width", bw_s)
                ch.set("height", bh_s)

    resolved_bg = paper_bg.get("fill", "#ffffff")
    if bg_color is not None:
        val = bg_color.strip()
        if val.lower() == "auto":
            resolved_bg = orig_paper_hex or resolved_bg or "#ffffff"
            paper_bg.set("fill", resolved_bg)
            paper_bg.set("fill-opacity", "1")
        elif val.lower() == "transparent":
            resolved_bg = "transparent"
            paper_bg.set("fill", "none")
            paper_bg.set("fill-opacity", "0")
        else:
            resolved_bg = val
            paper_bg.set("fill", resolved_bg)
            paper_bg.set("fill-opacity", "1")

    existing_img = _find_by_id(bg_layer, "bg_image")
    has_bg_image = existing_img is not None and bool(existing_img.get("href") or existing_img.get(f"{{{XLINK_NS}}}href"))
    if bg_image is not None:
        data_uri = _encode_image_data_uri(bg_image)
        if existing_img is None:
            existing_img = ET.SubElement(bg_layer, f"{{{SVG_NS}}}image")
            existing_img.set("id", "bg_image")
        existing_img.set("href", data_uri)
        existing_img.set("x", bx_s)
        existing_img.set("y", by_s)
        existing_img.set("width", bw_s)
        existing_img.set("height", bh_s)
        existing_img.set("preserveAspectRatio", "xMidYMid slice")
        has_bg_image = True
    elif existing_img is not None and bg_box is not None:
        existing_img.set("x", bx_s)
        existing_img.set("y", by_s)
        existing_img.set("width", bw_s)
        existing_img.set("height", bh_s)

    art_root = _find_by_id(root, "art_root")
    if art_root is None:
        # Wrap all top-level section <g> elements inside <g id="art_root">
        art_root = ET.Element(f"{{{SVG_NS}}}g")
        art_root.set("id", "art_root")
        to_move = [
            c
            for c in list(root)
            if _local_tag(c.tag) == "g" and c.get("id") not in ("bg_layer", "art_root")
        ]
        if to_move:
            first_idx = list(root).index(to_move[0])
            for c in to_move:
                root.remove(c)
                art_root.append(c)
            root.insert(first_idx, art_root)
        else:
            root.append(art_root)

    if bg_multiply:
        style = art_root.get("style", "")
        if "mix-blend-mode" not in style:
            sep = ";" if style and not style.strip().endswith(";") else ""
            art_root.set("style", f"{style}{sep}mix-blend-mode:multiply")
    else:
        style = art_root.get("style", "")
        if "mix-blend-mode" in style:
            parts = [p for p in style.split(";") if p.strip() and "mix-blend-mode" not in p]
            if parts:
                art_root.set("style", ";".join(parts))
            elif "style" in art_root.attrib:
                del art_root.attrib["style"]

    return {
        "bg_color": resolved_bg,
        "orig_paper_hex": orig_paper_hex or "#ffffff",
        "has_bg_image": has_bg_image,
        "bg_multiply": bool(bg_multiply or ("mix-blend-mode" in (art_root.get("style") or ""))),
    }


def build_timeline(
    svg_path: Path,
    structure_plan_path: Path,
    manifest_path: Path | None = None,
    fps: int = 24,
    overview_start_dur: float = 0.40,
    zoom_in_dur: float = 0.90,
    ink_min_dur: float = 2.50,
    ink_max_dur: float = 5.50,
    stage_gap_dur: float = 0.56,
    fill_min_dur: float = 1.60,
    fill_max_dur: float = 2.90,
    settle_dur: float = 0.34,
    transition_dur: float = 1.10,
    zoom_out_dur: float = 1.20,
    hero_hold_dur: float = 2.00,
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    with_hand: bool = True,
    fill_cfg: dict[str, Any] | None = None,
    aspect_ratio: str = "auto",
    vo_sections_path: Path | None = None,
    vo_lead_in_s: float = DEFAULT_VO_LEAD_IN_S,
) -> tuple[ET.ElementTree, dict[str, Any]]:
    """Build deterministic timeline.json dict and mutated XML ElementTree with SMIL animations."""
    plan = json.loads(structure_plan_path.read_text(encoding="utf-8"))
    raw_sections = sorted(plan.get("sections", []), key=lambda s: int(s.get("order", 0)))
    if not raw_sections:
        raise ValueError(f"No sections found in {structure_plan_path}")

    vo_data: dict[str, Any] | None = None
    vo_by_id: dict[str, dict[str, Any]] = {}
    if vo_sections_path is not None and vo_sections_path.exists():
        vo_data = json.loads(vo_sections_path.read_text(encoding="utf-8"))
        for vsec in vo_data.get("sections", []):
            vo_by_id[str(vsec["id"])] = vsec
        # Snappier studio pacing when voiceover drives the animation clock
        overview_start_dur = min(overview_start_dur, 0.20)
        zoom_in_dur = min(zoom_in_dur, 0.65)
        stage_gap_dur = min(stage_gap_dur, 0.38)
        settle_dur = min(settle_dur, 0.22)
        transition_dur = min(transition_dur, 0.72)
        zoom_out_dur = min(zoom_out_dur, 0.95)
        hero_hold_dur = min(hero_hold_dur, 1.60)

    manifest_data = None
    if manifest_path and manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_paper_hex = (
        (manifest_data or {}).get("orig_paper_hex")
        or (manifest_data or {}).get("paper_hex")
        or "#ffffff"
    )

    tree = ET.parse(svg_path)
    root = tree.getroot()
    if not root.get("id"):
        root.set("id", "sketchnote-svg")

    plan_canvas = plan.get("canvas") or (manifest_data or {}).get("canvas")
    if isinstance(plan_canvas, (list, tuple)) and len(plan_canvas) == 2:
        canvas_w, canvas_h = int(plan_canvas[0]), int(plan_canvas[1])
    else:
        vb_parts = (root.get("viewBox") or "").replace(",", " ").split()
        if len(vb_parts) == 4:
            canvas_w, canvas_h = int(round(float(vb_parts[2]))), int(round(float(vb_parts[3])))
        else:
            canvas_w, canvas_h = 1920, 1080

    if aspect_ratio == "auto":
        canvas_ar = canvas_w / max(1.0, float(canvas_h))
        if 0.85 <= canvas_ar <= 1.15:
            resolved_aspect = "1:1"
        elif canvas_h > canvas_w:
            resolved_aspect = "9:16"
        else:
            resolved_aspect = "16:9"
    else:
        resolved_aspect = aspect_ratio
    if resolved_aspect == "1:1":
        out_w, out_h = (1080, 1080)
    elif resolved_aspect == "9:16":
        out_w, out_h = (1080, 1920)
    else:
        out_w, out_h = (1920, 1080)
    out_ar = out_w / float(out_h)
    overview_box = compute_overview_box(float(canvas_w), float(canvas_h), out_ar)

    resolved_fill = fill_cfg or resolve_fill_config()
    apply_fill_style_to_svg(root, resolved_fill, canvas_size=(canvas_w, canvas_h))

    sections_meta: list[dict[str, Any]] = []
    for idx, sec in enumerate(raw_sections, start=1):
        sec_id = sec.get("id") or f"sec_{idx:02d}"
        sub_items_map = {}
        for sub in sec.get("sub_items", []):
            sid = sub.get("id", "")
            if sid:
                sub_items_map[sid] = {
                    "order": sub.get("order"),
                    "id": sid,
                    "kind": sub.get("kind", ""),
                    "label": sub.get("label", ""),
                    "bbox_1920": sub.get("bbox_1920"),
                }
        sections_meta.append(
            {
                "order": int(sec.get("order", idx)),
                "id": sec_id,
                "title": sec.get("title", sec_id),
                "zoom_box": extract_zoom_box(sec, float(canvas_w), float(canvas_h), out_ar, overview_box),
                "ink_bbox_1920": sec.get("ink_bbox_1920"),
                "cull_bbox": extract_cull_bbox(sec, canvas_w=float(canvas_w), canvas_h=float(canvas_h)),
                "sub_items": list(sub_items_map.values()),
            }
        )

    ink_by_sec, fill_by_sec = collect_reveal_strokes(root, sections_meta, manifest_data)
    polylines = enrich_strokes_geometry_and_color(root, ink_by_sec, fill_by_sec)

    ink_totals = [sum(s["data_len"] for s in ink_by_sec.get(sec["id"], [])) for sec in sections_meta]
    fill_totals = [sum(s["data_len"] for s in fill_by_sec.get(sec["id"], [])) for sec in sections_meta]
    non_zero_fills = [v for v in fill_totals if v > 0.0]

    min_ink = min(ink_totals) if ink_totals else 0.0
    max_ink = max(ink_totals) if ink_totals else 0.0
    min_fill = min(non_zero_fills) if non_zero_fills else 0.0
    max_fill = max(non_zero_fills) if non_zero_fills else 0.0

    camera_segments: list[dict[str, Any]] = []
    all_strokes: list[dict[str, Any]] = []
    section_timings: list[dict[str, Any]] = []
    vo_placements: list[dict[str, Any]] = []
    prev_vo_end = 0.0

    t = 0.0

    # 1. Blank paper overview hold
    camera_segments.append(
        {
            "t0": round(t, 4),
            "t1": round(t + overview_start_dur, 4),
            "from": overview_box,
            "to": overview_box,
            "spline": LINEAR,
            "phase": "overview_hold",
            "section_id": None,
        }
    )
    t += overview_start_dur

    num_secs = len(sections_meta)
    for i, sec in enumerate(sections_meta):
        sec_id = sec["id"]
        zbox = sec["zoom_box"]
        ink_strokes = ink_by_sec.get(sec_id, [])
        fill_strokes = fill_by_sec.get(sec_id, [])

        # Camera entry into Section k
        t_zoom_in = round(t, 4)
        if i == 0:
            camera_segments.append(
                {
                    "t0": round(t, 4),
                    "t1": round(t + zoom_in_dur, 4),
                    "from": overview_box,
                    "to": zbox,
                    "spline": EASE_IN_OUT,
                    "phase": "zoom_in",
                    "section_id": sec_id,
                }
            )
            t += zoom_in_dur
        else:
            prev_box = sections_meta[i - 1]["zoom_box"]
            mid_box = compute_mid_arc_box(
                prev_box, zbox, float(canvas_w), float(canvas_h), out_ar, overview_box
            )
            half_trans = 0.5 * transition_dur
            camera_segments.append(
                {
                    "t0": round(t, 4),
                    "t1": round(t + half_trans, 4),
                    "from": prev_box,
                    "to": mid_box,
                    "spline": EASE_OUT_MID,
                    "phase": "transition_out",
                    "section_id": sec_id,
                }
            )
            t += half_trans
            camera_segments.append(
                {
                    "t0": round(t, 4),
                    "t1": round(t + half_trans, 4),
                    "from": mid_box,
                    "to": zbox,
                    "spline": EASE_IN_MID,
                    "phase": "transition_in",
                    "section_id": sec_id,
                }
            )
            t += half_trans

        # Voice-driven section pacing (if vo_sections_path supplied)
        vsec = vo_by_id.get(sec_id) if vo_data is not None else None
        vo_dur = float(vsec.get("duration_s", 0.0)) if vsec else 0.0
        t_vo_start: float | None = None
        t_vo_end: float | None = None
        if vo_dur > 0.0:
            if i == 0:
                # Guarantee >= 0.50s of non-voice lead-in at video start (Lyria music starts at t=0.0)
                t_vo_start = round(max(max(0.0, float(vo_lead_in_s)), t_zoom_in + 0.12), 4)
            else:
                # Start speaking just as camera lands on the next card (no overlap with previous clip)
                t_vo_start = round(max(prev_vo_end + 0.24, t - 0.10), 4)
            t_vo_end = round(t_vo_start + vo_dur, 4)

        # Stage A: Draw ink strokes (with pen color tagging)
        t_ink_start = round(t, 4)
        sec_ink_len = sum(s["data_len"] for s in ink_strokes)
        sec_fill_len = sum(s["data_len"] for s in fill_strokes)

        # Compute voice-driven target durations vs default stroke-length durations
        swap_gap = 0.24 if vo_data is not None else 0.34
        if vo_dur > 0.0 and t_vo_end is not None:
            # Target drawing finish ~0.12s before narration for this section ends
            avail_draw = max(0.95, (t_vo_end - t_ink_start) - 0.12)
            if ink_strokes and fill_strokes:
                # Estimate swap overhead before splitting ink vs fill budget
                est_swaps = 2
                usable = max(1.10, avail_draw - stage_gap_dur - est_swaps * swap_gap)
                ink_frac = 0.64
                target_ink_dur = round(max(0.80, min(9.5, usable * ink_frac)), 4)
                target_base_fill_dur = round(max(0.55, min(5.5, usable * (1.0 - ink_frac))), 4)
            elif ink_strokes:
                target_ink_dur = round(max(0.80, min(9.5, avail_draw)), 4)
                target_base_fill_dur = 0.0
            else:
                target_ink_dur = 0.0
                target_base_fill_dur = round(max(0.60, min(5.5, avail_draw)), 4)
        else:
            target_ink_dur = (
                round(map_duration_range(sec_ink_len, min_ink, max_ink, ink_min_dur, ink_max_dur), 4)
                if ink_strokes
                else 0.0
            )
            target_base_fill_dur = (
                round(map_duration_range(sec_fill_len, min_fill, max_fill, fill_min_dur, fill_max_dur), 4)
                if fill_strokes
                else 0.0
            )

        if ink_strokes:
            ink_dur = target_ink_dur
            group_pen_runs(ink_strokes, "ink", ink_dur)
            allocate_stroke_timings(ink_strokes, t_ink_start, ink_dur)
            t += ink_dur
        else:
            ink_dur = 0.0
        t_ink_end = round(t, 4)

        # Off-screen pen swap gap between Stage A (Fineliner) and Stage B (Color Marker)
        if ink_strokes and fill_strokes:
            t += stage_gap_dur

        # Stage B: Color-matched marker sweeps (with off-screen swaps on distinct hue shifts)
        t_fill_start = round(t, 4)
        if fill_strokes:
            base_fill_dur = target_base_fill_dur
            pen_runs = group_pen_runs(fill_strokes, "fill", base_fill_dur, max_swaps=5, swap_gap=swap_gap)
            fill_strokes = [s for run in pen_runs for s in run["strokes"]]
            fill_by_sec[sec_id] = fill_strokes
            n_swaps = max(0, len(pen_runs) - 1)
            # In voice-driven mode, keep fill_dur snugly aligned to narration end
            if vo_dur > 0.0 and t_vo_end is not None:
                rem_for_fill = (t_vo_end - t_fill_start) - 0.12 - n_swaps * swap_gap
                if rem_for_fill > 0.45:
                    base_fill_dur = round(max(0.45, min(6.0, rem_for_fill)), 4)
            fill_dur = round(base_fill_dur + n_swaps * swap_gap, 4)
            min_run_dur = min(0.16, base_fill_dur / max(1, len(pen_runs)))
            tot_run_w = max(1.0, sum(r["weight"] for r in pen_runs))
            raw_run_durs = [max(min_run_dur, base_fill_dur * (r["weight"] / tot_run_w)) for r in pen_runs]
            raw_run_sum = sum(raw_run_durs)
            if raw_run_sum > base_fill_dur + 1e-6:
                scale = base_fill_dur / raw_run_sum
                raw_run_durs = [d * scale for d in raw_run_durs]
            run_cursor = t_fill_start
            for r_idx, (run, run_dur) in enumerate(zip(pen_runs, raw_run_durs)):
                if r_idx == len(pen_runs) - 1:
                    run_dur = max(0.05, (t_fill_start + fill_dur) - run_cursor)
                allocate_stroke_timings(run["strokes"], run_cursor, run_dur)
                run_cursor += run_dur
                if r_idx < len(pen_runs) - 1:
                    run_cursor += swap_gap
            t += fill_dur
        else:
            fill_dur = 0.0
        t_fill_end = round(t, 4)

        # Settle hold on Section k (in voice-driven mode, wait until narration for Section k finishes)
        if vo_dur > 0.0 and t_vo_end is not None:
            sec_settle = max(settle_dur, (t_vo_end - t) + 0.12)
            t += sec_settle
            prev_vo_end = t_vo_end
            vo_placements.append(
                {
                    "id": sec_id,
                    "t_vo_start": t_vo_start,
                    "t_vo_end": t_vo_end,
                    "duration_s": round(vo_dur, 4),
                    "accent_color": (vsec or {}).get("accent_color", "#FFE566"),
                }
            )
        else:
            t += settle_dur
        t_sec_end = round(t, 4)

        # Camera hold covering Stage A + gap + Stage B + settle
        camera_segments.append(
            {
                "t0": t_ink_start,
                "t1": t_sec_end,
                "from": zbox,
                "to": zbox,
                "spline": LINEAR,
                "phase": "section_hold",
                "section_id": sec_id,
            }
        )

        # Mutate XML stroke attributes & attach SMIL <animate>
        for s in ink_strokes + fill_strokes:
            elem = s.pop("element")
            dash_str = f"{s['len']:.2f}"
            elem.set("stroke-dasharray", dash_str)
            elem.set("stroke-dashoffset", dash_str)
            # Remove any stale animate tags if re-running on an animated SVG
            for old_anim in [c for c in list(elem) if _local_tag(c.tag) == "animate"]:
                elem.remove(old_anim)
            anim = ET.Element(f"{{{SVG_NS}}}animate")
            anim.set("attributeName", "stroke-dashoffset")
            anim.set("begin", f"{s['begin']:.4f}s")
            anim.set("dur", f"{s['dur']:.4f}s")
            anim.set("from", dash_str)
            anim.set("to", "0")
            anim.set("fill", "freeze")
            elem.append(anim)
            all_strokes.append(s)

        section_timings.append(
            {
                "order": sec["order"],
                "id": sec_id,
                "title": sec["title"],
                "zoom_box": zbox,
                "ink_bbox_1920": sec.get("ink_bbox_1920"),
                "cull_bbox": sec["cull_bbox"],
                "t_zoom_in": t_zoom_in,
                "t_ink_start": t_ink_start,
                "t_ink_end": t_ink_end,
                "t_fill_start": t_fill_start,
                "t_fill_end": t_fill_end,
                "t_end": t_sec_end,
                "ink_duration": round(ink_dur, 4),
                "fill_duration": round(fill_dur, 4),
                "ink_count": len(ink_strokes),
                "fill_count": len(fill_strokes),
                "sub_items": sec["sub_items"],
            }
        )

    # Final zoom-out to full canvas overview + hero hold
    last_box = sections_meta[-1]["zoom_box"]
    t_zoom_out = round(t, 4)
    camera_segments.append(
        {
            "t0": t_zoom_out,
            "t1": round(t + zoom_out_dur, 4),
            "from": last_box,
            "to": overview_box,
            "spline": EASE_IN_OUT,
            "phase": "zoom_out",
            "section_id": None,
        }
    )
    t += zoom_out_dur

    t_hero_start = round(t, 4)
    camera_segments.append(
        {
            "t0": t_hero_start,
            "t1": round(t + hero_hold_dur, 4),
            "from": overview_box,
            "to": overview_box,
            "spline": LINEAR,
            "phase": "hero_hold",
            "section_id": None,
        }
    )
    t += hero_hold_dur
    total_duration = round(t, 4)

    # Attach root SMIL <animate attributeName="viewBox">
    for old_anim in [c for c in list(root) if _local_tag(c.tag) == "animate"]:
        root.remove(old_anim)

    values_list = [" ".join(f"{v:.2f}" for v in camera_segments[0]["from"])]
    key_times = [0.0]
    key_splines = []
    for seg in camera_segments:
        values_list.append(" ".join(f"{v:.2f}" for v in seg["to"]))
        kt = max(key_times[-1] + 1e-6, min(1.0, seg["t1"] / total_duration))
        key_times.append(kt)
        key_splines.append(" ".join(f"{v:g}" for v in seg["spline"]))
    key_times[-1] = 1.0

    cam_anim = ET.Element(f"{{{SVG_NS}}}animate")
    cam_anim.set("attributeName", "viewBox")
    cam_anim.set("begin", "0s")
    cam_anim.set("dur", f"{total_duration:.4f}s")
    cam_anim.set("calcMode", "spline")
    cam_anim.set("values", ";".join(values_list))
    cam_anim.set("keyTimes", ";".join(f"{kt:.6f}" for kt in key_times))
    cam_anim.set("keySplines", ";".join(key_splines))
    cam_anim.set("fill", "freeze")
    root.insert(0, cam_anim)

    bg_x0 = min([0.0, overview_box[0]] + [s["from"][0] for s in camera_segments] + [s["to"][0] for s in camera_segments])
    bg_y0 = min([0.0, overview_box[1]] + [s["from"][1] for s in camera_segments] + [s["to"][1] for s in camera_segments])
    bg_x1 = max(
        [float(canvas_w), overview_box[0] + overview_box[2]]
        + [s["from"][0] + s["from"][2] for s in camera_segments]
        + [s["to"][0] + s["to"][2] for s in camera_segments]
    )
    bg_y1 = max(
        [float(canvas_h), overview_box[1] + overview_box[3]]
        + [s["from"][1] + s["from"][3] for s in camera_segments]
        + [s["to"][1] + s["to"][3] for s in camera_segments]
    )
    is_retargeted = abs((canvas_w / max(1.0, canvas_h)) - out_ar) >= 0.01
    if is_retargeted:
        bg_pad = 8.0
        bg_box = [
            round(bg_x0 - bg_pad, 2),
            round(bg_y0 - bg_pad, 2),
            round((bg_x1 - bg_x0) + 2.0 * bg_pad, 2),
            round((bg_y1 - bg_y0) + 2.0 * bg_pad, 2),
        ]
    else:
        bg_box = [0.0, 0.0, float(canvas_w), float(canvas_h)]

    bg_meta = apply_background_overrides(
        root,
        bg_color=bg_color,
        bg_image=bg_image,
        bg_multiply=bg_multiply,
        orig_paper_hex=orig_paper_hex,
        bg_box=bg_box,
    )
    root.set("viewBox", " ".join(f"{v:g}" for v in overview_box))
    root.set("width", str(out_w))
    root.set("height", str(out_h))

    timeline = {
        "slug": plan.get("slug") or plan.get("name") or svg_path.stem.replace("_structured", ""),
        "canvas": {"width": canvas_w, "height": canvas_h, "viewBox": [0.0, 0.0, float(canvas_w), float(canvas_h)]},
        "output": {
            "width": out_w,
            "height": out_h,
            "aspect_ratio": resolved_aspect,
            "viewBox": overview_box,
            "bg_box": bg_box,
        },
        "background": bg_meta,
        "fill_style": resolved_fill,
        "fps": fps,
        "duration": total_duration,
        "total_frames": int(round(total_duration * fps)) + 1,
        "t_zoom_out": t_zoom_out,
        "t_hero_start": t_hero_start,
        "section_count": num_secs,
        "ink_stroke_count": sum(s["ink_count"] for s in section_timings),
        "fill_stroke_count": sum(s["fill_count"] for s in section_timings),
        "sections": section_timings,
        "camera_segments": camera_segments,
        "strokes": all_strokes,
    }
    if vo_data is not None:
        timeline["voiceover"] = {
            "vo_sections_path": str(vo_sections_path),
            "source": vo_data.get("source", "tts"),
            "language": vo_data.get("language", "en"),
            "voice": vo_data.get("voice"),
            "sections": vo_placements,
        }
    if with_hand:
        timeline["hand_track"] = build_hand_track(timeline, polylines, sample_hz=48)
        timeline["hand_track"]["fill_tool"] = "brush" if resolved_fill["style"] == "watercolor" else "marker"
        attach_hand_smil(root, timeline, smil_hz=12)
    return tree, timeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate timeline.json and standalone SMIL animated SVG.")
    parser.add_argument("--svg", required=True, type=Path, help="Input <slug>_structured.svg")
    parser.add_argument("--structure-plan", required=True, type=Path, help="Input structure_plan.json")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional elements_manifest.json")
    parser.add_argument("--output-svg", required=True, type=Path, help="Output <slug>_animated.svg")
    parser.add_argument("--output-timeline", required=True, type=Path, help="Output timeline.json")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--bg-color", default=None, help="Override background color (#rrggbb | auto | transparent)")
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional custom background image path")
    parser.add_argument("--bg-multiply", action="store_true", help="Enable mix-blend-mode:multiply on #art_root")
    parser.add_argument("--no-hand", action="store_true", help="Disable animated drawing hand overlay")
    parser.add_argument("--aspect-ratio", choices=["auto", "16:9", "1:1", "9:16"], default="auto",
                        help="Target output viewport aspect ratio (default: auto matching structured SVG)")
    parser.add_argument("--voiceover-sections", type=Path, default=None,
                        help="Optional vo_sections.json for voice-driven animation pacing")
    parser.add_argument("--vo-lead-in", type=float, default=DEFAULT_VO_LEAD_IN_S,
                        help=f"Minimum non-voice lead-in at start of video in seconds (default: {DEFAULT_VO_LEAD_IN_S:.2f}s)")
    add_fill_style_args(parser, default_style=DEFAULT_FILL_STYLE)
    args = parser.parse_args()

    fill_cfg = resolve_fill_config(args)
    tree, timeline = build_timeline(
        svg_path=args.svg,
        structure_plan_path=args.structure_plan,
        manifest_path=args.manifest,
        fps=args.fps,
        bg_color=args.bg_color,
        bg_image=args.bg_image,
        bg_multiply=args.bg_multiply,
        with_hand=not args.no_hand,
        fill_cfg=fill_cfg,
        aspect_ratio=args.aspect_ratio,
        vo_sections_path=args.voiceover_sections,
        vo_lead_in_s=args.vo_lead_in,
    )

    args.output_svg.parent.mkdir(parents=True, exist_ok=True)
    args.output_timeline.parent.mkdir(parents=True, exist_ok=True)

    tree.write(args.output_svg, encoding="utf-8", xml_declaration=True)
    args.output_timeline.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    print(
        f"[animate_svg] {timeline['slug']}: {timeline['section_count']} sections, "
        f"{timeline['ink_stroke_count']} ink + {timeline['fill_stroke_count']} fill strokes, "
        f"fill={resolved_desc(fill_cfg)}, "
        f"duration={timeline['duration']:.2f}s ({timeline['total_frames']} frames @ {timeline['fps']}fps)"
    )
    return 0


def resolved_desc(cfg: dict[str, Any]) -> str:
    if cfg.get("style") != "watercolor":
        return "marker"
    return (
        f"watercolor(wash={cfg['wash']:.0f}%,bleed={cfg['exterior_bleed']:.0f}%,"
        f"gaps={cfg['interior_gaps']:.0f}%,brush={cfg['brush']})"
    )


if __name__ == "__main__":
    sys.exit(main())
