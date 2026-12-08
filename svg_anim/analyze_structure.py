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

"""Analyze a sketchnote into macro sections and ordered logical sub-items.

Produces:
  - <out_dir>/structure_plan.json
  - <out_dir>/structure_overlay.png

Uses existing sections_plan.json if provided via --sections-plan, or plans macro
sections from scratch using gemini-4-neon via gemini-api. Then enriches every
macro section with ordered sub_items (arrow, banner, heading, text_block, icon,
callout, bullet, divider) by running gemini-4-neon vision analysis on a
section-isolated crop (outside-polygon pixels replaced with blank paper),
followed by connected-component foreground snapping in 1920x1080 space.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

CANVAS_W = 1920
CANVAS_H = 1080
DEFAULT_MODEL = "gemini-4-neon"

VALID_KINDS = [
    "arrow",
    "banner",
    "heading",
    "text_block",
    "icon",
    "callout",
    "bullet",
    "divider",
]

VALID_DRAW_DIRS = [
    "ltr",
    "ttb",
    "tail_to_head",
    "center_out",
    "clockwise",
]

# BGR colors for OpenCV drawing (vivid, distinct per macro section)
SECTION_COLORS_BGR = [
    (38, 38, 220),    # 1: red
    (235, 99, 37),    # 2: blue
    (74, 163, 22),    # 3: green
    (6, 119, 217),    # 4: amber
    (234, 51, 147),   # 5: purple
    (136, 148, 13),   # 6: teal
    (119, 39, 219),   # 7: magenta
    (229, 70, 79),    # 8: indigo
    (15, 53, 120),    # 9: brown
]

MACRO_PLAN_SCHEMA = {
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
                    "is_banner": {"type": "boolean"},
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
                "required": ["order", "id", "title", "description", "is_banner", "polygon_1000"],
            },
            "minItems": 3,
        }
    },
    "required": ["sections"],
}

SUB_ITEMS_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "order": {"type": "integer"},
                    "id": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": VALID_KINDS,
                    },
                    "label": {"type": "string"},
                    "xmin": {"type": "number"},
                    "ymin": {"type": "number"},
                    "xmax": {"type": "number"},
                    "ymax": {"type": "number"},
                    "draw_dir": {
                        "type": "string",
                        "enum": VALID_DRAW_DIRS,
                    },
                    "arrow_from": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                        },
                        "required": ["x", "y"],
                    },
                    "arrow_to": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                        },
                        "required": ["x", "y"],
                    },
                },
                "required": ["order", "id", "kind", "label", "xmin", "ymin", "xmax", "ymax", "draw_dir"],
            },
            "minItems": 1,
        }
    },
    "required": ["sub_items"],
}


def call_gemini_json(prompt: str, image_path: Path, schema: dict, model: str = DEFAULT_MODEL) -> dict:
    """Invoke Gemini via gemini-api with strict JSON schema output."""
    body = {
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
        "store": False,
    }
    cmd = [
        "gemini-api",
        "generate",
        prompt,
        "-m",
        model,
        "-i",
        str(image_path),
        "--stream=false",
        "--body",
        json.dumps(body),
        "--jq",
        '[.steps[]? | select(.type=="model_output") | .content[]? | select(.type=="text") | .text] | join("")',
    ]
    raw = subprocess.check_output(cmd, text=True).strip()
    return json.loads(raw)


def load_resized_1920(path: Path, canvas_w: int = CANVAS_W, canvas_h: int = CANVAS_H) -> np.ndarray:
    """Load an image and resize to target canvas dimensions (BGR uint8)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.shape[1] != canvas_w or img.shape[0] != canvas_h:
        img = cv2.resize(img, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
    return img


def poly_1000_to_1920(
    poly_1000: list[list[float]], canvas_w: int = CANVAS_W, canvas_h: int = CANVAS_H
) -> list[list[float]]:
    """Convert normalized 0..1000 polygon vertices to canvas pixel coordinates."""
    out = []
    for x, y in poly_1000:
        px = round(max(0.0, min(float(canvas_w), float(x) * canvas_w / 1000.0)), 1)
        py = round(max(0.0, min(float(canvas_h), float(y) * canvas_h / 1000.0)), 1)
        out.append([px, py])
    return out


def rasterize_polygon_mask(poly_1920: list[list[float]], w: int = CANVAS_W, h: int = CANVAS_H) -> np.ndarray:
    """Return boolean mask (h, w) for the given 1920x1080 polygon."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(np.array(poly_1920, dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask > 0


def compute_foreground_masks(
    color_1920: np.ndarray, bw_1920: np.ndarray, blank_1920: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary ink mask and combined (ink | color) foreground mask at 1920x1080."""
    bw_gray = cv2.cvtColor(bw_1920, cv2.COLOR_BGR2GRAY)
    ink_mask = bw_gray < 210

    diff = np.max(np.abs(color_1920.astype(np.int16) - blank_1920.astype(np.int16)), axis=2)
    color_fg = diff > 22
    fg_mask = ink_mask | color_fg
    return ink_mask, fg_mask


def mask_bbox_xywh(mask: np.ndarray) -> list[int] | None:
    """Return tight [x, y, w, h] bounding box of True pixels in a boolean mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max()) + 1
    y1 = int(ys.max()) + 1
    return [x0, y0, x1 - x0, y1 - y0]


def compute_zoom_box_1920(
    ink_bbox: list[int],
    is_banner: bool,
    pad_frac: float = 0.08,
    min_w_frac: float = 0.42,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> list[int]:
    """Compute tight aspect-matched zoom_box [x, y, w, h] inside (canvas_w, canvas_h)."""
    bx, by, bw, bh = ink_bbox
    bx0, by0, bx1, by1 = bx, by, bx + bw, by + bh
    cx_center = (bx0 + bx1) / 2.0
    cy_center = (by0 + by1) / 2.0
    target_ar = canvas_w / float(canvas_h)

    max_w_frac = 0.68 if is_banner else 0.62
    if canvas_h > canvas_w:
        max_w_frac = max(max_w_frac, 0.72)
        if bw > 0.58 * canvas_w:
            max_w_frac = min(1.0, (bw + 16.0) / float(canvas_w))
    max_cw_cap = int(math.floor(max_w_frac * canvas_w))
    effective_min_w_frac = min_w_frac
    if canvas_h > canvas_w:
        effective_min_w_frac = 0.40 if bw <= 0.54 * canvas_w else 0.52
    min_cw = int(round(effective_min_w_frac * canvas_w))

    pw = bw * (1.0 + 2.0 * pad_frac)
    ph = bh * (1.0 + 2.0 * pad_frac)
    cw_need = max(pw, ph * target_ar)

    # Ensure ink_bbox fits with >= 6px margin on each side
    min_fit_cw = max(bw + 12, int(math.ceil((bh + 12) * target_ar)))
    effective_max = max(max_cw_cap, min_fit_cw)
    if effective_max > max_cw_cap:
        effective_max = min(canvas_w, max(max_cw_cap, min_fit_cw))

    cw = int(round(max(min_cw, min(effective_max, cw_need))))
    if cw <= max_cw_cap + 2 and min_fit_cw <= max_cw_cap:
        cw = min(cw, max_cw_cap)
    ch = int(round(cw / target_ar))
    if ch > canvas_h:
        ch = canvas_h
        cw = int(round(ch * target_ar))

    cx = int(round(cx_center - cw / 2.0))
    cy = int(round(cy_center - ch / 2.0))
    cx = max(0, min(canvas_w - cw, cx))
    cy = max(0, min(canvas_h - ch, cy))

    margin_x = min(6, max(0, (cw - bw) // 2))
    margin_y = min(6, max(0, (ch - bh) // 2))
    if cx > bx0 - margin_x:
        cx = max(0, bx0 - margin_x)
    if cx + cw < bx1 + margin_x:
        cx = min(canvas_w - cw, bx1 + margin_x - cw)
    if cy > by0 - margin_y:
        cy = max(0, by0 - margin_y)
    if cy + ch < by1 + margin_y:
        cy = min(canvas_h - ch, by1 + margin_y - ch)
    cx = max(0, min(canvas_w - cw, cx))
    cy = max(0, min(canvas_h - ch, cy))

    return [cx, cy, cw, ch]


def scale_crop_px_to_1920(
    crop_px: list[int],
    src_w: int,
    src_h: int,
    ink_bbox_1920: list[int],
    is_banner: bool,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> list[int]:
    """Scale existing 4K crop_px to canvas size and clamp without clipping ink."""
    sx = canvas_w / float(src_w)
    sy = canvas_h / float(src_h)
    target_ar = canvas_w / float(canvas_h)
    cx = int(round(crop_px[0] * sx))
    cy = int(round(crop_px[1] * sy))
    cw = int(round(crop_px[2] * sx))
    ch = int(round(crop_px[3] * sy))

    max_w_frac = 0.68 if is_banner else 0.62
    if canvas_h > canvas_w:
        max_w_frac = max(max_w_frac, 0.72)
    max_cw = int(math.floor(max_w_frac * canvas_w))

    bx, by, bw, bh = ink_bbox_1920
    bx0, by0, bx1, by1 = bx, by, bx + bw, by + bh

    if cw > max_cw and bw + 8 <= max_cw and int(round(max_cw / target_ar)) >= bh + 8:
        old_cx_mid = cx + cw / 2.0
        old_cy_mid = cy + ch / 2.0
        cw = max_cw
        ch = int(round(cw / target_ar))
        cx = int(round(old_cx_mid - cw / 2.0))
        cy = int(round(old_cy_mid - ch / 2.0))

    cx = max(0, min(canvas_w - cw, cx))
    cy = max(0, min(canvas_h - ch, cy))

    margin_x = min(4, max(0, (cw - bw) // 2))
    margin_y = min(4, max(0, (ch - bh) // 2))
    if cx > bx0 - margin_x:
        cx = max(0, bx0 - margin_x)
    if cx + cw < bx1 + margin_x:
        cx = min(canvas_w - cw, bx1 + margin_x - cw)
    if cy > by0 - margin_y:
        cy = max(0, by0 - margin_y)
    if cy + ch < by1 + margin_y:
        cy = min(canvas_h - ch, by1 + margin_y - ch)
    cx = max(0, min(canvas_w - cw, cx))
    cy = max(0, min(canvas_h - ch, cy))

    return [cx, cy, cw, ch]


def plan_macro_sections_from_scratch(
    color_path: Path, model: str = DEFAULT_MODEL, aspect_ratio: str = "16:9"
) -> list[dict]:
    """Use Gemini to plan macro sections when no --sections-plan is supplied."""
    if aspect_ratio == "9:16":
        width_rule = (
            "3. This is a vertical 9:16 portrait sketchnote: ALWAYS keep left and right columns as SEPARATE macro sections—"
            "NEVER merge side-by-side cards into one wide horizontal band! Each body card/cluster must stay within <= 55% "
            "of canvas width (only a top/bottom title banner may span wider) so the camera can zoom tightly (>= 1.6x-2.2x) "
            "onto each individual card in reading order (e.g., top banner -> left card -> right card -> next row left -> next row right).\n"
        )
    elif aspect_ratio == "1:1":
        width_rule = (
            "3. This is a 1:1 square sketchnote: non-banner sections MUST fit within 62% of canvas width AND 62% of canvas height "
            "(e.g., compact top banner <= 62% width, and 2x2 quadrant cards or hub + corner clusters each <= 55% width and height "
            "with clear white gutters; split large columns/quadrants if wider/taller) so the camera achieves >= 1.6x zoom.\n"
        )
    else:
        width_rule = (
            "3. Non-banner sections MUST fit within 62% of canvas width (split large columns/quadrants into header + items if wide).\n"
        )
    prompt = (
        "Analyze this sketchnote image and divide it into logical reading/drawing macro sections (3 to 10 sections).\n"
        "Start with the central hub or top title banner first, then follow the natural reading/mind-map flow.\n"
        "For each section output:\n"
        "- order: 1-based integer drawing order\n"
        "- id: short snake_case id like 'sec_01_central_hub'\n"
        "- title: concise section title\n"
        "- description: short summary of the visual elements and text in this section\n"
        "- is_banner: true ONLY if it is a wide top/bottom title banner spanning >55% of canvas width, else false\n"
        "- polygon_1000: clean non-self-intersecting polygon of [x, y] vertices in 0..1000 normalized coords.\n\n"
        "CRITICAL RULES:\n"
        "1. Route polygon edges cleanly through blank paper gutters so NO text, icon, banner, or arrow is sliced.\n"
        "2. Every incoming connecting arrow to section k MUST be enclosed inside section k's polygon.\n"
        + width_rule
        + "4. Polygons must be mutually disjoint and cover all drawn content."
    )
    res = call_gemini_json(prompt, color_path, MACRO_PLAN_SCHEMA, model=model)
    sections = sorted(res["sections"], key=lambda s: s["order"])
    return sections


def make_isolated_crop(
    color_1920: np.ndarray,
    blank_1920: np.ndarray,
    poly_mask: np.ndarray,
    fg_mask: np.ndarray,
    zoom_box: list[int],
    pad_px: int = 24,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> tuple[np.ndarray, list[int]]:
    """Create a tight isolated crop around the section's foreground, with outside-polygon masked to blank paper.

    Returns (crop_bgr, crop_rect_1920 [x, y, w, h]).
    """
    sec_fg = fg_mask & poly_mask
    bbox = mask_bbox_xywh(sec_fg)
    if bbox is None:
        bbox = zoom_box
    bx, by, bw, bh = bbox
    x0 = max(0, bx - pad_px)
    y0 = max(0, by - pad_px)
    x1 = min(canvas_w, bx + bw + pad_px)
    y1 = min(canvas_h, by + bh + pad_px)

    isolated = blank_1920[y0:y1, x0:x1].copy()
    local_mask = poly_mask[y0:y1, x0:x1]
    isolated[local_mask] = color_1920[y0:y1, x0:x1][local_mask]
    return isolated, [x0, y0, x1 - x0, y1 - y0]


def analyze_section_sub_items(
    sec: dict,
    crop_bgr: np.ndarray,
    crop_rect: list[int],
    sec_fg_mask: np.ndarray,
    do_snap: bool = True,
    model: str = DEFAULT_MODEL,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> list[dict]:
    """Call Gemini on an isolated section crop to extract ordered sub_items, then snap bboxes."""
    cx, cy, cw, ch = crop_rect

    prompt = (
        f"You are analyzing Section {sec['order']} ('{sec['title']}') of a hand-drawn sketchnote.\n"
        f"Section summary: {sec['description']}\n"
        "All neighboring sections have been erased to blank paper—ONLY elements belonging to this section are visible.\n\n"
        "Decompose EVERY visual element in this image into an ordered list of logical drawing sub_items (`1..M`) "
        "in the exact natural hand-drawing order (how a sketchnote artist draws this section live):\n"
        "1. Incoming connecting arrows from hub/earlier sections come FIRST (`kind: 'arrow'`, `draw_dir: 'tail_to_head'`).\n"
        "2. Main section ribbon banner / heading / cloud / box comes next (`kind: 'banner'` or `'heading'`).\n"
        "3. Mission callout / speech bubble comes before or with its text.\n"
        "4. Key results / bullet rows / cards are drawn in reading order (top-to-bottom, left-to-right). For each row or group, "
        "group naturally into logical sub-items (~4 to 14 sub-items total for this section), e.g.:\n"
        "   - 'bullet' for a numbered badge/pill+star (e.g. 'KR 1.1' + star, or '1', '2'),\n"
        "   - 'icon' for an illustration/doodle/chart/mascot/sparkles group,\n"
        "   - 'text_block' for a coherent text paragraph/phrase,\n"
        "   - 'callout' for a speech bubble or boxed quote,\n"
        "   - 'divider' for section divider lines,\n"
        "   - 'arrow' for arrows (`arrow_from` tail `{x,y}`, `arrow_to` head `{x,y}`).\n\n"
        "Field rules:\n"
        "- `id`: descriptive snake_case name (e.g. 'incoming_blue_arrow', 'o1_banner', 'kr_1_1_badge', 'trophy_icon'), NEVER generic 'item_1' or 'sub_1'.\n"
        "- `xmin, ymin, xmax, ymax` and `arrow_from/arrow_to` MUST be normalized 0..1000 "
        "(x=0 left edge to 1000 right edge, y=0 top edge to 1000 bottom edge of THIS cropped image).\n"
        "CRITICAL: Make sure bounding boxes tightly enclose ALL ink, letters, punctuation, and color fills of each item "
        "with zero clipping, and that EVERY drawn element in this image is covered by a sub_item."
    )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        # Upscale small crops slightly if needed so fine handwriting is crisp for VLM
        send_img = crop_bgr
        if cw < 900:
            scale = 1200.0 / cw
            send_img = cv2.resize(
                crop_bgr,
                (int(round(cw * scale)), int(round(ch * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        cv2.imwrite(str(tmp_path), send_img)
        raw = call_gemini_json(prompt, tmp_path, SUB_ITEMS_SCHEMA, model=model)
    finally:
        tmp_path.unlink(missing_ok=True)

    items = sorted(raw["sub_items"], key=lambda it: it["order"])

    # Convert 0..1000 crop coords -> canvas coords
    converted = []
    for idx, it in enumerate(items, start=1):
        x0 = cx + (float(it["xmin"]) / 1000.0) * cw
        y0 = cy + (float(it["ymin"]) / 1000.0) * ch
        x1 = cx + (float(it["xmax"]) / 1000.0) * cw
        y1 = cy + (float(it["ymax"]) / 1000.0) * ch
        x0 = max(0, min(canvas_w - 2, int(round(x0))))
        y0 = max(0, min(canvas_h - 2, int(round(y0))))
        x1 = max(x0 + 2, min(canvas_w, int(round(x1))))
        y1 = max(y0 + 2, min(canvas_h, int(round(y1))))

        kind = it["kind"] if it["kind"] in VALID_KINDS else "icon"
        draw_dir = it["draw_dir"] if it["draw_dir"] in VALID_DRAW_DIRS else "ltr"
        clean_id = _sanitize_id(it["id"], idx, str(it["label"]))

        entry: dict = {
            "order": idx,
            "id": clean_id,
            "kind": kind,
            "label": str(it["label"]).strip(),
            "bbox_1920": [x0, y0, x1 - x0, y1 - y0],
            "draw_dir": draw_dir,
        }
        if kind == "arrow":
            af = it.get("arrow_from")
            at = it.get("arrow_to")
            if isinstance(af, dict) and isinstance(at, dict):
                entry["arrow_from"] = [
                    int(round(max(0, min(canvas_w, cx + (float(af["x"]) / 1000.0) * cw)))),
                    int(round(max(0, min(canvas_h, cy + (float(af["y"]) / 1000.0) * ch)))),
                ]
                entry["arrow_to"] = [
                    int(round(max(0, min(canvas_w, cx + (float(at["x"]) / 1000.0) * cw)))),
                    int(round(max(0, min(canvas_h, cy + (float(at["y"]) / 1000.0) * ch)))),
                ]
        converted.append(entry)

    if do_snap:
        converted = snap_sub_items_to_foreground(converted, sec_fg_mask, canvas_w=canvas_w, canvas_h=canvas_h)

    return converted


def _slugify(text: str) -> str:
    chars = []
    for ch in text.lower().strip():
        if ch.isalnum():
            chars.append(ch)
        else:
            chars.append("_")
    s = "".join(chars).strip("_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _sanitize_id(raw_id: str, idx: int, label: str = "") -> str:
    import re
    s = _slugify(raw_id)
    if s.startswith("sub_") and len(s) > 6 and s[4:6].isdigit() and s[6] == "_":
        s = s[7:]
    if not s or re.fullmatch(r"(item|sub|element|el)?_?\d+", s):
        s = "_".join(_slugify(label).split("_")[:5]) or f"item_{idx:02d}"
    return f"sub_{idx:02d}_{s}"[:48].strip("_")


def snap_sub_items_to_foreground(
    sub_items: list[dict], sec_fg_mask: np.ndarray, canvas_w: int | None = None, canvas_h: int | None = None
) -> list[dict]:
    """Refine sub-item bboxes against actual section foreground connected components.

    - Slightly expands a bbox (up to 16px) to enclose small foreground components
      whose majority area (>= 55%) already falls inside that sub-item (prevents
      2-8px edge clipping of letters/doodles).
    - Trims excess blank paper margin around each bbox down to a 3px pad.
    """
    if not np.any(sec_fg_mask):
        return sub_items
    if canvas_h is None or canvas_w is None:
        canvas_h, canvas_w = sec_fg_mask.shape[:2]

    # Bridge 1px gaps so anti-aliased strokes stay intact
    kernel = np.ones((3, 3), dtype=np.uint8)
    fg_closed = cv2.dilate(sec_fg_mask.astype(np.uint8), kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_closed, connectivity=8)

    # Pre-collect component info (skip background 0)
    comps = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        if area < 4:
            continue
        comps.append((lbl, int(x), int(y), int(x + w), int(y + h), int(area)))

    # Map small/medium components to best-matching sub_item
    boxes = [[it["bbox_1920"][0], it["bbox_1920"][1], it["bbox_1920"][0] + it["bbox_1920"][2], it["bbox_1920"][1] + it["bbox_1920"][3]] for it in sub_items]
    expanded = [list(b) for b in boxes]

    for lbl, cx0, cy0, cx1, cy1, area in comps:
        cw = cx1 - cx0
        ch = cy1 - cy0
        if max(cw, ch) > 160:
            # Skip huge structural lines/frames from auto-expansion
            continue
        comp_mask = None
        best_idx = -1
        best_frac = 0.0
        for i, (bx0, by0, bx1, by1) in enumerate(boxes):
            ix0 = max(cx0, bx0)
            iy0 = max(cy0, by0)
            ix1 = min(cx1, bx1)
            iy1 = min(cy1, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            if comp_mask is None:
                comp_mask = labels[cy0:cy1, cx0:cx1] == lbl
                fg_total = int(np.sum(comp_mask))
                if fg_total == 0:
                    break
            inter = int(np.sum(comp_mask[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0]))
            frac = inter / float(fg_total)
            if frac > best_frac:
                best_frac = frac
                best_idx = i
        if best_idx >= 0 and best_frac >= 0.55:
            bx0, by0, bx1, by1 = boxes[best_idx]
            # Only expand within 18px of original box edge
            if (cx0 >= bx0 - 18) and (cy0 >= by0 - 18) and (cx1 <= bx1 + 18) and (cy1 <= by1 + 18):
                ex0, ey0, ex1, ey1 = expanded[best_idx]
                expanded[best_idx] = [
                    min(ex0, cx0),
                    min(ey0, cy0),
                    max(ex1, cx1),
                    max(ey1, cy1),
                ]

    # Trim blank-paper margins on each box (keep 3px pad)
    for i, it in enumerate(sub_items):
        x0, y0, x1, y1 = expanded[i]
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(canvas_w, x1)
        y1 = min(canvas_h, y1)
        sub_fg = sec_fg_mask[y0:y1, x0:x1]
        ys, xs = np.where(sub_fg)
        if len(xs) > 0:
            tx0 = max(0, x0 + int(xs.min()) - 3)
            ty0 = max(0, y0 + int(ys.min()) - 3)
            tx1 = min(canvas_w, x0 + int(xs.max()) + 4)
            ty1 = min(canvas_h, y0 + int(ys.max()) + 4)
            it["bbox_1920"] = [tx0, ty0, max(2, tx1 - tx0), max(2, ty1 - ty0)]
        else:
            it["bbox_1920"] = [x0, y0, max(2, x1 - x0), max(2, y1 - y0)]

    return sub_items


def _draw_dashed_rect(
    img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thickness: int = 2, dash: int = 12
) -> None:
    for (p0, p1) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            continue
        steps = int(dist // dash)
        for s in range(0, steps + 1, 2):
            t0 = min(1.0, (s * dash) / dist)
            t1 = min(1.0, ((s + 1) * dash) / dist)
            a = (int(round(p0[0] + dx * t0)), int(round(p0[1] + dy * t0)))
            b = (int(round(p0[0] + dx * t1)), int(round(p0[1] + dy * t1)))
            cv2.line(img, a, b, color, thickness, lineType=cv2.LINE_AA)


def _draw_pill_label(
    img: np.ndarray, x: int, y: int, text: str, bg_bgr: tuple[int, int, int], font_scale: float = 0.45
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 4, 3
    img_h, img_w = img.shape[:2]
    rx0 = max(0, min(img_w - (tw + 2 * pad_x), x))
    ry0 = max(0, min(img_h - (th + 2 * pad_y + baseline), y))
    rx1 = rx0 + tw + 2 * pad_x
    ry1 = ry0 + th + 2 * pad_y + baseline - 2
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), bg_bgr, -1)
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), (255, 255, 255), 1)
    cv2.putText(
        img,
        text,
        (rx0 + pad_x, ry0 + pad_y + th - 1),
        font,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def render_structure_overlay(color_1920: np.ndarray, plan: dict, out_path: Path) -> None:
    """Render structure_overlay.png at 1920x1080 showing macro sections, zoom boxes, and sub_items."""
    overlay = color_1920.copy()
    tint = color_1920.copy()

    # Soft tint inside each sub-item box for visual separation
    for sec in plan["sections"]:
        color = SECTION_COLORS_BGR[(sec["order"] - 1) % len(SECTION_COLORS_BGR)]
        for sub in sec["sub_items"]:
            sx, sy, sw, sh = sub["bbox_1920"]
            cv2.rectangle(tint, (sx, sy), (sx + sw, sy + sh), color, -1)

    cv2.addWeighted(tint, 0.12, overlay, 0.88, 0.0, dst=overlay)

    # Draw macro polygons, dashed 16:9 zoom_boxes, and sub-item outlines + labels
    for sec in plan["sections"]:
        s_ord = sec["order"]
        color = SECTION_COLORS_BGR[(s_ord - 1) % len(SECTION_COLORS_BGR)]
        pts = np.round(np.array(sec["polygon_1920"], dtype=np.float32)).astype(np.int32)
        cv2.polylines(overlay, [pts], True, color, 3, lineType=cv2.LINE_AA)

        zx, zy, zw, zh = sec["zoom_box"]
        _draw_dashed_rect(overlay, zx, zy, zx + zw - 1, zy + zh - 1, color, thickness=2, dash=14)

        for sub in sec["sub_items"]:
            sx, sy, sw, sh = sub["bbox_1920"]
            cv2.rectangle(overlay, (sx, sy), (sx + sw, sy + sh), color, 1, lineType=cv2.LINE_AA)
            if sub["kind"] == "arrow" and "arrow_from" in sub and "arrow_to" in sub:
                af = tuple(sub["arrow_from"])
                at = tuple(sub["arrow_to"])
                cv2.circle(overlay, af, 4, color, -1, lineType=cv2.LINE_AA)
                cv2.arrowedLine(overlay, af, at, color, 1, tipLength=0.14, line_type=cv2.LINE_AA)
            tag = f"{s_ord}.{sub['order']}"
            _draw_pill_label(overlay, sx, max(0, sy - 14), tag, color, font_scale=0.34)

        # Prominent macro section badge at top-left of ink_bbox or polygon centroid
        ix, iy, iw, ih = sec["ink_bbox_1920"]
        badge_text = f"S{s_ord} ({sec['zoom_ratio']:.2f}x)"
        _draw_pill_label(overlay, ix + 4, iy + 4, badge_text, color, font_scale=0.55)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def build_structure_plan(
    color_path: Path,
    bw_path: Path,
    blank_path: Path,
    sections_plan_path: Path | None,
    out_dir: Path,
    slug: str,
    workers: int = 4,
    do_snap: bool = True,
    model: str = DEFAULT_MODEL,
    aspect_ratio: str = "auto",
) -> dict:
    """Build complete structure_plan.json and structure_overlay.png."""
    raw_color = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
    if raw_color is None:
        raise FileNotFoundError(f"Could not read color image: {color_path}")
    src_h, src_w = raw_color.shape[:2]

    if aspect_ratio == "auto":
        src_ar = src_w / max(1.0, float(src_h))
        if 0.85 <= src_ar <= 1.15:
            resolved_aspect = "1:1"
        elif src_h > src_w:
            resolved_aspect = "9:16"
        else:
            resolved_aspect = "16:9"
    else:
        resolved_aspect = aspect_ratio

    if resolved_aspect == "1:1":
        canvas_w, canvas_h = 1080, 1080
    elif resolved_aspect == "9:16":
        canvas_w, canvas_h = 1080, 1920
    else:
        canvas_w, canvas_h = CANVAS_W, CANVAS_H

    color_1920 = (
        raw_color
        if (src_w == canvas_w and src_h == canvas_h)
        else cv2.resize(raw_color, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
    )
    bw_1920 = load_resized_1920(bw_path, canvas_w, canvas_h)
    blank_1920 = load_resized_1920(blank_path, canvas_w, canvas_h)
    ink_mask, fg_mask = compute_foreground_masks(color_1920, bw_1920, blank_1920)

    if sections_plan_path is not None:
        base_plan = json.loads(sections_plan_path.read_text())
        raw_sections = sorted(base_plan["sections"], key=lambda s: s["order"])
        plan_w = int(base_plan.get("width", src_w))
        plan_h = int(base_plan.get("height", src_h))
    else:
        raw_sections = plan_macro_sections_from_scratch(
            color_path, model=model, aspect_ratio=resolved_aspect
        )
        plan_w, plan_h = src_w, src_h

    prepared_sections = []
    crops_for_gemini = []

    for sec in raw_sections:
        poly_1920 = poly_1000_to_1920(sec["polygon_1000"], canvas_w, canvas_h)
        poly_mask = rasterize_polygon_mask(poly_1920, w=canvas_w, h=canvas_h)
        sec_ink = ink_mask & poly_mask
        sec_fg = fg_mask & poly_mask

        ink_bbox_1920 = mask_bbox_xywh(sec_ink) or mask_bbox_xywh(sec_fg)
        if ink_bbox_1920 is None:
            # Fallback to polygon bbox
            xs = [p[0] for p in poly_1920]
            ys = [p[1] for p in poly_1920]
            x0, y0 = int(min(xs)), int(min(ys))
            ink_bbox_1920 = [x0, y0, max(2, int(max(xs)) - x0), max(2, int(max(ys)) - y0)]

        is_banner = bool(sec.get("is_banner", sec.get("max_w_frac", 0.62) > 0.62))

        if "crop_px" in sec:
            zoom_box = scale_crop_px_to_1920(
                sec["crop_px"], plan_w, plan_h, ink_bbox_1920, is_banner, canvas_w=canvas_w, canvas_h=canvas_h
            )
        else:
            zoom_box = compute_zoom_box_1920(
                ink_bbox_1920,
                is_banner=is_banner,
                pad_frac=float(sec.get("pad_frac", 0.08)),
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )

        crop_bgr, crop_rect = make_isolated_crop(
            color_1920, blank_1920, poly_mask, fg_mask, zoom_box, canvas_w=canvas_w, canvas_h=canvas_h
        )

        sec_entry = {
            "order": int(sec["order"]),
            "id": str(sec["id"]),
            "title": str(sec["title"]),
            "description": str(sec["description"]),
            "is_banner": is_banner,
            "polygon_1920": poly_1920,
            "ink_bbox_1920": ink_bbox_1920,
            "zoom_box": zoom_box,
            "zoom_ratio": round(canvas_w / float(zoom_box[2]), 3),
            "sub_items": [],
        }
        prepared_sections.append(sec_entry)
        crops_for_gemini.append((sec_entry, crop_bgr, crop_rect, sec_fg))

    # Analyze sub_items for all sections in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                analyze_section_sub_items,
                sec_entry,
                crop_bgr,
                crop_rect,
                sec_fg,
                do_snap,
                model,
                canvas_w,
                canvas_h,
            ): idx
            for idx, (sec_entry, crop_bgr, crop_rect, sec_fg) in enumerate(crops_for_gemini)
        }
        for fut in concurrent.futures.as_completed(futures):
            idx = futures[fut]
            prepared_sections[idx]["sub_items"] = fut.result()

    # Ensure zoom_box encloses all snapped sub_item bboxes (e.g. pastel pill fills extending past ink)
    for sec_entry in prepared_sections:
        subs = sec_entry.get("sub_items") or []
        if not subs:
            continue
        zx, zy, zw, zh = sec_entry["zoom_box"]
        ux0 = min([sec_entry["ink_bbox_1920"][0]] + [s["bbox_1920"][0] for s in subs])
        uy0 = min([sec_entry["ink_bbox_1920"][1]] + [s["bbox_1920"][1] for s in subs])
        ux1 = max([sec_entry["ink_bbox_1920"][0] + sec_entry["ink_bbox_1920"][2]] + [s["bbox_1920"][0] + s["bbox_1920"][2] for s in subs])
        uy1 = max([sec_entry["ink_bbox_1920"][1] + sec_entry["ink_bbox_1920"][3]] + [s["bbox_1920"][1] + s["bbox_1920"][3] for s in subs])
        if ux0 < zx + 2 or uy0 < zy + 2 or ux1 > zx + zw - 2 or uy1 > zy + zh - 2:
            union_bbox = [int(ux0), int(uy0), max(2, int(ux1 - ux0)), max(2, int(uy1 - uy0))]
            new_zb = compute_zoom_box_1920(
                union_bbox,
                is_banner=sec_entry["is_banner"],
                pad_frac=0.06,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )
            sec_entry["zoom_box"] = new_zb
            sec_entry["zoom_ratio"] = round(canvas_w / float(new_zb[2]), 3)

    plan = {
        "name": slug,
        "aspect_ratio": resolved_aspect,
        "canvas": [canvas_w, canvas_h],
        "source_size": [src_w, src_h],
        "color_image": str(color_path),
        "bw_image": str(bw_path),
        "blank_image": str(blank_path),
        "sections": prepared_sections,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    plan_out = out_dir / "structure_plan.json"
    plan_out.write_text(json.dumps(plan, indent=2) + "\n")

    overlay_out = out_dir / "structure_overlay.png"
    render_structure_overlay(color_1920, plan, overlay_out)

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze sketchnote macro sections and ordered sub-items.")
    parser.add_argument("--color", required=True, type=Path, help="Color sketchnote image")
    parser.add_argument("--bw", required=True, type=Path, help="B&W line-art image")
    parser.add_argument("--blank", required=True, type=Path, help="Blank paper canvas image")
    parser.add_argument("--sections-plan", type=Path, default=None, help="Optional existing sections_plan.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory (e.g. results_svg/01_dss_okrs)")
    parser.add_argument("--slug", type=str, default=None, help="Sketchnote slug (defaults to out-dir name)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Gemini calls for sub-item analysis")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Gemini model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--aspect-ratio", choices=["auto", "16:9", "1:1", "9:16"], default="auto",
                        help="Canvas aspect ratio (default: auto from input image)")
    parser.add_argument("--no-snap", action="store_true", help="Disable connected-component bbox snapping")
    args = parser.parse_args()

    slug = args.slug or args.out_dir.name
    plan = build_structure_plan(
        color_path=args.color,
        bw_path=args.bw,
        blank_path=args.blank,
        sections_plan_path=args.sections_plan,
        out_dir=args.out_dir,
        slug=slug,
        workers=args.workers,
        do_snap=not args.no_snap,
        model=args.model,
        aspect_ratio=args.aspect_ratio,
    )

    cw_total = float(plan["canvas"][0])
    ch_total = float(plan["canvas"][1])
    total_subs = sum(len(s["sub_items"]) for s in plan["sections"])
    print(f"Wrote {args.out_dir / 'structure_plan.json'} ({plan['canvas'][0]}x{plan['canvas'][1]}, {len(plan['sections'])} sections, {total_subs} sub_items)")
    for s in plan["sections"]:
        cw_frac = s["zoom_box"][2] / cw_total
        ink_bw = float(s["ink_bbox_1920"][2])
        if ch_total > cw_total:
            cap = 1.0 if ink_bw > 0.58 * cw_total else 0.72
        elif s["is_banner"] and ink_bw > 0.64 * cw_total:
            cap = min(1.0, (ink_bw + 24.0) / cw_total)
        else:
            cap = 0.68 if s["is_banner"] else 0.62
        status = "OK" if cw_frac <= cap + 1e-4 else "OVER_CAP"
        print(
            f"  S{s['order']} {s['id']}: zoom={s['zoom_box']} (cw/W={cw_frac:.3f} <= {cap:.2f} {status}), "
            f"{len(s['sub_items'])} sub_items"
        )


if __name__ == "__main__":
    main()
