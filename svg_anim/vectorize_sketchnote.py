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

"""Pixel-locked hierarchical SVG vectorizer for sketchnote animations.

Extracts:
1. Paper background from blank_4k_<slug>.jpg (+ subtle tone for cream paper).
2. Crisp C1 Bezier ink contours from bw_4k_<slug>.jpg (min_area >= 4, tol=0.75 at 4K)
   with real ink color sampled from upscaled_4k_<slug>.jpg (preserving cool-slate
   un-outlined text and rescued white digits inside dark badges).
3. All chromatic & shadow fills from upscaled_4k_<slug>.jpg, tucked 2px under
   adjacent ink (never into blank paper), with k-means cel-shading splitting for
   high-variance (>28 RGB deviation) components.
4. Semantic assignment to sections (via polygon_1920) and sub_items (via smallest
   containing bbox_1920), ordered naturally (text lines y-band LTR, arrows
   tail-to-head, banners/callouts outer contour before interior text).
5. Dual-fidelity grouped reveal masks (2 <mask> elements per section) with
   skeleton+EDT ink strokes and zero-bleed PCA marker-sweep fill strokes.
6. Self-check rasterization via resvg-py verifying reveal coverage >= 99.5% and
   SSIM vs downscaled upscaled_4k_<slug>.jpg.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import mimetypes
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import resvg_py
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.metrics import structural_similarity as ssim

from stroke_tracer import (
    fmt_num,
    mask_to_svg_path_d,
    rgb_to_hex,
    trace_fill_strokes,
    trace_ink_strokes,
)


def _point_in_poly(x: float, y: float, poly: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test in 1920x1080 space."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _dist_to_poly(x: float, y: float, poly: list[list[float]]) -> float:
    """Minimum Euclidean distance from point (x, y) to polygon edges."""
    if _point_in_poly(x, y, poly):
        return 0.0
    best = 1e18
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom < 1e-12:
            d = math.hypot(x - ax, y - ay)
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / denom))
            d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if d < best:
            best = d
    return best


def _bbox_overlap_area(b1: tuple[float, float, float, float], b2: list[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _dist_to_bbox(cx: float, cy: float, bbox: list[float]) -> float:
    x, y, w, h = bbox
    dx = max(x - cx, 0.0, cx - (x + w))
    dy = max(y - cy, 0.0, cy - (y + h))
    return math.hypot(dx, dy)


def _build_section_id_map_4k(
    sections: list[dict[str, Any]],
    w_img: int,
    h_img: int,
    out_scale: float,
) -> np.ndarray:
    """Rasterize section polygons into an int16 (h_img, w_img) map of section indices (0..N-1)."""
    sec_map = np.full((h_img, w_img), -1, dtype=np.int16)
    for idx, sec in enumerate(sections):
        pts = np.round(np.array(sec["polygon_1920"], dtype=np.float32) / out_scale).astype(np.int32)
        cv2.fillPoly(sec_map, [pts], idx)
    missing = sec_map < 0
    if np.any(missing):
        _, indices = distance_transform_edt(missing, return_indices=True)
        sec_map[missing] = sec_map[indices[0][missing], indices[1][missing]]
    return sec_map


def _split_mask_by_sections(
    fg_mask: np.ndarray,
    sec_id_slice: np.ndarray,
    min_piece_px: int = 400,
    min_piece_frac: float = 0.08,
) -> list[tuple[int, np.ndarray, np.ndarray]] | None:
    """Split a large connected component across section boundaries when >= 2 major sections are spanned.

    Returns a list of (sec_idx, exact_mask, seam_dilated_mask) tuples, or None if no split needed.
    """
    fg = fg_mask > 0
    total = int(fg.sum())
    if total < min_piece_px * 2:
        return None
    sec_vals = sec_id_slice[fg]
    uniq, counts = np.unique(sec_vals, return_counts=True)
    if len(uniq) < 2:
        return None
    thresh = max(min_piece_px, int(min_piece_frac * total))
    major_secs = [int(s) for s, c in zip(uniq, counts) if int(c) >= thresh or int(c) >= 800]
    if len(major_secs) < 2:
        return None

    is_major = np.isin(sec_id_slice, major_secs)
    assigned = sec_id_slice.copy()
    minor_fg = fg & (~is_major)
    if np.any(minor_fg):
        # Assign minor-section pixels to nearest major-section pixel inside fg
        seed_invalid = (~is_major) | (~fg)
        _, indices = distance_transform_edt(seed_invalid, return_indices=True)
        assigned[minor_fg] = sec_id_slice[indices[0][minor_fg], indices[1][minor_fg]]

    k3 = np.ones((3, 3), np.uint8)
    pieces: list[tuple[int, np.ndarray, np.ndarray]] = []
    for s_idx in sorted(major_secs):
        exact = fg & (assigned == s_idx)
        if not np.any(exact):
            continue
        seam_dil = fg & (cv2.dilate(exact.astype(np.uint8), k3) > 0)
        pieces.append((s_idx, exact, seam_dil))
    return pieces if len(pieces) >= 2 else None


def assign_section(
    cx_1920: float,
    cy_1920: float,
    bbox_1920: tuple[float, float, float, float],
    sec_masks_small: list[np.ndarray],
    sections: list[dict[str, Any]],
    small_scale: float,
) -> int:
    """Assign component to owning section index (0..N-1) with zero leaks."""
    # 1. Check majority pixel overlap on 1/4-res section polygon masks
    bx, by, bw, bh = bbox_1920
    sx0 = max(0, int(math.floor(bx * small_scale)))
    sy0 = max(0, int(math.floor(by * small_scale)))
    sx1 = min(sec_masks_small[0].shape[1], max(sx0 + 1, int(math.ceil((bx + bw) * small_scale))))
    sy1 = min(sec_masks_small[0].shape[0], max(sy0 + 1, int(math.ceil((by + bh) * small_scale))))

    # Check exact centroid in polygon first
    in_polys = [
        idx
        for idx, sec in enumerate(sections)
        if _point_in_poly(cx_1920, cy_1920, sec["polygon_1920"])
    ]
    if len(in_polys) == 1:
        return in_polys[0]
    if len(in_polys) > 1:
        # Overlapping boundary: choose one with largest bbox overlap in small mask
        best_idx = in_polys[0]
        best_cnt = -1
        for idx in in_polys:
            cnt = int(sec_masks_small[idx][sy0:sy1, sx0:sx1].sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_idx = idx
        return best_idx

    # 2. Centroid outside polygons: check mask overlap, then minimum edge distance
    best_overlap_idx = -1
    best_overlap_cnt = 0
    for idx, m_s in enumerate(sec_masks_small):
        cnt = int(m_s[sy0:sy1, sx0:sx1].sum())
        if cnt > best_overlap_cnt:
            best_overlap_cnt = cnt
            best_overlap_idx = idx
    if best_overlap_idx >= 0 and best_overlap_cnt > 0:
        return best_overlap_idx

    best_idx = 0
    best_dist = 1e18
    for idx, sec in enumerate(sections):
        d = _dist_to_poly(cx_1920, cy_1920, sec["polygon_1920"])
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


_KIND_PRIORITY = {
    "text_block": 0,
    "heading": 0,
    "bullet": 0,
    "icon": 1,
    "callout": 2,
    "banner": 2,
    "arrow": 3,
    "divider": 3,
}


_STRUCTURAL_PRIORITY = {
    "divider": 0,
    "banner": 1,
    "callout": 2,
    "icon": 3,
    "text_block": 4,
    "heading": 4,
    "bullet": 4,
}


def assign_sub_item(
    cx_1920: float,
    cy_1920: float,
    bbox_1920: tuple[float, float, float, float],
    sub_items: list[dict[str, Any]],
    area_4k: int = 0,
) -> int:
    """Assign component to owning sub_item index within its section.

    When multiple sub_items enclose a glyph/component, prioritizes
    text_block/heading/bullet > icon > callout/banner > arrow/divider, and
    prevents small interior text blocks from stealing large structural frames.
    """
    if not sub_items:
        return 0

    bw, bh = bbox_1920[2], bbox_1920[3]
    comp_area = max(1.0, bw * bh)
    is_glyph = bw < 95.0 and bh < 95.0 and area_4k < 15000

    containing: list[tuple[int, float, float, int]] = []
    for idx, sub in enumerate(sub_items):
        x, y, w, h = sub["bbox_1920"]
        if (x - 2.0) <= cx_1920 <= (x + w + 2.0) and (y - 2.0) <= cy_1920 <= (y + h + 2.0):
            ov = _bbox_overlap_area(bbox_1920, sub["bbox_1920"])
            contain_frac = ov / comp_area
            if contain_frac >= 0.70:
                prio = _KIND_PRIORITY.get(sub.get("kind", "text_block"), 2) if is_glyph else 0
                containing.append((prio, -round(contain_frac, 2), w * h, idx))

    if containing:
        containing.sort()
        return containing[0][3]

    # Fallback 1: largest bbox overlap ratio (preferring text_block/heading for glyphs,
    # and structural sub-items for oversized frames/borders)
    best_ov_idx = -1
    best_ov_key = (99, 0.0)
    is_large_structural = (not is_glyph) and max(bw, bh) >= 120.0
    for idx, sub in enumerate(sub_items):
        ov = _bbox_overlap_area(bbox_1920, sub["bbox_1920"])
        if ov > 0:
            sub_area = max(1.0, sub["bbox_1920"][2] * sub["bbox_1920"][3])
            ov_comp = ov / comp_area
            if is_large_structural:
                sprio = _STRUCTURAL_PRIORITY.get(sub.get("kind", "text_block"), 4)
                score = ov_comp + 0.1 * (ov / sub_area)
                cand_key = (sprio if ov_comp >= 0.4 else 10 + sprio, -score)
            else:
                prio = (
                    _KIND_PRIORITY.get(sub.get("kind", "text_block"), 2)
                    if (is_glyph and ov_comp >= 0.5)
                    else 0
                )
                score = ov_comp + 0.2 * (ov / sub_area)
                cand_key = (prio, -score)
            if best_ov_idx < 0 or cand_key < best_ov_key:
                best_ov_key = cand_key
                best_ov_idx = idx
    if best_ov_idx >= 0:
        return best_ov_idx

    # Fallback 2: nearest sub_item bbox edge
    best_idx = 0
    best_d = 1e18
    for idx, sub in enumerate(sub_items):
        d = _dist_to_bbox(cx_1920, cy_1920, sub["bbox_1920"])
        if d < best_d:
            best_d = d
            best_idx = idx
    return best_idx


def _cluster_text_lines_ltr(comps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster glyphs into horizontal reading lines (top-to-bottom) and sort strictly LTR.

    Separates oversized structural frames (drawn first), separates core glyphs from small
    diacritics/punctuation (`i`-dots, periods, commas, apostrophes, hyphens, colons),
    clusters core glyphs by vertical-span overlap, attaches vertical diacritics directly
    after their parent core glyph, and sorts inline punctuation left-to-right within the
    nearest line.
    """
    if len(comps) <= 1:
        return comps

    glyph_hs = sorted(c["bbox_1920"][3] for c in comps if c["bbox_1920"][3] < 120.0)
    hs = glyph_hs if glyph_hs else sorted(c["bbox_1920"][3] for c in comps)
    p75_h = hs[min(len(hs) - 1, int(0.75 * (len(hs) - 1)))]
    core_thresh = max(6.0, 0.45 * p75_h)

    structural_frames: list[dict[str, Any]] = []
    normal_glyphs: list[dict[str, Any]] = []
    small_marks: list[dict[str, Any]] = []
    for c in comps:
        _, _, gw, gh = c["bbox_1920"]
        if gw > 4.5 * p75_h or gh > 2.5 * p75_h:
            structural_frames.append(c)
        elif gh >= core_thresh:
            normal_glyphs.append(c)
        else:
            small_marks.append(c)

    if not normal_glyphs:
        if structural_frames:
            core_glyphs = list(structural_frames)
            structural_frames = []
        else:
            core_glyphs = list(comps)
            small_marks = []
    else:
        core_glyphs = normal_glyphs

    structural_frames.sort(key=lambda c: (-c["area"], c["bbox_1920"][1], c["bbox_1920"][0]))

    # Sort core glyphs by vertical midpoint and cluster via vertical-span overlap
    core_by_y = sorted(core_glyphs, key=lambda c: c["bbox_1920"][1] + 0.5 * c["bbox_1920"][3])
    lines: list[dict[str, Any]] = []
    for c in core_by_y:
        _, cy0, _, ch = c["bbox_1920"]
        cy1 = cy0 + ch
        ymid = cy0 + 0.5 * ch
        placed = False
        best_line = None
        best_dist = 1e18
        for ln in lines:
            ly0, ly1 = ln["y0"], ln["y1"]
            lh = max(1.0, ly1 - ly0)
            lymid = 0.5 * (ly0 + ly1)
            ov = min(cy1, ly1) - max(cy0, ly0)
            matches = (ov >= 0.35 * min(ch, lh)) or (abs(ymid - lymid) <= 0.48 * max(ch, lh))
            if matches:
                d = abs(ymid - lymid)
                if d < best_dist:
                    best_dist = d
                    best_line = ln
        if best_line is not None:
            best_line["items"].append(c)
            y0s = sorted(x["bbox_1920"][1] for x in best_line["items"])
            y1s = sorted(x["bbox_1920"][1] + x["bbox_1920"][3] for x in best_line["items"])
            mid_i = len(y0s) // 2
            best_line["y0"] = y0s[mid_i]
            best_line["y1"] = y1s[mid_i]
            placed = True
        if not placed:
            lines.append({"items": [c], "y0": cy0, "y1": cy1})

    for ln in lines:
        ln["ymid"] = 0.5 * (ln["y0"] + ln["y1"])
    lines.sort(key=lambda ln: ln["ymid"])

    # Attach small diacritics strictly above/underneath a core glyph directly after that parent;
    # assign inline punctuation (e.g. commas, periods) to the nearest line for LTR sorting.
    attached_map: dict[int, list[dict[str, Any]]] = {}
    for s in small_marks:
        sx0, sy0, sw, sh = s["bbox_1920"]
        sx1, sy1 = sx0 + sw, sy0 + sh
        s_xc = sx0 + 0.5 * sw
        s_yc = sy0 + 0.5 * sh

        best_parent = None
        best_score = (1e18, 1e18)
        for g in core_glyphs:
            gx0, gy0, gw, gh = g["bbox_1920"]
            gx1, gy1 = gx0 + gw, gy0 + gh
            if (gx0 - 1.5) <= s_xc <= (gx1 + 1.5):
                is_above = sy1 <= gy0 + 0.35 * gh
                is_below = (sy0 >= gy1 - 0.35 * gh) and (gx0 <= s_xc <= gx1)
                if is_above or is_below:
                    v_gap = max(0.0, gy0 - sy1, sy0 - gy1)
                    if v_gap <= 0.65 * gh:
                        score = (v_gap, abs(s_xc - (gx0 + 0.5 * gw)))
                        if score < best_score:
                            best_score = score
                            best_parent = g

        if best_parent is not None:
            attached_map.setdefault(id(best_parent), []).append(s)
        else:
            nearest_ln = min(lines, key=lambda ln: abs(s_yc - ln["ymid"]))
            nearest_ln["items"].append(s)

    ordered: list[dict[str, Any]] = list(structural_frames)
    for ln in lines:
        ln["items"].sort(key=lambda c: (c["bbox_1920"][0], c["bbox_1920"][1]))
        for item in ln["items"]:
            ordered.append(item)
            diacritics = attached_map.get(id(item))
            if diacritics:
                diacritics.sort(key=lambda d: (d["bbox_1920"][1], d["bbox_1920"][0]))
                ordered.extend(diacritics)
    return ordered


def order_components_in_sub_item(
    comps: list[dict[str, Any]],
    sub_item: dict[str, Any],
) -> list[dict[str, Any]]:
    """Order ink or fill components naturally within a single sub_item."""
    if len(comps) <= 1:
        return comps

    kind = sub_item.get("kind", "text_block")
    draw_dir = sub_item.get("draw_dir", "ltr")
    sub_x, sub_y, sub_w, sub_h = sub_item["bbox_1920"]

    # For arrows with arrow_from -> arrow_to, order strictly tail-to-head
    if draw_dir == "tail_to_head" and "arrow_from" in sub_item and "arrow_to" in sub_item:
        ax, ay = sub_item["arrow_from"]
        bx, by = sub_item["arrow_to"]
        vx, vy = bx - ax, by - ay
        nrm = math.hypot(vx, vy)
        if nrm > 1e-6:
            ux, uy = vx / nrm, vy / nrm
            return sorted(comps, key=lambda c: c["cx"] * ux + c["cy"] * uy)

    # For banners/callouts/icons: place outer contour/frame components BEFORE interior text/details
    outer_comps: list[dict[str, Any]] = []
    inner_comps: list[dict[str, Any]] = []
    if kind in ("banner", "callout", "icon"):
        max_area = max(c["area"] for c in comps)
        for c in comps:
            _, _, cw, ch = c["bbox_1920"]
            is_outer = (
                (kind in ("banner", "callout") and (cw > 0.45 * sub_w or ch > 0.55 * sub_h))
                or (c["area"] > 0.35 * max_area and cw > 35.0 and ch > 25.0)
            )
            if is_outer:
                outer_comps.append(c)
            else:
                inner_comps.append(c)
    else:
        inner_comps = list(comps)

    outer_comps.sort(key=lambda c: (-c["area"], c["bbox_1920"][1], c["bbox_1920"][0]))

    if inner_comps:
        hs_inner = sorted(c["bbox_1920"][3] for c in inner_comps)
        med_h_inner = hs_inner[len(hs_inner) // 2]
        is_text_like = (
            kind in ("text_block", "heading", "bullet", "callout", "banner")
            or (len(inner_comps) >= 4 and med_h_inner < 40.0)
        )
        if draw_dir == "ttb" and not is_text_like:
            inner_comps.sort(key=lambda c: (c["cy"], c["cx"]))
        else:
            inner_comps = _cluster_text_lines_ltr(inner_comps)

    return outer_comps + inner_comps


def extract_ink_components(
    u_rgb: np.ndarray,
    bw_rgb: np.ndarray,
    paper_rgb_blank: np.ndarray,
    out_scale: float = 0.5,
    min_area: int = 4,
    sec_id_map_4k: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Extract crisp C1 Bezier ink components directly from full-4K upscaled_4k.

    Returns (ink_components, white_overlay_components, valid_ink_mask, white_badge_mask).
    - True dark ink: (u_lum < 62 & u_chroma < 45) plus thin neutral strokes (u_lum < 118 & u_chroma < 28, max_edt <= 4.5).
    - Un-outlined chromatic ink: cool slate/blue strokes ((B-R)>=18, (G-R)<42, u_lum<168) with <30% dark perimeter touch.
    - Enclosed white-on-dark badge glyphs (1..6, 1..2): emitted BOTH as 1px-eroded dark contours in Stage A
      (_ink) AND full-width crisp #ffffff contours in Stage B (_white_overlays masked by fill mask).
    """
    h_img, w_img = u_rgb.shape[:2]

    near_blank = np.linalg.norm(u_rgb - paper_rgb_blank, axis=2) < 28.0
    u_paper = (
        np.median(u_rgb[near_blank], axis=0).astype(np.float32)
        if int(near_blank.sum()) > 1000
        else paper_rgb_blank.astype(np.float32)
    )

    u_lum = 0.299 * u_rgb[:, :, 0] + 0.587 * u_rgb[:, :, 1] + 0.114 * u_rgb[:, :, 2]
    u_chroma = np.max(u_rgb, axis=2) - np.min(u_rgb, axis=2)
    u_bmr = u_rgb[:, :, 2] - u_rgb[:, :, 0]

    # 1. Direct full-4K true dark ink (including deep navy title lettering, excluding cool-blue halos)
    #    + thin neutral dark strokes
    true_dark = (
        ((u_lum < 62.0) & (u_chroma < 45.0)) | ((u_lum < 52.0) & (u_chroma < 75.0))
    ) & (~((u_bmr >= 20.0) & (u_lum >= 53.0)))
    neutral_cand = (
        (u_lum < 118.0) & (u_chroma < 28.0) & (~true_dark) & (u_bmr < 18.0)
    ).astype(np.uint8)
    edt_n = distance_transform_edt(neutral_cand)
    n_nc, lbl_nc, stats_nc, _ = cv2.connectedComponentsWithStats(neutral_cand, connectivity=8)
    dark_ink = true_dark.copy()
    for cid in range(1, n_nc):
        if int(stats_nc[cid, cv2.CC_STAT_AREA]) < 2:
            continue
        x, y, w, h, _ = [int(v) for v in stats_nc[cid]]
        m = lbl_nc[y : y + h, x : x + w] == cid
        if float(edt_n[y : y + h, x : x + w][m].max()) <= 4.5:
            dark_ink[y : y + h, x : x + w][m] = True

    alpha_dark_u = np.clip((185.0 - u_lum) / 130.0, 0.0, 1.0).astype(np.float32)

    # Canonical dark pen color
    dark_global = dark_ink & (u_lum < 75.0) & (u_chroma < 35.0)
    canonical_dark = (
        np.median(u_rgb[dark_global], axis=0)
        if int(dark_global.sum()) >= 100
        else np.array([23.0, 30.0, 48.0], dtype=np.float32)
    )
    canonical_dark_hex = rgb_to_hex(canonical_dark)

    # 2. Un-outlined chromatic ink (e.g. (AX), PROPENSITY, EFFICACY, DevAx, Vendor Lock-In)
    k3 = np.ones((3, 3), np.uint8)
    dk_dil = cv2.dilate(dark_ink.astype(np.uint8), k3) > 0
    cool_cand = (
        (u_rgb[:, :, 2] - u_rgb[:, :, 0] >= 18.0)
        & (u_rgb[:, :, 1] - u_rgb[:, :, 0] < 42.0)
        & (u_lum < 168.0)
        & (~dark_ink)
    ).astype(np.uint8)
    n_k, lbl_k, stats_k, _ = cv2.connectedComponentsWithStats(cool_cand, connectivity=8)
    cool_ink_mask = np.zeros((h_img, w_img), dtype=bool)
    cool_records: list[tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_k):
        area = int(stats_k[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h, _ = [int(v) for v in stats_k[cid]]
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w_img, x + w + 1), min(h_img, y + h + 1)
        m = lbl_k[y0:y1, x0:x1] == cid
        perim = (cv2.dilate(m.astype(np.uint8), k3) > 0) & (~m)
        touch = float(dk_dil[y0:y1, x0:x1][perim].mean()) if perim.any() else 0.0
        if touch < 0.30 and float(distance_transform_edt(m).max()) <= 28.0:
            cool_ink_mask[y0:y1, x0:x1][m] = True
            cool_records.append((cid, area, x, y, w, h))

    ink_mask_all = dark_ink | cool_ink_mask

    # 3. Detect enclosed white-on-dark badge glyphs (1..6 in sec_06, 1..2 in sec_04) FIRST
    #    so we can suppress any tiny dark halo flecks around them before emitting dark ink.
    white_cand = ((u_lum > 168.0) & (u_chroma < 42.0)).astype(np.uint8)
    dark_chrom_fill = (u_lum < 125.0) & (u_chroma >= 35.0) & (~ink_mask_all)
    n_w, lbl_w, stats_w, centroids_w = cv2.connectedComponentsWithStats(white_cand, connectivity=8)
    k9_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    white_badge_mask = np.zeros((h_img, w_img), dtype=np.uint8)

    valid_ink_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    components: list[dict[str, Any]] = []
    white_overlays: list[dict[str, Any]] = []

    for cid in range(1, n_w):
        area = int(stats_w[cid, cv2.CC_STAT_AREA])
        if area < 260 or area > 20000:
            continue
        x, y, w, h, _ = [int(v) for v in stats_w[cid]]
        if max(w, h) < 24:
            continue
        x0, y0 = max(0, x - 5), max(0, y - 5)
        x1, y1 = min(w_img, x + w + 5), min(h_img, y + h + 5)
        m = lbl_w[y0:y1, x0:x1] == cid
        ring = (cv2.dilate(m.astype(np.uint8), k9_ell) > 0) & (~(cv2.dilate(m.astype(np.uint8), k3) > 0))
        if not ring.any():
            continue
        dc_ring = dark_chrom_fill[y0:y1, x0:x1]
        di_ring = dark_ink[y0:y1, x0:x1]
        f_dc = float(dc_ring[ring].mean())
        f_both = float((dc_ring | di_ring)[ring].mean())
        if f_dc < 0.50 or f_both < 0.72:
            continue

        badge_px = u_rgb[y0:y1, x0:x1][ring & dc_ring]
        badge_rgb = np.median(badge_px, axis=0)
        er_w = cv2.erode(m.astype(np.uint8), k3) > 0
        white_px = u_rgb[y0:y1, x0:x1][er_w if int(er_w.sum()) >= 8 else m]
        white_rgb = np.percentile(white_px, 75, axis=0)
        white_hex = "#ffffff" if float(np.mean(white_rgb)) >= 235.0 else rgb_to_hex(white_rgb)

        # Sub-pixel unmixing directly against surrounding badge_rgb
        vec_w = white_rgb - badge_rgb
        denom_w = float(np.dot(vec_w, vec_w)) + 1e-6
        alpha_w = np.clip(
            np.sum((u_rgb[y0:y1, x0:x1] - badge_rgb) * vec_w, axis=2) / denom_w, 0.0, 1.0
        ).astype(np.float32)
        m_dil = cv2.dilate(m.astype(np.uint8), k3) > 0
        alpha_w = alpha_w * m_dil

        # Stage B: full-width crisp #ffffff contour
        d_white, _, holes_w = mask_to_svg_path_d(
            alpha_w,
            x_off=x0,
            y_off=y0,
            tol=0.70,
            line_tol=0.45,
            out_scale=out_scale,
            decimals=1,
            min_contour_len=4,
            sigma=0.9,
        )
        if not d_white:
            continue

        # Stage A: bold, solid dark contour slightly inset (alpha_w >= 0.62) inside _ink
        # so Stage A displays crisp solid dark ①..⑥ while Stage B's #ffffff covers it cleanly.
        w_bin = (alpha_w >= 0.50).astype(np.uint8)
        alpha_er = np.clip((alpha_w - 0.24) / 0.76, 0.0, 1.0).astype(np.float32)
        d_dark_a, _, holes_a = mask_to_svg_path_d(
            alpha_er,
            x_off=x0,
            y_off=y0,
            tol=0.70,
            line_tol=0.45,
            out_scale=out_scale,
            decimals=1,
            min_contour_len=4,
            sigma=0.9,
        )
        if not d_dark_a:
            d_dark_a, holes_a = d_white, holes_w

        white_badge_mask[y0:y1, x0:x1][m] = 1
        valid_ink_mask[y0:y1, x0:x1][w_bin > 0] = 1

        cx_4k, cy_4k = float(centroids_w[cid][0]), float(centroids_w[cid][1])
        bbox_1920 = (x * out_scale, y * out_scale, w * out_scale, h * out_scale)

        components.append(
            {
                "cid": 200000 + cid,
                "kind": "ink",
                "ink_kind": "badge_stage_a",
                "d": d_dark_a,
                "fill": canonical_dark_hex,
                "has_holes": holes_a,
                "area": area,
                "bbox_4k": (x, y, w, h),
                "bbox_1920": bbox_1920,
                "cx": cx_4k * out_scale,
                "cy": cy_4k * out_scale,
                "local_mask": w_bin,
                "x0": x0,
                "y0": y0,
            }
        )
        white_overlays.append(
            {
                "cid": 300000 + cid,
                "kind": "white_overlay",
                "d": d_white,
                "fill": white_hex,
                "has_holes": holes_w,
                "area": area,
                "bbox_4k": (x, y, w, h),
                "bbox_1920": bbox_1920,
                "cx": cx_4k * out_scale,
                "cy": cy_4k * out_scale,
            }
        )

    white_dil_9 = cv2.dilate(white_badge_mask, k9_ell) > 0

    # 4. Emit dark ink components (suppressing tiny halo flecks inside white_dil_9)
    n_dk, lbl_dk, stats_dk, centroids_dk = cv2.connectedComponentsWithStats(
        dark_ink.astype(np.uint8), connectivity=8
    )
    for cid in range(1, n_dk):
        area = int(stats_dk[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h, _ = [int(v) for v in stats_dk[cid]]
        cmask = lbl_dk[y : y + h, x : x + w] == cid
        if area < 1200 and np.any(white_badge_mask):
            if float(white_dil_9[y : y + h, x : x + w][cmask].mean()) >= 0.50:
                continue
        px_all = u_rgb[y : y + h, x : x + w][cmask]
        q25 = np.percentile(px_all, 25, axis=0)
        q25_lum = float(0.299 * q25[0] + 0.587 * q25[1] + 0.114 * q25[2])
        if q25_lum < 60.0 and float(np.linalg.norm(q25 - canonical_dark)) < 25.0:
            color_rgb = canonical_dark
        else:
            color_rgb = q25

        valid_ink_mask[y : y + h, x : x + w][cmask] = 1
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(w_img, x + w + 2), min(h_img, y + h + 2)
        local_cmask = (lbl_dk[y0:y1, x0:x1] == cid).astype(np.uint8)
        alpha_src = alpha_dark_u[y0:y1, x0:x1]

        split_pieces = (
            _split_mask_by_sections(local_cmask > 0, sec_id_map_4k[y0:y1, x0:x1])
            if (sec_id_map_4k is not None and max(w, h) >= 300)
            else None
        )
        if split_pieces is not None:
            lw, lh = x1 - x0, y1 - y0
            for s_idx, exact_p, seam_dil_p in split_pieces:
                eys, exs = np.where(exact_p)
                sys_p, sxs_p = np.where(seam_dil_p)
                if len(exs) == 0 or len(sxs_p) == 0:
                    continue
                px0 = max(0, int(sxs_p.min()) - 2)
                py0 = max(0, int(sys_p.min()) - 2)
                px1 = min(lw, int(sxs_p.max()) + 3)
                py1 = min(lh, int(sys_p.max()) + 3)

                piece_mask = seam_dil_p[py0:py1, px0:px1].astype(np.uint8)
                piece_dil = cv2.dilate(piece_mask, k3) > 0
                alpha_crop = alpha_src[py0:py1, px0:px1]
                piece_alpha = np.where(
                    piece_mask > 0, np.maximum(alpha_crop, 0.58), alpha_crop * piece_dil
                )
                d_str, _, has_holes = mask_to_svg_path_d(
                    piece_alpha,
                    x_off=x0 + px0,
                    y_off=y0 + py0,
                    tol=0.75,
                    line_tol=0.50,
                    out_scale=out_scale,
                    decimals=1,
                    min_contour_len=4,
                    sigma=1.0,
                )
                if not d_str:
                    continue
                bx0 = x0 + int(exs.min())
                by0 = y0 + int(eys.min())
                bw_p = int(exs.max() - exs.min() + 1)
                bh_p = int(eys.max() - eys.min() + 1)
                cx_4k = x0 + float(exs.mean())
                cy_4k = y0 + float(eys.mean())
                components.append(
                    {
                        "cid": cid * 100 + s_idx,
                        "kind": "ink",
                        "ink_kind": "dark",
                        "d": d_str,
                        "fill": rgb_to_hex(color_rgb),
                        "has_holes": has_holes,
                        "area": int(exact_p.sum()),
                        "bbox_4k": (bx0, by0, bw_p, bh_p),
                        "bbox_1920": (
                            bx0 * out_scale,
                            by0 * out_scale,
                            bw_p * out_scale,
                            bh_p * out_scale,
                        ),
                        "cx": cx_4k * out_scale,
                        "cy": cy_4k * out_scale,
                        "local_mask": piece_mask,
                        "x0": x0 + px0,
                        "y0": y0 + py0,
                        "forced_section_idx": s_idx,
                    }
                )
            continue

        local_dil = cv2.dilate(local_cmask, k3) > 0
        local_alpha = np.where(
            local_cmask > 0, np.maximum(alpha_src, 0.58), alpha_src * local_dil
        )
        d_str, _, has_holes = mask_to_svg_path_d(
            local_alpha,
            x_off=x0,
            y_off=y0,
            tol=0.75,
            line_tol=0.50,
            out_scale=out_scale,
            decimals=1,
            min_contour_len=4,
            sigma=1.0,
        )
        if not d_str:
            continue
        cx_4k, cy_4k = float(centroids_dk[cid][0]), float(centroids_dk[cid][1])
        components.append(
            {
                "cid": cid,
                "kind": "ink",
                "ink_kind": "dark",
                "d": d_str,
                "fill": rgb_to_hex(color_rgb),
                "has_holes": has_holes,
                "area": area,
                "bbox_4k": (x, y, w, h),
                "bbox_1920": (x * out_scale, y * out_scale, w * out_scale, h * out_scale),
                "cx": cx_4k * out_scale,
                "cy": cy_4k * out_scale,
                "local_mask": local_cmask,
                "x0": x0,
                "y0": y0,
            }
        )

    # 5. Emit un-outlined chromatic ink components (sub-pixel unmixed against u_paper)
    n_ck, lbl_ck, stats_ck, centroids_ck = cv2.connectedComponentsWithStats(
        cool_ink_mask.astype(np.uint8), connectivity=8
    )
    for cid in range(1, n_ck):
        area = int(stats_ck[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h, _ = [int(v) for v in stats_ck[cid]]
        cmask = lbl_ck[y : y + h, x : x + w] == cid
        er = cv2.erode(cmask.astype(np.uint8), k3) > 0
        px_u = u_rgb[y : y + h, x : x + w][er if int(er.sum()) >= 4 else cmask]
        med_rgb = np.median(px_u, axis=0)
        med_lum = float(0.299 * med_rgb[0] + 0.587 * med_rgb[1] + 0.114 * med_rgb[2])
        if (w == 1 or h == 1) and med_lum > 135.0:
            continue

        valid_ink_mask[y : y + h, x : x + w][cmask] = 1
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(w_img, x + w + 2), min(h_img, y + h + 2)
        local_cmask = (lbl_ck[y0:y1, x0:x1] == cid).astype(np.uint8)
        local_dil = cv2.dilate(local_cmask, k3) > 0
        vec_c = med_rgb - u_paper
        denom_c = float(np.dot(vec_c, vec_c)) + 1e-6
        alpha_c = np.clip(
            np.sum((u_rgb[y0:y1, x0:x1] - u_paper) * vec_c, axis=2) / denom_c, 0.0, 1.0
        ).astype(np.float32)
        local_alpha = np.where(
            local_cmask > 0, np.maximum(alpha_c, 0.58), alpha_c * local_dil
        )
        d_str, _, has_holes = mask_to_svg_path_d(
            local_alpha,
            x_off=x0,
            y_off=y0,
            tol=0.75,
            line_tol=0.50,
            out_scale=out_scale,
            decimals=1,
            min_contour_len=4,
            sigma=1.0,
        )
        if not d_str:
            continue
        cx_4k, cy_4k = float(centroids_ck[cid][0]), float(centroids_ck[cid][1])
        components.append(
            {
                "cid": 100000 + cid,
                "kind": "ink",
                "ink_kind": "chromatic_ink",
                "d": d_str,
                "fill": rgb_to_hex(med_rgb),
                "has_holes": has_holes,
                "area": area,
                "bbox_4k": (x, y, w, h),
                "bbox_1920": (x * out_scale, y * out_scale, w * out_scale, h * out_scale),
                "cx": cx_4k * out_scale,
                "cy": cy_4k * out_scale,
                "local_mask": local_cmask,
                "x0": x0,
                "y0": y0,
            }
        )

    return components, white_overlays, valid_ink_mask, white_badge_mask


def _split_cel_subregions(
    u_rgb: np.ndarray,
    cmask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a high-variance fill component into cel-shaded sub-regions via k-means."""
    crop_rgb = u_rgb[y0:y1, x0:x1]
    k3 = np.ones((3, 3), np.uint8)
    core = (cv2.erode(cmask.astype(np.uint8), k3) > 0)
    if int(core.sum()) < 25:
        core = cmask

    core_px = crop_rgb[core].astype(np.float32)
    med = np.median(core_px, axis=0)
    devs = np.linalg.norm(core_px - med, axis=1)
    if float(np.percentile(devs, 85)) <= 28.0 or len(core_px) < 40:
        return [(cmask, med)]

    # Try K=2..5 until internal p85 deviation drops <= 26.0
    best_labels_full = None
    best_centers = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)

    for k in range(2, 6):
        if len(core_px) < k * 15:
            break
        # Subsample core pixels if huge for blazing kmeans speed
        if len(core_px) > 12000:
            step = len(core_px) // 12000
            sample_px = core_px[::step]
        else:
            sample_px = core_px
        _, _, centers = cv2.kmeans(
            sample_px, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        # Assign all pixels of cmask to nearest cluster center
        all_px = crop_rgb[cmask].astype(np.float32)
        dists = np.linalg.norm(all_px[:, None, :] - centers[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(all_px)), assign]
        p85 = float(np.percentile(min_d, 85))
        best_labels_full = assign
        best_centers = centers
        if p85 <= 26.0:
            break

    if best_labels_full is None or best_centers is None:
        return [(cmask, med)]

    # Build per-cluster masks and remove tiny speckles (< 24px -> absorb into largest adjacent)
    label_grid = np.full(cmask.shape, -1, dtype=np.int32)
    label_grid[cmask] = best_labels_full

    sub_regions: list[tuple[np.ndarray, np.ndarray]] = []
    valid_grid = np.full(cmask.shape, -1, dtype=np.int32)
    for k_i in range(len(best_centers)):
        sub_m = (label_grid == k_i).astype(np.uint8)
        # Smooth tiny 1px noise via median/opening-closing lightly
        n_s, lbl_s, stats_s, _ = cv2.connectedComponentsWithStats(sub_m, connectivity=8)
        kept_any = False
        for sid in range(1, n_s):
            if stats_s[sid, cv2.CC_STAT_AREA] >= 24:
                valid_grid[lbl_s == sid] = k_i
                kept_any = True
        if not kept_any and int(sub_m.sum()) >= 24:
            valid_grid[sub_m > 0] = k_i

    # Assign any absorbed speckles to nearest valid cluster via distance transform
    orphan = cmask & (valid_grid < 0)
    if np.any(orphan) and np.any(valid_grid >= 0):
        _, nearest_idx = cv2.distanceTransformWithLabels(
            (valid_grid < 0).astype(np.uint8),
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        # Fallback: simple dilation of valid clusters
        for _ in range(4):
            still_orphan = cmask & (valid_grid < 0)
            if not np.any(still_orphan):
                break
            for k_i in range(len(best_centers)):
                dil_k = cv2.dilate((valid_grid == k_i).astype(np.uint8), k3) > 0
                take = still_orphan & dil_k
                valid_grid[take] = k_i

    for k_i in range(len(best_centers)):
        sub_m = valid_grid == k_i
        if int(sub_m.sum()) < 16:
            continue
        sub_core = (cv2.erode(sub_m.astype(np.uint8), k3) > 0)
        px_sub = crop_rgb[sub_core if int(sub_core.sum()) >= 8 else sub_m]
        sub_med = np.median(px_sub, axis=0)
        sub_regions.append((sub_m, sub_med))

    if not sub_regions:
        return [(cmask, med)]
    # Sort largest area first
    sub_regions.sort(key=lambda item: int(item[0].sum()), reverse=True)
    return sub_regions


def extract_fill_components(
    u_rgb: np.ndarray,
    paper_rgb_blank: np.ndarray,
    ink_bin: np.ndarray,
    out_scale: float = 0.5,
    min_area: int = 16,
    white_badge_mask: np.ndarray | None = None,
    sec_id_map_4k: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Extract all chromatic & shadow fills from upscaled_4k, tucked 2px under ink."""
    h_img, w_img = u_rgb.shape[:2]

    # Calibrate actual paper white/cream mode in upscaled_4k (handles cream paper brightness shifts)
    near_blank = np.linalg.norm(u_rgb - paper_rgb_blank, axis=2) < 28.0
    u_paper = (
        np.median(u_rgb[near_blank], axis=0).astype(np.float32)
        if int(near_blank.sum()) > 1000
        else paper_rgb_blank.astype(np.float32)
    )
    u_paper_lum = float(0.299 * u_paper[0] + 0.587 * u_paper[1] + 0.114 * u_paper[2])
    u_paper_chroma = u_paper - float(np.mean(u_paper))

    u_lum = 0.299 * u_rgb[:, :, 0] + 0.587 * u_rgb[:, :, 1] + 0.114 * u_rgb[:, :, 2]
    dist_p = np.linalg.norm(u_rgb - u_paper, axis=2)
    u_chroma_vec = u_rgb - np.mean(u_rgb, axis=2, keepdims=True)
    chroma_diff = np.linalg.norm(u_chroma_vec - u_paper_chroma, axis=2)
    lum_drop = u_paper_lum - u_lum

    # Candidate fill pixels: chromatic OR notably darker/different from paper, excluding ink & white badge glyphs.
    near_ink_1px = cv2.dilate(ink_bin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_ink_2px = cv2.dilate(ink_bin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    wb_zero = (white_badge_mask == 0) if white_badge_mask is not None else True
    is_fill_cand = (
        ((chroma_diff > 15.0) | (dist_p > 22.0) | (lum_drop > 18.0))
        & (ink_bin == 0)
        & wb_zero
    )
    fill_u8 = is_fill_cand.astype(np.uint8)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fill_u8, connectivity=8)

    k5_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 2px radius dilation
    k3 = np.ones((3, 3), np.uint8)
    components: list[dict[str, Any]] = []

    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h, _ = [int(v) for v in stats[cid]]
        x0 = max(0, x - 4)
        y0 = max(0, y - 4)
        x1 = min(w_img, x + w + 4)
        y1 = min(h_img, y + h + 4)

        cmask = lbl[y0:y1, x0:x1] == cid
        local_ink = ink_bin[y0:y1, x0:x1] > 0
        local_white = (
            (white_badge_mask[y0:y1, x0:x1] > 0)
            if white_badge_mask is not None
            else np.zeros_like(local_ink, dtype=bool)
        )
        # Reject pure 1px/2px neutral black-on-paper AA halos
        outside_1px = cmask & (~near_ink_1px[y0:y1, x0:x1])
        outside_2px = cmask & (~near_ink_2px[y0:y1, x0:x1])
        local_chroma = chroma_diff[y0:y1, x0:x1][cmask]
        med_chroma = float(np.median(local_chroma))
        if int(outside_1px.sum()) < 5 and med_chroma < 16.0:
            continue
        if med_chroma < 14.0 and (
            int(outside_2px.sum()) < 8
            or float(outside_2px.sum()) / max(1, int(cmask.sum())) < 0.12
        ):
            continue

        # Split high-variance (>28 RGB deviation) components into cel-shading sub-regions
        sub_regions = _split_cel_subregions(u_rgb, cmask, x0, y0, x1, y1)
        is_cel = len(sub_regions) > 1
        crop_rgb = u_rgb[y0:y1, x0:x1]

        for sub_idx, (sub_m, sub_rgb) in enumerate(sub_regions):
            sub_chroma_diff = float(np.linalg.norm((sub_rgb - float(np.mean(sub_rgb))) - u_paper_chroma))
            sub_out2 = sub_m & (~near_ink_2px[y0:y1, x0:x1])
            if sub_chroma_diff < 14.0 and (
                int(sub_out2.sum()) < 8
                or float(sub_out2.sum()) / max(1, int(sub_m.sum())) < 0.12
            ):
                continue
            # Dilate by 2px ONLY into adjacent ink pixels (never into blank paper!)
            tuck_ink = (cv2.dilate(sub_m.astype(np.uint8), k5_ell) > 0) & local_ink
            # Fill any enclosed ink pixels and enclosed white badge glyphs (via binary_fill_holes)
            # so blue badge circles fill smoothly across 1..6 with zero gap behind white overlays.
            filled_test = binary_fill_holes(sub_m | tuck_ink)
            ink_holes = filled_test & (local_ink | local_white) & (~sub_m)
            if np.any(local_white):
                # Also bridge any white badge glyph touching the surrounding ink rim
                filled_w = binary_fill_holes(sub_m | tuck_ink | local_white)
                w_cand_bridge = (cv2.dilate(sub_m.astype(np.uint8), k5_ell) > 0) & local_white
                if np.any(w_cand_bridge):
                    ink_holes = ink_holes | (filled_w & local_white)
            # Also fill 1px-enclosed ink interiors inside the full component when not cel-split
            if not is_cel:
                near_sub = cv2.dilate((sub_m | tuck_ink).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                ink_under = local_ink & near_sub & (~(cv2.dilate((~(cmask | local_ink | local_white)).astype(np.uint8), k3) > 0))
                ink_holes = ink_holes | ink_under
            sub_tucked = sub_m | tuck_ink | ink_holes

            # For cel-shaded base layers, tuck 1px into sibling sub-regions to eliminate internal seams
            if is_cel and sub_idx == 0:
                tuck_sib = (cv2.dilate(sub_m.astype(np.uint8), k3) > 0) & cmask & (~sub_m)
                sub_path_mask = sub_tucked | tuck_sib
            else:
                sub_path_mask = sub_tucked

            # Compute sub-pixel alpha field against paper along outer paper border, solid 1.0 under ink
            vec = sub_rgb.astype(np.float32) - u_paper
            denom = float(np.dot(vec, vec)) + 1e-6
            alpha_p = np.clip(
                np.sum((crop_rgb - u_paper) * vec, axis=2) / denom, 0.0, 1.0
            )
            dil_1 = cv2.dilate(sub_path_mask.astype(np.uint8), k3) > 0
            alpha_field = np.where(
                (tuck_ink | ink_holes | (sub_path_mask & (~cmask))),
                1.0,
                np.where(sub_path_mask, np.maximum(alpha_p, 0.62), alpha_p * dil_1),
            )
            if is_cel and sub_idx > 0:
                # Crisp boundary between cel sub-regions
                alpha_field = np.where(sub_path_mask, 1.0, 0.0)

            split_pieces = (
                _split_mask_by_sections(sub_tucked, sec_id_map_4k[y0:y1, x0:x1])
                if (sec_id_map_4k is not None and max(w, h) >= 300)
                else None
            )
            if split_pieces is not None:
                lw_f, lh_f = x1 - x0, y1 - y0
                for s_idx, exact_p, seam_dil_p in split_pieces:
                    eys, exs = np.where(exact_p)
                    sys_p, sxs_p = np.where(seam_dil_p)
                    if len(exs) == 0 or len(sxs_p) == 0:
                        continue
                    px0 = max(0, int(sxs_p.min()) - 2)
                    py0 = max(0, int(sys_p.min()) - 2)
                    px1 = min(lw_f, int(sxs_p.max()) + 3)
                    py1 = min(lh_f, int(sys_p.max()) + 3)

                    piece_mask = seam_dil_p[py0:py1, px0:px1].astype(np.uint8)
                    piece_dil = cv2.dilate(piece_mask, k3) > 0
                    piece_alpha = np.where(piece_dil, alpha_field[py0:py1, px0:px1], 0.0)
                    d_str, _, has_holes = mask_to_svg_path_d(
                        piece_alpha,
                        x_off=x0 + px0,
                        y_off=y0 + py0,
                        tol=0.95,
                        line_tol=0.60,
                        out_scale=out_scale,
                        decimals=1,
                        min_contour_len=4,
                        sigma=1.2,
                    )
                    if not d_str:
                        continue
                    bx0 = x0 + int(exs.min())
                    by0 = y0 + int(eys.min())
                    bw_p = int(exs.max() - exs.min() + 1)
                    bh_p = int(eys.max() - eys.min() + 1)
                    cx_4k = x0 + float(exs.mean())
                    cy_4k = y0 + float(eys.mean())
                    components.append(
                        {
                            "cid": (cid * 10 + sub_idx) * 100 + s_idx,
                            "kind": "fill",
                            "d": d_str,
                            "fill": rgb_to_hex(sub_rgb),
                            "has_holes": has_holes,
                            "area": int(exact_p.sum()),
                            "bbox_4k": (bx0, by0, bw_p, bh_p),
                            "bbox_1920": (
                                bx0 * out_scale,
                                by0 * out_scale,
                                bw_p * out_scale,
                                bh_p * out_scale,
                            ),
                            "cx": cx_4k * out_scale,
                            "cy": cy_4k * out_scale,
                            "local_mask": piece_mask,
                            "x0": x0 + px0,
                            "y0": y0 + py0,
                            "forced_section_idx": s_idx,
                        }
                    )
                continue

            d_str, _, has_holes = mask_to_svg_path_d(
                alpha_field,
                x_off=x0,
                y_off=y0,
                tol=0.95,
                line_tol=0.60,
                out_scale=out_scale,
                decimals=1,
                min_contour_len=4,
                sigma=1.2,
            )
            if not d_str:
                continue

            ys_s, xs_s = np.where(sub_tucked)
            if len(xs_s) == 0:
                continue
            bx0 = int(xs_s.min()) + x0
            by0 = int(ys_s.min()) + y0
            bw = int(xs_s.max() - xs_s.min() + 1)
            bh = int(ys_s.max() - ys_s.min() + 1)
            cx_4k = float(xs_s.mean()) + x0
            cy_4k = float(ys_s.mean()) + y0

            components.append(
                {
                    "cid": cid * 10 + sub_idx,
                    "kind": "fill",
                    "d": d_str,
                    "fill": rgb_to_hex(sub_rgb),
                    "has_holes": has_holes,
                    "area": int(sub_tucked.sum()),
                    "bbox_4k": (bx0, by0, bw, bh),
                    "bbox_1920": (
                        bx0 * out_scale,
                        by0 * out_scale,
                        bw * out_scale,
                        bh * out_scale,
                    ),
                    "cx": cx_4k * out_scale,
                    "cy": cy_4k * out_scale,
                    # Reveal mask uses exact sub_tucked (never sibling-tucked) so zero bleed
                    "local_mask": sub_tucked.astype(np.uint8),
                    "x0": x0,
                    "y0": y0,
                }
            )

    return components


def rasterize_svg_rgb(svg_str: str, width: int = 1920, height: int = 1080) -> np.ndarray:
    """Rasterize an SVG string to an RGB uint8 numpy array using resvg-py."""
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=width, height=height)
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _hex_to_rgb(hex_str: str) -> np.ndarray:
    s = hex_str.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)


def vectorize_sketchnote(
    slug: str,
    color_path: Path,
    bw_path: Path,
    blank_path: Path,
    plan_path: Path,
    out_dir: Path,
    bg_color: str = "#ffffff",
    bg_image: Path | None = None,
    bg_multiply: bool = False,
) -> dict[str, Any]:
    """Run full pixel-locked hierarchical vectorization and self-check."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads(plan_path.read_text())
    sections = sorted(plan["sections"], key=lambda s: s["order"])

    u_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
    bw_bgr = cv2.imread(str(bw_path), cv2.IMREAD_COLOR)
    blank_bgr = cv2.imread(str(blank_path), cv2.IMREAD_COLOR)
    if u_bgr is None or bw_bgr is None or blank_bgr is None:
        raise FileNotFoundError("Missing input image(s)")

    u_rgb = cv2.cvtColor(u_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    bw_rgb = cv2.cvtColor(bw_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blank_rgb = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    h_img, w_img = u_rgb.shape[:2]

    plan_canvas = plan.get("canvas")
    if isinstance(plan_canvas, (list, tuple)) and len(plan_canvas) == 2:
        canvas_w, canvas_h = int(plan_canvas[0]), int(plan_canvas[1])
    elif 0.85 <= (w_img / max(1.0, float(h_img))) <= 1.15:
        canvas_w, canvas_h = 1080, 1080
    elif h_img > w_img:
        canvas_w, canvas_h = 1080, 1920
    else:
        canvas_w, canvas_h = 1920, 1080
    out_scale = float(canvas_w) / float(w_img)

    # 1. Sample paper color from blank_4k_<slug>.jpg ONLY for ink/fill separation;
    # resolve SVG background separately (default "#ffffff" pure white).
    paper_rgb_blank = np.median(blank_rgb.reshape(-1, 3), axis=0)
    orig_paper_hex = rgb_to_hex(paper_rgb_blank)

    bg_arg = (bg_color or "#ffffff").strip()
    if bg_arg.lower() == "auto":
        resolved_bg_color = orig_paper_hex
    elif bg_arg.lower() == "transparent":
        resolved_bg_color = "transparent"
    else:
        resolved_bg_color = bg_arg

    use_auto_cream = (
        resolved_bg_color == orig_paper_hex
        and (
            (paper_rgb_blank[0] - paper_rgb_blank[2] >= 6.0)
            or float(np.mean(paper_rgb_blank)) < 251.0
        )
    )
    paper_edge_hex = rgb_to_hex(np.clip(paper_rgb_blank - np.array([5.0, 6.0, 8.0]), 0, 255))

    # Build 1/4-res section polygon masks and full-4K section ID map
    small_w, small_h = max(1, canvas_w // 4), max(1, canvas_h // 4)
    small_scale = small_w / float(canvas_w)
    sec_masks_small: list[np.ndarray] = []
    for sec in sections:
        m = np.zeros((small_h, small_w), dtype=np.uint8)
        pts = np.round(np.array(sec["polygon_1920"], dtype=np.float32) * small_scale).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        sec_masks_small.append(m)
    sec_id_map_4k = _build_section_id_map_4k(sections, w_img, h_img, out_scale)

    # 2. Extract ink & chromatic fill components
    t0 = time.time()
    ink_comps, white_overlays, valid_ink_mask, white_badge_mask = extract_ink_components(
        u_rgb,
        bw_rgb,
        paper_rgb_blank,
        out_scale=out_scale,
        min_area=4,
        sec_id_map_4k=sec_id_map_4k,
    )
    t_ink = time.time() - t0

    t0 = time.time()
    fill_comps = extract_fill_components(
        u_rgb,
        paper_rgb_blank,
        valid_ink_mask,
        out_scale=out_scale,
        min_area=16,
        white_badge_mask=white_badge_mask,
        sec_id_map_4k=sec_id_map_4k,
    )
    t_fill = time.time() - t0

    # 3. Assign every ink, fill & white-overlay component to section -> sub_item
    sec_buckets: list[dict[str, Any]] = []
    for sec in sections:
        subs = sorted(sec.get("sub_items", []), key=lambda s: s["order"])
        if not subs:
            subs = [
                {
                    "order": 1,
                    "id": "sub_01_all",
                    "kind": "text_block",
                    "label": sec.get("title", sec["id"]),
                    "bbox_1920": sec["ink_bbox_1920"],
                    "draw_dir": "ltr",
                }
            ]
        sec_buckets.append(
            {
                "sec": sec,
                "subs": subs,
                "ink_by_sub": [[] for _ in subs],
                "fill_by_sub": [[] for _ in subs],
                "white_overlays": [],
            }
        )

    for comp in ink_comps:
        s_idx = (
            comp["forced_section_idx"]
            if "forced_section_idx" in comp
            else assign_section(
                comp["cx"], comp["cy"], comp["bbox_1920"], sec_masks_small, sections, small_scale
            )
        )
        sub_idx = assign_sub_item(
            comp["cx"],
            comp["cy"],
            comp["bbox_1920"],
            sec_buckets[s_idx]["subs"],
            area_4k=comp["area"],
        )
        sec_buckets[s_idx]["ink_by_sub"][sub_idx].append(comp)

    for comp in white_overlays:
        s_idx = assign_section(
            comp["cx"], comp["cy"], comp["bbox_1920"], sec_masks_small, sections, small_scale
        )
        sec_buckets[s_idx]["white_overlays"].append(comp)

    for comp in fill_comps:
        s_idx = (
            comp["forced_section_idx"]
            if "forced_section_idx" in comp
            else assign_section(
                comp["cx"], comp["cy"], comp["bbox_1920"], sec_masks_small, sections, small_scale
            )
        )
        sub_idx = assign_sub_item(
            comp["cx"],
            comp["cy"],
            comp["bbox_1920"],
            sec_buckets[s_idx]["subs"],
            area_4k=comp["area"],
        )
        sec_buckets[s_idx]["fill_by_sub"][sub_idx].append(comp)

    # 4. Order components and generate reveal strokes per section / sub_item
    t0 = time.time()
    defs_parts: list[str] = []
    if use_auto_cream:
        defs_parts.append(
            f'<radialGradient id="paper_tone" cx="50%" cy="50%" r="72%">'
            f'<stop offset="0%" stop-color="{orig_paper_hex}" stop-opacity="0"/>'
            f'<stop offset="100%" stop-color="{paper_edge_hex}" stop-opacity="0.35"/>'
            f"</radialGradient>"
        )

    bg_elems: list[str] = []
    if resolved_bg_color == "transparent":
        bg_elems.append(f'<rect id="paper_bg" width="{canvas_w}" height="{canvas_h}" fill="none"/>')
    else:
        bg_elems.append(
            f'<rect id="paper_bg" width="{canvas_w}" height="{canvas_h}" fill="{resolved_bg_color}"/>'
        )
    if use_auto_cream:
        bg_elems.append(f'<rect width="{canvas_w}" height="{canvas_h}" fill="url(#paper_tone)"/>')
    if bg_image is not None:
        img_bytes = Path(bg_image).read_bytes()
        mime, _ = mimetypes.guess_type(str(bg_image))
        if not mime or not mime.startswith("image/"):
            mime = "image/jpeg"
        b64 = base64.b64encode(img_bytes).decode("ascii")
        bg_elems.append(
            f'<image id="bg_image" href="data:{mime};base64,{b64}" '
            f'x="0" y="0" width="{canvas_w}" height="{canvas_h}" preserveAspectRatio="xMidYMid slice"/>'
        )
    bg_layer_xml = f'<g id="bg_layer">{"".join(bg_elems)}</g>'

    art_parts: list[str] = []
    art_unmasked_parts: list[str] = []

    manifest_sections: list[dict[str, Any]] = []
    total_ink_paths = 0
    total_fill_paths = 0
    total_ink_strokes = 0
    total_fill_strokes = 0

    for s_bucket in sec_buckets:
        sec = s_bucket["sec"]
        sec_id = sec["id"]
        subs = s_bucket["subs"]

        ink_path_elems: list[str] = []
        fill_path_elems: list[str] = []
        ink_mask_elems: list[str] = []
        fill_mask_elems: list[str] = []

        sec_ink_strokes_meta: list[dict[str, Any]] = []
        sec_fill_strokes_meta: list[dict[str, Any]] = []
        sub_manifests: list[dict[str, Any]] = []

        ink_stroke_counter = 0
        fill_stroke_counter = 0

        for sub_idx, sub in enumerate(subs):
            sub_id = sub["id"]
            draw_dir = sub.get("draw_dir", "ltr")
            arrow_vec = None
            if "arrow_from" in sub and "arrow_to" in sub:
                af = sub["arrow_from"]
                at = sub["arrow_to"]
                arrow_vec = (float(at[0] - af[0]), float(at[1] - af[1]))

            ordered_ink = order_components_in_sub_item(s_bucket["ink_by_sub"][sub_idx], sub)
            ordered_fill = order_components_in_sub_item(s_bucket["fill_by_sub"][sub_idx], sub)

            sub_ink_ids: list[str] = []
            sub_fill_ids: list[str] = []
            sub_ink_len = 0.0
            sub_fill_len = 0.0

            # Ink paths & reveal strokes
            for comp in ordered_ink:
                rule_attr = ' fill-rule="evenodd"' if comp["has_holes"] else ""
                ink_path_elems.append(
                    f'<path d="{comp["d"]}" fill="{comp["fill"]}"{rule_attr}/>'
                )
                total_ink_paths += 1

                strokes = trace_ink_strokes(
                    comp["local_mask"],
                    x_off=comp["x0"],
                    y_off=comp["y0"],
                    draw_dir=draw_dir,
                    arrow_vec=arrow_vec,
                    out_scale=out_scale,
                    decimals=1,
                )
                for st in strokes:
                    ink_stroke_counter += 1
                    st_id = f"ri_{sec_id}_{ink_stroke_counter:04d}"
                    d_len = fmt_num(st["length"], 1)
                    sw_s = fmt_num(st["stroke_width"], 1)
                    ink_mask_elems.append(
                        f'<path id="{st_id}" class="reveal-ink" '
                        f'data-sec="{sec_id}" data-sub="{sub_id}" data-len="{d_len}" '
                        f'd="{st["d"]}" fill="none" stroke="#fff" '
                        f'stroke-linecap="round" stroke-linejoin="round" stroke-width="{sw_s}"/>'
                    )
                    sub_ink_ids.append(st_id)
                    sub_ink_len += float(st["length"])
                    sec_ink_strokes_meta.append(
                        {
                            "id": st_id,
                            "sub_id": sub_id,
                            "length": round(float(st["length"]), 2),
                            "stroke_width": st["stroke_width"],
                            "bbox_1920": [round(v, 1) for v in comp["bbox_1920"]],
                        }
                    )
                    total_ink_strokes += 1

            # Fill paths & zero-bleed marker-sweep reveal strokes
            for comp in ordered_fill:
                rule_attr = ' fill-rule="evenodd"' if comp["has_holes"] else ""
                fill_path_elems.append(
                    f'<path d="{comp["d"]}" fill="{comp["fill"]}"{rule_attr}/>'
                )
                total_fill_paths += 1

                strokes = trace_fill_strokes(
                    comp["local_mask"],
                    x_off=comp["x0"],
                    y_off=comp["y0"],
                    draw_dir=draw_dir,
                    arrow_vec=arrow_vec,
                    out_scale=out_scale,
                    decimals=1,
                )
                for st in strokes:
                    fill_stroke_counter += 1
                    st_id = f"rf_{sec_id}_{fill_stroke_counter:04d}"
                    d_len = fmt_num(st["length"], 1)
                    sw_s = fmt_num(st["stroke_width"], 1)
                    fill_mask_elems.append(
                        f'<path id="{st_id}" class="reveal-fill" '
                        f'data-sec="{sec_id}" data-sub="{sub_id}" data-len="{d_len}" '
                        f'data-fill="{comp["fill"]}" '
                        f'd="{st["d"]}" fill="none" stroke="#fff" '
                        f'stroke-linecap="round" stroke-linejoin="round" stroke-width="{sw_s}"/>'
                    )
                    sub_fill_ids.append(st_id)
                    sub_fill_len += float(st["length"])
                    sec_fill_strokes_meta.append(
                        {
                            "id": st_id,
                            "sub_id": sub_id,
                            "length": round(float(st["length"]), 2),
                            "stroke_width": st["stroke_width"],
                            "fill_color": comp["fill"],
                            "bbox_1920": [round(v, 1) for v in comp["bbox_1920"]],
                        }
                    )
                    total_fill_strokes += 1

            sub_manifests.append(
                {
                    "order": sub["order"],
                    "id": sub_id,
                    "kind": sub.get("kind", "text_block"),
                    "label": sub.get("label", sub_id),
                    "draw_dir": draw_dir,
                    "bbox_1920": sub["bbox_1920"],
                    "ink_stroke_ids": sub_ink_ids,
                    "fill_stroke_ids": sub_fill_ids,
                    "ink_len_total": round(sub_ink_len, 1),
                    "fill_len_total": round(sub_fill_len, 1),
                }
            )

        # Dual-fidelity grouped masks (only 2 <mask> elements per section)
        defs_parts.append(
            f'<mask id="mask_{sec_id}_fill" maskUnits="userSpaceOnUse" '
            f'x="0" y="0" width="{canvas_w}" height="{canvas_h}">{"".join(fill_mask_elems)}</mask>'
        )
        defs_parts.append(
            f'<mask id="mask_{sec_id}_ink" maskUnits="userSpaceOnUse" '
            f'x="0" y="0" width="{canvas_w}" height="{canvas_h}">{"".join(ink_mask_elems)}</mask>'
        )

        # Fills layer BELOW ink layer; Stage B white badge overlays right AFTER ink (sharing fill mask)
        fills_inner = "".join(fill_path_elems)
        ink_inner = "".join(ink_path_elems)
        art_parts.append(
            f'<g id="{sec_id}_fills" mask="url(#mask_{sec_id}_fill)">{fills_inner}</g>'
        )
        art_parts.append(
            f'<g id="{sec_id}_ink" mask="url(#mask_{sec_id}_ink)">{ink_inner}</g>'
        )
        art_unmasked_parts.append(f'<g id="{sec_id}_fills">{fills_inner}</g>')
        art_unmasked_parts.append(f'<g id="{sec_id}_ink">{ink_inner}</g>')

        if s_bucket["white_overlays"]:
            wo_elems = [
                f'<path d="{wo["d"]}" fill="{wo["fill"]}"'
                + (' fill-rule="evenodd"' if wo["has_holes"] else "")
                + "/>"
                for wo in s_bucket["white_overlays"]
            ]
            wo_inner = "".join(wo_elems)
            art_parts.append(
                f'<g id="{sec_id}_white_overlays" mask="url(#mask_{sec_id}_fill)">{wo_inner}</g>'
            )
            art_unmasked_parts.append(f'<g id="{sec_id}_white_overlays">{wo_inner}</g>')

        manifest_sections.append(
            {
                "order": sec["order"],
                "id": sec_id,
                "title": sec.get("title", sec_id),
                "zoom_box": sec["zoom_box"],
                "zoom_ratio": sec.get("zoom_ratio", round(float(canvas_w) / sec["zoom_box"][2], 3)),
                "ink_bbox_1920": sec.get("ink_bbox_1920"),
                "ink_path_count": len(ink_path_elems),
                "fill_path_count": len(fill_path_elems),
                "ink_stroke_count": len(sec_ink_strokes_meta),
                "fill_stroke_count": len(sec_fill_strokes_meta),
                "ink_len_total": round(sum(s["length"] for s in sec_ink_strokes_meta), 1),
                "fill_len_total": round(sum(s["length"] for s in sec_fill_strokes_meta), 1),
                "ink_strokes": sec_ink_strokes_meta,
                "fill_strokes": sec_fill_strokes_meta,
                "sub_items": sub_manifests,
            }
        )

    t_trace = time.time() - t0

    art_style = ' style="mix-blend-mode:multiply"' if bg_multiply else ""
    art_root_xml = f'<g id="art_root"{art_style}>\n' + "\n".join(art_parts) + "\n</g>"
    art_root_unmasked_xml = (
        f'<g id="art_root"{art_style}>\n' + "\n".join(art_unmasked_parts) + "\n</g>"
    )

    svg_str = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w} {canvas_h}" '
        f'width="{canvas_w}" height="{canvas_h}">\n'
        f'<defs>{"".join(defs_parts)}</defs>\n'
        f"{bg_layer_xml}\n"
        f"{art_root_xml}\n"
        "</svg>\n"
    )
    svg_unmasked_str = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w} {canvas_h}" '
        f'width="{canvas_w}" height="{canvas_h}">\n'
        + (f'<defs>{defs_parts[0]}</defs>\n' if use_auto_cream else "")
        + f"{bg_layer_xml}\n"
        + f"{art_root_unmasked_xml}\n"
        + "</svg>\n"
    )

    svg_path = out_dir / f"{slug}_structured.svg"
    svg_path.write_text(svg_str)
    svg_bytes = svg_path.stat().st_size
    svg_gz_bytes = len(gzip.compress(svg_str.encode("utf-8"), compresslevel=9))

    # 5. Self-check via resvg-py (unmasked vs masked-100% coverage & SSIM vs downscaled target)
    target_1080 = cv2.resize(
        u_rgb.astype(np.uint8), (canvas_w, canvas_h), interpolation=cv2.INTER_AREA
    )
    render_unmasked = rasterize_svg_rgb(svg_unmasked_str, canvas_w, canvas_h)
    render_masked = rasterize_svg_rgb(svg_str, canvas_w, canvas_h)

    ssim_unmasked = float(ssim(target_1080, render_unmasked, channel_axis=2, data_range=255))
    ssim_masked = float(ssim(target_1080, render_masked, channel_axis=2, data_range=255))
    mae_masked = float(np.mean(np.abs(target_1080.astype(np.float32) - render_masked.astype(np.float32))))

    # Also compute white-background-normalized SSIM when resolved_bg_color == "#ffffff"
    if resolved_bg_color.startswith("#") and resolved_bg_color != orig_paper_hex:
        bg_rgb_eval = _hex_to_rgb(resolved_bg_color)
        t_norm = target_1080.copy()
        paper_1080 = np.linalg.norm(t_norm.astype(np.float32) - paper_rgb_blank, axis=2) < 24.0
        t_norm[paper_1080] = np.clip(bg_rgb_eval, 0, 255).astype(np.uint8)
        ssim_bg_norm = float(ssim(t_norm, render_masked, channel_axis=2, data_range=255))
    else:
        bg_rgb_eval = (
            _hex_to_rgb(resolved_bg_color)
            if resolved_bg_color.startswith("#")
            else np.array([255.0, 255.0, 255.0], dtype=np.float32)
        )
        ssim_bg_norm = ssim_masked

    # Measure reveal coverage across all foreground and specifically on ink pixels
    fg_unmasked = np.linalg.norm(
        render_unmasked.astype(np.float32) - bg_rgb_eval, axis=2
    ) > 18.0
    diff_um = np.linalg.norm(
        render_unmasked.astype(np.float32) - render_masked.astype(np.float32), axis=2
    )
    if int(fg_unmasked.sum()) > 0:
        reveal_cov = float(np.mean(diff_um[fg_unmasked] <= 20.0)) * 100.0
    else:
        reveal_cov = 100.0

    ink_1080 = cv2.resize(valid_ink_mask, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA) > 0
    ink_diff_px = int(np.sum(ink_1080 & (diff_um > 20.0)))
    ink_total_px = max(1, int(ink_1080.sum()))
    ink_reveal_cov = 100.0 * (1.0 - float(ink_diff_px) / float(ink_total_px))

    canvas_ar = canvas_w / max(1.0, float(canvas_h))
    aspect_label = "1:1" if 0.85 <= canvas_ar <= 1.15 else ("9:16" if canvas_h > canvas_w else "16:9")

    manifest = {
        "name": slug,
        "aspect_ratio": aspect_label,
        "canvas": [canvas_w, canvas_h],
        "source_size": [w_img, h_img],
        "bg_color": resolved_bg_color,
        "orig_paper_hex": orig_paper_hex,
        "paper_hex": resolved_bg_color,
        "bg_image": str(bg_image) if bg_image is not None else None,
        "bg_multiply": bool(bg_multiply),
        "svg_path": str(svg_path),
        "stats": {
            "svg_bytes": svg_bytes,
            "svg_gz_bytes": svg_gz_bytes,
            "mask_count": 2 * len(manifest_sections),
            "ink_path_count": total_ink_paths,
            "fill_path_count": total_fill_paths,
            "ink_stroke_count": total_ink_strokes,
            "fill_stroke_count": total_fill_strokes,
            "ssim_unmasked": round(ssim_unmasked, 5),
            "ssim_masked_100": round(ssim_masked, 5),
            "ssim_bg_normalized": round(ssim_bg_norm, 5),
            "mae_masked_100": round(mae_masked, 3),
            "reveal_coverage_pct": round(reveal_cov, 3),
            "ink_unmasked_vs_masked_diff_px": ink_diff_px,
            "ink_reveal_coverage_pct": round(ink_reveal_cov, 3),
            "timing_sec": {
                "ink_extract": round(t_ink, 2),
                "fill_extract": round(t_fill, 2),
                "stroke_trace": round(t_trace, 2),
                "total": round(time.time() - t_start, 2),
            },
        },
        "sections": manifest_sections,
    }
    manifest_path = out_dir / "elements_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorize sketchnote into structured animated SVG.")
    parser.add_argument("--slug", required=True, help="Sketchnote slug, e.g. 01_dss_okrs")
    parser.add_argument("--color", type=Path, default=None)
    parser.add_argument("--bw", type=Path, default=None)
    parser.add_argument("--blank", type=Path, default=None)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--bg-color",
        default="#ffffff",
        help="Background color (#rrggbb, 'auto' for sampled paper, or 'transparent')",
    )
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional background image path")
    parser.add_argument(
        "--bg-multiply",
        action="store_true",
        help="Apply mix-blend-mode:multiply to #art_root",
    )
    args = parser.parse_args()

    slug = args.slug
    color_path = args.color or Path(f"inputs_4k/upscaled_4k_{slug}.jpg")
    bw_path = args.bw or Path(f"inputs_4k/bw_4k_{slug}.jpg")
    blank_path = args.blank or Path(f"inputs_4k/blank_4k_{slug}.jpg")
    plan_path = args.plan or Path(f"results_svg/{slug}/structure_plan.json")
    out_dir = args.out_dir or Path(f"results_svg/{slug}")

    manifest = vectorize_sketchnote(
        slug,
        color_path,
        bw_path,
        blank_path,
        plan_path,
        out_dir,
        bg_color=args.bg_color,
        bg_image=args.bg_image,
        bg_multiply=args.bg_multiply,
    )
    print(json.dumps(manifest["stats"], indent=2))


if __name__ == "__main__":
    main()
