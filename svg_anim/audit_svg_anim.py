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

"""Verification gates for the SVG sketchnote vectorization and animation pipeline.

Gates:
  1. structure: Validate structure_plan.json (macro/sub-item order, zoom ratios,
     no clipped sub-items) and presence of structure_overlay.png.
  2. vector: Render <slug>_structured.svg via resvg-py at 1920x1080, compute raw
     and white-bg-normalized SSIM/PSNR/MAE, verify pure white #ffffff default
     paper, measure closed-loop glyph reveal coverage (unmasked vs 100%-masked
     ink diff < 0.15%), and save diff_5x.png, rendered_vs_orig.png,
     detail_crop_{1,2}.png, and 3x closed_loops_crop.png.
  3. anim: Validate <slug>_animated.svg XML + SMIL <animate> integrity, strict
     LTR text-block ordering in elements_manifest.json + timeline.json, MP4
     video stream + 0-drift white background, marker audio (AAC 48kHz, silent
     gaps < -80 dBFS, active ink/fill -28..-10 dBFS, peak < -1 dBFS), custom
     --bg-color / --bg-image / --bg-multiply CLI compositing, and extract
     frame_first.png, frame_last.png, contact_sheet.png,
     section_progression.png, ltr_progression.png, and custom_bg_check.png.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import resvg_py
from scipy import signal, stats
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent


def load_resized_ref(path: Path, width: int = 1920, height: int = 1080) -> np.ndarray:
    """Load an image in BGR and resize cleanly to 1920x1080."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.shape[1] != width or img.shape[0] != height:
        interp = cv2.INTER_AREA if img.shape[1] >= width else cv2.INTER_CUBIC
        img = cv2.resize(img, (width, height), interpolation=interp)
    return img


def compute_image_metrics(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> dict:
    """Compute SSIM, PSNR, MAE, and high-error pixel percentages."""
    if ref_bgr.shape != test_bgr.shape:
        raise ValueError(f"Shape mismatch: {ref_bgr.shape} vs {test_bgr.shape}")
    ssim_val = float(
        structural_similarity(ref_bgr, test_bgr, channel_axis=2, data_range=255)
    )
    psnr_val = float(peak_signal_noise_ratio(ref_bgr, test_bgr, data_range=255))
    diff = np.abs(ref_bgr.astype(np.float32) - test_bgr.astype(np.float32))
    mae = float(np.mean(diff))
    max_channel_diff = np.max(diff, axis=2)
    pct_gt_15 = float(np.mean(max_channel_diff > 15.0) * 100.0)
    pct_gt_30 = float(np.mean(max_channel_diff > 30.0) * 100.0)
    return {
        "ssim": round(ssim_val, 5),
        "psnr_db": round(psnr_val, 3),
        "mae": round(mae, 3),
        "pct_px_gt_15": round(pct_gt_15, 3),
        "pct_px_gt_30": round(pct_gt_30, 3),
    }


def normalize_to_white_bg(orig_bgr: np.ndarray, blank_bgr: np.ndarray) -> np.ndarray:
    """Scale paper white-point from blank paper RGB to pure white [255,255,255]."""
    paper_rgb = sample_paper_rgb(blank_bgr)
    paper_bgr = np.array([paper_rgb[2], paper_rgb[1], paper_rgb[0]], dtype=np.float32)
    scale = 255.0 / np.maximum(1.0, paper_bgr)
    return np.clip(orig_bgr.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)


def sample_paper_rgb(bgr: np.ndarray) -> list[int]:
    """Sample median paper RGB from bright low-chroma background pixels."""
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    mask = (lum >= 185.0) & (chroma <= 45.0)
    if np.sum(mask) < 50:
        mask = (lum >= 165.0) & (chroma <= 55.0)
    if np.sum(mask) == 0:
        return [255, 255, 255]
    pts = rgb[mask]
    med = np.median(pts, axis=0)
    return [int(round(med[0])), int(round(med[1])), int(round(med[2]))]


def put_label(img: np.ndarray, text: str, pos: tuple[int, int] = (10, 26)) -> np.ndarray:
    """Draw a legible dark-backed label onto a BGR image copy."""
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(out, (max(0, x - 5), max(0, y - th - 5)), (x + tw + 6, y + baseline + 4), (24, 24, 24), -1)
    cv2.putText(out, text, (x, y), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)
    return out


def _resolve_plan_canvas(plan: dict) -> tuple[int, int]:
    c = plan.get("canvas")
    if isinstance(c, (list, tuple)) and len(c) == 2:
        return int(c[0]), int(c[1])
    w = int(plan.get("canvas_w") or plan.get("width") or 1920)
    h = int(plan.get("canvas_h") or plan.get("height") or 1080)
    return w, h


def _extract_zoom_box_1920(sec: dict, plan_w: float, plan_h: float, canvas_w: int = 1920, canvas_h: int = 1080) -> list[float] | None:
    """Resolve a section's canvas-space zoom box from structure_plan.json."""
    for key in ("zoom_box", "zoom_box_1920", "crop_1920"):
        val = sec.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 4:
            return [float(v) for v in val]
    crop_px = sec.get("crop_px")
    if isinstance(crop_px, (list, tuple)) and len(crop_px) == 4 and plan_w > 0 and plan_h > 0:
        sx = float(canvas_w) / plan_w
        sy = float(canvas_h) / plan_h
        return [crop_px[0] * sx, crop_px[1] * sy, crop_px[2] * sx, crop_px[3] * sy]
    return None


def run_structure_gate(slug: str, out_dir: Path, audit_dir: Path) -> dict:
    """Gate 1: Validate structure_plan.json and structure_overlay.png."""
    plan_path = out_dir / "structure_plan.json"
    overlay_path = out_dir / "structure_overlay.png"
    issues: list[str] = []

    if not plan_path.exists():
        raise FileNotFoundError(f"Missing {plan_path}")
    with open(plan_path) as f:
        plan = json.load(f)

    sections = plan.get("sections") or []
    canvas_w, canvas_h = _resolve_plan_canvas(plan)
    plan_w = float(plan.get("source_size", [canvas_w, canvas_h])[0] if "source_size" in plan else canvas_w)
    plan_h = float(plan.get("source_size", [canvas_w, canvas_h])[1] if "source_size" in plan else canvas_h)

    if not sections:
        issues.append("EMPTY_SECTIONS: structure_plan.json has no sections")

    orders = [s.get("order") for s in sections]
    if orders != list(range(1, len(sections) + 1)):
        issues.append(f"MACRO_ORDER_NON_SEQUENTIAL: {orders}")

    section_summaries = []
    for sec in sections:
        sec_id = sec.get("id", "unknown")
        order_num = int(sec.get("order", 0))
        title = sec.get("title", "")
        zbox = _extract_zoom_box_1920(sec, plan_w, plan_h, canvas_w, canvas_h)
        is_banner = (order_num == 1) and (
            bool(sec.get("is_banner"))
            or any(k in f"{sec_id} {title}".lower() for k in ("banner", "header", "title"))
        )
        ink_bbox = sec.get("ink_bbox_1920")
        ink_bw = float(ink_bbox[2]) if (isinstance(ink_bbox, (list, tuple)) and len(ink_bbox) == 4) else 0.0
        if canvas_h > canvas_w:
            max_w_frac = 1.0 if ink_bw > 0.58 * canvas_w else 0.72
        elif is_banner and ink_bw > 0.64 * canvas_w:
            max_w_frac = min(1.0, (ink_bw + 24.0) / float(canvas_w))
        else:
            max_w_frac = 0.68 if is_banner else 0.62

        cw_frac = None
        zoom_factor = None
        out_of_bounds = False
        weak_zoom = False
        if zbox is None:
            issues.append(f"{sec_id}: MISSING_ZOOM_BOX")
        else:
            zx, zy, zw, zh = zbox
            cw_frac = round(zw / float(canvas_w), 4)
            zoom_factor = round(float(canvas_w) / max(1.0, zw), 3)
            if cw_frac > max_w_frac + 1e-4:
                weak_zoom = True
                issues.append(f"{sec_id}: WEAK_ZOOM cw/W={cw_frac:.4f} > {max_w_frac}")
            if zx < -1.0 or zy < -1.0 or zx + zw > canvas_w + 1.0 or zy + zh > canvas_h + 1.0:
                out_of_bounds = True
                issues.append(f"{sec_id}: ZOOM_BOX_OOB {zbox}")

        sub_items = sec.get("sub_items") or []
        if not sub_items:
            issues.append(f"{sec_id}: EMPTY_SUB_ITEMS")
        sub_orders = [si.get("order") for si in sub_items]
        if sub_items and sub_orders != list(range(1, len(sub_items) + 1)):
            issues.append(f"{sec_id}: SUB_ITEM_ORDER_NON_SEQUENTIAL {sub_orders}")

        clipped_subs = []
        for si in sub_items:
            si_id = si.get("id", "?")
            bbox = si.get("bbox_1920")
            if not bbox or len(bbox) != 4:
                issues.append(f"{sec_id}/{si_id}: MISSING_BBOX_1920")
                continue
            bx, by, bw, bh = [float(v) for v in bbox]
            if bw <= 0 or bh <= 0:
                issues.append(f"{sec_id}/{si_id}: NON_POSITIVE_BBOX {bbox}")
            if zbox is not None:
                zx, zy, zw, zh = zbox
                min_m = min(bx - zx, by - zy, (zx + zw) - (bx + bw), (zy + zh) - (by + bh))
                if min_m < -2.0:
                    clipped_subs.append({"sub_id": si_id, "min_margin_1920": round(min_m, 1)})
                    issues.append(f"{sec_id}/{si_id}: CLIPPED_BY_ZOOM_BOX min_margin={min_m:.1f}px")

        ink_margins = None
        ink_clipped = False
        ink_bbox = sec.get("ink_bbox_1920")
        if zbox is not None and isinstance(ink_bbox, (list, tuple)) and len(ink_bbox) == 4:
            zx, zy, zw, zh = zbox
            ix, iy, iw, ih = [float(v) for v in ink_bbox]
            ink_margins = {
                "left": round(ix - zx, 1),
                "top": round(iy - zy, 1),
                "right": round((zx + zw) - (ix + iw), 1),
                "bottom": round((zy + zh) - (iy + ih), 1),
            }
            if min(ink_margins.values()) < -2.0:
                ink_clipped = True
                issues.append(f"{sec_id}: INK_CLIPPED_BY_ZOOM_BOX margins={ink_margins}")

        section_summaries.append({
            "order": order_num,
            "id": sec_id,
            "title": title,
            "zoom_box_1920": zbox,
            "cw_frac": cw_frac,
            "zoom_factor": zoom_factor,
            "max_w_frac_allowed": max_w_frac,
            "weak_zoom": weak_zoom,
            "out_of_bounds": out_of_bounds,
            "ink_margins_1920": ink_margins,
            "ink_clipped": ink_clipped,
            "sub_item_count": len(sub_items),
            "clipped_sub_items": clipped_subs,
        })

    if not overlay_path.exists() or overlay_path.stat().st_size == 0:
        issues.append(f"MISSING_OVERLAY: {overlay_path}")

    report = {
        "slug": slug,
        "gate": "structure",
        "pass": len(issues) == 0,
        "section_count": len(sections),
        "total_sub_items": sum(len(s.get("sub_items") or []) for s in sections),
        "overlay_exists": overlay_path.exists(),
        "issues": issues,
        "sections": section_summaries,
    }
    with open(audit_dir / "structure_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def _pick_detail_boxes(
    slug: str, out_dir: Path, orig_bgr: np.ndarray, canvas_w: int = 1920, canvas_h: int = 1080
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Pick 2 informative 360x220 crop boxes (1 small-text block, 1 doodle/icon)."""
    crop_w, crop_h = 360, 220
    plan_path = out_dir / "structure_plan.json"
    picks: list[tuple[str, tuple[int, int, int, int]]] = []

    if plan_path.exists():
        with open(plan_path) as f:
            plan = json.load(f)
        sections = plan.get("sections") or []
        text_cand = None
        icon_cand = None
        for sec in sections:
            for si in sec.get("sub_items") or []:
                bbox = si.get("bbox_1920")
                if not bbox or len(bbox) != 4:
                    continue
                bx, by, bw, bh = [float(v) for v in bbox]
                kind = str(si.get("kind", "")).lower()
                if text_cand is None and kind == "text_block" and bw >= 120:
                    text_cand = (f"{sec.get('id')}/{si.get('id')} ({kind})", (bx, by, bw, bh))
                if icon_cand is None and kind == "icon" and sec.get("order", 1) >= 2 and bw >= 60:
                    icon_cand = (f"{sec.get('id')}/{si.get('id')} ({kind})", (bx, by, bw, bh))
        for cand in (text_cand, icon_cand):
            if cand is not None:
                lbl, (bx, by, bw, bh) = cand
                cx = int(round(bx + bw / 2.0 - crop_w / 2.0))
                cy = int(round(by + bh / 2.0 - crop_h / 2.0))
                cx = max(0, min(canvas_w - crop_w, cx))
                cy = max(0, min(canvas_h - crop_h, cy))
                picks.append((lbl, (cx, cy, crop_w, crop_h)))

    if len(picks) < 2:
        defaults = [
            ("center_detail", (max(0, canvas_w // 2 - crop_w // 2), max(0, canvas_h // 3), crop_w, crop_h)),
            ("lower_detail", (max(0, min(canvas_w - crop_w, canvas_w // 5)), max(0, min(canvas_h - crop_h, canvas_h // 2)), crop_w, crop_h)),
        ]
        for lbl, box in defaults:
            if len(picks) >= 2:
                break
            picks.append((lbl, box))
    return picks[:2]


def _pick_closed_loop_box(
    slug: str, out_dir: Path, canvas_w: int = 1920, canvas_h: int = 1080
) -> tuple[str, tuple[int, int, int, int]]:
    """Pick a dense 260x110 text box rich in closed-loop glyphs ('e','P','D','o','p')."""
    defaults = {
        "01_dss_okrs": ("KR1.1 Double/unprompted/GCP/top", (402, 252, 260, 110)),
        "02_ax_imperative": ("Subtitle DevRel/Ecosystem/POINT", (450, 128, 260, 110)),
        "03_engaging_builder": ("Problem-Solvers First (loops)", (345, 145, 260, 110)),
    }
    if slug in defaults:
        return defaults[slug]
    plan_path = out_dir / "structure_plan.json"
    if plan_path.exists():
        with open(plan_path) as f:
            plan = json.load(f)
        for sec in plan.get("sections") or []:
            for si in sec.get("sub_items") or []:
                if str(si.get("kind", "")).lower() == "text_block":
                    bx, by, bw, bh = [float(v) for v in si["bbox_1920"]]
                    cx = max(0, min(canvas_w - 260, int(round(bx))))
                    cy = max(0, min(canvas_h - 110, int(round(by))))
                    return (f"{sec.get('id')}/{si.get('id')}", (cx, cy, 260, 110))
    return ("default_loops", (max(0, min(canvas_w - 260, 200)), max(0, min(canvas_h - 110, 240)), 260, 110))


def _save_detail_crop(
    orig_bgr: np.ndarray,
    rend_bgr: np.ndarray,
    diff5_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    title: str,
    out_path: Path,
) -> None:
    """Save 2x nearest-neighbor zoomed side-by-side ORIG | SVG | DIFF_5X crop."""
    x, y, w, h = box
    o = cv2.resize(orig_bgr[y : y + h, x : x + w], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    r = cv2.resize(rend_bgr[y : y + h, x : x + w], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    d = cv2.resize(diff5_bgr[y : y + h, x : x + w], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    o = put_label(o, f"ORIG 1:1x2 | {title[:38]}")
    r = put_label(r, "SVG RENDERED 1:1x2")
    d = put_label(d, "ABS DIFF x5")
    sep = np.full((h * 2, 4, 3), 48, dtype=np.uint8)
    cv2.imwrite(str(out_path), np.hstack([o, sep, r, sep, d]))


def _render_svg_variants(
    root_el: ET.Element, canvas_w: int = 1920, canvas_h: int = 1080
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render unmasked-full, unmasked-ink-only, and masked-ink-only BGR images at canvas resolution."""
    def _decode(svg_el: ET.Element) -> np.ndarray:
        s = ET.tostring(svg_el, encoding="unicode")
        b = resvg_py.svg_to_bytes(svg_string=s, width=canvas_w, height=canvas_h)
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode resvg output")
        return img

    # 1. Unmasked full (both fills + ink visible without mask clipping)
    el_full = copy.deepcopy(root_el)
    for el in el_full.iter():
        if "mask" in el.attrib:
            del el.attrib["mask"]
    unmasked_full = _decode(el_full)

    # 2. Unmasked ink-only on pure white background
    el_ink_un = copy.deepcopy(root_el)
    for el in el_ink_un.iter():
        gid = el.attrib.get("id", "")
        if gid == "paper_bg":
            el.attrib["fill"] = "#ffffff"
        if gid == "bg_image":
            el.attrib["display"] = "none"
        if gid.endswith("_fills") or gid.endswith("_white_overlays"):
            el.attrib["display"] = "none"
        if "mask" in el.attrib:
            del el.attrib["mask"]
    unmasked_ink = _decode(el_ink_un)

    # 3. 100%-masked ink-only on pure white background
    el_ink_mk = copy.deepcopy(root_el)
    for el in el_ink_mk.iter():
        gid = el.attrib.get("id", "")
        if gid == "paper_bg":
            el.attrib["fill"] = "#ffffff"
        if gid == "bg_image":
            el.attrib["display"] = "none"
        if gid.endswith("_fills") or gid.endswith("_white_overlays"):
            el.attrib["display"] = "none"
    masked_ink = _decode(el_ink_mk)

    return unmasked_full, unmasked_ink, masked_ink


def run_vector_gate(slug: str, out_dir: Path, audit_dir: Path) -> dict:
    """Gate 2: Render <slug>_structured.svg via resvg-py and verify fidelity + closed loops."""
    svg_path = out_dir / f"{slug}_structured.svg"
    ref_path = ROOT / "inputs_4k" / f"upscaled_4k_{slug}.jpg"
    blank_path = ROOT / "inputs_4k" / f"blank_4k_{slug}.jpg"
    manifest_path = out_dir / "elements_manifest.json"

    for p in (svg_path, ref_path, blank_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")

    svg_text = svg_path.read_text(encoding="utf-8")
    svg_bytes = svg_path.stat().st_size
    svg_gzip_bytes = len(gzip.compress(svg_text.encode("utf-8"), compresslevel=9))

    root_el = ET.fromstring(svg_text)
    vb_parts = (root_el.attrib.get("viewBox") or "").replace(",", " ").split()
    if len(vb_parts) == 4:
        canvas_w = int(round(float(vb_parts[2])))
        canvas_h = int(round(float(vb_parts[3])))
    else:
        canvas_w, canvas_h = 1920, 1080

    all_paths = [el for el in root_el.iter() if el.tag.split("}")[-1] == "path"]
    all_masks = [el for el in root_el.iter() if el.tag.split("}")[-1] == "mask"]
    reveal_ink_paths = [el for el in all_paths if "reveal-ink" in (el.attrib.get("class") or "")]
    reveal_fill_paths = [el for el in all_paths if "reveal-fill" in (el.attrib.get("class") or "")]

    t0 = time.perf_counter()
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=canvas_w, height=canvas_h)
    render_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    (audit_dir / "rendered_1080p.png").write_bytes(png_bytes)
    rend_bgr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    if rend_bgr is None or rend_bgr.shape[:2] != (canvas_h, canvas_w):
        raise RuntimeError(f"Unexpected rendered shape: {None if rend_bgr is None else rend_bgr.shape}")

    orig_bgr = load_resized_ref(ref_path, canvas_w, canvas_h)
    blank_bgr = load_resized_ref(blank_path, canvas_w, canvas_h)
    orig_white_bgr = normalize_to_white_bg(orig_bgr, blank_bgr)

    metrics_raw = compute_image_metrics(orig_bgr, rend_bgr)
    metrics_white_bg = compute_image_metrics(orig_white_bgr, rend_bgr)

    # Closed-loop glyph & ink mask reveal coverage gate
    unmasked_full_bgr, unmasked_ink_bgr, masked_ink_bgr = _render_svg_variants(root_el, canvas_w, canvas_h)
    ink_mask = np.min(unmasked_ink_bgr, axis=2) < 185
    ink_total_px = int(np.sum(ink_mask))
    ink_diff = np.max(
        np.abs(unmasked_ink_bgr.astype(np.int16) - masked_ink_bgr.astype(np.int16)), axis=2
    ) > 20
    ink_unmasked_vs_masked_diff_px = int(np.sum(ink_mask & ink_diff))
    ink_reveal_coverage_pct = round(
        100.0 * (1.0 - ink_unmasked_vs_masked_diff_px / max(1, ink_total_px)), 4
    )

    # 3x zoomed closed_loops_crop.png (Original vs Unmasked SVG vs Masked SVG)
    loop_lbl, (lx, ly, lw, lh) = _pick_closed_loop_box(slug, out_dir, canvas_w, canvas_h)
    o_3x = put_label(
        cv2.resize(orig_white_bgr[ly : ly + lh, lx : lx + lw], (lw * 3, lh * 3), interpolation=cv2.INTER_NEAREST),
        f"ORIG (white-norm) | {loop_lbl[:28]}",
    )
    u_3x = put_label(
        cv2.resize(unmasked_full_bgr[ly : ly + lh, lx : lx + lw], (lw * 3, lh * 3), interpolation=cv2.INTER_NEAREST),
        "UNMASKED SVG 3x",
    )
    m_3x = put_label(
        cv2.resize(rend_bgr[ly : ly + lh, lx : lx + lw], (lw * 3, lh * 3), interpolation=cv2.INTER_NEAREST),
        f"MASKED SVG 3x (cov={ink_reveal_coverage_pct:.2f}%)",
    )
    sep3 = np.full((lh * 3, 6, 3), 48, dtype=np.uint8)
    cv2.imwrite(str(audit_dir / "closed_loops_crop.png"), np.hstack([o_3x, sep3, u_3x, sep3, m_3x]))

    diff_abs = np.abs(orig_white_bgr.astype(np.int16) - rend_bgr.astype(np.int16))
    diff5 = np.clip(diff_abs * 5, 0, 255).astype(np.uint8)
    cv2.imwrite(str(audit_dir / "diff_5x.png"), diff5)

    half_w, half_h = canvas_w // 2, canvas_h // 2
    orig_half = put_label(cv2.resize(orig_bgr, (half_w, half_h), interpolation=cv2.INTER_AREA), f"ORIGINAL {slug} ({canvas_w}x{canvas_h} ref)")
    rend_half = put_label(
        cv2.resize(rend_bgr, (half_w, half_h), interpolation=cv2.INTER_AREA),
        f"SVG #fff (SSIM_w={metrics_white_bg['ssim']:.4f}, SSIM_raw={metrics_raw['ssim']:.4f}, MAE_w={metrics_white_bg['mae']:.2f})",
    )
    sep = np.full((half_h, 6, 3), 38, dtype=np.uint8)
    cv2.imwrite(str(audit_dir / "rendered_vs_orig.png"), np.hstack([orig_half, sep, rend_half]))

    detail_picks = _pick_detail_boxes(slug, out_dir, orig_bgr, canvas_w, canvas_h)
    for idx, (lbl, box) in enumerate(detail_picks, start=1):
        _save_detail_crop(orig_white_bgr, rend_bgr, diff5, box, lbl, audit_dir / f"detail_crop_{idx}.png")

    manifest_summary = None
    if manifest_path.exists():
        try:
            with open(manifest_path) as f:
                m = json.load(f)
            stats = m.get("stats") or m
            manifest_summary = {
                k: stats[k]
                for k in (
                    "ink_path_count",
                    "fill_path_count",
                    "ink_stroke_count",
                    "fill_stroke_count",
                    "reveal_coverage_pct",
                    "ink_unmasked_vs_masked_diff_px",
                    "ssim_masked_100",
                )
                if k in stats
            }
            for k in ("bg_color", "orig_paper_hex"):
                if k in m:
                    manifest_summary[k] = m[k]
        except Exception:
            manifest_summary = None

    paper_svg = sample_paper_rgb(rend_bgr)
    issues: list[str] = []
    if metrics_white_bg["ssim"] < 0.85:
        issues.append(f"LOW_WHITE_NORM_SSIM: {metrics_white_bg['ssim']} < 0.85")
    if metrics_white_bg["mae"] > 12.0:
        issues.append(f"HIGH_WHITE_NORM_MAE: {metrics_white_bg['mae']} > 12.0")
    if ink_reveal_coverage_pct < 99.85:
        issues.append(
            f"LOW_INK_REVEAL_COVERAGE: {ink_reveal_coverage_pct}% < 99.85% (diff_px={ink_unmasked_vs_masked_diff_px})"
        )
    if paper_svg != [255, 255, 255]:
        issues.append(f"DEFAULT_PAPER_NOT_PURE_WHITE: {paper_svg} != [255, 255, 255]")
    if len(all_masks) == 0:
        issues.append("NO_MASKS_FOUND")
    if len(reveal_ink_paths) == 0:
        issues.append("NO_REVEAL_INK_PATHS")

    report = {
        "slug": slug,
        "gate": "vector",
        "pass": len(issues) == 0,
        "svg_bytes": svg_bytes,
        "svg_kb": round(svg_bytes / 1024.0, 2),
        "svg_gzip_bytes": svg_gzip_bytes,
        "svg_gzip_kb": round(svg_gzip_bytes / 1024.0, 2),
        "resvg_render_ms": render_ms,
        "path_count": len(all_paths),
        "mask_count": len(all_masks),
        "reveal_ink_path_count": len(reveal_ink_paths),
        "reveal_fill_path_count": len(reveal_fill_paths),
        "ink_total_px": ink_total_px,
        "ink_unmasked_vs_masked_diff_px": ink_unmasked_vs_masked_diff_px,
        "ink_reveal_coverage_pct": ink_reveal_coverage_pct,
        "metrics_vs_orig_1080p": metrics_raw,
        "metrics_vs_orig_white_bg_1080p": metrics_white_bg,
        "paper_rgb_orig": sample_paper_rgb(orig_bgr),
        "paper_rgb_svg": paper_svg,
        "closed_loop_crop": {"label": loop_lbl, "box_1920": [lx, ly, lw, lh]},
        "detail_crops": [{"index": i + 1, "label": lbl, "box_1920": list(box)} for i, (lbl, box) in enumerate(detail_picks)],
        "manifest_summary": manifest_summary,
        "issues": issues,
    }
    with open(audit_dir / "vector_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def _parse_smil_time(val: str) -> float:
    s = val.strip()
    if s.endswith("ms"):
        return float(s[:-2]) / 1000.0
    if s.endswith("s"):
        return float(s[:-1])
    return float(s)


def validate_animated_svg(anim_svg_path: Path) -> dict:
    """Validate XML well-formedness and SMIL <animate> constraints."""
    issues: list[str] = []
    svg_text = anim_svg_path.read_text(encoding="utf-8")
    root_el = ET.fromstring(svg_text)

    anim_tags = ("animate", "animateTransform", "set")
    anim_els = [el for el in root_el.iter() if el.tag.split("}")[-1] in anim_tags]
    viewbox_anims = 0
    dashoffset_anims = 0

    for idx, el in enumerate(anim_els):
        attr = el.attrib.get("attributeName", "")
        if attr == "viewBox":
            viewbox_anims += 1
        elif attr == "stroke-dashoffset":
            dashoffset_anims += 1

        dur_s = el.attrib.get("dur")
        if dur_s is not None:
            try:
                dur = _parse_smil_time(dur_s)
                if not math.isfinite(dur) or dur <= 0.0:
                    issues.append(f"anim[{idx}] invalid dur={dur_s!r}")
            except ValueError:
                issues.append(f"anim[{idx}] unparseable dur={dur_s!r}")
        elif el.tag.split("}")[-1] != "set":
            issues.append(f"anim[{idx}] missing dur")

        begin_s = el.attrib.get("begin")
        if begin_s is not None:
            try:
                begin = _parse_smil_time(begin_s)
                if not math.isfinite(begin) or begin < 0.0:
                    issues.append(f"anim[{idx}] invalid begin={begin_s!r}")
            except ValueError:
                issues.append(f"anim[{idx}] unparseable begin={begin_s!r}")

        for num_attr in ("from", "to"):
            v = el.attrib.get(num_attr)
            if v is not None and attr == "stroke-dashoffset":
                try:
                    fv = float(v)
                    if not math.isfinite(fv) or fv < -1e-6:
                        issues.append(f"anim[{idx}] invalid {num_attr}={v!r}")
                except ValueError:
                    issues.append(f"anim[{idx}] unparseable {num_attr}={v!r}")

        kt_raw = el.attrib.get("keyTimes")
        if kt_raw is not None:
            try:
                kts = [float(x.strip()) for x in kt_raw.split(";") if x.strip() != ""]
                if len(kts) < 2:
                    issues.append(f"anim[{idx}] keyTimes length < 2")
                else:
                    if abs(kts[0] - 0.0) > 1e-4 or abs(kts[-1] - 1.0) > 1e-4:
                        issues.append(f"anim[{idx}] keyTimes must start at 0 and end at 1: {kts[0]}..{kts[-1]}")
                    if any(not math.isfinite(x) or x < -1e-6 or x > 1.0 + 1e-6 for x in kts):
                        issues.append(f"anim[{idx}] keyTimes out of [0,1]")
                    if any(kts[i] > kts[i + 1] + 1e-9 for i in range(len(kts) - 1)):
                        issues.append(f"anim[{idx}] keyTimes not monotonic")
                    vals_raw = el.attrib.get("values")
                    if vals_raw is not None:
                        vals = [v for v in vals_raw.split(";") if v != ""]
                        if len(vals) != len(kts):
                            issues.append(f"anim[{idx}] values({len(vals)}) != keyTimes({len(kts)})")
                    spl_raw = el.attrib.get("keySplines")
                    if spl_raw is not None and el.attrib.get("calcMode") == "spline":
                        spls = [s for s in spl_raw.split(";") if s.strip() != ""]
                        if len(spls) != len(kts) - 1:
                            issues.append(f"anim[{idx}] keySplines({len(spls)}) != keyTimes-1({len(kts)-1})")
            except ValueError:
                issues.append(f"anim[{idx}] unparseable keyTimes")

    nan_stroke_attrs = 0
    for el in root_el.iter():
        if el.tag.split("}")[-1] == "path":
            for sa in ("stroke-dasharray", "stroke-dashoffset"):
                sv = el.attrib.get(sa)
                if sv is not None:
                    try:
                        fv = float(sv)
                        if not math.isfinite(fv) or fv < 0:
                            nan_stroke_attrs += 1
                    except ValueError:
                        nan_stroke_attrs += 1
    if nan_stroke_attrs > 0:
        issues.append(f"INVALID_STROKE_DASH_ATTRS: count={nan_stroke_attrs}")
    if viewbox_anims == 0:
        issues.append("NO_VIEWBOX_ANIMATION")
    if dashoffset_anims == 0:
        issues.append("NO_DASHOFFSET_ANIMATIONS")

    return {
        "animated_svg_bytes": anim_svg_path.stat().st_size,
        "animated_svg_kb": round(anim_svg_path.stat().st_size / 1024.0, 2),
        "total_animate_elements": len(anim_els),
        "viewbox_animate_count": viewbox_anims,
        "dashoffset_animate_count": dashoffset_anims,
        "issues": issues,
    }


def _probe_video(mp4_path: Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(mp4_path)]
    ).decode()
    data = json.loads(raw)
    vstream = next(s for s in data["streams"] if s.get("codec_type") == "video")
    astream = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    r_num, r_den = (float(x) for x in vstream["r_frame_rate"].split("/"))
    a_num, a_den = (float(x) for x in vstream["avg_frame_rate"].split("/"))
    audio_info = None
    if astream is not None:
        audio_info = {
            "codec": astream.get("codec_name"),
            "sample_rate": int(astream.get("sample_rate") or 0),
            "channels": int(astream.get("channels") or 0),
        }
    return {
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "codec": vstream.get("codec_name"),
        "pix_fmt": vstream.get("pix_fmt"),
        "r_fps": round(r_num / r_den, 3),
        "avg_fps": round(a_num / a_den, 3),
        "cfr": abs((r_num / r_den) - (a_num / a_den)) < 0.05,
        "nb_frames": int(vstream.get("nb_frames") or 0),
        "duration_s": round(float(data["format"]["duration"]), 3),
        "file_bytes": int(data["format"]["size"]),
        "file_mb": round(int(data["format"]["size"]) / (1024.0 * 1024.0), 3),
        "audio": audio_info,
    }


def _read_frame_at_time(cap: cv2.VideoCapture, fps: float, total_frames: int, ts: float) -> tuple[int, np.ndarray]:
    fidx = int(round(ts * fps))
    fidx = max(0, min(total_frames - 1, fidx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {fidx} (ts={ts:.3f}s)")
    return fidx, frame


def _build_tile_grid(tiles: list[np.ndarray], cols: int, rows: int, pad: int = 6) -> np.ndarray:
    th, tw = tiles[0].shape[:2]
    grid_h = rows * th + (rows + 1) * pad
    grid_w = cols * tw + (cols + 1) * pad
    canvas = np.full((grid_h, grid_w, 3), 36, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r = i // cols
        c = i % cols
        y0 = pad + r * (th + pad)
        x0 = pad + c * (tw + pad)
        canvas[y0 : y0 + th, x0 : x0 + tw] = tile
    return canvas


def _resolve_section_timestamps(timeline: dict, duration_s: float) -> list[dict]:
    """Extract per-section (zoom_in_start, mid_ink, mid_color, section_complete) timestamps."""
    sections = timeline.get("sections") or []
    resolved = []
    for idx, sec in enumerate(sections, start=1):
        sec_id = sec.get("id", f"sec_{idx:02d}")
        ink_start = (
            sec.get("t_ink_start")
            if sec.get("t_ink_start") is not None
            else (
                sec.get("ink_start_s")
                or sec.get("stage_a_start_s")
                or sec.get("draw_start_s")
                or sec.get("zoom_in_end_s")
            )
        )
        ink_end = (
            sec.get("t_ink_end")
            if sec.get("t_ink_end") is not None
            else (sec.get("ink_end_s") or sec.get("stage_a_end_s"))
        )
        fill_start = (
            sec.get("t_fill_start")
            if sec.get("t_fill_start") is not None
            else (sec.get("fill_start_s") or sec.get("stage_b_start_s") or ink_end)
        )
        fill_end = (
            sec.get("t_fill_end")
            if sec.get("t_fill_end") is not None
            else (sec.get("fill_end_s") or sec.get("stage_b_end_s") or sec.get("draw_end_s"))
        )
        sec_end = (
            sec.get("t_end")
            if sec.get("t_end") is not None
            else (sec.get("settle_end_s") or sec.get("end_s") or fill_end)
        )

        if None in (ink_start, ink_end, fill_start, fill_end):
            raise KeyError(f"Unsupported section timing keys in timeline.json for {sec_id}: {list(sec.keys())}")

        t_zoom_in = float(ink_start)
        t_mid_ink = 0.5 * (float(ink_start) + float(ink_end))
        t_mid_color = 0.5 * (float(fill_start) + float(fill_end))
        t_complete = float(sec_end) if sec_end is not None else float(fill_end)
        resolved.append({
            "id": sec_id,
            "zoom_in_start_s": round(min(duration_s, t_zoom_in), 3),
            "mid_ink_s": round(min(duration_s, t_mid_ink), 3),
            "mid_color_s": round(min(duration_s, t_mid_color), 3),
            "section_complete_s": round(min(duration_s, t_complete), 3),
        })
    return resolved


def audit_ltr_text_order(
    slug: str,
    out_dir: Path,
    timeline: dict,
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
    audit_dir: Path,
) -> dict:
    """Verify strict sub-item temporal order and line-by-line LTR glyph order + save progression."""
    issues: list[str] = []
    manifest_path = out_dir / "elements_manifest.json"
    plan_path = out_dir / "structure_plan.json"

    # 1. Temporal sub-item order check in timeline.json
    sub_order_map: dict[tuple[str, str], int] = {}
    sub_kind_map: dict[tuple[str, str], str] = {}
    sub_bbox_map: dict[tuple[str, str], list[float]] = {}
    sec_zoom_map: dict[str, list[float]] = {}

    out_meta = timeline.get("output") or timeline.get("canvas") or {}
    out_w = int(out_meta.get("width", 1920))
    out_h = int(out_meta.get("height", 1080))
    tl_zoom_map = {s["id"]: s["zoom_box"] for s in (timeline.get("sections") or []) if "zoom_box" in s}

    if plan_path.exists():
        with open(plan_path) as f:
            plan = json.load(f)
        for sec in plan.get("sections") or []:
            sid = sec["id"]
            sec_zoom_map[sid] = tl_zoom_map.get(sid) or sec["zoom_box"]
            for si in sec.get("sub_items") or []:
                sub_order_map[(sid, si["id"])] = int(si["order"])
                sub_kind_map[(sid, si["id"])] = str(si.get("kind", ""))
                sub_bbox_map[(sid, si["id"])] = [float(v) for v in si["bbox_1920"]]

    sec_sub_windows: dict[str, dict[str, list[float]]] = {}
    for st in timeline.get("strokes") or []:
        if st.get("stage") != "ink":
            continue
        sid = st.get("sec_id", "")
        sub_id = st.get("sub_id", "")
        if (sid, sub_id) not in sub_order_map:
            continue
        w = sec_sub_windows.setdefault(sid, {}).setdefault(sub_id, [1e9, -1e9])
        w[0] = min(w[0], float(st["begin"]))
        w[1] = max(w[1], float(st["end"]))

    temporal_inversions = []
    for sid, subs in sec_sub_windows.items():
        ordered = sorted(subs.items(), key=lambda kv: sub_order_map[(sid, kv[0])])
        for i in range(len(ordered) - 1):
            sub_a, (_, end_a) = ordered[i]
            sub_b, (beg_b, _) = ordered[i + 1]
            if end_a > beg_b + 0.01:
                temporal_inversions.append({
                    "sec_id": sid,
                    "earlier_sub": sub_a,
                    "earlier_end_s": round(end_a, 3),
                    "later_sub": sub_b,
                    "later_begin_s": round(beg_b, 3),
                })
                issues.append(f"SUB_ITEM_TIME_INVERSION: {sid} {sub_a}({end_a:.2f}s) > {sub_b}({beg_b:.2f}s)")

    # 2. Geometric line-by-line LTR check on text_block sub-items in elements_manifest.json
    ltr_violations = []
    checked_blocks = 0
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        for sec in manifest.get("sections") or []:
            sid = sec["id"]
            by_sub: dict[str, list[list[float]]] = {}
            for st in sec.get("ink_strokes") or []:
                sub_id = st.get("sub_id", "")
                if sub_kind_map.get((sid, sub_id)) != "text_block":
                    continue
                bbox = st.get("bbox_1920")
                if not bbox or len(bbox) != 4:
                    continue
                # Deduplicate consecutive strokes from the same connected component
                lst = by_sub.setdefault(sub_id, [])
                if not lst or lst[-1] != bbox:
                    lst.append(bbox)

            for sub_id, bboxes in by_sub.items():
                # Filter out tiny diacritics/dots AND circular badges / container outlines
                heights = sorted(b[3] for b in bboxes if 5.0 <= b[3] <= 45.0)
                if len(heights) < 4:
                    continue
                p75_h = float(np.percentile(heights, 75))
                core = [
                    b
                    for b in bboxes
                    if max(6.0, 0.48 * p75_h) <= b[3] <= max(36.0, 1.75 * p75_h)
                    and b[2] <= max(60.0, 4.0 * p75_h)
                ]
                if len(core) < 3:
                    continue
                checked_blocks += 1

                # Verify core glyphs progress top-to-bottom by line, LTR within line
                lines: list[tuple[float, float, list[list[float]]]] = []
                for b in core:
                    bx, by, bw, bh = b
                    by0, by1, bymid = by, by + bh, by + 0.5 * bh
                    best_l_idx = None
                    best_score = -1.0
                    for l_idx, (ly0, ly1, _litems) in enumerate(lines):
                        ov = min(by1, ly1) - max(by0, ly0)
                        lh = max(1.0, ly1 - ly0)
                        lymid = 0.5 * (ly0 + ly1)
                        if ov >= 0.35 * min(bh, lh) or abs(bymid - lymid) <= 0.48 * max(bh, lh):
                            # Prefer maximum vertical overlap, breaking ties in favor of latest line
                            score = ov + (1e-3 * l_idx)
                            if score > best_score:
                                best_score = score
                                best_l_idx = l_idx
                    if best_l_idx is not None:
                        _, _, litems = lines[best_l_idx]
                        if best_l_idx != len(lines) - 1:
                            ltr_violations.append({
                                "sec_id": sid,
                                "sub_id": sub_id,
                                "reason": "REVISITED_EARLIER_LINE",
                                "bbox": b,
                            })
                        elif bx < litems[-1][0] - 4.0:
                            ltr_violations.append({
                                "sec_id": sid,
                                "sub_id": sub_id,
                                "reason": "RIGHT_TO_LEFT_BACKTRACK",
                                "prev_x": round(litems[-1][0], 1),
                                "curr_x": round(bx, 1),
                            })
                        litems.append(b)
                        all_y0 = sorted(x[1] for x in litems)
                        all_y1 = sorted(x[1] + x[3] for x in litems)
                        lines[best_l_idx] = (float(np.median(all_y0)), float(np.median(all_y1)), litems)
                    else:
                        if lines and bymid < 0.5 * (lines[-1][0] + lines[-1][1]) - 4.0:
                            ltr_violations.append({
                                "sec_id": sid,
                                "sub_id": sub_id,
                                "reason": "LINE_JUMPED_UPWARD",
                                "prev_ymid": round(0.5 * (lines[-1][0] + lines[-1][1]), 1),
                                "curr_ymid": round(bymid, 1),
                            })
                        lines.append((by0, by1, [b]))

    if ltr_violations:
        issues.append(f"LTR_ORDER_VIOLATIONS: count={len(ltr_violations)} sample={ltr_violations[0]}")

    # 3. Extract 5 sequential mid-writing frames for ltr_progression.png
    target_picks = {
        "01_dss_okrs": ("sec_03_o1_krs", "sub_04_kr_1_1_text"),
        "02_ax_imperative": ("sec_03_inflection_point", None),
        "03_engaging_builder": ("sec_02_builder_persona", "sub_09_domain_experts_text"),
    }
    pick_sec, pick_sub = target_picks.get(slug, (None, None))
    if pick_sec is None or pick_sec not in sec_sub_windows:
        pick_sec = next(iter(sec_sub_windows.keys()), None)
    if pick_sec and (pick_sub is None or pick_sub not in sec_sub_windows[pick_sec]):
        # Pick longest-duration text_block in pick_sec
        cands = [
            (sub_id, w)
            for sub_id, w in sec_sub_windows.get(pick_sec, {}).items()
            if sub_kind_map.get((pick_sec, sub_id)) == "text_block"
        ]
        if not cands:
            cands = list(sec_sub_windows.get(pick_sec, {}).items())
        if cands:
            pick_sub = max(cands, key=lambda kv: kv[1][1] - kv[1][0])[0]

    ltr_crop_info = None
    if pick_sec and pick_sub and pick_sub in sec_sub_windows.get(pick_sec, {}):
        t0, t1 = sec_sub_windows[pick_sec][pick_sub]
        zx, zy, zw, zh = sec_zoom_map[pick_sec]
        bx, by, bw, bh = sub_bbox_map[(pick_sec, pick_sub)]
        # Project sub_bbox into out_w x out_h zoomed frame with 45px padding
        pad_x, pad_y = 45.0, 45.0
        fx0 = int(max(0, math.floor((bx - pad_x - zx) * float(out_w) / zw)))
        fy0 = int(max(0, math.floor((by - pad_y - zy) * float(out_h) / zh)))
        fx1 = int(min(out_w, math.ceil((bx + bw + pad_x - zx) * float(out_w) / zw)))
        fy1 = int(min(out_h, math.ceil((by + bh + pad_y - zy) * float(out_h) / zh)))
        tiles = []
        for frac in (0.18, 0.36, 0.56, 0.78, 1.0):
            ts = t0 + frac * (t1 - t0)
            _, frm = _read_frame_at_time(cap, fps, total_frames, ts)
            crop = frm[fy0:fy1, fx0:fx1]
            # Normalize tile width to 420px
            th = max(80, int(round(crop.shape[0] * (420.0 / max(1, crop.shape[1])))))
            tile = cv2.resize(crop, (420, th), interpolation=cv2.INTER_AREA)
            tile = put_label(tile, f"{int(frac*100)}% t={ts:.2f}s")
            tiles.append(tile)
        cv2.imwrite(str(audit_dir / "ltr_progression.png"), _build_tile_grid(tiles, 5, 1))
        ltr_crop_info = {"sec_id": pick_sec, "sub_id": pick_sub, "t_start_s": round(t0, 3), "t_end_s": round(t1, 3)}

    return {
        "checked_text_blocks": checked_blocks,
        "temporal_inversions": temporal_inversions,
        "ltr_violations": ltr_violations[:10],
        "ltr_violation_count": len(ltr_violations),
        "ltr_progression": ltr_crop_info,
        "issues": issues,
    }


def _dbfs(arr: np.ndarray) -> tuple[float, float]:
    if arr.size == 0:
        return -120.0, -120.0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    pk = float(np.max(np.abs(arr)))
    return round(20.0 * math.log10(rms + 1e-12), 2), round(20.0 * math.log10(pk + 1e-12), 2)


def _analyze_stage_audio(pcm: np.ndarray, windows: list[tuple[float, float]], sr: int = 48000) -> dict:
    """Compute 20ms-frame micro-silence fraction, burst RMS/peak, kurtosis, >3kHz energy, and mod PSD."""
    frame_len = int(0.020 * sr)  # 960 samples = 20ms
    burst_chunks: list[np.ndarray] = []
    all_chunks: list[np.ndarray] = []
    frame_rms_dbs: list[float] = []
    env_psds: list[np.ndarray] = []
    env_freqs_ref: np.ndarray | None = None

    for t0, t1 in windows:
        dur = t1 - t0
        pad = 0.020 if dur > 0.080 else 0.0
        i0 = max(0, int((t0 + pad) * sr))
        i1 = min(len(pcm), int((t1 - pad) * sr))
        if i1 - i0 < frame_len:
            continue
        seg = pcm[i0:i1]
        all_chunks.append(seg)

        n_frames = len(seg) // frame_len
        if n_frames < 1:
            continue
        frames = seg[: n_frames * frame_len].reshape(n_frames, frame_len)
        lin_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        db_rms = 20.0 * np.log10(lin_rms + 1e-12)
        frame_rms_dbs.extend(db_rms.tolist())

        active_idx = np.where(db_rms >= -50.0)[0]
        if active_idx.size > 0:
            burst_chunks.append(frames[active_idx].reshape(-1))

        if n_frames >= 16:
            env = lin_rms - np.mean(lin_rms)
            nperseg = min(len(env), 128)
            f_mod, p_mod = signal.welch(env, fs=50.0, nperseg=nperseg)
            if env_freqs_ref is None or len(f_mod) == len(env_freqs_ref):
                env_freqs_ref = f_mod
                env_psds.append(p_mod)

    if not frame_rms_dbs:
        return {
            "sil_frac": 1.0,
            "burst_rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "kurtosis": 0.0,
            "pct_above_3khz": 0.0,
            "pct_1500_3800": 0.0,
            "mod_peak_ratio_gt2hz": 0.0,
            "mod_peak_ratio_gt4hz": 0.0,
            "mod_freqs": np.array([]),
            "mod_psd": np.array([]),
        }

    frame_arr = np.asarray(frame_rms_dbs, dtype=np.float64)
    sil_frac = round(float(np.mean(frame_arr < -50.0)), 4)

    all_sig = np.concatenate(all_chunks) if all_chunks else np.array([], dtype=np.float32)
    burst_sig = np.concatenate(burst_chunks) if burst_chunks else np.array([], dtype=np.float32)
    burst_rms, _ = _dbfs(burst_sig)
    _, peak_db = _dbfs(all_sig)

    kurt = round(float(stats.kurtosis(burst_sig.astype(np.float64), fisher=False)), 3) if burst_sig.size >= 64 else 0.0

    pct_above_3k = 0.0
    pct_1500_3800 = 0.0
    if burst_sig.size >= 256:
        nperseg_sp = min(2048, burst_sig.size)
        f_sp, p_sp = signal.welch(burst_sig.astype(np.float64), fs=sr, nperseg=nperseg_sp)
        tot_p = float(np.sum(p_sp))
        if tot_p > 0:
            pct_above_3k = round(100.0 * float(np.sum(p_sp[f_sp >= 3000.0])) / tot_p, 2)
            pct_1500_3800 = round(100.0 * float(np.sum(p_sp[(f_sp >= 1500.0) & (f_sp <= 3800.0)])) / tot_p, 2)

    mod_ratio = 0.0
    mod_ratio_gt4 = 0.0
    avg_psd = np.array([])
    if env_psds and env_freqs_ref is not None:
        avg_psd = np.mean(np.vstack(env_psds), axis=0)
        hi = avg_psd[env_freqs_ref >= 2.0]
        if hi.size > 0 and np.median(hi) > 0:
            mod_ratio = round(float(np.max(hi) / np.median(hi)), 3)
        hi4 = avg_psd[env_freqs_ref >= 4.0]
        if hi4.size > 0 and np.median(hi4) > 0:
            mod_ratio_gt4 = round(float(np.max(hi4) / np.median(hi4)), 3)

    return {
        "sil_frac": sil_frac,
        "burst_rms_dbfs": burst_rms,
        "peak_dbfs": peak_db,
        "kurtosis": kurt,
        "pct_above_3khz": pct_above_3k,
        "pct_1500_3800": pct_1500_3800,
        "mod_peak_ratio_gt2hz": mod_ratio,
        "mod_peak_ratio_gt4hz": mod_ratio_gt4,
        "mod_freqs": env_freqs_ref if env_freqs_ref is not None else np.array([]),
        "mod_psd": avg_psd,
    }


def _render_audio_audit_png(
    pcm: np.ndarray,
    ink_windows: list[tuple[float, float]],
    fill_windows: list[tuple[float, float]],
    ink_stats: dict,
    fill_stats: dict,
    sil_rms: float,
    out_path: Path,
    sr: int = 48000,
    is_watercolor: bool = False,
) -> None:
    """Render waveform + 20ms RMS envelope, 0-14kHz spectrogram, and modulation PSD for ink & fill."""
    W, H = 1600, 860
    canvas = np.full((H, W, 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def _pick_rep_window(wins: list[tuple[float, float]], max_dur: float = 2.6) -> tuple[float, float]:
        if not wins:
            return (0.0, 1.0)
        # Prefer sec_02 (or longest up to max_dur)
        w = wins[1] if len(wins) > 1 and (wins[1][1] - wins[1][0]) >= 0.8 else max(wins, key=lambda x: x[1] - x[0])
        return (w[0], min(w[1], w[0] + max_dur))

    fill_title = "FILL (Watercolor Brush)" if is_watercolor else "FILL (Marker Sweep)"
    rows = [
        ("INK (Fineliner)", _pick_rep_window(ink_windows), ink_stats, (240, 190, 70)),
        (fill_title, _pick_rep_window(fill_windows), fill_stats, (80, 175, 250)),
    ]

    for r_idx, (title, (t0, t1), st_dict, col) in enumerate(rows):
        y_top = 24 + r_idx * 420
        row_h = 390
        i0 = max(0, int(t0 * sr))
        i1 = min(len(pcm), int(t1 * sr))
        seg = pcm[i0:i1] if i1 > i0 else np.zeros(sr, dtype=np.float32)

        cv2.putText(canvas, f"{title}  [{t0:.2f}s - {t1:.2f}s]", (20, y_top + 22), font, 0.65, (235, 240, 248), 1, cv2.LINE_AA)

        # Panel 1: Waveform + 20ms RMS envelope (x: 20..560)
        px0, py0, pw, ph = 20, y_top + 38, 540, 330
        cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (34, 38, 48), -1)
        mid_y = py0 + ph // 2
        cv2.line(canvas, (px0, mid_y), (px0 + pw, mid_y), (62, 68, 80), 1)
        # Draw waveform min/max per column
        step = max(1, len(seg) // pw)
        pk_scale = max(0.05, float(np.max(np.abs(seg))) * 1.1)
        for cx in range(pw):
            c0 = cx * step
            c1 = min(len(seg), c0 + step)
            if c0 >= len(seg):
                break
            chunk = seg[c0:c1]
            y_hi = int(mid_y - (float(np.max(chunk)) / pk_scale) * (ph * 0.44))
            y_lo = int(mid_y - (float(np.min(chunk)) / pk_scale) * (ph * 0.44))
            cv2.line(canvas, (px0 + cx, y_hi), (px0 + cx, y_lo), col, 1)

        # Overlay 20ms RMS envelope (dBFS -70..0 mapped bottom..top)
        frame_len = int(0.020 * sr)
        n_fr = len(seg) // frame_len
        if n_fr >= 2:
            fr_rms = np.sqrt(np.mean(seg[: n_fr * frame_len].reshape(n_fr, frame_len).astype(np.float64) ** 2, axis=1))
            fr_db = np.clip(20.0 * np.log10(fr_rms + 1e-12), -70.0, 0.0)
            pts = []
            for fi, db in enumerate(fr_db):
                ex = int(px0 + (fi / max(1, n_fr - 1)) * (pw - 1))
                ey = int(py0 + ph - ((db + 70.0) / 70.0) * (ph - 10) - 5)
                pts.append((ex, ey))
            for k in range(len(pts) - 1):
                cv2.line(canvas, pts[k], pts[k + 1], (255, 255, 255), 1, cv2.LINE_AA)
            # -50 dBFS threshold line
            th_y = int(py0 + ph - ((-50.0 + 70.0) / 70.0) * (ph - 10) - 5)
            for dx in range(px0, px0 + pw, 12):
                cv2.line(canvas, (dx, th_y), (min(px0 + pw, dx + 6), th_y), (120, 220, 140), 1)
        cv2.putText(canvas, "Waveform + 20ms RMS (green=-50dBFS)", (px0 + 8, py0 + 20), font, 0.48, (215, 220, 230), 1, cv2.LINE_AA)

        # Panel 2: Spectrogram 0-14 kHz (x: 580..1120)
        sx0, sy0, sw, sh = 580, y_top + 38, 540, 330
        if len(seg) >= 512:
            f_stft, _t_stft, zxx = signal.stft(seg.astype(np.float64), fs=sr, nperseg=512, noverlap=384)
            f_mask = f_stft <= 14000.0
            mag_db = 20.0 * np.log10(np.abs(zxx[f_mask, :]) + 1e-9)
            vmax = float(np.max(mag_db))
            vmin = vmax - 65.0
            norm = np.clip((mag_db - vmin) / max(1.0, vmax - vmin), 0.0, 1.0)
            u8 = np.flipud((norm * 255.0).astype(np.uint8))
            spec_bgr = cv2.applyColorMap(cv2.resize(u8, (sw, sh), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
        else:
            spec_bgr = np.full((sh, sw, 3), 34, dtype=np.uint8)
        canvas[sy0 : sy0 + sh, sx0 : sx0 + sw] = spec_bgr
        # 3 kHz reference line
        y_3k = int(sy0 + sh - (3000.0 / 14000.0) * sh)
        for dx in range(sx0, sx0 + sw, 12):
            cv2.line(canvas, (dx, y_3k), (min(sx0 + sw, dx + 6), y_3k), (120, 240, 240), 1)
        cv2.putText(canvas, "Spectrogram 0-14 kHz (cyan=3kHz)", (sx0 + 8, sy0 + 20), font, 0.48, (240, 240, 245), 1, cv2.LINE_AA)

        # Panel 3: Modulation PSD 0-25 Hz + metrics summary (x: 1140..1580)
        mx0, my0, mw, mh = 1140, y_top + 38, 440, 195
        cv2.rectangle(canvas, (mx0, my0), (mx0 + mw, my0 + mh), (34, 38, 48), -1)
        mf = st_dict["mod_freqs"]
        mp = st_dict["mod_psd"]
        if len(mf) >= 2 and float(np.max(mp)) > 0:
            mp_norm = mp / float(np.max(mp))
            m_pts = []
            for f_val, p_val in zip(mf, mp_norm):
                cx = int(mx0 + (float(f_val) / 25.0) * (mw - 20) + 10)
                cy = int(my0 + mh - float(p_val) * (mh - 35) - 10)
                m_pts.append((cx, cy))
            for k in range(len(m_pts) - 1):
                cv2.line(canvas, m_pts[k], m_pts[k + 1], col, 2, cv2.LINE_AA)
            x_2hz = int(mx0 + (2.0 / 25.0) * (mw - 20) + 10)
            cv2.line(canvas, (x_2hz, my0 + 25), (x_2hz, my0 + mh - 5), (120, 220, 140), 1)
        cv2.putText(canvas, f"Env Mod PSD 0-25Hz (ratio={st_dict['mod_peak_ratio_gt2hz']:.2f})", (mx0 + 8, my0 + 20), font, 0.46, (220, 225, 235), 1, cv2.LINE_AA)

        # Metrics readout card below PSD
        bx0, by0, bw, bh = 1140, y_top + 245, 440, 123
        cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (30, 34, 42), -1)
        lines = [
            f"sil_frac (-50dBFS): {st_dict['sil_frac']:.3f}   kurt: {st_dict['kurtosis']:.2f}",
            f"energy >3kHz:       {st_dict['pct_above_3khz']:.1f}%",
            f"burst_rms / peak:   {st_dict['burst_rms_dbfs']:.1f} / {st_dict['peak_dbfs']:.1f} dBFS",
            f"silent_gap_rms:     {sil_rms:.1f} dBFS",
        ]
        for li, line in enumerate(lines):
            cv2.putText(canvas, line, (bx0 + 12, by0 + 26 + li * 26), font, 0.50, (230, 235, 240), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def audit_marker_audio(mp4_path: Path, probe: dict, timeline: dict, audit_dir: Path) -> dict:
    """Verify AAC 48kHz audio, < -80 dBFS silent gaps, and acoustic realism metrics."""
    issues: list[str] = []
    audio_meta = probe.get("audio")
    if not audio_meta:
        return {"has_audio": False, "issues": ["MISSING_AUDIO_STREAM"]}
    if audio_meta["codec"] != "aac" or audio_meta["sample_rate"] != 48000:
        issues.append(f"BAD_AUDIO_FORMAT: {audio_meta}")

    sr = 48000
    raw_pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    )
    pcm = np.frombuffer(raw_pcm, dtype=np.float32)
    n_samples = len(pcm)
    if n_samples == 0:
        return {"has_audio": True, "issues": ["EMPTY_PCM_AUDIO"]}

    sections = timeline.get("sections") or []
    ink_windows = [(float(s["t_ink_start"]), float(s["t_ink_end"])) for s in sections if "t_ink_start" in s and "t_ink_end" in s]
    fill_windows = [(float(s["t_fill_start"]), float(s["t_fill_end"])) for s in sections if "t_fill_start" in s and "t_fill_end" in s]

    any_pad = np.zeros(n_samples, dtype=bool)
    for t0, t1 in ink_windows + fill_windows:
        p0 = max(0, int((t0 - 0.045) * sr))
        p1 = min(n_samples, int((t1 + 0.045) * sr))
        any_pad[p0:p1] = True
    for st in timeline.get("strokes") or []:
        p0 = max(0, int((float(st["begin"]) - 0.045) * sr))
        p1 = min(n_samples, int((float(st["end"]) + 0.045) * sr))
        any_pad[p0:p1] = True

    silent_mask = ~any_pad
    silent_mask[: min(n_samples, int(0.030 * sr))] = False
    silent_mask[max(0, n_samples - int(0.050 * sr)) :] = False

    sil_rms, sil_pk = _dbfs(pcm[silent_mask])
    ink_stats = _analyze_stage_audio(pcm, ink_windows, sr)
    fill_stats = _analyze_stage_audio(pcm, fill_windows, sr)
    is_watercolor = str((timeline.get("fill_style") or {}).get("style", "marker")).lower() == "watercolor"

    _render_audio_audit_png(
        pcm, ink_windows, fill_windows, ink_stats, fill_stats, sil_rms, audit_dir / "audio_audit.png", sr, is_watercolor=is_watercolor
    )

    if sil_rms >= -80.0:
        issues.append(f"AUDIO_NON_SILENT_GAP: silent_rms={sil_rms} dBFS >= -80.0")
    if not (0.12 <= ink_stats["sil_frac"] <= 0.55):
        issues.append(f"AUDIO_INK_SIL_FRAC_OUT_OF_RANGE: {ink_stats['sil_frac']} not in [0.12, 0.55]")
    if not ((0.15 if is_watercolor else 0.18) <= fill_stats["sil_frac"] <= 0.65):
        issues.append(f"AUDIO_FILL_SIL_FRAC_OUT_OF_RANGE: {fill_stats['sil_frac']} not in [{0.15 if is_watercolor else 0.18}, 0.65]")
    if ink_stats["kurtosis"] < 5.0:
        issues.append(f"AUDIO_INK_LOW_KURTOSIS: {ink_stats['kurtosis']} < 5.0")
    if ink_stats["pct_above_3khz"] < 30.0:
        issues.append(f"AUDIO_INK_LOW_HF: >3kHz={ink_stats['pct_above_3khz']}% < 30%")
    if not (-28.0 <= ink_stats["burst_rms_dbfs"] <= -14.0):
        issues.append(f"AUDIO_INK_BURST_RMS_OUT_OF_RANGE: {ink_stats['burst_rms_dbfs']} dBFS not in [-28, -14]")
    if ink_stats["peak_dbfs"] >= -1.0:
        issues.append(f"AUDIO_INK_PEAK_HIGH: {ink_stats['peak_dbfs']} dBFS >= -1.0")
    if fill_stats["peak_dbfs"] >= -1.0:
        issues.append(f"AUDIO_FILL_PEAK_HIGH: {fill_stats['peak_dbfs']} dBFS >= -1.0")

    if is_watercolor:
        if fill_stats["mod_peak_ratio_gt4hz"] >= 10.0:
            issues.append(f"AUDIO_WC_FILL_PERIODIC_MOD: mod_peak_ratio_gt4hz={fill_stats['mod_peak_ratio_gt4hz']} >= 10.0")
        if not (2.5 <= fill_stats["kurtosis"] <= 14.0):
            issues.append(f"AUDIO_WC_FILL_KURTOSIS_OUT_OF_RANGE: {fill_stats['kurtosis']} not in [2.5, 14.0]")
        # Bimodal U-shaped paintbrush (W2): scoops scratchy 1.5-3.8 kHz mids while allowing airy 5-16 kHz bristle whisper
        if fill_stats.get("pct_1500_3800", 0.0) > 28.0:
            issues.append(f"AUDIO_WC_FILL_SCRATCHY_MIDS: 1.5-3.8kHz={fill_stats['pct_1500_3800']}% > 28.0%")
        if not (-34.0 <= fill_stats["burst_rms_dbfs"] <= -22.0):
            issues.append(f"AUDIO_WC_FILL_BURST_RMS_OUT_OF_RANGE: {fill_stats['burst_rms_dbfs']} dBFS not in [-34, -22]")
        if fill_stats["burst_rms_dbfs"] > ink_stats["burst_rms_dbfs"] - 2.0:
            issues.append(
                f"AUDIO_WC_FILL_NOT_QUIETER_THAN_INK: fill={fill_stats['burst_rms_dbfs']} vs ink={ink_stats['burst_rms_dbfs']}"
            )
    else:
        if fill_stats["mod_peak_ratio_gt2hz"] >= 8.0:
            issues.append(f"AUDIO_FILL_PERIODIC_MOD: mod_peak_ratio={fill_stats['mod_peak_ratio_gt2hz']} >= 8.0")
        if fill_stats["kurtosis"] < 5.0:
            issues.append(f"AUDIO_FILL_LOW_KURTOSIS: {fill_stats['kurtosis']} < 5.0")
        if fill_stats["pct_above_3khz"] < 30.0:
            issues.append(f"AUDIO_FILL_LOW_HF: >3kHz={fill_stats['pct_above_3khz']}% < 30%")
        if not (-28.0 <= fill_stats["burst_rms_dbfs"] <= -14.0):
            issues.append(f"AUDIO_FILL_BURST_RMS_OUT_OF_RANGE: {fill_stats['burst_rms_dbfs']} dBFS not in [-28, -14]")

    return {
        "has_audio": True,
        "audio_mode": "foley",
        "fill_style": "watercolor" if is_watercolor else "marker",
        **audio_meta,
        "silent_samples_pct": round(100.0 * float(np.mean(silent_mask)), 2),
        "silent_rms_dbfs": sil_rms,
        "silent_peak_dbfs": sil_pk,
        "ink_sil_frac": ink_stats["sil_frac"],
        "ink_kurt": ink_stats["kurtosis"],
        "ink_pct_above_3khz": ink_stats["pct_above_3khz"],
        "ink_mod_peak_ratio_gt2hz": ink_stats["mod_peak_ratio_gt2hz"],
        "ink_rms_dbfs": ink_stats["burst_rms_dbfs"],
        "ink_peak_dbfs": ink_stats["peak_dbfs"],
        "fill_sil_frac": fill_stats["sil_frac"],
        "fill_kurt": fill_stats["kurtosis"],
        "fill_pct_above_3khz": fill_stats["pct_above_3khz"],
        "fill_mod_peak_ratio_gt2hz": fill_stats["mod_peak_ratio_gt2hz"],
        "fill_mod_peak_ratio_gt4hz": fill_stats["mod_peak_ratio_gt4hz"],
        "fill_rms_dbfs": fill_stats["burst_rms_dbfs"],
        "fill_peak_dbfs": fill_stats["peak_dbfs"],
        "issues": issues,
    }


def _render_music_audio_audit_png(
    mono: np.ndarray,
    sr: int,
    audio_mode: str,
    stats_dict: dict,
    out_path: Path,
) -> None:
    """Render full-track waveform + 50ms RMS, ending fade-out zoom, 0-14kHz spectrogram, and metrics."""
    W, H = 1600, 860
    canvas = np.full((H, W, 3), 24, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    badge = "MIX: Foley + Lyria" if audio_mode == "mix" else "MUSIC: Lyria Only"
    col = (120, 210, 150) if audio_mode == "mix" else (180, 140, 255)
    dur_s = len(mono) / max(1, sr)

    cv2.putText(
        canvas,
        f"Audio Audit ({badge})  duration={dur_s:.2f}s  48kHz Stereo AAC",
        (24, 34),
        font,
        0.72,
        (240, 244, 250),
        1,
        cv2.LINE_AA,
    )

    px0, py0, pw, ph = 24, 54, 1552, 336
    cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (34, 38, 48), -1)
    mid_y = py0 + ph // 2
    cv2.line(canvas, (px0, mid_y), (px0 + pw, mid_y), (62, 68, 80), 1)
    step = max(1, len(mono) // pw)
    pk_scale = max(0.05, float(np.max(np.abs(mono))) * 1.1)
    for cx in range(pw):
        c0 = cx * step
        c1 = min(len(mono), c0 + step)
        if c0 >= len(mono):
            break
        chunk = mono[c0:c1]
        y_hi = int(mid_y - (float(np.max(chunk)) / pk_scale) * (ph * 0.44))
        y_lo = int(mid_y - (float(np.min(chunk)) / pk_scale) * (ph * 0.44))
        cv2.line(canvas, (px0 + cx, y_hi), (px0 + cx, y_lo), col, 1)

    frame_len = int(0.050 * sr)
    n_fr = len(mono) // frame_len
    if n_fr >= 2:
        fr_rms = np.sqrt(np.mean(mono[: n_fr * frame_len].reshape(n_fr, frame_len).astype(np.float64) ** 2, axis=1))
        fr_db = np.clip(20.0 * np.log10(fr_rms + 1e-12), -70.0, 0.0)
        pts = [
            (
                int(px0 + (fi / max(1, n_fr - 1)) * (pw - 1)),
                int(py0 + ph - ((db + 70.0) / 70.0) * (ph - 12) - 6),
            )
            for fi, db in enumerate(fr_db)
        ]
        for k in range(len(pts) - 1):
            cv2.line(canvas, pts[k], pts[k + 1], (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Full Track Waveform + 50ms RMS Envelope", (px0 + 10, py0 + 22), font, 0.52, (225, 230, 238), 1, cv2.LINE_AA)

    fx0, fy0, fw, fh = 24, 420, 520, 410
    cv2.rectangle(canvas, (fx0, fy0), (fx0 + fw, fy0 + fh), (34, 38, 48), -1)
    tail_n = min(len(mono), int(4.0 * sr))
    tail_seg = mono[len(mono) - tail_n :] if tail_n > 0 else mono
    t_mid_y = fy0 + fh // 2
    cv2.line(canvas, (fx0, t_mid_y), (fx0 + fw, t_mid_y), (62, 68, 80), 1)
    t_step = max(1, len(tail_seg) // fw)
    t_pk = max(0.05, float(np.max(np.abs(tail_seg))) * 1.1)
    for cx in range(fw):
        c0 = cx * t_step
        c1 = min(len(tail_seg), c0 + t_step)
        if c0 >= len(tail_seg):
            break
        chunk = tail_seg[c0:c1]
        y_hi = int(t_mid_y - (float(np.max(chunk)) / t_pk) * (fh * 0.42))
        y_lo = int(t_mid_y - (float(np.min(chunk)) / t_pk) * (fh * 0.42))
        cv2.line(canvas, (fx0 + cx, y_hi), (fx0 + cx, y_lo), col, 1)
    cv2.putText(canvas, f"Ending Fade-Out Zoom (last {tail_n / sr:.1f}s)", (fx0 + 10, fy0 + 22), font, 0.50, (225, 230, 238), 1, cv2.LINE_AA)

    sx0, sy0, sw, sh = 564, 420, 540, 410
    mid_start = max(0, (len(mono) // 2) - int(6.0 * sr))
    mid_end = min(len(mono), mid_start + int(12.0 * sr))
    spec_seg = mono[mid_start:mid_end]
    if len(spec_seg) >= 1024:
        f_stft, _t_stft, zxx = signal.stft(spec_seg.astype(np.float64), fs=sr, nperseg=1024, noverlap=768)
        f_mask = f_stft <= 14000.0
        mag_db = 20.0 * np.log10(np.abs(zxx[f_mask, :]) + 1e-9)
        vmax = float(np.max(mag_db))
        vmin = vmax - 70.0
        norm = np.clip((mag_db - vmin) / max(1.0, vmax - vmin), 0.0, 1.0)
        u8 = np.flipud((norm * 255.0).astype(np.uint8))
        spec_bgr = cv2.applyColorMap(cv2.resize(u8, (sw, sh), interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    else:
        spec_bgr = np.full((sh, sw, 3), 34, dtype=np.uint8)
    canvas[sy0 : sy0 + sh, sx0 : sx0 + sw] = spec_bgr
    cv2.putText(canvas, "Mid-Track Spectrogram (0-14 kHz)", (sx0 + 10, sy0 + 22), font, 0.50, (240, 240, 245), 1, cv2.LINE_AA)

    bx0, by0, bw, bh = 1124, 420, 452, 410
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (30, 34, 42), -1)
    lines = [
        f"Mode:             {badge}",
        f"Overall RMS:      {stats_dict['overall_rms_dbfs']:.2f} dBFS",
        f"Peak Level:       {stats_dict['peak_dbfs']:.2f} dBFS",
        f"Mid RMS:          {stats_dict['mid_rms_dbfs']:.2f} dBFS",
        f"Tail 0.25s RMS:   {stats_dict['tail_rms_dbfs']:.2f} dBFS",
        f"Fade-Out Drop:    {stats_dict['fade_out_drop_db']:.2f} dB",
    ]
    if audio_mode == "mix":
        lines.extend([
            f"Active Foley RMS: {stats_dict.get('active_rms_dbfs', 0.0):.2f} dBFS",
            f"Pause Bed RMS:    {stats_dict.get('pause_rms_dbfs', 0.0):.2f} dBFS",
            f"Foley Lift:       +{stats_dict.get('foley_lift_db', 0.0):.2f} dB",
        ])
    m_info = stats_dict.get("music_meta") or {}
    if m_info:
        lines.extend([
            f"Lyria Model:      {m_info.get('model') or 'local-file'}",
            f"Raw / Looped:     {m_info.get('raw_duration_s', 0.0):.1f}s (loop={m_info.get('looped')}, x{m_info.get('loop_count', 1)})",
        ])
    lines.append(f"Issues:           {len(stats_dict['issues'])}")
    for li, line in enumerate(lines):
        cv2.putText(canvas, line, (bx0 + 16, by0 + 36 + li * 28), font, 0.52, (230, 235, 242), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def audit_music_audio(
    mp4_path: Path,
    probe: dict,
    timeline: dict,
    audit_dir: Path,
    audio_mode: str,
    music_meta: dict | None = None,
) -> dict:
    """Verify AAC 48kHz stereo music / mix track balance, no clipping, fade-out, and mix foley lift."""
    issues: list[str] = []
    audio_meta = probe.get("audio")
    if not audio_meta:
        return {"has_audio": False, "audio_mode": audio_mode, "issues": ["MISSING_AUDIO_STREAM"]}
    if audio_meta["codec"] != "aac" or audio_meta["sample_rate"] != 48000 or audio_meta["channels"] != 2:
        issues.append(f"BAD_MUSIC_AUDIO_FORMAT: {audio_meta} (expected aac 48000Hz 2ch)")

    sr = 48000
    raw_pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    )
    pcm_st = np.frombuffer(raw_pcm, dtype=np.float32).reshape(-1, 2)
    n_samples = len(pcm_st)
    if n_samples == 0:
        return {"has_audio": True, "audio_mode": audio_mode, "issues": ["EMPTY_PCM_AUDIO"]}

    mono = 0.5 * (pcm_st[:, 0].astype(np.float64) + pcm_st[:, 1].astype(np.float64))
    audio_dur = n_samples / sr
    if abs(audio_dur - float(probe.get("duration_s", audio_dur))) > 0.35:
        issues.append(f"AUDIO_DURATION_MISMATCH: audio={audio_dur:.2f}s vs video={probe.get('duration_s')}s")

    overall_rms, _ = _dbfs(mono)
    _, peak_db = _dbfs(pcm_st.reshape(-1))

    m0 = min(n_samples - 1, int(0.5 * sr))
    m1 = max(m0 + 1, n_samples - int(2.5 * sr))
    if m1 - m0 < int(1.0 * sr):
        m0 = n_samples // 4
        m1 = max(m0 + 1, (3 * n_samples) // 4)
    mid_rms, _ = _dbfs(mono[m0:m1])

    tail_n = min(n_samples, int(0.25 * sr))
    tail_rms, _ = _dbfs(mono[n_samples - tail_n :])
    fade_out_drop = round(mid_rms - tail_rms, 2)

    if not (-36.0 <= overall_rms <= -10.0):
        issues.append(f"MUSIC_RMS_OUT_OF_RANGE: {overall_rms} dBFS not in [-36.0, -10.0]")
    if peak_db > -0.3:
        issues.append(f"MUSIC_PEAK_CLIPPING: {peak_db} dBFS > -0.3")
    if fade_out_drop < 6.0:
        issues.append(f"MUSIC_MISSING_FADE_OUT: mid-tail drop={fade_out_drop} dB < 6.0 dB")

    result: dict = {
        "has_audio": True,
        "audio_mode": audio_mode,
        **audio_meta,
        "audio_duration_s": round(audio_dur, 3),
        "overall_rms_dbfs": overall_rms,
        "peak_dbfs": peak_db,
        "mid_rms_dbfs": mid_rms,
        "tail_rms_dbfs": tail_rms,
        "fade_out_drop_db": fade_out_drop,
        "music_meta": music_meta,
    }

    if audio_mode == "mix":
        sections = timeline.get("sections") or []
        win_mask = np.zeros(n_samples, dtype=bool)
        for s in sections:
            for k0, k1 in (("t_ink_start", "t_ink_end"), ("t_fill_start", "t_fill_end")):
                if k0 in s and k1 in s:
                    p0 = max(0, int(float(s[k0]) * sr))
                    p1 = min(n_samples, int(float(s[k1]) * sr))
                    win_mask[p0:p1] = True
        if not np.any(win_mask):
            for st in timeline.get("strokes") or []:
                p0 = max(0, int(float(st["begin"]) * sr))
                p1 = min(n_samples, int(float(st["end"]) * sr))
                win_mask[p0:p1] = True

        edge_pad = min(n_samples // 4, int(0.5 * sr))
        valid = np.ones(n_samples, dtype=bool)
        valid[:edge_pad] = False
        valid[max(0, n_samples - int(2.5 * sr)) :] = False
        act_m = win_mask & valid
        pau_m = (~win_mask) & valid
        if np.any(act_m) and np.any(pau_m):
            act_rms, _ = _dbfs(mono[act_m])
            pau_rms, _ = _dbfs(mono[pau_m])
            lift = round(act_rms - pau_rms, 2)
            result["active_rms_dbfs"] = act_rms
            result["pause_rms_dbfs"] = pau_rms
            result["foley_lift_db"] = lift
            if lift < 0.5:
                issues.append(f"MIX_FOLEY_NOT_AUDIBLE: active={act_rms} vs pause={pau_rms} (lift={lift} dB < 0.5)")

    result["issues"] = issues
    _render_music_audio_audit_png(mono, sr, audio_mode, result, audit_dir / "audio_audit.png")
    return result


def _resolve_audit_audio_mode(out_dir: Path, suffix: str, requested_mode: str) -> tuple[str, dict | None]:
    meta_cand = out_dir / (f"music_meta{suffix}.json" if suffix else "music_meta.json")
    music_meta: dict | None = None
    if meta_cand.exists():
        try:
            music_meta = json.loads(meta_cand.read_text(encoding="utf-8"))
        except Exception:
            music_meta = None
    if requested_mode != "auto":
        return requested_mode, music_meta
    if music_meta and music_meta.get("audio_mode") in ("mix", "music"):
        return str(music_meta["audio_mode"]), music_meta
    return "foley", music_meta


def audit_custom_backgrounds(
    slug: str,
    out_dir: Path,
    audit_dir: Path,
    out_w: int = 1920,
    out_h: int = 1080,
    overview_box: list[float] | None = None,
    aspect_ratio: str = "auto",
) -> dict:
    """Verify --bg-color and --bg-image + --bg-multiply CLI rendering produces valid composites."""
    issues: list[str] = []
    animate_py = ROOT / "svg_anim" / "animate_svg.py"
    struct_svg = out_dir / f"{slug}_structured.svg"
    if not animate_py.exists() or not struct_svg.exists():
        return {"pass": False, "issues": ["MISSING_ANIMATE_PY_OR_SVG"]}

    ov = overview_box or [0.0, 0.0, float(out_w), float(out_h)]
    ov_str = " ".join(f"{float(v):g}" for v in ov)

    def _reveal_end_frame(svg_file: Path) -> np.ndarray:
        root_el = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        # Reveal all strokes & set overview viewBox to verify final composited frame
        root_el.attrib["viewBox"] = ov_str
        root_el.attrib["width"] = str(out_w)
        root_el.attrib["height"] = str(out_h)
        for el in root_el.iter():
            tag = el.tag.split("}")[-1]
            if tag == "path":
                if "stroke-dashoffset" in el.attrib:
                    el.attrib["stroke-dashoffset"] = "0"
            elif tag in ("animate", "animateTransform", "set"):
                el.attrib["begin"] = "99999s"
        b = resvg_py.svg_to_bytes(svg_string=ET.tostring(root_el, encoding="unicode"), width=out_w, height=out_h)
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)

    with tempfile.TemporaryDirectory(prefix="custom_bg_") as tmp_dir:
        tmp = Path(tmp_dir)
        # 1. Custom --bg-color "#f5efe6"
        color_svg = tmp / "bg_color.svg"
        color_tl = tmp / "bg_color_tl.json"
        subprocess.run(
            [
                sys.executable,
                str(animate_py),
                "--svg",
                str(struct_svg),
                "--structure-plan",
                str(out_dir / "structure_plan.json"),
                "--manifest",
                str(out_dir / "elements_manifest.json"),
                "--output-svg",
                str(color_svg),
                "--output-timeline",
                str(color_tl),
                "--aspect-ratio",
                aspect_ratio,
                "--bg-color",
                "#f5efe6",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        color_bgr = _reveal_end_frame(color_svg)
        color_paper_rgb = sample_paper_rgb(color_bgr)
        if max(abs(color_paper_rgb[0] - 245), abs(color_paper_rgb[1] - 239), abs(color_paper_rgb[2] - 230)) > 4:
            issues.append(f"CUSTOM_BG_COLOR_MISMATCH: got {color_paper_rgb}, expected ~[245, 239, 230]")

        # 2. Custom --bg-image + --bg-multiply (blue-tinted textured grid)
        bg_img_path = tmp / "custom_bg.png"
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        bg_test = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        bg_test[:, :, 0] = np.clip(225 + 18 * np.sin(xx / 60.0), 180, 250).astype(np.uint8)  # B
        bg_test[:, :, 1] = np.clip(235 + 10 * np.cos(yy / 60.0), 190, 250).astype(np.uint8)  # G
        bg_test[:, :, 2] = 242  # R
        bg_test[::60, :, :] = [205, 215, 225]
        bg_test[:, ::60, :] = [205, 215, 225]
        cv2.imwrite(str(bg_img_path), bg_test)

        img_svg = tmp / "bg_img.svg"
        img_tl = tmp / "bg_img_tl.json"
        subprocess.run(
            [
                sys.executable,
                str(animate_py),
                "--svg",
                str(struct_svg),
                "--structure-plan",
                str(out_dir / "structure_plan.json"),
                "--manifest",
                str(out_dir / "elements_manifest.json"),
                "--output-svg",
                str(img_svg),
                "--output-timeline",
                str(img_tl),
                "--aspect-ratio",
                aspect_ratio,
                "--bg-image",
                str(bg_img_path),
                "--bg-multiply",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        img_root = ET.fromstring(img_svg.read_text(encoding="utf-8"))
        has_bg_img_el = any(el.attrib.get("id") == "bg_image" and (el.attrib.get("href") or "").startswith("data:image/") for el in img_root.iter())
        if not has_bg_img_el:
            issues.append("CUSTOM_BG_IMAGE_NOT_EMBEDDED")
        img_bgr = _reveal_end_frame(img_svg)
        img_paper_rgb = sample_paper_rgb(img_bgr)
        if img_paper_rgb == [255, 255, 255]:
            issues.append("CUSTOM_BG_IMAGE_NOT_VISIBLE_IN_RENDER")

        # Save side-by-side custom_bg_check.png
        hw, hh = out_w // 2, out_h // 2
        left = put_label(cv2.resize(color_bgr, (hw, hh), interpolation=cv2.INTER_AREA), f"--bg-color #f5efe6 (paper={color_paper_rgb})")
        right = put_label(cv2.resize(img_bgr, (hw, hh), interpolation=cv2.INTER_AREA), f"--bg-image + --bg-multiply (paper={img_paper_rgb})")
        sep = np.full((hh, 6, 3), 38, dtype=np.uint8)
        cv2.imwrite(str(audit_dir / "custom_bg_check.png"), np.hstack([left, sep, right]))

    return {
        "pass": len(issues) == 0,
        "bg_color_paper_rgb": color_paper_rgb,
        "bg_image_paper_rgb": img_paper_rgb,
        "issues": issues,
    }


def audit_ax_and_badges(
    timeline: dict,
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
    audit_dir: Path,
) -> dict:
    """Extract Stage A End vs Stage B End crops for (AX), sec_06 (1..6), and sec_04 (1..2)."""
    sec_map = {s["id"]: s for s in timeline.get("sections") or []}
    targets = [
        ("sec_01_title_banner", "(AX) Title", (670, 10, 250, 145)),
        ("sec_06_six_rules_agx", "sec_06 Badges 1..6", (645, 575, 455, 340)),
        ("sec_04_winner_takes_all", "sec_04 Badges 1..2", (20, 595, 310, 235)),
        ("sec_05_five_stage_lifecycle", "sec_05 PROPENSITY/EFFICACY", (680, 280, 600, 170)),
    ]
    tiles = []
    tile_w, tile_h = 640, 360
    summary = []
    for sid, label, (bx, by, bw, bh) in targets:
        sec = sec_map.get(sid)
        if not sec:
            continue
        zx, zy, zw, zh = [float(v) for v in sec["zoom_box"]]
        t_a = 0.5 * (float(sec["t_ink_end"]) + float(sec["t_fill_start"]))
        t_b = max(float(sec["t_fill_end"]), float(sec["t_end"]) - 0.04)

        _, f_a = _read_frame_at_time(cap, fps, total_frames, t_a)
        _, f_b = _read_frame_at_time(cap, fps, total_frames, t_b)

        fx0 = int(max(0, math.floor((bx - zx) * 1920.0 / zw)))
        fy0 = int(max(0, math.floor((by - zy) * 1080.0 / zh)))
        fx1 = int(min(1920, math.ceil((bx + bw - zx) * 1920.0 / zw)))
        fy1 = int(min(1080, math.ceil((by + bh - zy) * 1080.0 / zh)))

        ca = f_a[fy0:fy1, fx0:fx1]
        cb = f_b[fy0:fy1, fx0:fx1]
        # Fit cleanly inside 640x360 preserving aspect ratio on dark slate pad
        def _fit(img: np.ndarray, tag: str) -> np.ndarray:
            h, w = img.shape[:2]
            sc = min(tile_w / max(1, w), tile_h / max(1, h))
            nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
            rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_NEAREST)
            out = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
            oy, ox = (tile_h - nh) // 2, (tile_w - nw) // 2
            out[oy : oy + nh, ox : ox + nw] = rs
            return put_label(out, tag)

        tiles.append(_fit(ca, f"{label} | Stage A End {t_a:.2f}s"))
        tiles.append(_fit(cb, f"{label} | Stage B End {t_b:.2f}s"))

        dark_frac_a = round(float(np.mean(np.min(ca, axis=2) < 110)), 4)
        dark_frac_b = round(float(np.mean(np.min(cb, axis=2) < 110)), 4)
        summary.append({
            "sec_id": sid,
            "t_stage_a_s": round(t_a, 3),
            "t_stage_b_s": round(t_b, 3),
            "stage_a_dark_frac": dark_frac_a,
            "stage_b_dark_frac": dark_frac_b,
        })

    if tiles:
        cv2.imwrite(str(audit_dir / "ax_and_badges_check.png"), _build_tile_grid(tiles, 2, len(tiles) // 2))
    return {"checked": summary}


def _warp_canvas_ref_to_output(
    img_canvas: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    out_w: int,
    out_h: int,
    overview_box: list[float],
    border_val: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Project a (canvas_h, canvas_w) reference image into (out_h, out_w) through overview_box."""
    vx, vy, vw, vh = [float(v) for v in overview_box]
    if abs(vx) < 1e-2 and abs(vy) < 1e-2 and abs(vw - canvas_w) < 1e-2 and abs(vh - canvas_h) < 1e-2 and out_w == canvas_w and out_h == canvas_h:
        return img_canvas
    sx = vw / float(out_w)
    sy = vh / float(out_h)
    m_inv = np.array([[sx, 0.0, vx], [0.0, sy, vy]], dtype=np.float32)
    return cv2.warpAffine(
        img_canvas,
        m_inv,
        (out_w, out_h),
        flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def run_anim_gate(slug: str, out_dir: Path, audit_dir: Path, suffix: str = "", audio_mode: str = "auto") -> dict:
    """Gate 3: Validate animated SVG, MP4, LTR text order, audio, and custom backgrounds."""
    anim_svg_path = out_dir / f"{slug}_animated{suffix}.svg"
    mp4_path = out_dir / f"{slug}_anim{suffix}.mp4"
    timeline_path = out_dir / f"timeline{suffix}.json"
    blank_path = ROOT / "inputs_4k" / f"blank_4k_{slug}.jpg"
    ref_path = ROOT / "inputs_4k" / f"upscaled_4k_{slug}.jpg"
    rendered_svg_path = audit_dir / "rendered_1080p.png"
    if not rendered_svg_path.exists():
        rendered_svg_path = out_dir / "audit" / "rendered_1080p.png"

    for p in (anim_svg_path, mp4_path, blank_path, ref_path, timeline_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    with open(timeline_path) as f:
        timeline = json.load(f)
    canvas_meta = timeline.get("canvas") or {}
    out_meta = timeline.get("output") or canvas_meta
    canvas_w = int(canvas_meta.get("width", 1920))
    canvas_h = int(canvas_meta.get("height", 1080))
    out_w = int(out_meta.get("width", canvas_w))
    out_h = int(out_meta.get("height", canvas_h))
    overview_box = out_meta.get("viewBox") or [0.0, 0.0, float(canvas_w), float(canvas_h)]
    ar_val = out_w / max(1.0, float(out_h))
    aspect_ratio = out_meta.get("aspect_ratio") or ("1:1" if 0.85 <= ar_val <= 1.15 else ("9:16" if out_h > out_w else "16:9"))

    svg_validation = validate_animated_svg(anim_svg_path)
    probe = _probe_video(mp4_path)
    issues = list(svg_validation["issues"])

    if probe["width"] != out_w or probe["height"] != out_h:
        issues.append(f"BAD_RESOLUTION: {probe['width']}x{probe['height']} != expected {out_w}x{out_h}")
    if not probe["cfr"] or abs(probe["r_fps"] - 24.0) > 0.1:
        issues.append(f"BAD_FPS: r={probe['r_fps']} avg={probe['avg_fps']}")

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or probe["nb_frames"]
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or probe["r_fps"]
    duration_s = probe["duration_s"]

    # First & last frames
    _, frame_first = _read_frame_at_time(cap, fps, total_frames, 0.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
    ok_last, frame_last = cap.read()
    if not ok_last or frame_last is None:
        _, frame_last = _read_frame_at_time(cap, fps, total_frames, max(0.0, duration_s - 0.06))

    cv2.imwrite(str(audit_dir / "frame_first.png"), frame_first)
    cv2.imwrite(str(audit_dir / "frame_last.png"), frame_last)

    blank_canvas = load_resized_ref(blank_path, canvas_w, canvas_h)
    ref_canvas = load_resized_ref(ref_path, canvas_w, canvas_h)
    ref_white_canvas = normalize_to_white_bg(ref_canvas, blank_canvas)
    paper_blank_rgb = tuple(int(v) for v in sample_paper_rgb(blank_canvas))

    blank_bgr = _warp_canvas_ref_to_output(blank_canvas, canvas_w, canvas_h, out_w, out_h, overview_box, paper_blank_rgb)
    ref_bgr = _warp_canvas_ref_to_output(ref_canvas, canvas_w, canvas_h, out_w, out_h, overview_box, paper_blank_rgb)
    ref_white_bgr = _warp_canvas_ref_to_output(ref_white_canvas, canvas_w, canvas_h, out_w, out_h, overview_box, (255, 255, 255))
    pure_white_bgr = np.full((out_h, out_w, 3), 255, dtype=np.uint8)

    first_vs_white = compute_image_metrics(pure_white_bgr, frame_first)
    first_vs_blank = compute_image_metrics(blank_bgr, frame_first)
    last_vs_ref = compute_image_metrics(ref_bgr, frame_last)
    last_vs_ref_white_bg = compute_image_metrics(ref_white_bgr, frame_last)

    last_vs_svg = None
    if rendered_svg_path.exists():
        svg_canvas = load_resized_ref(rendered_svg_path, canvas_w, canvas_h)
        svg_bgr = _warp_canvas_ref_to_output(svg_canvas, canvas_w, canvas_h, out_w, out_h, overview_box, (255, 255, 255))
        last_vs_svg = compute_image_metrics(svg_bgr, frame_last)

    paper_first = sample_paper_rgb(frame_first)
    paper_last = sample_paper_rgb(frame_last)
    # Allow yuv420p limited-range (Y=235) decode rounding down to 253 on non-mod-16 widths (e.g. 1080x1920)
    if min(paper_first) < 252 or min(paper_last) < 252 or max(paper_first) - min(paper_first) > 2 or max(paper_last) - min(paper_last) > 2:
        issues.append(f"PAPER_NOT_PURE_WHITE: first={paper_first}, last={paper_last}")
    if first_vs_white["ssim"] < 0.995:
        issues.append(f"FIRST_FRAME_NOT_PURE_WHITE: SSIM_vs_white={first_vs_white['ssim']}")
    if last_vs_ref_white_bg["ssim"] < 0.85:
        issues.append(f"LAST_FRAME_LOW_SSIM: SSIM_vs_ref_white={last_vs_ref_white_bg['ssim']}")

    # 6x6 dense contact sheet (36 frames)
    tile_w, tile_h = (270, 480) if out_h > out_w else ((360, 360) if 0.85 <= (out_w / max(1.0, float(out_h))) <= 1.15 else (480, 270))
    cs_tiles = []
    for i in range(36):
        ts = (i / 35.0) * max(0.0, duration_s - 0.04)
        _, frm = _read_frame_at_time(cap, fps, total_frames, ts)
        tile = cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        tile = put_label(tile, f"#{i+1:02d} t={ts:.2f}s")
        cs_tiles.append(tile)
    cv2.imwrite(str(audit_dir / "contact_sheet.png"), _build_tile_grid(cs_tiles, 6, 6))

    # Section progression (4 snapshots per section)
    sec_times = _resolve_section_timestamps(timeline, duration_s)
    prog_tiles = []
    section_checks = []
    for st in sec_times:
        _, f_zi = _read_frame_at_time(cap, fps, total_frames, st["zoom_in_start_s"])
        _, f_mi = _read_frame_at_time(cap, fps, total_frames, st["mid_ink_s"])
        _, f_mc = _read_frame_at_time(cap, fps, total_frames, st["mid_color_s"])
        _, f_done = _read_frame_at_time(cap, fps, total_frames, st["section_complete_s"])

        ink_mae = float(np.mean(np.abs(f_mi.astype(np.float32) - f_zi.astype(np.float32))))
        done_mae = float(np.mean(np.abs(f_done.astype(np.float32) - f_zi.astype(np.float32))))
        if done_mae < 0.5:
            issues.append(f"{st['id']}: NO_VISIBLE_DRAWING_PROGRESS (mae={done_mae:.3f})")

        section_checks.append({
            **st,
            "mid_ink_vs_start_mae": round(ink_mae, 3),
            "complete_vs_start_mae": round(done_mae, 3),
        })
        for tag, frm, ts in (
            ("1:zoom_in", f_zi, st["zoom_in_start_s"]),
            ("2:mid_ink", f_mi, st["mid_ink_s"]),
            ("3:mid_color", f_mc, st["mid_color_s"]),
            ("4:complete", f_done, st["section_complete_s"]),
        ):
            t_img = cv2.resize(frm, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            t_img = put_label(t_img, f"{st['id'][:14]} | {tag} {ts:.1f}s")
            prog_tiles.append(t_img)

    if prog_tiles:
        cv2.imwrite(
            str(audit_dir / "section_progression.png"),
            _build_tile_grid(prog_tiles, 4, len(sec_times)),
        )

    # New strict gates: LTR text-order, (AX)+badges check on 02, Marker Audio, Custom Background CLI
    ltr_report = audit_ltr_text_order(slug, out_dir, timeline, cap, fps, total_frames, audit_dir)
    issues.extend(ltr_report["issues"])
    ax_badges_report = None
    if slug == "02_ax_imperative":
        ax_badges_report = audit_ax_and_badges(timeline, cap, fps, total_frames, audit_dir)
    cap.release()

    resolved_mode, music_meta = _resolve_audit_audio_mode(out_dir, suffix, audio_mode)
    if resolved_mode in ("mix", "music"):
        audio_report = audit_music_audio(mp4_path, probe, timeline, audit_dir, resolved_mode, music_meta=music_meta)
    else:
        audio_report = audit_marker_audio(mp4_path, probe, timeline, audit_dir)
    issues.extend(audio_report["issues"])

    custom_bg_report = audit_custom_backgrounds(
        slug, out_dir, audit_dir, out_w=out_w, out_h=out_h, overview_box=overview_box, aspect_ratio=aspect_ratio
    )
    issues.extend(custom_bg_report["issues"])

    report = {
        "slug": slug,
        "suffix": suffix,
        "gate": "anim",
        "pass": len(issues) == 0,
        "svg_validation": svg_validation,
        "video_probe": probe,
        "first_vs_white": first_vs_white,
        "first_vs_blank": first_vs_blank,
        "last_vs_ref": last_vs_ref,
        "last_vs_ref_white_bg": last_vs_ref_white_bg,
        "last_vs_svg": last_vs_svg,
        "paper_rgb_blank": sample_paper_rgb(blank_bgr),
        "paper_rgb_first": paper_first,
        "paper_rgb_last": paper_last,
        "section_progression": section_checks,
        "ltr_text_order": ltr_report,
        "ax_and_badges": ax_badges_report,
        "marker_audio": audio_report,
        "custom_background": custom_bg_report,
        "player_html_exists": (out_dir / f"{slug}_player{suffix}.html").exists(),
        "issues": issues,
    }
    with open(audit_dir / "anim_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit SVG sketchnote structure, static fidelity, and animation.")
    parser.add_argument("--slug", required=True, help="Sketchnote slug (e.g. 01_dss_okrs)")
    parser.add_argument(
        "--gate",
        choices=["structure", "vector", "anim", "audio", "all"],
        default="all",
        help="Which audit gate(s) to run",
    )
    parser.add_argument("--suffix", default="", help="Optional variant suffix, e.g. _9x16")
    parser.add_argument(
        "--audio-mode",
        choices=["auto", "foley", "mix", "music"],
        default="auto",
        help="Audio audit mode (auto detects music_meta*.json, or force foley/mix/music)",
    )
    args = parser.parse_args()

    out_dir = ROOT / "results_svg" / args.slug
    audit_dir = out_dir / f"audit{args.suffix}"
    audit_dir.mkdir(parents=True, exist_ok=True)

    gates = ["structure", "vector", "anim"] if args.gate == "all" else [args.gate]
    results = {}
    all_pass = True

    if "structure" in gates:
        results["structure"] = run_structure_gate(args.slug, out_dir, audit_dir)
        all_pass = all_pass and results["structure"]["pass"]
    if "vector" in gates:
        results["vector"] = run_vector_gate(args.slug, out_dir, audit_dir)
        all_pass = all_pass and results["vector"]["pass"]
    if "anim" in gates:
        results["anim"] = run_anim_gate(args.slug, out_dir, audit_dir, suffix=args.suffix, audio_mode=args.audio_mode)
        all_pass = all_pass and results["anim"]["pass"]
    if "audio" in gates:
        mp4_path = out_dir / f"{args.slug}_anim{args.suffix}.mp4"
        if not mp4_path.exists() and args.suffix:
            alt_mp4 = out_dir / f"{args.slug}{args.suffix}_anim.mp4"
            if alt_mp4.exists():
                mp4_path = alt_mp4
        tl_path = out_dir / f"timeline{args.suffix}.json"
        if not tl_path.exists():
            tl_path = out_dir / "timeline.json"
        timeline = json.loads(tl_path.read_text())
        probe = _probe_video(mp4_path)
        resolved_mode, music_meta = _resolve_audit_audio_mode(out_dir, args.suffix, args.audio_mode)
        if resolved_mode in ("mix", "music"):
            aud = audit_music_audio(mp4_path, probe, timeline, audit_dir, resolved_mode, music_meta=music_meta)
        else:
            aud = audit_marker_audio(mp4_path, probe, timeline, audit_dir)
        aud["pass"] = len(aud["issues"]) == 0
        results["audio"] = aud
        all_pass = all_pass and aud["pass"]

    print(json.dumps(results, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
