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

"""Dynamic head-tracked creator camera medallion (PiP) engine for Sketchnote Studio.

Supports BOTH:
  - Webcam + Mic recordings captured directly inside the HTML5 Studio Player
  - External action-cam MP4 / MOV recordings (DJI Osmo, GoPro, iPhone, etc.)

Pipeline (`build` subcommand):
  1. Pure-Gemini head/face tracking: samples keyframes into a contact sheet and asks
     gemini-3.8-flash for exact head-and-shoulders bounding boxes (robust to action-cam
     fisheye, angles, glasses, and lighting), then smooths across time.
  2. Frame-locked synced proxy (`vo_cam_synced.mp4`, 480x480 @ 24fps): splices the source
     video using the exact `source_spans` from `vo_sections.json` so every filler/retake
     jump cut stays lip-synced to `vo_track.wav`, adding subtle influencer punch-in/punch-out
     zoom toggles (`1.00x` <-> `1.12x`) on jump cuts and section beats.
  3. Non-overlapping 4-corner choreography (`camera_pip.json`): places the circular medallion
     only in corners with ZERO overlap against the active drawing card AND the active caption
     bar, hiding cleanly during camera pans, crowded frames, and the final hero reveal.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_TRACK_MODEL = "gemini-3.8-flash"
VALID_CAM_MODES = ("dynamic", "split", "always_speaking", "hook_outro", "medallion", "off")
SYNCED_PROXY_SIZE = 960
DEFAULT_HEAD_IN_CROP = [0.22, 0.16, 0.78, 0.74]


# ---------------------------------------------------------------------------
# Pure-Gemini Head Tracking (1 fast contact-sheet vision call)
# ---------------------------------------------------------------------------

def _call_gemini_json(prompt: str, image_paths: list[Path], schema: dict[str, Any], model: str = DEFAULT_TRACK_MODEL) -> dict[str, Any]:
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
        "--stream=false",
        "--body",
        json.dumps(body),
        "--jq",
        '[.steps[]? | select(.type=="model_output") | .content[]? | select(.type=="text") | .text] | join("")',
    ]
    for p in image_paths:
        cmd.extend(["-i", str(p)])
    raw = subprocess.check_output(cmd, text=True).strip()
    return json.loads(raw)


def detect_head_keyframes(
    video_path: Path,
    n_samples: int = 5,
    model: str = DEFAULT_TRACK_MODEL,
) -> dict[str, Any]:
    """Sample individual keyframes from source video and detect exact head boxes [ymin,xmin,ymax,xmax] via Gemini Vision."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open camera video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    dur = n_frames / max(1.0, fps) if n_frames > 0 else 10.0

    # Sample evenly across [6%, 94%] of video duration (individual frames -> exact native 0..1000 coords!)
    k = max(1, min(n_samples, max(1, int(dur // 8) + 2)))
    sample_times = [dur * (0.06 + 0.88 * (i / max(1, k - 1))) for i in range(k)] if k > 1 else [dur * 0.5]

    tile_w = 640
    tile_h = max(180, int(round(tile_w * (vh / max(1.0, float(vw))))))
    frames: list[np.ndarray] = []
    valid_times: list[float] = []

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        thumb = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        frames.append(thumb)
        valid_times.append(round(t, 3))
    cap.release()

    # Fallback default (pleasant upper-center framing)
    def_crop = {
        "cx": 0.50,
        "cy": 0.44,
        "size_frac_min": 0.72,
    }
    if not frames:
        return {
            "width": vw,
            "height": vh,
            "fps": fps,
            "duration_s": round(dur, 3),
            "head_in_crop": list(DEFAULT_HEAD_IN_CROP),
            "keyframes": [{"t": 0.0, **def_crop}],
        }

    schema = {
        "type": "object",
        "properties": {
            "frames": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "frame_idx": {"type": "integer"},
                        "found": {"type": "boolean"},
                        "ymin": {"type": "number"},
                        "xmin": {"type": "number"},
                        "ymax": {"type": "number"},
                        "xmax": {"type": "number"},
                    },
                    "required": ["frame_idx", "found", "ymin", "xmin", "ymax", "xmax"],
                },
            }
        },
        "required": ["frames"],
    }

    prompt = (
        f"You are given {len(frames)} separate video frames (indexed 0 through {len(frames) - 1} in order).\n"
        f"For EACH image independently, return the tight bounding box [ymin, xmin, ymax, xmax] (normalized 0..1000 "
        f"relative to THAT image's own height and width) covering the speaking person's ENTIRE HEAD from the top of "
        f"their hair/crown (ymin) down to the bottom of their chin (ymax), and from left ear/cheek (xmin) to right ear/cheek (xmax).\n"
        f"Set found=true if a person's face/head is visible in that frame, false otherwise."
    )

    keyframes: list[dict[str, Any]] = []
    head_in_crop_samples: list[list[float]] = []
    try:
        with tempfile.TemporaryDirectory() as td:
            img_paths: list[Path] = []
            for idx, fr in enumerate(frames):
                p = Path(td) / f"kf_{idx:02d}.jpg"
                cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 86])
                img_paths.append(p)
            resp = _call_gemini_json(prompt, img_paths, schema=schema, model=model)
        by_idx = {int(p["frame_idx"]): p for p in resp.get("frames", [])}
        min_dim = float(min(vw, vh))
        for idx, t in enumerate(valid_times):
            p = by_idx.get(idx)
            if p and p.get("found"):
                ymin = max(0.0, min(0.95, float(p["ymin"]) / 1000.0))
                ymax = max(ymin + 0.08, min(1.0, float(p["ymax"]) / 1000.0))
                xmin = max(0.0, min(0.95, float(p["xmin"]) / 1000.0))
                xmax = max(xmin + 0.06, min(1.0, float(p["xmax"]) / 1000.0))

                cx = max(0.15, min(0.85, 0.5 * (xmin + xmax)))
                # Place crop center slightly below true vertical head midpoint (+10% head height)
                # so crown, face, chin, and upper collar sit comfortably framed!
                head_h_px = (ymax - ymin) * vh
                head_w_px = (xmax - xmin) * vw
                cy = max(0.18, min(0.82, ymin + 0.60 * (ymax - ymin)))

                # Generous flattering head-and-shoulders crop (never clips chin even at 1.14x punch-in!)
                crop_px = max(head_h_px * 1.95, head_w_px * 2.25)
                size_frac_min = max(0.48, min(0.98, crop_px / max(1.0, min_dim)))
                side_eff = max(120.0, min(min_dim, size_frac_min * min_dim))
                fx_l = max(0.05, min(0.45, 0.5 - (0.52 * head_w_px) / side_eff))
                fx_r = max(0.55, min(0.95, 0.5 + (0.52 * head_w_px) / side_eff))
                fy_t = max(0.04, min(0.45, 0.5 - (0.62 * head_h_px) / side_eff))
                fy_b = max(0.55, min(0.94, 0.5 + (0.44 * head_h_px) / side_eff))
                head_in_crop_samples.append([fx_l, fy_t, fx_r, fy_b])
                keyframes.append({"t": t, "cx": round(cx, 4), "cy": round(cy, 4), "size_frac_min": round(size_frac_min, 4)})
    except Exception as exc:
        print(f"[camera_pip] warning: Gemini head detection failed ({exc}); using center-upper default crop", file=sys.stderr)

    if head_in_crop_samples:
        head_in_crop = [round(float(np.median([s[k] for s in head_in_crop_samples])), 4) for k in range(4)]
    else:
        head_in_crop = list(DEFAULT_HEAD_IN_CROP)

    if not keyframes:
        keyframes = [{"t": 0.0, **def_crop}]
    else:
        # Smooth jitter across keyframes with 3-point median
        if len(keyframes) >= 3:
            smoothed = []
            for i in range(len(keyframes)):
                nbrs = keyframes[max(0, i - 1) : min(len(keyframes), i + 2)]
                smoothed.append(
                    {
                        "t": keyframes[i]["t"],
                        "cx": round(float(np.median([x["cx"] for x in nbrs])), 4),
                        "cy": round(float(np.median([x["cy"] for x in nbrs])), 4),
                        "size_frac_min": round(float(np.median([x["size_frac_min"] for x in nbrs])), 4),
                    }
                )
            keyframes = smoothed

    print(
        f"[camera_pip] tracked head across {len(keyframes)} keyframe(s) "
        f"(sample cx={keyframes[0]['cx']}, cy={keyframes[0]['cy']}, crop={keyframes[0]['size_frac_min']}, "
        f"head_in_crop={head_in_crop})"
    )
    return {
        "width": vw,
        "height": vh,
        "fps": round(fps, 3),
        "duration_s": round(dur, 3),
        "head_in_crop": head_in_crop,
        "keyframes": keyframes,
    }


def _eval_head_box(head_track: dict[str, Any], src_t: float, zoom_mult: float = 1.0) -> tuple[int, int, int]:
    """Interpolate (x0, y0, side_px) square head crop in source video pixels at src_t."""
    vw = int(head_track["width"])
    vh = int(head_track["height"])
    min_dim = float(min(vw, vh))
    kfs = head_track.get("keyframes") or [{"t": 0.0, "cx": 0.5, "cy": 0.42, "size_frac_min": 0.68}]

    if len(kfs) == 1 or src_t <= kfs[0]["t"]:
        cx, cy, sf = kfs[0]["cx"], kfs[0]["cy"], kfs[0]["size_frac_min"]
    elif src_t >= kfs[-1]["t"]:
        cx, cy, sf = kfs[-1]["cx"], kfs[-1]["cy"], kfs[-1]["size_frac_min"]
    else:
        idx = 0
        for i in range(len(kfs) - 1):
            if kfs[i]["t"] <= src_t <= kfs[i + 1]["t"]:
                idx = i
                break
        a, b = kfs[idx], kfs[idx + 1]
        u = (src_t - a["t"]) / max(1e-6, b["t"] - a["t"])
        # Smoothstep interpolation for ultra-fluid head tracking
        u = u * u * (3.0 - 2.0 * u)
        cx = a["cx"] + (b["cx"] - a["cx"]) * u
        cy = a["cy"] + (b["cy"] - a["cy"]) * u
        sf = a["size_frac_min"] + (b["size_frac_min"] - a["size_frac_min"]) * u

    side = int(round(max(120.0, min(min_dim, (sf * min_dim) / max(0.85, zoom_mult)))))
    x0 = int(round(cx * vw - 0.5 * side))
    y0 = int(round(cy * vh - 0.5 * side))
    x0 = max(0, min(vw - side, x0))
    y0 = max(0, min(vh - side, y0))
    return x0, y0, side


# ---------------------------------------------------------------------------
# Smart 4-Corner Non-Overlapping Medallion Choreography
# ---------------------------------------------------------------------------

def _rect_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _circle_clears_rect(
    cx: float,
    cy: float,
    d_w: float,
    ar: float,
    rect: tuple[float, float, float, float],
    pad_w: float = 0.014,
) -> bool:
    """Return True iff the circle (cx, cy, radius=d_w/2 in width units) clears rect with padding.

    ar = frame_width / frame_height, so vertical distances scale by (1 / ar) into width units.
    """
    rx = 0.5 * d_w + pad_w
    inv_ar = 1.0 / max(1e-6, ar)
    # Closest point on rect to circle center
    qx = max(rect[0], min(cx, rect[2]))
    qy = max(rect[1], min(cy, rect[3]))
    dx = cx - qx
    dy = (cy - qy) * inv_ar
    return (dx * dx + dy * dy) >= (rx * rx)


def _pick_clean_medallion_corner(
    tl_sec: dict[str, Any],
    aspect: str,
    caption_anchor_y: float,
    plan_ink_bbox: list[float] | None = None,
    prev_corner: str | None = None,
    prev_diam: float | None = None,
    is_first: bool = False,
    is_last: bool = False,
    appear_idx: int = 0,
) -> tuple[str, float, float, float] | None:
    """Choose (slot_name, cx_frac, cy_frac, diam_w_frac) with zero overlap on active drawing & captions.

    Produces phone-friendly, generous medallion sizes and dynamically varies size up and down
    across sections based on available clean whitespace and visual rhythm.
    Returns None if no slot cleanly clears both the drawing and the captions.
    """
    if aspect == "9:16":
        ar = 9.0 / 16.0
        max_d = 0.48       # ~518px hero medallion on 1080w (bold, super legible on phones!)
        min_d = 0.27       # ~292px compact medallion on tight cards
        cap_half_h = 0.056
        # Respect Shorts right-edge button strip (~9% right margin) and bottom bar (~14%)
        margin_l, margin_r, margin_t, margin_b = 0.04, 0.095, 0.035, 0.145
    elif aspect == "1:1":
        ar = 1.0
        max_d = 0.36       # ~389px hero on 1080w
        min_d = 0.23       # ~248px compact
        cap_half_h = 0.062
        margin_l, margin_r, margin_t, margin_b = 0.035, 0.035, 0.04, 0.045
    else:
        ar = 16.0 / 9.0
        max_d = 0.27       # ~518px hero on 1920w
        min_d = 0.17       # ~326px compact
        cap_half_h = 0.062
        margin_l, margin_r, margin_t, margin_b = 0.028, 0.028, 0.04, 0.045

    # Active drawing card screen rect [sx0, sy0, sx1, sy1]
    zbox = tl_sec.get("zoom_box") or [0.0, 0.0, 1920.0, 1080.0]
    vx, vy, vw, vh = [float(v) for v in zbox]
    ink = plan_ink_bbox or tl_sec.get("ink_bbox_1920")
    if ink and len(ink) == 4:
        ix0, iy0, ix1, iy1 = float(ink[0]), float(ink[1]), float(ink[0]) + float(ink[2]), float(ink[1]) + float(ink[3])
    else:
        cull = tl_sec.get("cull_bbox") or [0.0, 0.0, 1920.0, 1080.0]
        ix0, iy0, ix1, iy1 = float(cull[0]) + 65.0, float(cull[1]) + 65.0, float(cull[2]) - 65.0, float(cull[3]) - 65.0

    draw_rect = (
        max(0.0, min(1.0, (ix0 - vx) / max(1.0, vw))),
        max(0.0, min(1.0, (iy0 - vy) / max(1.0, vh))),
        max(0.0, min(1.0, (ix1 - vx) / max(1.0, vw))),
        max(0.0, min(1.0, (iy1 - vy) / max(1.0, vh))),
    )

    # Active caption rectangle
    cap_rect = (
        0.07,
        max(0.0, caption_anchor_y - cap_half_h),
        0.93,
        min(1.0, caption_anchor_y + cap_half_h),
    )

    # Rhythmic target size so consecutive medallions naturally breathe up and down!
    if is_first:
        target_d = max_d
    elif is_last:
        target_d = round(max_d * 0.94, 4)
    else:
        # Alternate Medium-Large / Compact-Medium / Large across body appearances
        rhythm_fracs = [0.80, 0.64, 0.90, 0.70]
        target_d = round(min_d + (max_d - min_d) * rhythm_fracs[(appear_idx - 1) % len(rhythm_fracs)], 4)
        # Ensure visible step up or down vs previous appearance
        if prev_diam is not None and abs(target_d - prev_diam) < 0.045:
            if prev_diam >= 0.5 * (min_d + max_d):
                target_d = max(min_d, round(prev_diam - 0.065, 4))
            else:
                target_d = min(max_d, round(prev_diam + 0.065, 4))

    def _candidates_for_diam(d_w: float) -> list[tuple[str, float, float]]:
        d_h = d_w * ar
        rx = 0.5 * d_w
        ry = 0.5 * d_h
        cands: list[tuple[str, float, float]] = [
            ("bottom_left", margin_l + rx, 1.0 - margin_b - ry),
            ("top_left", margin_l + rx, margin_t + ry),
            ("top_right", 1.0 - margin_r - rx, margin_t + ry),
            ("bottom_right", 1.0 - margin_r - rx, 1.0 - margin_b - ry),
            ("top_center", 0.50, margin_t + ry),
            ("bottom_center", 0.50, 1.0 - margin_b - ry),
        ]

        # Compute clean vertical whitespace bands between top/bottom edges, draw_rect, and cap_rect
        y_top_band_lo = margin_t
        y_top_band_hi = min(draw_rect[1], cap_rect[1])
        if y_top_band_hi - y_top_band_lo >= d_h + 0.012:
            ym = 0.5 * (y_top_band_lo + y_top_band_hi)
            cands.extend([
                ("top_band_left", margin_l + rx, ym),
                ("top_band_center", 0.50, ym),
                ("top_band_right", 1.0 - margin_r - rx, ym),
            ])

        # Open whitespace band directly between draw_rect and cap_rect (great for Hook, Card 6, Footer CTA!)
        if cap_rect[1] > draw_rect[3]:
            gap_lo, gap_hi = draw_rect[3], cap_rect[1]
        elif draw_rect[1] > cap_rect[3]:
            gap_lo, gap_hi = cap_rect[3], draw_rect[1]
        else:
            gap_lo, gap_hi = 0.0, 0.0
        if gap_hi - gap_lo >= d_h + 0.025:
            ym = max(margin_t + ry, min(1.0 - margin_b - ry, 0.5 * (gap_lo + gap_hi)))
            cands.extend([
                ("open_center", 0.50, ym),
                ("open_left", margin_l + rx + 0.02, ym),
                ("open_right", 1.0 - margin_r - rx - 0.01, ym),
            ])

        if aspect == "9:16":
            if caption_anchor_y > 0.65:
                y_above_cap = min(1.0 - margin_b - ry, cap_rect[1] - ry - 0.022)
                if y_above_cap > margin_t + ry:
                    cands.extend([
                        ("mid_left", margin_l + rx, y_above_cap),
                        ("mid_center", 0.50, y_above_cap),
                        ("mid_right", 1.0 - margin_r - rx, y_above_cap),
                    ])
            else:
                y_below_cap = max(margin_t + ry, cap_rect[3] + ry + 0.022)
                if y_below_cap < 1.0 - margin_b - ry:
                    cands.extend([
                        ("upper_left", margin_l + rx, y_below_cap),
                        ("upper_center", 0.50, y_below_cap),
                        ("upper_right", 1.0 - margin_r - rx, y_below_cap),
                    ])
        return cands

    # Scan diameters densely from max_d down to min_d to find all 0-overlap fits and pick the best
    # combination of generous size, rhythmic up/down variation, and clean visual balance.
    n_steps = 15
    diam_grid = [round(max_d - (max_d - min_d) * (i / float(n_steps - 1)), 4) for i in range(n_steps)]

    best_overall: tuple[str, float, float, float] | None = None
    best_overall_cost = 1e9

    for d_w in diam_grid:
        d_h = d_w * ar
        rx = 0.5 * d_w
        ry = 0.5 * d_h
        for cname, cx, cy in _candidates_for_diam(d_w):
            # Stay cleanly within frame bounds
            if cx - rx < 0.02 or cx + rx > 0.98 or cy - ry < 0.02 or cy + ry > 0.98:
                continue
            if not _circle_clears_rect(cx, cy, d_w, ar, draw_rect, pad_w=0.016):
                continue
            if not _circle_clears_rect(cx, cy, d_w, ar, cap_rect, pad_w=0.016):
                continue

            # Clean 0-overlap fit! Score by closeness to rhythmic target_d + visual composition
            cost = abs(d_w - target_d) * 4.5
            # Slightly prefer larger over smaller when equidistant from target_d (phone readability!)
            if d_w < target_d:
                cost += (target_d - d_w) * 1.4
            # Reward big centered hero framing on Hook / Closing CTA or wide open bands
            if (is_first or is_last) and "center" in cname:
                cost -= 0.18
            elif "open_" in cname:
                cost -= 0.06
            # Drawing hand enters from bottom-right
            if "right" in cname and "bottom" in cname:
                cost += 0.25
            # Shorts/Reels UI icons live along the right edge
            if aspect == "9:16" and "right" in cname:
                cost += 0.12
            # Encourage variety in corner/side placement AND size vs previous appearance
            if prev_corner and cname == prev_corner:
                cost += 0.14
            if prev_diam is not None and abs(d_w - prev_diam) < 0.03:
                cost += 0.16

            if cost < best_overall_cost:
                best_overall_cost = cost
                best_overall = (cname, round(cx, 4), round(cy, 4), round(d_w, 4))

    return best_overall


def _aspect_ratio_float(aspect: str) -> float:
    if aspect == "9:16":
        return 9.0 / 16.0
    if aspect == "1:1":
        return 1.0
    return 16.0 / 9.0


def _section_draw_rect(
    tl_sec: dict[str, Any],
    plan_ink_bbox: list[float] | None = None,
) -> tuple[float, float, float, float]:
    """Return normalized [sx0, sy0, sx1, sy1] covering ALL ink & sub-items being drawn in this section."""
    zbox = tl_sec.get("zoom_box") or [0.0, 0.0, 1920.0, 1080.0]
    vx, vy, vw, vh = [float(v) for v in zbox]
    ink = plan_ink_bbox or tl_sec.get("ink_bbox_1920")
    if ink and len(ink) == 4:
        ix0, iy0 = float(ink[0]), float(ink[1])
        ix1, iy1 = ix0 + float(ink[2]), iy0 + float(ink[3])
    else:
        cull = tl_sec.get("cull_bbox") or [0.0, 0.0, 1920.0, 1080.0]
        # Conservative inset so we never underestimate drawn strokes
        ix0, iy0, ix1, iy1 = float(cull[0]) + 20.0, float(cull[1]) + 20.0, float(cull[2]) - 20.0, float(cull[3]) - 20.0

    # Union with every sub-item bbox so no icon, label, or doodle being drawn can ever be overlapped
    for sub in tl_sec.get("sub_items") or []:
        sb = sub.get("bbox_1920")
        if sb and len(sb) == 4:
            sx0, sy0 = float(sb[0]), float(sb[1])
            sx1, sy1 = sx0 + float(sb[2]), sy0 + float(sb[3])
            ix0 = min(ix0, sx0)
            iy0 = min(iy0, sy0)
            ix1 = max(ix1, sx1)
            iy1 = max(iy1, sy1)

    return (
        max(0.0, min(1.0, (ix0 - vx) / max(1.0, vw))),
        max(0.0, min(1.0, (iy0 - vy) / max(1.0, vh))),
        max(0.0, min(1.0, (ix1 - vx) / max(1.0, vw))),
        max(0.0, min(1.0, (iy1 - vy) / max(1.0, vh))),
    )


def _compute_panel_face_box(
    rect: tuple[float, float, float, float],
    aspect: str,
    head_in_crop: list[float],
) -> list[float]:
    """Map normalized head_in_crop [u0, v0, u1, v1] inside square proxy into output frame [fx0, fy0, fx1, fy1]."""
    x0, y0, x1, y1 = rect
    pw_f = max(1e-4, x1 - x0)
    ph_f = max(1e-4, y1 - y0)
    ar = _aspect_ratio_float(aspect)
    panel_ar = (pw_f / ph_f) * ar
    u0, v0, u1, v1 = [float(v) for v in head_in_crop]

    if panel_ar >= 1.0:
        vis_h = 1.0 / panel_ar
        # Center vertical cover-crop around head vertical midpoint so crown & chin stay framed
        head_cy = 0.5 * (v0 + v1)
        crop_v0 = max(0.0, min(1.0 - vis_h, head_cy - 0.5 * vis_h))
        pu0, pu1 = u0, u1
        pv0 = max(0.0, min(1.0, (v0 - crop_v0) / vis_h))
        pv1 = max(0.0, min(1.0, (v1 - crop_v0) / vis_h))
    else:
        vis_w = panel_ar
        crop_u0 = 0.5 * (1.0 - vis_w)
        pu0 = max(0.0, min(1.0, (u0 - crop_u0) / vis_w))
        pu1 = max(0.0, min(1.0, (u1 - crop_u0) / vis_w))
        pv0, pv1 = v0, v1

    return [
        round(max(0.0, min(1.0, x0 + pu0 * pw_f)), 4),
        round(max(0.0, min(1.0, y0 + pv0 * ph_f)), 4),
        round(max(0.0, min(1.0, x0 + pu1 * pw_f)), 4),
        round(max(0.0, min(1.0, y0 + pv1 * ph_f)), 4),
    ]


def _compute_circle_face_box(
    cx: float,
    cy: float,
    d_w: float,
    aspect: str,
    head_in_crop: list[float],
) -> list[float]:
    ar = _aspect_ratio_float(aspect)
    d_h = d_w * ar
    x0 = cx - 0.5 * d_w
    y0 = cy - 0.5 * d_h
    u0, v0, u1, v1 = [float(v) for v in head_in_crop]
    return [
        round(max(0.0, min(1.0, x0 + u0 * d_w)), 4),
        round(max(0.0, min(1.0, y0 + v0 * d_h)), 4),
        round(max(0.0, min(1.0, x0 + u1 * d_w)), 4),
        round(max(0.0, min(1.0, y0 + v1 * d_h)), 4),
    ]


def _oval_clears_rect(
    cx: float,
    cy: float,
    w_f: float,
    h_f: float,
    rect: tuple[float, float, float, float],
    pad_w: float = 0.016,
    pad_h: float | None = None,
) -> bool:
    """Return True if an ellipse centered at (cx, cy) with width w_f and height h_f clears rect + padding."""
    rx = 0.5 * w_f + pad_w
    ry = 0.5 * h_f + (pad_h if pad_h is not None else pad_w * (h_f / max(1e-4, w_f)))
    x0, y0, x1, y1 = rect
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    dx = (nx - cx) / max(1e-6, rx)
    dy = (ny - cy) / max(1e-6, ry)
    return (dx * dx + dy * dy) >= 1.0


def _compute_oval_face_box(
    cx: float,
    cy: float,
    w_f: float,
    h_f: float,
    aspect: str,
    head_in_crop: list[float],
) -> list[float]:
    """Map head_in_crop inside square proxy (cover-cropped into w_f x h_f oval) into frame coords."""
    x0 = cx - 0.5 * w_f
    y0 = cy - 0.5 * h_f
    return _compute_panel_face_box((x0, y0, x0 + w_f, y0 + h_f), aspect, head_in_crop)


def _pick_clean_oval_medallion(
    tl_sec: dict[str, Any],
    aspect: str,
    caption_anchor_y: float,
    plan_ink_bbox: list[float] | None = None,
    prev_corner: str | None = None,
    appear_idx: int = 0,
) -> tuple[str, float, float, float, float] | None:
    """Choose (slot_name, cx_frac, cy_frac, width_w_frac, height_h_frac) for a compact portrait oval
    medallion with ZERO overlap on the active drawing!
    """
    ar = _aspect_ratio_float(aspect)
    oval_h_over_w = 1.24  # flattering portrait oval (taller than wide in pixels)

    if aspect == "9:16":
        max_w, min_w = 0.34, 0.21
        cap_half_h = 0.056
        margin_l, margin_r, margin_t, margin_b = 0.04, 0.09, 0.035, 0.055
    elif aspect == "1:1":
        max_w, min_w = 0.27, 0.18
        cap_half_h = 0.062
        margin_l, margin_r, margin_t, margin_b = 0.035, 0.035, 0.035, 0.045
    else:
        max_w, min_w = 0.21, 0.14
        cap_half_h = 0.062
        margin_l, margin_r, margin_t, margin_b = 0.028, 0.028, 0.035, 0.045

    draw_rect = _section_draw_rect(tl_sec, plan_ink_bbox)
    cap_rect = (
        0.07,
        max(0.0, caption_anchor_y - cap_half_h),
        0.93,
        min(1.0, caption_anchor_y + cap_half_h),
    )

    def _cands_for_size(w_f: float, h_f: float) -> list[tuple[str, float, float]]:
        rx, ry = 0.5 * w_f, 0.5 * h_f
        cands: list[tuple[str, float, float]] = [
            ("bottom_left", margin_l + rx, 1.0 - margin_b - ry),
            ("bottom_center", 0.50, 1.0 - margin_b - ry),
            ("top_left", margin_l + rx, margin_t + ry),
            ("top_right", 1.0 - margin_r - rx, margin_t + ry),
            ("top_center", 0.50, margin_t + ry),
            ("bottom_right", 1.0 - margin_r - rx, 1.0 - margin_b - ry),
        ]
        # Open bottom band strictly below active drawing
        bot_lo = draw_rect[3] + 0.018
        bot_hi = 1.0 - margin_b
        if bot_hi - bot_lo >= h_f:
            ym = 0.5 * (bot_lo + bot_hi)
            cands.extend([
                ("bot_band_left", margin_l + rx + 0.02, ym),
                ("bot_band_center", 0.50, ym),
                ("bot_band_right", 1.0 - margin_r - rx - 0.01, ym),
            ])
        # Open top band strictly above active drawing
        top_lo = margin_t
        top_hi = draw_rect[1] - 0.018
        if top_hi - top_lo >= h_f:
            ym = 0.5 * (top_lo + top_hi)
            cands.extend([
                ("top_band_left", margin_l + rx + 0.02, ym),
                ("top_band_center", 0.50, ym),
                ("top_band_right", 1.0 - margin_r - rx - 0.01, ym),
            ])
        return cands

    target_w = round(min_w + (max_w - min_w) * (0.72 if appear_idx % 2 == 0 else 0.58), 4)
    n_steps = 12
    w_grid = [round(max_w - (max_w - min_w) * (i / float(n_steps - 1)), 4) for i in range(n_steps)]

    # Pass 1: require clearing BOTH draw_rect AND initial cap_rect.
    # Pass 2: strictly clear draw_rect (captions will be moved to the opposite open band by _sync_captions_avoid_speaker_face).
    for require_cap_clear in (True, False):
        best: tuple[str, float, float, float, float] | None = None
        best_cost = 1e9
        for w_f in w_grid:
            h_f = round(w_f * ar * oval_h_over_w, 4)
            rx, ry = 0.5 * w_f, 0.5 * h_f
            for cname, cx, cy in _cands_for_size(w_f, h_f):
                if cx - rx < 0.02 or cx + rx > 0.98 or cy - ry < 0.02 or cy + ry > 0.98:
                    continue
                if not _oval_clears_rect(cx, cy, w_f, h_f, draw_rect, pad_w=0.024, pad_h=0.020):
                    continue
                if require_cap_clear and not _oval_clears_rect(cx, cy, w_f, h_f, cap_rect, pad_w=0.014, pad_h=0.012):
                    continue
                cost = abs(w_f - target_w) * 4.0
                if w_f < target_w:
                    cost += (target_w - w_f) * 1.2
                # Prefer bottom-left or top-left over bottom-right (drawing hand enters bottom-right)
                if "right" in cname and "bot" in cname:
                    cost += 0.28
                elif aspect == "9:16" and "right" in cname:
                    cost += 0.10
                if "band_left" in cname or "band_center" in cname:
                    cost -= 0.06
                if prev_corner and cname == prev_corner:
                    cost += 0.14
                if cost < best_cost:
                    best_cost = cost
                    best = (cname, round(cx, 4), round(cy, 4), round(w_f, 4), round(h_f, 4))
        if best is not None:
            return best
    return None


def _pick_speaker_panel_rect(
    tl_sec: dict[str, Any],
    aspect: str,
    plan_ink_bbox: list[float] | None = None,
    prev_slot: str | None = None,
    is_first: bool = False,
    is_last: bool = False,
) -> tuple[str, tuple[float, float, float, float]]:
    """Choose a half-screen speaker panel (~50% viewport) on the side that NEVER hides the active drawing."""
    draw_rect = _section_draw_rect(tl_sec, plan_ink_bbox)
    base_frac = 0.52 if is_last else 0.50

    if aspect == "9:16":
        # Trim panel height strictly to clear the active drawing bbox (floor 0.44 so it stays ~half-screen)
        top_clear = max(0.44, min(base_frac, round(draw_rect[1] - 0.012, 4))) if draw_rect[1] > 0.30 else base_frac
        bot_clear = max(0.44, min(base_frac, round((1.0 - draw_rect[3]) - 0.012, 4))) if (1.0 - draw_rect[3]) > 0.30 else base_frac
        candidates = [
            ("split_bottom", (0.0, round(1.0 - bot_clear, 4), 1.0, 1.0)),
            ("split_top", (0.0, 0.0, 1.0, round(top_clear, 4))),
        ]
    elif aspect == "1:1":
        candidates = [
            ("split_bottom", (0.0, round(1.0 - base_frac, 4), 1.0, 1.0)),
            ("split_right", (round(1.0 - base_frac, 4), 0.0, 1.0, 1.0)),
            ("split_top", (0.0, 0.0, 1.0, round(base_frac, 4))),
            ("split_left", (0.0, 0.0, round(base_frac, 4), 1.0)),
        ]
    else:  # 16:9 landscape
        candidates = [
            ("split_right", (round(1.0 - base_frac, 4), 0.0, 1.0, 1.0)),
            ("split_left", (0.0, 0.0, round(base_frac, 4), 1.0)),
        ]

    best_slot = candidates[0][0]
    best_rect = candidates[0][1]
    best_cost = 1e9
    for slot_name, rect in candidates:
        ov = _rect_overlap_area(rect, draw_rect)
        cost = ov * 10.0
        # Slight preference for bottom half on 9:16 / right half on 16:9 when ties occur
        if slot_name in ("split_bottom", "split_right"):
            cost -= 0.04
        # Mild preference for consistency on CTA / hook vs avoiding abrupt oscillation
        if prev_slot and slot_name == prev_slot and not is_last:
            cost -= 0.01
        if cost < best_cost:
            best_cost = cost
            best_slot = slot_name
            best_rect = rect
    return best_slot, best_rect


def pick_face_safe_caption_y(
    cur_y: float,
    aspect: str,
    face_boxes: list[list[float]],
    draw_rect: tuple[float, float, float, float] | None = None,
) -> float:
    """Return a normalized vertical caption anchor [0..1] that NEVER overlaps any active speaker face_box."""
    if not face_boxes:
        return cur_y

    if aspect == "9:16":
        min_y, max_y, cap_half_h, pad = 0.095, 0.855, 0.056, 0.022
        defaults = [0.815, 0.455, 0.135, 0.855, 0.095]
    elif aspect == "1:1":
        min_y, max_y, cap_half_h, pad = 0.095, 0.915, 0.062, 0.022
        defaults = [0.880, 0.460, 0.115, 0.915, 0.095]
    else:
        min_y, max_y, cap_half_h, pad = 0.095, 0.925, 0.062, 0.022
        defaults = [0.895, 0.105, 0.925, 0.095]

    cap_x0, cap_x1 = 0.07, 0.93

    def _clears_faces(y: float) -> bool:
        cy0 = y - cap_half_h - pad
        cy1 = y + cap_half_h + pad
        for fb in face_boxes:
            fx0, fy0, fx1, fy1 = [float(v) for v in fb]
            # Check horizontal & vertical intersection
            if min(cap_x1, fx1) > max(cap_x0, fx0) and min(cy1, fy1) > max(cy0, fy0):
                return False
        return True

    if min_y <= cur_y <= max_y and _clears_faces(cur_y):
        return round(cur_y, 4)

    # Build candidate y anchors: just below chin, just above crown, plus safe-zone defaults
    cands: list[float] = list(defaults)
    for fb in face_boxes:
        fy0, fy1 = float(fb[1]), float(fb[3])
        cands.append(fy1 + cap_half_h + pad + 0.008)
        cands.append(fy0 - cap_half_h - pad - 0.008)
    # Also scan a fine vertical grid so we never miss an open face-free band
    for step in range(21):
        cands.append(min_y + (max_y - min_y) * (step / 20.0))

    best_y: float | None = None
    best_cost = 1e9
    for cand in cands:
        y = max(min_y, min(max_y, float(cand)))
        if not _clears_faces(y):
            continue
        cost = abs(y - cur_y) * 0.35
        if draw_rect is not None:
            cap_rect = (cap_x0, y - cap_half_h, cap_x1, y + cap_half_h)
            cost += _rect_overlap_area(cap_rect, draw_rect) * 4.0
        # Slight preference for lower-third or split-seam readability over extreme top edge
        if y < 0.12:
            cost += 0.08
        if cost < best_cost:
            best_cost = cost
            best_y = y

    if best_y is not None:
        return round(best_y, 4)

    # Extreme fallback: maximize vertical distance from nearest face center
    fb0 = face_boxes[0]
    fcy = 0.5 * (float(fb0[1]) + float(fb0[3]))
    return round(min_y if abs(min_y - fcy) >= abs(max_y - fcy) else max_y, 4)


def _sync_captions_avoid_speaker_face(
    captions_path: Path,
    segments: list[dict[str, Any]],
    tl_sections: list[dict[str, Any]],
    aspect: str,
    plan_ink_by_id: dict[str, list[float]],
) -> int:
    """Update anchor_y_frac in captions.json so no caption cue overlaps any speaker's face_box_frac."""
    if not captions_path.exists() or not segments:
        return 0
    caps = json.loads(captions_path.read_text(encoding="utf-8"))
    draw_by_sec = {str(s["id"]): _section_draw_rect(s, plan_ink_by_id.get(str(s["id"]))) for s in tl_sections}
    default_y = 0.815 if aspect == "9:16" else (0.880 if aspect == "1:1" else 0.895)

    adjusted = 0
    for cue in caps.get("cues", []):
        c0 = float(cue.get("start_s", 0.0)) - 0.05
        c1 = float(cue.get("end_s", 0.0)) + 0.15
        faces = [
            seg["face_box_frac"]
            for seg in segments
            if seg.get("face_box_frac") and float(seg["t_start"]) <= c1 and float(seg["t_end"]) >= c0
        ]
        if not faces:
            continue
        cur_y = float(cue["anchor_y_frac"]) if isinstance(cue.get("anchor_y_frac"), (int, float)) else default_y
        new_y = pick_face_safe_caption_y(cur_y, aspect, faces, draw_by_sec.get(str(cue.get("sec_id", ""))))
        if abs(new_y - cur_y) >= 0.002:
            cue["anchor_y_frac"] = new_y
            adjusted += 1

    # Keep section-level anchor_y_frac in sync too
    for sec in caps.get("sections", []):
        sid = str(sec.get("id", ""))
        faces = [seg["face_box_frac"] for seg in segments if seg.get("sec_id") == sid and seg.get("face_box_frac")]
        if not faces:
            continue
        cur_y = float(sec["anchor_y_frac"]) if isinstance(sec.get("anchor_y_frac"), (int, float)) else default_y
        sec["anchor_y_frac"] = pick_face_safe_caption_y(cur_y, aspect, faces, draw_by_sec.get(sid))

    if adjusted > 0:
        captions_path.write_text(json.dumps(caps, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[camera_pip] adjusted {adjusted} caption cue(s) in {captions_path.name} to avoid overlapping speaker face")
    return adjusted


# ---------------------------------------------------------------------------
# Timeline-Synced Medallion Video Builder + Choreography Plan
# ---------------------------------------------------------------------------

def _ensure_cfr_readable_video(video_path: Path, work_dir: Path) -> Path:
    """Normalize QuickTime .mov / WebM / VFR / rotated / HEVC recordings to clean CFR H.264 if needed."""
    need_norm = video_path.suffix.lower() in (".mov", ".m4v", ".mkv", ".webm")
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,r_frame_rate,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation",
                "-of",
                "json",
                str(video_path),
            ],
            text=True,
        )
        info = json.loads(out)
        st = (info.get("streams") or [{}])[0]
        codec = str(st.get("codec_name") or "").lower()
        if codec not in ("h264", "vp8", "vp9"):
            need_norm = True
        r_fr = str(st.get("r_frame_rate") or "")
        a_fr = str(st.get("avg_frame_rate") or "")
        if r_fr and a_fr and r_fr != a_fr:
            need_norm = True
        tags = st.get("tags") or {}
        if tags.get("rotate") not in (None, "", "0"):
            need_norm = True
        for sd in st.get("side_data_list") or []:
            if sd.get("rotation") not in (None, 0, "0"):
                need_norm = True
    except Exception:
        pass

    if not need_norm:
        cap = cv2.VideoCapture(str(video_path))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return video_path

    norm_mp4 = work_dir / "vo_cam_cfr.mp4"
    print(f"[camera_pip] normalizing {video_path.name} (MOV/VFR/rotation safe) -> {norm_mp4.name}...")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-vf",
            "scale='min(1280,iw)':-2",
            "-r",
            "24",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-preset",
            "veryfast",
            "-an",
            str(norm_mp4),
        ],
        check=True,
    )
    return norm_mp4


def build_camera_pip(
    camera_video: Path,
    timeline_path: Path,
    vo_sections_path: Path | None = None,
    captions_path: Path | None = None,
    output_dir: Path | None = None,
    cam_mode: str = "dynamic",
    track_model: str = DEFAULT_TRACK_MODEL,
) -> tuple[Path, dict[str, Any]]:
    """Track speaker head, build 480x480 timeline-synced jump-cut proxy, and write camera_pip.json."""
    out_dir = output_dir or timeline_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "vo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    readable_video = _ensure_cfr_readable_video(camera_video, cache_dir)

    tl = json.loads(timeline_path.read_text(encoding="utf-8"))
    fps = int(tl.get("fps", 24))
    duration = float(tl["duration"])
    out_meta = tl.get("output") or tl.get("canvas") or {}
    aspect = str(out_meta.get("aspect_ratio") or "16:9")

    vo_sec_data: dict[str, Any] = {}
    if vo_sections_path and vo_sections_path.exists():
        vo_sec_data = json.loads(vo_sections_path.read_text(encoding="utf-8"))
    vo_by_id = {str(s["id"]): s for s in vo_sec_data.get("sections", [])}

    caps_data: dict[str, Any] = {}
    if captions_path and captions_path.exists():
        caps_data = json.loads(captions_path.read_text(encoding="utf-8"))
    cap_anchor_by_sec = {
        str(s["id"]): float(s["anchor_y_frac"])
        for s in caps_data.get("sections", [])
        if isinstance(s.get("anchor_y_frac"), (int, float))
    }

    plan_ink_by_id: dict[str, list[float]] = {}
    plan_cand = timeline_path.parent / "structure_plan.json"
    if plan_cand.exists():
        try:
            pl = json.loads(plan_cand.read_text(encoding="utf-8"))
            for ps in pl.get("sections", []):
                if ps.get("id") and ps.get("ink_bbox_1920"):
                    plan_ink_by_id[str(ps["id"])] = ps["ink_bbox_1920"]
        except Exception:
            pass

    # Step 1: Detect head crop keyframes via Gemini Vision
    head_track = detect_head_keyframes(readable_video, n_samples=6, model=track_model)
    src_dur = float(head_track["duration_s"])

    # Step 2: Build global output-time -> (src_t, zoom_mult) mapping with influencer punch-in/out!
    tl_vo_secs = {str(s["id"]): s for s in ((tl.get("voiceover") or {}).get("sections") or [])}
    global_spans: list[dict[str, Any]] = []
    zoom_cycle = [1.00, 1.11, 1.04, 1.14]
    z_idx = 0

    for sec in tl.get("sections", []):
        sid = str(sec["id"])
        vsec = vo_by_id.get(sid)
        placement = tl_vo_secs.get(sid)
        if vsec and placement and vsec.get("source_spans"):
            t_vo0 = float(placement["t_vo_start"])
            for sp in vsec["source_spans"]:
                if sp.get("is_jump_cut"):
                    z_idx += 1
                global_spans.append(
                    {
                        "sec_id": sid,
                        "out_t0": round(t_vo0 + float(sp["local_start_s"]), 4),
                        "out_t1": round(t_vo0 + float(sp["local_end_s"]), 4),
                        "orig_t0": float(sp["orig_start_s"]),
                        "orig_t1": float(sp["orig_end_s"]),
                        "zoom_mult": zoom_cycle[z_idx % len(zoom_cycle)],
                    }
                )
            z_idx += 1

    # Fallback if source video was not the audio source (e.g., external MP4 over TTS): map proportionally
    if not global_spans:
        secs = tl.get("sections", [])
        for idx_s, sec in enumerate(secs):
            t0 = float(sec.get("t_ink_start", 0.0))
            t1 = float(sec.get("t_end", duration))
            orig0 = (t0 / max(0.1, duration)) * src_dur
            orig1 = (t1 / max(0.1, duration)) * src_dur
            global_spans.append(
                {
                    "sec_id": str(sec["id"]),
                    "out_t0": t0,
                    "out_t1": t1,
                    "orig_t0": orig0,
                    "orig_t1": orig1,
                    "zoom_mult": zoom_cycle[idx_s % len(zoom_cycle)],
                }
            )
    global_spans.sort(key=lambda x: x["out_t0"])

    # Step 3: Plan speaker appearances:
    # - "dynamic" (default) & "always_speaking": prominent >=50% speaker panel ONLY at beginning (hook)
    #   and end (closing CTA), with non-overlapping portrait oval medallion across middle sections!
    # - "hook_outro": prominent >=50% speaker panel only at beginning & end (no middle appearances)
    # - "medallion": portrait oval medallion on all sections (falling back to panel on CTA if tight)
    # - "split": opt-in half-screen panel across all sections
    tl_sections = tl.get("sections", [])
    n_secs = len(tl_sections)
    head_in_crop = head_track.get("head_in_crop") or list(DEFAULT_HEAD_IN_CROP)
    segments: list[dict[str, Any]] = []
    prev_corner: str | None = None
    prev_diam: float | None = None

    for idx_s, sec in enumerate(tl_sections):
        sid = str(sec["id"])
        is_first = idx_s == 0
        is_last = idx_s == n_secs - 1

        if cam_mode == "off":
            continue
        elif cam_mode == "hook_outro":
            want = is_first or is_last
        elif cam_mode in ("always_speaking", "split"):
            want = True
        else:  # "dynamic" or "medallion" — Hook + alternating rhythm + Closing CTA
            want = is_first or is_last or (idx_s % 2 == 0)

        if not want:
            continue

        placement = tl_vo_secs.get(sid)
        t_zoom_out = float(tl.get("t_zoom_out", duration))
        if placement:
            seg_t0 = max(0.0, float(placement["t_vo_start"]) - 0.08)
            if is_last:
                # Keep speaker narrator clearly visible throughout the closing Call-to-Action & outro!
                seg_t1 = min(duration - 0.08, max(float(placement["t_vo_end"]) + 0.35, min(duration - 0.08, t_zoom_out + 0.65)))
            else:
                seg_t1 = min(t_zoom_out - 0.05, float(placement["t_vo_end"]) + 0.14)
        else:
            seg_t0 = float(sec.get("t_ink_start", 0.0))
            seg_t1 = min(duration - 0.08, duration) if is_last else float(sec.get("t_end", duration))

        # On middle sections, never pop the medallion in mid-pan over a neighboring section!
        if not is_first and not is_last:
            sec_ink0 = float(sec.get("t_ink_start", 0.0))
            sec_end = float(sec.get("t_end", duration))
            seg_t0 = max(seg_t0, sec_ink0)
            seg_t1 = min(seg_t1, sec_end)

        if seg_t1 <= seg_t0 + 0.45:
            continue

        # Prominent speaker panel ONLY at beginning (is_first) and end (is_last), unless explicit "split"
        use_panel_here = (
            cam_mode == "split"
            or (cam_mode in ("dynamic", "always_speaking", "hook_outro") and (is_first or is_last))
        )

        if use_panel_here:
            draw_rect = _section_draw_rect(sec, plan_ink_by_id.get(sid))
            slot_name, rect = _pick_speaker_panel_rect(
                tl_sec=sec,
                aspect=aspect,
                plan_ink_bbox=plan_ink_by_id.get(sid),
                prev_slot=prev_corner,
                is_first=is_first,
                is_last=is_last,
            )
            prev_corner = slot_name
            face_box = _compute_panel_face_box(rect, aspect, head_in_crop)
            area_frac = round((rect[2] - rect[0]) * (rect[3] - rect[1]), 4)
            ov_area = _rect_overlap_area(rect, draw_rect)
            segments.append(
                {
                    "sec_id": sid,
                    "shape": "panel",
                    "t_start": round(seg_t0, 3),
                    "t_end": round(seg_t1, 3),
                    "x0_frac": rect[0],
                    "y0_frac": rect[1],
                    "x1_frac": rect[2],
                    "y1_frac": rect[3],
                    "viewport_area_frac": area_frac,
                    "face_box_frac": face_box,
                    "overlap_reframe": ov_area > 0.002,
                    "draw_rect": [round(v, 4) for v in draw_rect],
                    "corner": slot_name,
                    "is_cta": is_last,
                    "fade_s": 0.24,
                }
            )
        else:
            default_cap_y = 0.815 if aspect == "9:16" else (0.88 if aspect == "1:1" else 0.895)
            cap_y = cap_anchor_by_sec.get(sid, default_cap_y)
            picked_oval = _pick_clean_oval_medallion(
                tl_sec=sec,
                aspect=aspect,
                caption_anchor_y=cap_y,
                plan_ink_bbox=plan_ink_by_id.get(sid),
                prev_corner=prev_corner,
                appear_idx=len(segments),
            )
            if picked_oval is None:
                if is_last:
                    # Never hide the speaker during the closing Call-to-Action: fall back to a half-screen panel!
                    slot_name, rect = _pick_speaker_panel_rect(
                        tl_sec=sec,
                        aspect=aspect,
                        plan_ink_bbox=plan_ink_by_id.get(sid),
                        prev_slot=prev_corner,
                        is_first=is_first,
                        is_last=True,
                    )
                    prev_corner = slot_name
                    face_box = _compute_panel_face_box(rect, aspect, head_in_crop)
                    segments.append(
                        {
                            "sec_id": sid,
                            "shape": "panel",
                            "t_start": round(seg_t0, 3),
                            "t_end": round(seg_t1, 3),
                            "x0_frac": rect[0],
                            "y0_frac": rect[1],
                            "x1_frac": rect[2],
                            "y1_frac": rect[3],
                            "viewport_area_frac": round((rect[2] - rect[0]) * (rect[3] - rect[1]), 4),
                            "face_box_frac": face_box,
                            "corner": slot_name,
                            "is_cta": True,
                            "fade_s": 0.24,
                        }
                    )
                    continue
                print(f"[camera_pip] skipping oval medallion on {sid} (no 0-overlap spot clears active drawing)")
                continue

            cname, cx_f, cy_f, w_f, h_f = picked_oval
            prev_corner = cname
            prev_diam = w_f
            face_box = _compute_oval_face_box(cx_f, cy_f, w_f, h_f, aspect, head_in_crop)
            segments.append(
                {
                    "sec_id": sid,
                    "shape": "oval",
                    "t_start": round(seg_t0, 3),
                    "t_end": round(seg_t1, 3),
                    "cx_frac": cx_f,
                    "cy_frac": cy_f,
                    "width_w_frac": w_f,
                    "height_h_frac": h_f,
                    "diameter_w_frac": w_f,
                    "face_box_frac": face_box,
                    "corner": cname,
                    "is_cta": is_last,
                    "fade_s": 0.22,
                }
            )

    if captions_path and captions_path.exists() and segments:
        _sync_captions_avoid_speaker_face(captions_path, segments, tl_sections, aspect, plan_ink_by_id)

    # Step 4: Render 480x480 timeline-synced jump-cut proxy MP4 (vo_cam_synced.mp4)
    synced_mp4 = out_dir / "vo_cam_synced.mp4"
    total_frames = int(round(duration * fps)) + 1

    def map_out_time(out_t: float) -> tuple[float, float]:
        # Find active span or nearest span
        for i, sp in enumerate(global_spans):
            if sp["out_t0"] <= out_t <= sp["out_t1"]:
                dt = out_t - sp["out_t0"]
                return min(src_dur - 0.04, sp["orig_t0"] + dt), float(sp["zoom_mult"])
            if out_t < sp["out_t0"]:
                if i == 0:
                    return max(0.0, sp["orig_t0"] - min(0.35, sp["out_t0"] - out_t)), float(sp["zoom_mult"])
                prev_sp = global_spans[i - 1]
                # Continue smoothly for tiny tail after prev span ends
                extra = min(0.35, out_t - prev_sp["out_t1"])
                return min(src_dur - 0.04, prev_sp["orig_t1"] + extra), float(prev_sp["zoom_mult"])
        last_sp = global_spans[-1]
        extra = min(0.35, out_t - last_sp["out_t1"])
        return min(src_dur - 0.04, last_sp["orig_t1"] + extra), float(last_sp["zoom_mult"])

    print(
        f"[camera_pip] building {SYNCED_PROXY_SIZE}x{SYNCED_PROXY_SIZE} synced medallion proxy "
        f"({total_frames} frames @ {fps}fps, {len(segments)} active appearances) -> {synced_mp4.name}"
    )

    cap = cv2.VideoCapture(str(readable_video))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{SYNCED_PROXY_SIZE}x{SYNCED_PROXY_SIZE}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(synced_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    black_frame = np.zeros((SYNCED_PROXY_SIZE, SYNCED_PROXY_SIZE, 3), dtype=np.uint8)
    last_src_frame_idx = -999
    last_src_frame: np.ndarray | None = None
    last_crop_frame = black_frame

    try:
        for f_idx in range(total_frames):
            out_t = f_idx / float(fps)
            # Only decode source frames when close to or inside an active medallion appearance (super fast!)
            near_active = any((seg["t_start"] - 0.15) <= out_t <= (seg["t_end"] + 0.15) for seg in segments)
            if not near_active:
                proc.stdin.write(black_frame.tobytes())
                continue

            src_t, zoom_m = map_out_time(out_t)
            target_src_idx = max(0, int(round(src_t * src_fps)))

            if target_src_idx != last_src_frame_idx:
                if target_src_idx == last_src_frame_idx + 1:
                    ok, fr = cap.read()
                elif 0 < (target_src_idx - last_src_frame_idx) <= 4:
                    ok, fr = False, None
                    for _ in range(target_src_idx - last_src_frame_idx):
                        ok, fr = cap.read()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_src_idx)
                    ok, fr = cap.read()
                if ok and fr is not None:
                    last_src_frame = fr
                    last_src_frame_idx = target_src_idx

            if last_src_frame is not None:
                x0, y0, side = _eval_head_box(head_track, src_t, zoom_mult=zoom_m)
                crop = last_src_frame[y0 : y0 + side, x0 : x0 + side]
                if crop.size > 0:
                    last_crop_frame = cv2.resize(
                        crop, (SYNCED_PROXY_SIZE, SYNCED_PROXY_SIZE), interpolation=cv2.INTER_AREA
                    )
            proc.stdin.write(last_crop_frame.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    finally:
        cap.release()

    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding vo_cam_synced.mp4")

    pip_data = {
        "slug": tl.get("slug") or out_dir.name,
        "source_video": str(camera_video),
        "synced_video": str(synced_mp4),
        "mode": cam_mode,
        "fps": fps,
        "duration_s": round(duration, 3),
        "aspect_ratio": aspect,
        "head_track": head_track,
        "segments": segments,
    }
    pip_json = out_dir / "camera_pip.json"
    pip_json.write_text(json.dumps(pip_data, indent=2), encoding="utf-8")
    print(f"[camera_pip] wrote {pip_json} ({len(segments)} appearances: {[(s['sec_id'], s['corner']) for s in segments]})")
    return pip_json, pip_data


# ---------------------------------------------------------------------------
# Fast Circular Medallion Compositor for render_svg_video.py
# ---------------------------------------------------------------------------

class MedallionOverlayRenderer:
    """Alpha-blend the head-tracked circular creator medallion onto RGB frames with spring pop-in/out."""

    def __init__(self, pip_data: dict[str, Any], width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = float(pip_data.get("fps", 24.0))
        self.segments: list[dict[str, Any]] = pip_data.get("segments") or []
        self.video_path = Path(pip_data.get("synced_video") or "")
        self._cap: cv2.VideoCapture | None = None
        if self.segments and self.video_path.exists():
            cap = cv2.VideoCapture(str(self.video_path))
            if cap.isOpened():
                self._cap = cap
        self._last_f_idx = -999
        self._last_rgb: np.ndarray | None = None
        self._mask_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @classmethod
    def from_file(cls, pip_path: Path, width: int, height: int) -> "MedallionOverlayRenderer":
        data = json.loads(pip_path.read_text(encoding="utf-8"))
        return cls(data, width=width, height=height)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def active_segment_at(self, t: float) -> tuple[dict[str, Any], float, float] | None:
        """Return (segment, alpha [0..1], scale [0.82..1.03]) at time t, or None if hidden."""
        if self._cap is None or not self.segments:
            return None
        for seg in self.segments:
            t0 = float(seg["t_start"])
            t1 = float(seg["t_end"])
            if t0 <= t <= t1:
                fade = max(0.08, float(seg.get("fade_s", 0.22)))
                if t - t0 < fade:
                    u = max(0.0, min(1.0, (t - t0) / fade))
                    # Crisp ease-out pop-in with subtle overshoot
                    alpha = 1.0 - (1.0 - u) ** 2
                    scale = 0.82 + 0.18 * (1.0 - (1.0 - u) ** 3) + 0.03 * math.sin(u * math.pi)
                elif t1 - t < fade:
                    u = max(0.0, min(1.0, (t1 - t) / fade))
                    alpha = u * u
                    scale = 0.84 + 0.16 * u
                else:
                    alpha = 1.0
                    scale = 1.0
                return seg, alpha, scale
            if t0 > t + 0.1:
                break
        return None

    def _get_circle_layers(self, diam: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute (inner_video_alpha, border_rgba, shadow_alpha) for a circle of diameter `diam`."""
        cached = self._mask_cache.get(diam)
        if cached is not None:
            return cached

        pad = max(14, int(round(diam * 0.10)))
        box = diam + 2 * pad
        yy, xx = np.mgrid[0:box, 0:box].astype(np.float32)
        c = box * 0.5
        r_outer = diam * 0.5
        ring_w = max(3.0, diam * 0.018)
        r_inner = r_outer - ring_w

        dist = np.hypot(xx - c, yy - c)
        # Anti-aliased inner video mask
        vid_alpha = np.clip(r_inner + 0.7 - dist, 0.0, 1.0)

        # Studio dual ring: crisp white ring + subtle outer dark hairline
        ring_outer = np.clip(r_outer + 0.7 - dist, 0.0, 1.0)
        ring_mask = np.clip(ring_outer - vid_alpha, 0.0, 1.0)
        hairline = np.clip(r_outer + 1.8 - dist, 0.0, 1.0) - ring_outer
        hairline = np.clip(hairline, 0.0, 1.0)

        border_rgba = np.zeros((box, box, 4), dtype=np.float32)
        # White ring
        border_rgba[:, :, 0] = 255.0 * ring_mask + 28.0 * hairline
        border_rgba[:, :, 1] = 255.0 * ring_mask + 34.0 * hairline
        border_rgba[:, :, 2] = 255.0 * ring_mask + 44.0 * hairline
        border_rgba[:, :, 3] = np.clip(ring_mask * 0.96 + hairline * 0.45, 0.0, 1.0)

        # Soft offset drop shadow
        dist_sh = np.hypot(xx - c, yy - (c + max(4.0, diam * 0.025)))
        raw_sh = np.clip(r_outer + 2.0 - dist_sh, 0.0, 1.0)
        ksize = max(7, int(round(diam * 0.09)) | 1)
        shadow_alpha = cv2.GaussianBlur(raw_sh, (ksize, ksize), sigmaX=ksize * 0.28) * 0.34
        # Keep shadow outside the circle itself
        shadow_alpha *= (1.0 - ring_outer)

        res = (vid_alpha, border_rgba, shadow_alpha)
        self._mask_cache[diam] = res
        return res

    def _read_video_rgb_at(self, t: float) -> np.ndarray | None:
        if self._cap is None:
            return None
        f_idx = max(0, int(round(t * self.fps)))
        if f_idx == self._last_f_idx and self._last_rgb is not None:
            return self._last_rgb
        if f_idx == self._last_f_idx + 1:
            ok, bgr = self._cap.read()
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = self._cap.read()
        if ok and bgr is not None:
            self._last_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._last_f_idx = f_idx
        return self._last_rgb

    def _composite_panel(
        self,
        rgb_frame: np.ndarray,
        src_rgb: np.ndarray,
        seg: dict[str, Any],
        alpha_mul: float,
    ) -> np.ndarray:
        """Composite a large (>= 50% viewport) aspect-preserving speaker panel onto rgb_frame."""
        x0 = max(0, min(self.width - 2, int(round(float(seg["x0_frac"]) * self.width))))
        y0 = max(0, min(self.height - 2, int(round(float(seg["y0_frac"]) * self.height))))
        x1 = max(x0 + 2, min(self.width, int(round(float(seg["x1_frac"]) * self.width))))
        y1 = max(y0 + 2, min(self.height, int(round(float(seg["y1_frac"]) * self.height))))
        pw, ph = x1 - x0, y1 - y0
        if pw <= 2 or ph <= 2:
            return rgb_frame

        sh, sw = src_rgb.shape[:2]
        panel_ar = pw / float(ph)
        src_ar = sw / float(sh)
        if panel_ar >= src_ar:
            # Panel is wider than square proxy: vertical cover-crop centered around head
            crop_h = max(2, int(round(sw / panel_ar)))
            crop_h = min(sh, crop_h)
            head_cy = 0.45
            if seg.get("face_box_frac"):
                # Keep crop vertical center aligned with _compute_panel_face_box
                head_cy = 0.45
            cy0 = max(0, min(sh - crop_h, int(round(head_cy * sh - 0.5 * crop_h))))
            cropped = src_rgb[cy0 : cy0 + crop_h, :]
        else:
            # Panel is taller than square proxy: horizontal cover-crop centered on face
            crop_w = max(2, int(round(sh * panel_ar)))
            crop_w = min(sw, crop_w)
            cx0 = max(0, (sw - crop_w) // 2)
            cropped = src_rgb[:, cx0 : cx0 + crop_w]

        resized = cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        out = rgb_frame.copy()

        # If the active sketchnote drawing extends into the speaker panel half, cleanly fit the
        # active drawing into the open non-speaker half on paper so ZERO drawn ink is overlapped!
        if seg.get("overlap_reframe") and seg.get("draw_rect") and alpha_mul > 0.05:
            dr = seg["draw_rect"]
            # Determine the open non-speaker region
            if y0 > 0:
                open_x0, open_y0, open_x1, open_y1 = 0, 0, self.width, y0
            elif y1 < self.height:
                open_x0, open_y0, open_x1, open_y1 = 0, y1, self.width, self.height
            elif x0 > 0:
                open_x0, open_y0, open_x1, open_y1 = 0, 0, x0, self.height
            else:
                open_x0, open_y0, open_x1, open_y1 = x1, 0, self.width, self.height

            ow, oh = open_x1 - open_x0, open_y1 - open_y0
            if ow > 32 and oh > 32:
                # Sample paper color from frame corner
                paper_rgb = np.median(
                    np.vstack([rgb_frame[:8, :8].reshape(-1, 3), rgb_frame[:8, -8:].reshape(-1, 3)]),
                    axis=0,
                ).astype(np.float32)
                # Crop active drawing region with generous padding
                pad_px = max(16, int(round(min(self.width, self.height) * 0.02)))
                dx0 = max(0, int(round(float(dr[0]) * self.width)) - pad_px)
                dy0 = max(0, int(round(float(dr[1]) * self.height)) - pad_px)
                dx1 = min(self.width, int(round(float(dr[2]) * self.width)) + pad_px)
                dy1 = min(self.height, int(round(float(dr[3]) * self.height)) + pad_px)
                dw, dh = dx1 - dx0, dy1 - dy0
                if dw > 24 and dh > 24:
                    margin = max(12, int(round(min(ow, oh) * 0.03)))
                    avail_w, avail_h = max(16, ow - 2 * margin), max(16, oh - 2 * margin)
                    scale = min(1.0, avail_w / float(dw), avail_h / float(dh))
                    nw = max(16, int(round(dw * scale)))
                    nh = max(16, int(round(dh * scale)))
                    art_crop = rgb_frame[dy0:dy1, dx0:dx1]
                    art_fit = cv2.resize(art_crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
                    reframed = np.broadcast_to(paper_rgb, (oh, ow, 3)).copy()
                    tx = (ow - nw) // 2
                    ty = (oh - nh) // 2
                    reframed[ty : ty + nh, tx : tx + nw] = art_fit
                    cur_open = out[open_y0:open_y1, open_x0:open_x1].astype(np.float32)
                    out[open_y0:open_y1, open_x0:open_x1] = np.clip(
                        np.round(reframed * alpha_mul + cur_open * (1.0 - alpha_mul)), 0, 255
                    ).astype(np.uint8)

        roi = out[y0:y1, x0:x1].astype(np.float32)
        blended = resized * alpha_mul + roi * (1.0 - alpha_mul)

        # Crisp studio white/dark divider along the inner seam facing the sketchnote
        border_px = max(4, int(round(min(self.width, self.height) * 0.005)))
        white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        dark = np.array([24.0, 30.0, 40.0], dtype=np.float32)
        if y0 > 0:  # bottom split -> top seam
            blended[:border_px, :] = white * alpha_mul + blended[:border_px, :] * (1.0 - alpha_mul)
            if y0 >= 2:
                out[y0 - 2 : y0, x0:x1] = np.clip(
                    np.round(dark * (0.45 * alpha_mul) + out[y0 - 2 : y0, x0:x1].astype(np.float32) * (1.0 - 0.45 * alpha_mul)),
                    0, 255,
                ).astype(np.uint8)
        elif y1 < self.height:  # top split -> bottom seam
            blended[-border_px:, :] = white * alpha_mul + blended[-border_px:, :] * (1.0 - alpha_mul)
            if y1 + 2 <= self.height:
                out[y1 : y1 + 2, x0:x1] = np.clip(
                    np.round(dark * (0.45 * alpha_mul) + out[y1 : y1 + 2, x0:x1].astype(np.float32) * (1.0 - 0.45 * alpha_mul)),
                    0, 255,
                ).astype(np.uint8)
        if x0 > 0:  # right split -> left seam
            blended[:, :border_px] = white * alpha_mul + blended[:, :border_px] * (1.0 - alpha_mul)
        elif x1 < self.width:  # left split -> right seam
            blended[:, -border_px:] = white * alpha_mul + blended[:, -border_px:] * (1.0 - alpha_mul)

        out[y0:y1, x0:x1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        return out

    def _get_oval_layers(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute (inner_video_alpha, border_rgba, shadow_alpha) for an oval of size (w, h)."""
        key = (w, h)
        cached = self._mask_cache.get(key)  # type: ignore[arg-type]
        if cached is not None:
            return cached

        ref = min(w, h)
        pad = max(14, int(round(ref * 0.11)))
        bw = w + 2 * pad
        bh = h + 2 * pad
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        cx_b = bw * 0.5
        cy_b = bh * 0.5
        rx_out = w * 0.5
        ry_out = h * 0.5
        ring_w = max(3.5, ref * 0.020)
        rx_in = max(4.0, rx_out - ring_w)
        ry_in = max(4.0, ry_out - ring_w)

        # Signed pixel-approximate distance to ellipse boundary for crisp anti-aliasing
        e_in = np.hypot((xx - cx_b) / rx_in, (yy - cy_b) / ry_in)
        e_out = np.hypot((xx - cx_b) / rx_out, (yy - cy_b) / ry_out)
        # Convert normalized ellipse radius delta to ~pixel distance using local average radius
        r_avg = 0.5 * (rx_out + ry_out)
        vid_alpha = np.clip((1.0 - e_in) * r_avg + 0.6, 0.0, 1.0)
        ring_outer = np.clip((1.0 - e_out) * r_avg + 0.6, 0.0, 1.0)
        ring_mask = np.clip(ring_outer - vid_alpha, 0.0, 1.0)
        hairline = np.clip((1.0 - e_out) * r_avg + 1.8, 0.0, 1.0) - ring_outer
        hairline = np.clip(hairline, 0.0, 1.0)

        border_rgba = np.zeros((bh, bw, 4), dtype=np.float32)
        border_rgba[:, :, 0] = 255.0 * ring_mask + 28.0 * hairline
        border_rgba[:, :, 1] = 255.0 * ring_mask + 34.0 * hairline
        border_rgba[:, :, 2] = 255.0 * ring_mask + 44.0 * hairline
        border_rgba[:, :, 3] = np.clip(ring_mask * 0.96 + hairline * 0.45, 0.0, 1.0)

        # Soft offset drop shadow
        e_sh = np.hypot((xx - cx_b) / (rx_out + 1.5), (yy - (cy_b + max(4.0, ref * 0.025))) / (ry_out + 1.5))
        raw_sh = np.clip((1.0 - e_sh) * r_avg + 1.0, 0.0, 1.0)
        ksize = max(7, int(round(ref * 0.09)) | 1)
        shadow_alpha = cv2.GaussianBlur(raw_sh, (ksize, ksize), sigmaX=ksize * 0.28) * 0.34
        shadow_alpha *= (1.0 - ring_outer)

        res = (vid_alpha, border_rgba, shadow_alpha)
        self._mask_cache[key] = res  # type: ignore[index]
        return res

    def _composite_oval(
        self,
        rgb_frame: np.ndarray,
        src_rgb: np.ndarray,
        seg: dict[str, Any],
        alpha_mul: float,
        scale_mul: float,
    ) -> np.ndarray:
        """Composite an aspect-preserving portrait oval medallion onto rgb_frame."""
        base_w = int(round(float(seg["width_w_frac"]) * self.width))
        base_h = int(round(float(seg["height_h_frac"]) * self.height))
        ow = max(48, int(round(base_w * scale_mul)) // 2 * 2)
        oh = max(48, int(round(base_h * scale_mul)) // 2 * 2)
        vid_alpha, border_rgba, shadow_alpha = self._get_oval_layers(ow, oh)
        bh, bw = vid_alpha.shape[:2]
        pad_x = (bw - ow) // 2
        pad_y = (bh - oh) // 2

        cx = int(round(float(seg["cx_frac"]) * self.width))
        cy = int(round(float(seg["cy_frac"]) * self.height))
        x0 = cx - bw // 2
        y0 = cy - bh // 2

        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(self.width, x0 + bw)
        dy1 = min(self.height, y0 + bh)
        if dx1 <= dx0 or dy1 <= dy0:
            return rgb_frame

        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

        # Cover-crop src_rgb cleanly to (ow, oh) with zero distortion
        sh_src, sw_src = src_rgb.shape[:2]
        oval_ar = ow / max(1.0, float(oh))
        src_ar = sw_src / max(1.0, float(sh_src))
        if oval_ar >= src_ar:
            vis_h = int(round(sw_src / oval_ar))
            vis_h = max(2, min(sh_src, vis_h))
            hc = self.head_in_crop
            head_cy = 0.5 * (float(hc[1]) + float(hc[3]))
            cy_px = int(round(head_cy * sh_src))
            sy_c0 = max(0, min(sh_src - vis_h, cy_px - vis_h // 2))
            cropped = src_rgb[sy_c0 : sy_c0 + vis_h, :]
        else:
            vis_w = int(round(sh_src * oval_ar))
            vis_w = max(2, min(sw_src, vis_w))
            sx_c0 = max(0, (sw_src - vis_w) // 2)
            cropped = src_rgb[:, sx_c0 : sx_c0 + vis_w]

        resized = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_AREA)
        patch_rgb = np.zeros((bh, bw, 3), dtype=np.float32)
        patch_rgb[pad_y : pad_y + oh, pad_x : pad_x + ow] = resized.astype(np.float32)

        out = rgb_frame.copy()
        roi = out[dy0:dy1, dx0:dx1].astype(np.float32)

        sh = (shadow_alpha[sy0:sy1, sx0:sx1, None] * alpha_mul)
        roi = roi * (1.0 - sh)

        va = (vid_alpha[sy0:sy1, sx0:sx1, None] * alpha_mul)
        roi = patch_rgb[sy0:sy1, sx0:sx1] * va + roi * (1.0 - va)

        ba = (border_rgba[sy0:sy1, sx0:sx1, 3:4] * alpha_mul)
        bc = border_rgba[sy0:sy1, sx0:sx1, :3]
        roi = bc * ba + roi * (1.0 - ba)

        out[dy0:dy1, dx0:dx1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)
        return out

    def composite_onto_rgb(self, rgb_frame: np.ndarray, t: float) -> np.ndarray:
        """Composite creator speaker panel, portrait oval, or circular medallion onto (H, W, 3) uint8 RGB frame."""
        active = self.active_segment_at(t)
        if active is None:
            return rgb_frame
        seg, alpha_mul, scale_mul = active
        src_rgb = self._read_video_rgb_at(t)
        if src_rgb is None:
            return rgb_frame

        if seg.get("shape") == "panel":
            return self._composite_panel(rgb_frame, src_rgb, seg, alpha_mul)
        if seg.get("shape") == "oval":
            return self._composite_oval(rgb_frame, src_rgb, seg, alpha_mul, scale_mul)

        base_diam = int(round(float(seg["diameter_w_frac"]) * self.width))
        diam = max(48, int(round(base_diam * scale_mul)) // 2 * 2)
        vid_alpha, border_rgba, shadow_alpha = self._get_circle_layers(diam)
        box = vid_alpha.shape[0]
        pad = (box - diam) // 2

        cx = int(round(float(seg["cx_frac"]) * self.width))
        cy = int(round(float(seg["cy_frac"]) * self.height))
        x0 = cx - box // 2
        y0 = cy - box // 2

        # Clip against output frame boundaries
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(self.width, x0 + box)
        dy1 = min(self.height, y0 + box)
        if dx1 <= dx0 or dy1 <= dy0:
            return rgb_frame

        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

        resized = cv2.resize(src_rgb, (diam, diam), interpolation=cv2.INTER_AREA)
        patch_rgb = np.zeros((box, box, 3), dtype=np.float32)
        patch_rgb[pad : pad + diam, pad : pad + diam] = resized.astype(np.float32)

        out = rgb_frame.copy()
        roi = out[dy0:dy1, dx0:dx1].astype(np.float32)

        # 1. Soft shadow
        sh = (shadow_alpha[sy0:sy1, sx0:sx1, None] * alpha_mul)
        roi = roi * (1.0 - sh)

        # 2. Inner circular video
        va = (vid_alpha[sy0:sy1, sx0:sx1, None] * alpha_mul)
        roi = patch_rgb[sy0:sy1, sx0:sx1] * va + roi * (1.0 - va)

        # 3. Studio white/dark ring border
        ba = (border_rgba[sy0:sy1, sx0:sx1, 3:4] * alpha_mul)
        bc = border_rgba[sy0:sy1, sx0:sx1, :3]
        roi = bc * ba + roi * (1.0 - ba)

        out[dy0:dy1, dx0:dx1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)
        return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Build head-tracked dynamic creator medallion (PiP) synced to timeline.json.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="Track head, build vo_cam_synced.mp4, and plan non-overlapping camera_pip.json.")
    p_b.add_argument("--video", required=True, type=Path, help="Input webcam or action-cam MP4/WebM/MOV")
    p_b.add_argument("--timeline", required=True, type=Path, help="Input timeline_vo.json (or timeline.json)")
    p_b.add_argument("--vo-sections", type=Path, default=None, help="Optional vo_sections.json with exact edit source_spans")
    p_b.add_argument("--captions", type=Path, default=None, help="Optional captions.json for caption-avoidance")
    p_b.add_argument("--output-dir", type=Path, default=None)
    p_b.add_argument("--cam-mode", choices=list(VALID_CAM_MODES), default="dynamic")
    p_b.add_argument("--track-model", default=DEFAULT_TRACK_MODEL)

    args = parser.parse_args()
    if args.cmd == "build":
        build_camera_pip(
            camera_video=args.video,
            timeline_path=args.timeline,
            vo_sections_path=args.vo_sections,
            captions_path=args.captions,
            output_dir=args.output_dir,
            cam_mode=args.cam_mode,
            track_model=args.track_model,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
