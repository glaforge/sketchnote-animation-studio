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

"""Quantitative audit script for generated sketchnote images.

Checks:
- Pixel dimensions and aspect ratio
- Border & global pure-white purity (median border RGB, % >= 250/252, bg noise)
- Ink darkness & contrast ratio
- Colored highlight area and luminance (checking ink readability)
- Spatial layout & 2-column / zoom-friendliness metrics (card widths <= 52% W,
  vertical center white gutter in body for 9:16 and 1:1)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def classify_aspect(w: int, h: int) -> str:
    ar = w / float(h)
    if 0.85 <= ar <= 1.15:
        return "1:1"
    if ar > 1.15:
        return "16:9"
    return "9:16"


def analyze_image(path: Path) -> dict:
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    min_ch = img_rgb.min(axis=2)
    max_ch = img_rgb.max(axis=2)
    chroma = max_ch.astype(np.int16) - min_ch.astype(np.int16)

    # 1. Border purity (outer 2.5% strip on all 4 sides, at least 20px)
    bw_px = max(20, int(round(0.025 * min(w, h))))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw_px, :] = True
    border_mask[-bw_px:, :] = True
    border_mask[:, :bw_px] = True
    border_mask[:, -bw_px:] = True

    border_rgb = img_rgb[border_mask]
    border_min = min_ch[border_mask]
    med_rgb = [int(np.median(border_rgb[:, i])) for i in range(3)]
    mean_rgb = [round(float(np.mean(border_rgb[:, i])), 2) for i in range(3)]

    # 2. Global background purity
    pct_ge_250 = round(100.0 * float(np.mean(min_ch >= 250)), 2)
    pct_ge_252 = round(100.0 * float(np.mean(min_ch >= 252)), 2)
    pct_ge_245 = round(100.0 * float(np.mean(min_ch >= 245)), 2)
    near_white = gray[min_ch >= 240]
    bg_noise_std = round(float(np.std(near_white)), 3) if near_white.size > 0 else 0.0

    # 3. Ink darkness & contrast
    dark_ink = gray < 80
    med_ink = gray < 120
    ink_pct = round(100.0 * float(np.mean(dark_ink)), 2)
    if np.any(med_ink):
        ink_vals = gray[med_ink]
        ink_p5 = int(np.percentile(ink_vals, 5))
        ink_p10 = int(np.percentile(ink_vals, 10))
        ink_p50 = int(np.percentile(ink_vals, 50))
    else:
        ink_p5 = ink_p10 = ink_p50 = 255

    # Contrast ratio using relative luminance (approx sRGB)
    bg_l = float(np.median(border_min)) / 255.0
    ink_l = ink_p10 / 255.0
    contrast_ratio = round((bg_l + 0.05) / (ink_l + 0.05), 2)

    # 4. Colored highlight metrics
    hl_mask = (min_ch < 245) & (chroma >= 18) & (gray >= 110)
    hl_pct = round(100.0 * float(np.mean(hl_mask)), 2)
    hl_med_lum = round(float(np.median(gray[hl_mask])), 1) if np.any(hl_mask) else None
    hl_p10_lum = round(float(np.percentile(gray[hl_mask], 10)), 1) if np.any(hl_mask) else None

    # 5. Spatial layout & column / gutter analysis
    # Use dark strokes/borders (gray < 140) to avoid faint highlights bridging gutters,
    # plus also check all foreground (min_ch < 238).
    fg_ink = (gray < 150).astype(np.uint8)
    fg_all = (min_ch < 238).astype(np.uint8)

    # Body region (skip top 17% header/title and bottom 3% footer/margin)
    y0_body = int(round(0.17 * h))
    y1_body = int(round(0.96 * h))
    body_ink = fg_ink[y0_body:y1_body, :]
    body_all = fg_all[y0_body:y1_body, :]

    # Center gutter density: [0.47W, 0.53W] vs left [0.05W, 0.44W] & right [0.56W, 0.95W]
    c0, c1 = int(round(0.47 * w)), int(round(0.53 * w))
    l0, l1 = int(round(0.05 * w)), int(round(0.44 * w))
    r0, r1 = int(round(0.56 * w)), int(round(0.95 * w))

    center_ink_pct = round(100.0 * float(np.mean(body_ink[:, c0:c1])), 3)
    center_all_pct = round(100.0 * float(np.mean(body_all[:, c0:c1])), 3)
    left_ink_pct = round(100.0 * float(np.mean(body_ink[:, l0:l1])), 3)
    right_ink_pct = round(100.0 * float(np.mean(body_ink[:, r0:r1])), 3)

    # Fraction of body rows with ANY ink in center gutter [0.475W, 0.525W]
    cg0, cg1 = int(round(0.475 * w)), int(round(0.525 * w))
    row_has_center_ink = np.any(body_ink[:, cg0:cg1] > 0, axis=1)
    center_row_ink_pct = round(100.0 * float(np.mean(row_has_center_ink)), 2)

    # Connected component clustering on body_ink (small morphological close to unite card text/borders,
    # ~1.2% of width horizontally and ~1.2% vertically so separate columns stay separate if gutter >= 3% W)
    kx = max(5, int(round(0.012 * w)) | 1)
    ky = max(5, int(round(0.012 * h)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    closed = cv2.morphologyEx(body_ink, cv2.MORPH_CLOSE, kernel)

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    min_area = int(0.002 * w * h)
    clusters = []
    for lbl in range(1, num_labels):
        x, y, cw, ch, area = [int(v) for v in stats[lbl]]
        if area < min_area and (cw * ch) < (0.005 * w * h):
            continue
        clusters.append(
            {
                "x_frac": round(x / float(w), 3),
                "y_frac": round((y + y0_body) / float(h), 3),
                "w_frac": round(cw / float(w), 3),
                "h_frac": round(ch / float(h), 3),
                "crosses_center": bool(x < 0.43 * w and (x + cw) > 0.57 * w),
            }
        )
    clusters.sort(key=lambda c: (c["y_frac"], c["x_frac"]))

    max_cluster_w_frac = max((c["w_frac"] for c in clusters), default=0.0)
    median_cluster_w_frac = round(float(np.median([c["w_frac"] for c in clusters])), 3) if clusters else 0.0
    wide_clusters = [c for c in clusters if c["w_frac"] > 0.52]

    # Top title/banner width check (y in [0.0, 0.18H])
    title_ink = fg_ink[: int(round(0.18 * h)), :]
    ys_t, xs_t = np.where(title_ink > 0)
    title_span_w_frac = round(float(xs_t.max() - xs_t.min() + 1) / float(w), 3) if xs_t.size > 0 else 0.0

    ar_class = classify_aspect(w, h)
    border_pass = min(med_rgb) >= 252 and float(np.mean(border_min >= 250)) >= 0.90
    layout_pass_9x16 = (
        ar_class != "9:16"
        or (max_cluster_w_frac <= 0.52 and center_ink_pct <= 1.2 and len(wide_clusters) == 0)
    )

    return {
        "file": str(path),
        "width": w,
        "height": h,
        "aspect_ratio": round(w / float(h), 4),
        "aspect_class": ar_class,
        "border": {
            "median_rgb": med_rgb,
            "mean_rgb": mean_rgb,
            "pct_ge_250": round(100.0 * float(np.mean(border_min >= 250)), 2),
            "pct_ge_252": round(100.0 * float(np.mean(border_min >= 252)), 2),
            "pct_eq_255": round(100.0 * float(np.mean(border_min == 255)), 2),
            "pass": border_pass,
        },
        "background": {
            "pct_ge_250": pct_ge_250,
            "pct_ge_252": pct_ge_252,
            "pct_ge_245": pct_ge_245,
            "near_white_std": bg_noise_std,
        },
        "ink": {
            "dark_ink_pct": ink_pct,
            "lum_p5": ink_p5,
            "lum_p10": ink_p10,
            "lum_p50": ink_p50,
            "contrast_ratio": contrast_ratio,
        },
        "highlights": {
            "colored_pct": hl_pct,
            "median_lum": hl_med_lum,
            "p10_lum": hl_p10_lum,
        },
        "layout": {
            "title_span_w_frac": title_span_w_frac,
            "body_left_ink_pct": left_ink_pct,
            "body_center_gutter_ink_pct": center_ink_pct,
            "body_center_gutter_all_pct": center_all_pct,
            "body_right_ink_pct": right_ink_pct,
            "body_center_row_ink_pct": center_row_ink_pct,
            "num_body_clusters": len(clusters),
            "max_cluster_w_frac": max_cluster_w_frac,
            "median_cluster_w_frac": median_cluster_w_frac,
            "wide_clusters_gt_52pct": wide_clusters,
            "clusters": clusters,
            "pass_9x16_2col": layout_pass_9x16,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative audit for sketchnote images.")
    parser.add_argument("paths", nargs="+", type=Path, help="Image files or directories to audit")
    parser.add_argument("--json", action="store_true", help="Print full JSON output")
    args = parser.parse_args()

    files: list[Path] = []
    for p in args.paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")))
        else:
            files.append(p)

    results = [analyze_image(f) for f in files]
    if args.json:
        print(json.dumps(results, indent=2))
        return

    for r in results:
        b = r["border"]
        bg = r["background"]
        ink = r["ink"]
        hl = r["highlights"]
        lay = r["layout"]
        print(f"=== {r['file']} ({r['width']}x{r['height']}, {r['aspect_class']}, AR={r['aspect_ratio']}) ===")
        print(
            f"  Border: medRGB={b['median_rgb']} >=250:{b['pct_ge_250']}% >=252:{b['pct_ge_252']}% "
            f"==255:{b['pct_eq_255']}% [PASS={b['pass']}]"
        )
        print(
            f"  Bg: >=250:{bg['pct_ge_250']}% >=252:{bg['pct_ge_252']}% >=245:{bg['pct_ge_245']}% "
            f"noise_std={bg['near_white_std']}"
        )
        print(
            f"  Ink: dark={ink['dark_ink_pct']}% lum(p5/p10/p50)={ink['lum_p5']}/{ink['lum_p10']}/{ink['lum_p50']} "
            f"contrast={ink['contrast_ratio']}:1"
        )
        print(f"  Highlights: area={hl['colored_pct']}% med_lum={hl['median_lum']} p10_lum={hl['p10_lum']}")
        print(
            f"  Layout: title_span={lay['title_span_w_frac']} clusters={lay['num_body_clusters']} "
            f"max_w={lay['max_cluster_w_frac']} med_w={lay['median_cluster_w_frac']} "
            f"center_ink={lay['body_center_gutter_ink_pct']}% (rows={lay['body_center_row_ink_pct']}%) "
            f"wide>52%={len(lay['wide_clusters_gt_52pct'])} [9x16_2col={lay['pass_9x16_2col']}]"
        )


if __name__ == "__main__":
    main()
