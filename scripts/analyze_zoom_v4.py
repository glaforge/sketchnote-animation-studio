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

"""Phase-4 strict verification analyzer: sharpness (v3 vs v4 1:1 compare),
seam/neighbor jitter & 4K B&W alignment, 6x6 contact sheet, zoom/margin audit,
and 4 transition seam strip grids.

Uses only Python stdlib + ffmpeg/ffprobe (no PIL/cv2/numpy required).
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile

SSIM_RE = re.compile(r"SSIM Y:([0-9.]+).*?All:([0-9.]+) \(([^)]+)\)")
PSNR_RE = re.compile(r"PSNR y:([0-9.inf]+).*?average:([0-9.inf]+)")

# Minimal crisp 5x7 bitmap font for 1:1 native comparison headers (uppercase/digits/symbols)
FONT_5X7 = {
    " ": [0, 0, 0, 0, 0, 0, 0],
    "A": [14, 17, 17, 31, 17, 17, 17],
    "B": [30, 17, 17, 30, 17, 17, 30],
    "C": [14, 17, 16, 16, 16, 17, 14],
    "D": [30, 17, 17, 17, 17, 17, 30],
    "E": [31, 16, 16, 30, 16, 16, 31],
    "F": [31, 16, 16, 30, 16, 16, 16],
    "G": [14, 17, 16, 23, 17, 17, 15],
    "H": [17, 17, 17, 31, 17, 17, 17],
    "I": [14, 4, 4, 4, 4, 4, 14],
    "J": [7, 2, 2, 2, 2, 18, 12],
    "K": [17, 18, 20, 24, 20, 18, 17],
    "L": [16, 16, 16, 16, 16, 16, 31],
    "M": [17, 27, 21, 21, 17, 17, 17],
    "N": [17, 25, 21, 19, 17, 17, 17],
    "O": [14, 17, 17, 17, 17, 17, 14],
    "P": [30, 17, 17, 30, 16, 16, 16],
    "Q": [14, 17, 17, 17, 21, 18, 13],
    "R": [30, 17, 17, 30, 20, 18, 17],
    "S": [15, 16, 16, 14, 1, 1, 30],
    "T": [31, 4, 4, 4, 4, 4, 4],
    "U": [17, 17, 17, 17, 17, 17, 14],
    "V": [17, 17, 17, 17, 17, 10, 4],
    "W": [17, 17, 17, 21, 21, 27, 17],
    "X": [17, 17, 10, 4, 10, 17, 17],
    "Y": [17, 17, 10, 4, 4, 4, 4],
    "Z": [31, 1, 2, 4, 8, 16, 31],
    "0": [14, 17, 19, 21, 25, 17, 14],
    "1": [4, 12, 4, 4, 4, 4, 14],
    "2": [14, 17, 1, 6, 8, 16, 31],
    "3": [30, 1, 1, 14, 1, 1, 30],
    "4": [2, 6, 10, 18, 31, 2, 2],
    "5": [31, 16, 30, 1, 1, 17, 14],
    "6": [6, 8, 16, 30, 17, 17, 14],
    "7": [31, 1, 2, 4, 8, 8, 8],
    "8": [14, 17, 17, 14, 17, 17, 14],
    "9": [14, 17, 17, 15, 1, 2, 12],
    ":": [0, 4, 4, 0, 4, 4, 0],
    ".": [0, 0, 0, 0, 0, 4, 4],
    ",": [0, 0, 0, 0, 0, 4, 8],
    "-": [0, 0, 0, 14, 0, 0, 0],
    "_": [0, 0, 0, 0, 0, 0, 31],
    "=": [0, 0, 31, 0, 31, 0, 0],
    "/": [1, 2, 2, 4, 8, 8, 16],
    "|": [4, 4, 4, 4, 4, 4, 4],
    "(": [2, 4, 8, 8, 8, 4, 2],
    ")": [8, 4, 2, 2, 2, 4, 8],
    "[": [14, 8, 8, 8, 8, 8, 14],
    "]": [14, 2, 2, 2, 2, 2, 14],
    "+": [0, 4, 4, 31, 4, 4, 0],
    "x": [0, 0, 17, 10, 4, 10, 17],
}


def parse_rate(rate_str):
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(rate_str)


def infer_slug(video, sections_plan_path, sections_plan):
    candidates = []
    if isinstance(sections_plan, dict) and sections_plan.get("name"):
        candidates.append(str(sections_plan["name"]))
    candidates.append(os.path.basename(os.path.dirname(os.path.abspath(sections_plan_path))))
    candidates.append(os.path.basename(os.path.dirname(os.path.abspath(video))))
    for c in candidates:
        for slug in ("01_dss_okrs", "02_ax_imperative", "03_engaging_builder"):
            if slug in c:
                return slug
    return candidates[0] if candidates else ""


def extract_frame(video, ts, out_png, max_ts=None):
    if max_ts is not None:
        ts = max(0.0, min(ts, max_ts))
    else:
        ts = max(0.0, ts)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{ts:.4f}", "-i", video,
        "-frames:v", "1", out_png,
    ], check=True)
    if not os.path.exists(out_png) or os.path.getsize(out_png) == 0:
        raise RuntimeError(f"Failed to extract frame at {ts:.4f}s from {video}")


def compare_frame(frame_path, ref_img, ref_w, ref_h):
    lavfi = (
        f"[0:v]scale={ref_w}:{ref_h}:flags=bicubic,setsar=1,format=yuv444p,split[a1][a2];"
        f"[1:v]scale={ref_w}:{ref_h}:flags=bicubic,setsar=1,format=yuv444p,split[b1][b2];"
        f"[a1][b1]ssim;[a2][b2]psnr"
    )
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", frame_path, "-i", ref_img, "-lavfi", lavfi, "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    ssim_m = SSIM_RE.search(res.stderr)
    psnr_m = PSNR_RE.search(res.stderr)
    if not ssim_m or not psnr_m:
        raise RuntimeError(f"Failed to parse SSIM/PSNR for {frame_path}:\n{res.stderr}")
    return {
        "ssim_y": round(float(ssim_m.group(1)), 5),
        "ssim_all": round(float(ssim_m.group(2)), 5),
        "ssim_db": ssim_m.group(3),
        "psnr_y": psnr_m.group(1),
        "psnr_avg": psnr_m.group(2),
    }


def compare_two_images_ssim(img_a, img_b):
    lavfi = "[0:v]setsar=1,format=yuv444p[a];[1:v]setsar=1,format=yuv444p[b];[a][b]ssim"
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", img_a, "-i", img_b, "-lavfi", lavfi, "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    ssim_m = SSIM_RE.search(res.stderr)
    if not ssim_m:
        raise RuntimeError(f"Failed to parse SSIM between {img_a} and {img_b}")
    return round(float(ssim_m.group(2)), 5)


def compare_frame_vs_cropped_state(frame_path, state_img, crop_px, out_w, out_h):
    cx, cy, cw, ch = crop_px
    lavfi = (
        f"[0:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv444p[a];"
        f"[1:v]crop=w={cw}:h={ch}:x={cx}:y={cy},scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv444p[b];"
        f"[a][b]ssim"
    )
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", frame_path, "-i", state_img, "-lavfi", lavfi, "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    ssim_m = SSIM_RE.search(res.stderr)
    if not ssim_m:
        raise RuntimeError(f"Failed to parse cropped SSIM for {frame_path}")
    return round(float(ssim_m.group(2)), 5)


def read_raw_gray(image_path, w=None, h=None):
    cmd = ["ffmpeg", "-v", "quiet", "-i", image_path]
    vf = []
    if w is not None and h is not None:
        vf.append(f"scale={w}:{h}:flags=bilinear")
    vf.append("format=gray")
    cmd += ["-vf", ",".join(vf), "-f", "rawvideo", "-"]
    return subprocess.check_output(cmd)


def read_raw_rgb(image_path):
    return subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", image_path,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])


def probe_image_size(image_path):
    out = subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", image_path
    ]).decode("utf-8")
    st = next(s for s in json.loads(out)["streams"] if s.get("codec_type") == "video")
    return int(st["width"]), int(st["height"])


def sample_paper_tone(image_path, w=320, h=180):
    """Sample median paper RGB and luminance from bright low-chroma background pixels."""
    raw = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", image_path,
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    rs, gs, bs = [], [], []
    for y in range(2, h - 2, 2):
        row_off = y * w
        for x in range(2, w - 2, 2):
            i = (row_off + x) * 3
            r, g, b = raw[i], raw[i + 1], raw[i + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            chroma = max(r, g, b) - min(r, g, b)
            if lum >= 185.0 and chroma <= 45:
                rs.append(r)
                gs.append(g)
                bs.append(b)
    if len(rs) < 20:
        for y in range(2, h - 2, 2):
            row_off = y * w
            for x in range(2, w - 2, 2):
                i = (row_off + x) * 3
                r, g, b = raw[i], raw[i + 1], raw[i + 2]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                chroma = max(r, g, b) - min(r, g, b)
                if lum >= 165.0 and chroma <= 50:
                    rs.append(r)
                    gs.append(g)
                    bs.append(b)
    if not rs:
        return {"rgb": [255, 255, 255], "luma": 255.0, "samples": 0}
    rs.sort()
    gs.sort()
    bs.sort()
    mid = len(rs) // 2
    rgb = [rs[mid], gs[mid], bs[mid]]
    luma = round(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2], 2)
    return {"rgb": rgb, "luma": luma, "samples": len(rs)}


def rgb_delta(rgb_a, rgb_b):
    dr = abs(rgb_a[0] - rgb_b[0])
    dg = abs(rgb_a[1] - rgb_b[1])
    db = abs(rgb_a[2] - rgb_b[2])
    euclid = round(math.sqrt(dr * dr + dg * dg + db * db), 2)
    return {
        "max_channel": max(dr, dg, db),
        "euclid": euclid,
        "drgb": [rgb_a[0] - rgb_b[0], rgb_a[1] - rgb_b[1], rgb_a[2] - rgb_b[2]],
    }


def frame_chroma_fraction(image_path, w=160, h=90):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", image_path,
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    total = w * h
    colored = 0
    for i in range(0, len(raw), 3):
        r, g, b = raw[i], raw[i + 1], raw[i + 2]
        if max(r, g, b) - min(r, g, b) > 36:
            colored += 1
    return colored / max(1, total)


def detect_stage_seam_ts(video, draw_start_s, draw_dur_s, clip_path=None):
    """Locate Stage A -> Stage B transition inside sec_0k_draw."""
    if clip_path:
        clip_dir = os.path.dirname(clip_path)
        for cand_name in ("stitch_meta.json", "clean_report.json", "meta.json"):
            cand = os.path.join(clip_dir, cand_name)
            if os.path.exists(cand):
                try:
                    with open(cand) as f:
                        d = json.load(f)
                    if "stage_a" in d and "trim_seconds" in d["stage_a"]:
                        return round(draw_start_s + float(d["stage_a"]["trim_seconds"]), 3), "stitch_meta"
                except Exception:
                    pass
        for a_name in ("stageA_clean.mp4", "stageA.mp4"):
            a_path = os.path.join(clip_dir, a_name)
            if os.path.exists(a_path):
                try:
                    out = subprocess.check_output([
                        "ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", a_path
                    ]).decode()
                    dur_a = float(json.loads(out)["format"]["duration"])
                    if 1.5 <= dur_a < draw_dur_s - 1.0:
                        return round(draw_start_s + dur_a, 3), f"probe_{a_name}"
                except Exception:
                    pass

    with tempfile.TemporaryDirectory(prefix="stage_scan_") as tmp:
        samples = []
        t = draw_start_s + 1.0
        t_end = draw_start_s + draw_dur_s - 0.5
        idx = 0
        while t <= t_end:
            p = os.path.join(tmp, f"f_{idx:03d}.png")
            extract_frame(video, t, p)
            cf = frame_chroma_fraction(p)
            samples.append((t, cf))
            t += 0.25
            idx += 1
        if len(samples) >= 4:
            best_t = draw_start_s + draw_dur_s * 0.48
            best_jump = -1.0
            for i in range(1, len(samples) - 1):
                before = sum(x[1] for x in samples[:i]) / i
                after = sum(x[1] for x in samples[i:]) / (len(samples) - i)
                jump = after - before
                if jump > best_jump:
                    best_jump = jump
                    best_t = samples[i][0]
            return round(best_t, 3), "chroma_scan"

    return round(draw_start_s + draw_dur_s * 0.48, 3), "midpoint_fallback"


def build_grid_from_rows(row_lists, tile_w, out_path):
    if not row_lists:
        return
    cols = len(row_lists[0])
    rows = len(row_lists)
    with tempfile.TemporaryDirectory(prefix="grid_") as tmp:
        idx = 0
        for row in row_lists:
            for p in row:
                dst = os.path.join(tmp, f"tile_{idx:04d}.png")
                shutil.copyfile(p, dst)
                idx += 1
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-framerate", "1",
            "-start_number", "0",
            "-i", os.path.join(tmp, "tile_%04d.png"),
            "-vf", f"scale={tile_w}:-2,tile={cols}x{rows}:padding=6:margin=6:color=0x262626",
            out_path,
        ], check=True)


def measure_image_sharpness(image_path, crop_rect=None):
    """Measure unclipped Laplacian variance (0rdiv=8) and Sobel edge sharpness using ffmpeg + C-speed byte counts."""
    vf_parts = []
    if crop_rect:
        x, y, w, h = crop_rect
        vf_parts.append(f"crop={w}:{h}:{x}:{y}")
    vf_parts.append("format=gray")
    vf_sobel = ",".join(vf_parts + ["sobel"])
    vf_lap = ",".join(vf_parts + ["convolution=0m=0 1 0 1 -4 1 0 1 0:0rdiv=8:0bias=128"])

    raw_s = subprocess.check_output(["ffmpeg", "-v", "quiet", "-i", image_path, "-vf", vf_sobel, "-f", "rawvideo", "-"])
    raw_l = subprocess.check_output(["ffmpeg", "-v", "quiet", "-i", image_path, "-vf", vf_lap, "-f", "rawvideo", "-"])
    hs = [raw_s.count(i) for i in range(256)]
    hl = [raw_l.count(i) for i in range(256)]
    n = max(1, len(raw_s))

    sobel_mean = sum(i * c for i, c in enumerate(hs)) / n
    sobel_rms = math.sqrt(sum(i * i * c for i, c in enumerate(hs)) / n)
    target5 = max(1, int(0.05 * n))
    rem = target5
    top_sum = 0
    for i in range(255, -1, -1):
        take = min(rem, hs[i])
        top_sum += i * take
        rem -= take
        if rem == 0:
            break
    sobel_top5 = top_sum / target5

    # True Laplacian (rescale *8 from 0rdiv=8)
    lap_var = sum((((i - 128) * 8) ** 2) * c for i, c in enumerate(hl)) / n
    lap_abs = sum(abs(i - 128) * 8 * c for i, c in enumerate(hl)) / n

    # 99th percentile absolute Laplacian
    abs_hist = [0] * 129
    for i, c in enumerate(hl):
        abs_hist[abs(i - 128)] += c
    cum = 0
    lap_p99 = 0
    for a, c in enumerate(abs_hist):
        cum += c
        if cum >= 0.99 * n:
            lap_p99 = a * 8
            break

    return {
        "sobel_mean": round(sobel_mean, 2),
        "sobel_rms": round(sobel_rms, 2),
        "sobel_top5": round(sobel_top5, 2),
        "lap_var": round(lap_var, 2),
        "lap_abs": round(lap_abs, 2),
        "lap_p99": lap_p99,
    }


def extract_ink_edge_points(gray_bytes, w, h, margin=8, stride=4, max_pts=3000):
    """Collect native-pixel high-gradient edge points (x, y) for sub-pixel/1px shift search."""
    pts = []
    for y in range(margin, h - margin, stride):
        row = y * w
        for x in range(margin, w - margin, stride):
            idx = row + x
            gx = abs(gray_bytes[idx + 1] - gray_bytes[idx - 1])
            gy = abs(gray_bytes[idx + w] - gray_bytes[idx - w])
            g = gx + gy
            if g >= 45:
                pts.append((g, x, y))
    if len(pts) > max_pts:
        pts.sort(reverse=True)
        step = max(1, len(pts) // max_pts)
        pts = pts[::step][:max_pts]
    return [(x, y) for _, x, y in pts]


def find_best_shift(gray_a, gray_b, w, h, max_shift=4, trim_frac=0.80):
    """Find integer pixel shift (dx, dy) maximizing alignment between native-resolution gray frames."""
    pts = extract_ink_edge_points(gray_a, w, h, margin=max_shift + 2, stride=4, max_pts=1200)
    if len(pts) < 40:
        pts = extract_ink_edge_points(gray_a, w, h, margin=max_shift + 2, stride=2, max_pts=1200)
    if not pts:
        return {"best_shift": [0, 0], "mae_at_zero": 0.0, "mae_at_best": 0.0, "points": 0}

    n_keep = max(1, int(len(pts) * trim_frac))
    best_dx, best_dy = 0, 0
    best_mae = 1e9
    zero_mae = 1e9

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            errs = []
            for x, y in pts:
                va = gray_a[y * w + x]
                vb = gray_b[(y + dy) * w + (x + dx)]
                errs.append(abs(va - vb))
            if trim_frac < 0.99:
                errs.sort()
                mae = sum(errs[:n_keep]) / n_keep
            else:
                mae = sum(errs) / len(errs)
            if dx == 0 and dy == 0:
                zero_mae = mae
            if mae < best_mae - 1e-6 or (abs(mae - best_mae) <= 1e-6 and (abs(dx) + abs(dy)) < (abs(best_dx) + abs(best_dy))):
                best_mae = mae
                best_dx, best_dy = dx, dy

    # Tie-breaker: require meaningful improvement (> 0.25 MAE) to claim non-zero shift
    if (best_dx != 0 or best_dy != 0) and (zero_mae - best_mae) < 0.25:
        best_dx, best_dy = 0, 0
        best_mae = zero_mae

    return {
        "best_shift": [best_dx, best_dy],
        "mae_at_zero": round(zero_mae, 3),
        "mae_at_best": round(best_mae, 3),
        "points": len(pts),
    }


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def build_outside_active_mask(poly_1000, canvas_w, canvas_h, crop_px, out_w, out_h, scale_div=4, dilate_px=18):
    """Build coarse binary mask (True = OUTSIDE dilated active polygon, i.e., static neighbor zone)."""
    mw = out_w // scale_div
    mh = out_h // scale_div
    cx, cy, cw, ch = crop_px
    poly_v = [
        ((px / 1000.0 * canvas_w - cx) * mw / cw, (py / 1000.0 * canvas_h - cy) * mh / ch)
        for px, py in poly_1000
    ]
    xs = [p[0] for p in poly_v]
    ys = [p[1] for p in poly_v]
    bx0 = max(0, int(math.floor(min(xs))) - 1)
    by0 = max(0, int(math.floor(min(ys))) - 1)
    bx1 = min(mw - 1, int(math.ceil(max(xs))) + 1)
    by1 = min(mh - 1, int(math.ceil(max(ys))) + 1)

    inside = [False] * (mw * mh)
    for y in range(by0, by1 + 1):
        row = y * mw
        for x in range(bx0, bx1 + 1):
            if point_in_poly(x + 0.5, y + 0.5, poly_v):
                inside[row + x] = True

    r = max(1, int(round(dilate_px / scale_div)))
    dilated = list(inside)
    r2 = r * r
    offsets = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r2]
    for y in range(max(0, by0 - r), min(mh, by1 + r + 1)):
        for x in range(max(0, bx0 - r), min(mw, bx1 + r + 1)):
            if inside[y * mw + x]:
                for dx, dy in offsets:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < mw and 0 <= ny < mh:
                        dilated[ny * mw + nx] = True

    return [not v for v in dilated], mw, mh, scale_div


def measure_neighbor_stability(
    video, t_draw_start, t_draw_dur, sec_start_img, poly_1000, canvas_w, canvas_h, crop_px, out_w, out_h, tmp_dir
):
    """Measure static neighbor MAE & shift during sec_0k_draw outside dilated active poly_k."""
    outside_mask, mw, mh, sdiv = build_outside_active_mask(
        poly_1000, canvas_w, canvas_h, crop_px, out_w, out_h, scale_div=4, dilate_px=18
    )
    ref_gray = read_raw_gray(sec_start_img, out_w, out_h)

    # Collect static neighbor coordinates where sec_0k_start has ink/content (or edges)
    neighbor_all_pts = []
    neighbor_ink_pts = []
    for y in range(6, out_h - 6, 4):
        my = y // sdiv
        row = y * out_w
        mrow = my * mw
        for x in range(6, out_w - 6, 4):
            if outside_mask[mrow + (x // sdiv)]:
                v = ref_gray[row + x]
                neighbor_all_pts.append((x, y, v))
                if v < 150:
                    neighbor_ink_pts.append((x, y, v))

    if len(neighbor_ink_pts) < 40:
        return {
            "neighbor_points": len(neighbor_all_pts),
            "neighbor_ink_points": len(neighbor_ink_pts),
            "neighbor_static_mae": 0.0,
            "neighbor_ink_mae": 0.0,
            "neighbor_max_shift_px": 0,
            "applicable": False,
        }

    # Cap points for speed while keeping spatial spread
    if len(neighbor_all_pts) > 4000:
        step = max(1, len(neighbor_all_pts) // 4000)
        neighbor_all_pts = neighbor_all_pts[::step]
    if len(neighbor_ink_pts) > 1500:
        step = max(1, len(neighbor_ink_pts) // 1500)
        neighbor_ink_pts = neighbor_ink_pts[::step]

    sample_fracs = [0.20, 0.40, 0.60, 0.80]
    frame_maes = []
    ink_maes = []
    max_shift_px = 0

    for idx_s, frac in enumerate(sample_fracs):
        ts = t_draw_start + t_draw_dur * frac
        fp = os.path.join(tmp_dir, f"nbr_{idx_s}.png")
        extract_frame(video, ts, fp)
        f_gray = read_raw_gray(fp, out_w, out_h)

        errs_all = []
        for x, y, v_ref in neighbor_all_pts:
            diff = abs(f_gray[y * out_w + x] - v_ref)
            if diff <= 40:  # exclude moving hand/shadow occlusion
                errs_all.append(diff)
        if errs_all:
            frame_maes.append(sum(errs_all) / len(errs_all))

        errs_ink = []
        unocc_ink = []
        for x, y, v_ref in neighbor_ink_pts:
            diff = abs(f_gray[y * out_w + x] - v_ref)
            if diff <= 40:
                errs_ink.append(diff)
                unocc_ink.append((x, y, v_ref))
        if errs_ink:
            ink_maes.append(sum(errs_ink) / len(errs_ink))

        if len(unocc_ink) >= 60:
            # Check integer shift on unoccluded neighbor ink points
            zero_e = sum(abs(f_gray[y * out_w + x] - v_ref) for x, y, v_ref in unocc_ink) / len(unocc_ink)
            best_e = zero_e
            bdx, bdy = 0, 0
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if dx == 0 and dy == 0:
                        continue
                    e = sum(abs(f_gray[(y + dy) * out_w + (x + dx)] - v_ref) for x, y, v_ref in unocc_ink) / len(unocc_ink)
                    if e < best_e - 0.5:
                        best_e = e
                        bdx, bdy = dx, dy
            max_shift_px = max(max_shift_px, max(abs(bdx), abs(bdy)))

    return {
        "neighbor_points": len(neighbor_all_pts),
        "neighbor_ink_points": len(neighbor_ink_pts),
        "neighbor_static_mae": round(sum(frame_maes) / len(frame_maes), 3) if frame_maes else 0.0,
        "neighbor_ink_mae": round(sum(ink_maes) / len(ink_maes), 3) if ink_maes else 0.0,
        "neighbor_max_shift_px": max_shift_px,
        "applicable": True,
    }


def check_bw_4k_alignment(bw_4k_path, upscaled_4k_path, sections):
    """Verify bw_4k_<slug>.jpg vs upscaled_4k_<slug>.jpg has best_shift==(0,0) and ink_MAE<=12."""
    bw_w, bw_h = probe_image_size(bw_4k_path)
    up_w, up_h = probe_image_size(upscaled_4k_path)
    if (bw_w, bw_h) != (up_w, up_h):
        return {
            "bw_path": os.path.abspath(bw_4k_path),
            "upscaled_path": os.path.abspath(upscaled_4k_path),
            "bw_size": [bw_w, bw_h],
            "upscaled_size": [up_w, up_h],
            "size_match": False,
            "best_shift": None,
            "ink_mae": None,
            "pass": False,
        }

    up_rgb = read_raw_rgb(upscaled_4k_path)
    bw_gray = read_raw_gray(bw_4k_path)

    # Extract dark neutral black/navy stroke points from upscaled_4k (native resolution, strided by 6)
    ink_pts = []
    margin = 24
    for y in range(margin, up_h - margin, 6):
        row = y * up_w
        for x in range(margin, up_w - margin, 6):
            i = (row + x) * 3
            r, g, b = up_rgb[i], up_rgb[i + 1], up_rgb[i + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            chroma = max(r, g, b) - min(r, g, b)
            if lum < 115.0 and chroma < 45:
                ink_pts.append((x, y, int(round(lum))))

    if len(ink_pts) > 8000:
        step = max(1, len(ink_pts) // 8000)
        sample_pts = ink_pts[::step]
    else:
        sample_pts = ink_pts

    if not sample_pts:
        return {
            "bw_path": os.path.abspath(bw_4k_path),
            "upscaled_path": os.path.abspath(upscaled_4k_path),
            "bw_size": [bw_w, bw_h],
            "upscaled_size": [up_w, up_h],
            "size_match": True,
            "best_shift": [0, 0],
            "ink_mae": 0.0,
            "points": 0,
            "pass": True,
        }

    # Coarse step-2 search over [-20..20], then fine 1px search around best
    best_dx, best_dy = 0, 0
    best_mae = 1e9
    for dy in range(-20, 21, 2):
        for dx in range(-20, 21, 2):
            mae = sum(abs(bw_gray[(y + dy) * bw_w + (x + dx)] - lum) for x, y, lum in sample_pts) / len(sample_pts)
            if mae < best_mae:
                best_mae = mae
                best_dx, best_dy = dx, dy

    cx0, cy0 = best_dx, best_dy
    zero_mae = sum(abs(bw_gray[y * bw_w + x] - lum) for x, y, lum in sample_pts) / len(sample_pts)
    best_mae = zero_mae
    best_dx, best_dy = 0, 0
    for dy in range(max(-20, cy0 - 2), min(21, cy0 + 3)):
        for dx in range(max(-20, cx0 - 2), min(21, cx0 + 3)):
            mae = sum(abs(bw_gray[(y + dy) * bw_w + (x + dx)] - lum) for x, y, lum in sample_pts) / len(sample_pts)
            if mae < best_mae - 0.15:
                best_mae = mae
                best_dx, best_dy = dx, dy
    if (best_dx != 0 or best_dy != 0) and (zero_mae - best_mae) < 0.25:
        best_dx, best_dy = 0, 0
        best_mae = zero_mae

    passed = (
        best_dx == 0
        and best_dy == 0
        and zero_mae <= 12.0
        and (bw_w, bw_h) in ((3840, 2160), (2160, 3840))
    )
    return {
        "bw_path": os.path.abspath(bw_4k_path),
        "upscaled_path": os.path.abspath(upscaled_4k_path),
        "bw_size": [bw_w, bw_h],
        "upscaled_size": [up_w, up_h],
        "size_match": True,
        "best_shift": [best_dx, best_dy],
        "ink_mae": round(zero_mae, 3),
        "ink_mae_at_best": round(best_mae, 3),
        "points": len(sample_pts),
        "pass": passed,
    }


def draw_text_on_rgb(buf, w, h, x0, y0, text, color=(245, 245, 245), scale=2):
    x = x0
    for ch in text.upper():
        glyph = FONT_5X7.get(ch) or FONT_5X7.get(" ")
        for row_idx, bits in enumerate(glyph):
            for col_idx in range(5):
                if (bits >> (4 - col_idx)) & 1:
                    for sy in range(scale):
                        py = y0 + row_idx * scale + sy
                        if not (0 <= py < h):
                            continue
                        for sx in range(scale):
                            px = x + col_idx * scale + sx
                            if 0 <= px < w:
                                off = (py * w + px) * 3
                                buf[off] = color[0]
                                buf[off + 1] = color[1]
                                buf[off + 2] = color[2]
        x += 6 * scale


def find_densest_native_patch(frame_path, frame_w, frame_h, bbox_1080, patch_w=940, patch_h=420):
    """Find best 1:1 native-pixel patch centered on text/ink inside bbox_1080."""
    patch_w = min(patch_w, max(64, frame_w - 40))
    patch_h = min(patch_h, max(64, frame_h - 40))
    bx0, by0, bx1, by1 = bbox_1080
    cx = (bx0 + bx1) // 2
    cy = (by0 + by1) // 2
    px0 = max(0, min(frame_w - patch_w, cx - patch_w // 2))
    py0 = max(0, min(frame_h - patch_h, cy - patch_h // 2))

    # Refine over a small grid to pick richest dark-ink/edge density
    gray = read_raw_gray(frame_path, frame_w, frame_h)
    best_x0, best_y0 = px0, py0
    best_score = -1
    cand_xs = sorted(set([
        px0,
        max(0, min(frame_w - patch_w, bx0 - 20)),
        max(0, min(frame_w - patch_w, bx1 - patch_w + 20)),
    ]))
    cand_ys = sorted(set([
        py0,
        max(0, min(frame_h - patch_h, by0 - 20)),
        max(0, min(frame_h - patch_h, by1 - patch_h + 20)),
    ]))
    for cy0 in cand_ys:
        for cx0 in cand_xs:
            score = 0
            for y in range(cy0 + 8, cy0 + patch_h - 8, 8):
                row = y * frame_w
                for x in range(cx0 + 8, cx0 + patch_w - 8, 8):
                    g = abs(gray[row + x + 1] - gray[row + x - 1]) + abs(gray[row + frame_w + x] - gray[row - frame_w + x])
                    if g > 30:
                        score += 1
            if score > best_score:
                best_score = score
                best_x0, best_y0 = cx0, cy0
    return best_x0, best_y0, patch_w, patch_h


def build_sharpness_compare_png(rows_info, vid_w, vid_h, out_png):
    """Render side-by-side 1:1 native-pixel v3 (left) vs v4 (right) comparison PNG with zero rescaling."""
    if not rows_info:
        return
    patch_w = 940
    patch_h = 420
    header_h = 30
    gap = 12
    pad = 10
    total_w = pad * 2 + patch_w * 2 + gap
    row_h = header_h + patch_h
    total_h = pad * 2 + len(rows_info) * row_h + (len(rows_info) - 1) * gap

    canvas = bytearray([28, 28, 32] * (total_w * total_h))

    for r_idx, item in enumerate(rows_info):
        y_base = pad + r_idx * (row_h + gap)
        x_left = pad
        x_right = pad + patch_w + gap

        # Header bars
        for y in range(y_base, y_base + header_h):
            row_off = y * total_w
            for x in range(x_left, x_left + patch_w):
                off = (row_off + x) * 3
                canvas[off:off + 3] = b"\x36\x28\x28"
            for x in range(x_right, x_right + patch_w):
                off = (row_off + x) * 3
                canvas[off:off + 3] = b"\x22\x38\x28"

        lbl_l = f"V3 BASELINE 1:1 | {item['id']} | LAP={item.get('v3_lap_var', 'NA')} SOBEL={item.get('v3_sobel_mean', 'NA')}"
        lbl_r = f"V4 PHASE-4  1:1 | {item['id']} | LAP={item['v4_lap_var']} SOBEL={item['v4_sobel_mean']}"
        draw_text_on_rgb(canvas, total_w, total_h, x_left + 10, y_base + 8, lbl_l, color=(255, 210, 200), scale=2)
        draw_text_on_rgb(canvas, total_w, total_h, x_right + 10, y_base + 8, lbl_r, color=(200, 255, 210), scale=2)

        px, py, pw, ph = item["patch_rect"]
        v4_rgb = read_raw_rgb(item["v4_frame"])
        v3_rgb = read_raw_rgb(item["v3_frame"]) if item.get("v3_frame") and os.path.exists(item["v3_frame"]) else None

        for ly in range(patch_h):
            src_y = py + ly
            dst_y = y_base + header_h + ly
            dst_off_l = (dst_y * total_w + x_left) * 3
            dst_off_r = (dst_y * total_w + x_right) * 3
            src_off = (src_y * vid_w + px) * 3
            row_bytes = pw * 3
            canvas[dst_off_r:dst_off_r + row_bytes] = v4_rgb[src_off:src_off + row_bytes]
            if v3_rgb is not None:
                v3_px, v3_py = item.get("v3_patch_xy", (px, py))
                v3_src_off = ((v3_py + ly) * vid_w + v3_px) * 3
                canvas[dst_off_l:dst_off_l + row_bytes] = v3_rgb[v3_src_off:v3_src_off + row_bytes]

    with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as tf:
        ppm_path = tf.name
        tf.write(f"P6\n{total_w} {total_h}\n255\n".encode("ascii"))
        tf.write(canvas)
    try:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", ppm_path, out_png
        ], check=True)
    finally:
        if os.path.exists(ppm_path):
            os.remove(ppm_path)


def audit_sections_zoom(sections_plan):
    if isinstance(sections_plan, list):
        sec_list = sections_plan
        canvas_w = 1920
        canvas_h = 1080
    else:
        sec_list = sections_plan.get("sections") or sections_plan.get("plan") or []
        canvas_w = int(sections_plan.get("width") or 1920)
        canvas_h = int(sections_plan.get("height") or 1080)

    try:
        sec_list = sorted(sec_list, key=lambda s: int(s.get("order", 0)))
    except Exception:
        pass

    items = []
    weak_zoom_sections = []
    clipped_sections = []
    for idx, sec in enumerate(sec_list, start=1):
        sec_id = sec.get("id", f"sec_{idx:02d}")
        title = sec.get("title") or sec.get("name") or "(untitled)"
        order_num = int(sec.get("order", idx))
        crop = sec.get("crop_px")
        bbox = sec.get("ink_bbox_px")
        cw_frac = None
        zoom_factor = None
        is_banner_exception = (order_num == 1) and any(
            k in (sec_id + " " + title).lower() for k in ("banner", "header", "title")
        )
        min_zoom = 1.45 if is_banner_exception else 1.60
        weak_zoom = False
        is_portrait_wide_card = (
            canvas_h > canvas_w
            and bbox
            and len(bbox) == 4
            and (bbox[2] - bbox[0]) > 0.58 * canvas_w
        )
        if crop and len(crop) == 4:
            cx, cy, cw, ch = [float(v) for v in crop]
            cw_frac = round(cw / canvas_w, 4)
            zoom_factor = round(canvas_w / max(1.0, cw), 3)
            if zoom_factor < min_zoom and not is_portrait_wide_card:
                weak_zoom = True
                weak_zoom_sections.append(sec_id)

        margins = None
        clipped = False
        if crop and bbox and len(crop) == 4 and len(bbox) == 4:
            cx, cy, cw, ch = crop
            bx0, by0, bx1, by1 = bbox
            margins = {
                "left": round(bx0 - cx, 1),
                "top": round(by0 - cy, 1),
                "right": round((cx + cw) - bx1, 1),
                "bottom": round((cy + ch) - by1, 1),
            }
            if min(margins.values()) < 0:
                clipped = True
                clipped_sections.append(sec_id)

        items.append({
            "order": order_num,
            "id": sec_id,
            "title": title,
            "description": sec.get("description") or sec.get("summary") or "",
            "crop_px": crop,
            "ink_bbox_px": bbox,
            "polygon_1000": sec.get("polygon_1000"),
            "cw_frac": cw_frac,
            "zoom_factor": zoom_factor,
            "min_required_zoom": min_zoom,
            "weak_zoom_flag": weak_zoom,
            "crop_margins_px": margins,
            "clipped_ink_flag": clipped,
        })

    return {
        "canvas_width": canvas_w,
        "canvas_height": canvas_h,
        "sections": items,
        "weak_zoom_sections": weak_zoom_sections,
        "clipped_sections": clipped_sections,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Phase-4 strict video audit: sharpness (v3 vs v4), jitter & 4K B&W alignment, 6x6 contact sheet, zoom/margins & seam strips."
    )
    parser.add_argument("video", help="Path to generated Phase-4 video file")
    parser.add_argument("ref_img", help="Path to reference sketchnote image")
    parser.add_argument("sections_plan", help="Path to sections_plan.json")
    parser.add_argument("report_dir", help="Output report directory")
    parser.add_argument("--sections-dir", default=None, help="Directory with state_00..0N.jpg and sections_overlay.jpg")
    parser.add_argument("--meta", default=None, help="Optional composite meta.json path")
    parser.add_argument("--blank", default=None, help="Optional blank canvas image path")
    parser.add_argument("--jitter-audit", default=None, help="Optional jitter_audit.json path")
    parser.add_argument("--v3-video", default=None, help="Optional Phase-3 baseline video for v3 vs v4 sharpness comparison")
    parser.add_argument("--v3-meta", default=None, help="Optional Phase-3 composite meta.json")
    parser.add_argument("--v3-sections-plan", default=None, help="Optional Phase-3 sections_plan.json")
    parser.add_argument("--bw-4k", default=None, help="Optional inputs_4k/bw_4k_<slug>.jpg")
    parser.add_argument("--upscaled-4k", default=None, help="Optional inputs_4k/upscaled_4k_<slug>.jpg")
    args = parser.parse_args()

    video = args.video
    ref_img = args.ref_img
    sections_plan_path = args.sections_plan
    report_dir = args.report_dir
    sections_dir = args.sections_dir or os.path.dirname(os.path.abspath(sections_plan_path))
    frames_dir = os.path.join(report_dir, "frames")
    seams_dir = os.path.join(report_dir, "seams")
    sharp_dir = os.path.join(report_dir, "sharpness_frames")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(seams_dir, exist_ok=True)
    os.makedirs(sharp_dir, exist_ok=True)

    with open(os.path.join(report_dir, "probe.json")) as f:
        probe = json.load(f)
    with open(os.path.join(report_dir, "ref_probe.json")) as f:
        ref_probe = json.load(f)
    with open(sections_plan_path) as f:
        sections_plan = json.load(f)

    slug = infer_slug(video, sections_plan_path, sections_plan)

    # Auto-detect optional v3 baseline, jitter_audit.json, and 4K masters
    jitter_audit_path = args.jitter_audit
    if not jitter_audit_path:
        cand = os.path.join(os.path.dirname(os.path.abspath(video)), "jitter_audit.json")
        if os.path.exists(cand):
            jitter_audit_path = cand

    v3_video = args.v3_video
    if not v3_video and slug:
        for cand in (
            os.path.join("results_v3", f"{slug}_v3_animated.mp4"),
            os.path.join("experiments_v3", f"final_{slug}", "output.mp4"),
        ):
            if os.path.exists(cand):
                v3_video = cand
                break

    v3_meta_path = args.v3_meta
    if not v3_meta_path and slug:
        cand = os.path.join("experiments_v3", f"final_{slug}", "meta.json")
        if os.path.exists(cand):
            v3_meta_path = cand

    v3_plan_path = args.v3_sections_plan
    if not v3_plan_path and slug:
        cand = os.path.join("sections_v3", slug, "sections_plan.json")
        if os.path.exists(cand):
            v3_plan_path = cand

    bw_4k_path = args.bw_4k
    if not bw_4k_path and slug:
        cand = os.path.join("inputs_4k", f"bw_4k_{slug}.jpg")
        if os.path.exists(cand):
            bw_4k_path = cand

    upscaled_4k_path = args.upscaled_4k
    if not upscaled_4k_path and slug:
        cand = os.path.join("inputs_4k", f"upscaled_4k_{slug}.jpg")
        if os.path.exists(cand):
            upscaled_4k_path = cand

    v_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise RuntimeError("No video stream found in probe.json")
    ref_stream = next((s for s in ref_probe.get("streams", []) if s.get("codec_type") == "video"), None)
    if not ref_stream:
        raise RuntimeError("No image stream found in ref_probe.json")

    ref_w = int(ref_stream["width"])
    ref_h = int(ref_stream["height"])
    vid_w = int(v_stream["width"])
    vid_h = int(v_stream["height"])
    r_fps_raw = v_stream.get("r_frame_rate", "0/0")
    avg_fps_raw = v_stream.get("avg_frame_rate", "0/0")
    r_fps = parse_rate(r_fps_raw)
    avg_fps = parse_rate(avg_fps_raw)
    fps = avg_fps or r_fps or 24.0
    is_cfr = abs(r_fps - avg_fps) < 0.01 and r_fps > 0
    sar = v_stream.get("sample_aspect_ratio", "1:1")
    duration = float(v_stream.get("duration") or probe.get("format", {}).get("duration") or 0.0)
    if duration <= 0.0:
        raise RuntimeError("Could not determine video duration")
    nb_frames = v_stream.get("nb_frames")
    size_bytes = int(probe.get("format", {}).get("size") or os.path.getsize(video))

    # 1. Extract 36 dense frames (t_00..t_35) -> 6x6 contact sheet
    frame_dur = 1.0 / max(fps, 1.0)
    safe_end = max(0.0, duration - max(0.05, frame_dur * 1.1))
    n_grid = 36
    timestamps = []
    for i in range(n_grid):
        out_path = os.path.join(frames_dir, f"t_{i:02d}.png")
        if i == 0:
            ts = 0.0
            shutil.copyfile(os.path.join(report_dir, "frame_first.png"), out_path)
        elif i == n_grid - 1:
            ts = duration
            shutil.copyfile(os.path.join(report_dir, "frame_last.png"), out_path)
        else:
            ts = round(i * safe_end / (n_grid - 1), 4)
            extract_frame(video, ts, out_path, max_ts=safe_end)
        timestamps.append(round(ts, 3))

    contact_sheet = os.path.join(report_dir, "contact_sheet.png")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", "1",
        "-start_number", "0",
        "-i", os.path.join(frames_dir, "t_%02d.png"),
        "-vf", "scale=360:-2,tile=6x6:padding=6:margin=6:color=0x262626",
        contact_sheet,
    ], check=True)

    # 2. SSIM / PSNR metrics
    first_metrics = compare_frame(os.path.join(report_dir, "frame_first.png"), ref_img, ref_w, ref_h)
    last_metrics = compare_frame(os.path.join(report_dir, "frame_last.png"), ref_img, ref_w, ref_h)
    blank_img = args.blank
    if not blank_img:
        cand = os.path.join(sections_dir, "state_00.jpg")
        if os.path.exists(cand):
            blank_img = cand
        elif isinstance(sections_plan, dict) and sections_plan.get("blank_image") and os.path.exists(sections_plan["blank_image"]):
            blank_img = sections_plan["blank_image"]

    first_vs_blank = compare_frame(os.path.join(report_dir, "frame_first.png"), blank_img, vid_w, vid_h) if blank_img else None
    last_vs_upscaled = (
        compare_frame(os.path.join(report_dir, "frame_last.png"), upscaled_4k_path, vid_w, vid_h)
        if upscaled_4k_path and os.path.exists(upscaled_4k_path)
        else None
    )

    progression = []
    for i in range(n_grid):
        m = compare_frame(os.path.join(frames_dir, f"t_{i:02d}.png"), ref_img, ref_w, ref_h)
        progression.append({
            "frame": f"t_{i:02d}",
            "timestamp_sec": timestamps[i],
            "ssim_all": m["ssim_all"],
            "ssim_y": m["ssim_y"],
            "psnr_avg": m["psnr_avg"],
        })

    # 3. Zoom & Margin Audit
    zoom_audit = audit_sections_zoom(sections_plan)
    sec_lines = []
    for s in zoom_audit["sections"]:
        crop_str = f" | crop_px={s['crop_px']} | zoom={s['zoom_factor']}x (cw/W={s['cw_frac']})" if s["crop_px"] else ""
        desc_str = f" — {s['description']}" if s["description"] else ""
        sec_lines.append(f"  {s['order']}. [{s['id']}] {s['title']}{crop_str}{desc_str}")
    with open(os.path.join(report_dir, "expected_sections.txt"), "w") as f:
        f.write("\n".join(sec_lines) + "\n")

    # 4. Seam Strips, Paper-Tone Delta, Seam Jitter & Static Neighbor Stability
    meta_path = args.meta
    if not meta_path:
        cand = os.path.join(os.path.dirname(os.path.abspath(video)), "meta.json")
        if os.path.exists(cand):
            meta_path = cand

    ref_paper_img = blank_img or os.path.join(report_dir, "frame_first.png")
    ref_paper_tone = sample_paper_tone(ref_paper_img)

    seam_audit = {
        "meta_used": os.path.abspath(meta_path) if meta_path and os.path.exists(meta_path) else None,
        "ref_paper_tone": ref_paper_tone,
        "sections": [],
        "tone_shift_flags": [],
        "hand_seam_flags": [],
        "seam_strips": {},
    }

    jitter_check = {
        "external_jitter_audit_path": os.path.abspath(jitter_audit_path) if jitter_audit_path and os.path.exists(jitter_audit_path) else None,
        "external_jitter_audit": None,
        "bw_4k_alignment": None,
        "sections": [],
        "seam_jitter_flags": [],
        "neighbor_jitter_flags": [],
    }

    if jitter_audit_path and os.path.exists(jitter_audit_path):
        with open(jitter_audit_path) as f:
            jitter_check["external_jitter_audit"] = json.load(f)

    if bw_4k_path and upscaled_4k_path and os.path.exists(bw_4k_path) and os.path.exists(upscaled_4k_path):
        jitter_check["bw_4k_alignment"] = check_bw_4k_alignment(bw_4k_path, upscaled_4k_path, zoom_audit["sections"])

    # Load v3 timeline/plan if available for v3 vs v4 sharpness compare
    v3_draw_end_ts = {}
    v3_safe_end = None
    v3_sec_by_order = {}
    if v3_video and v3_meta_path and os.path.exists(v3_video) and os.path.exists(v3_meta_path):
        with open(v3_meta_path) as f:
            v3_meta = json.load(f)
        v3_dur = float(v3_meta.get("duration_s") or 0.0)
        v3_safe_end = max(0.0, v3_dur - 0.05) if v3_dur > 0 else None
        for item in v3_meta.get("timeline", []):
            m = re.match(r"sec_(\d+)_zoom_out", item.get("segment", ""))
            if m:
                v3_draw_end_ts[int(m.group(1))] = float(item["start_s"]) - 0.042
        if v3_plan_path and os.path.exists(v3_plan_path):
            with open(v3_plan_path) as f:
                v3_plan = json.load(f)
            v3_za = audit_sections_zoom(v3_plan)
            for s in v3_za["sections"]:
                s["_canvas_w"] = v3_za["canvas_width"]
                s["_canvas_h"] = v3_za["canvas_height"]
            v3_sec_by_order = {s["order"]: s for s in v3_za["sections"]}

    sharpness_audit = {
        "v3_baseline_video": os.path.abspath(v3_video) if v3_video and os.path.exists(v3_video) else None,
        "sections": [],
        "blurry_text_sections": [],
        "mean_v4_lap_var": None,
        "mean_v3_lap_var": None,
        "mean_lap_var_ratio": None,
        "compare_image": None,
    }

    draw_end_frames = {}

    if meta_path and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        timeline = meta.get("timeline", [])
        clips = meta.get("clips", [])

        zi_rows, stage_rows, zo_rows, hold_rows = [], [], [], []
        offsets_6 = [-0.25, -0.125, -0.042, 0.0, 0.083, 0.25]

        sec_entries = {}
        for item in timeline:
            seg = item.get("segment", "")
            m = re.match(r"sec_(\d+)_(zoom_in|draw|zoom_out|overview_hold)", seg)
            if m:
                k = int(m.group(1))
                sec_entries.setdefault(k, {})[m.group(2)] = item

        sec_by_order = {s["order"]: s for s in zoom_audit["sections"]}

        for k in sorted(sec_entries.keys()):
            ev = sec_entries[k]
            sec_meta = sec_by_order.get(k, {})
            sec_id = sec_meta.get("id", f"sec_{k:02d}")
            clip_path = clips[k - 1] if k - 1 < len(clips) else None
            sec_dir = os.path.join(seams_dir, f"sec_{k:02d}")
            os.makedirs(sec_dir, exist_ok=True)

            sec_report = {"section_index": k, "section_id": sec_id}
            sec_jit = {"section_index": k, "section_id": sec_id}

            # A. zoom_in_end seam
            if "zoom_in" in ev and "draw" in ev:
                t_zi_end = ev["draw"]["start_s"]
                row = []
                for idx_o, off in enumerate(offsets_6):
                    p = os.path.join(sec_dir, f"zi_{idx_o}.png")
                    extract_frame(video, t_zi_end + off, p, max_ts=safe_end)
                    row.append(p)
                zi_rows.append(row)
                tone_before = sample_paper_tone(row[2])
                tone_after = sample_paper_tone(row[3])
                d_seam = rgb_delta(tone_after["rgb"], tone_before["rgb"])
                d_ref = rgb_delta(tone_after["rgb"], ref_paper_tone["rgb"])
                d_luma = round(abs(tone_after["luma"] - tone_before["luma"]), 2)
                flag = d_seam["max_channel"] >= 10 or d_luma >= 8.0 or d_ref["max_channel"] >= 12
                if flag:
                    seam_audit["tone_shift_flags"].append(f"{sec_id}:zoom_in_end")
                sec_report["zoom_in_end"] = {
                    "t_seam": round(t_zi_end, 3),
                    "before_rgb": tone_before["rgb"],
                    "after_rgb": tone_after["rgb"],
                    "seam_delta_max": d_seam["max_channel"],
                    "seam_delta_luma": d_luma,
                    "vs_ref_paper_delta_max": d_ref["max_channel"],
                    "tone_shift_flag": flag,
                }
                # Pixel shift & SSIM across zoom_in -> stageA
                zi_ssim = compare_two_images_ssim(row[2], row[3])
                sh = find_best_shift(read_raw_gray(row[2]), read_raw_gray(row[3]), vid_w, vid_h, max_shift=6)
                sec_jit["zoom_in_to_stageA"] = {
                    "ssim": zi_ssim,
                    "best_shift_px": sh["best_shift"],
                    "mae_at_zero": sh["mae_at_zero"],
                }
                if sh["best_shift"] != [0, 0] or zi_ssim < 0.980:
                    jitter_check["seam_jitter_flags"].append(f"{sec_id}:zoom_in->stageA(shift={sh['best_shift']},ssim={zi_ssim})")

            # B. stage_seam (Stage A -> Stage B)
            if "draw" in ev:
                t_stage, stage_src = detect_stage_seam_ts(
                    video, ev["draw"]["start_s"], ev["draw"]["dur_s"], clip_path=clip_path
                )
                row = []
                for idx_o, off in enumerate(offsets_6):
                    p = os.path.join(sec_dir, f"stage_{idx_o}.png")
                    extract_frame(video, t_stage + off, p, max_ts=safe_end)
                    row.append(p)
                stage_rows.append(row)
                tone_before = sample_paper_tone(row[1])
                tone_after = sample_paper_tone(row[4])
                d_seam = rgb_delta(tone_after["rgb"], tone_before["rgb"])
                d_ref = rgb_delta(tone_after["rgb"], ref_paper_tone["rgb"])
                d_luma = round(abs(tone_after["luma"] - tone_before["luma"]), 2)
                flag = d_seam["max_channel"] >= 10 or d_luma >= 8.0 or d_ref["max_channel"] >= 12
                if flag:
                    seam_audit["tone_shift_flags"].append(f"{sec_id}:stage_seam")
                sec_report["stage_seam"] = {
                    "t_seam": round(t_stage, 3),
                    "detection_source": stage_src,
                    "before_rgb": tone_before["rgb"],
                    "after_rgb": tone_after["rgb"],
                    "seam_delta_max": d_seam["max_channel"],
                    "seam_delta_luma": d_luma,
                    "vs_ref_paper_delta_max": d_ref["max_channel"],
                    "tone_shift_flag": flag,
                }
                st_ssim = compare_two_images_ssim(row[2], row[3])
                sh = find_best_shift(read_raw_gray(row[2]), read_raw_gray(row[3]), vid_w, vid_h, max_shift=6, trim_frac=0.75)
                sec_jit["stageA_to_stageB"] = {
                    "ssim": st_ssim,
                    "best_shift_px": sh["best_shift"],
                    "mae_at_zero": sh["mae_at_zero"],
                }
                if sh["best_shift"] != [0, 0] and st_ssim < 0.975:
                    jitter_check["seam_jitter_flags"].append(f"{sec_id}:stageA->stageB(shift={sh['best_shift']},ssim={st_ssim})")

            # C. zoom_out_start seam + hand/content match vs cropped state_0k + sharpness frame
            if "zoom_out" in ev:
                t_zo_start = ev["zoom_out"]["start_s"]
                row = []
                for idx_o, off in enumerate(offsets_6):
                    p = os.path.join(sec_dir, f"zo_{idx_o}.png")
                    extract_frame(video, t_zo_start + off, p, max_ts=safe_end)
                    row.append(p)
                zo_rows.append(row)
                tone_before = sample_paper_tone(row[2])
                tone_after = sample_paper_tone(row[4])
                d_seam = rgb_delta(tone_after["rgb"], tone_before["rgb"])
                d_ref = rgb_delta(tone_before["rgb"], ref_paper_tone["rgb"])
                d_luma = round(abs(tone_after["luma"] - tone_before["luma"]), 2)
                tone_flag = d_seam["max_channel"] >= 10 or d_luma >= 8.0 or d_ref["max_channel"] >= 12
                if tone_flag:
                    seam_audit["tone_shift_flags"].append(f"{sec_id}:zoom_out_start")

                crop_ssim = None
                hand_seam_flag = False
                state_k_img = os.path.join(sections_dir, f"state_{k:02d}.jpg")
                if os.path.exists(state_k_img) and sec_meta.get("crop_px"):
                    crop_ssim = compare_frame_vs_cropped_state(
                        row[2], state_k_img, sec_meta["crop_px"], vid_w, vid_h
                    )
                    if crop_ssim < 0.975:
                        hand_seam_flag = True
                        seam_audit["hand_seam_flags"].append(f"{sec_id}:ssim={crop_ssim}")

                sec_report["zoom_out_start"] = {
                    "t_seam": round(t_zo_start, 3),
                    "before_rgb": tone_before["rgb"],
                    "after_rgb": tone_after["rgb"],
                    "seam_delta_max": d_seam["max_channel"],
                    "seam_delta_luma": d_luma,
                    "vs_ref_paper_delta_max": d_ref["max_channel"],
                    "tone_shift_flag": tone_flag,
                    "draw_last_vs_cropped_state_ssim": crop_ssim,
                    "hand_or_content_mismatch_flag": hand_seam_flag,
                }

                zo_ssim = compare_two_images_ssim(row[2], row[3])
                sh = find_best_shift(read_raw_gray(row[2]), read_raw_gray(row[3]), vid_w, vid_h, max_shift=6)
                sec_jit["stageB_to_zoom_out"] = {
                    "ssim": zo_ssim,
                    "best_shift_px": sh["best_shift"],
                    "mae_at_zero": sh["mae_at_zero"],
                }
                if sh["best_shift"] != [0, 0] or zo_ssim < 0.980:
                    jitter_check["seam_jitter_flags"].append(f"{sec_id}:stageB->zoom_out(shift={sh['best_shift']},ssim={zo_ssim})")

                # Save representative zoomed draw end frame for sharpness & v3 vs v4 comparison
                v4_draw_end = os.path.join(sharp_dir, f"v4_sec_{k:02d}.png")
                shutil.copyfile(row[2], v4_draw_end)
                draw_end_frames[k] = v4_draw_end

            # Static neighbor stability during sec_0k_draw (for k >= 2)
            sec_start_img = os.path.join(sections_dir, f"sec_{k:02d}_start.jpg")
            if k >= 2 and "draw" in ev and os.path.exists(sec_start_img) and sec_meta.get("polygon_1000") and sec_meta.get("crop_px"):
                with tempfile.TemporaryDirectory(prefix=f"nbr_sec{k:02d}_") as tmp_nbr:
                    nbr = measure_neighbor_stability(
                        video,
                        ev["draw"]["start_s"],
                        ev["draw"]["dur_s"],
                        sec_start_img,
                        sec_meta["polygon_1000"],
                        zoom_audit["canvas_width"],
                        zoom_audit["canvas_height"],
                        sec_meta["crop_px"],
                        vid_w,
                        vid_h,
                        tmp_nbr,
                    )
                sec_jit["neighbor_stability"] = nbr
                if nbr.get("applicable") and (
                    nbr["neighbor_static_mae"] > 4.0
                    or nbr["neighbor_ink_mae"] > 14.0
                    or nbr["neighbor_max_shift_px"] >= 1
                ):
                    jitter_check["neighbor_jitter_flags"].append(
                        f"{sec_id}(mae={nbr['neighbor_static_mae']},ink_mae={nbr['neighbor_ink_mae']},shift={nbr['neighbor_max_shift_px']})"
                    )

            # D. overview_hold strip
            if "overview_hold" in ev:
                t_hs = ev["overview_hold"]["start_s"]
                h_dur = ev["overview_hold"]["dur_s"]
                hold_ts = [
                    max(0.0, t_hs - 0.083),
                    t_hs,
                    t_hs + h_dur * 0.5,
                    min(safe_end, t_hs + max(0.0, h_dur - 0.042)),
                ]
                row = []
                for idx_o, ts in enumerate(hold_ts):
                    p = os.path.join(sec_dir, f"hold_{idx_o}.png")
                    extract_frame(video, ts, p, max_ts=safe_end)
                    row.append(p)
                hold_rows.append(row)
                state_k_img = os.path.join(sections_dir, f"state_{k:02d}.jpg")
                hold_ssim = compare_frame(row[2], state_k_img, vid_w, vid_h)["ssim_all"] if os.path.exists(state_k_img) else None
                sec_report["overview_hold"] = {
                    "start_s": round(t_hs, 3),
                    "dur_s": round(h_dur, 3),
                    "hold_vs_state_ssim": hold_ssim,
                }

            seam_audit["sections"].append(sec_report)
            jitter_check["sections"].append(sec_jit)

        if zi_rows:
            out_zi = os.path.join(report_dir, "seam_strip_zoom_in_end.png")
            build_grid_from_rows(zi_rows, 320, out_zi)
            seam_audit["seam_strips"]["zoom_in_end"] = out_zi
        if stage_rows:
            out_st = os.path.join(report_dir, "seam_strip_stage_seam.png")
            build_grid_from_rows(stage_rows, 320, out_st)
            seam_audit["seam_strips"]["stage_seam"] = out_st
        if zo_rows:
            out_zo = os.path.join(report_dir, "seam_strip_zoom_out_start.png")
            build_grid_from_rows(zo_rows, 320, out_zo)
            seam_audit["seam_strips"]["zoom_out_start"] = out_zo
        if hold_rows:
            out_hd = os.path.join(report_dir, "seam_strip_overview_hold.png")
            build_grid_from_rows(hold_rows, 420, out_hd)
            seam_audit["seam_strips"]["overview_hold"] = out_hd

    # 5. Measure sharpness on zoomed draw-end frames vs v3 baseline & render 1:1 compare PNG
    v4_lap_vars = []
    v3_lap_vars = []
    sec_by_order = {s["order"]: s for s in zoom_audit["sections"]}

    for k in sorted(draw_end_frames.keys()):
        sec_meta = sec_by_order.get(k, {})
        sec_id = sec_meta.get("id", f"sec_{k:02d}")
        crop_px = sec_meta.get("crop_px")
        bbox = sec_meta.get("ink_bbox_px")
        bbox_1080 = (0, 0, vid_w, vid_h)
        if crop_px and bbox and len(crop_px) == 4 and len(bbox) == 4:
            cx, cy, cw, ch = crop_px
            bx0, by0, bx1, by1 = bbox
            zx0 = max(0, int((bx0 - cx) * vid_w / cw))
            zy0 = max(0, int((by0 - cy) * vid_h / ch))
            zx1 = min(vid_w, int((bx1 - cx) * vid_w / cw))
            zy1 = min(vid_h, int((by1 - cy) * vid_h / ch))
            if zx1 - zx0 >= 64 and zy1 - zy0 >= 64:
                bbox_1080 = (zx0, zy0, zx1, zy1)

        v4_rect = (bbox_1080[0], bbox_1080[1], bbox_1080[2] - bbox_1080[0], bbox_1080[3] - bbox_1080[1])
        m_v4 = measure_image_sharpness(draw_end_frames[k], crop_rect=v4_rect)
        v4_lap_vars.append(m_v4["lap_var"])

        entry = {
            "section_index": k,
            "section_id": sec_id,
            "zoom_factor": sec_meta.get("zoom_factor"),
            "bbox_1080": list(bbox_1080),
            "v4_frame": draw_end_frames[k],
            "v4": m_v4,
            "v3_frame": None,
            "v3": None,
            "lap_var_ratio": None,
            "lap_abs_ratio": None,
        }

        if k in v3_draw_end_ts and v3_video:
            v3_frame_path = os.path.join(sharp_dir, f"v3_sec_{k:02d}.png")
            extract_frame(v3_video, v3_draw_end_ts[k], v3_frame_path, max_ts=v3_safe_end)
            v3_sec_meta = v3_sec_by_order.get(k, sec_meta)
            v3_bbox_1080 = bbox_1080
            if v3_sec_meta.get("crop_px") and v3_sec_meta.get("ink_bbox_px"):
                vcx, vcy, vcw, vch = v3_sec_meta["crop_px"]
                vbx0, vby0, vbx1, vby1 = v3_sec_meta["ink_bbox_px"]
                vzx0 = max(0, int((vbx0 - vcx) * vid_w / vcw))
                vzy0 = max(0, int((vby0 - vcy) * vid_h / vch))
                vzx1 = min(vid_w, int((vbx1 - vcx) * vid_w / vcw))
                vzy1 = min(vid_h, int((vby1 - vcy) * vid_h / vch))
                if vzx1 - vzx0 >= 64 and vzy1 - vzy0 >= 64:
                    v3_bbox_1080 = (vzx0, vzy0, vzx1, vzy1)
            v3_rect = (v3_bbox_1080[0], v3_bbox_1080[1], v3_bbox_1080[2] - v3_bbox_1080[0], v3_bbox_1080[3] - v3_bbox_1080[1])
            m_v3 = measure_image_sharpness(v3_frame_path, crop_rect=v3_rect)
            v3_lap_vars.append(m_v3["lap_var"])
            entry["v3_frame"] = v3_frame_path
            entry["v3_bbox_1080"] = list(v3_bbox_1080)
            entry["v3"] = m_v3
            entry["lap_var_ratio"] = round(m_v4["lap_var"] / max(1e-6, m_v3["lap_var"]), 3)
            entry["lap_abs_ratio"] = round(m_v4["lap_abs"] / max(1e-6, m_v3["lap_abs"]), 3)

            if m_v4["lap_var"] < 200.0 or (entry["lap_var_ratio"] < 0.92 and entry["lap_abs_ratio"] < 0.94):
                sharpness_audit["blurry_text_sections"].append(
                    f"{sec_id}(lap_v4={m_v4['lap_var']},lap_v3={m_v3['lap_var']},ratio={entry['lap_var_ratio']})"
                )
        elif m_v4["lap_var"] < 200.0:
            sharpness_audit["blurry_text_sections"].append(f"{sec_id}(lap_v4={m_v4['lap_var']})")

        sharpness_audit["sections"].append(entry)

    if v4_lap_vars:
        sharpness_audit["mean_v4_lap_var"] = round(sum(v4_lap_vars) / len(v4_lap_vars), 2)
    if v3_lap_vars:
        sharpness_audit["mean_v3_lap_var"] = round(sum(v3_lap_vars) / len(v3_lap_vars), 2)
        sharpness_audit["mean_lap_var_ratio"] = round(
            sharpness_audit["mean_v4_lap_var"] / max(1e-6, sharpness_audit["mean_v3_lap_var"]), 3
        )

    # Render side-by-side 1:1 native-pixel sharpness_compare_v3_vs_v4.png for top 3 tight-zoom / representative sections
    if sharpness_audit["sections"]:
        ranked = sorted(
            sharpness_audit["sections"],
            key=lambda e: (-(e.get("zoom_factor") or 1.0), e["section_index"]),
        )
        chosen = []
        # Include sec_03 and sec_06 when present (important tight-text targets on 02_ax_imperative), plus highest zoom
        by_idx = {e["section_index"]: e for e in sharpness_audit["sections"]}
        for priority_idx in (3, 6):
            if priority_idx in by_idx and by_idx[priority_idx] not in chosen:
                chosen.append(by_idx[priority_idx])
        for e in ranked:
            if e not in chosen:
                chosen.append(e)
            if len(chosen) >= 3:
                break
        chosen.sort(key=lambda e: e["section_index"])

        compare_rows = []
        for e in chosen:
            patch_rect = find_densest_native_patch(draw_end_frames[e["section_index"]], vid_w, vid_h, e["bbox_1080"], 940, 420)
            v3_patch_xy = (patch_rect[0], patch_rect[1])
            sec_k = sec_by_order.get(e["section_index"], {})
            v3_sec_k = v3_sec_by_order.get(e["section_index"], sec_k)
            if e.get("v3_frame") and sec_k.get("crop_px") and v3_sec_k.get("crop_px"):
                # Map v4 patch center from 1080p -> normalized canvas -> v3 1080p so BOTH sides show the exact same region
                cx4, cy4, cw4, ch4 = sec_k["crop_px"]
                cx3, cy3, cw3, ch3 = v3_sec_k["crop_px"]
                w4 = float(zoom_audit["canvas_width"])
                h4 = float(zoom_audit["canvas_height"])
                w3 = float(v3_sec_k.get("_canvas_w") or w4)
                h3 = float(v3_sec_k.get("_canvas_h") or h4)
                px4_mid = patch_rect[0] + patch_rect[2] * 0.5
                py4_mid = patch_rect[1] + patch_rect[3] * 0.5
                nx = (cx4 + px4_mid * cw4 / vid_w) / w4
                ny = (cy4 + py4_mid * ch4 / vid_h) / h4
                vx_mid = (nx * w3 - cx3) * vid_w / cw3
                vy_mid = (ny * h3 - cy3) * vid_h / ch3
                vx0 = max(0, min(vid_w - patch_rect[2], int(round(vx_mid - patch_rect[2] * 0.5))))
                vy0 = max(0, min(vid_h - patch_rect[3], int(round(vy_mid - patch_rect[3] * 0.5))))
                v3_patch_xy = (vx0, vy0)
            compare_rows.append({
                "id": e["section_id"],
                "v4_frame": draw_end_frames[e["section_index"]],
                "v3_frame": e.get("v3_frame"),
                "patch_rect": patch_rect,
                "v3_patch_xy": v3_patch_xy,
                "v4_lap_var": e["v4"]["lap_var"],
                "v4_sobel_mean": e["v4"]["sobel_mean"],
                "v3_lap_var": e["v3"]["lap_var"] if e.get("v3") else "NA",
                "v3_sobel_mean": e["v3"]["sobel_mean"] if e.get("v3") else "NA",
            })
        compare_png = os.path.join(report_dir, "sharpness_compare_v3_vs_v4.png")
        build_sharpness_compare_png(compare_rows, vid_w, vid_h, compare_png)
        sharpness_audit["compare_image"] = os.path.abspath(compare_png)

    # Check external jitter_audit flags too
    ext_ja = jitter_check.get("external_jitter_audit")
    ext_ja_flags = []
    if isinstance(ext_ja, dict):
        if isinstance(ext_ja.get("max_seam_shift_mag_px"), (int, float)) and ext_ja["max_seam_shift_mag_px"] > 0.0:
            ext_ja_flags.append(f"max_seam_shift_mag_px={ext_ja['max_seam_shift_mag_px']}")
        if isinstance(ext_ja.get("max_neighbor_static_drift_mae"), (int, float)) and ext_ja["max_neighbor_static_drift_mae"] > 4.0:
            ext_ja_flags.append(f"max_neighbor_static_drift_mae={ext_ja['max_neighbor_static_drift_mae']}")
        for sec_item in ext_ja.get("sections", []):
            sid = sec_item.get("section_id") or sec_item.get("id") or f"sec_{sec_item.get('order', '?')}"
            for k_sh in (
                "zoom_in_u1_vs_crop_prev_shift_px",
                "zoom_in_end_vs_sub0_shift_px",
                "stageA_end_vs_stageB_start_shift_px",
                "subN_vs_zoom_out_start_shift_px",
                "zoom_out_u1_vs_crop_curr_shift_px",
            ):
                val = sec_item.get(k_sh)
                if isinstance(val, (list, tuple)) and list(val) != [0, 0]:
                    ext_ja_flags.append(f"{sid}:{k_sh}={val}")
            nd = sec_item.get("neighbor_static_drift_mae")
            if isinstance(nd, (int, float)) and nd > 4.0:
                ext_ja_flags.append(f"{sid}:neighbor_static_drift_mae={nd}")
    jitter_check["external_jitter_flags"] = ext_ja_flags

    bw_align = jitter_check.get("bw_4k_alignment")
    bw_align_fail = (bw_align is not None and not bw_align.get("pass", False))

    hard_fails_programmatic = {
        "WEAK_OR_MISSING_ZOOM": bool(zoom_audit["weak_zoom_sections"] or zoom_audit["clipped_sections"]),
        "SEAM_BRIGHTNESS_OR_TONE_SHIFT": bool(seam_audit["tone_shift_flags"]),
        "HAND_NOT_EXITED_AT_SEAM": any(
            (sr.get("zoom_out_start", {}).get("draw_last_vs_cropped_state_ssim") or 1.0) < 0.90
            for sr in seam_audit["sections"]
        ),
        "FUTURE_SECTION_LEAK_AT_T0": bool(
            first_vs_blank["ssim_all"] < 0.96 if first_vs_blank is not None else first_metrics["ssim_all"] > 0.85
        ),
        "BLURRY_ZOOMED_TEXT": bool(sharpness_audit["blurry_text_sections"]),
        "SEAM_OR_NEIGHBOR_JITTER": bool(
            jitter_check["seam_jitter_flags"]
            or jitter_check["neighbor_jitter_flags"]
            or ext_ja_flags
            or bw_align_fail
        ),
    }

    metrics = {
        "slug": slug,
        "video": os.path.abspath(video),
        "reference": os.path.abspath(ref_img),
        "sections_plan": os.path.abspath(sections_plan_path),
        "blank_image": os.path.abspath(blank_img) if blank_img else None,
        "section_count": len(zoom_audit["sections"]),
        "video_info": {
            "width": vid_w,
            "height": vid_h,
            "sar": sar,
            "aspect_ratio": round(vid_w / vid_h, 4),
            "duration_sec": round(duration, 3),
            "fps": round(fps, 3),
            "r_frame_rate": r_fps_raw,
            "avg_frame_rate": avg_fps_raw,
            "is_cfr": is_cfr,
            "nb_frames": int(nb_frames) if nb_frames else None,
            "video_codec": v_stream.get("codec_name"),
            "size_bytes": size_bytes,
            "has_audio": a_stream is not None,
            "audio_codec": a_stream.get("codec_name") if a_stream else None,
            "audio_sample_rate": int(a_stream.get("sample_rate")) if a_stream and a_stream.get("sample_rate") else None,
            "audio_channels": int(a_stream.get("channels")) if a_stream and a_stream.get("channels") else None,
        },
        "reference_info": {
            "width": ref_w,
            "height": ref_h,
            "aspect_ratio": round(ref_w / ref_h, 4),
        },
        "first_vs_ref_ssim": first_metrics["ssim_all"],
        "first_vs_ref_ssim_y": first_metrics["ssim_y"],
        "first_vs_ref_psnr": first_metrics["psnr_avg"],
        "first_vs_blank_ssim": first_vs_blank["ssim_all"] if first_vs_blank else None,
        "pre_drawn_red_flag": hard_fails_programmatic["FUTURE_SECTION_LEAK_AT_T0"],
        "last_vs_ref_ssim": last_metrics["ssim_all"],
        "last_vs_ref_ssim_y": last_metrics["ssim_y"],
        "last_vs_ref_psnr": last_metrics["psnr_avg"],
        "last_vs_upscaled_4k_ssim": last_vs_upscaled["ssim_all"] if last_vs_upscaled else None,
        "last_vs_upscaled_4k_ssim_y": last_vs_upscaled["ssim_y"] if last_vs_upscaled else None,
        "last_vs_upscaled_4k_psnr": last_vs_upscaled["psnr_avg"] if last_vs_upscaled else None,
        "zoom_audit": zoom_audit,
        "seam_audit": seam_audit,
        "sharpness_audit": sharpness_audit,
        "jitter_audit": jitter_check,
        "hard_fails_programmatic": hard_fails_programmatic,
        "ssim_progression": progression,
    }

    with open(os.path.join(report_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        f"Phase-4 Audit | Slug: {slug}",
        f"Video: {metrics['video']}",
        f"Reference: {metrics['reference']} ({ref_w}x{ref_h})",
        f"Sections Plan: {metrics['sections_plan']} ({metrics['section_count']} sections)",
        (
            f"Stream: {vid_w}x{vid_h}, SAR={sar}, {metrics['video_info']['duration_sec']}s, "
            f"{metrics['video_info']['fps']} fps (r={r_fps_raw}, avg={avg_fps_raw}, CFR={is_cfr}), "
            f"codec={metrics['video_info']['video_codec']}, size={size_bytes} bytes"
        ),
        (
            f"Audio: {'yes' if metrics['video_info']['has_audio'] else 'NO'} "
            f"(codec={metrics['video_info']['audio_codec']}, "
            f"sr={metrics['video_info']['audio_sample_rate']}, "
            f"ch={metrics['video_info']['audio_channels']})"
        ),
        f"first_vs_ref_ssim: {metrics['first_vs_ref_ssim']} (Y={metrics['first_vs_ref_ssim_y']}, PSNR={metrics['first_vs_ref_psnr']})"
        + (f" | first_vs_blank_ssim: {metrics['first_vs_blank_ssim']}" if metrics["first_vs_blank_ssim"] is not None else "")
        + (" [RED FLAG]" if metrics["pre_drawn_red_flag"] else ""),
        f"last_vs_ref_ssim:  {metrics['last_vs_ref_ssim']} (Y={metrics['last_vs_ref_ssim_y']}, PSNR={metrics['last_vs_ref_psnr']})"
        + (
            f" | last_vs_upscaled_4k_ssim: {metrics['last_vs_upscaled_4k_ssim']} "
            f"(Y={metrics['last_vs_upscaled_4k_ssim_y']}, PSNR={metrics['last_vs_upscaled_4k_psnr']})"
            if metrics.get("last_vs_upscaled_4k_ssim") is not None
            else ""
        ),
        f"Zoom audit: weak_zoom={zoom_audit['weak_zoom_sections'] or 'NONE'}, clipped_ink={zoom_audit['clipped_sections'] or 'NONE'}",
    ]
    for s in zoom_audit["sections"]:
        lines.append(
            f"  [{s['id']}] zoom={s['zoom_factor']}x (min={s['min_required_zoom']}x, cw/W={s['cw_frac']}) "
            f"margins={s['crop_margins_px']} weak={s['weak_zoom_flag']} clipped={s['clipped_ink_flag']}"
        )
    lines.append(
        f"Seam audit (ref_paper={ref_paper_tone['rgb']} L={ref_paper_tone['luma']}): "
        f"tone_shift_flags={seam_audit['tone_shift_flags'] or 'NONE'}, "
        f"hand_seam_flags={seam_audit['hand_seam_flags'] or 'NONE'}"
    )
    lines.append(
        f"Sharpness audit (v3={sharpness_audit['mean_v3_lap_var']}, v4={sharpness_audit['mean_v4_lap_var']}, "
        f"ratio={sharpness_audit['mean_lap_var_ratio']}): "
        f"blurry_flags={sharpness_audit['blurry_text_sections'] or 'NONE'}"
    )
    for se in sharpness_audit["sections"]:
        v3_lv = se["v3"]["lap_var"] if se.get("v3") else "NA"
        lines.append(
            f"  [{se['section_id']}] v4_lap_var={se['v4']['lap_var']} (sobel_mean={se['v4']['sobel_mean']}, p99={se['v4']['lap_p99']}) | "
            f"v3_lap_var={v3_lv} | ratio={se['lap_var_ratio']}"
        )
    lines.append(
        f"Jitter audit: seam_flags={jitter_check['seam_jitter_flags'] or 'NONE'}, "
        f"neighbor_flags={jitter_check['neighbor_jitter_flags'] or 'NONE'}, "
        f"ext_flags={ext_ja_flags or 'NONE'}"
    )
    if bw_align:
        lines.append(
            f"4K B&W alignment: size={bw_align.get('bw_size')} vs {bw_align.get('upscaled_size')}, "
            f"best_shift={bw_align.get('best_shift')}, ink_MAE={bw_align.get('ink_mae')}, pass={bw_align.get('pass')}"
        )
    lines.append(f"Programmatic Hard Fails: {hard_fails_programmatic}")

    with open(os.path.join(report_dir, "metrics.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
