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

"""Helper commands for make_blank_canvas.sh: margin RGB probing and raw RGB frame generation."""

import argparse
import json
import subprocess
import sys


def _even_target_dims(w: int, h: int, aspect_w: int, aspect_h: int) -> tuple[int, int]:
    """Compute even target dimensions preserving native resolution without scaling."""
    target_ar = aspect_w / float(aspect_h)
    if w / h < target_ar:
        target_h = h if h % 2 == 0 else h + 1
        target_w = int(round(target_h * target_ar))
        if target_w % 2 == 1:
            target_w += 1
    else:
        target_w = w if w % 2 == 0 else w + 1
        target_h = int(round(target_w / target_ar))
        if target_h % 2 == 1:
            target_h += 1
    return target_w, target_h


def probe_image(path, aspect="16:9"):
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", path]
        )
    )
    stream = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    w, h = int(stream["width"]), int(stream["height"])

    raw = subprocess.check_output(
        ["ffmpeg", "-v", "quiet", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )

    # Sample outer 14px margin (excluding outermost 1px) across all 4 borders.
    margin = min(14, max(2, min(w, h) // 20))
    lums = []
    pixels = []
    for y in range(h):
        in_y_margin = (1 <= y < margin) or (h - margin <= y < h - 1)
        for x in range(w):
            in_x_margin = (1 <= x < margin) or (w - margin <= x < w - 1)
            if not (in_y_margin or in_x_margin):
                continue
            idx = (y * w + x) * 3
            r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            lums.append(lum)
            pixels.append((lum, r, g, b))

    # Keep upper-brightness margin pixels (above 75th percentile - 25, floor 180) to reject ink/drawings.
    sorted_lums = sorted(lums)
    p75 = sorted_lums[int(len(sorted_lums) * 0.75)]
    thresh = max(180.0, p75 - 25.0)
    clean = [(r, g, b) for lum, r, g, b in pixels if lum >= thresh]
    if not clean:
        clean = [(r, g, b) for _, r, g, b in pixels]

    n = len(clean)
    r_med = sorted(p[0] for p in clean)[n // 2]
    g_med = sorted(p[1] for p in clean)[n // 2]
    b_med = sorted(p[2] for p in clean)[n // 2]
    hex_rgb = f"{r_med:02x}{g_med:02x}{b_med:02x}"

    w_16x9, h_16x9 = _even_target_dims(w, h, 16, 9)
    w_1x1, h_1x1 = _even_target_dims(w, h, 1, 1)
    w_9x16, h_9x16 = _even_target_dims(w, h, 9, 16)
    if aspect == "9:16":
        target_w, target_h = w_9x16, h_9x16
    elif aspect == "1:1":
        target_w, target_h = w_1x1, h_1x1
    else:
        target_w, target_h = w_16x9, h_16x9

    return {
        "w": w,
        "h": h,
        "rgb": [r_med, g_med, b_med],
        "hex": hex_rgb,
        "target_w": target_w,
        "target_h": target_h,
        "target_w_16x9": w_16x9,
        "target_h_16x9": h_16x9,
        "target_w_1x1": w_1x1,
        "target_h_1x1": h_1x1,
        "target_w_9x16": w_9x16,
        "target_h_9x16": h_9x16,
        "clean_samples": n,
    }


def main():
    parser = argparse.ArgumentParser(description="Blank canvas helper utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe_p = subparsers.add_parser("probe", help="Probe image dimensions and clean-margin paper RGB.")
    probe_p.add_argument("input_img", help="Path to input sketchnote image")
    probe_p.add_argument("--aspect", choices=["16:9", "1:1", "9:16"], default="16:9", help="Target aspect ratio for padding")
    probe_p.add_argument("--json", action="store_true", help="Output full JSON metadata")

    raw_p = subparsers.add_parser("raw-rgb", help="Write raw rgb24 solid-color frame bytes to stdout.")
    raw_p.add_argument("width", type=int)
    raw_p.add_argument("height", type=int)
    raw_p.add_argument("r", type=int)
    raw_p.add_argument("g", type=int)
    raw_p.add_argument("b", type=int)

    args = parser.parse_args()

    if args.command == "probe":
        info = probe_image(args.input_img, aspect=args.aspect)
        if args.json:
            print(json.dumps(info))
        else:
            r, g, b = info["rgb"]
            print(f"{info['w']} {info['h']} {r} {g} {b} {info['hex']} {info['target_w']} {info['target_h']}")
    elif args.command == "raw-rgb":
        sys.stdout.buffer.write(bytes([args.r, args.g, args.b]) * (args.width * args.height))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
