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

"""Generate pixel-locked 0.00px-drift B&W 4K line-art masters from 4K color + blank canvases.

Uses pure Python stdlib + ffmpeg/ffprobe (no PIL/cv2/numpy).
Preserves every black/navy stroke at exact (x, y) coordinates, keeps thin un-outlined
cool-slate text/arrows (e.g. '(AX)', 'PROPENSITY', 'EFFICACY', 'Vendor Lock-In'),
strips colored marker fills & flat mid-gray fills, and rescues white digits enclosed
inside dark shapes (e.g. rules 1..6 in 02_ax_imperative) as crisp dark ink.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path


def probe_image(path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(path)]
    )
    info = json.loads(out)
    stream = next(s for s in info["streams"] if s.get("codec_type") == "video")
    return int(stream["width"]), int(stream["height"])


def sample_median_paper_rgb(blank_path: Path, w: int = 320, h: int = 180) -> tuple[int, int, int]:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(blank_path),
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    rs = sorted(raw[i] for i in range(0, len(raw), 3))
    gs = sorted(raw[i + 1] for i in range(0, len(raw), 3))
    bs = sorted(raw[i + 2] for i in range(0, len(raw), 3))
    mid = len(rs) // 2
    return rs[mid], gs[mid], bs[mid]


def write_classification_cube(cube_path: Path, pr: int, pg: int, pb: int, size: int = 33) -> None:
    """Write a 3D .cube LUT encoding 3 binary masks into (R, G, B) for C-speed ffmpeg filtering.

    With interp=nearest:
      R = 255 if true_black_ink (lum < 72 and color_dev <= 32) else 0
      G = 255 if gray_or_ink_cand (lum < 185 and color_dev <= 30) else 0
      B = 255 if cool_blue_stroke (lum < 175 and b >= r + 12) else 0
    """
    p_lum = max(1.0, 0.299 * pr + 0.587 * pg + 0.114 * pb)
    lines = [
        f"TITLE \"PixelLockedBW_Masks\"",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    denom = size - 1
    # .cube order: B outer, G middle, R inner
    for bi in range(size):
        b = round(bi * 255.0 / denom)
        for gi in range(size):
            g = round(gi * 255.0 / denom)
            for ri in range(size):
                r = round(ri * 255.0 / denom)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                t = lum / p_lum
                nr, ng, nb = t * pr, t * pg, t * pb
                color_dev = max(abs(r - nr), abs(g - ng), abs(b - nb))

                is_navy = (lum < 50.0 and color_dev <= 52.0 and r <= g + 4 and b >= r)
                is_true_black = 1 if (is_navy or (lum < 74.0 and color_dev <= 30.0)) else 0
                is_gray_cand = 1 if (is_navy or (lum < 186.0 and color_dev <= 28.0)) else 0
                is_cool = 1 if (
                    lum < 178.0
                    and (b - r) >= 6
                    and (b - r) <= 84
                    and (g - r) <= 52
                    and g >= r - 4
                    and color_dev <= 80.0
                ) else 0
                lines.append(f"{is_true_black}.0 {is_gray_cand}.0 {is_cool}.0")
    cube_path.write_text("\n".join(lines) + "\n")


def write_rescue_cube(cube_path: Path, pr: int, pg: int, pb: int, size: int = 33) -> None:
    """Write a 3D .cube LUT encoding masks for enclosed white-digit rescue and neutral-ink lum.

      R = 255 if dark_color_fill (lum < 128 and color_dev > 26) else 0
      G = 255 if light_paper_or_white (lum > 165 and color_dev < 34) else 0
      B = 255 if true_black_barrier (lum < 95 and color_dev <= 34) else 0
    """
    p_lum = max(1.0, 0.299 * pr + 0.587 * pg + 0.114 * pb)
    lines = [
        f"TITLE \"PixelLockedBW_Rescue\"",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    denom = size - 1
    for bi in range(size):
        b = round(bi * 255.0 / denom)
        for gi in range(size):
            g = round(gi * 255.0 / denom)
            for ri in range(size):
                r = round(ri * 255.0 / denom)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                t = lum / p_lum
                nr, ng, nb = t * pr, t * pg, t * pb
                color_dev = max(abs(r - nr), abs(g - ng), abs(b - nb))

                is_dark_color = 1 if (46.0 <= lum < 120.0 and (b - r) >= 28 and color_dev > 26.0) else 0
                is_light = 1 if (lum > 165.0 and color_dev < 34.0) else 0
                is_barrier = 1 if (lum < 95.0 and color_dev <= 42.0) else 0
                lines.append(f"{is_dark_color}.0 {is_light}.0 {is_barrier}.0")
    cube_path.write_text("\n".join(lines) + "\n")


def compute_enclosed_masks(
    rescue_rgb_small: bytes,
    sw: int,
    sh: int,
) -> tuple[bytearray, bytearray]:
    """At 1/4 resolution (e.g. 960x540), find:
    1) white_digits_mask: light pixels enclosed within <=10px in N/S/E/W by dark_color_fill
    2) enclosed_by_black_mask: pixels NOT reachable from image border without crossing true_black_barrier
    """
    n_px = sw * sh
    dark_color = bytearray(n_px)
    light = bytearray(n_px)
    barrier = bytearray(n_px)
    for i in range(n_px):
        p = i * 3
        if rescue_rgb_small[p] > 127:
            dark_color[i] = 1
        if rescue_rgb_small[p + 1] > 127:
            light[i] = 1
        if rescue_rgb_small[p + 2] > 127:
            barrier[i] = 1

    # 1. Enclosed white digits inside dark colored shapes (e.g. rules 1..6)
    # Require BOTH enclosure in all 4 directions AND high local dark_color density (>= 120 px
    # in 21x21 window at 1/4 res) so tiny white loops inside letters ('P','O','A') never trigger.
    max_r = 10
    white_digits = bytearray(n_px)
    # Precompute 2D prefix sum of dark_color for O(1) 21x21 density queries
    ps = [0] * ((sw + 1) * (sh + 1))
    stride = sw + 1
    for y in range(sh):
        row_sum = 0
        src_row = y * sw
        dst_row = (y + 1) * stride
        prev_row = y * stride
        for x in range(sw):
            row_sum += dark_color[src_row + x]
            ps[dst_row + x + 1] = ps[prev_row + x + 1] + row_sum

    for y in range(max_r, sh - max_r):
        row = y * sw
        y0 = y - 10
        y1 = y + 11
        for x in range(max_r, sw - max_r):
            idx = row + x
            if not light[idx]:
                continue
            x0 = x - 10
            x1 = x + 11
            dc_cnt = ps[y1 * stride + x1] - ps[y0 * stride + x1] - ps[y1 * stride + x0] + ps[y0 * stride + x0]
            if dc_cnt < 175:
                continue
            # Scan left, right, up, down for dark_color within max_r
            found = False
            for dx in range(1, max_r + 1):
                if dark_color[idx - dx]:
                    found = True
                    break
            if not found:
                continue
            found = False
            for dx in range(1, max_r + 1):
                if dark_color[idx + dx]:
                    found = True
                    break
            if not found:
                continue
            found = False
            for dy in range(1, max_r + 1):
                if dark_color[idx - dy * sw]:
                    found = True
                    break
            if not found:
                continue
            found = False
            for dy in range(1, max_r + 1):
                if dark_color[idx + dy * sw]:
                    found = True
                    break
            if not found:
                continue
            white_digits[idx] = 255

    # 2. Dilate barrier by 1px (3x3) so anti-aliased thin outlines are 100% watertight at 1/4 res,
    # then flood-fill from border to identify interior of closed black shapes.
    barrier_dil = bytearray(n_px)
    for y in range(sh):
        row = y * sw
        y0 = max(0, y - 1)
        y1 = min(sh - 1, y + 1)
        for x in range(sw):
            if barrier[row + x]:
                barrier_dil[row + x] = 1
                continue
            x0 = max(0, x - 1)
            x1 = min(sw - 1, x + 1)
            hit = False
            for yy in range(y0, y1 + 1):
                r_off = yy * sw
                for xx in range(x0, x1 + 1):
                    if barrier[r_off + xx]:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                barrier_dil[row + x] = 1

    visited = bytearray(n_px)
    q = deque()
    for x in range(sw):
        if not barrier_dil[x]:
            visited[x] = 1
            q.append(x)
        b_idx = (sh - 1) * sw + x
        if not barrier_dil[b_idx]:
            visited[b_idx] = 1
            q.append(b_idx)
    for y in range(1, sh - 1):
        l_idx = y * sw
        if not barrier_dil[l_idx]:
            visited[l_idx] = 1
            q.append(l_idx)
        r_idx = y * sw + (sw - 1)
        if not barrier_dil[r_idx]:
            visited[r_idx] = 1
            q.append(r_idx)

    while q:
        cur = q.popleft()
        cx = cur % sw
        cy = cur // sw
        if cx > 0:
            ni = cur - 1
            if not visited[ni] and not barrier_dil[ni]:
                visited[ni] = 1
                q.append(ni)
        if cx + 1 < sw:
            ni = cur + 1
            if not visited[ni] and not barrier_dil[ni]:
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = cur - sw
            if not visited[ni] and not barrier_dil[ni]:
                visited[ni] = 1
                q.append(ni)
        if cy + 1 < sh:
            ni = cur + sw
            if not visited[ni] and not barrier_dil[ni]:
                visited[ni] = 1
                q.append(ni)

    enclosed_black = bytearray(n_px)
    for i in range(n_px):
        if not visited[i] and not barrier[i]:
            enclosed_black[i] = 255

    return white_digits, enclosed_black


def generate_bw_4k(target_path: Path, blank_path: Path, out_path: Path) -> dict:
    w, h = probe_image(target_path)
    bw, bh = probe_image(blank_path)
    if (bw, bh) != (w, h):
        raise ValueError(f"Dimension mismatch: target {(w, h)} vs blank {(bw, bh)}")

    pr, pg, pb = sample_median_paper_rgb(blank_path)
    sw, sh = w // 4, h // 4

    with tempfile.TemporaryDirectory(prefix="px_bw_") as tmp_dir:
        tmp = Path(tmp_dir)
        mask_cube = tmp / "masks.cube"
        rescue_cube = tmp / "rescue.cube"
        write_classification_cube(mask_cube, pr, pg, pb, size=49)
        write_rescue_cube(rescue_cube, pr, pg, pb, size=49)

        # Compute rescue & enclosed interior masks at 1/4 res
        rescue_raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(target_path),
            "-vf", f"lut3d=file={rescue_cube}:interp=nearest,scale={sw}:{sh}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        white_digits_small, enclosed_small = compute_enclosed_masks(rescue_raw, sw, sh)

        white_digits_pgm = tmp / "white_digits.pgm"
        enclosed_pgm = tmp / "enclosed.pgm"
        white_digits_pgm.write_bytes(f"P5\n{sw} {sh}\n255\n".encode("ascii") + bytes(white_digits_small))
        enclosed_pgm.write_bytes(f"P5\n{sw} {sh}\n255\n".encode("ascii") + bytes(enclosed_small))

        # Full-resolution C-speed FFmpeg filtergraph:
        # Inputs:
        #   0: target_path
        #   1: blank_path
        #   2: white_digits.pgm
        #   3: enclosed.pgm
        #
        # Mask logic:
        #   tb = true_black (R), gc = gray_cand (G), cs = cool_stroke (B)
        #   kept_black = min(gc, dilate2(tb))
        #   wide_cool = dilate10(erode6(cs))
        #   dig_zone = dilate(white_digits) around rescued white digits (strips 1..6 circle fill!)
        #   kept_cool = cs * (1 - max(wide_cool, dig_zone))
        #   ink_mask = max(kept_black, kept_cool)
        #   rescued_digits = scale_bilinear(white_digits.pgm) (thresholded >= 90 -> dark ink)
        erode_chain = ",".join(["erosion"] * 15)
        dilate_wide = ",".join(["dilation"] * 18)
        dilate_dig = ",".join(["dilation"] * 12)

        # Paper tint weights: r_w = pr/p_lum, g_w = pg/p_lum, b_w = pb/p_lum
        p_lum = max(1.0, 0.299 * pr + 0.587 * pg + 0.114 * pb)
        rw, gw, bw_ratio = pr / p_lum, pg / p_lum, pb / p_lum

        # Neutral-gray target: convert RGB -> luma gray, then tint softly to paper white point
        filter_complex = (
            f"[0:v]format=gbrp,split=2[t_src][t_mask];"
            f"[t_mask]lut3d=file={mask_cube}:interp=nearest,format=gbrp,extractplanes=r+g+b[tb][gc][cs];"
            f"[tb]dilation,dilation[near_tb];"
            f"[gc][near_tb]blend=all_expr='min(A,B)'[kept_black];"
            f"[cs]split=2[cs_orig][cs_morph];"
            f"[cs_morph]{erode_chain},{dilate_wide}[wide_cool];"
            f"[2:v]format=gray,scale={w}:{h}:flags=bilinear,lut=y='if(gt(val,90),255,0)',split=2[dig4k][dig4k_z];"
            f"[dig4k_z]{dilate_dig}[dig_zone];"
            f"[wide_cool][dig_zone]blend=all_expr='max(A,B)'[strip_cool];"
            f"[cs_orig][strip_cool]blend=all_expr='if(gt(A,128)*lt(B,128),255,0)'[kept_cool];"
            f"[kept_black][kept_cool]blend=all_expr='max(A,B)'[ink_mask_raw];"
            f"[ink_mask_raw][dig4k]blend=all_expr='max(A,B)'[final_mask_gray];"
            f"[kept_cool]format=gbrp[kept_cool_rgb];"
            f"[dig4k]format=gbrp[dig4k_rgb];"
            f"[final_mask_gray]format=gbrp[final_mask];"
            # Prepare ink RGB layer: neutral grayscale of target, darkened on kept_cool so blue text becomes crisp black ink,
            # and solid dark ink (24,24,28) on rescued white digits
            f"[t_src]format=gray,format=gbrp,"
            f"colorchannelmixer=rr={rw:.4f}:gg={gw:.4f}:bb={bw_ratio:.4f},split=2[t_n1][t_n2];"
            f"[t_n1]lutrgb=r='val*0.55':g='val*0.55':b='val*0.55'[t_darker];"
            f"[t_n2][t_darker][kept_cool_rgb]maskedmerge[t_ink_1];"
            f"color=c=0x18181c:s={w}x{h}:r=1,format=gbrp[dig_ink];"
            f"[t_ink_1][dig_ink][dig4k_rgb]maskedmerge[final_ink];"
            f"[1:v]format=gbrp[blank_gbrp];"
            f"[blank_gbrp][final_ink][final_mask]maskedmerge,format=yuvj420p[out]"
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(target_path),
            "-i", str(blank_path),
            "-i", str(white_digits_pgm),
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-frames:v", "1", "-q:v", "2",
            str(out_path),
        ], check=True)

    return {
        "target": str(target_path),
        "blank": str(blank_path),
        "bw": str(out_path),
        "width": w,
        "height": h,
        "paper_rgb": [pr, pg, pb],
    }


def verify_bw_alignment(
    target_path: Path,
    bw_path: Path,
    plan_path: Path | None = None,
    max_shift: int = 8,
) -> dict:
    """Measure best_shift and ink_MAE between bw_path and target_path across whole canvas and per-section crops."""
    w, h = probe_image(target_path)
    bw_w, bw_h = probe_image(bw_path)
    if (bw_w, bw_h) != (w, h):
        raise ValueError(f"bw size {(bw_w, bw_h)} != target {(w, h)}")

    # Decode both at half-4K resolution matching input orientation (2px at 4K = 1px at verify scale)
    if h > w:
        vh = 1920
        vw = max(2, int(round(1920.0 * w / float(h))) & ~1)
        if abs((w / float(h)) - (9.0 / 16.0)) < 0.02:
            vw, vh = 1080, 1920
    else:
        vw = 1920
        vh = max(2, int(round(1920.0 * h / float(w))) & ~1)
        if abs((w / float(h)) - (16.0 / 9.0)) < 0.02:
            vw, vh = 1920, 1080
    t_rgb = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(target_path),
        "-vf", f"scale={vw}:{vh}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    b_gray = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(bw_path),
        "-vf", f"scale={vw}:{vh}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])

    # Extract true dark ink pixels from target (lum < 85 & low chroma)
    t_gray = bytearray(vw * vh)
    t_ink = bytearray(vw * vh)
    for i in range(vw * vh):
        p = i * 3
        r, g, b = t_rgb[p], t_rgb[p + 1], t_rgb[p + 2]
        lum = (77 * r + 150 * g + 29 * b) >> 8
        t_gray[i] = lum
        if lum < 85 and (max(r, g, b) - min(r, g, b)) <= 35:
            t_ink[i] = 1

    def check_box(label: str, bx0: int, by0: int, bx1: int, by1: int) -> dict:
        # Collect dark ink points inside safe margin
        pts = []
        x_lo = max(max_shift, bx0)
        x_hi = min(vw - max_shift, bx1)
        y_lo = max(max_shift, by0)
        y_hi = min(vh - max_shift, by1)
        for y in range(y_lo, y_hi):
            row = y * vw
            for x in range(x_lo, x_hi):
                idx = row + x
                if t_ink[idx]:
                    pts.append((idx, t_gray[idx]))
        if not pts:
            return {"label": label, "ink_pixels": 0, "best_shift": [0, 0], "ink_MAE": 0.0, "pass": True}

        best_mae = 1e9
        best_dx, best_dy = 0, 0
        mae_00 = 0.0
        n_pts = len(pts)
        # Sample stride if huge
        sample = pts if n_pts <= 40000 else pts[::2]
        ns = len(sample)
        for dy in range(-max_shift, max_shift + 1):
            off_y = dy * vw
            for dx in range(-max_shift, max_shift + 1):
                off = off_y + dx
                total_err = 0
                for idx, tv in sample:
                    diff = b_gray[idx + off] - tv
                    total_err += diff if diff >= 0 else -diff
                mae = total_err / ns
                if dx == 0 and dy == 0:
                    mae_00 = mae
                if mae < best_mae:
                    best_mae = mae
                    best_dx, best_dy = dx, dy

        passed = (best_dx == 0 and best_dy == 0 and mae_00 <= 12.0)
        return {
            "label": label,
            "ink_pixels": n_pts,
            "best_shift": [best_dx, best_dy],
            "ink_MAE": round(mae_00, 3),
            "best_MAE": round(best_mae, 3),
            "pass": passed,
        }

    results = [check_box("full_canvas", 0, 0, vw, vh)]
    if plan_path and plan_path.exists():
        plan = json.loads(plan_path.read_text())
        pw = int(plan.get("width") or w)
        ph = int(plan.get("height") or h)
        for sec in plan.get("sections", []):
            cx, cy, cw, ch = sec["crop_px"]
            x0 = int(round(cx * vw / pw))
            y0 = int(round(cy * vh / ph))
            x1 = int(round((cx + cw) * vw / pw))
            y1 = int(round((cy + ch) * vh / ph))
            results.append(check_box(sec["id"], x0, y0, x1, y1))

    all_pass = all(r["pass"] for r in results)
    return {"all_pass": all_pass, "checks": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate pixel-locked 0px-drift B&W 4K masters.")
    parser.add_argument("--target", type=Path, required=True, help="4K target sketchnote image")
    parser.add_argument("--blank", type=Path, required=True, help="4K blank paper canvas image")
    parser.add_argument("--out", type=Path, required=True, help="Output 4K B&W image")
    parser.add_argument("--plan", type=Path, default=None, help="Optional sections_plan.json for per-section verification")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing --out against --target")
    parser.add_argument("--json-out", type=Path, default=None, help="Write verification JSON report")
    args = parser.parse_args()

    if not args.verify_only:
        info = generate_bw_4k(args.target, args.blank, args.out)
        print(f"Generated pixel-locked B&W: {info['bw']} ({info['width']}x{info['height']}, paper={info['paper_rgb']})")

    report = verify_bw_alignment(args.target, args.out, plan_path=args.plan)
    for chk in report["checks"]:
        status = "PASS" if chk["pass"] else "FAIL"
        print(
            f"  [{status}] {chk['label']:28s} | best_shift={tuple(chk['best_shift'])} | "
            f"ink_MAE={chk['ink_MAE']:.3f} | ink_px={chk['ink_pixels']}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
