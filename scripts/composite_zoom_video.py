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

"""Composite zoomed Omni sub-clips with sub-pixel smooth zoom transitions and seamless handoffs.

Uses only Python stdlib + ffmpeg/ffprobe (no PIL/cv2/numpy required).
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from generate_music import add_music_args, prepare_background_music, resolve_music_config


def run(cmd, capture=False):
    if capture:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8", errors="replace")
    subprocess.check_call(cmd)
    return ""


def probe_video(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", path
    ]).decode("utf-8")
    data = json.loads(out)
    vstream = next(s for s in data["streams"] if s.get("codec_type") == "video")
    astream = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    width = int(vstream["width"])
    height = int(vstream["height"])
    dur = float(vstream.get("duration") or data["format"].get("duration") or 0.0)
    r_fps = vstream.get("r_frame_rate", "24/1")
    num, den = (int(x) for x in r_fps.split("/"))
    fps = num / den if den else 24.0
    nb_frames = int(vstream.get("nb_frames") or round(dur * fps))
    return {
        "width": width,
        "height": height,
        "duration": dur,
        "fps": fps,
        "nb_frames": nb_frames,
        "has_audio": astream is not None,
    }


def extract_last_frame(video_path, out_png):
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-vf", "reverse",
        "-frames:v", "1",
        out_png,
    ])


def extract_first_frame(video_path, out_png):
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-frames:v", "1",
        out_png,
    ])


def detect_hand_exit(video_path, work_dir, ssim_thresh=0.985, tail_hold_frames=4, fps=24):
    """Detect when the hand exits and the final frame stabilizes via SSIM vs last frame."""
    info = probe_video(video_path)
    last_png = os.path.join(work_dir, "last_frame.png")
    log_path = os.path.join(work_dir, "ssim_tail.log")
    extract_last_frame(video_path, last_png)

    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-loop", "1", "-i", last_png,
        "-lavfi", f"[0:v][1:v]ssim=shortest=1:stats_file={log_path}",
        "-f", "null", "-",
    ])

    scores = []
    with open(log_path, "r") as f:
        for line in f:
            m = re.search(r"n:(\d+).*All:([0-9.]+)", line)
            if m:
                scores.append((int(m.group(1)), float(m.group(2))))

    total = len(scores)
    if total == 0:
        return {
            "total_frames": info["nb_frames"],
            "hand_exit_frame": info["nb_frames"],
            "trim_frames": info["nb_frames"],
            "trim_seconds": info["duration"],
            "hand_exited": False,
        }

    # Last frame index (1-based in ffmpeg ssim stats) where frame differs from final frame.
    last_active = 0
    for n, ssim_val in scores:
        if ssim_val < ssim_thresh:
            last_active = n

    hand_exited = last_active <= total - 3
    if hand_exited:
        trim_frames = min(total, max(int(fps * 1.5), last_active + tail_hold_frames))
    else:
        trim_frames = total

    return {
        "total_frames": total,
        "last_active_frame": last_active,
        "hand_exit_sec": round(last_active / fps, 3),
        "trim_frames": trim_frames,
        "trim_seconds": round(trim_frames / fps, 4),
        "orig_seconds": round(total / fps, 4),
        "hand_exited": hand_exited,
        "final_ssim_min_last3": round(min(s for _, s in scores[-3:]), 5) if len(scores) >= 3 else 1.0,
    }


def build_hold_segment(image_path, num_frames, out_w, out_h, fps, out_mkv):
    dur = num_frames / fps
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", image_path,
        "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex", (
            f"[0:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,"
            f"loop=loop={num_frames}:size=1:start=0,"
            f"trim=end_frame={num_frames},setpts=N/{fps}/TB,format=yuv420p[v];"
            f"[1:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a]"
        ),
        "-map", "[v]", "-map", "[a]",
        "-r", str(fps),
        "-c:v", "libx264", "-crf", "10", "-preset", "fast",
        "-c:a", "pcm_s16le",
        out_mkv,
    ])


def extract_frame_at_index(video_path, frame_idx, out_png):
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-vf", f"select=eq(n\\,{int(frame_idx)})",
        "-vframes", "1",
        out_png,
    ])


def resolve_effective_crop_px(state_img, crop_px, crop_ref_png, out_w, out_h, tmp_dir):
    """Match exact vs yuv420-even-snapped crop_px against crop_ref_png so u=1 lands with 0px drift."""
    cx, cy, cw, ch = [int(v) for v in crop_px]
    if ((cx | cy | cw | ch) & 1) == 0:
        return [cx, cy, cw, ch]

    info = probe_video(state_img)
    w, h = info["width"], info["height"]
    ecx = cx & ~1
    ecy = cy & ~1
    ecw = max(2, min(w - ecx, cw & ~1))
    ech = max(2, min(h - ecy, ch & ~1))

    exact_png = os.path.join(tmp_dir, "cmp_exact.png")
    even_png = os.path.join(tmp_dir, "cmp_even.png")
    run([
        "ffmpeg", "-y", "-v", "error", "-i", state_img,
        "-vf", f"format=gbrp,crop={cw}:{ch}:{cx}:{cy}:exact=1,scale={out_w}:{out_h}:flags=lanczos,setsar=1",
        "-frames:v", "1", exact_png,
    ])
    run([
        "ffmpeg", "-y", "-v", "error", "-i", state_img,
        "-vf", f"format=gbrp,crop={ecw}:{ech}:{ecx}:{ecy}:exact=1,scale={out_w}:{out_h}:flags=lanczos,setsar=1",
        "-frames:v", "1", even_png,
    ])
    s_exact = compute_image_ssim(exact_png, crop_ref_png, out_w, out_h).get("ssim_all") or 0.0
    s_even = compute_image_ssim(even_png, crop_ref_png, out_w, out_h).get("ssim_all") or 0.0
    if s_even > s_exact:
        return [ecx, ecy, ecw, ech]
    return [cx, cy, cw, ch]


def build_zoom_in_segment(
    state_img, canvas_w, canvas_h, crop_px, sub_first_png,
    num_frames, seam_frames, out_w, out_h, fps, out_mkv,
    crop_ref_png=None,
):
    """Zoom smoothly from full canvas [0,0,W,H] into crop_px and blend last seam_frames into sub_first_png."""
    cx, cy, cw, ch = crop_px

    # Ease across move_frames so the final seam_frames are locked at u=1.0 (crop_k) for ghost-free blending.
    move_frames = max(4, num_frames - seam_frames)
    dur = num_frames / fps
    blend_start = num_frames - seam_frames  # e.g. 20 - 5 = 15

    # Log-scale zoom via scale=eval=frame + fixed out_w x out_h crop in gbrp (round eliminates +1px ceil drift).
    u_expr = f"(0.5-0.5*cos(PI*min(1,(n+1)/{move_frames})))"
    if cw < canvas_w - 0.5:
        ws_expr = f"max({out_w},round({out_w}*pow({canvas_w / cw:.8f},{u_expr})))"
        fx = max(0.0, min(1.0, cx / max(1, canvas_w - cw)))
        x_expr = f"round({fx:.8f}*({ws_expr}-{out_w}))"
    else:
        ws_expr = f"{out_w}"
        x_expr = "0"

    if ch < canvas_h - 0.5:
        hs_expr = f"max({out_h},round({out_h}*pow({canvas_h / ch:.8f},{u_expr})))"
        fy = max(0.0, min(1.0, cy / max(1, canvas_h - ch)))
        y_expr = f"round({fy:.8f}*({hs_expr}-{out_h}))"
    else:
        hs_expr = f"{out_h}"
        y_expr = "0"

    alpha_expr = f"((N-{blend_start - 1})/{seam_frames + 1})"

    if crop_ref_png:
        zi_chain = (
            f"[0:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=gbrp,"
            f"scale=w='{ws_expr}':h='{hs_expr}':eval=frame:flags=lanczos,"
            f"crop=w={out_w}:h={out_h}:x='{x_expr}':y='{y_expr}':exact=1,"
            f"setsar=1,format=gbrp[zi_raw];"
            f"[2:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[zi_ref];"
            f"[zi_raw][zi_ref]blend=all_expr='if(gte(N,{move_frames - 1}),B,A)'[zi];"
        )
        ref_inputs = ["-framerate", str(fps), "-loop", "1", "-i", crop_ref_png]
        a_idx = 3
    else:
        zi_chain = (
            f"[0:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=gbrp,"
            f"scale=w='{ws_expr}':h='{hs_expr}':eval=frame:flags=lanczos,"
            f"crop=w={out_w}:h={out_h}:x='{x_expr}':y='{y_expr}':exact=1,"
            f"setsar=1,format=gbrp[zi];"
        )
        ref_inputs = []
        a_idx = 2

    filter_complex = (
        f"{zi_chain}"
        f"[1:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[sub0];"
        f"[zi][sub0]blend=all_expr='A*(1-{alpha_expr})+B*{alpha_expr}':enable='gte(n,{blend_start})',"
        f"trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=yuv420p[v];"
        f"[{a_idx}:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a]"
    )

    run([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(fps), "-loop", "1", "-i", state_img,
        "-framerate", str(fps), "-loop", "1", "-i", sub_first_png,
        *ref_inputs,
        "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "[a]",
        "-r", str(fps),
        "-c:v", "libx264", "-crf", "10", "-preset", "fast",
        "-c:a", "pcm_s16le",
        out_mkv,
    ])


def build_zoom_out_segment(
    state_img, canvas_w, canvas_h, crop_px, sub_last_png,
    num_frames, seam_frames, out_w, out_h, fps, out_mkv,
    crop_ref_png=None,
):
    """Blend sub_last_png into crop_k(state_img) over seam_frames as Zoom-Out smoothly returns to full canvas."""
    cx, cy, cw, ch = crop_px

    hold_start = seam_frames  # Lock at crop_k for all seam_frames so blend is 100% ghost-free
    move_frames = max(4, num_frames - hold_start)
    dur = num_frames / fps

    # u goes from 1 (at crop_k) -> 0 (at full canvas [0,0,W,H])
    u_expr = f"(1-(0.5-0.5*cos(PI*min(1,max(0,n-{hold_start - 1})/{move_frames}))))"
    if cw < canvas_w - 0.5:
        ws_expr = f"max({out_w},round({out_w}*pow({canvas_w / cw:.8f},{u_expr})))"
        fx = max(0.0, min(1.0, cx / max(1, canvas_w - cw)))
        x_expr = f"round({fx:.8f}*({ws_expr}-{out_w}))"
    else:
        ws_expr = f"{out_w}"
        x_expr = "0"

    if ch < canvas_h - 0.5:
        hs_expr = f"max({out_h},round({out_h}*pow({canvas_h / ch:.8f},{u_expr})))"
        fy = max(0.0, min(1.0, cy / max(1, canvas_h - ch)))
        y_expr = f"round({fy:.8f}*({hs_expr}-{out_h}))"
    else:
        hs_expr = f"{out_h}"
        y_expr = "0"

    # Blend weight of sub_last_png (B) decays from seam_frames/(seam_frames+1) down to 1/(seam_frames+1) over N=0..seam_frames-1
    beta_expr = f"(({seam_frames}-N)/{seam_frames + 1})"

    if crop_ref_png:
        zo_chain = (
            f"[0:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=gbrp,"
            f"scale=w='{ws_expr}':h='{hs_expr}':eval=frame:flags=lanczos,"
            f"crop=w={out_w}:h={out_h}:x='{x_expr}':y='{y_expr}':exact=1,"
            f"setsar=1,format=gbrp[zo_raw];"
            f"[2:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[zo_ref];"
            f"[zo_raw][zo_ref]blend=all_expr='if(lt(N,{hold_start}),B,A)'[zo];"
        )
        ref_inputs = ["-framerate", str(fps), "-loop", "1", "-i", crop_ref_png]
        a_idx = 3
    else:
        zo_chain = (
            f"[0:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=gbrp,"
            f"scale=w='{ws_expr}':h='{hs_expr}':eval=frame:flags=lanczos,"
            f"crop=w={out_w}:h={out_h}:x='{x_expr}':y='{y_expr}':exact=1,"
            f"setsar=1,format=gbrp[zo];"
        )
        ref_inputs = []
        a_idx = 2

    filter_complex = (
        f"{zo_chain}"
        f"[1:v]trim=end_frame={num_frames},setpts=PTS-STARTPTS,"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp[subN];"
        f"[zo][subN]blend=all_expr='A*(1-{beta_expr})+B*{beta_expr}':enable='lt(n,{seam_frames})',"
        f"trim=end_frame={num_frames},setpts=PTS-STARTPTS,format=yuv420p[v];"
        f"[{a_idx}:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a]"
    )

    run([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(fps), "-loop", "1", "-i", state_img,
        "-framerate", str(fps), "-loop", "1", "-i", sub_last_png,
        *ref_inputs,
        "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "[a]",
        "-r", str(fps),
        "-c:v", "libx264", "-crf", "10", "-preset", "fast",
        "-c:a", "pcm_s16le",
        out_mkv,
    ])


def _is_paper_pixel(r, g, b, chroma_limit=48):
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return lum >= 185.0 and (max(r, g, b) - min(r, g, b)) <= chroma_limit


def sample_canvas_paper_rgb(image_path):
    """Estimate clean paper RGB from outer margin of a canvas image."""
    info = probe_video(image_path)
    w, h = info["width"], info["height"]
    raw = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", image_path,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ])
    margin = min(16, max(2, min(w, h) // 20))
    samples = []
    for y in range(h):
        in_y = (1 <= y < margin) or (h - margin <= y < h - 1)
        for x in range(w):
            in_x = (1 <= x < margin) or (w - margin <= x < w - 1)
            if not (in_y or in_x):
                continue
            i = (y * w + x) * 3
            r, g, b = raw[i], raw[i + 1], raw[i + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if lum >= 180.0:
                samples.append((r, g, b))
    if not samples:
        return (255, 255, 255)
    rs = sorted(p[0] for p in samples)
    gs = sorted(p[1] for p in samples)
    bs = sorted(p[2] for p in samples)
    mid = len(samples) // 2
    return (rs[mid], gs[mid], bs[mid])


def sample_frame_paper_rgb(image_path, out_w=None, out_h=None, chroma_limit=48):
    """Estimate global p50 paper RGB across an entire frame/image."""
    vf = [f"scale={out_w}:{out_h}:flags=lanczos"] if (out_w and out_h) else []
    cmd = ["ffmpeg", "-v", "quiet", "-i", image_path]
    if vf:
        cmd.extend(["-vf", ",".join(vf)])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    raw = subprocess.check_output(cmd)
    if out_w and out_h:
        w, h = out_w, out_h
    else:
        info = probe_video(image_path)
        w, h = info["width"], info["height"]
    step = max(1, min(w, h) // 135)
    rs, gs, bs = [], [], []
    for y in range(0, h, step):
        row_off = y * w
        for x in range(0, w, step):
            i = (row_off + x) * 3
            r, g, b = raw[i], raw[i + 1], raw[i + 2]
            if _is_paper_pixel(r, g, b, chroma_limit=chroma_limit):
                rs.append(r)
                gs.append(g)
                bs.append(b)
    if not rs:
        return sample_canvas_paper_rgb(image_path)
    rs.sort()
    gs.sort()
    bs.sort()
    mid = len(rs) // 2
    return (rs[mid], gs[mid], bs[mid])


def extract_cropped_state(state_img, crop_px, out_w, out_h, out_png):
    """Crop a state image to crop_px and scale to out_w x out_h matching zoom-in/out framing."""
    cx, cy, cw, ch = crop_px
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", state_img,
        "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale={out_w}:{out_h}:flags=lanczos,setsar=1",
        "-frames:v", "1",
        out_png,
    ])


def compute_image_ssim(img_a, img_b, out_w, out_h):
    """Compute SSIM (All and Y) between two images scaled to out_w x out_h."""
    lavfi = (
        f"[0:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv444p[a];"
        f"[1:v]scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv444p[b];"
        f"[a][b]ssim"
    )
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", img_a, "-i", img_b, "-lavfi", lavfi, "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r"SSIM Y:([0-9.]+).*?All:([0-9.]+)", res.stderr)
    if not m:
        return {"ssim_y": None, "ssim_all": None}
    return {"ssim_y": round(float(m.group(1)), 5), "ssim_all": round(float(m.group(2)), 5)}


def _sample_paper_grid(img_path, out_w, out_h, fallback_rgb, grid_w=16, grid_h=9, chroma_limit=48):
    """Sample a 16x9 grid of p50 paper RGB values from an image."""
    raw = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", img_path,
        "-vf", f"scale={out_w}:{out_h}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ])
    cw = out_w / grid_w
    ch = out_h / grid_h
    grid = [[None for _ in range(grid_w)] for _ in range(grid_h)]
    valid_cells = []

    for gy in range(grid_h):
        y0 = int(gy * ch)
        y1 = min(out_h, int((gy + 1) * ch))
        for gx in range(grid_w):
            x0 = int(gx * cw)
            x1 = min(out_w, int((gx + 1) * cw))
            rs, gs, bs = [], [], []
            step = max(1, (x1 - x0) // 16)
            for y in range(y0, y1, step):
                row_off = y * out_w
                for x in range(x0, x1, step):
                    i = (row_off + x) * 3
                    r, g, b = raw[i], raw[i + 1], raw[i + 2]
                    if _is_paper_pixel(r, g, b, chroma_limit=chroma_limit):
                        rs.append(r)
                        gs.append(g)
                        bs.append(b)
            if len(rs) >= 6:
                rs.sort()
                gs.sort()
                bs.sort()
                p50 = len(rs) // 2
                cell = (max(185, rs[p50]), max(185, gs[p50]), max(185, bs[p50]))
                grid[gy][gx] = cell
                valid_cells.append(cell)

    if not valid_cells:
        return [[fallback_rgb for _ in range(grid_w)] for _ in range(grid_h)], False

    global_med = (
        sorted(c[0] for c in valid_cells)[len(valid_cells) // 2],
        sorted(c[1] for c in valid_cells)[len(valid_cells) // 2],
        sorted(c[2] for c in valid_cells)[len(valid_cells) // 2],
    )
    for gy in range(grid_h):
        for gx in range(grid_w):
            if grid[gy][gx] is None:
                grid[gy][gx] = global_med
    return grid, True


def _write_gain_ppm16(gain_grid, scale_m, ppm_path):
    """Write a 16-bit P6 PPM multiplier map normalized by scale_m so all values <= 65535."""
    grid_h = len(gain_grid)
    grid_w = len(gain_grid[0])
    raw_grid = bytearray()
    for gy in range(grid_h):
        for gx in range(grid_w):
            gr, gg, gb = gain_grid[gy][gx]
            v_r = max(1, min(65535, round((gr / scale_m) * 65535.0)))
            v_g = max(1, min(65535, round((gg / scale_m) * 65535.0)))
            v_b = max(1, min(65535, round((gb / scale_m) * 65535.0)))
            raw_grid.extend(struct.pack(">HHH", v_r, v_g, v_b))
    with open(ppm_path, "wb") as f:
        f.write(f"P6\n{grid_w} {grid_h}\n65535\n".encode("ascii"))
        f.write(raw_grid)


def build_paper_gain_ppm(sub_first_png, sub_last_png, out_w, out_h, target_rgb, ppm_path,
                         grid_w=16, grid_h=9, ref_first_png=None, ref_last_png=None, ppm_end_path=None):
    """Estimate 2D 16-bit multiplicative paper gain map(s) without 8-bit divide clipping.

    Returns dict {"scale_m": float, "ppm_start": str, "ppm_end": str | None} or None if no norm needed.
    """
    tgt_chroma = max(target_rgb) - min(target_rgb)
    chroma_limit = max(48, tgt_chroma + 22)

    src_first_grid, ok_a = _sample_paper_grid(sub_first_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    src_last_grid, ok_b = _sample_paper_grid(sub_last_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    if not ok_a and not ok_b:
        return None

    if ref_first_png:
        ref_first_grid, _ = _sample_paper_grid(ref_first_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    else:
        ref_first_grid = [[target_rgb for _ in range(grid_w)] for _ in range(grid_h)]

    if ref_last_png:
        ref_last_grid, _ = _sample_paper_grid(ref_last_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    else:
        ref_last_grid = [[target_rgb for _ in range(grid_w)] for _ in range(grid_h)]

    gain_first = [[None for _ in range(grid_w)] for _ in range(grid_h)]
    gain_last = [[None for _ in range(grid_w)] for _ in range(grid_h)]
    max_dev = 0
    max_endpoint_diff = 0
    scale_m = 1.0

    for gy in range(grid_h):
        for gx in range(grid_w):
            sf = src_first_grid[gy][gx]
            sl = src_last_grid[gy][gx]
            rf = ref_first_grid[gy][gx]
            rl = ref_last_grid[gy][gx]
            gf = []
            gl = []
            for c_idx in range(3):
                max_dev = max(max_dev, abs(rf[c_idx] - sf[c_idx]), abs(rl[c_idx] - sl[c_idx]))
                g0 = min(1.25, max(0.75, rf[c_idx] / max(1, sf[c_idx])))
                g1 = min(1.25, max(0.75, rl[c_idx] / max(1, sl[c_idx])))
                gf.append(g0)
                gl.append(g1)
                scale_m = max(scale_m, g0, g1)
                max_endpoint_diff = max(max_endpoint_diff, abs((g0 - g1) * 255.0))
            gain_first[gy][gx] = tuple(gf)
            gain_last[gy][gx] = tuple(gl)

    if max_dev < 2:
        return None

    if ppm_end_path and max_endpoint_diff >= 1.5:
        _write_gain_ppm16(gain_first, scale_m, ppm_path)
        _write_gain_ppm16(gain_last, scale_m, ppm_end_path)
        return {"scale_m": scale_m, "ppm_start": ppm_path, "ppm_end": ppm_end_path}

    # Combine start & end gain grids when endpoints match closely
    gain_avg = [
        [
            tuple(0.5 * (gain_first[gy][gx][c] + gain_last[gy][gx][c]) for c in range(3))
            for gx in range(grid_w)
        ]
        for gy in range(grid_h)
    ]
    _write_gain_ppm16(gain_avg, scale_m, ppm_path)
    return {"scale_m": scale_m, "ppm_start": ppm_path, "ppm_end": None}


def _estimate_ambient_paper_rgb(buf, w, h, chroma_limit=48):
    """Estimate unshadowed ambient paper RGB using p65 of bright unshadowed cells."""
    gw, gh = (9, 16) if h > w else (16, 9)
    cw = max(1, w // gw)
    ch = max(1, h // gh)
    cells = []
    for gy in range(gh):
        y0 = gy * ch
        y1 = h if gy == gh - 1 else (gy + 1) * ch
        for gx in range(gw):
            x0 = gx * cw
            x1 = w if gx == gw - 1 else (gx + 1) * cw
            rs, gs, bs = [], [], []
            for y in range(y0, y1, 2):
                off = y * w
                for x in range(x0, x1, 2):
                    i = (off + x) * 3
                    r, g, b = buf[i], buf[i + 1], buf[i + 2]
                    if _is_paper_pixel(r, g, b, chroma_limit=chroma_limit):
                        rs.append(r)
                        gs.append(g)
                        bs.append(b)
            if len(rs) >= 4:
                rs.sort()
                gs.sort()
                bs.sort()
                mid = len(rs) // 2
                cr, cg, cb = rs[mid], gs[mid], bs[mid]
                lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
                cells.append((lum, cr, cg, cb))
    if not cells:
        return None
    cells.sort(key=lambda c: c[0])
    l75 = cells[min(len(cells) - 1, int(len(cells) * 0.75))][0]
    bright = [c for c in cells if c[0] >= l75 - 12.0] or cells[-max(1, len(cells) // 2):]
    rs = sorted(c[1] for c in bright)
    gs = sorted(c[2] for c in bright)
    bs = sorted(c[3] for c in bright)
    idx = min(len(rs) - 1, int(len(rs) * 0.65))
    return (rs[idx], gs[idx], bs[idx])


def _grid_ambient_rgb(grid):
    cells = []
    for row in grid:
        for cr, cg, cb in row:
            lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
            cells.append((lum, cr, cg, cb))
    if not cells:
        return (255, 255, 255)
    cells.sort(key=lambda c: c[0])
    l75 = cells[min(len(cells) - 1, int(len(cells) * 0.75))][0]
    bright = [c for c in cells if c[0] >= l75 - 12.0] or cells
    rs = sorted(c[1] for c in bright)
    gs = sorted(c[2] for c in bright)
    bs = sorted(c[3] for c in bright)
    idx = min(len(rs) - 1, int(len(rs) * 0.65))
    return (rs[idx], gs[idx], bs[idx])


def build_temporal_paper_gain_raw(video_path, trim_frames, fps, sub_first_png, sub_last_png,
                                  out_w, out_h, target_rgb, raw_out_path,
                                  grid_w=16, grid_h=9, ref_first_png=None, ref_last_png=None):
    """Build per-frame 16-bit 16x9 rgb48be gain sequence correcting both 2D vignette and temporal ambient drift.

    Shadows under the moving hand are excluded via bright-cell thresholding (p75 - 12 luma),
    keeping natural hand shadows untouched while keeping unshadowed paper constant over time.
    """
    tgt_chroma = max(target_rgb) - min(target_rgb)
    chroma_limit = max(48, tgt_chroma + 22)

    src_first_grid, ok_a = _sample_paper_grid(sub_first_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    src_last_grid, ok_b = _sample_paper_grid(sub_last_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    if not ok_a and not ok_b:
        return None

    if ref_first_png:
        ref_first_grid, _ = _sample_paper_grid(ref_first_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    else:
        ref_first_grid = [[target_rgb for _ in range(grid_w)] for _ in range(grid_h)]

    if ref_last_png:
        ref_last_grid, _ = _sample_paper_grid(ref_last_png, out_w, out_h, target_rgb, grid_w, grid_h, chroma_limit)
    else:
        ref_last_grid = [[target_rgb for _ in range(grid_w)] for _ in range(grid_h)]

    gain_first = [[None for _ in range(grid_w)] for _ in range(grid_h)]
    gain_last = [[None for _ in range(grid_w)] for _ in range(grid_h)]
    max_dev = 0

    for gy in range(grid_h):
        for gx in range(grid_w):
            sf = src_first_grid[gy][gx]
            sl = src_last_grid[gy][gx]
            rf = ref_first_grid[gy][gx]
            rl = ref_last_grid[gy][gx]
            gf, gl = [], []
            for c_idx in range(3):
                max_dev = max(max_dev, abs(rf[c_idx] - sf[c_idx]), abs(rl[c_idx] - sl[c_idx]))
                gf.append(min(1.28, max(0.72, rf[c_idx] / max(1, sf[c_idx]))))
                gl.append(min(1.28, max(0.72, rl[c_idx] / max(1, sl[c_idx]))))
            gain_first[gy][gx] = tuple(gf)
            gain_last[gy][gx] = tuple(gl)

    # Sample clip at 2 fps to detect mid-clip ambient paper drift
    sw, sh = (180, 320) if out_h > out_w else (320, 180)
    dur = max(0.2, trim_frames / fps)
    raw_vid = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-t", f"{dur:.6f}", "-i", video_path,
        "-vf", f"fps=2,scale={sw}:{sh}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    stride = sw * sh * 3
    n_k = len(raw_vid) // stride
    amb_first = _grid_ambient_rgb(src_first_grid)
    amb_last = _grid_ambient_rgb(src_last_grid)

    key_mults = []
    max_temp_dev = 0
    if n_k >= 3:
        for k in range(n_k):
            frame_amb = _estimate_ambient_paper_rgb(
                memoryview(raw_vid)[k * stride : (k + 1) * stride], sw, sh, chroma_limit=chroma_limit
            )
            u = k / max(1, n_k - 1)
            base_amb = [amb_first[c] * (1.0 - u) + amb_last[c] * u for c in range(3)]
            if frame_amb is None or k == 0 or k == n_k - 1:
                key_mults.append((1.0, 1.0, 1.0))
            else:
                mc = []
                for c in range(3):
                    max_temp_dev = max(max_temp_dev, abs(frame_amb[c] - base_amb[c]))
                    mc.append(min(1.18, max(0.85, base_amb[c] / max(1, frame_amb[c]))))
                key_mults.append(tuple(mc))
        # 3-tap temporal smoothing keeping endpoints pinned at 1.0
        smoothed = [key_mults[0]]
        for k in range(1, n_k - 1):
            smoothed.append(tuple(
                0.25 * key_mults[k - 1][c] + 0.50 * key_mults[k][c] + 0.25 * key_mults[k + 1][c]
                for c in range(3)
            ))
        smoothed.append(key_mults[-1])
        key_mults = smoothed
    else:
        key_mults = [(1.0, 1.0, 1.0)]

    if max_dev < 2 and max_temp_dev < 2:
        return None

    def interp_mult(u):
        if len(key_mults) <= 1:
            return (1.0, 1.0, 1.0)
        pos = max(0.0, min(len(key_mults) - 1.0, u * (len(key_mults) - 1)))
        k0 = int(pos)
        k1 = min(len(key_mults) - 1, k0 + 1)
        f = pos - k0
        return tuple(key_mults[k0][c] * (1.0 - f) + key_mults[k1][c] * f for c in range(3))

    frame_grids = []
    scale_m = 1.0
    denom = max(1, trim_frames - 1)
    for n in range(trim_frames):
        u = n / denom
        mc = interp_mult(u)
        fg = []
        for gy in range(grid_h):
            row = []
            for gx in range(grid_w):
                gf = gain_first[gy][gx]
                gl = gain_last[gy][gx]
                vals = []
                for c in range(3):
                    g = min(1.32, max(0.72, (gf[c] * (1.0 - u) + gl[c] * u) * mc[c]))
                    if g > scale_m:
                        scale_m = g
                    vals.append(g)
                row.append(tuple(vals))
            fg.append(row)
        frame_grids.append(fg)

    with open(raw_out_path, "wb") as f:
        for fg in frame_grids:
            buf = bytearray()
            for gy in range(grid_h):
                for gx in range(grid_w):
                    gr, gg, gb = fg[gy][gx]
                    vr = max(1, min(65535, round((gr / scale_m) * 65535.0)))
                    vg = max(1, min(65535, round((gg / scale_m) * 65535.0)))
                    vb = max(1, min(65535, round((gb / scale_m) * 65535.0)))
                    buf.extend(struct.pack(">HHH", vr, vg, vb))
            f.write(buf)

    return {"scale_m": scale_m, "raw_seq": raw_out_path, "grid_w": grid_w, "grid_h": grid_h}


def measure_midclip_paper_drift(video_path, ref_start_rgb, ref_end_rgb=None, chroma_limit=48, out_w=1920, out_h=1080):
    """Measure unshadowed ambient paper RGB drift across a normalized sub-clip vs interpolated state endpoints."""
    if ref_end_rgb is None:
        ref_end_rgb = ref_start_rgb
    sw, sh = (180, 320) if out_h > out_w else (320, 180)
    raw_vid = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", video_path,
        "-vf", f"fps=2,scale={sw}:{sh}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    stride = sw * sh * 3
    n_k = len(raw_vid) // stride
    max_delta = 0
    deltas = []
    for k in range(n_k):
        amb = _estimate_ambient_paper_rgb(
            memoryview(raw_vid)[k * stride : (k + 1) * stride], sw, sh, chroma_limit=chroma_limit
        )
        if amb is None:
            continue
        u = k / max(1, n_k - 1)
        exp_rgb = [round(ref_start_rgb[c] * (1.0 - u) + ref_end_rgb[c] * u) for c in range(3)]
        d = max(abs(amb[c] - exp_rgb[c]) for c in range(3))
        max_delta = max(max_delta, d)
        deltas.append(d)
    return {
        "midclip_max_paper_rgb_delta": int(max_delta),
        "midclip_mean_paper_rgb_delta": round(sum(deltas) / max(1, len(deltas)), 2),
    }


def _box_dilate_1d(buf, w, h, r, horizontal=True):
    out = bytearray(w * h)
    if horizontal:
        for y in range(h):
            row = y * w
            cnt = sum(1 for x in range(min(w, r + 1)) if buf[row + x])
            for x in range(w):
                if cnt > 0:
                    out[row + x] = 255
                x_out = x - r
                x_in = x + r + 1
                if x_out >= 0 and buf[row + x_out]:
                    cnt -= 1
                if x_in < w and buf[row + x_in]:
                    cnt += 1
    else:
        for x in range(w):
            cnt = sum(1 for y in range(min(h, r + 1)) if buf[y * w + x])
            for y in range(h):
                if cnt > 0:
                    out[y * w + x] = 255
                y_out = y - r
                y_in = y + r + 1
                if y_out >= 0 and buf[y_out * w + x]:
                    cnt -= 1
                if y_in < h and buf[y_in * w + x]:
                    cnt += 1
    return out


def _box_blur_1d(buf, w, h, r, horizontal=True):
    out = bytearray(w * h)
    span = 2 * r + 1
    if horizontal:
        for y in range(h):
            row = y * w
            acc = 0
            for dx in range(-r, r + 1):
                xx = max(0, min(w - 1, dx))
                acc += buf[row + xx]
            for x in range(w):
                out[row + x] = min(255, acc // span)
                x_out = max(0, min(w - 1, x - r))
                x_in = max(0, min(w - 1, x + r + 1))
                acc += buf[row + x_in] - buf[row + x_out]
    else:
        for x in range(w):
            acc = 0
            for dy in range(-r, r + 1):
                yy = max(0, min(h - 1, dy))
                acc += buf[yy * w + x]
            for y in range(h):
                out[y * w + x] = min(255, acc // span)
                y_out = max(0, min(h - 1, y - r))
                y_in = max(0, min(h - 1, y + r + 1))
                acc += buf[y_in * w + x] - buf[y_out * w + x]
    return out


def build_dilated_poly_pgm(polygon_1000, canvas_w, canvas_h, crop_px, out_w, out_h, out_pgm,
                           dilate_px=14, feather_px=4, prev_png=None, blank_png=None):
    """Rasterize section polygon in cropped frame coordinates, dilate by ~14px without
    spilling over already-drawn neighbor ink strokes, and feather cleanly.
    """
    cx, cy, cw, ch = crop_px
    mw = max(64, out_w // 2)
    mh = max(64, out_h // 2)
    sx = mw / max(1, cw)
    sy = mh / max(1, ch)
    poly_m = [
        ((px / 1000.0 * canvas_w - cx) * sx, (py / 1000.0 * canvas_h - cy) * sy)
        for px, py in polygon_1000
    ]
    hard_mask = bytearray(mw * mh)
    n = len(poly_m)
    for y in range(mh):
        yf = y + 0.5
        xs = []
        for i in range(n):
            x0, y0 = poly_m[i]
            x1, y1 = poly_m[(i + 1) % n]
            if (y0 <= yf < y1) or (y1 <= yf < y0):
                xs.append(x0 + (yf - y0) * (x1 - x0) / (y1 - y0))
        xs.sort()
        row = y * mw
        for j in range(0, len(xs) - 1, 2):
            xa = max(0, int(xs[j]))
            xb = min(mw, int(xs[j + 1] + 0.999))
            for x in range(xa, xb):
                hard_mask[row + x] = 255

    r_dil = max(1, round(dilate_px * (mw / out_w)))
    mask = _box_dilate_1d(hard_mask, mw, mh, r_dil, horizontal=True)
    mask = _box_dilate_1d(mask, mw, mh, r_dil, horizontal=False)

    # Protect completed neighbor ink outside hard_mask so outward dilation never hides prior edges
    if prev_png and blank_png:
        raw_prev = subprocess.check_output([
            "ffmpeg", "-v", "quiet", "-i", prev_png,
            "-vf", f"scale={mw}:{mh}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        raw_blank = subprocess.check_output([
            "ffmpeg", "-v", "quiet", "-i", blank_png,
            "-vf", f"scale={mw}:{mh}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        prev_ink = bytearray(mw * mh)
        for i in range(mw * mh):
            p = i * 3
            if (
                abs(raw_prev[p] - raw_blank[p]) > 28
                or abs(raw_prev[p + 1] - raw_blank[p + 1]) > 28
                or abs(raw_prev[p + 2] - raw_blank[p + 2]) > 28
            ):
                prev_ink[i] = 255
        r_ink = max(1, round(3 * (mw / out_w)))
        prev_ink = _box_dilate_1d(prev_ink, mw, mh, r_ink, horizontal=True)
        prev_ink = _box_dilate_1d(prev_ink, mw, mh, r_ink, horizontal=False)
        for i in range(mw * mh):
            if hard_mask[i] == 0 and prev_ink[i]:
                mask[i] = 0

    r_blur = max(1, round(feather_px * (mw / out_w)))
    mask = _box_blur_1d(mask, mw, mh, r_blur, horizontal=True)
    mask = _box_blur_1d(mask, mw, mh, r_blur, horizontal=False)

    with open(out_pgm, "wb") as f:
        f.write(f"P5\n{mw} {mh}\n255\n".encode("ascii"))
        f.write(mask)
    return out_pgm


def measure_pair_shift_and_ssim(img_a, img_b, out_w, out_h, max_shift=6):
    """Measure best integer pixel alignment shift (dx, dy) and SSIM between two frames."""
    ssim = compute_image_ssim(img_a, img_b, out_w, out_h)
    raw_a = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", img_a,
        "-vf", f"scale={out_w}:{out_h}:flags=lanczos,setsar=1",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])
    raw_b = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", img_b,
        "-vf", f"scale={out_w}:{out_h}:flags=lanczos,setsar=1",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])
    margin = max(16, max_shift + 4)
    step = 10
    ys = range(margin, out_h - margin, step)
    xs = range(margin, out_w - margin, step)
    count = len(ys) * len(xs)
    best_mae = float("inf")
    best_dx, best_dy = 0, 0
    mae_zero = 0.0

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            total_err = 0
            for y in ys:
                row_a = (y + dy) * out_w
                row_b = y * out_w
                for x in xs:
                    total_err += abs(raw_a[row_a + x + dx] - raw_b[row_b + x])
            mae = total_err / max(1, count)
            if dx == 0 and dy == 0:
                mae_zero = mae
            if mae < best_mae or (abs(mae - best_mae) < 1e-6 and (abs(dx) + abs(dy)) < (abs(best_dx) + abs(best_dy))):
                best_mae = mae
                best_dx, best_dy = dx, dy

    # Only report non-zero shift if it meaningfully improves MAE over (0, 0)
    if mae_zero - best_mae < 0.15:
        best_dx, best_dy = 0, 0
        best_mae = mae_zero

    return {
        "shift_px": [best_dx, best_dy],
        "shift_mag_px": round(math.hypot(best_dx, best_dy), 3),
        "ssim_all": ssim["ssim_all"],
        "ssim_y": ssim["ssim_y"],
        "mae_zero": round(mae_zero, 3),
        "mae_best": round(best_mae, 3),
    }


def measure_neighbor_static_drift(video_path, ref_png, poly_pgm, out_w, out_h, sample_fps=4):
    """Compute mean frame-to-frame drift on unoccluded outside-polygon neighbor regions."""
    aw, ah = 480, 270
    raw_ref = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", ref_png,
        "-vf", f"scale={aw}:{ah}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    raw_poly = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", poly_pgm,
        "-vf", f"scale={aw}:{ah}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])
    raw_vid = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={aw}:{ah}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    outside_idx = [i for i, v in enumerate(raw_poly) if v < 16]
    if not outside_idx:
        return {
            "outside_pixel_frac": 0.0,
            "unoccluded_pixel_frac": 0.0,
            "frame_to_frame_mae": 0.0,
            "vs_ref_mae": 0.0,
        }

    stride = aw * ah * 3
    nframes = len(raw_vid) // stride
    if nframes < 2:
        return {
            "outside_pixel_frac": round(len(outside_idx) / (aw * ah), 4),
            "unoccluded_pixel_frac": 1.0,
            "frame_to_frame_mae": 0.0,
            "vs_ref_mae": 0.0,
        }

    unocc_sets = []
    vs_ref_sum = 0.0
    vs_ref_cnt = 0
    for fi in range(nframes):
        off = fi * stride
        unocc = set()
        for idx in outside_idx:
            p = off + idx * 3
            r = idx * 3
            dr = abs(raw_vid[p] - raw_ref[r])
            dg = abs(raw_vid[p + 1] - raw_ref[r + 1])
            db = abs(raw_vid[p + 2] - raw_ref[r + 2])
            if max(dr, dg, db) <= 40:
                unocc.add(idx)
                vs_ref_sum += (dr + dg + db) / 3.0
                vs_ref_cnt += 1
        unocc_sets.append(unocc)

    f2f_sum = 0.0
    f2f_cnt = 0
    for fi in range(nframes - 1):
        both = unocc_sets[fi] & unocc_sets[fi + 1]
        off0 = fi * stride
        off1 = (fi + 1) * stride
        for idx in both:
            p0 = off0 + idx * 3
            p1 = off1 + idx * 3
            f2f_sum += (
                abs(raw_vid[p1] - raw_vid[p0])
                + abs(raw_vid[p1 + 1] - raw_vid[p0 + 1])
                + abs(raw_vid[p1 + 2] - raw_vid[p0 + 2])
            ) / 3.0
            f2f_cnt += 1

    avg_unocc = sum(len(s) for s in unocc_sets) / (nframes * len(outside_idx))
    return {
        "outside_pixel_frac": round(len(outside_idx) / (aw * ah), 4),
        "unoccluded_pixel_frac": round(avg_unocc, 4),
        "frame_to_frame_mae": round(f2f_sum / f2f_cnt, 4) if f2f_cnt else 0.0,
        "vs_ref_mae": round(vs_ref_sum / vs_ref_cnt, 4) if vs_ref_cnt else 0.0,
    }


def audit_stage_seam(sub_mkv, orig_clip_path, tmp_dir, out_w, out_h, trim_frames):
    """Locate Stage A -> Stage B transition inside stitched sub_mkv and measure shift/SSIM."""
    stitch_meta = os.path.join(os.path.dirname(orig_clip_path), "stitch_meta.json")
    if not os.path.exists(stitch_meta):
        return None
    try:
        with open(stitch_meta) as f:
            sm = json.load(f)
        trim_a_frames = int(sm["stage_a"]["trim_frames"])
    except Exception:
        return None

    idx_a = max(0, min(trim_frames - 2, trim_a_frames - 4))
    idx_b = max(idx_a + 1, min(trim_frames - 1, trim_a_frames))
    fa = os.path.join(tmp_dir, "stageA_end.png")
    fb = os.path.join(tmp_dir, "stageB_start.png")
    extract_frame_at_index(sub_mkv, idx_a, fa)
    extract_frame_at_index(sub_mkv, idx_b, fb)
    res = measure_pair_shift_and_ssim(fa, fb, out_w, out_h)
    res["stageA_frame"] = idx_a
    res["stageB_frame"] = idx_b
    return res


def build_clean_audio_env(video_path, trim_frames, fps, out_env_raw, ctrl_hz=1000):
    """Build video-activity-synced 1 kHz f32le envelope + adaptive spectral denoise filter."""
    dur = trim_frames / fps
    vinfo = probe_video(video_path)
    aw, ah = (90, 160) if vinfo["height"] > vinfo["width"] else (160, 90)
    sample_fps = 8.0
    raw_frames = subprocess.check_output([
        "ffmpeg", "-v", "error", "-t", f"{dur:.6f}", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={aw}:{ah}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])
    stride = aw * ah
    n_f = len(raw_frames) // stride
    if n_f < 2:
        return {"enabled": False, "reason": "too_few_frames"}

    frame_pixels = aw * ah
    motions = []
    px_fracs = []
    for k in range(n_f - 1):
        a = memoryview(raw_frames)[k * stride : (k + 1) * stride]
        b = memoryview(raw_frames)[(k + 1) * stride : (k + 2) * stride]
        diff_sum = 0
        changed = 0
        cnt = 0
        for p in range(0, frame_pixels, 2):
            d = abs(a[p] - b[p])
            diff_sum += d
            if d > 10:
                changed += 1
            cnt += 1
        motions.append(diff_sum / max(1, cnt))
        px_fracs.append(changed / max(1, cnt))
    motions.append(motions[-1] if motions else 0.0)
    px_fracs.append(px_fracs[-1] if px_fracs else 0.0)

    active = [m >= 1.2 and pf >= 0.012 for m, pf in zip(motions, px_fracs)]
    # Bridge isolated 1-bin (0.125s) micro-gaps between active strokes
    for k in range(1, len(active) - 1):
        if not active[k] and active[k - 1] and active[k + 1]:
            active[k] = True

    # Decode mono 16 kHz PCM to measure noise floor during video-idle / quietest bins
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-t", f"{dur:.6f}", "-i", video_path,
        "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
    ])
    n_samp = len(pcm) // 2
    samples = struct.unpack(f"<{n_samp}h", pcm) if n_samp else ()
    win = int(round(16000 / sample_fps))
    bin_dbs = []
    for k in range(len(active)):
        s0 = k * win
        s1 = min(n_samp, s0 + win)
        if s1 <= s0:
            bin_dbs.append(-120.0)
            continue
        seg = samples[s0:s1]
        rms = math.sqrt(sum(v * v for v in seg) / len(seg)) / 32768.0
        bin_dbs.append(round(20.0 * math.log10(max(1e-7, rms)), 2))

    ds = sorted(bin_dbs)
    p15_db = ds[min(len(ds) - 1, int(len(ds) * 0.15))] if ds else -120.0
    idle_dbs = [bin_dbs[k] for k in range(len(active)) if not active[k]]
    if len(idle_dbs) >= 3:
        idle_dbs_sorted = sorted(idle_dbs)
        idle_db = min(p15_db, idle_dbs_sorted[len(idle_dbs_sorted) // 2])
    else:
        idle_db = p15_db

    # Skip broadband afftdn on clips that already have clean silence (p15 <= -74 dBFS)
    spectral_denoise = p15_db > -74.0
    if spectral_denoise:
        nf = min(-32.0, max(-58.0, p15_db + 10.0))
        audio_filter = f"highpass=f=300,afftdn=nr=40:nf={nf:.1f}:tn=0"
    else:
        nf = None
        audio_filter = "highpass=f=220"

    total_ctrl = max(1, int(round(dur * ctrl_hz))) + 100  # small safety pad beyond trim
    step_attack = 1.0 / max(1, int(0.060 * ctrl_hz))
    step_release = 1.0 / max(1, int(0.120 * ctrl_hz))
    gains = bytearray()
    g = 0.0
    for c_i in range(total_ctrl):
        t = c_i / ctrl_hz
        b_idx = min(len(active) - 1, int(t * sample_fps))
        tgt = 1.0 if (t < dur and active[b_idx]) else 0.0
        if tgt > g:
            g = min(1.0, g + step_attack)
        elif tgt < g:
            g = max(0.0, g - step_release)
        gains.extend(struct.pack("<f", g))

    with open(out_env_raw, "wb") as f:
        f.write(gains)

    active_frac = round(sum(1 for x in active if x) / max(1, len(active)), 3)
    return {
        "enabled": True,
        "env_raw": out_env_raw,
        "ctrl_hz": ctrl_hz,
        "audio_filter": audio_filter,
        "raw_idle_dbfs": round(float(idle_db), 2),
        "spectral_denoise_applied": spectral_denoise,
        "afftdn_nf": round(float(nf), 1) if nf is not None else None,
        "active_frac": active_frac,
    }


def build_subvideo_segment(video_path, trim_frames, out_w, out_h, fps, audio_fade, out_mkv,
                           paper_norm=None, lock_ref_png=None, lock_poly_pgm=None, audio_clean=None):
    info = probe_video(video_path)
    dur = trim_frames / fps
    fade_d = min(audio_fade, max(0.02, dur * 0.2))
    fade_out_st = max(0.0, dur - fade_d)

    extra_inputs = []
    idx_cur = 1
    filter_parts = []
    lock_active = bool(lock_ref_png and lock_poly_pgm)

    if paper_norm:
        scale_m = paper_norm["scale_m"]
        post_lut = (
            f",lutrgb=r='clip(round(val*{scale_m:.6f}),0,65535)'"
            f":g='clip(round(val*{scale_m:.6f}),0,65535)'"
            f":b='clip(round(val*{scale_m:.6f}),0,65535)'"
            if scale_m > 1.0005 else ""
        )
        sv_out_fmt = "format=gbrp" if lock_active else "format=yuv420p"
        sv_label = "[sv_norm]" if lock_active else "[v]"
        if paper_norm.get("raw_seq"):
            gw = paper_norm.get("grid_w", 16)
            gh = paper_norm.get("grid_h", 9)
            p_idx = idx_cur
            extra_inputs.extend([
                "-f", "rawvideo", "-pix_fmt", "rgb48be", "-s", f"{gw}x{gh}",
                "-framerate", str(fps), "-i", paper_norm["raw_seq"],
            ])
            idx_cur += 1
            filter_parts.append(
                f"[0:v]fps={fps},trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
                f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp16le[sv];"
                f"[{p_idx}:v]trim=end_frame={trim_frames},setpts=N/{fps}/TB,"
                f"scale={out_w}:{out_h}:flags=bilinear,setsar=1,format=gbrp16le[pm];"
                f"[sv][pm]blend=all_mode=multiply{post_lut},{sv_out_fmt}{sv_label}"
            )
        else:
            ppm_start = paper_norm["ppm_start"]
            ppm_end = paper_norm.get("ppm_end")
            if ppm_end and trim_frames > 1:
                p0_idx = idx_cur
                extra_inputs.extend(["-i", ppm_start])
                idx_cur += 1
                p1_idx = idx_cur
                extra_inputs.extend(["-i", ppm_end])
                idx_cur += 1
                denom = max(1, trim_frames - 1)
                filter_parts.append(
                    f"[0:v]fps={fps},trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
                    f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp16le[sv];"
                    f"[{p0_idx}:v]scale={out_w}:{out_h}:flags=bilinear,setsar=1,format=gbrp16le,"
                    f"loop=loop={trim_frames}:size=1:start=0,trim=end_frame={trim_frames},setpts=N/{fps}/TB[pm0];"
                    f"[{p1_idx}:v]scale={out_w}:{out_h}:flags=bilinear,setsar=1,format=gbrp16le,"
                    f"loop=loop={trim_frames}:size=1:start=0,trim=end_frame={trim_frames},setpts=N/{fps}/TB[pm1];"
                    f"[pm0][pm1]blend=all_expr='clip(A*(1-N/{denom})+B*(N/{denom}),0,65535)'[pm];"
                    f"[sv][pm]blend=all_mode=multiply{post_lut},{sv_out_fmt}{sv_label}"
                )
            else:
                p0_idx = idx_cur
                extra_inputs.extend(["-i", ppm_start])
                idx_cur += 1
                filter_parts.append(
                    f"[0:v]fps={fps},trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
                    f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp16le[sv];"
                    f"[{p0_idx}:v]scale={out_w}:{out_h}:flags=bilinear,setsar=1,format=gbrp16le,"
                    f"loop=loop={trim_frames}:size=1:start=0,trim=end_frame={trim_frames},setpts=N/{fps}/TB[pm];"
                    f"[sv][pm]blend=all_mode=multiply{post_lut},{sv_out_fmt}{sv_label}"
                )
    else:
        sv_out_fmt = "format=gbrp" if lock_active else "format=yuv420p"
        sv_label = "[sv_norm]" if lock_active else "[v]"
        filter_parts.append(
            f"[0:v]fps={fps},trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,{sv_out_fmt}{sv_label}"
        )

    if lock_active:
        ref_idx = idx_cur
        extra_inputs.extend(["-framerate", str(fps), "-loop", "1", "-i", lock_ref_png])
        idx_cur += 1
        poly_idx = idx_cur
        extra_inputs.extend(["-framerate", str(fps), "-loop", "1", "-i", lock_poly_pgm])
        idx_cur += 1
        filter_parts.append(
            f"[sv_norm]split[sv1][sv2];"
            f"[{ref_idx}:v]trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=gbrp,split[ref1][ref2];"
            f"[{poly_idx}:v]trim=end_frame={trim_frames},setpts=PTS-STARTPTS,"
            f"scale={out_w}:{out_h}:flags=bilinear,format=gray[poly];"
            f"[sv1][ref1]blend=all_mode=difference,extractplanes=r+g+b[dr][dg][db];"
            f"[dr][dg]blend=all_mode=lighten[drg];"
            f"[drg][db]blend=all_mode=lighten,"
            f"scale=480:270:flags=area,boxblur=2:1,"
            f"lut=y='clip((val-32)*255/16,0,255)',"
            f"dilation,dilation,boxblur=3:1,"
            f"scale={out_w}:{out_h}:flags=bilinear,format=gray[hand];"
            f"[poly][hand]blend=all_mode=lighten,format=gbrp[lmask];"
            f"[ref2][sv2][lmask]maskedmerge,format=yuv420p[v]"
        )

    v_prep = ";".join(filter_parts)
    a_idx = idx_cur

    if info["has_audio"]:
        use_aclean = bool(audio_clean and audio_clean.get("enabled") and audio_clean.get("env_raw"))
        if use_aclean:
            env_idx = idx_cur
            extra_inputs.extend([
                "-f", "f32le", "-ar", str(audio_clean["ctrl_hz"]), "-ac", "1",
                "-i", audio_clean["env_raw"],
            ])
            a_filter = (
                f"[0:a]{audio_clean['audio_filter']},"
                f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"apad,atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a_den];"
                f"[{env_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a_env];"
                f"[a_den][a_env]amultiply,"
                f"afade=t=in:st=0:d={fade_d:.4f},"
                f"afade=t=out:st={fade_out_st:.4f}:d={fade_d:.4f}[a]"
            )
        else:
            a_filter = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"apad,atrim=0:{dur:.6f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_d:.4f},"
                f"afade=t=out:st={fade_out_st:.4f}:d={fade_d:.4f}[a]"
            )
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", video_path,
            *extra_inputs,
            "-filter_complex", f"{v_prep};{a_filter}",
            "-map", "[v]", "-map", "[a]",
            "-r", str(fps),
            "-c:v", "libx264", "-crf", "10", "-preset", "fast",
            "-c:a", "pcm_s16le",
            out_mkv,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", video_path,
            *extra_inputs,
            "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
            "-filter_complex", (
                f"{v_prep};"
                f"[{a_idx}:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a]"
            ),
            "-map", "[v]", "-map", "[a]",
            "-r", str(fps),
            "-c:v", "libx264", "-crf", "10", "-preset", "fast",
            "-c:a", "pcm_s16le",
            out_mkv,
        ]
    run(cmd)


def stitch_two_stage_clip(stage_a, stage_b, out_mp4, fps=24, xfade_frames=3, audio_fade=0.12):
    """Auto-trim Stage A after clean hand exit and 3-frame xfade into Stage B at motionless B&W hold."""
    with tempfile.TemporaryDirectory(prefix="stitch2_") as tmp:
        os.makedirs(os.path.join(tmp, "a"), exist_ok=True)
        os.makedirs(os.path.join(tmp, "b"), exist_ok=True)
        info_a = detect_hand_exit(stage_a, os.path.join(tmp, "a"), fps=fps)
        info_b = detect_hand_exit(stage_b, os.path.join(tmp, "b"), fps=fps)

        trim_a = info_a["trim_seconds"]
        trim_b = info_b["trim_seconds"]
        xf_dur = xfade_frames / fps
        offset = max(0.0, trim_a - xf_dur)

        pa = probe_video(stage_a)
        pb = probe_video(stage_b)

        v_chain = (
            f"[0:v]fps={fps},trim=end_frame={info_a['trim_frames']},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[v0];"
            f"[1:v]fps={fps},trim=end_frame={info_b['trim_frames']},setpts=PTS-STARTPTS,"
            f"scale={pa['width']}:{pa['height']}:flags=lanczos,setsar=1,format=yuv420p[v1];"
            f"[v0][v1]xfade=transition=fade:duration={xf_dur:.6f}:offset={offset:.6f}[vout]"
        )

        if pa["has_audio"] and pb["has_audio"]:
            a_chain = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"apad,atrim=0:{trim_a:.6f},asetpts=PTS-STARTPTS[a0];"
                f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"apad,atrim=0:{trim_b:.6f},asetpts=PTS-STARTPTS[a1];"
                f"[a0][a1]acrossfade=d={xf_dur:.6f}[aout]"
            )
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", stage_a, "-i", stage_b,
                "-filter_complex", f"{v_chain};{a_chain}",
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                out_mp4,
            ]
        else:
            total_dur = trim_a + trim_b - xf_dur
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", stage_a, "-i", stage_b,
                "-f", "lavfi", "-t", f"{total_dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", v_chain,
                "-map", "[vout]", "-map", "2:a",
                "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                out_mp4,
            ]

        os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
        run(cmd)
        return {"stage_a": info_a, "stage_b": info_b, "xfade_sec": round(xf_dur, 4), "offset_sec": round(offset, 4)}


def composite_zoom_video(args):
    plan_path = os.path.join(args.sections_dir, "sections_plan.json")
    with open(plan_path, "r") as f:
        plan = json.load(f)

    sections = sorted(plan["sections"], key=lambda s: s["order"])
    n_sec = len(sections)
    if len(args.clips) != n_sec:
        raise SystemExit(f"Expected {n_sec} clips matching {plan_path}, got {len(args.clips)}")

    canvas_w = int(plan["width"])
    canvas_h = int(plan["height"])

    first_probe = probe_video(args.clips[0])
    out_w = args.width or first_probe["width"]
    out_h = args.height or first_probe["height"]
    fps = args.fps

    state_00 = os.path.join(args.sections_dir, "state_00.jpg")
    if not os.path.exists(state_00):
        raise SystemExit(f"Missing {state_00}")

    target_paper_rgb = sample_canvas_paper_rgb(state_00)
    tgt_chroma = max(target_paper_rgb) - min(target_paper_rgb)
    chroma_limit = max(48, tgt_chroma + 22)

    segments = []
    timeline_report = []
    seam_audit = []
    jitter_audit = []

    with tempfile.TemporaryDirectory(prefix="comp_zoom_") as tmp:
        # 1. Opening blank hold on state_00
        open_frames = max(1, round(args.blank_hold * fps))
        open_mkv = os.path.join(tmp, "seg_00_open.mkv")
        build_hold_segment(state_00, open_frames, out_w, out_h, fps, open_mkv)
        segments.append(open_mkv)
        t_cursor = open_frames / fps
        timeline_report.append({"segment": "opening_blank_hold", "start_s": 0.0, "dur_s": round(open_frames / fps, 3)})

        for idx, sec in enumerate(sections, start=1):
            clip = args.clips[idx - 1]
            prev_state = os.path.join(args.sections_dir, f"state_{idx - 1:02d}.jpg")
            curr_state = os.path.join(args.sections_dir, f"state_{idx:02d}.jpg")
            if not os.path.exists(prev_state) or not os.path.exists(curr_state):
                raise SystemExit(f"Missing state image for section {idx}: {prev_state} / {curr_state}")

            sec_tmp = os.path.join(tmp, f"sec_{idx:02d}")
            os.makedirs(sec_tmp, exist_ok=True)

            sub_first = os.path.join(sec_tmp, "sub_first.png")
            sub_last = os.path.join(sec_tmp, "sub_last.png")
            extract_first_frame(clip, sub_first)
            extract_last_frame(clip, sub_last)

            crop_prev = os.path.join(sec_tmp, "crop_prev.png")
            crop_curr = os.path.join(sec_tmp, "crop_curr.png")
            extract_cropped_state(prev_state, sec["crop_px"], out_w, out_h, crop_prev)
            extract_cropped_state(curr_state, sec["crop_px"], out_w, out_h, crop_curr)
            eff_crop_px = resolve_effective_crop_px(prev_state, sec["crop_px"], crop_prev, out_w, out_h, sec_tmp)

            crop_blank = None
            if idx > 1:
                crop_blank = os.path.join(sec_tmp, "crop_blank.png")
                extract_cropped_state(state_00, eff_crop_px, out_w, out_h, crop_blank)

            poly_pgm = os.path.join(sec_tmp, "poly_dilated.pgm")
            need_poly = args.lock_neighbors or bool(args.jitter_audit)
            if need_poly and sec.get("polygon_1000"):
                build_dilated_poly_pgm(
                    sec["polygon_1000"], canvas_w, canvas_h, eff_crop_px, out_w, out_h, poly_pgm,
                    dilate_px=args.lock_dilate_px, feather_px=4,
                    prev_png=(crop_prev if idx > 1 else None),
                    blank_png=crop_blank,
                )
            else:
                poly_pgm = None

            if args.no_trim:
                p = probe_video(clip)
                exit_info = {
                    "total_frames": p["nb_frames"],
                    "trim_frames": p["nb_frames"],
                    "trim_seconds": p["duration"],
                    "hand_exited": True,
                }
            else:
                exit_info = detect_hand_exit(clip, sec_tmp, ssim_thresh=args.ssim_thresh, fps=fps)

            if not exit_info.get("hand_exited", True):
                print(f"[WARN] Section {idx} ({sec['id']}): hand may not have fully exited ({exit_info})", file=sys.stderr)

            trim_frames = exit_info["trim_frames"]
            paper_raw_seq = os.path.join(sec_tmp, "paper_gain_seq.rgb48be")
            grid_w, grid_h = (9, 16) if out_h > out_w else (16, 9)
            paper_norm = None
            if not args.no_paper_norm:
                paper_norm = build_temporal_paper_gain_raw(
                    clip, trim_frames, fps, sub_first, sub_last, out_w, out_h,
                    target_paper_rgb, paper_raw_seq,
                    grid_w=grid_w, grid_h=grid_h,
                    ref_first_png=crop_prev, ref_last_png=crop_curr,
                )
            use_norm = paper_norm is not None

            # Build normalized (and optionally neighbor-locked + audio-cleaned) sub-video first so seam frames match it identically
            sub_mkv = os.path.join(tmp, f"seg_{idx:02d}_sub.mkv")
            lock_ref = crop_prev if (args.lock_neighbors and poly_pgm) else None
            lock_poly = poly_pgm if (args.lock_neighbors and poly_pgm) else None
            audio_clean = None
            if not args.no_audio_clean:
                clip_probe = probe_video(clip)
                if clip_probe.get("has_audio"):
                    env_raw = os.path.join(sec_tmp, "audio_env.f32le")
                    audio_clean = build_clean_audio_env(clip, trim_frames, fps, env_raw)
            build_subvideo_segment(
                clip, trim_frames, out_w, out_h, fps, args.audio_fade, sub_mkv,
                paper_norm=paper_norm,
                lock_ref_png=lock_ref,
                lock_poly_pgm=lock_poly,
                audio_clean=audio_clean,
            )

            norm_first = os.path.join(sec_tmp, "sub_first_norm.png")
            norm_last = os.path.join(sec_tmp, "sub_last_norm.png")
            extract_first_frame(sub_mkv, norm_first)
            extract_last_frame(sub_mkv, norm_last)
            sub_first = norm_first
            sub_last = norm_last

            # Seam & temporal mid-clip paper audit comparing normalized sub-clip vs target/state references
            ref_in_rgb = sample_frame_paper_rgb(crop_prev, out_w, out_h, chroma_limit)
            ref_out_rgb = sample_frame_paper_rgb(crop_curr, out_w, out_h, chroma_limit)
            sub_in_rgb = sample_frame_paper_rgb(sub_first, out_w, out_h, chroma_limit)
            sub_out_rgb = sample_frame_paper_rgb(sub_last, out_w, out_h, chroma_limit)
            mid_drift = measure_midclip_paper_drift(
                sub_mkv, ref_in_rgb, ref_out_rgb, chroma_limit=chroma_limit, out_w=out_w, out_h=out_h
            )
            in_delta = [sub_in_rgb[c] - ref_in_rgb[c] for c in range(3)]
            out_delta = [sub_out_rgb[c] - ref_out_rgb[c] for c in range(3)]
            in_ssim = compute_image_ssim(sub_first, crop_prev, out_w, out_h)
            out_ssim = compute_image_ssim(sub_last, crop_curr, out_w, out_h)
            seam_entry = {
                "order": idx,
                "section_id": sec["id"],
                "paper_normalized": use_norm,
                "neighbor_locked": bool(lock_ref),
                "midclip_max_paper_rgb_delta": mid_drift["midclip_max_paper_rgb_delta"],
                "midclip_mean_paper_rgb_delta": mid_drift["midclip_mean_paper_rgb_delta"],
                "zoom_in_seam": {
                    "ref_paper_rgb": list(ref_in_rgb),
                    "sub_first_paper_rgb": list(sub_in_rgb),
                    "paper_rgb_delta": in_delta,
                    "max_abs_rgb_delta": max(abs(d) for d in in_delta),
                    "ssim_all": in_ssim["ssim_all"],
                    "ssim_y": in_ssim["ssim_y"],
                },
                "zoom_out_seam": {
                    "ref_paper_rgb": list(ref_out_rgb),
                    "sub_last_paper_rgb": list(sub_out_rgb),
                    "paper_rgb_delta": out_delta,
                    "max_abs_rgb_delta": max(abs(d) for d in out_delta),
                    "ssim_all": out_ssim["ssim_all"],
                    "ssim_y": out_ssim["ssim_y"],
                },
            }
            seam_audit.append(seam_entry)

            # Zoom-In (exact u=1 alignment to crop_prev)
            zi_mkv = os.path.join(tmp, f"seg_{idx:02d}_zi.mkv")
            build_zoom_in_segment(
                prev_state, canvas_w, canvas_h, eff_crop_px, sub_first,
                args.zoom_in_frames, args.seam_in_frames, out_w, out_h, fps, zi_mkv,
                crop_ref_png=crop_prev,
            )
            segments.append(zi_mkv)
            zi_dur = args.zoom_in_frames / fps
            timeline_report.append({
                "segment": f"sec_{idx:02d}_zoom_in",
                "section_id": sec["id"],
                "start_s": round(t_cursor, 3),
                "dur_s": round(zi_dur, 3),
            })
            t_cursor += zi_dur

            # Append Sub-video after Zoom-In
            segments.append(sub_mkv)
            sub_dur = trim_frames / fps
            timeline_report.append({
                "segment": f"sec_{idx:02d}_draw",
                "section_id": sec["id"],
                "start_s": round(t_cursor, 3),
                "dur_s": round(sub_dur, 3),
                "paper_normalized": use_norm,
                "neighbor_locked": bool(lock_ref),
                "audio_clean": (
                    {k: v for k, v in audio_clean.items() if k != "env_raw"}
                    if audio_clean else {"enabled": False}
                ),
                "exit_detection": exit_info,
            })
            t_cursor += sub_dur

            # Zoom-Out (exact u=1 alignment to crop_curr)
            zo_mkv = os.path.join(tmp, f"seg_{idx:02d}_zo.mkv")
            build_zoom_out_segment(
                curr_state, canvas_w, canvas_h, eff_crop_px, sub_last,
                args.zoom_out_frames, args.seam_out_frames, out_w, out_h, fps, zo_mkv,
                crop_ref_png=crop_curr,
            )
            segments.append(zo_mkv)
            zo_dur = args.zoom_out_frames / fps
            timeline_report.append({
                "segment": f"sec_{idx:02d}_zoom_out",
                "section_id": sec["id"],
                "start_s": round(t_cursor, 3),
                "dur_s": round(zo_dur, 3),
            })
            t_cursor += zo_dur

            if args.jitter_audit:
                zi_end_png = os.path.join(sec_tmp, "zi_end.png")
                zi_u1_png = os.path.join(sec_tmp, "zi_u1.png")
                zo_start_png = os.path.join(sec_tmp, "zo_start.png")
                extract_last_frame(zi_mkv, zi_end_png)
                zi_u1_idx = max(0, args.zoom_in_frames - args.seam_in_frames - 1)
                extract_frame_at_index(zi_mkv, zi_u1_idx, zi_u1_png)
                extract_first_frame(zo_mkv, zo_start_png)

                zi_u1_m = measure_pair_shift_and_ssim(zi_u1_png, crop_prev, out_w, out_h)
                zi_sub0_m = measure_pair_shift_and_ssim(zi_end_png, sub_first, out_w, out_h)
                stage_m = audit_stage_seam(sub_mkv, clip, sec_tmp, out_w, out_h, trim_frames)
                subN_zo_m = measure_pair_shift_and_ssim(sub_last, zo_start_png, out_w, out_h)
                zo_u1_m = measure_pair_shift_and_ssim(zo_start_png, crop_curr, out_w, out_h)
                drift_m = (
                    measure_neighbor_static_drift(sub_mkv, crop_prev, poly_pgm, out_w, out_h)
                    if poly_pgm else {"frame_to_frame_mae": None}
                )
                drift_raw_m = (
                    measure_neighbor_static_drift(clip, crop_prev, poly_pgm, out_w, out_h)
                    if (poly_pgm and lock_ref) else None
                )
                jitter_audit.append({
                    "order": idx,
                    "section_id": sec["id"],
                    "effective_crop_px": eff_crop_px,
                    "has_completed_neighbors": idx > 1,
                    "neighbor_locked": bool(lock_ref),
                    "zoom_in_u1_vs_crop_prev_shift_px": zi_u1_m["shift_px"],
                    "zoom_in_u1_vs_crop_prev_ssim": zi_u1_m["ssim_all"],
                    "zoom_in_end_vs_sub0_shift_px": zi_sub0_m["shift_px"],
                    "zoom_in_end_vs_sub0_ssim": zi_sub0_m["ssim_all"],
                    "stageA_end_vs_stageB_start_shift_px": stage_m["shift_px"] if stage_m else None,
                    "stageA_end_vs_stageB_start_ssim": stage_m["ssim_all"] if stage_m else None,
                    "subN_vs_zoom_out_start_shift_px": subN_zo_m["shift_px"],
                    "subN_vs_zoom_out_start_ssim": subN_zo_m["ssim_all"],
                    "zoom_out_u1_vs_crop_curr_shift_px": zo_u1_m["shift_px"],
                    "zoom_out_u1_vs_crop_curr_ssim": zo_u1_m["ssim_all"],
                    "neighbor_static_drift_mae": drift_m.get("frame_to_frame_mae"),
                    "neighbor_static_drift_vs_ref_mae": drift_m.get("vs_ref_mae"),
                    "neighbor_static_drift_mae_raw": drift_raw_m.get("frame_to_frame_mae") if drift_raw_m else None,
                    "unoccluded_neighbor_frac": drift_m.get("unoccluded_pixel_frac"),
                })

            # Overview hold
            hold_s = args.final_hold if idx == n_sec else args.mid_hold
            hold_frames = max(1, round(hold_s * fps))
            hold_mkv = os.path.join(tmp, f"seg_{idx:02d}_hold.mkv")
            build_hold_segment(curr_state, hold_frames, out_w, out_h, fps, hold_mkv)
            segments.append(hold_mkv)
            hold_dur = hold_frames / fps
            timeline_report.append({
                "segment": f"sec_{idx:02d}_overview_hold",
                "section_id": sec["id"],
                "start_s": round(t_cursor, 3),
                "dur_s": round(hold_dur, 3),
            })
            t_cursor += hold_dur

        # Concatenate all segments in one pass for exact A/V sync (+ optional Lyria background music)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        inputs_cmd = []
        filter_inputs = []
        for i, seg in enumerate(segments):
            inputs_cmd.extend(["-i", seg])
            filter_inputs.append(f"[{i}:v][{i}:a]")

        music_cfg = resolve_music_config(args)
        music_meta = None
        concat_filter = "".join(filter_inputs) + f"concat=n={len(segments)}:v=1:a=1[vout][aout]"
        audio_map = "[aout]"
        if music_cfg["enabled"]:
            out_abs = Path(args.output).resolve()
            music_meta = prepare_background_music(
                target_duration_s=t_cursor,
                out_dir=out_abs.parent,
                slug=out_abs.stem,
                music_cfg=music_cfg,
                sr=48000,
            )
            m_idx = len(segments)
            inputs_cmd.extend(["-i", music_meta["fitted_wav"]])
            if music_cfg["audio_mode"] == "music":
                audio_map = f"{m_idx}:a"
            else:
                concat_filter += (
                    f";[aout]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a_foley];"
                    f"[{m_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a_bg];"
                    f"[a_foley][a_bg]amix=inputs=2:duration=first:normalize=0,"
                    f"alimiter=limit=0.84:attack=5:release=50:level=disabled[afinal]"
                )
                audio_map = "[afinal]"

        run([
            "ffmpeg", "-y", "-v", "error",
            *inputs_cmd,
            "-filter_complex", concat_filter,
            "-map", "[vout]", "-map", audio_map,
            "-r", str(fps),
            "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            args.output,
        ])

    final_probe = probe_video(args.output)
    max_rgb_delta = max(
        (max(s["zoom_in_seam"]["max_abs_rgb_delta"], s["zoom_out_seam"]["max_abs_rgb_delta"]) for s in seam_audit),
        default=0,
    )
    midclip_max_delta = max(
        (s["midclip_max_paper_rgb_delta"] for s in seam_audit),
        default=0,
    )
    summary = {
        "output": args.output,
        "resolution": f"{final_probe['width']}x{final_probe['height']}",
        "fps": final_probe["fps"],
        "duration_s": round(final_probe["duration"], 3),
        "size_bytes": os.path.getsize(args.output),
        "sections_dir": args.sections_dir,
        "clips": args.clips,
        "target_paper_rgb": list(target_paper_rgb),
        "max_seam_paper_rgb_delta": max_rgb_delta,
        "midclip_max_paper_rgb_delta": midclip_max_delta,
        "seam_audit": seam_audit,
        "timeline": timeline_report,
    }
    if music_meta is not None:
        summary["music"] = music_meta
    if args.seam_audit:
        os.makedirs(os.path.dirname(os.path.abspath(args.seam_audit)), exist_ok=True)
        with open(args.seam_audit, "w") as f:
            json.dump({
                "output": args.output,
                "sections_dir": args.sections_dir,
                "target_paper_rgb": list(target_paper_rgb),
                "max_seam_paper_rgb_delta": max_rgb_delta,
                "midclip_max_paper_rgb_delta": midclip_max_delta,
                "sections": seam_audit,
            }, f, indent=2)
            f.write("\n")
    if args.jitter_audit:
        max_shift_mag = max(
            (max(
                math.hypot(*s["zoom_in_u1_vs_crop_prev_shift_px"]),
                math.hypot(*s["zoom_in_end_vs_sub0_shift_px"]),
                math.hypot(*(s["stageA_end_vs_stageB_start_shift_px"] or [0, 0])),
                math.hypot(*s["subN_vs_zoom_out_start_shift_px"]),
                math.hypot(*s["zoom_out_u1_vs_crop_curr_shift_px"]),
            ) for s in jitter_audit),
            default=0.0,
        )
        max_neighbor_drift = max(
            (s["neighbor_static_drift_mae"] for s in jitter_audit if s["neighbor_static_drift_mae"] is not None),
            default=0.0,
        )
        summary["max_seam_shift_mag_px"] = round(max_shift_mag, 3)
        summary["max_neighbor_static_drift_mae"] = round(max_neighbor_drift, 4)
        summary["jitter_audit"] = jitter_audit
        os.makedirs(os.path.dirname(os.path.abspath(args.jitter_audit)), exist_ok=True)
        with open(args.jitter_audit, "w") as f:
            json.dump({
                "output": args.output,
                "sections_dir": args.sections_dir,
                "neighbor_locked": bool(args.lock_neighbors),
                "max_seam_shift_mag_px": round(max_shift_mag, 3),
                "max_neighbor_static_drift_mae": round(max_neighbor_drift, 4),
                "sections": jitter_audit,
            }, f, indent=2)
            f.write("\n")
    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Composite zoomed sketchnote sub-videos with smooth transitions.")
    parser.add_argument("--stitch-stages", nargs=2, metavar=("STAGE_A", "STAGE_B"),
                        help="Utility mode: trim Stage A after hand exit and 3-frame xfade into Stage B.")
    parser.add_argument("--sections-dir", help="Directory containing sections_plan.json and state_00..0N.jpg")
    parser.add_argument("--clips", nargs="+", help="Ordered sub-video clips (1..N)")
    parser.add_argument("--output", "-o", required=True, help="Output MP4 path")
    parser.add_argument("--width", type=int, default=None, help="Output width (defaults to first clip width)")
    parser.add_argument("--height", type=int, default=None, help="Output height (defaults to first clip height)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--blank-hold", type=float, default=0.5)
    parser.add_argument("--zoom-in-frames", type=int, default=20)
    parser.add_argument("--zoom-out-frames", type=int, default=22)
    parser.add_argument("--mid-hold", type=float, default=0.45)
    parser.add_argument("--final-hold", type=float, default=1.5)
    parser.add_argument("--seam-in-frames", type=int, default=5)
    parser.add_argument("--seam-out-frames", type=int, default=6)
    parser.add_argument("--audio-fade", type=float, default=0.12)
    parser.add_argument("--ssim-thresh", type=float, default=0.985)
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--no-paper-norm", action="store_true")
    parser.add_argument("--no-audio-clean", action="store_true",
                        help="Disable video-synchronized spectral audio denoising & idle silence gating.")
    parser.add_argument("--lock-neighbors", action="store_true",
                        help="Lock unoccluded completed neighbor regions outside dilated poly_k to sec_0k_start.")
    parser.add_argument("--lock-dilate-px", type=int, default=14,
                        help="Dilation margin in 1080p pixels around active poly_k (default: 14).")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--seam-audit", default=None, help="Output JSON path for per-section paper RGB & SSIM seam audit.")
    parser.add_argument("--jitter-audit", default=None, help="Output JSON path for per-section seam pixel shift & neighbor drift audit.")
    add_music_args(parser)
    args = parser.parse_args()

    if args.stitch_stages:
        res = stitch_two_stage_clip(
            args.stitch_stages[0], args.stitch_stages[1], args.output,
            fps=args.fps, xfade_frames=3, audio_fade=args.audio_fade
        )
        print(json.dumps(res, indent=2))
        return

    if not args.sections_dir or not args.clips:
        parser.error("--sections-dir and --clips are required unless --stitch-stages is used.")
    composite_zoom_video(args)


if __name__ == "__main__":
    main()
