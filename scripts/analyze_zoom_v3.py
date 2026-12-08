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

"""Phase-3 dense contact sheet, zoom/margin audit, transition seam strips, and paper-tone delta analyzer.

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


def parse_rate(rate_str):
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(rate_str)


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
        f"[1:v]setsar=1,format=yuv444p,split[b1][b2];"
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


def sample_paper_tone(image_path, w=320, h=180):
    """Sample median paper RGB and luminance from bright low-chroma background pixels."""
    raw = subprocess.check_output([
        "ffmpeg", "-v", "quiet", "-i", image_path,
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    rs, gs, bs = [], [], []
    # Sample on a grid skipping very outer 2px border
    for y in range(2, h - 2, 2):
        row_off = y * w
        for x in range(2, w - 2, 2):
            i = (row_off + x) * 3
            r, g, b = raw[i], raw[i + 1], raw[i + 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            chroma = max(r, g, b) - min(r, g, b)
            # Cream paper can have chroma up to ~30; bright markers/ink are darker or higher chroma
            if lum >= 185.0 and chroma <= 45:
                rs.append(r)
                gs.append(g)
                bs.append(b)
    if len(rs) < 20:
        # Relax luminance threshold slightly for darker shadows/frames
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
    return {"max_channel": max(dr, dg, db), "euclid": euclid, "drgb": [rgb_a[0] - rgb_b[0], rgb_a[1] - rgb_b[1], rgb_a[2] - rgb_b[2]]}


def frame_chroma_fraction(image_path, w=160, h=90):
    """Fraction of pixels with notable chroma (> 36), used to detect Stage A B&W -> Stage B Color seam."""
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
        # Check cleaned stageA or raw stageA duration
        for a_name in ("stageA_clean.mp4", "stageA.mp4"):
            a_path = os.path.join(clip_dir, a_name)
            if os.path.exists(a_path):
                try:
                    out = subprocess.check_output([
                        "ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", a_path
                    ]).decode()
                    dur_a = float(json.loads(out)["format"]["duration"])
                    if 1.5 <= dur_a < draw_dur_s - 1.0:
                        return round(draw_start_s + dur_a - 0.125, 3), f"probe_{a_name}"
                except Exception:
                    pass

    # Fallback: scan draw segment at 0.25s intervals for sharp chroma rise (excluding hand skin)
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
            # Look for largest sustained chroma jump between early baseline and later frames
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
    """Assemble rows of equal-length image lists into one contact sheet PNG."""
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
        if crop and len(crop) == 4:
            cx, cy, cw, ch = [float(v) for v in crop]
            cw_frac = round(cw / canvas_w, 4)
            zoom_factor = round(canvas_w / max(1.0, cw), 3)
            if zoom_factor < min_zoom:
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
        description="Phase-3 dense video audit: 6x6 contact sheet, zoom/margin check, seam strips & paper-tone deltas."
    )
    parser.add_argument("video", help="Path to generated video file")
    parser.add_argument("ref_img", help="Path to reference sketchnote image")
    parser.add_argument("sections_plan", help="Path to sections_plan.json")
    parser.add_argument("report_dir", help="Output report directory")
    parser.add_argument("--sections-dir", default=None, help="Directory with state_00..0N.jpg and sections_overlay.jpg")
    parser.add_argument("--meta", default=None, help="Optional composite meta.json path for exact seam timestamps")
    parser.add_argument("--blank", default=None, help="Optional blank canvas image path")
    args = parser.parse_args()

    video = args.video
    ref_img = args.ref_img
    sections_plan_path = args.sections_plan
    report_dir = args.report_dir
    sections_dir = args.sections_dir or os.path.dirname(os.path.abspath(sections_plan_path))
    frames_dir = os.path.join(report_dir, "frames")
    seams_dir = os.path.join(report_dir, "seams")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(seams_dir, exist_ok=True)

    with open(os.path.join(report_dir, "probe.json")) as f:
        probe = json.load(f)
    with open(os.path.join(report_dir, "ref_probe.json")) as f:
        ref_probe = json.load(f)
    with open(sections_plan_path) as f:
        sections_plan = json.load(f)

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

    first_vs_blank = compare_frame(os.path.join(report_dir, "frame_first.png"), blank_img, ref_w, ref_h) if blank_img else None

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

    # 4. Seam Strips & Programmatic Paper-Tone Delta Audit (using meta.json)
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

    if meta_path and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        timeline = meta.get("timeline", [])
        clips = meta.get("clips", [])

        zi_rows, stage_rows, zo_rows, hold_rows = [], [], [], []
        offsets_6 = [-0.25, -0.125, -0.042, 0.0, 0.083, 0.25]

        # Group timeline entries by section index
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

            # A. zoom_in_end seam
            if "zoom_in" in ev and "draw" in ev:
                t_zi_end = ev["draw"]["start_s"]
                row = []
                for idx_o, off in enumerate(offsets_6):
                    p = os.path.join(sec_dir, f"zi_{idx_o}.png")
                    extract_frame(video, t_zi_end + off, p, max_ts=safe_end)
                    row.append(p)
                zi_rows.append(row)
                tone_before = sample_paper_tone(row[2])  # -0.042s (end of zoom_in)
                tone_after = sample_paper_tone(row[3])   # 0.0s (start of draw)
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
                tone_before = sample_paper_tone(row[1])  # -0.125s
                tone_after = sample_paper_tone(row[4])   # +0.083s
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

            # C. zoom_out_start seam + hand/content match vs cropped state_0k
            if "zoom_out" in ev:
                t_zo_start = ev["zoom_out"]["start_s"]
                row = []
                for idx_o, off in enumerate(offsets_6):
                    p = os.path.join(sec_dir, f"zo_{idx_o}.png")
                    extract_frame(video, t_zo_start + off, p, max_ts=safe_end)
                    row.append(p)
                zo_rows.append(row)
                tone_before = sample_paper_tone(row[2])  # -0.042s (last draw frame)
                tone_after = sample_paper_tone(row[4])   # +0.083s (zoom out)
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
                hold_ssim = compare_frame(row[2], state_k_img, ref_w, ref_h)["ssim_all"] if os.path.exists(state_k_img) else None
                sec_report["overview_hold"] = {
                    "start_s": round(t_hs, 3),
                    "dur_s": round(h_dur, 3),
                    "hold_vs_state_ssim": hold_ssim,
                }

            seam_audit["sections"].append(sec_report)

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

    metrics = {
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
        "pre_drawn_red_flag": (
            first_vs_blank["ssim_all"] < 0.96 if first_vs_blank is not None else first_metrics["ssim_all"] > 0.85
        ),
        "last_vs_ref_ssim": last_metrics["ssim_all"],
        "last_vs_ref_ssim_y": last_metrics["ssim_y"],
        "last_vs_ref_psnr": last_metrics["psnr_avg"],
        "zoom_audit": zoom_audit,
        "seam_audit": seam_audit,
        "ssim_progression": progression,
    }

    with open(os.path.join(report_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [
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
        + (" [RED FLAG: PRE-DRAWN OR BLANK MISMATCH]" if metrics["pre_drawn_red_flag"] else ""),
        f"last_vs_ref_ssim:  {metrics['last_vs_ref_ssim']} (Y={metrics['last_vs_ref_ssim_y']}, PSNR={metrics['last_vs_ref_psnr']})",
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
    for sr in seam_audit["sections"]:
        zi = sr.get("zoom_in_end", {})
        st = sr.get("stage_seam", {})
        zo = sr.get("zoom_out_start", {})
        hd = sr.get("overview_hold", {})
        lines.append(
            f"  [{sr['section_id']}] "
            f"zi_end@{zi.get('t_seam')}s(dRGB={zi.get('seam_delta_max')},vsRef={zi.get('vs_ref_paper_delta_max')}) | "
            f"stage@{st.get('t_seam')}s[{st.get('detection_source')}](dRGB={st.get('seam_delta_max')},vsRef={st.get('vs_ref_paper_delta_max')}) | "
            f"zo_start@{zo.get('t_seam')}s(dRGB={zo.get('seam_delta_max')},cropSSIM={zo.get('draw_last_vs_cropped_state_ssim')}) | "
            f"hold@{hd.get('start_s')}s(stateSSIM={hd.get('hold_vs_state_ssim')})"
        )

    with open(os.path.join(report_dir, "metrics.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
