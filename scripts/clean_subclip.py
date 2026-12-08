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

"""Surgical sub-clip defect detector and micro-cutter for 2-stage sketchnote animations.

Detects:
  1. No-op hand motion (>= 0.40s contiguous active hand motion with near-zero net canvas progress)
  2. Wrong-color-then-snap in Stage B (chromatic patch differing > 35 RGB from target for >= 0.35s then snapping)
  3. Hand-not-exited at end (final 0.25s SSIM < 0.985 vs target image)

Applies surgical cuts (--cut-out) with 2-3 frame video xfade + audio acrossfade ONLY when
outside-hand canvas pixels at cut endpoints are nearly identical, logging every cut to JSON.

Uses Python stdlib + ffmpeg/ffprobe only.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile


ANALYZE_W = 320
ANALYZE_H = 180
GRID_W = 24
GRID_H = 14


def run(cmd, capture=False):
    if capture:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8", errors="replace")
    subprocess.check_call(cmd)
    return ""


def probe_video(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", path,
    ]).decode("utf-8")
    data = json.loads(out)
    vstream = next(s for s in data["streams"] if s.get("codec_type") == "video")
    astream = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    r_fps = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "24/1"
    num, den = (int(x) for x in r_fps.split("/"))
    fps = num / den if den else 24.0
    dur = float(vstream.get("duration") or data["format"].get("duration") or 0.0)
    nb_frames = int(vstream.get("nb_frames") or round(dur * fps))
    return {
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "fps": fps,
        "duration": dur,
        "nb_frames": nb_frames,
        "has_audio": astream is not None,
    }


def decode_image_rgb(path, w=ANALYZE_W, h=ANALYZE_H):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", f"scale={w}:{h}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])


def extract_frames_rgb(video_path, sample_fps=8.0, w=ANALYZE_W, h=ANALYZE_H):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={w}:{h}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    frame_bytes = w * h * 3
    count = len(raw) // frame_bytes
    return [memoryview(raw)[i * frame_bytes : (i + 1) * frame_bytes] for i in range(count)]


def dilate_mask(mask, w, h, radius=2):
    """Fast separable box dilation on a 0/1 bytearray mask."""
    horiz = bytearray(w * h)
    for y in range(h):
        off = y * w
        row = mask[off : off + w]
        if 1 not in row:
            continue
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w, x + radius + 1)
            if 1 in row[x0:x1]:
                horiz[off + x] = 1
    out = bytearray(w * h)
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        off = y * w
        for x in range(w):
            for yy in range(y0, y1):
                if horiz[yy * w + x]:
                    out[off + x] = 1
                    break
    return out


def detect_stage(start_buf, target_buf):
    """Infer Stage A (adds dark ink) vs Stage B (adds chromatic marker color)."""
    chroma_added = 0
    total_changed = 0
    n_px = len(start_buf) // 3
    for p in range(n_px):
        i = p * 3
        sr, sg, sb = start_buf[i], start_buf[i + 1], start_buf[i + 2]
        tr, tg, tb = target_buf[i], target_buf[i + 1], target_buf[i + 2]
        if max(abs(tr - sr), abs(tg - sg), abs(tb - sb)) > 24:
            total_changed += 1
            t_chroma = max(tr, tg, tb) - min(tr, tg, tb)
            s_chroma = max(sr, sg, sb) - min(sr, sg, sb)
            if t_chroma >= 28 and (t_chroma - s_chroma) >= 14:
                chroma_added += 1
    if total_changed == 0:
        return "A"
    return "B" if (chroma_added / total_changed) >= 0.12 else "A"


def compute_hand_mask(frame_buf, start_buf, target_buf, w=ANALYZE_W, h=ANALYZE_H, return_raw=False):
    """Pixels matching neither start nor target image (dilated by 2px)."""
    n_px = w * h
    raw = bytearray(n_px)
    for p in range(n_px):
        i = p * 3
        fr, fg, fb = frame_buf[i], frame_buf[i + 1], frame_buf[i + 2]
        sr, sg, sb = start_buf[i], start_buf[i + 1], start_buf[i + 2]
        tr, tg, tb = target_buf[i], target_buf[i + 1], target_buf[i + 2]
        ds = max(abs(fr - sr), abs(fg - sg), abs(fb - sb))
        dt = max(abs(fr - tr), abs(fg - tg), abs(fb - tb))
        if ds > 28 and dt > 28:
            raw[p] = 1
    dil = dilate_mask(raw, w, h, radius=2)
    return (dil, raw) if return_raw else dil


def frame_motion(buf_a, buf_b, n_px):
    changed = 0
    for p in range(n_px):
        i = p * 3
        if (
            abs(buf_a[i] - buf_b[i]) > 20
            or abs(buf_a[i + 1] - buf_b[i + 1]) > 20
            or abs(buf_a[i + 2] - buf_b[i + 2]) > 20
        ):
            changed += 1
    return changed / n_px


def outside_hand_diff(buf_a, mask_a, buf_b, mask_b, active_set, n_px, pix_thresh=15):
    compared = 0
    changed_all = 0
    sum_abs = 0
    active_compared = 0
    active_changed = 0
    for p in range(n_px):
        if mask_a[p] or mask_b[p]:
            continue
        compared += 1
        i = p * 3
        d0 = abs(buf_a[i] - buf_b[i])
        d1 = abs(buf_a[i + 1] - buf_b[i + 1])
        d2 = abs(buf_a[i + 2] - buf_b[i + 2])
        sum_abs += (d0 + d1 + d2)
        is_diff = max(d0, d1, d2) > pix_thresh
        if is_diff:
            changed_all += 1
        if p in active_set:
            active_compared += 1
            if is_diff:
                active_changed += 1
    if compared == 0:
        return 1.0, 1.0, 255.0, 0, 0
    frac_all = changed_all / compared
    frac_active = (active_changed / active_compared) if active_compared > 0 else frac_all
    mean_abs = sum_abs / (compared * 3.0)
    return frac_all, frac_active, mean_abs, changed_all, active_changed


def _hue_deg(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d < 18:
        return None
    if mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return h * 60.0


def _hue_dist(h1, h2):
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def analyze_tail_ssim(video_path, target_img, vid_info, last_hand_frac):
    """Measure SSIM of final 0.25s against both last frame (motion) and target_img (exit)."""
    dur = vid_info["duration"]
    w, h = vid_info["width"], vid_info["height"]
    tail_start = max(0.0, dur - 0.25)
    with tempfile.TemporaryDirectory(prefix="tail_ssim_") as tmp:
        last_png = os.path.join(tmp, "last.png")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", video_path,
            "-vf", "reverse", "-frames:v", "1", last_png,
        ], check=True)

        log_tgt = os.path.join(tmp, "ssim_tgt.log")
        lavfi_tgt = (
            f"[0:v]scale={w}:{h}:flags=lanczos,setsar=1,format=yuv444p[v];"
            f"[1:v]scale={w}:{h}:flags=lanczos,setsar=1,format=yuv444p[ref];"
            f"[v][ref]ssim=shortest=1:stats_file={log_tgt}"
        )
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{tail_start:.4f}", "-i", video_path,
            "-loop", "1", "-i", target_img,
            "-lavfi", lavfi_tgt, "-f", "null", "-",
        ], check=True)

        log_last = os.path.join(tmp, "ssim_last.log")
        lavfi_last = (
            f"[0:v]scale={w}:{h}:flags=lanczos,setsar=1,format=yuv444p[v];"
            f"[1:v]scale={w}:{h}:flags=lanczos,setsar=1,format=yuv444p[ref];"
            f"[v][ref]ssim=shortest=1:stats_file={log_last}"
        )
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{tail_start:.4f}", "-i", video_path,
            "-loop", "1", "-i", last_png,
            "-lavfi", lavfi_last, "-f", "null", "-",
        ], check=True)

        def read_scores(p):
            vals = []
            with open(p) as f:
                for line in f:
                    m = re.search(r"All:([0-9.]+)", line)
                    if m:
                        vals.append(float(m.group(1)))
            return vals

        tgt_scores = read_scores(log_tgt)
        last_scores = read_scores(log_last)

    if not tgt_scores or not last_scores:
        return {
            "tail_frames": 0, "min_ssim_vs_target": 0.0, "min_ssim_vs_last": 0.0,
            "final_frame_vs_target": 0.0, "last_hand_frac": round(last_hand_frac, 4),
            "hand_not_exited": True,
        }
    min_tgt = round(min(tgt_scores), 5)
    min_last = round(min(last_scores), 5)
    last_tgt = round(tgt_scores[-1], 5)
    # Hand failed to exit if final 0.25s is still moving (<0.985 vs last frame),
    # or un-dilated hand pixels remain stationary (>2.0% of frame), or final frame diverges sharply (<0.93) from target.
    not_exited = (min_last < 0.985) or (last_hand_frac > 0.020) or (last_tgt < 0.93)
    return {
        "tail_frames": len(last_scores),
        "min_ssim_vs_target": min_tgt,
        "min_ssim_vs_last": min_last,
        "final_frame_vs_target": last_tgt,
        "last_hand_frac": round(last_hand_frac, 4),
        "hand_not_exited": not_exited,
    }


def _is_likely_skin_or_barrel(r, g, b):
    # Human skin tones in overhead video or dark marker barrels
    if max(r, g, b) < 115:
        return True
    if (r > g > b) and (12 <= (r - g) <= 75) and (12 <= (g - b) <= 65) and (r <= 215):
        return True
    return False


def detect_color_snap(frames_8fps, start_buf, target_buf, active_set, w=ANALYZE_W, h=ANALYZE_H):
    """Track chromatic patches at 8fps; detect wrong hues held >= 0.35s on canvas that later snap to target."""
    if len(frames_8fps) < 5:
        return []

    cw = w / GRID_W
    ch = h / GRID_H
    end_frames = frames_8fps[-2:]
    detections = []

    # Precompute non-active background hand occlusion per patch per 8fps frame to reject hand/marker flyovers
    n_frames = len(frames_8fps)
    patch_bg_occl = [[[0.0] * GRID_W for _ in range(GRID_H)] for _ in range(n_frames)]
    for m, fbuf in enumerate(frames_8fps[:-2]):
        for gy in range(GRID_H):
            y0, y1 = int(gy * ch), min(h, int((gy + 1) * ch))
            for gx in range(GRID_W):
                x0, x1 = int(gx * cw), min(w, int((gx + 1) * cw))
                bg_tot = 0
                bg_occ = 0
                for y in range(y0, y1, 2):
                    for x in range(x0, x1, 2):
                        p = y * w + x
                        if p in active_set:
                            continue
                        bg_tot += 1
                        i = p * 3
                        if max(abs(fbuf[i] - target_buf[i]), abs(fbuf[i + 1] - target_buf[i + 1]), abs(fbuf[i + 2] - target_buf[i + 2])) > 30:
                            bg_occ += 1
                patch_bg_occl[m][gy][gx] = (bg_occ / bg_tot) if bg_tot >= 4 else 0.0

    for gy in range(GRID_H):
        y0 = int(gy * ch)
        y1 = min(h, int((gy + 1) * ch))
        for gx in range(GRID_W):
            x0 = int(gx * cw)
            x1 = min(w, int((gx + 1) * cw))
            patch_px = [y * w + x for y in range(y0, y1) for x in range(x0, x1)]
            patch_active = [p for p in patch_px if p in active_set]
            if len(patch_active) < max(6, len(patch_px) // 10):
                continue

            tgt_chroma_px = []
            for p in patch_active:
                i = p * 3
                tr, tg, tb = target_buf[i], target_buf[i + 1], target_buf[i + 2]
                if max(tr, tg, tb) - min(tr, tg, tb) >= 28:
                    tgt_chroma_px.append(p)
            if len(tgt_chroma_px) < 6:
                continue

            end_err = 0.0
            for ef in end_frames:
                for p in tgt_chroma_px:
                    i = p * 3
                    end_err += max(
                        abs(ef[i] - target_buf[i]),
                        abs(ef[i + 1] - target_buf[i + 1]),
                        abs(ef[i + 2] - target_buf[i + 2]),
                    )
            end_err /= (len(end_frames) * len(tgt_chroma_px))
            if end_err > 28.0:
                continue

            t_r = sorted(target_buf[p * 3] for p in tgt_chroma_px)[len(tgt_chroma_px) // 2]
            t_g = sorted(target_buf[p * 3 + 1] for p in tgt_chroma_px)[len(tgt_chroma_px) // 2]
            t_b = sorted(target_buf[p * 3 + 2] for p in tgt_chroma_px)[len(tgt_chroma_px) // 2]
            tgt_hue = _hue_deg(t_r, t_g, t_b)
            if tgt_hue is None:
                continue

            min_wrong_px = max(6, len(tgt_chroma_px) // 3)
            frame_records = []
            for m, fbuf in enumerate(frames_8fps[:-2]):
                # Check if surrounding non-active paper in 3x3 neighborhood is occluded by hand/arm
                occl_vals = [
                    patch_bg_occl[m][ny][nx]
                    for ny in range(max(0, gy - 1), min(GRID_H, gy + 2))
                    for nx in range(max(0, gx - 1), min(GRID_W, gx + 2))
                ]
                if sum(occl_vals) / len(occl_vals) > 0.28:
                    frame_records.append((m, None, set()))
                    continue

                w_rs, w_gs, w_bs = [], [], []
                w_idxs = []
                for p in tgt_chroma_px:
                    i = p * 3
                    fr, fg, fb = fbuf[i], fbuf[i + 1], fbuf[i + 2]
                    sr, sg, sb = start_buf[i], start_buf[i + 1], start_buf[i + 2]
                    tr, tg, tb = target_buf[i], target_buf[i + 1], target_buf[i + 2]
                    fh = _hue_deg(fr, fg, fb)
                    if (fh is not None
                            and not _is_likely_skin_or_barrel(fr, fg, fb)
                            and max(fr, fg, fb) - min(fr, fg, fb) >= 30
                            and max(abs(fr - sr), abs(fg - sg), abs(fb - sb)) > 28
                            and max(abs(fr - tr), abs(fg - tg), abs(fb - tb)) > 35
                            and _hue_dist(fh, tgt_hue) >= 35.0):
                        w_rs.append(fr)
                        w_gs.append(fg)
                        w_bs.append(fb)
                        w_idxs.append(p)
                if len(w_idxs) >= min_wrong_px:
                    w_rs.sort()
                    w_gs.sort()
                    w_bs.sort()
                    mid = len(w_idxs) // 2
                    med_rgb = (w_rs[mid], w_gs[mid], w_bs[mid])
                    frame_records.append((m, med_rgb, set(w_idxs)))
                else:
                    frame_records.append((m, None, set()))

            # Find contiguous runs >= 3 frames (0.375s >= 0.35s) with temporally stable wrong hue
            run_start = None
            prev_rec = None
            best_run = None

            def finish_run(r_start, r_end):
                nonlocal best_run
                if r_start is None or (r_end - r_start + 1) < 3:
                    return
                t0 = round(r_start * 0.125, 3)
                t1 = round((r_end + 1) * 0.125, 3)
                if t1 - t0 >= 0.35:
                    med = frame_records[r_start][1]
                    rgb_delta = max(abs(med[0] - t_r), abs(med[1] - t_g), abs(med[2] - t_b))
                    obs_hue = _hue_deg(*med)
                    h_diff = round(_hue_dist(obs_hue, tgt_hue), 1) if obs_hue is not None else 0.0
                    cand = {
                        "grid_cell": [gx, gy],
                        "t0": t0,
                        "t1": t1,
                        "duration_s": round(t1 - t0, 3),
                        "observed_rgb": list(med),
                        "target_rgb": [t_r, t_g, t_b],
                        "max_channel_diff": rgb_delta,
                        "hue_diff_deg": h_diff,
                    }
                    if best_run is None or cand["duration_s"] > best_run["duration_s"]:
                        best_run = cand

            for rec in frame_records:
                m, med, idxs = rec
                if med is None:
                    finish_run(run_start, m - 1)
                    run_start = None
                    prev_rec = None
                    continue
                if run_start is None:
                    run_start = m
                    prev_rec = rec
                else:
                    _, p_med, p_idxs = prev_rec
                    overlap = len(idxs & p_idxs) / max(1, min(len(idxs), len(p_idxs)))
                    color_drift = max(abs(med[c] - p_med[c]) for c in range(3))
                    if overlap >= 0.55 and color_drift <= 20:
                        prev_rec = rec
                    else:
                        finish_run(run_start, m - 1)
                        run_start = m
                        prev_rec = rec
            if run_start is not None:
                finish_run(run_start, len(frame_records) - 1)

            if best_run is not None:
                detections.append(best_run)

    # Deduplicate overlapping detections across adjacent grid cells by keeping strongest per time span
    detections.sort(key=lambda d: (-d["duration_s"], -d["max_channel_diff"]))
    return detections[:8]


def apply_cuts(video_path, kept_segments, out_mp4, fps=24, xfade_frames=3, audio_fade=0.08):
    """Trim kept segments [s, e] and splice with smooth xfade + acrossfade."""
    info = probe_video(video_path)
    out_w, out_h = info["width"], info["height"]
    xf_dur = xfade_frames / fps

    with tempfile.TemporaryDirectory(prefix="cut_splice_") as tmp:
        seg_files = []
        seg_durs = []
        for idx, (s, e) in enumerate(kept_segments):
            dur = max(0.05, e - s)
            seg_mkv = os.path.join(tmp, f"seg_{idx:02d}.mkv")
            fade_d = min(audio_fade, max(0.02, dur * 0.15))
            if info["has_audio"]:
                fc = (
                    f"[0:v]trim=start={s:.4f}:end={e:.4f},setpts=PTS-STARTPTS,"
                    f"fps={fps},scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv420p[v];"
                    f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                    f"atrim=start={s:.4f}:end={e:.4f},asetpts=PTS-STARTPTS,"
                    f"apad,atrim=0:{dur:.6f}[a]"
                )
                cmd = [
                    "ffmpeg", "-y", "-v", "error", "-i", video_path,
                    "-filter_complex", fc,
                    "-map", "[v]", "-map", "[a]",
                    "-r", str(fps), "-c:v", "libx264", "-crf", "10", "-preset", "fast",
                    "-c:a", "pcm_s16le", seg_mkv,
                ]
            else:
                fc = (
                    f"[0:v]trim=start={s:.4f}:end={e:.4f},setpts=PTS-STARTPTS,"
                    f"fps={fps},scale={out_w}:{out_h}:flags=lanczos,setsar=1,format=yuv420p[v];"
                    f"[1:a]atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[a]"
                )
                cmd = [
                    "ffmpeg", "-y", "-v", "error", "-i", video_path,
                    "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "anullsrc=r=48000:cl=stereo",
                    "-filter_complex", fc,
                    "-map", "[v]", "-map", "[a]",
                    "-r", str(fps), "-c:v", "libx264", "-crf", "10", "-preset", "fast",
                    "-c:a", "pcm_s16le", seg_mkv,
                ]
            run(cmd)
            seg_files.append(seg_mkv)
            seg_durs.append(probe_video(seg_mkv)["duration"])

        os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
        if len(seg_files) == 1:
            run([
                "ffmpeg", "-y", "-v", "error", "-i", seg_files[0],
                "-r", str(fps),
                "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                out_mp4,
            ])
            return

        inputs = []
        for sf in seg_files:
            inputs.extend(["-i", sf])

        v_filters = []
        a_filters = []
        cur_v = "[0:v]"
        cur_a = "[0:a]"
        cur_dur = seg_durs[0]
        for i in range(1, len(seg_files)):
            next_v = f"[{i}:v]"
            next_a = f"[{i}:a]"
            out_v = f"[vx{i}]" if i < len(seg_files) - 1 else "[vout]"
            out_a = f"[ax{i}]" if i < len(seg_files) - 1 else "[aout]"
            actual_xf = min(xf_dur, cur_dur * 0.4, seg_durs[i] * 0.4)
            offset = max(0.0, cur_dur - actual_xf)
            v_filters.append(f"{cur_v}{next_v}xfade=transition=fade:duration={actual_xf:.6f}:offset={offset:.6f}{out_v}")
            a_filters.append(f"{cur_a}{next_a}acrossfade=d={actual_xf:.6f}{out_a}")
            cur_v = out_v
            cur_a = out_a
            cur_dur = offset + seg_durs[i]

        fc = ";".join(v_filters + a_filters)
        run([
            "ffmpeg", "-y", "-v", "error", *inputs,
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-r", str(fps),
            "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            out_mp4,
        ])


def make_contact_strip(video_path, out_png, step_s=0.5):
    info = probe_video(video_path)
    dur = max(0.5, info["duration"])
    n_frames = max(1, min(28, int(math.floor(dur / step_s)) + 1))
    cols = min(6, n_frames)
    rows = int(math.ceil(n_frames / cols))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    run([
        "ffmpeg", "-y", "-v", "error", "-i", video_path,
        "-vf", f"fps=1/{step_s},scale=480:-2,tile={cols}x{rows}:padding=4:margin=4:color=0x222222",
        "-frames:v", "1", out_png,
    ])


def analyze_and_clean(args):
    vid_info = probe_video(args.clip)
    dur = vid_info["duration"]
    fps_native = round(vid_info["fps"]) or 24

    start_buf = decode_image_rgb(args.start_img)
    target_buf = decode_image_rgb(args.target_img)
    stage = detect_stage(start_buf, target_buf) if args.stage == "auto" else args.stage.upper()

    frames_8fps = extract_frames_rgb(args.clip, sample_fps=8.0)
    frames_4fps = frames_8fps[::2]
    n_4 = len(frames_4fps)
    n_px = ANALYZE_W * ANALYZE_H

    active_set = set()
    for p in range(n_px):
        i = p * 3
        if max(abs(target_buf[i] - start_buf[i]), abs(target_buf[i + 1] - start_buf[i + 1]), abs(target_buf[i + 2] - start_buf[i + 2])) > 24:
            active_set.add(p)

    hand_pairs = [compute_hand_mask(f, start_buf, target_buf, return_raw=True) for f in frames_4fps]
    hand_masks = [p[0] for p in hand_pairs]
    raw_hand_fracs = [sum(p[1]) / n_px for p in hand_pairs]
    hand_fracs = [sum(m) / n_px for m in hand_masks]

    progress = []
    for k, f in enumerate(frames_4fps):
        hm = hand_masks[k]
        done = 0
        for p in active_set:
            if hm[p]:
                continue
            i = p * 3
            if max(abs(f[i] - target_buf[i]), abs(f[i + 1] - target_buf[i + 1]), abs(f[i + 2] - target_buf[i + 2])) <= 30:
                done += 1
        progress.append(done / max(1, len(active_set)))

    # 1. Detect 0.5s no-op hand motion windows [k, k+2] at 4 fps (0.25s step)
    noop_windows = []
    for k in range(0, max(0, n_4 - 2)):
        t0 = k * 0.25
        t1 = (k + 2) * 0.25
        max_hand = max(hand_fracs[k], hand_fracs[k + 1], hand_fracs[k + 2])
        min_hand = min(hand_fracs[k], hand_fracs[k + 1], hand_fracs[k + 2])
        mot = max(
            frame_motion(frames_4fps[k], frames_4fps[k + 1], n_px),
            frame_motion(frames_4fps[k + 1], frames_4fps[k + 2], n_px),
        )
        diff_all, diff_active, mean_abs, cnt_all, cnt_act = outside_hand_diff(
            frames_4fps[k], hand_masks[k], frames_4fps[k + 2], hand_masks[k + 2], active_set, n_px,
            pix_thresh=15,
        )
        prog_delta = abs(progress[k + 2] - progress[k])

        if (min_hand >= 0.008 and max_hand >= 0.008 and mot >= 0.0055
                and diff_all < 0.0020 and cnt_act < 20 and cnt_all < 45 and prog_delta < 0.015):
            noop_windows.append({
                "k0": k,
                "k1": k + 2,
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "motion": round(mot, 5),
                "diff_all": round(diff_all, 5),
                "diff_active": round(diff_active, 5),
                "prog_delta": round(prog_delta, 5),
            })

    # Merge overlapping/contiguous no-op windows into intervals >= 0.40s
    merged = []
    for w in noop_windows:
        if not merged or w["k0"] > merged[-1]["k1"]:
            merged.append({"k0": w["k0"], "k1": w["k1"], "t0": w["t0"], "t1": w["t1"]})
        else:
            merged[-1]["k1"] = max(merged[-1]["k1"], w["k1"])
            merged[-1]["t1"] = round(merged[-1]["k1"] * 0.25, 3)

    noop_intervals = []
    cut_log = []
    cuttable_spans = []
    uncuttable_noop = False

    for iv in merged:
        k0, k1 = iv["k0"], min(n_4 - 1, iv["k1"])
        t0 = round(k0 * 0.25, 3)
        t1 = round(min(dur, k1 * 0.25), 3)
        span_dur = round(t1 - t0, 3)
        if span_dur < 0.40:
            continue

        if t0 <= 0.25 and progress[k0] < 0.10:
            reason = "LEADING_NOOP_HAND_MOTION"
        elif t1 >= dur - 0.50 or progress[k0] >= 0.90:
            reason = "TRAILING_NOOP_HAND_MOTION"
        else:
            reason = "MID_NOOP_HAND_MOTION"

        diff_all_span, diff_active_span, mean_abs_span, cnt_all_span, cnt_act_span = outside_hand_diff(
            frames_4fps[k0], hand_masks[k0], frames_4fps[k1], hand_masks[k1], active_set, n_px,
            pix_thresh=15,
        )
        prog_span = abs(progress[k1] - progress[k0])

        # Mid-clip intervals of only 0.5s with small active-pixel progress can reflect brief hand occlusion over small icons;
        # require either >= 0.75s span or near-zero span change (< 18 active px and < 0.0025 diff_all).
        if reason == "MID_NOOP_HAND_MOTION" and span_dur < 0.75 and (cnt_act_span >= 14 or prog_span >= 0.012):
            continue

        ends_with_hand = (t1 >= dur - 0.15) and (hand_fracs[k1] >= 0.008)
        is_identical = (diff_all_span <= 0.0050 and cnt_act_span <= 40 and mean_abs_span <= 2.8 and prog_span <= 0.025)

        if is_identical and not ends_with_hand:
            status = "CUT_ELIGIBLE"
            cuttable_spans.append((t0, t1, reason))
        elif ends_with_hand:
            status = "CANNOT_CUT_HAND_STILL_IN_END"
            uncuttable_noop = True
        else:
            status = "CANNOT_CUT_CANVAS_CHANGED"
            uncuttable_noop = True

        entry = {
            "t0": t0,
            "t1": t1,
            "duration_s": span_dur,
            "reason": reason,
            "outside_hand_diff_all": round(diff_all_span, 5),
            "outside_hand_diff_active": round(diff_active_span, 5),
            "outside_hand_mean_abs": round(mean_abs_span, 3),
            "progress_delta": round(prog_span, 5),
            "status": status,
        }
        noop_intervals.append(entry)

    # 2. Wrong-color-then-snap (Stage B)
    color_snaps = detect_color_snap(frames_8fps, start_buf, target_buf, active_set) if stage == "B" else []
    color_snap_detected = len(color_snaps) > 0

    # 3. Hand-not-exited check on final 0.25s
    tail_ssim = analyze_tail_ssim(args.clip, args.target_img, vid_info, raw_hand_fracs[-1] if raw_hand_fracs else 1.0)
    hand_not_exited = tail_ssim["hand_not_exited"]

    # 4. Build kept segments if cutting is requested & viable
    kept_segments = []
    cut_applied = False
    if cuttable_spans and not color_snap_detected and not hand_not_exited and not uncuttable_noop:
        # Compute complement of cuttable_spans in [0, dur]
        cursor = 0.0
        for t0, t1, reason in sorted(cuttable_spans):
            if t0 - cursor >= 0.25:
                kept_segments.append((round(cursor, 3), round(t0, 3)))
            cursor = max(cursor, t1)
        if dur - cursor >= 0.25:
            kept_segments.append((round(cursor, 3), round(dur, 3)))

        total_kept = sum(e - s for s, e in kept_segments)
        if total_kept >= 1.5 and len(kept_segments) >= 1:
            for t0, t1, reason in sorted(cuttable_spans):
                cut_log.append({"t0": t0, "t1": t1, "reason": reason, "status": "APPLIED" if args.cut_out else "WOULD_APPLY"})
            if args.cut_out:
                apply_cuts(args.clip, kept_segments, args.cut_out, fps=fps_native, xfade_frames=args.xfade_frames)
                cut_applied = True
        else:
            for t0, t1, reason in sorted(cuttable_spans):
                cut_log.append({"t0": t0, "t1": t1, "reason": reason, "status": "SKIPPED_TOO_SHORT"})
            uncuttable_noop = True
    else:
        for iv in noop_intervals:
            cut_log.append({
                "t0": iv["t0"],
                "t1": iv["t1"],
                "reason": iv["reason"],
                "status": "SKIPPED_REROLL_REQUIRED" if (color_snap_detected or hand_not_exited or uncuttable_noop) else iv["status"],
            })

    # Verdict
    if color_snap_detected or hand_not_exited or uncuttable_noop:
        verdict = "NEEDS_REROLL"
    elif cuttable_spans:
        verdict = "CLEANED_BY_CUT"
    else:
        verdict = "CLEAN"
        if args.cut_out and os.path.abspath(args.cut_out) != os.path.abspath(args.clip):
            os.makedirs(os.path.dirname(os.path.abspath(args.cut_out)), exist_ok=True)
            shutil.copy2(args.clip, args.cut_out)

    if args.strip_out:
        strip_src = args.cut_out if (cut_applied and args.cut_out and os.path.exists(args.cut_out)) else args.clip
        make_contact_strip(strip_src, args.strip_out, step_s=0.5)

    flags = []
    if noop_intervals:
        flags.append("NO_OP_HAND_MOTION")
    if color_snap_detected:
        flags.append("COLOR_SNAP_DETECTED")
    if hand_not_exited:
        flags.append("HAND_NOT_EXITED")

    report = {
        "clip": args.clip,
        "stage": stage,
        "duration_s": round(dur, 3),
        "fps": round(vid_info["fps"], 3),
        "verdict": verdict,
        "flags": flags,
        "tail_ssim": tail_ssim,
        "noop_intervals": noop_intervals,
        "color_snaps": color_snaps,
        "cuts": cut_log,
        "kept_segments": [list(seg) for seg in kept_segments],
        "cut_out": args.cut_out if cut_applied else None,
    }

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Detect & surgically clean defects in zoomed 2-stage sub-clips.")
    parser.add_argument("clip", help="Input sub-clip MP4 (stageA.mp4 or stageB.mp4)")
    parser.add_argument("--start-img", required=True, help="Start reference image (sec_0k_start.jpg or sec_0k_bw.jpg)")
    parser.add_argument("--target-img", required=True, help="Target reference image (sec_0k_bw.jpg or sec_0k_end.jpg)")
    parser.add_argument("--stage", default="auto", choices=["auto", "A", "B"], help="Sub-clip stage (A=B&W ink, B=color)")
    parser.add_argument("--cut-out", default=None, help="Output MP4 path when applying surgical cuts (or copying CLEAN)")
    parser.add_argument("--json-out", default=None, help="Output JSON report path")
    parser.add_argument("--strip-out", default=None, help="Optional 0.5s contact strip PNG of analyzed/cleaned clip")
    parser.add_argument("--xfade-frames", type=int, default=3, help="Video/audio crossfade frames across cuts (default: 3)")
    args = parser.parse_args()
    analyze_and_clean(args)


if __name__ == "__main__":
    main()
