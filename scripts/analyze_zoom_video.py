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

"""Extract 16 evenly spaced frames, build 4x4 contact sheet, compute SSIM/PSNR, and format section summary."""

import argparse
import json
import os
import re
import shutil
import subprocess

SSIM_RE = re.compile(r"SSIM Y:([0-9.]+).*?All:([0-9.]+) \(([^)]+)\)")
PSNR_RE = re.compile(r"PSNR y:([0-9.inf]+).*?average:([0-9.inf]+)")


def parse_rate(rate_str):
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(rate_str)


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


def main():
    parser = argparse.ArgumentParser(
        description="Extract 16 frames, stitch 4x4 contact sheet, compute SSIM/PSNR, and format section summary."
    )
    parser.add_argument("video", help="Path to generated video file")
    parser.add_argument("ref_img", help="Path to reference sketchnote image")
    parser.add_argument("sections_plan", help="Path to sections_plan.json")
    parser.add_argument("report_dir", help="Output report directory (must contain probe.json, ref_probe.json, frame_first.png, frame_last.png)")
    args = parser.parse_args()

    video = args.video
    ref_img = args.ref_img
    sections_plan_path = args.sections_plan
    report_dir = args.report_dir
    frames_dir = os.path.join(report_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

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

    fps = parse_rate(v_stream.get("avg_frame_rate")) or parse_rate(v_stream.get("r_frame_rate")) or 24.0
    duration = float(v_stream.get("duration") or probe.get("format", {}).get("duration") or 0.0)
    if duration <= 0.0:
        raise RuntimeError("Could not determine video duration from ffprobe")

    nb_frames = v_stream.get("nb_frames")
    size_bytes = int(probe.get("format", {}).get("size") or os.path.getsize(video))

    # Extract t_00 .. t_15 evenly from t=0 to final frame
    frame_dur = 1.0 / max(fps, 1.0)
    safe_end = max(0.0, duration - max(0.05, frame_dur * 1.1))
    timestamps = []
    for i in range(16):
        out_path = os.path.join(frames_dir, f"t_{i:02d}.png")
        if i == 0:
            ts = 0.0
            shutil.copyfile(os.path.join(report_dir, "frame_first.png"), out_path)
        elif i == 15:
            ts = duration
            shutil.copyfile(os.path.join(report_dir, "frame_last.png"), out_path)
        else:
            ts = round(i * safe_end / 15.0, 4)
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{ts:.4f}", "-i", video,
                "-frames:v", "1", out_path,
            ]
            subprocess.run(cmd, check=True)
            if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
                shutil.copyfile(os.path.join(report_dir, "frame_last.png"), out_path)
        timestamps.append(round(ts, 3))

    # Stitch 4x4 contact sheet (4 * 470 + 8*2 + 8*3 = 1920px wide)
    contact_sheet = os.path.join(report_dir, "contact_sheet.png")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-framerate", "1",
        "-start_number", "0",
        "-i", os.path.join(frames_dir, "t_%02d.png"),
        "-vf", "scale=470:-2,tile=4x4:padding=8:margin=8:color=0x262626",
        contact_sheet,
    ], check=True)

    first_metrics = compare_frame(os.path.join(report_dir, "frame_first.png"), ref_img, ref_w, ref_h)
    last_metrics = compare_frame(os.path.join(report_dir, "frame_last.png"), ref_img, ref_w, ref_h)

    progression = []
    for i in range(16):
        m = compare_frame(os.path.join(frames_dir, f"t_{i:02d}.png"), ref_img, ref_w, ref_h)
        progression.append({
            "frame": f"t_{i:02d}",
            "timestamp_sec": timestamps[i],
            "ssim_all": m["ssim_all"],
            "ssim_y": m["ssim_y"],
            "psnr_avg": m["psnr_avg"],
        })

    # Format expected section order summary from sections_plan.json
    if isinstance(sections_plan, list):
        sec_list = sections_plan
    else:
        sec_list = sections_plan.get("sections") or sections_plan.get("plan") or []

    sec_lines = []
    if sec_list:
        try:
            sec_list = sorted(sec_list, key=lambda s: int(s.get("order", 0)))
        except Exception:
            pass
        for idx, sec in enumerate(sec_list, start=1):
            order_num = sec.get("order", idx)
            sec_id = sec.get("id", f"sec_{idx:02d}")
            title = sec.get("title") or sec.get("name") or "(untitled)"
            desc = sec.get("description") or sec.get("summary") or ""
            crop = sec.get("crop_px")
            crop_str = f" | crop_px={crop}" if crop else ""
            desc_str = f" — {desc}" if desc else ""
            sec_lines.append(f"  {order_num}. [{sec_id}] {title}{crop_str}{desc_str}")
    else:
        sec_lines.append(json.dumps(sections_plan, indent=2))

    with open(os.path.join(report_dir, "expected_sections.txt"), "w") as f:
        f.write("\n".join(sec_lines) + "\n")

    metrics = {
        "video": os.path.abspath(video),
        "reference": os.path.abspath(ref_img),
        "sections_plan": os.path.abspath(sections_plan_path),
        "section_count": len(sec_list),
        "video_info": {
            "width": vid_w,
            "height": vid_h,
            "aspect_ratio": round(vid_w / vid_h, 4),
            "duration_sec": round(duration, 3),
            "fps": round(fps, 3),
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
        "pre_drawn_red_flag": first_metrics["ssim_all"] > 0.70,
        "last_vs_ref_ssim": last_metrics["ssim_all"],
        "last_vs_ref_ssim_y": last_metrics["ssim_y"],
        "last_vs_ref_psnr": last_metrics["psnr_avg"],
        "ssim_progression": progression,
    }

    with open(os.path.join(report_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        f"Video: {metrics['video']}",
        f"Reference: {metrics['reference']} ({ref_w}x{ref_h})",
        f"Sections Plan: {metrics['sections_plan']} ({metrics['section_count']} sections)",
        (
            f"Stream: {vid_w}x{vid_h}, {metrics['video_info']['duration_sec']}s, "
            f"{metrics['video_info']['fps']} fps, codec={metrics['video_info']['video_codec']}, "
            f"size={size_bytes} bytes"
        ),
        (
            f"Audio: {'yes' if metrics['video_info']['has_audio'] else 'NO'} "
            f"(codec={metrics['video_info']['audio_codec']}, "
            f"sr={metrics['video_info']['audio_sample_rate']}, "
            f"ch={metrics['video_info']['audio_channels']})"
        ),
        f"first_vs_ref_ssim: {metrics['first_vs_ref_ssim']} (Y={metrics['first_vs_ref_ssim_y']}, PSNR={metrics['first_vs_ref_psnr']})"
        + (" [RED FLAG > 0.70: PRE-DRAWN START?]" if metrics["pre_drawn_red_flag"] else ""),
        f"last_vs_ref_ssim:  {metrics['last_vs_ref_ssim']} (Y={metrics['last_vs_ref_ssim_y']}, PSNR={metrics['last_vs_ref_psnr']})",
        "SSIM progression (t_00..t_15 vs ref):",
    ]
    for item in progression:
        lines.append(
            f"  {item['frame']} ({item['timestamp_sec']:5.2f}s): ssim_all={item['ssim_all']:.5f} ssim_y={item['ssim_y']:.5f} psnr_avg={item['psnr_avg']}"
        )

    with open(os.path.join(report_dir, "metrics.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
