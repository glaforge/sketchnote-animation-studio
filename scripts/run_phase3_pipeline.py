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

"""Phase-3 2-stage sub-clip generation, surgical cleanup, micro-audit, re-roll, and compositing pipeline.

Uses Python stdlib + ffmpeg/ffprobe + gemini-api CLI only.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from generate_music import add_music_args


MICRO_AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "no_op_air_coloring": {"type": "boolean"},
        "no_op_span": {"type": "string"},
        "wrong_color_then_snap": {"type": "boolean"},
        "wrong_color_detail": {"type": "string"},
        "marker_barrel_hue_mismatch": {"type": "boolean"},
        "marker_mismatch_detail": {"type": "string"},
        "logical_title_first_order": {"type": "boolean"},
        "order_detail": {"type": "string"},
        "hand_exited_cleanly": {"type": "boolean"},
        "pass_audit": {"type": "boolean"},
        "reroll_hint": {"type": "string"},
    },
    "required": [
        "no_op_air_coloring",
        "wrong_color_then_snap",
        "marker_barrel_hue_mismatch",
        "logical_title_first_order",
        "hand_exited_cleanly",
        "pass_audit",
        "reroll_hint",
    ],
}


def load_section_prompts(prompts_path, sections):
    with open(prompts_path) as f:
        data = json.load(f)

    by_id = {}
    items = data.get("sections") if isinstance(data, dict) and "sections" in data else data
    if isinstance(items, list):
        for idx, item in enumerate(items, start=1):
            sid = item.get("id") or item.get("section_id") or f"order_{item.get('order', idx)}"
            by_id[sid] = item
            if "order" in item:
                by_id[f"order_{item['order']}"] = item
    elif isinstance(items, dict):
        for k, v in items.items():
            if isinstance(v, dict):
                by_id[k] = v

    resolved = {}
    for sec in sections:
        sid = sec["id"]
        order = sec["order"]
        entry = by_id.get(sid) or by_id.get(f"sec_{order:02d}") or by_id.get(f"order_{order}")
        if not entry:
            raise KeyError(f"Missing prompt entry for section {order} ({sid}) in {prompts_path}")
        dur_default = str(entry.get("duration") or "6s")
        if not dur_default.endswith("s"):
            dur_default += "s"
        dur_a = str(entry.get("duration_stageA") or entry.get("stageA_duration") or dur_default)
        dur_b = str(entry.get("duration_stageB") or entry.get("stageB_duration") or dur_default)
        if not dur_a.endswith("s"):
            dur_a += "s"
        if not dur_b.endswith("s"):
            dur_b += "s"
        resolved[order] = {
            "stageA_prompt": entry["stageA_prompt"].strip(),
            "stageB_prompt": entry["stageB_prompt"].strip(),
            "stageA_duration": dur_a if dur_a in ("5s", "6s", "7s", "8s") else "6s",
            "stageB_duration": dur_b if dur_b in ("5s", "6s", "7s", "8s") else "6s",
        }
    return resolved


def generate_omni_clip(prompt, start_img, target_img, duration, out_mp4, meta_json, aspect_ratio="16:9"):
    body = json.dumps({
        "response_format": {
            "type": "video",
            "aspect_ratio": aspect_ratio,
            "resolution": "1080p",
            "duration": duration,
        }
    })
    cmd = [
        "gemini-api", "video", prompt,
        "-m", "gemini-omni-1.2-flash",
        "-i", start_img,
        "-i", target_img,
        "--body", body,
        "--out", out_mp4,
        "-o", "json",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    raw = subprocess.check_output(cmd, stderr=subprocess.PIPE).decode("utf-8", errors="replace")
    with open(meta_json, "w") as f:
        f.write(raw)
        if not raw.endswith("\n"):
            f.write("\n")
    return json.loads(raw)


def run_clean_subclip(clip_path, start_img, target_img, stage, cut_out, json_out, strip_out):
    cmd = [
        "python3", "scripts/clean_subclip.py", clip_path,
        "--start-img", start_img,
        "--target-img", target_img,
        "--stage", stage,
        "--cut-out", cut_out,
        "--json-out", json_out,
        "--strip-out", strip_out,
    ]
    raw = subprocess.check_output(cmd).decode("utf-8")
    return json.loads(raw)


def run_gemini_micro_audit(clip_path, start_img, target_img, stage, section_title, out_json, audit_model="gemini-4-neon"):
    prompt = (
        f"Micro-audit this Stage-{stage} zoomed sketchnote animation clip for section '{section_title}'.\n"
        "Input 1 is the video clip. Input 2 is the exact starting image. Input 3 is the exact target end image.\n"
        "Check strictly for these defects:\n"
        "1. no_op_air_coloring: True if there is any >= 0.4s span where the hand moves/scribbles/hovers over the canvas "
        "without actually adding visible ink or color (leading, mid-clip, or trailing air-drawing/air-coloring).\n"
        "2. wrong_color_then_snap: True if any element is colored in a wrong hue (e.g. yellow or orange) and later snaps/changes to another hue (e.g. blue) when the hand leaves or passes over.\n"
        "3. marker_barrel_hue_mismatch: For Stage B ONLY, True if the visible plastic barrel/cap/nib color of the held felt-tip marker noticeably mismatches the actual ink color appearing on paper beneath the tip (e.g., holding a black, grey, or blue marker while painting yellow, green, or red fills). For Stage A, set false.\n"
        "4. logical_title_first_order: True ONLY if the section's title/header/main box is drawn/colored first before lower/secondary items (False if bottom icons or subtitles are drawn before the main header).\n"
        "5. hand_exited_cleanly: True ONLY if the hand finishes and exits completely off-screen before the end of the clip.\n"
        "Set pass_audit=true ONLY if no_op_air_coloring=false AND wrong_color_then_snap=false AND marker_barrel_hue_mismatch=false AND logical_title_first_order=true AND hand_exited_cleanly=true.\n"
        "If pass_audit=false, provide a concise actionable reroll_hint describing which element/color/marker/order needs locking."
    )
    body = json.dumps({
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": MICRO_AUDIT_SCHEMA,
        },
        "store": False,
    })
    cmd = [
        "gemini-api", "generate", prompt,
        "-m", audit_model,
        "-i", clip_path,
        "-i", start_img,
        "-i", target_img,
        "--stream=false",
        "--body", body,
        "--jq", '[.steps[]? | select(.type=="model_output") | .content[]? | select(.type=="text") | .text] | join("")',
    ]
    raw = subprocess.check_output(cmd, text=True).strip()
    data = json.loads(raw)
    with open(out_json, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    return data


def build_reroll_prompt(base_prompt, stage, clean_rep, audit_rep):
    additions = []
    if stage == "A":
        additions.append(
            "CRITICAL ORDER & PRECISION LOCK: Draw the section title/header border and headline text FIRST, "
            "then draw items strictly top-to-bottom. Every stroke must deposit crisp black ink directly under the nib tip "
            "with zero idle air-drawing, and exit completely off the bottom-right edge immediately after the last stroke."
        )
    else:
        additions.append(
            "CRITICAL COLOR, MARKER & COMPLETION LOCK: Lock every element to its exact final hue from Input 2 immediately on first contact—"
            "never color any robot, badge, arrow, or icon in a temporary wrong hue and switch later. Hold a brightly colored felt-tip marker "
            "whose visible plastic barrel, cap, and felt nib unmistakably match the exact ink hue being applied (never hold a black, grey, or mismatched-color pen). "
            "Keep the background paper color/brightness 100% consistent throughout (natural soft hand shadow is fine). Stop moving immediately once "
            "every target region is filled, exit completely off the bottom-right edge with zero air-coloring or hovering, and hold still."
        )
    if audit_rep and audit_rep.get("reroll_hint"):
        additions.append(f"Fix specifically: {audit_rep['reroll_hint']}")
    if audit_rep and audit_rep.get("marker_mismatch_detail"):
        additions.append(f"Fix marker barrel color: {audit_rep['marker_mismatch_detail']}")
    if clean_rep and "HAND_NOT_EXITED" in clean_rep.get("flags", []):
        additions.append("Finish slightly earlier (by 0.4s before end) and withdraw the hand completely out of frame.")
    additions.append(
        "Audio: clean dry close-mic pen/marker-on-paper scratching strictly synced to active strokes ONLY, "
        "pure digital silence whenever not drawing/coloring—zero white noise, zero ambient room tone, zero hum."
    )
    return base_prompt.rstrip() + " " + " ".join(additions)


def process_single_stage(sec, stage, prompt_info, sections_dir, out_dir, omni_sem, max_retries=2, force=False, audit_model="gemini-4-neon", aspect_ratio="16:9"):
    order = sec["order"]
    sec_dir = os.path.join(out_dir, f"sec_{order:02d}")
    os.makedirs(sec_dir, exist_ok=True)

    if stage == "A":
        start_img = os.path.join(sections_dir, f"sec_{order:02d}_start.jpg")
        target_img = os.path.join(sections_dir, f"sec_{order:02d}_bw.jpg")
        base_prompt = prompt_info["stageA_prompt"]
        duration = prompt_info["stageA_duration"]
    else:
        start_img = os.path.join(sections_dir, f"sec_{order:02d}_bw.jpg")
        target_img = os.path.join(sections_dir, f"sec_{order:02d}_end.jpg")
        base_prompt = prompt_info["stageB_prompt"]
        duration = prompt_info["stageB_duration"]

    raw_mp4 = os.path.join(sec_dir, f"stage{stage}.mp4")
    cleaned_mp4 = os.path.join(sec_dir, f"stage{stage}_cleaned.mp4")
    meta_json = os.path.join(sec_dir, f"stage{stage}_meta.json")
    prompt_txt = os.path.join(sec_dir, f"stage{stage}_prompt.txt")
    clean_json = os.path.join(sec_dir, f"stage{stage}_clean.json")
    audit_json = os.path.join(sec_dir, f"stage{stage}_audit.json")
    strip_png = os.path.join(sec_dir, f"stage{stage}_strip.png")

    cur_prompt = base_prompt
    history = []

    for attempt in range(max_retries + 1):
        with open(prompt_txt, "w") as f:
            f.write(cur_prompt + "\n")

        if force or attempt > 0 or not os.path.exists(raw_mp4):
            with omni_sem:
                print(f"[sec_{order:02d} stage{stage}] Generating attempt {attempt + 1}/{max_retries + 1} ({duration}, {aspect_ratio})...", flush=True)
                generate_omni_clip(cur_prompt, start_img, target_img, duration, raw_mp4, meta_json, aspect_ratio=aspect_ratio)

        clean_rep = run_clean_subclip(raw_mp4, start_img, target_img, stage, cleaned_mp4, clean_json, strip_png)
        verdict = clean_rep["verdict"]
        eval_clip = cleaned_mp4 if (verdict == "CLEANED_BY_CUT" and os.path.exists(cleaned_mp4)) else raw_mp4

        # Targeted Gemini micro-audit on every stageB and any flagged stageA
        audit_rep = None
        if stage == "B" or verdict != "CLEAN":
            audit_rep = run_gemini_micro_audit(eval_clip, start_img, target_img, stage, sec["title"], audit_json, audit_model=audit_model)

        need_reroll = (verdict == "NEEDS_REROLL")
        if audit_rep:
            if (audit_rep.get("wrong_color_then_snap")
                    or (stage == "B" and audit_rep.get("marker_barrel_hue_mismatch"))
                    or not audit_rep.get("hand_exited_cleanly", True)
                    or not audit_rep.get("logical_title_first_order", True)
                    or audit_rep.get("no_op_air_coloring")):
                need_reroll = True

        history.append({
            "attempt": attempt + 1,
            "clean_verdict": verdict,
            "clean_flags": clean_rep.get("flags", []),
            "cuts": clean_rep.get("cuts", []),
            "audit": audit_rep,
        })

        if not need_reroll:
            print(f"[sec_{order:02d} stage{stage}] PASS attempt {attempt + 1}: verdict={verdict} audit_pass={audit_rep.get('pass_audit') if audit_rep else 'n/a'}", flush=True)
            return {
                "section": f"sec_{order:02d}",
                "stage": stage,
                "final_clip": eval_clip,
                "clean_verdict": verdict,
                "attempts": attempt + 1,
                "history": history,
            }

        print(f"[sec_{order:02d} stage{stage}] NEEDS_REROLL attempt {attempt + 1}: flags={clean_rep.get('flags')} audit={audit_rep}", flush=True)
        if attempt < max_retries:
            # Archive previous attempt before overwriting
            shutil.copy2(raw_mp4, os.path.join(sec_dir, f"stage{stage}_attempt{attempt + 1}.mp4"))
            cur_prompt = build_reroll_prompt(base_prompt, stage, clean_rep, audit_rep)

    print(f"[sec_{order:02d} stage{stage}] WARNING: exhausted {max_retries + 1} attempts; using best cleaned clip {eval_clip}", file=sys.stderr, flush=True)
    return {
        "section": f"sec_{order:02d}",
        "stage": stage,
        "final_clip": eval_clip,
        "clean_verdict": verdict,
        "attempts": max_retries + 1,
        "exhausted_retries": True,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Phase-3 sub-clip generation, cleaning, re-roll, and compositing.")
    parser.add_argument("--sections-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompts-json", default=None, help="Defaults to <sections-dir>/prompts.json")
    parser.add_argument("--max-workers", type=int, default=3, help="Max concurrent gemini-api video calls (default: 3)")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--reroll", nargs="*", default=[], help="Specific targets to force-reroll, e.g. sec_02:B sec_03:A")
    parser.add_argument("--lock-neighbors", dest="lock_neighbors", action="store_true", default=True,
                        help="Enable Static-Neighbor Lock Masking in compositor (default: enabled)")
    parser.add_argument("--no-lock-neighbors", dest="lock_neighbors", action="store_false",
                        help="Disable Static-Neighbor Lock Masking in compositor")
    parser.add_argument("--audit-model", default="gemini-4-neon", help="Gemini model ID for micro-audits (default: gemini-4-neon)")
    parser.add_argument("--aspect-ratio", choices=["auto", "16:9", "9:16"], default="auto",
                        help="Target video aspect ratio (default: auto from sections_plan.json)")
    add_music_args(parser)
    args = parser.parse_args()

    sections_dir = args.sections_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(sections_dir, "sections_plan.json")) as f:
        plan = json.load(f)
    sections = sorted(plan["sections"], key=lambda s: s["order"])

    if args.aspect_ratio == "auto":
        aspect_ratio = plan.get("aspect_ratio") or ("9:16" if int(plan.get("height", 1080)) > int(plan.get("width", 1920)) else "16:9")
    else:
        aspect_ratio = args.aspect_ratio
    out_w, out_h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)

    prompts_path = args.prompts_json or os.path.join(sections_dir, "prompts.json")
    prompts = load_section_prompts(prompts_path, sections)

    reroll_set = set()
    for item in args.reroll:
        if ":" in item:
            sec_s, st_s = item.split(":", 1)
            reroll_set.add((sec_s, st_s.upper()))

    import threading
    omni_sem = threading.Semaphore(args.max_workers)

    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        for sec in sections:
            order = sec["order"]
            for st in ("A", "B"):
                force = (f"sec_{order:02d}", st) in reroll_set
                jobs.append(ex.submit(
                    process_single_stage, sec, st, prompts[order], sections_dir, out_dir, omni_sem, args.max_retries, force, args.audit_model, aspect_ratio
                ))

        results = [j.result() for j in jobs]

    # Group by section and stitch Stage A + Stage B
    by_sec = {}
    for r in results:
        by_sec.setdefault(r["section"], {})[r["stage"]] = r

    stitched_clips = []
    for sec in sections:
        order = sec["order"]
        sec_key = f"sec_{order:02d}"
        sec_dir = os.path.join(out_dir, sec_key)
        clip_a = by_sec[sec_key]["A"]["final_clip"]
        clip_b = by_sec[sec_key]["B"]["final_clip"]
        stitched_mp4 = os.path.join(sec_dir, "stitched.mp4")
        stitch_out = subprocess.check_output([
            "python3", "scripts/composite_zoom_video.py",
            "--stitch-stages", clip_a, clip_b,
            "--output", stitched_mp4,
        ]).decode("utf-8")
        with open(os.path.join(sec_dir, "stitch_meta.json"), "w") as f:
            f.write(stitch_out)
        stitched_clips.append(stitched_mp4)

    # Composite final video + meta.json + seam_audit.json + jitter_audit.json
    final_mp4 = os.path.join(out_dir, "output.mp4")
    meta_json = os.path.join(out_dir, "meta.json")
    seam_json = os.path.join(out_dir, "seam_audit.json")
    jitter_json = os.path.join(out_dir, "jitter_audit.json")
    comp_cmd = [
        "python3", "scripts/composite_zoom_video.py",
        "--sections-dir", sections_dir,
        "--width", str(out_w), "--height", str(out_h),
        "--clips", *stitched_clips,
        "--output", final_mp4,
        "--summary-json", meta_json,
        "--seam-audit", seam_json,
        "--jitter-audit", jitter_json,
    ]
    if args.lock_neighbors:
        comp_cmd.append("--lock-neighbors")
    if args.audio_mode is not None:
        comp_cmd.extend(["--audio-mode", args.audio_mode])
    if args.music:
        comp_cmd.append("--music")
    if args.music_prompt is not None:
        comp_cmd.extend(["--music-prompt", args.music_prompt])
    if args.music_prompt_raw:
        comp_cmd.append("--music-prompt-raw")
    if args.music_model:
        comp_cmd.extend(["--music-model", args.music_model])
    if args.music_file is not None:
        comp_cmd.extend(["--music-file", str(args.music_file)])
    if args.music_out is not None:
        comp_cmd.extend(["--music-out", str(args.music_out)])
    if args.music_db is not None:
        comp_cmd.extend(["--music-db", str(args.music_db)])
    if args.music_crossfade is not None:
        comp_cmd.extend(["--music-crossfade", str(args.music_crossfade)])
    if args.music_fade_out is not None:
        comp_cmd.extend(["--music-fade-out", str(args.music_fade_out)])
    subprocess.check_call(comp_cmd)

    pipeline_rep = {
        "sections_dir": sections_dir,
        "out_dir": out_dir,
        "stages": results,
        "output": final_mp4,
        "meta_json": meta_json,
        "seam_audit_json": seam_json,
        "jitter_audit_json": jitter_json,
        "lock_neighbors": bool(args.lock_neighbors),
    }
    with open(os.path.join(out_dir, "pipeline_report.json"), "w") as f:
        json.dump(pipeline_rep, f, indent=2)
        f.write("\n")
    print(f"[DONE] Composited {final_mp4}")


if __name__ == "__main__":
    main()
