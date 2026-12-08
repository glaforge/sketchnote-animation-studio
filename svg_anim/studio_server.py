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

"""Local Studio Server for the Sketchnote SVG Studio Player.

Serves results_svg/ over http://127.0.0.1:<port> so browsers allow 48kHz microphone capture
via getUserMedia, and exposes local REST endpoints for:
  - Saving edited scripts (vo_script.json + vo_script.md)
  - Saving recorded 48kHz WAV takes + Cue-by-Cue markers (vo_raw.wav + vo_cue_markers.json)
  - Running one-click background jobs:
      * draft-script    -> voiceover.py draft-script + rebuild player
      * tts             -> voiceover.py tts -> animate_svg.py -> assemble -> build_player.py
      * edit-recording  -> voiceover.py edit-recording -> animate_svg.py -> assemble -> build_player.py
      * export-mp4      -> render_svg_video.py with current caption preset & audio toggles
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from voiceover import _compute_script_stats, _render_script_markdown  # noqa: E402

SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


def _resolve_slug_dir(results_dir: Path, slug: str) -> Path:
    if not slug or not SLUG_RE.match(slug) or ".." in slug:
        raise ValueError(f"Invalid slug: {slug!r}")
    sdir = (results_dir / slug).resolve()
    root_res = results_dir.resolve()
    if root_res not in sdir.parents:
        raise ValueError("Slug path escapes results directory")
    if not sdir.exists():
        raise FileNotFoundError(f"Sketchnote directory not found: {sdir}")
    return sdir


def _find_music_file(sdir: Path, slug: str) -> Path | None:
    # Always prefer the untouched raw master track so background music is never truncated or re-looped
    for cand in (
        sdir / f"{slug}_music_raw.mp3",
        sdir / f"{slug}_music_raw.wav",
        sdir / f"{slug}_music_fitted.mp3",
        sdir / f"{slug}_music_fitted.wav",
    ):
        if cand.exists():
            return cand
    return None


FRAME_RE = re.compile(r"frame\s+(\d+)/(\d+)(?:\s*\(([^)]+)\))?", re.IGNORECASE)
TTS_SEC_RE = re.compile(r"\[voiceover\]\s+TTS\s+([^\s:]+)", re.IGNORECASE)


def _make_step(step_id: str, title: str, weight: float) -> dict[str, Any]:
    return {
        "id": step_id,
        "title": title,
        "status": "pending",
        "detail": "",
        "weight": float(weight),
        "sub_progress": 0.0,
    }


def _recalc_progress_locked(job: dict[str, Any]) -> None:
    steps = job.get("steps") or []
    if not steps:
        job["progress_pct"] = 100.0 if job.get("status") == "done" else 0.0
        return
    if job.get("status") == "done":
        job["progress_pct"] = 100.0
        return
    total_w = sum(max(0.01, float(s.get("weight", 1.0))) for s in steps)
    acc = 0.0
    for s in steps:
        w = max(0.01, float(s.get("weight", 1.0)))
        st = s.get("status")
        if st == "done":
            acc += w
        elif st == "in_progress":
            acc += w * max(0.0, min(0.99, float(s.get("sub_progress", 0.0))))
    job["progress_pct"] = round(min(99.5, (acc / total_w) * 100.0), 1)


def _start_step(job: dict[str, Any], step_id: str, detail: str = "") -> None:
    with JOBS_LOCK:
        for s in job.get("steps") or []:
            if s["id"] == step_id:
                s["status"] = "in_progress"
                if detail:
                    s["detail"] = detail
                if s["sub_progress"] <= 0.0:
                    s["sub_progress"] = 0.04
                job["step"] = s["title"]
                break
            if s["status"] == "in_progress":
                s["status"] = "done"
                s["sub_progress"] = 1.0
        _recalc_progress_locked(job)


def _update_step(job: dict[str, Any], step_id: str, sub_progress: float | None = None, detail: str | None = None) -> None:
    with JOBS_LOCK:
        for s in job.get("steps") or []:
            if s["id"] == step_id:
                if s["status"] == "pending":
                    s["status"] = "in_progress"
                if sub_progress is not None:
                    s["sub_progress"] = max(float(s.get("sub_progress", 0.0)), min(0.99, float(sub_progress)))
                if detail is not None:
                    s["detail"] = detail
                break
        _recalc_progress_locked(job)


def _finish_step(job: dict[str, Any], step_id: str, detail: str | None = None) -> None:
    with JOBS_LOCK:
        for s in job.get("steps") or []:
            if s["id"] == step_id:
                s["status"] = "done"
                s["sub_progress"] = 1.0
                if detail is not None:
                    s["detail"] = detail
                break
        _recalc_progress_locked(job)


def _fail_active_step(job: dict[str, Any], detail: str = "") -> None:
    with JOBS_LOCK:
        found = False
        for s in job.get("steps") or []:
            if s["status"] == "in_progress":
                s["status"] = "error"
                if detail:
                    s["detail"] = detail
                found = True
                break
        if not found:
            for s in job.get("steps") or []:
                if s["status"] == "pending":
                    s["status"] = "error"
                    if detail:
                        s["detail"] = detail
                    break
        _recalc_progress_locked(job)


def _job_snapshot_locked(job: dict[str, Any]) -> dict[str, Any]:
    snap = dict(job)
    snap["steps"] = [dict(s) for s in (job.get("steps") or [])]
    started = float(job.get("started_at") or time.time())
    finished = job.get("finished_at")
    end_t = float(finished) if finished is not None else time.time()
    snap["elapsed_s"] = round(max(0.0, end_t - started), 1)
    return snap


def _will_use_camera(sdir: Path, payload: dict[str, Any]) -> tuple[Path | None, bool]:
    raw_wav = sdir / "vo_raw.wav"
    cam_cand = _find_camera_video(sdir)
    use_cam = bool(payload.get("use_camera")) or (
        cam_cand is not None and (not raw_wav.exists() or cam_cand.stat().st_mtime >= raw_wav.stat().st_mtime - 1.0)
    )
    if use_cam and cam_cand is not None:
        return cam_cand, True
    return None, False


def _build_job_plan(action: str, sdir: Path, payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    cap_preset = str(payload.get("caption_preset") or "classic")
    cam_mode = str(payload.get("cam_mode") or "dynamic")
    if action == "export-mp4":
        with_pip = bool(payload.get("with_pip", True)) and (sdir / "camera_pip.json").exists()
        title = f"Exporting 1080p MP4 ({cap_preset} captions{' + PiP' if with_pip else ''})"
        steps = [
            _make_step("audio_mix", "Synthesize 4-track audio mix (Voice + Foley + Music)", 0.14),
            _make_step("render_frames", "Render 1080p video frames & overlays", 0.78),
            _make_step("finalize_mp4", "Finalize faststart MP4 container", 0.08),
        ]
        return title, steps
    if action == "edit-recording":
        cam_video, use_cam = _will_use_camera(sdir, payload)
        include_pip = use_cam and cam_video is not None and cam_mode != "off"
        title = "Auto-Editing Voice, Medallion & Studio" if include_pip else "Auto-Editing Voice & Syncing Studio"
        steps = [
            _make_step("edit_audio", "Polish audio & cut EN/FR fillers + retakes", 0.34),
            _make_step("repace_svg", "Re-pace SVG animation to narration", 0.12),
            _make_step("assemble_vo", "Assemble voice track & smart captions", 0.10),
        ]
        if include_pip:
            steps.append(_make_step("camera_pip", f"Track head & build creator medallion ({cam_mode})", 0.24))
        steps.extend([
            _make_step("synth_foley", "Update synchronized pen & brush foley", 0.10),
            _make_step("rebuild_player", "Rebuild interactive Studio Player", 0.10),
        ])
        return title, steps
    if action == "tts":
        voice = str(payload.get("voice") or "Puck")
        title = f"Generating Gemini TTS ({voice})"
        steps = [
            _make_step("tts_gen", f"Synthesize Gemini TTS ({voice}) & align words", 0.52),
            _make_step("repace_svg", "Re-pace SVG animation to narration", 0.14),
            _make_step("assemble_vo", "Assemble voice track & smart captions", 0.12),
            _make_step("synth_foley", "Update synchronized pen & brush foley", 0.10),
            _make_step("rebuild_player", "Rebuild interactive Studio Player", 0.12),
        ]
        return title, steps
    if action == "draft-script":
        return "Drafting Narration Script", [
            _make_step("draft", "Write spoken-for-the-ear script with Gemini", 0.80),
            _make_step("rebuild_player", "Rebuild interactive Studio Player", 0.20),
        ]
    if action == "replan-pip":
        return f"Updating Creator Medallion ({cam_mode})", [
            _make_step("camera_pip", f"Track head & plan medallion choreography ({cam_mode})", 0.78),
            _make_step("rebuild_player", "Rebuild interactive Studio Player", 0.22),
        ]
    return f"Running Studio Action ({action})", [_make_step("run", f"Running {action}", 1.0)]


def _run_cmd(
    cmd: list[str],
    job: dict[str, Any],
    step_label: str,
    step_id: str | None = None,
    on_line: Callable[[str], None] | None = None,
) -> str:
    if step_id:
        _start_step(job, step_id)
    else:
        with JOBS_LOCK:
            job["step"] = step_label
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if line:
            lines.append(line)
            with JOBS_LOCK:
                job["live_line"] = line[-180:]
                job["log_tail"] = "\n".join(lines[-12:])
            if on_line is not None:
                try:
                    on_line(line)
                except Exception:
                    pass
    ret = proc.wait()
    out = "\n".join(lines)
    if ret != 0:
        raise RuntimeError(f"{step_label} failed (exit {ret}):\n{job['log_tail']}")
    if step_id:
        _finish_step(job, step_id)
    return out


def _find_camera_video(sdir: Path) -> Path | None:
    cands = [
        p
        for ext in (".mp4", ".webm", ".mov", ".m4v", ".mkv")
        for p in [sdir / f"vo_cam_raw{ext}"]
        if p.exists()
    ]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def _rebuild_vo_player(sdir: Path, slug: str, job: dict[str, Any], caption_preset: str = "classic") -> Path:
    svg_p = sdir / f"{slug}_structured.svg"
    tl_p = sdir / "timeline_vo.json"
    if not tl_p.exists():
        tl_p = sdir / "timeline.json"
    out_html = sdir / f"{slug}_player_vo.html"
    cmd = [
        sys.executable,
        str(THIS_DIR / "build_player.py"),
        "--svg",
        str(svg_p),
        "--timeline",
        str(tl_p),
        "--output",
        str(out_html),
        "--caption-preset",
        caption_preset,
    ]
    mf = sdir / "elements_manifest.json"
    if mf.exists():
        cmd.extend(["--manifest", str(mf)])
    music_p = _find_music_file(sdir, slug)
    if music_p is not None:
        cmd.extend(["--music-file", str(music_p), "--audio-mode", "mix"])
    pip_p = sdir / "camera_pip.json"
    if pip_p.exists():
        cmd.extend(["--camera-pip", str(pip_p)])
    _run_cmd(cmd, job, "Rebuilding interactive Studio Player", step_id="rebuild_player")
    # Keep <slug>_player.html synced with <slug>_player_vo.html so gallery & direct links never open a stale player
    main_html = sdir / f"{slug}_player.html"
    if out_html.exists():
        main_html.write_bytes(out_html.read_bytes())
    return out_html


def _execute_studio_job(job_id: str, results_dir: Path, payload: dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
    try:
        action = str(payload.get("action", ""))
        slug = str(payload.get("slug", ""))
        sdir = _resolve_slug_dir(results_dir, slug)
        svg_p = sdir / f"{slug}_structured.svg"
        plan_p = sdir / "structure_plan.json"
        mf_p = sdir / "elements_manifest.json"
        tl_vo = sdir / "timeline_vo.json"
        anim_vo = sdir / f"{slug}_animated_vo.svg"
        cap_preset = str(payload.get("caption_preset") or "classic")

        if action == "draft-script":
            lang = str(payload.get("language") or "en")
            _run_cmd(
                [
                    sys.executable,
                    str(THIS_DIR / "voiceover.py"),
                    "draft-script",
                    "--structure-plan",
                    str(plan_p),
                    "--language",
                    lang,
                ],
                job,
                "Drafting narration script with Gemini",
                step_id="draft",
            )
            _rebuild_vo_player(sdir, slug, job, caption_preset=cap_preset)
            summary = "Drafted fresh narration script & refreshed Studio Player."

        elif action in ("tts", "edit-recording"):
            cam_video: Path | None = None
            cam_mode = str(payload.get("cam_mode") or "dynamic")
            if action == "tts":
                voice = str(payload.get("voice") or "Puck")
                script_p = sdir / "vo_script.json"
                total_secs = 8
                try:
                    total_secs = max(1, len(json.loads(script_p.read_text(encoding="utf-8")).get("sections") or []))
                except Exception:
                    pass
                tts_done = {"n": 0}

                def _on_tts_line(line: str) -> None:
                    m = TTS_SEC_RE.search(line)
                    if m:
                        tts_done["n"] += 1
                        frac = min(0.95, tts_done["n"] / float(total_secs + 0.5))
                        _update_step(job, "tts_gen", sub_progress=frac, detail=f"Section {tts_done['n']}/{total_secs}: {m.group(1)}")
                    elif "[voiceover]" in line:
                        _update_step(job, "tts_gen", detail=line.replace("[voiceover]", "").strip()[:90])

                _run_cmd(
                    [
                        sys.executable,
                        str(THIS_DIR / "voiceover.py"),
                        "tts",
                        "--script",
                        str(script_p),
                        "--voice",
                        voice,
                    ],
                    job,
                    f"Synthesizing Gemini TTS ({voice}) & aligning words",
                    step_id="tts_gen",
                    on_line=_on_tts_line,
                )
            else:
                raw_wav = sdir / "vo_raw.wav"
                cam_cand, use_cam = _will_use_camera(sdir, payload)
                media_input = cam_cand if (use_cam and cam_cand is not None) else raw_wav
                if media_input is None or not media_input.exists():
                    raise FileNotFoundError("No recording found — record mic/webcam or load an action-cam MP4 first.")
                if use_cam and cam_cand is not None:
                    cam_video = cam_cand
                cmd = [
                    sys.executable,
                    str(THIS_DIR / "voiceover.py"),
                    "edit-recording",
                    "--recording",
                    str(media_input),
                    "--structure-plan",
                    str(plan_p),
                ]
                scr_p = sdir / "vo_script.json"
                if scr_p.exists():
                    cmd.extend(["--script", str(scr_p)])
                cue_p = sdir / "vo_cue_markers.json"
                if cue_p.exists():
                    cmd.extend(["--cue-markers", str(cue_p)])

                def _on_edit_line(line: str) -> None:
                    low = line.lower()
                    clean = line.replace("[voiceover]", "").strip()[:96]
                    if "polish" in low or "extract" in low or "ffmpeg" in low:
                        _update_step(job, "edit_audio", sub_progress=0.20, detail=clean)
                    elif "chunk" in low or "transcrib" in low or "gemini" in low:
                        _update_step(job, "edit_audio", sub_progress=0.52, detail=clean)
                    elif "cut" in low or "splice" in low or "align" in low:
                        _update_step(job, "edit_audio", sub_progress=0.80, detail=clean)
                    elif clean:
                        _update_step(job, "edit_audio", detail=clean)

                _run_cmd(
                    cmd,
                    job,
                    "Polishing audio & removing EN/FR fillers + retakes",
                    step_id="edit_audio",
                    on_line=_on_edit_line,
                )

            # Voice-driven animation pacing
            anim_cmd = [
                sys.executable,
                str(THIS_DIR / "animate_svg.py"),
                "--svg",
                str(svg_p),
                "--structure-plan",
                str(plan_p),
                "--voiceover-sections",
                str(sdir / "vo_sections.json"),
                "--output-svg",
                str(anim_vo),
                "--output-timeline",
                str(tl_vo),
            ]
            if mf_p.exists():
                anim_cmd.extend(["--manifest", str(mf_p)])
            _run_cmd(anim_cmd, job, "Re-pacing SVG animation to voiceover", step_id="repace_svg")

            # Assemble vo_track.wav + captions.json/.srt/.vtt
            _run_cmd(
                [
                    sys.executable,
                    str(THIS_DIR / "voiceover.py"),
                    "assemble",
                    "--timeline",
                    str(tl_vo),
                    "--vo-sections",
                    str(sdir / "vo_sections.json"),
                ],
                job,
                "Assembling synchronized voice track & smart captions",
                step_id="assemble_vo",
            )

            # Build frame-locked circular head-tracked medallion if webcam or action-cam video is active
            if cam_video is not None and cam_mode != "off":
                def _on_pip_line(line: str) -> None:
                    low = line.lower()
                    clean = line.replace("[camera_pip]", "").strip()[:96]
                    if "normaliz" in low or "cfr" in low:
                        _update_step(job, "camera_pip", sub_progress=0.22, detail=clean)
                    elif "head" in low or "keyframe" in low or "gemini" in low:
                        _update_step(job, "camera_pip", sub_progress=0.55, detail=clean)
                    elif "splic" in low or "proxy" in low or "synced" in low:
                        _update_step(job, "camera_pip", sub_progress=0.82, detail=clean)
                    elif clean:
                        _update_step(job, "camera_pip", detail=clean)

                _run_cmd(
                    [
                        sys.executable,
                        str(THIS_DIR / "camera_pip.py"),
                        "build",
                        "--video",
                        str(cam_video),
                        "--timeline",
                        str(tl_vo),
                        "--vo-sections",
                        str(sdir / "vo_sections.json"),
                        "--captions",
                        str(sdir / "captions.json"),
                        "--cam-mode",
                        cam_mode,
                    ],
                    job,
                    "Tracking head & building dynamic creator medallion (PiP)",
                    step_id="camera_pip",
                    on_line=_on_pip_line,
                )
            elif action == "edit-recording" and cam_video is None:
                # Audio-only take: clear stale medallion from an earlier video take
                (sdir / "camera_pip.json").unlink(missing_ok=True)

            # Synthesize updated audio_events.json for Studio Player foley sync
            audio_tmp = sdir / "vo_cache" / "_studio_mix_preview.wav"
            _run_cmd(
                [
                    sys.executable,
                    str(THIS_DIR / "synth_audio.py"),
                    "--timeline",
                    str(tl_vo),
                    "--output",
                    str(audio_tmp),
                    "--voiceover",
                    str(sdir / "vo_track.wav"),
                ],
                job,
                "Updating synchronized foley events",
                step_id="synth_foley",
            )

            _rebuild_vo_player(sdir, slug, job, caption_preset=cap_preset)

            vo_sec = json.loads((sdir / "vo_sections.json").read_text(encoding="utf-8"))
            if action == "edit-recording":
                es = vo_sec.get("edit_summary") or {}
                pip_note = " + head medallion synced" if (cam_video is not None and (sdir / "camera_pip.json").exists()) else ""
                summary = (
                    f"Auto-edited ({vo_sec.get('orig_duration_s', 0):.1f}s -> "
                    f"{vo_sec.get('total_speech_s', 0):.1f}s, cut {es.get('total_words_cut', 0)} words, "
                    f"{es.get('pauses_tightened', 0)} pauses{pip_note})."
                )
            else:
                summary = f"Synthesized Gemini TTS ({vo_sec.get('total_speech_s', 0):.1f}s speech) & synced animation."

        elif action == "replan-pip":
            cam_cand = _find_camera_video(sdir)
            cam_mode = str(payload.get("cam_mode") or "dynamic")
            tl_p = tl_vo if tl_vo.exists() else (sdir / "timeline.json")
            if cam_cand is None:
                raise FileNotFoundError("No webcam or action-cam video found to build medallion.")

            def _on_replan_line(line: str) -> None:
                clean = line.replace("[camera_pip]", "").strip()[:96]
                if clean:
                    _update_step(job, "camera_pip", sub_progress=0.55, detail=clean)

            _run_cmd(
                [
                    sys.executable,
                    str(THIS_DIR / "camera_pip.py"),
                    "build",
                    "--video",
                    str(cam_cand),
                    "--timeline",
                    str(tl_p),
                    "--vo-sections",
                    str(sdir / "vo_sections.json"),
                    "--captions",
                    str(sdir / "captions.json"),
                    "--cam-mode",
                    cam_mode,
                ],
                job,
                f"Updating creator medallion choreography ({cam_mode})",
                step_id="camera_pip",
                on_line=_on_replan_line,
            )
            _rebuild_vo_player(sdir, slug, job, caption_preset=cap_preset)
            summary = f"Updated creator medallion mode to '{cam_mode}'."

        elif action == "export-mp4":
            tl_p = tl_vo if tl_vo.exists() else (sdir / "timeline.json")
            with_pip = bool(payload.get("with_pip", True))
            pip_p = sdir / "camera_pip.json"
            use_pip = with_pip and pip_p.exists()
            pip_suffix = "_pip" if use_pip else ""
            out_mp4 = sdir / f"{slug}_anim_vo_{cap_preset}{pip_suffix}.mp4"
            cmd = [
                sys.executable,
                str(THIS_DIR / "render_svg_video.py"),
                "--svg",
                str(svg_p),
                "--timeline",
                str(tl_p),
                "--output",
                str(out_mp4),
                "--caption-preset",
                cap_preset,
            ]
            if mf_p.exists():
                cmd.extend(["--manifest", str(mf_p)])
            vo_wav = sdir / "vo_track.wav"
            voice_vol = float(payload.get("voice_vol", 1.0 if payload.get("with_voice", True) else 0.0))
            foley_vol = float(payload.get("foley_vol", 0.35 if payload.get("with_foley", True) else 0.0))
            music_vol = float(payload.get("music_vol", 0.25 if payload.get("with_music", True) else 0.0))
            if vo_wav.exists() and payload.get("with_voice", True) and voice_vol > 0.001:
                cmd.extend(["--voiceover", str(vo_wav), "--voice-gain", f"{max(0.0, min(1.5, voice_vol)):.3f}"])
            cap_json = sdir / "captions.json"
            if cap_json.exists() and cap_preset != "none":
                cmd.extend(["--captions", str(cap_json)])
            if use_pip:
                cmd.extend(["--camera-pip", str(pip_p)])
            if not payload.get("with_foley", True) or foley_vol <= 0.001:
                cmd.append("--no-foley")
            else:
                # Calibrate Player marker slider (0..1, default 0.35 under VO / 0.75 solo) to MP4 foley gain
                cmd.extend(["--foley-gain", f"{max(0.0, min(2.0, foley_vol / 0.75)):.3f}"])
            if payload.get("with_music", True) and music_vol > 0.001:
                music_p = _find_music_file(sdir, slug)
                if music_p is not None:
                    # Calibrate Player music slider (0..1, default 0.25 under VO) to -26 dBFS music bed
                    cmd.extend([
                        "--audio-mode", "mix",
                        "--music-file", str(music_p),
                        "--music-gain", f"{max(0.0, min(4.0, music_vol / 0.25)):.3f}",
                    ])

            _start_step(job, "audio_mix", "Preparing timeline & audio stems...")

            def _on_render_line(line: str) -> None:
                if "[render_svg_video] stage:audio" in line:
                    _start_step(job, "audio_mix", "Synthesizing 48kHz voiceover + foley + music...")
                elif "[synth_audio]" in line:
                    _update_step(job, "audio_mix", sub_progress=0.80, detail=line.replace("[synth_audio]", "").strip()[:90])
                elif "[render_svg_video] stage:frames" in line:
                    _finish_step(job, "audio_mix", "48kHz audio track ready")
                    _start_step(job, "render_frames", "Warming 5K canvas & stroke cache...")
                elif "[render_svg_video] stage:finalize" in line:
                    _finish_step(job, "render_frames", "All frames encoded")
                    _start_step(job, "finalize_mp4", "Muxing AAC audio & faststart index...")
                elif "[render_svg_video] done in" in line:
                    _finish_step(job, "finalize_mp4", line.replace("[render_svg_video]", "").strip()[:90])
                else:
                    m = FRAME_RE.search(line)
                    if m:
                        cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                        meta = (m.group(3) or "").strip()
                        det = f"Frame {cur}/{tot}" + (f" · {meta}" if meta else "")
                        _update_step(job, "render_frames", sub_progress=cur / float(tot), detail=det)

            _run_cmd(
                cmd,
                job,
                f"Rendering 1080p MP4 ({cap_preset} captions{' + PiP' if use_pip else ''})",
                on_line=_on_render_line,
            )
            _finish_step(job, "audio_mix")
            _finish_step(job, "render_frames")
            _finish_step(job, "finalize_mp4")
            size_mb = out_mp4.stat().st_size / (1024 * 1024)
            summary = f"Exported {out_mp4.name} ({size_mb:.1f} MB)!"
            with JOBS_LOCK:
                job["output_url"] = f"/{slug}/{out_mp4.name}"
                job["output_name"] = out_mp4.name
        else:
            raise ValueError(f"Unknown studio action: {action!r}")

        with JOBS_LOCK:
            for s in job.get("steps") or []:
                if s["status"] != "done":
                    s["status"] = "done"
                    s["sub_progress"] = 1.0
            job["status"] = "done"
            job["step"] = "Completed"
            job["progress_pct"] = 100.0
            job["summary"] = summary
            job["finished_at"] = time.time()
    except Exception as exc:
        _fail_active_step(job, str(exc).splitlines()[0][:120])
        with JOBS_LOCK:
            job["status"] = "error"
            job["error"] = str(exc)
            job["finished_at"] = time.time()


class StudioRequestHandler(SimpleHTTPRequestHandler):
    """Serve results_svg/ static assets plus /api/studio/* local endpoints."""

    def __init__(self, *args: Any, results_dir: Path, default_slug: str | None = None, **kwargs: Any) -> None:
        self.results_dir = results_dir
        self.default_slug = default_slug
        super().__init__(*args, directory=str(results_dir), **kwargs)

    def _send_json(self, obj: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 80 * 1024 * 1024:
            raise ValueError(f"Invalid request body size: {length}")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_range_file(self) -> bool:
        """Serve static audio/video files with HTTP 206 Partial Content so browser seeking never aborts."""
        range_hdr = self.headers.get("Range")
        if not range_hdr or not range_hdr.startswith("bytes="):
            return False
        local_path = Path(self.translate_path(self.path))
        if not local_path.is_file():
            return False
        file_size = local_path.stat().st_size
        m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
        if not m:
            return False
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "" and end_s == "":
            return False
        if start_s == "":
            length = int(end_s)
            start = max(0, file_size - length)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else (file_size - 1)
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return True
        chunk_len = end - start + 1
        ctype = self.guess_type(str(local_path))
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(chunk_len))
        self.end_headers()
        with local_path.open("rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = f.read(min(65536, remaining))
                if not buf:
                    break
                try:
                    self.wfile.write(buf)
                except BrokenPipeError:
                    break
                remaining -= len(buf)
        return True

    def end_headers(self) -> None:
        if not self.path.startswith("/api/"):
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            target = "/gallery.html"
            if self.default_slug:
                sdir = self.results_dir / self.default_slug
                if (sdir / f"{self.default_slug}_player_vo.html").exists():
                    target = f"/{self.default_slug}/{self.default_slug}_player_vo.html"
                elif (sdir / f"{self.default_slug}_player.html").exists():
                    target = f"/{self.default_slug}/{self.default_slug}_player.html"
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", target)
            self.end_headers()
            return

        if parsed.path == "/api/studio/status":
            qs = parse_qs(parsed.query)
            slug = (qs.get("slug") or [self.default_slug or ""])[0]
            resp: dict[str, Any] = {"connected": True, "slug": slug}
            try:
                if slug:
                    sdir = _resolve_slug_dir(self.results_dir, slug)
                    resp.update(
                        {
                            "has_script": (sdir / "vo_script.json").exists(),
                            "has_vo_raw": (sdir / "vo_raw.wav").exists(),
                            "has_vo_track": (sdir / "vo_track.wav").exists(),
                            "has_captions": (sdir / "captions.json").exists(),
                            "has_cam_raw": _find_camera_video(sdir) is not None,
                            "has_camera_pip": (sdir / "camera_pip.json").exists(),
                        }
                    )
            except Exception as exc:
                resp["warning"] = str(exc)
            self._send_json(resp)
            return

        if parsed.path.startswith("/api/studio/job/"):
            job_id = parsed.path.split("/api/studio/job/", 1)[1].strip("/")
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                snap = _job_snapshot_locked(job) if job else None
            if snap is None:
                self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
            else:
                self._send_json(snap)
            return

        if self._serve_range_file():
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            # Streaming binary video upload (supports large 4K action-cam MP4s & webcam WebM takes!)
            if parsed.path == "/api/studio/upload-video":
                qs = parse_qs(parsed.query)
                slug = (qs.get("slug") or [self.default_slug or ""])[0]
                sdir = _resolve_slug_dir(self.results_dir, slug)
                ext = ((qs.get("ext") or [".mp4"])[0]).lower()
                if not ext.startswith("."):
                    ext = "." + ext
                if ext not in (".mp4", ".webm", ".mov", ".m4v", ".mkv"):
                    ext = ".mp4"
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2 * 1024 * 1024 * 1024:
                    raise ValueError(f"Invalid video upload size: {length}")

                # Clear older vo_cam_raw.* files of different extensions so only the newest take is active
                for old_ext in (".mp4", ".webm", ".mov", ".m4v", ".mkv"):
                    (sdir / f"vo_cam_raw{old_ext}").unlink(missing_ok=True)
                vid_path = sdir / f"vo_cam_raw{ext}"
                remaining = length
                with vid_path.open("wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(65536, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)

                # Optional cue markers header (JSON array)
                cue_path = sdir / "vo_cue_markers.json"
                cue_hdr = self.headers.get("X-Cue-Markers")
                cue_count = 0
                if cue_hdr:
                    try:
                        markers = json.loads(cue_hdr)
                        if isinstance(markers, list) and len(markers) >= 2:
                            cue_path.write_text(json.dumps({"markers": markers}, indent=2), encoding="utf-8")
                            cue_count = len(markers)
                        else:
                            cue_path.unlink(missing_ok=True)
                    except Exception:
                        cue_path.unlink(missing_ok=True)
                else:
                    cue_path.unlink(missing_ok=True)

                size_mb = round(vid_path.stat().st_size / (1024.0 * 1024.0), 2)
                self._send_json(
                    {
                        "ok": True,
                        "video_path": vid_path.name,
                        "size_mb": size_mb,
                        "cue_count": cue_count,
                    }
                )
                return

            payload = self._read_json_body()
            if parsed.path == "/api/studio/save-script":
                slug = str(payload.get("slug") or self.default_slug or "")
                sdir = _resolve_slug_dir(self.results_dir, slug)
                script_data = payload.get("script")
                if not isinstance(script_data, dict):
                    raise ValueError("Missing script object")
                script_data = _compute_script_stats(script_data)
                (sdir / "vo_script.json").write_text(json.dumps(script_data, indent=2, ensure_ascii=False), encoding="utf-8")
                (sdir / "vo_script.md").write_text(_render_script_markdown(script_data), encoding="utf-8")
                self._send_json(
                    {
                        "ok": True,
                        "total_words": script_data.get("total_words", 0),
                        "est_total_s": script_data.get("est_total_s", 0.0),
                    }
                )
                return

            if parsed.path == "/api/studio/upload-recording":
                slug = str(payload.get("slug") or self.default_slug or "")
                sdir = _resolve_slug_dir(self.results_dir, slug)
                b64 = str(payload.get("wav_base64") or "")
                if not b64:
                    raise ValueError("Missing wav_base64")
                raw_bytes = base64.b64decode(b64)
                ext = str(payload.get("ext") or ".wav").lower()
                if ext not in (".wav", ".webm", ".m4a", ".ogg", ".mp4", ".mp3"):
                    ext = ".wav"
                wav_path = sdir / "vo_raw.wav"
                if ext == ".wav":
                    wav_path.write_bytes(raw_bytes)
                else:
                    tmp_raw = sdir / f"vo_raw_upload{ext}"
                    tmp_raw.write_bytes(raw_bytes)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-loglevel", "error",
                            "-i", str(tmp_raw), "-ac", "1", "-ar", "48000",
                            "-c:a", "pcm_s16le", str(wav_path),
                        ],
                        check=True,
                    )
                    tmp_raw.unlink(missing_ok=True)
                cue_path = sdir / "vo_cue_markers.json"
                markers = payload.get("cue_markers") or []
                if isinstance(markers, list) and len(markers) >= 2:
                    cue_path.write_text(json.dumps({"markers": markers}, indent=2), encoding="utf-8")
                else:
                    cue_path.unlink(missing_ok=True)
                self._send_json(
                    {
                        "ok": True,
                        "wav_path": wav_path.name,
                        "size_kb": round(wav_path.stat().st_size / 1024.0, 1),
                        "cue_count": len(markers) if len(markers) >= 2 else 0,
                    }
                )
                return

            if parsed.path == "/api/studio/run":
                slug = str(payload.get("slug") or self.default_slug or "")
                sdir = _resolve_slug_dir(self.results_dir, slug)
                payload["slug"] = slug
                action = str(payload.get("action") or "")
                title, steps = _build_job_plan(action, sdir, payload)
                job_id = uuid.uuid4().hex[:10]
                now_ts = time.time()
                with JOBS_LOCK:
                    JOBS[job_id] = {
                        "id": job_id,
                        "action": action,
                        "slug": slug,
                        "title": title,
                        "status": "running",
                        "step": steps[0]["title"] if steps else "Starting...",
                        "steps": steps,
                        "progress_pct": 1.0,
                        "live_line": "",
                        "summary": "",
                        "error": "",
                        "log_tail": "",
                        "started_at": now_ts,
                        "finished_at": None,
                    }
                    init_snap = _job_snapshot_locked(JOBS[job_id])
                th = threading.Thread(
                    target=_execute_studio_job,
                    args=(job_id, self.results_dir, payload),
                    daemon=True,
                )
                th.start()
                self._send_json({"ok": True, "job_id": job_id, "job": init_snap})
                return

            self._send_json({"error": f"Unknown endpoint: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local Sketchnote Voice Studio server (localhost mic & 1-click auto-edit).")
    parser.add_argument("--slug", default=None, help="Default sketchnote slug to open (e.g. 13_rag_reranking_decision_9x16)")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results_svg", help="Path to results_svg directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Automatically open the Studio Player in the default browser")
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    handler_cls = partial(StudioRequestHandler, results_dir=results_dir, default_slug=args.slug)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}/"
    print(f"[studio_server] Serving {results_dir} at {url}")
    if args.slug:
        print(f"[studio_server] Default Studio Player: http://{args.host}:{args.port}/{args.slug}/{args.slug}_player_vo.html")
    print("[studio_server] Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[studio_server] Stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
