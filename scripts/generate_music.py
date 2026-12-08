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

"""Generate, loop/crossfade, normalize, and mix Lyria background music for sketchnote animations.

Uses Python stdlib + gemini-api CLI + ffmpeg/ffprobe only (no third-party packages required),
so both Approach A (uv run in svg_anim/) and Approach B/C (system python3 in scripts/) can import it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_MUSIC_MODEL = "lyria-3.5"
DEFAULT_MUSIC_PROMPT = (
    "Soft, warm, uplifting instrumental background music for a hand-drawn sketchnote explainer video. "
    "Gentle felt piano, subtle plucked acoustic guitar, soft marimba accents, and airy warm pads at a "
    "steady, relaxed 92 BPM in C major. Smooth, unobtrusive, cozy creative studio atmosphere with consistent "
    "mellow dynamics and no abrupt loud drops. Strictly instrumental only, no vocals, no singing, no lyrics, "
    "no spoken words."
)
DEFAULT_MIX_MUSIC_DB = -26.0
DEFAULT_SOLO_MUSIC_DB = -18.0
DEFAULT_CROSSFADE_S = 3.0
DEFAULT_FADE_IN_S = 0.35
DEFAULT_FADE_OUT_S = 2.5
DEFAULT_PEAK_CEIL_DB = -1.5

_VOCAL_HINT_RE = re.compile(
    r"\b(vocal|vocals|lyric|lyrics|sing|singing|singer|voice|choir|rap|spoken)\b",
    re.IGNORECASE,
)


def add_music_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared Lyria background music CLI arguments to an ArgumentParser."""
    parser.add_argument(
        "--audio-mode",
        choices=["foley", "mix", "music"],
        default=None,
        help=(
            "Audio track mode: 'foley' (pen/brush sounds only), 'mix' (pen/brush + background music), "
            "or 'music' (background music only, replacing pen/brush sounds). Auto-selects 'mix' when "
            "--music, --music-prompt, or --music-file is passed."
        ),
    )
    parser.add_argument(
        "--music",
        action="store_true",
        help="Enable Lyria background music using --music-prompt or the default soft instrumental prompt.",
    )
    parser.add_argument(
        "--music-prompt",
        default=None,
        help="Custom prompt/style/mood to influence Lyria background music generation (implies --music).",
    )
    parser.add_argument(
        "--music-prompt-raw",
        action="store_true",
        help="Send --music-prompt verbatim to Lyria without instrumental/duration wrapper guidance.",
    )
    parser.add_argument(
        "--music-model",
        default=DEFAULT_MUSIC_MODEL,
        help=f"Lyria model ID (e.g. lyria-3.5, lyria-3-pro-preview, lyria-3-clip-preview; default: {DEFAULT_MUSIC_MODEL}).",
    )
    parser.add_argument(
        "--music-file",
        type=Path,
        default=None,
        help="Use an existing local audio file (MP3/WAV/OGG/M4A) instead of calling Lyria (implies --music).",
    )
    parser.add_argument(
        "--music-out",
        type=Path,
        default=None,
        help="Optional explicit output path for the raw generated Lyria audio track.",
    )
    parser.add_argument(
        "--music-db",
        type=float,
        default=None,
        help=(
            f"Target background music RMS loudness in dBFS (default: {DEFAULT_MIX_MUSIC_DB} in mix mode, "
            f"{DEFAULT_SOLO_MUSIC_DB} in music-only mode)."
        ),
    )
    parser.add_argument(
        "--music-crossfade",
        type=float,
        default=DEFAULT_CROSSFADE_S,
        help=f"Equal-power crossfade duration in seconds when looping shorter tracks (default: {DEFAULT_CROSSFADE_S}).",
    )
    parser.add_argument(
        "--music-fade-out",
        type=float,
        default=DEFAULT_FADE_OUT_S,
        help=f"Smooth ending fade-out duration in seconds (default: {DEFAULT_FADE_OUT_S}).",
    )


def resolve_music_config(
    args: argparse.Namespace | None = None,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve normalized background music configuration from CLI args and optional fallback dict."""
    fb = dict(fallback or {})

    arg_mode = getattr(args, "audio_mode", None) if args is not None else None
    arg_music = bool(getattr(args, "music", False)) if args is not None else False
    arg_prompt = getattr(args, "music_prompt", None) if args is not None else None
    arg_raw = bool(getattr(args, "music_prompt_raw", False)) if args is not None else False
    arg_model = getattr(args, "music_model", None) if args is not None else None
    arg_file = getattr(args, "music_file", None) if args is not None else None
    arg_out = getattr(args, "music_out", None) if args is not None else None
    arg_db = getattr(args, "music_db", None) if args is not None else None
    arg_xfade = getattr(args, "music_crossfade", None) if args is not None else None
    arg_fade_out = getattr(args, "music_fade_out", None) if args is not None else None

    if arg_mode == "foley":
        enabled = False
        audio_mode = "foley"
    elif arg_mode in ("mix", "music") or arg_music or arg_prompt or arg_file is not None:
        enabled = True
        audio_mode = arg_mode or "mix"
    elif fb.get("enabled") and fb.get("audio_mode") in ("mix", "music"):
        enabled = True
        audio_mode = str(fb["audio_mode"])
    else:
        enabled = False
        audio_mode = "foley"

    prompt = arg_prompt if arg_prompt is not None else fb.get("prompt")
    raw_prompt = arg_raw or bool(fb.get("raw_prompt", False))
    model = str(arg_model or fb.get("model") or DEFAULT_MUSIC_MODEL)

    music_file: Path | None = arg_file
    if music_file is None and fb.get("music_file"):
        music_file = Path(fb["music_file"])

    music_out: Path | None = arg_out
    if music_out is None and fb.get("music_out"):
        music_out = Path(fb["music_out"])

    if arg_db is not None:
        target_rms_db = float(arg_db)
    elif fb.get("target_rms_db") is not None:
        target_rms_db = float(fb["target_rms_db"])
    else:
        target_rms_db = DEFAULT_SOLO_MUSIC_DB if audio_mode == "music" else DEFAULT_MIX_MUSIC_DB

    crossfade_s = float(arg_xfade if arg_xfade is not None else fb.get("crossfade_s", DEFAULT_CROSSFADE_S))
    fade_out_s = float(arg_fade_out if arg_fade_out is not None else fb.get("fade_out_s", DEFAULT_FADE_OUT_S))

    return {
        "enabled": enabled,
        "audio_mode": audio_mode,
        "prompt": prompt,
        "raw_prompt": raw_prompt,
        "model": model,
        "music_file": music_file,
        "music_out": music_out,
        "target_rms_db": target_rms_db,
        "crossfade_s": max(0.0, crossfade_s),
        "fade_out_s": max(0.0, fade_out_s),
    }


def build_music_prompt(
    user_prompt: str | None,
    target_duration_s: float | None = None,
    model: str = DEFAULT_MUSIC_MODEL,
    raw_prompt: bool = False,
) -> str:
    """Build a Lyria music prompt from optional user guidance and target video duration."""
    if raw_prompt and user_prompt and user_prompt.strip():
        return user_prompt.strip()

    parts: list[str] = []
    if user_prompt and user_prompt.strip():
        base = user_prompt.strip()
        if base[-1] not in ".!?":
            base += "."
        parts.append(base)
        if not _VOCAL_HINT_RE.search(base):
            parts.append("Strictly instrumental only, no vocals, no lyrics.")
        parts.append("Smooth, balanced background-music dynamics suitable for an animated sketchnote video.")
    else:
        parts.append(DEFAULT_MUSIC_PROMPT)

    if model == "lyria-3-clip-preview":
        parts.append(
            "Compose a cohesive 30-second instrumental motif with steady energy that loops smoothly via crossfade."
        )
    elif target_duration_s is not None and target_duration_s > 0.0:
        ask_s = int(min(180, max(30, math.ceil((target_duration_s + 4.0) / 5.0) * 5)))
        mm, ss = divmod(ask_s, 60)
        parts.append(
            f"Target duration: approximately {ask_s} seconds (0:00 - {mm}:{ss:02d}). "
            "Keep a continuous, cohesive musical flow from start to finish so it covers the full video cleanly "
            "or loops smoothly if extended."
        )

    return " ".join(parts)


def probe_audio(path: Path) -> dict[str, Any]:
    """Probe audio stream duration, sample rate, channels, and codec via ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    streams = data.get("streams") or []
    stream = streams[0] if streams else {}
    fmt = data.get("format") or {}

    dur = None
    for raw_val in (stream.get("duration"), fmt.get("duration")):
        if raw_val is not None:
            try:
                v = float(raw_val)
                if math.isfinite(v) and v > 0.0:
                    dur = v
                    break
            except (TypeError, ValueError):
                pass
    if dur is None:
        raise RuntimeError(f"Could not determine audio duration for {path}")

    return {
        "duration_s": round(dur, 4),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "codec": str(stream.get("codec_name") or ""),
    }


def _video_has_audio(path: Path) -> bool:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    return bool(data.get("streams"))


def _probe_media_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def measure_rms_and_peak_db(path: Path) -> tuple[float, float]:
    """Measure mean RMS (mean_volume) and peak (max_volume) dBFS using ffmpeg volumedetect."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    stderr = proc.stderr
    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", stderr)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", stderr)
    mean_db = float(m_mean.group(1)) if m_mean else -91.0
    max_db = float(m_max.group(1)) if m_max else -91.0
    return mean_db, max_db


def detect_loop_bounds(
    path: Path,
    src_dur: float,
    noise_db: float = -48.0,
    min_sil_s: float = 0.25,
) -> tuple[float, float]:
    """Trim leading and trailing dead silence before crossfade looping so seams stay musical."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(path),
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_sil_s}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stderr = proc.stderr
    starts = [float(x) for x in re.findall(r"silence_start:\s*([-\d.]+)", stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([-\d.]+)", stderr)]

    trim_start = 0.0
    trim_end = src_dur

    if starts and starts[0] <= 0.05 and ends:
        trim_start = min(max(0.0, ends[0]), src_dur * 0.15)

    # Check either a closed trailing silence interval ending near EOF or an unclosed trailing silence_start.
    if len(starts) > len(ends):
        last_start = starts[-1]
        if last_start >= src_dur * 0.50:
            trim_end = min(trim_end, max(last_start, src_dur * 0.70))
    elif starts and ends and len(starts) == len(ends):
        if ends[-1] >= src_dur - 0.15:
            trim_end = min(trim_end, max(starts[-1], src_dur * 0.70))

    if (trim_end - trim_start) < max(4.0, src_dur * 0.50):
        return 0.0, src_dur
    return round(trim_start, 4), round(trim_end, 4)


def generate_lyria_music(
    prompt: str,
    out_path: Path,
    model: str = DEFAULT_MUSIC_MODEL,
) -> dict[str, Any]:
    """Invoke `gemini-api music` and return metadata + actual saved audio path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gemini-api",
        "music",
        prompt,
        "-m",
        model,
        "--out",
        str(out_path),
        "-o",
        "json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"gemini-api music failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    resp = json.loads(proc.stdout)
    actual_path = Path(resp.get("path") or out_path)
    if not actual_path.exists():
        raise FileNotFoundError(f"Lyria output file missing at {actual_path}")

    info = probe_audio(actual_path)
    return {
        "model": model,
        "prompt": prompt,
        "raw_path": str(actual_path),
        "raw_duration_s": info["duration_s"],
        "sample_rate": info["sample_rate"],
        "channels": info["channels"],
        "codec": info["codec"],
        "response_id": resp.get("response_id"),
    }


def fit_music_to_duration(
    src_path: Path,
    target_duration_s: float,
    out_wav: Path,
    target_rms_db: float = DEFAULT_MIX_MUSIC_DB,
    peak_ceil_db: float = DEFAULT_PEAK_CEIL_DB,
    crossfade_s: float = DEFAULT_CROSSFADE_S,
    fade_in_s: float = DEFAULT_FADE_IN_S,
    fade_out_s: float = DEFAULT_FADE_OUT_S,
    sr: int = 48000,
    out_mp3: Path | None = None,
) -> dict[str, Any]:
    """Trim or equal-power crossfade-loop src_path to exact target_duration_s, fade in/out, and RMS-normalize."""
    src_path = Path(src_path)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    target_duration_s = max(0.25, float(target_duration_s))
    src_info = probe_audio(src_path)
    src_dur = float(src_info["duration_s"])

    fi = min(max(0.0, fade_in_s), target_duration_s * 0.10)
    fo = min(max(0.0, fade_out_s), target_duration_s * 0.18)
    fo_st = max(0.0, target_duration_s - fo)

    with tempfile.TemporaryDirectory(prefix="fit_music_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "fitted_raw.wav"

        if src_dur >= target_duration_s - 0.05:
            looped = False
            loop_count = 1
            effective_xfade = 0.0
            trim_bounds = (0.0, src_dur)
            fc = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,"
                f"apad,atrim=0:{target_duration_s:.6f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fi:.4f}:curve=qsin,"
                f"afade=t=out:st={fo_st:.4f}:d={fo:.4f}:curve=qsin[out]"
            )
        else:
            looped = True
            trim_start, trim_end = detect_loop_bounds(src_path, src_dur)
            trim_bounds = (trim_start, trim_end)
            usable_dur = max(0.5, trim_end - trim_start)
            effective_xfade = min(max(0.0, crossfade_s), max(0.25, usable_dur * 0.22))
            if effective_xfade >= usable_dur * 0.45:
                effective_xfade = usable_dur * 0.25
            step = max(0.25, usable_dur - effective_xfade)
            loop_count = max(2, 1 + math.ceil(max(0.0, target_duration_s - usable_dur) / step))

            split_labels = "".join(f"[c{i}]" for i in range(loop_count))
            chains = [
                f"[0:a]aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,"
                f"atrim=start={trim_start:.6f}:end={trim_end:.6f},asetpts=PTS-STARTPTS,"
                f"asplit={loop_count}{split_labels}"
            ]
            if effective_xfade > 0.02:
                chains.append(
                    f"[c0][c1]acrossfade=d={effective_xfade:.4f}:c1=qsin:c2=qsin[m1]"
                )
                for i in range(2, loop_count):
                    chains.append(
                        f"[m{i - 1}][c{i}]acrossfade=d={effective_xfade:.4f}:c1=qsin:c2=qsin[m{i}]"
                    )
                last_lbl = f"m{loop_count - 1}"
            else:
                concat_in = "".join(f"[c{i}]" for i in range(loop_count))
                chains.append(f"{concat_in}concat=n={loop_count}:v=0:a=1[mcat]")
                last_lbl = "mcat"

            chains.append(
                f"[{last_lbl}]apad,atrim=0:{target_duration_s:.6f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fi:.4f}:curve=qsin,"
                f"afade=t=out:st={fo_st:.4f}:d={fo:.4f}:curve=qsin[out]"
            )
            fc = ";".join(chains)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src_path),
                "-filter_complex",
                fc,
                "-map",
                "[out]",
                "-c:a",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(tmp_wav),
            ],
            check=True,
        )

        mean_db, _ = measure_rms_and_peak_db(tmp_wav)
        gain_db = max(-36.0, min(18.0, float(target_rms_db) - mean_db))
        peak_lim = 10.0 ** (float(peak_ceil_db) / 20.0)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-af",
                f"volume={gain_db:.2f}dB,alimiter=limit={peak_lim:.4f}:attack=5:release=60:level=disabled",
                "-c:a",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(out_wav),
            ],
            check=True,
        )

    final_rms_db, final_peak_db = measure_rms_and_peak_db(out_wav)
    fitted_info = probe_audio(out_wav)

    mp3_str: str | None = None
    if out_mp3 is not None:
        out_mp3 = Path(out_mp3)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(out_wav),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(out_mp3),
            ],
            check=True,
        )
        mp3_str = str(out_mp3)

    return {
        "raw_duration_s": src_dur,
        "target_duration_s": round(target_duration_s, 4),
        "fitted_duration_s": fitted_info["duration_s"],
        "fitted_wav": str(out_wav),
        "fitted_mp3": mp3_str,
        "looped": looped,
        "loop_count": loop_count,
        "trim_bounds_s": [trim_bounds[0], trim_bounds[1]],
        "crossfade_s": round(effective_xfade, 3),
        "fade_in_s": round(fi, 3),
        "fade_out_s": round(fo, 3),
        "gain_applied_db": round(gain_db, 2),
        "target_rms_db": round(float(target_rms_db), 2),
        "measured_rms_db": round(final_rms_db, 2),
        "measured_peak_db": round(final_peak_db, 2),
    }


def prepare_background_music(
    target_duration_s: float,
    out_dir: Path,
    slug: str,
    music_cfg: dict[str, Any],
    sr: int = 48000,
    meta_filename: str = "music_meta.json",
) -> dict[str, Any]:
    """Generate (or load) background music, fit it to target_duration_s, and persist music_meta*.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    music_file = music_cfg.get("music_file")
    if music_file is not None:
        src_path = Path(music_file)
        if not src_path.exists():
            raise FileNotFoundError(f"Music file not found: {src_path}")
        raw_info = probe_audio(src_path)
        gen_meta = {
            "source": "file",
            "model": None,
            "prompt": music_cfg.get("prompt"),
            "raw_path": str(src_path),
            "raw_duration_s": raw_info["duration_s"],
            "sample_rate": raw_info["sample_rate"],
            "channels": raw_info["channels"],
            "codec": raw_info["codec"],
            "response_id": None,
        }
    else:
        model = str(music_cfg.get("model") or DEFAULT_MUSIC_MODEL)
        prompt = build_music_prompt(
            music_cfg.get("prompt"),
            target_duration_s=target_duration_s,
            model=model,
            raw_prompt=bool(music_cfg.get("raw_prompt", False)),
        )
        raw_out = Path(music_cfg["music_out"]) if music_cfg.get("music_out") else (out_dir / f"{slug}_music_raw.mp3")
        lyria_res = generate_lyria_music(prompt=prompt, out_path=raw_out, model=model)
        src_path = Path(lyria_res["raw_path"])
        gen_meta = {
            "source": "lyria",
            **lyria_res,
        }

    fitted_wav = out_dir / f"{slug}_music_fitted.wav"
    fitted_mp3 = out_dir / f"{slug}_music_fitted.mp3"
    fit_meta = fit_music_to_duration(
        src_path=src_path,
        target_duration_s=target_duration_s,
        out_wav=fitted_wav,
        target_rms_db=float(music_cfg.get("target_rms_db", DEFAULT_MIX_MUSIC_DB)),
        crossfade_s=float(music_cfg.get("crossfade_s", DEFAULT_CROSSFADE_S)),
        fade_out_s=float(music_cfg.get("fade_out_s", DEFAULT_FADE_OUT_S)),
        sr=sr,
        out_mp3=fitted_mp3,
    )

    meta = {
        "slug": slug,
        "audio_mode": music_cfg.get("audio_mode", "mix"),
        **gen_meta,
        **fit_meta,
    }
    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[generate_music] mode={meta['audio_mode']} source={meta['source']} "
        f"raw={meta['raw_duration_s']:.2f}s -> fitted={meta['fitted_duration_s']:.2f}s "
        f"(looped={meta['looped']} x{meta['loop_count']}, xfade={meta['crossfade_s']}s, "
        f"rms={meta['measured_rms_db']} dBFS) -> {fitted_wav}"
    )
    return meta


def mix_music_into_video(
    input_mp4: Path,
    output_mp4: Path,
    fitted_music_wav: Path,
    audio_mode: str = "mix",
    foley_gain_db: float = 0.0,
) -> None:
    """Mix or replace audio on an existing MP4 without re-encoding video."""
    input_mp4 = Path(input_mp4)
    output_mp4 = Path(output_mp4)
    fitted_music_wav = Path(fitted_music_wav)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    has_audio = _video_has_audio(input_mp4)
    in_place = input_mp4.resolve() == output_mp4.resolve()

    with tempfile.TemporaryDirectory(prefix="mix_music_") as tmp_dir:
        target_out = Path(tmp_dir) / "muxed.mp4" if in_place else output_mp4
        if audio_mode == "music" or not has_audio:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(input_mp4),
                "-i",
                str(fitted_music_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(target_out),
            ]
        else:
            fc = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"volume={foley_gain_db:.2f}dB[a0];"
                f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:normalize=0,"
                f"alimiter=limit=0.84:attack=5:release=50:level=disabled[aout]"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(input_mp4),
                "-i",
                str(fitted_music_wav),
                "-filter_complex",
                fc,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(target_out),
            ]
        subprocess.run(cmd, check=True)
        if in_place:
            target_out.replace(output_mp4)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate, crossfade-loop, normalize, and optionally mux Lyria background music."
    )
    parser.add_argument("--duration", type=float, default=None, help="Target music duration in seconds")
    parser.add_argument("--timeline", type=Path, default=None, help="Read target duration & slug from timeline.json")
    parser.add_argument("--video", type=Path, default=None, help="Optional input MP4 to probe duration and remux")
    parser.add_argument("--output", type=Path, default=None, help="Optional output MP4 when --video is provided")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for raw/fitted music & music_meta.json")
    parser.add_argument("--slug", default=None, help="Filename prefix slug for generated assets")
    parser.add_argument("--sr", type=int, default=48000, help="Output sample rate in Hz (default: 48000)")
    add_music_args(parser)
    args = parser.parse_args()

    # Default --music ON when user invokes generate_music.py directly unless --audio-mode foley was requested
    if args.audio_mode != "foley" and not args.music and not args.music_prompt and args.music_file is None:
        args.music = True

    music_cfg = resolve_music_config(args)
    if not music_cfg["enabled"]:
        print(json.dumps({"enabled": False, "audio_mode": "foley"}, indent=2))
        return 0

    duration_s = args.duration
    tl_slug = None
    if args.timeline is not None:
        tl = json.loads(args.timeline.read_text(encoding="utf-8"))
        if duration_s is None:
            duration_s = float(tl["duration"])
        tl_slug = tl.get("slug")
    if duration_s is None and args.video is not None:
        duration_s = _probe_media_duration(args.video)
    if duration_s is None:
        parser.error("Provide --duration, --timeline, or --video to determine target music length.")

    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.output is not None:
        out_dir = args.output.parent
    elif args.video is not None:
        out_dir = args.video.parent
    elif args.timeline is not None:
        out_dir = args.timeline.parent
    else:
        out_dir = Path(".")

    slug = args.slug or tl_slug or (args.video.stem if args.video is not None else "sketchnote")

    meta = prepare_background_music(
        target_duration_s=float(duration_s),
        out_dir=out_dir,
        slug=slug,
        music_cfg=music_cfg,
        sr=args.sr,
    )

    if args.video is not None:
        out_mp4 = args.output or args.video
        mix_music_into_video(
            input_mp4=args.video,
            output_mp4=out_mp4,
            fitted_music_wav=Path(meta["fitted_wav"]),
            audio_mode=music_cfg["audio_mode"],
        )
        meta["output_video"] = str(out_mp4)

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
