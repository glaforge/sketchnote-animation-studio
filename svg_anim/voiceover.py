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

"""Script Studio, Gemini TTS synthesis, EN/FR human recording auto-editor, and scipy word aligner.

Subcommands:
  draft-script    Draft a natural, read-aloud narration script (vo_script.json + vo_script.md)
                  from upscaled_4k_<slug>.jpg + structure_plan.json.
  sync-script     Sync edits made in vo_script.md back into vo_script.json.
  tts             Synthesize per-section Gemini TTS clips (gemini-3.8-flash-tts) with caching
                  and pure-Gemini + scipy word alignment -> vo_sections.json.
  edit-recording  Clean a raw human recording (EN/FR filler & retake removal, pause tightening,
                  broadcast polish, section mapping) -> vo_edits.json + vo_sections.json.
  apply-edits     Re-apply a manually tweaked vo_edits.json locally (zero API calls).
  assemble        Place vo_sections.json onto timeline.json -> vo_track.wav, captions.json,
                  captions.srt, captions.vtt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

SAMPLE_RATE = 48000
DEFAULT_VO_LEAD_IN_S = 0.50
DEFAULT_SCRIPT_MODEL = "gemini-4-neon"
DEFAULT_ALIGN_MODEL = "gemini-3.8-flash"
DEFAULT_EDIT_MODEL = "gemini-4-neon"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_TTS_VOICE = "Puck"

LANG_TO_BCP47 = {
    "en": "en-US",
    "fr": "fr-FR",
}

FILLER_LEXICON = {
    "en": {
        "um", "umm", "ummm", "uh", "uhh", "uhhh", "er", "err", "errr", "erm", "hmm", "hmmm", "ah", "ahh",
    },
    "fr": {
        "euh", "euhh", "euhhh", "heu", "heuu", "ben", "bah", "hmm", "hmmm", "hein", "uh", "um", "err", "errr",
    },
}

DEFAULT_SECTION_ACCENTS = [
    "#FFE566",  # warm yellow
    "#FFCCD5",  # soft coral pink
    "#BDE0FE",  # sky blue
    "#C7F2D0",  # mint green
    "#E2CFEA",  # soft lavender
    "#FFD6A5",  # peach
    "#BEE9E8",  # aqua
    "#FFE566",
]


# ---------------------------------------------------------------------------
# Low-level audio I/O & FFmpeg utilities
# ---------------------------------------------------------------------------

def _read_wav_mono(path: Path, target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Read a WAV file into float64 mono in [-1, 1], resampled to target_sr if needed."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if sr != target_sr and len(data) > 0:
        g = math.gcd(sr, target_sr)
        data = signal.resample_poly(data, target_sr // g, sr // g)
        sr = target_sr
    return data, sr


def _write_wav_mono(path: Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write float64 mono [-1, 1] array as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _ffmpeg_polish_voice(
    input_audio: Path,
    output_wav: Path,
    sr: int = SAMPLE_RATE,
    denoise: bool = True,
    target_lufs: float = -16.0,
    speed: float = 1.0,
) -> Path:
    """Convert any audio format to clean broadcast-polished 48kHz mono WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    filters = ["highpass=f=80", "lowpass=f=15500"]
    if denoise:
        filters.append("afftdn=nf=-25:tn=1")
    filters.append("acompressor=threshold=-20dB:ratio=2.8:attack=10:release=120:makeup=1.5dB")
    if abs(speed - 1.0) >= 0.01:
        clamped = max(0.75, min(1.35, float(speed)))
        filters.append(f"atempo={clamped:.4f}")
    filters.append(f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-af",
        ",".join(filters),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True)
    return output_wav


def _ffmpeg_loudnorm_wav(input_wav: Path, output_wav: Path, target_lufs: float = -16.0, sr: int = SAMPLE_RATE) -> Path:
    """Apply EBU R128 loudness normalization to a mono WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_wav),
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-af",
        f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True)
    return output_wav


# ---------------------------------------------------------------------------
# Scipy acoustic analysis (VAD, speech islands, valley snapping, onset alignment)
# ---------------------------------------------------------------------------

def _rms_envelope(audio: np.ndarray, sr: int, hop_ms: float = 10.0, win_ms: float = 25.0) -> tuple[np.ndarray, float]:
    """Compute smoothed short-time RMS envelope (linear) and hop duration in seconds."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(hop, int(round(sr * win_ms / 1000.0)))
    if len(audio) == 0:
        return np.zeros(1, dtype=np.float64), hop / float(sr)
    sq = audio * audio
    kernel = np.ones(win, dtype=np.float64) / float(win)
    ma = np.convolve(sq, kernel, mode="same")
    env = np.sqrt(np.maximum(0.0, ma[::hop]))
    return env, hop / float(sr)


def _spectral_flux(audio: np.ndarray, sr: int, hop_ms: float = 10.0) -> tuple[np.ndarray, float]:
    """Compute half-wave rectified spectral flux onset curve."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    nperseg = min(len(audio), max(256, hop * 2))
    if len(audio) < nperseg:
        return np.zeros(1, dtype=np.float64), hop / float(sr)
    noverlap = max(0, nperseg - hop)
    _, _, zxx = signal.stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.log1p(10.0 * np.abs(zxx))
    diff = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
    flux = diff.mean(axis=0)
    return flux, hop / float(sr)


def detect_speech_islands(
    audio: np.ndarray,
    sr: int,
    min_silence_s: float = 0.16,
    min_speech_s: float = 0.06,
    pad_s: float = 0.025,
    noise_floor: float | None = None,
) -> list[tuple[float, float]]:
    """Detect active speech intervals [(t0, t1), ...] using adaptive noise-floor RMS VAD."""
    dur = len(audio) / float(sr)
    if dur <= 0.02:
        return []
    env, hop_s = _rms_envelope(audio, sr, hop_ms=10.0, win_ms=25.0)
    peak = float(np.percentile(env, 98)) if len(env) else 0.0
    if peak < 1e-5:
        return []
    # Never let a speech-dense short clip inflate noise_floor with quiet vowels/consonants
    if noise_floor is None:
        nf = min(float(np.percentile(env, 4)), peak * 0.015)
    else:
        nf = min(float(noise_floor), peak * 0.025)
    # Adaptive threshold: low enough (-33 dB) to preserve soft trailing consonants (-er, -s, -ce, -m)
    thresh = max(nf * 2.2, peak * 0.024, 0.0025)
    active = env >= thresh

    # Close tiny gaps shorter than min_silence_s
    min_sil_frames = max(1, int(round(min_silence_s / hop_s)))
    min_sp_frames = max(1, int(round(min_speech_s / hop_s)))

    # Morphological closing on boolean active mask
    out = active.copy()
    i = 0
    n = len(out)
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_sil_frames:
                out[i:j] = True
            i = j
        else:
            i += 1

    islands: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) >= min_sp_frames:
                t0 = max(0.0, i * hop_s - pad_s)
                t1 = min(dur, j * hop_s + pad_s)
                if islands and t0 <= islands[-1][1] + 0.02:
                    islands[-1] = (islands[-1][0], max(islands[-1][1], t1))
                else:
                    islands.append((round(t0, 4), round(t1, 4)))
            i = j
        else:
            i += 1
    return islands


def trim_silence_edges(
    audio: np.ndarray,
    sr: int,
    lead_pad_s: float = 0.040,
    tail_pad_s: float = 0.090,
    noise_floor: float | None = None,
) -> tuple[np.ndarray, float]:
    """Trim leading and trailing silence, returning (trimmed_audio, trim_offset_s)."""
    islands = detect_speech_islands(
        audio, sr, min_silence_s=0.14, min_speech_s=0.04, pad_s=0.015, noise_floor=noise_floor
    )
    if not islands:
        return audio, 0.0
    t0 = max(0.0, islands[0][0] - lead_pad_s)
    t1 = min(len(audio) / float(sr), islands[-1][1] + tail_pad_s)
    s0 = int(round(t0 * sr))
    s1 = min(len(audio), int(round(t1 * sr)))
    if s1 <= s0 + int(0.05 * sr):
        return audio, 0.0
    trimmed = audio[s0:s1].copy()
    # Gentle 10ms edge fades
    fade_n = min(int(0.010 * sr), len(trimmed) // 4)
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))
        trimmed[:fade_n] *= ramp
        trimmed[-fade_n:] *= ramp[::-1]
    return trimmed, t0


def snap_to_energy_valley(
    audio: np.ndarray,
    sr: int,
    t_approx: float,
    search_lo: float,
    search_hi: float,
    env: np.ndarray | None = None,
    hop_s: float = 0.01,
) -> float:
    """Snap a cut timestamp to the lowest local RMS energy valley and nearest zero-crossing."""
    dur = len(audio) / float(sr)
    lo = max(0.0, min(dur, search_lo))
    hi = max(lo, min(dur, search_hi))
    if hi - lo <= 0.005:
        return max(0.0, min(dur, t_approx))
    if env is None:
        env, hop_s = _rms_envelope(audio, sr, hop_ms=10.0, win_ms=20.0)
    i0 = max(0, int(math.floor(lo / hop_s)))
    i1 = min(len(env) - 1, int(math.ceil(hi / hop_s)))
    if i1 <= i0:
        best_t = t_approx
    else:
        sub = env[i0 : i1 + 1]
        # Slight quadratic preference for staying close to t_approx among equally silent frames
        ts = np.arange(i0, i1 + 1) * hop_s
        max_e = float(np.max(sub)) + 1e-8
        penalty = 0.08 * max_e * ((ts - t_approx) / max(0.05, hi - lo)) ** 2
        best_idx = int(np.argmin(sub + penalty)) + i0
        best_t = float(best_idx * hop_s)

    # Fine-snap to nearest zero-crossing within ±4ms
    center = int(round(best_t * sr))
    z_rad = int(round(0.004 * sr))
    z0 = max(1, center - z_rad)
    z1 = min(len(audio) - 1, center + z_rad)
    if z1 > z0:
        seg = audio[z0:z1]
        crossings = np.where((seg[:-1] <= 0.0) != (seg[1:] <= 0.0))[0]
        if len(crossings) > 0:
            zc = z0 + int(crossings[np.argmin(np.abs((z0 + crossings) - center))])
            best_t = zc / float(sr)
    return round(max(0.0, min(dur, best_t)), 4)


def splice_segments_crossfade(
    audio: np.ndarray,
    sr: int,
    keep_spans: list[tuple[float, float, float]],
    xfade_s: float = 0.015,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Splice (orig_start_s, orig_end_s, pause_after_s) spans with equal-power crossfades.

    Returns (spliced_audio, mapping) where mapping is [(orig_t0, orig_t1, new_t0), ...].
    """
    if not keep_spans:
        return np.zeros(0, dtype=np.float64), []

    xfade_n = max(8, int(round(xfade_s * sr)))
    chunks: list[np.ndarray] = []
    mapping: list[tuple[float, float, float]] = []
    out_cursor_samples = 0

    for idx, (t0, t1, pause_after) in enumerate(keep_spans):
        s0 = max(0, min(len(audio), int(round(t0 * sr))))
        s1 = max(s0, min(len(audio), int(round(t1 * sr))))
        seg = audio[s0:s1].copy()
        if len(seg) == 0:
            continue

        # Smooth tiny edge fades
        edge = min(xfade_n, len(seg) // 4)
        if edge > 2:
            ramp = np.sin(np.linspace(0.0, 0.5 * math.pi, edge))
            seg[:edge] *= ramp
            seg[-edge:] *= ramp[::-1]

        if chunks and pause_after <= 0.002 and out_cursor_samples >= xfade_n and len(seg) >= xfade_n:
            # Overlap-add equal-power crossfade with previous chunk
            prev = chunks[-1]
            ov = min(xfade_n, len(prev) // 2, len(seg) // 2)
            if ov > 4:
                t_lin = np.linspace(0.0, 0.5 * math.pi, ov)
                fade_out = np.cos(t_lin)
                fade_in = np.sin(t_lin)
                prev[-ov:] = prev[-ov:] * fade_out + seg[:ov] * fade_in
                rem = seg[ov:]
                new_t0 = (out_cursor_samples - ov) / float(sr)
                mapping.append((t0, t1, round(new_t0, 4)))
                chunks.append(rem)
                out_cursor_samples += len(rem)
            else:
                new_t0 = out_cursor_samples / float(sr)
                mapping.append((t0, t1, round(new_t0, 4)))
                chunks.append(seg)
                out_cursor_samples += len(seg)
        else:
            new_t0 = out_cursor_samples / float(sr)
            mapping.append((t0, t1, round(new_t0, 4)))
            chunks.append(seg)
            out_cursor_samples += len(seg)

        if pause_after > 0.002 and idx < len(keep_spans) - 1:
            p_n = int(round(pause_after * sr))
            if p_n > 0:
                chunks.append(np.zeros(p_n, dtype=np.float64))
                out_cursor_samples += p_n

    if not chunks:
        return np.zeros(0, dtype=np.float64), []
    return np.concatenate(chunks), mapping


def _estimate_syllables(word: str) -> float:
    """Rough language-agnostic syllable weight (EN/FR) for acoustic timing fallback."""
    clean = re.sub(r"[^a-zA-ZÀ-ÿ0-9]", "", word).lower()
    if not clean:
        return 0.6
    if clean.isdigit():
        return max(1.0, len(clean) * 0.9)
    groups = re.findall(r"[aeiouyàâäéèêëîïôöùûü]+", clean)
    syl = max(1, len(groups))
    # Punctuation trailing pause weight
    punct_bonus = 0.0
    if word.endswith((".", "!", "?")):
        punct_bonus = 0.85
    elif word.endswith((",", ";", ":", "—")):
        punct_bonus = 0.45
    return float(syl) + 0.15 * min(len(clean), 10) * 0.25 + punct_bonus


def _fallback_syllable_align(words: list[str], audio: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """Distribute known words across scipy-detected speech islands proportionally to syllable weights."""
    dur = len(audio) / float(sr)
    if not words:
        return []
    islands = detect_speech_islands(audio, sr, min_silence_s=0.14, min_speech_s=0.05, pad_s=0.015)
    if not islands:
        islands = [(0.0, max(0.05, dur))]

    weights = [_estimate_syllables(w) for w in words]
    total_w = sum(weights) or 1.0
    island_durs = [max(0.02, b - a) for a, b in islands]
    total_speech = sum(island_durs) or max(0.05, dur)

    # Map cumulative normalized progress [0, 1] -> time inside speech islands
    def map_u_to_time(u: float) -> float:
        target = max(0.0, min(total_speech, u * total_speech))
        acc = 0.0
        for (a, b), d in zip(islands, island_durs):
            if target <= acc + d + 1e-9:
                return a + (target - acc)
            acc += d
        return islands[-1][1]

    out: list[dict[str, Any]] = []
    acc_w = 0.0
    for w, wt in zip(words, weights):
        t0 = map_u_to_time(acc_w / total_w)
        acc_w += wt
        t1 = map_u_to_time(acc_w / total_w)
        if t1 <= t0 + 0.03:
            t1 = min(dur, t0 + 0.05)
        out.append({"word": w, "start_s": round(t0, 3), "end_s": round(t1, 3)})
    return out


# ---------------------------------------------------------------------------
# Gemini CLI helpers (Pure-Gemini via gemini-api)
# ---------------------------------------------------------------------------

def _call_gemini_json(
    prompt: str,
    schema: dict[str, Any],
    inputs: list[Path] | None = None,
    model: str = DEFAULT_SCRIPT_MODEL,
    system: str | None = None,
) -> dict[str, Any]:
    """Call gemini-api generate with strict JSON schema output."""
    body = {
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
        "store": False,
    }
    cmd = [
        "gemini-api",
        "generate",
        prompt,
        "-m",
        model,
        "--stream=false",
        "--body",
        json.dumps(body),
        "--jq",
        '[.steps[]? | select(.type=="model_output") | .content[]? | select(.type=="text") | .text] | join("")',
    ]
    if system:
        cmd.extend(["--system", system])
    for inp in inputs or []:
        cmd.extend(["-i", str(inp)])

    raw = subprocess.check_output(cmd, text=True).strip()
    return json.loads(raw)


def align_known_words_gemini_scipy(
    wav_path: Path,
    text: str,
    audio: np.ndarray,
    sr: int,
    model: str = DEFAULT_ALIGN_MODEL,
    language: str = "en",
) -> list[dict[str, Any]]:
    """Align known script words to a short (<=15s) WAV using Gemini + scipy acoustic snapping."""
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    dur = len(audio) / float(sr)
    islands = detect_speech_islands(audio, sr, min_silence_s=0.14, min_speech_s=0.05, pad_s=0.015)
    env, hop_s = _rms_envelope(audio, sr, hop_ms=10.0, win_ms=20.0)
    flux, flux_hop = _spectral_flux(audio, sr, hop_ms=10.0)

    schema = {
        "type": "object",
        "properties": {
            "words": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {"type": "integer"},
                        "s": {"type": "number"},
                        "e": {"type": "number"},
                    },
                    "required": ["i", "s", "e"],
                },
            }
        },
        "required": ["words"],
    }

    indexed_list = "\n".join(f"{idx}: {w}" for idx, w in enumerate(words))
    island_hint = ", ".join(f"[{a:.2f}s-{b:.2f}s]" for a, b in islands) if islands else f"[0.00s-{dur:.2f}s]"
    prompt = (
        f"You are a precision forced-alignment engine for a {dur:.2f}-second {language.upper()} voiceover clip.\n"
        f"Active speech regions detected acoustically: {island_hint}.\n"
        f"Listen carefully to the attached audio and return the exact start time `s` and end time `e` (in seconds, "
        f"0.00 to {dur:.2f}) for EVERY indexed word below in order (0 through {len(words) - 1}).\n"
        f"Timestamps must be strictly non-decreasing (s[i] <= e[i] <= s[i+1] + 0.02), tight to the spoken syllables, "
        f"and aligned to the active speech regions.\n\n"
        f"Words:\n{indexed_list}"
    )

    raw_items: list[dict[str, Any]] | None = None
    try:
        resp = _call_gemini_json(prompt=prompt, schema=schema, inputs=[wav_path], model=model)
        raw_items = resp.get("words") or []
    except Exception as exc:
        print(f"[voiceover] warning: Gemini alignment failed ({exc}); using scipy syllable alignment", file=sys.stderr)
        return _fallback_syllable_align(words, audio, sr)

    # Map returned indices cleanly; fill missing indices by interpolation
    by_idx: dict[int, tuple[float, float]] = {}
    for item in raw_items:
        idx = int(item.get("i", -1))
        if 0 <= idx < len(words):
            s = max(0.0, min(dur, float(item.get("s", 0.0))))
            e = max(s + 0.03, min(dur, float(item.get("e", s + 0.1))))
            by_idx[idx] = (s, e)

    if len(by_idx) < max(1, int(0.6 * len(words))):
        return _fallback_syllable_align(words, audio, sr)

    # Interpolate any missing words
    aligned: list[dict[str, Any]] = []
    speech_start = islands[0][0] if islands else 0.0
    speech_end = islands[-1][1] if islands else dur

    # Build monotonic anchor list
    anchors: list[tuple[int, float, float]] = []
    for idx in sorted(by_idx.keys()):
        s, e = by_idx[idx]
        if anchors and s < anchors[-1][1]:
            s = anchors[-1][2]
        e = max(s + 0.04, min(dur, e))
        anchors.append((idx, s, e))

    # Sanity check: if Gemini timestamps drifted wildly past audio end or collapsed to 0, blend/fallback
    span = (anchors[-1][2] - anchors[0][1]) if anchors else 0.0
    speech_span = max(0.2, speech_end - speech_start)
    if span < 0.25 * speech_span:
        return _fallback_syllable_align(words, audio, sr)

    # Linear scale-fit anchors into [speech_start, speech_end] if global drift > 120ms
    a_start, a_end = anchors[0][1], anchors[-1][2]
    if abs(a_start - speech_start) > 0.12 or abs(a_end - speech_end) > 0.15:
        src_span = max(0.1, a_end - a_start)
        dst_span = max(0.1, speech_end - speech_start)
        scale = dst_span / src_span
        anchors = [
            (
                idx,
                max(0.0, min(dur, speech_start + (s - a_start) * scale)),
                max(0.0, min(dur, speech_start + (e - a_start) * scale)),
            )
            for idx, s, e in anchors
        ]

    # Expand across all 0..len(words)-1
    anchor_map = {idx: (s, e) for idx, s, e in anchors}
    for i, w in enumerate(words):
        if i in anchor_map:
            s, e = anchor_map[i]
        else:
            prev_i = max([k for k in anchor_map if k < i], default=-1)
            next_i = min([k for k in anchor_map if k > i], default=len(words))
            t_lo = anchor_map[prev_i][1] if prev_i >= 0 else speech_start
            t_hi = anchor_map[next_i][0] if next_i < len(words) else speech_end
            frac0 = (i - prev_i - 1) / max(1, next_i - prev_i - 1)
            frac1 = (i - prev_i) / max(1, next_i - prev_i - 1)
            s = t_lo + frac0 * max(0.04, t_hi - t_lo)
            e = t_lo + frac1 * max(0.04, t_hi - t_lo)
        aligned.append({"word": w, "start_s": s, "end_s": e})

    # Scipy acoustic refinement: snap first/last words to speech island edges & pull internal
    # starts slightly toward nearby spectral-flux onset peaks (±55ms)
    if islands:
        aligned[0]["start_s"] = islands[0][0]
        aligned[-1]["end_s"] = islands[-1][1]

    for i in range(1, len(aligned)):
        t_bound = aligned[i]["start_s"]
        # If boundary falls inside a detected pause between islands, snap cleanly to the next island start
        for isl_idx in range(len(islands) - 1):
            gap_a = islands[isl_idx][1]
            gap_b = islands[isl_idx + 1][0]
            if gap_a - 0.14 <= t_bound <= gap_b + 0.14:
                aligned[i - 1]["end_s"] = min(aligned[i - 1]["end_s"], gap_a)
                t_bound = gap_b
                break
        else:
            # Fine-snap to local spectral flux onset peak within ±50ms
            f0 = max(0, int(round((t_bound - 0.050) / flux_hop)))
            f1 = min(len(flux) - 1, int(round((t_bound + 0.050) / flux_hop)))
            if f1 > f0:
                sub_flux = flux[f0 : f1 + 1]
                if float(np.max(sub_flux)) > 1.3 * float(np.mean(sub_flux) + 1e-6):
                    peak_t = (f0 + int(np.argmax(sub_flux))) * flux_hop
                    # Only nudge if it stays strictly inside neighbors
                    if peak_t > aligned[i - 1]["start_s"] + 0.045 and peak_t < aligned[i]["end_s"] - 0.045:
                        t_bound = 0.5 * t_bound + 0.5 * peak_t

        aligned[i]["start_s"] = t_bound
        if aligned[i - 1]["end_s"] > aligned[i]["start_s"]:
            aligned[i - 1]["end_s"] = aligned[i]["start_s"]

    # Enforce strict monotonic positive durations
    for i, item in enumerate(aligned):
        s = max(0.0, min(dur - 0.03, float(item["start_s"])))
        if i > 0 and s < aligned[i - 1]["start_s"] + 0.03:
            s = min(dur - 0.03, aligned[i - 1]["start_s"] + 0.03)
        e = max(s + 0.04, min(dur, float(item["end_s"])))
        if i + 1 < len(aligned) and e > aligned[i + 1]["start_s"] and aligned[i + 1]["start_s"] > s + 0.04:
            e = aligned[i + 1]["start_s"]
        item["start_s"] = round(s, 3)
        item["end_s"] = round(e, 3)

    return aligned


# ---------------------------------------------------------------------------
# Accent color extraction from elements_manifest.json / structure_plan.json
# ---------------------------------------------------------------------------

def _extract_section_accents(structure_plan_path: Path | None) -> dict[str, str]:
    """Derive a pleasant pastel highlighter accent hex color per section."""
    accents: dict[str, str] = {}
    if not structure_plan_path or not structure_plan_path.exists():
        return accents
    plan = json.loads(structure_plan_path.read_text(encoding="utf-8"))
    sections = sorted(plan.get("sections", []), key=lambda s: int(s.get("order", 0)))

    manifest_path = structure_plan_path.parent / "elements_manifest.json"
    fill_hex_by_sec: dict[str, list[str]] = {}
    if manifest_path.exists():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            for sec in mf.get("sections", []):
                sid = str(sec.get("id", ""))
                cols: list[str] = []
                for item in sec.get("fill_strokes", []):
                    c = item.get("color") or item.get("fill")
                    if isinstance(c, str) and c.startswith("#") and len(c) == 7:
                        cols.append(c)
                if cols:
                    fill_hex_by_sec[sid] = cols
        except Exception:
            pass

    def _vivid_pastel(hex_list: list[str], fallback: str) -> str:
        # Pick the most saturated non-gray color and lift it slightly to a readable highlighter tint
        best_c = None
        best_sat = 0.0
        for hx in hex_list:
            try:
                r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
            except ValueError:
                continue
            mx, mn = max(r, g, b), min(r, g, b)
            sat = (mx - mn) / max(1.0, float(mx))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if sat > best_sat and 60 <= lum <= 245:
                best_sat = sat
                best_c = (r, g, b)
        if best_c is None or best_sat < 0.14:
            return fallback
        # Blend lightly toward warm bright highlighter so dark ink stays super legible on top
        r, g, b = best_c
        r = int(round(min(255, r * 0.72 + 255 * 0.28)))
        g = int(round(min(255, g * 0.72 + 255 * 0.28)))
        b = int(round(min(255, b * 0.72 + 255 * 0.28)))
        return f"#{r:02X}{g:02X}{b:02X}"

    for idx, sec in enumerate(sections):
        sid = str(sec.get("id", f"sec_{idx+1:02d}"))
        fb = DEFAULT_SECTION_ACCENTS[idx % len(DEFAULT_SECTION_ACCENTS)]
        accents[sid] = _vivid_pastel(fill_hex_by_sec.get(sid, []), fb)
    return accents


# ---------------------------------------------------------------------------
# Subcommand 1: Script Studio (draft-script & sync-script)
# ---------------------------------------------------------------------------

def _render_script_markdown(script_data: dict[str, Any]) -> str:
    """Format vo_script.json into a clean, human-editable Markdown script."""
    lines = [
        f"# Voiceover Script — {script_data.get('slug', 'sketchnote')}",
        "",
        f"- **Language:** `{script_data.get('language', 'en')}`",
        f"- **Tone:** `{script_data.get('tone', 'conversational')}`",
        f"- **Estimated Runtime:** ~{script_data.get('est_total_s', 0.0):.1f}s "
        f"({script_data.get('total_words', 0)} words)",
        "",
    ]
    cta_note = str(script_data.get("cta_suggestion") or "").strip()
    if cta_note:
        lines.extend([f"- **Suggested Closing CTA:** {cta_note}", ""])
    lines.extend([
        "> Edit the spoken text under each `## [sec_id]` heading below. "
        "Keep the `## [...]` headers intact so TTS and the Studio Teleprompter stay synced to each section.",
        "",
    ])
    for sec in script_data.get("sections", []):
        sid = sec["id"]
        title = sec.get("title", sid)
        est = float(sec.get("est_duration_s", 0.0))
        note = sec.get("delivery_note", "").strip()
        lines.append(f"## [{sid}] {title} (~{est:.1f}s)")
        if note:
            lines.append(f"<!-- delivery: {note} -->")
        lines.append("")
        lines.append(sec.get("text", "").strip())
        lines.append("")
    return "\n".join(lines)


def _compute_script_stats(script_data: dict[str, Any]) -> dict[str, Any]:
    lang = str(script_data.get("language", "en")).lower()
    wps = 2.35 if lang.startswith("fr") else 2.50
    total_words = 0
    total_s = 0.0
    for sec in script_data.get("sections", []):
        txt = re.sub(r"\s+", " ", str(sec.get("text", "")).strip())
        sec["text"] = txt
        wc = len(txt.split()) if txt else 0
        est = round(wc / wps, 2) if wc else 0.0
        sec["word_count"] = wc
        sec["est_duration_s"] = est
        total_words += wc
        total_s += est
    # Account for brief camera pan/transition breaths (~0.5s/section) + hero hold (~1.8s)
    n_sec = max(1, len(script_data.get("sections", [])))
    script_data["total_words"] = total_words
    script_data["est_speech_s"] = round(total_s, 2)
    script_data["est_total_s"] = round(total_s + n_sec * 0.45 + 1.8, 2)
    return script_data


def sync_script_from_markdown(md_path: Path, json_path: Path) -> dict[str, Any]:
    """Parse edited vo_script.md and update vo_script.json in place."""
    if not json_path.exists():
        raise FileNotFoundError(f"Expected existing {json_path} alongside {md_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    # Parse ## [sec_id] ... blocks
    header_re = re.compile(r"^##\s+\[([^\]]+)\][^\n]*$", re.MULTILINE)
    matches = list(header_re.finditer(md_text))
    parsed: dict[str, str] = {}
    for idx, m in enumerate(matches):
        sid = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(md_text)
        body = md_text[start:end]
        # Strip HTML comments (delivery notes)
        body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
        # Collapse lines into clean spoken text
        cleaned = re.sub(r"\s+", " ", body.strip())
        parsed[sid] = cleaned

    for sec in data.get("sections", []):
        if sec["id"] in parsed:
            sec["text"] = parsed[sec["id"]]

    data = _compute_script_stats(data)
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[voiceover] synced {md_path.name} -> {json_path.name} "
        f"({data['total_words']} words, ~{data['est_total_s']:.1f}s total)"
    )
    return data


def draft_script(
    structure_plan_path: Path,
    image_path: Path | None = None,
    output_dir: Path | None = None,
    language: str = "en",
    tone: str | None = None,
    target_seconds: float | None = None,
    source_notes_path: Path | None = None,
    model: str = DEFAULT_SCRIPT_MODEL,
) -> tuple[Path, Path, dict[str, Any]]:
    """Draft a read-aloud narration script from sketchnote artwork + structure_plan.json."""
    plan = json.loads(structure_plan_path.read_text(encoding="utf-8"))
    out_dir = output_dir or structure_plan_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = str(plan.get("name") or plan.get("slug") or out_dir.name)
    aspect = str(plan.get("aspect_ratio") or "16:9")

    if image_path is None:
        cimg = plan.get("color_image")
        if cimg:
            cand = Path(cimg)
            if not cand.is_absolute():
                cand = Path.cwd() / cand
            if cand.exists():
                image_path = cand
    if image_path is None or not image_path.exists():
        raise FileNotFoundError(f"Could not resolve sketchnote image; pass --image explicitly (checked {image_path})")

    lang = "fr" if language.lower().startswith("fr") else "en"
    if tone is None:
        tone = "energetic_short" if aspect == "9:16" else "conversational"
    if target_seconds is None:
        target_seconds = 52.0 if aspect == "9:16" else (62.0 if aspect == "1:1" else 74.0)

    wps = 2.35 if lang == "fr" else 2.50
    target_words = int(round(max(25.0, target_seconds - 5.0) * wps))

    sections = sorted(plan.get("sections", []), key=lambda s: int(s.get("order", 0)))
    sec_brief = []
    for s in sections:
        sub_labels = [sub.get("label", "") for sub in s.get("sub_items", []) if sub.get("label")]
        sec_brief.append(
            {
                "order": int(s.get("order", 0)),
                "id": s["id"],
                "title": s.get("title", s["id"]),
                "description": s.get("description", ""),
                "visible_items": sub_labels[:12],
            }
        )

    extra_notes = ""
    if source_notes_path and source_notes_path.exists():
        extra_notes = "\n\nAdditional source context:\n" + source_notes_path.read_text(encoding="utf-8")[:6000]

    schema = {
        "type": "object",
        "properties": {
            "hook_summary": {"type": "string"},
            "cta_suggestion": {"type": "string"},
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "delivery_note": {"type": "string"},
                        "emphasis_words": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "text", "delivery_note", "emphasis_words"],
                },
            },
        },
        "required": ["hook_summary", "cta_suggestion", "sections"],
    }

    lang_instruction = (
        "Write the ENTIRE spoken narration in natural, idiomatic French (even if visual labels on the sketchnote are in English; translate or naturally introduce technical terms)."
        if lang == "fr"
        else "Write the ENTIRE spoken narration in crisp, natural, idiomatic English."
    )

    tone_desc = {
        "energetic_short": "Punchy, high-retention YouTube Shorts / Reels tech creator style: immediate curiosity hook in the first 2.5 seconds, short rhythmic sentences, clear energy, zero fluff.",
        "conversational": "Warm, smart, conversational developer-advocate style: clear explanations, smooth transitions between panels, engaging and approachable.",
        "calm_explainer": "Measured, crystal-clear visual explainer style: unhurried, authoritative, easy to absorb.",
    }.get(tone, "Conversational, clear, and engaging.")

    prompt = (
        f"You are an expert short-video scriptwriter writing a voiceover script for an animated hand-drawn sketchnote video.\n"
        f"Aspect ratio: {aspect}. Target total spoken length: ~{target_words} words (~{target_seconds:.0f}s video).\n"
        f"Language: {lang_instruction}\n"
        f"Style & tone: {tone_desc}\n\n"
        f"STRICT WRITING RULES:\n"
        f"1. Output one entry per section ID in the EXACT order given below. Do not skip or invent section IDs.\n"
        f"2. Write FOR THE EAR (spoken voiceover), NEVER robotic bullet reading. Weave the panel's ideas into flowing spoken sentences that naturally reference the key concepts being drawn on screen.\n"
        f"3. Section 1 (title banner): Open with an immediate, scroll-stopping hook question or bold insight introducing the topic—do NOT just read the title and date aloud.\n"
        f"4. Final section / Closing Call to Action (CTA): ALWAYS end the final section with a clear, natural 1-sentence call to action (e.g., inviting viewers to check the link in the description or read the full article, try the tool/technique themselves, follow/subscribe for more visual explainers, or share their thoughts in the comments). If a footer/URL section is present at the end, weave that source/URL directly into the closing CTA; if there is no separate footer section, close the final content section with that CTA. Also summarize the suggested closing CTA in `cta_suggestion`.\n"
        f"5. Write numbers, prices, and symbols the way a human speaks them cleanly (e.g., 'ten cents per million tokens' instead of '$0.10 / 1M', 'point nine five' or '0.95', 'does not equal' instead of '!='). Avoid markdown formatting, asterisks, emojis, or bracketed stage directions inside `text`.\n"
        f"6. Put short vocal coaching tips (e.g. 'Upbeat hook', 'Slow down slightly on the numbers', 'Warm sign-off') in `delivery_note`.\n"
        f"7. List 2-4 key words from that section's `text` in `emphasis_words`.\n\n"
        f"Sketchnote sections JSON:\n{json.dumps(sec_brief, indent=2, ensure_ascii=False)}"
        f"{extra_notes}"
    )

    print(f"[voiceover] drafting {lang.upper()} script ({tone}, ~{target_seconds:.0f}s) with {model}...")
    resp = _call_gemini_json(prompt=prompt, schema=schema, inputs=[image_path], model=model)

    by_id = {str(item["id"]): item for item in resp.get("sections", [])}
    accents = _extract_section_accents(structure_plan_path)
    out_sections: list[dict[str, Any]] = []
    for idx, s in enumerate(sections):
        sid = s["id"]
        gen = by_id.get(sid) or {}
        out_sections.append(
            {
                "order": int(s.get("order", idx + 1)),
                "id": sid,
                "title": s.get("title", sid),
                "accent_color": accents.get(sid, DEFAULT_SECTION_ACCENTS[idx % len(DEFAULT_SECTION_ACCENTS)]),
                "text": str(gen.get("text", "")).strip(),
                "delivery_note": str(gen.get("delivery_note", "")).strip(),
                "emphasis_words": [str(w) for w in (gen.get("emphasis_words") or [])],
            }
        )

    script_data: dict[str, Any] = {
        "slug": slug,
        "aspect_ratio": aspect,
        "language": lang,
        "tone": tone,
        "target_seconds": target_seconds,
        "hook_summary": str(resp.get("hook_summary", "")).strip(),
        "cta_suggestion": str(resp.get("cta_suggestion", "")).strip(),
        "sections": out_sections,
    }
    script_data = _compute_script_stats(script_data)

    json_path = out_dir / "vo_script.json"
    md_path = out_dir / "vo_script.md"
    json_path.write_text(json.dumps(script_data, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_script_markdown(script_data), encoding="utf-8")
    print(
        f"[voiceover] drafted {len(out_sections)} sections ({script_data['total_words']} words, "
        f"~{script_data['est_total_s']:.1f}s est.) -> {json_path} & {md_path}"
    )
    return json_path, md_path, script_data


# ---------------------------------------------------------------------------
# Subcommand 2: Gemini TTS Synthesis -> vo_sections.json
# ---------------------------------------------------------------------------

def synthesize_tts_sections(
    script_path: Path,
    structure_plan_path: Path | None = None,
    output_dir: Path | None = None,
    voice: str = DEFAULT_TTS_VOICE,
    language: str | None = None,
    tts_model: str = DEFAULT_TTS_MODEL,
    align_model: str = DEFAULT_ALIGN_MODEL,
    speed: float = 1.0,
    no_cache: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Synthesize per-section Gemini TTS WAVs and align word timestamps."""
    if script_path.suffix.lower() == ".md":
        json_path = script_path.with_suffix(".json")
        script_data = sync_script_from_markdown(script_path, json_path)
        script_path = json_path
    else:
        md_sibling = script_path.with_suffix(".md")
        if md_sibling.exists() and md_sibling.stat().st_mtime > script_path.stat().st_mtime + 0.5:
            script_data = sync_script_from_markdown(md_sibling, script_path)
        else:
            script_data = json.loads(script_path.read_text(encoding="utf-8"))

    out_dir = output_dir or script_path.parent
    cache_dir = out_dir / "vo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lang = (language or script_data.get("language") or "en").lower()
    lang_code = "fr" if lang.startswith("fr") else "en"
    bcp47 = LANG_TO_BCP47.get(lang_code, "en-US")

    accents = _extract_section_accents(structure_plan_path or (out_dir / "structure_plan.json"))
    sections_out: list[dict[str, Any]] = []

    for idx, sec in enumerate(script_data.get("sections", [])):
        sid = str(sec["id"])
        text = str(sec.get("text", "")).strip()
        accent = sec.get("accent_color") or accents.get(sid, DEFAULT_SECTION_ACCENTS[idx % len(DEFAULT_SECTION_ACCENTS)])
        emphasis_set = {re.sub(r"[^a-zA-ZÀ-ÿ0-9]", "", w).lower() for w in (sec.get("emphasis_words") or [])}

        if not text:
            sections_out.append(
                {
                    "id": sid,
                    "order": int(sec.get("order", idx + 1)),
                    "title": sec.get("title", sid),
                    "accent_color": accent,
                    "text": "",
                    "wav_path": None,
                    "duration_s": 0.0,
                    "words": [],
                }
            )
            continue

        h_key = hashlib.sha256(f"{tts_model}|{voice}|{bcp47}|{speed:.3f}|{text}".encode("utf-8")).hexdigest()[:10]
        raw_wav = cache_dir / f"tts_{sid}_{h_key}_raw.wav"
        clean_wav = cache_dir / f"tts_{sid}_{h_key}_48k.wav"
        align_cache = cache_dir / f"tts_{sid}_{h_key}_align.json"

        if no_cache or not raw_wav.exists():
            print(f"[voiceover] TTS {sid} ({voice}, {bcp47})...")
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tf.write(text)
                txt_tmp = Path(tf.name)
            try:
                cmd = [
                    "gemini-api",
                    "tts",
                    "-f",
                    str(txt_tmp),
                    "-m",
                    tts_model,
                    "-v",
                    voice,
                    "--language",
                    bcp47,
                    "--out",
                    str(raw_wav),
                ]
                out_path_str = subprocess.check_output(cmd, text=True).strip().splitlines()[-1].strip()
                actual = Path(out_path_str)
                if actual.exists() and actual.resolve() != raw_wav.resolve():
                    actual.replace(raw_wav)
            finally:
                txt_tmp.unlink(missing_ok=True)
        else:
            print(f"[voiceover] TTS {sid} (cached {raw_wav.name})")

        if no_cache or not clean_wav.exists():
            with tempfile.TemporaryDirectory() as td:
                norm_tmp = Path(td) / "norm.wav"
                _ffmpeg_polish_voice(raw_wav, norm_tmp, sr=SAMPLE_RATE, denoise=False, target_lufs=-16.0, speed=speed)
                aud, sr = _read_wav_mono(norm_tmp, target_sr=SAMPLE_RATE)
                trimmed, _ = trim_silence_edges(aud, sr, lead_pad_s=0.025, tail_pad_s=0.055)
                _write_wav_mono(clean_wav, trimmed, sr=SAMPLE_RATE)
        else:
            trimmed, sr = _read_wav_mono(clean_wav, target_sr=SAMPLE_RATE)

        clip_dur = round(len(trimmed) / float(SAMPLE_RATE), 4)

        if not no_cache and align_cache.exists():
            words_aligned = json.loads(align_cache.read_text(encoding="utf-8"))
        else:
            words_aligned = align_known_words_gemini_scipy(
                wav_path=clean_wav,
                text=text,
                audio=trimmed,
                sr=SAMPLE_RATE,
                model=align_model,
                language=lang_code,
            )
            align_cache.write_text(json.dumps(words_aligned, indent=2, ensure_ascii=False), encoding="utf-8")

        for w in words_aligned:
            w_clean = re.sub(r"[^a-zA-ZÀ-ÿ0-9]", "", str(w["word"])).lower()
            w["emphasis"] = w_clean in emphasis_set

        sections_out.append(
            {
                "id": sid,
                "order": int(sec.get("order", idx + 1)),
                "title": sec.get("title", sid),
                "accent_color": accent,
                "text": text,
                "wav_path": str(clean_wav),
                "duration_s": clip_dur,
                "words": words_aligned,
            }
        )

    vo_sections = {
        "slug": script_data.get("slug") or out_dir.name,
        "source": "tts",
        "language": lang_code,
        "voice": voice,
        "tts_model": tts_model,
        "sample_rate": SAMPLE_RATE,
        "total_speech_s": round(sum(s["duration_s"] for s in sections_out), 3),
        "sections": sections_out,
    }
    vo_sections_path = out_dir / "vo_sections.json"
    vo_sections_path.write_text(json.dumps(vo_sections, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[voiceover] wrote {vo_sections_path} ({len(sections_out)} sections, "
        f"{vo_sections['total_speech_s']:.2f}s total speech)"
    )
    return vo_sections_path, vo_sections


# ---------------------------------------------------------------------------
# Subcommand 3: Human Voice Recording Auto-Editor (EN/FR Fillers + Retakes)
# ---------------------------------------------------------------------------

def _split_audio_chunks(
    audio: np.ndarray,
    sr: int,
    target_chunk_s: float = 16.0,
    max_chunk_s: float = 24.0,
) -> list[tuple[float, float]]:
    """Split a long recording into silence-bounded chunks so Gemini timestamps stay drift-free."""
    dur = len(audio) / float(sr)
    if dur <= max_chunk_s:
        return [(0.0, round(dur, 4))]
    islands = detect_speech_islands(audio, sr, min_silence_s=0.18, min_speech_s=0.05, pad_s=0.02)
    if not islands:
        return [(0.0, round(dur, 4))]

    chunks: list[tuple[float, float]] = []
    chunk_start = 0.0
    prev_end = islands[0][1]
    for isl_start, isl_end in islands[1:]:
        mid_gap = 0.5 * (prev_end + isl_start)
        if (mid_gap - chunk_start) >= target_chunk_s or (isl_end - chunk_start) >= max_chunk_s:
            chunks.append((round(chunk_start, 4), round(mid_gap, 4)))
            chunk_start = mid_gap
        prev_end = isl_end
    chunks.append((round(chunk_start, 4), round(dur, 4)))
    return chunks


def edit_human_recording(
    recording_path: Path,
    structure_plan_path: Path,
    script_path: Path | None = None,
    cue_markers_path: Path | None = None,
    output_dir: Path | None = None,
    language: str = "auto",
    max_pause_s: float = 0.38,
    target_pause_s: float = 0.18,
    model: str = DEFAULT_EDIT_MODEL,
) -> tuple[Path, Path, dict[str, Any]]:
    """Polish a raw voice recording, detect EN/FR fillers/retakes, snap cuts with scipy, and build vo_sections.json."""
    out_dir = output_dir or structure_plan_path.parent
    cache_dir = out_dir / "vo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads(structure_plan_path.read_text(encoding="utf-8"))
    slug = str(plan.get("name") or plan.get("slug") or out_dir.name)
    sections = sorted(plan.get("sections", []), key=lambda s: int(s.get("order", 0)))
    valid_sec_ids = [s["id"] for s in sections]

    script_hint = ""
    if script_path and script_path.exists():
        sd = json.loads(script_path.read_text(encoding="utf-8"))
        script_hint = "\nReference script per section (speaker may improvise or stumble):\n" + json.dumps(
            [{"id": s["id"], "text": s.get("text", "")} for s in sd.get("sections", [])],
            indent=2,
            ensure_ascii=False,
        )

    cue_markers: list[dict[str, Any]] = []
    if cue_markers_path and cue_markers_path.exists():
        cm = json.loads(cue_markers_path.read_text(encoding="utf-8"))
        raw_cm = cm.get("markers", cm) if isinstance(cm, dict) else cm
        # Only honor explicit cue markers when the user actually stepped through >= 2 sections
        if isinstance(raw_cm, list) and len(raw_cm) >= 2:
            cue_markers = raw_cm
        else:
            print("[voiceover] ignoring single-section cue marker; using Gemini semantic section mapping")

    polished_wav = cache_dir / "rec_polished_48k.wav"
    print(f"[voiceover] polishing raw recording -> {polished_wav.name}...")
    _ffmpeg_polish_voice(recording_path, polished_wav, sr=SAMPLE_RATE, denoise=True, target_lufs=-16.0)
    audio, sr = _read_wav_mono(polished_wav, target_sr=SAMPLE_RATE)
    total_dur = len(audio) / float(sr)
    env, hop_s = _rms_envelope(audio, sr, hop_ms=10.0, win_ms=20.0)

    chunks = _split_audio_chunks(audio, sr, target_chunk_s=16.0, max_chunk_s=24.0)
    print(f"[voiceover] analyzing {total_dur:.1f}s recording across {len(chunks)} chunk(s) with {model}...")

    sec_list_str = "\n".join(f"- {s['id']}: {s.get('title', '')} — {s.get('description', '')[:160]}" for s in sections)

    schema = {
        "type": "object",
        "properties": {
            "detected_language": {"type": "string", "enum": ["en", "fr"]},
            "words": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "word": {"type": "string"},
                        "start_s": {"type": "number"},
                        "end_s": {"type": "number"},
                        "action": {"type": "string", "enum": ["keep", "cut"]},
                        "reason": {"type": "string", "enum": ["", "filler", "false_start", "retake", "noise"]},
                        "section_id": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["word", "start_s", "end_s", "action", "reason", "section_id", "confidence"],
                },
            },
        },
        "required": ["detected_language", "words"],
    }

    lang_hint = (
        "Auto-detect whether the speaker is speaking English ('en') or French ('fr')."
        if language == "auto"
        else f"The speaker is speaking {'French (fr)' if language.startswith('fr') else 'English (en)'}."
    )

    all_words: list[dict[str, Any]] = []
    detected_lang = "en"

    with tempfile.TemporaryDirectory() as td:
        for c_idx, (c0, c1) in enumerate(chunks):
            chunk_wav = Path(td) / f"chunk_{c_idx:02d}.wav"
            c_audio = audio[int(round(c0 * sr)) : int(round(c1 * sr))]
            _write_wav_mono(chunk_wav, c_audio, sr=sr)
            c_dur = len(c_audio) / float(sr)
            c_islands = detect_speech_islands(c_audio, sr, min_silence_s=0.14, min_speech_s=0.05, pad_s=0.015)
            isl_hint = ", ".join(f"[{a:.2f}s-{b:.2f}s]" for a, b in c_islands) if c_islands else f"[0.00s-{c_dur:.2f}s]"

            prompt = (
                f"You are an expert podcast & short-video voiceover editor.\n"
                f"{lang_hint}\n"
                f"Audio chunk duration: {c_dur:.2f}s (global offset {c0:.2f}s). Active speech islands: {isl_hint}.\n\n"
                f"TASK:\n"
                f"1. Transcribe EVERY spoken utterance in this chunk word-by-word—INCLUDING filler words, hesitations, "
                f"stutters, and aborted/repeated takes—with tight local timestamps start_s and end_s in [0.00, {c_dur:.2f}].\n"
                f"2. For every word, set action='cut' if it should be removed for a tight studio cut, or action='keep' otherwise:\n"
                f"   - EN fillers (reason='filler'): 'um', 'uh', 'uhh', 'er', 'err', 'errr', 'hmm', and pure verbal-tic 'like' or 'you know' (NEVER cut meaningful 'like' such as 'works like a filter').\n"
                f"   - FR fillers (reason='filler'): 'euh', 'euhh', 'heu', 'ben', 'bah', 'hein', and pure verbal-tic 'du coup', 'en fait', 'voilà' (NEVER cut grammatically meaningful uses).\n"
                f"   - Stutters or aborted starts (reason='false_start'): e.g., 'the vec- the vector search'.\n"
                f"   - Repeated takes (reason='retake'): if the speaker messes up a phrase and immediately repeats it cleanly, mark the failed earlier take as 'cut' (reason='retake') and keep the clean take.\n"
                f"3. Assign each word the best matching `section_id` from the sketchnote sections below (progressing roughly in order).\n\n"
                f"Sketchnote sections:\n{sec_list_str}\n"
                f"{script_hint}"
            )
            resp = _call_gemini_json(prompt=prompt, schema=schema, inputs=[chunk_wav], model=model)
            if c_idx == 0:
                detected_lang = resp.get("detected_language", "en")
            for w in resp.get("words", []):
                ws_local = max(0.0, min(c_dur, float(w["start_s"])))
                we_local = max(ws_local + 0.03, min(c_dur, float(w["end_s"])))
                ws = min(total_dur, ws_local + c0)
                we = min(total_dur, max(ws + 0.03, we_local + c0))
                w_text = str(w["word"]).strip()
                if not w_text:
                    continue
                action = str(w.get("action", "keep"))
                reason = str(w.get("reason", ""))
                # Safety deterministic check: obvious pure hesitation sounds are always cut
                w_norm = re.sub(r"[^a-zA-ZÀ-ÿ]", "", w_text).lower()
                if w_norm in FILLER_LEXICON.get(detected_lang, set()):
                    action = "cut"
                    reason = reason or "filler"

                # Override section_id if explicit Studio Player cue markers exist
                sec_id = str(w.get("section_id", ""))
                if cue_markers:
                    for cm_item in cue_markers:
                        if float(cm_item["t_start"]) <= 0.5 * (ws + we) <= float(cm_item.get("t_end", 1e9)):
                            sec_id = str(cm_item["section_id"])
                            break
                if sec_id not in valid_sec_ids:
                    sec_id = valid_sec_ids[0]

                all_words.append(
                    {
                        "word": w_text,
                        "orig_start_s": round(ws, 4),
                        "orig_end_s": round(we, 4),
                        "action": action,
                        "reason": reason,
                        "section_id": sec_id,
                        "confidence": round(float(w.get("confidence", 0.9)), 3),
                    }
                )

    all_words.sort(key=lambda x: x["orig_start_s"])

    # Enforce monotonic section progression so stray words never jump backward and duplicate spans
    sec_rank = {sid: idx for idx, sid in enumerate(valid_sec_ids)}
    max_rank_seen = 0
    for w in all_words:
        if w.get("action") == "keep":
            r = sec_rank.get(w["section_id"], max_rank_seen)
            if r < max_rank_seen:
                w["section_id"] = valid_sec_ids[max_rank_seen]
            else:
                max_rank_seen = r

    # Scipy valley-snap boundaries between adjacent keep/cut transitions so cuts never clip consonants
    for i, w in enumerate(all_words):
        prev_end = all_words[i - 1]["orig_end_s"] if i > 0 else 0.0
        next_start = all_words[i + 1]["orig_start_s"] if i + 1 < len(all_words) else total_dur
        if w["action"] == "keep":
            # Gently snap start/end to nearby valley if adjacent to a cut
            if i > 0 and all_words[i - 1]["action"] == "cut":
                w["orig_start_s"] = snap_to_energy_valley(
                    audio, sr, w["orig_start_s"],
                    max(prev_end, w["orig_start_s"] - 0.11),
                    min(w["orig_end_s"] - 0.03, w["orig_start_s"] + 0.06),
                    env=env, hop_s=hop_s,
                )
            if i + 1 < len(all_words) and all_words[i + 1]["action"] == "cut":
                w["orig_end_s"] = snap_to_energy_valley(
                    audio, sr, w["orig_end_s"],
                    max(w["orig_start_s"] + 0.03, w["orig_end_s"] - 0.06),
                    min(next_start, w["orig_end_s"] + 0.11),
                    env=env, hop_s=hop_s,
                )

    edits_data = {
        "slug": slug,
        "language": detected_lang,
        "recording_raw": str(recording_path),
        "recording_polished": str(polished_wav),
        "structure_plan": str(structure_plan_path),
        "orig_duration_s": round(total_dur, 3),
        "max_pause_s": max_pause_s,
        "target_pause_s": target_pause_s,
        "words": all_words,
    }
    edits_path = out_dir / "vo_edits.json"
    edits_path.write_text(json.dumps(edits_data, indent=2, ensure_ascii=False), encoding="utf-8")

    vo_sections_path, vo_sections = apply_recording_edits(edits_path, output_dir=out_dir)
    return edits_path, vo_sections_path, vo_sections


def apply_recording_edits(
    edits_path: Path,
    output_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Apply vo_edits.json locally with scipy crossfades + pause tightening -> vo_sections.json."""
    edits = json.loads(edits_path.read_text(encoding="utf-8"))
    out_dir = output_dir or edits_path.parent
    cache_dir = out_dir / "vo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    polished_wav = Path(edits["recording_polished"])
    audio, sr = _read_wav_mono(polished_wav, target_sr=SAMPLE_RATE)
    env, hop_s = _rms_envelope(audio, sr, hop_ms=10.0, win_ms=20.0)
    global_noise_floor = float(np.percentile(env, 5)) if len(env) else 0.002
    global_peak = float(np.percentile(env, 98)) if len(env) else 0.1
    tail_speech_thr = max(global_noise_floor * 2.2, global_peak * 0.024, 0.0025)
    plan_path = Path(edits["structure_plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    sections = sorted(plan.get("sections", []), key=lambda s: int(s.get("order", 0)))
    accents = _extract_section_accents(plan_path)

    max_pause = float(edits.get("max_pause_s", 0.38))
    target_pause = float(edits.get("target_pause_s", 0.18))
    all_words = edits.get("words", [])

    # Count cuts for report
    cut_counts: dict[str, int] = {}
    for w in all_words:
        if w.get("action") == "cut":
            r = w.get("reason") or "cut"
            cut_counts[r] = cut_counts.get(r, 0) + 1

    # Group kept words by section_id (in plan order)
    kept_by_sec: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in sections}
    for w in all_words:
        if w.get("action", "keep") == "keep":
            sid = w.get("section_id")
            if sid in kept_by_sec:
                kept_by_sec[sid].append(w)

    sections_out: list[dict[str, Any]] = []
    pauses_tightened = 0

    for idx, sec in enumerate(sections):
        sid = sec["id"]
        accent = accents.get(sid, DEFAULT_SECTION_ACCENTS[idx % len(DEFAULT_SECTION_ACCENTS)])
        sec_words = kept_by_sec.get(sid, [])
        if not sec_words:
            sections_out.append(
                {
                    "id": sid,
                    "order": int(sec.get("order", idx + 1)),
                    "title": sec.get("title", sid),
                    "accent_color": accent,
                    "text": "",
                    "wav_path": None,
                    "duration_s": 0.0,
                    "words": [],
                }
            )
            continue

        # Merge contiguous kept words into audio spans, splitting whenever a cut or long pause intervenes
        spans: list[tuple[float, float, float, list[dict[str, Any]]]] = []
        cur_words = [sec_words[0]]
        cur_t0 = max(0.0, float(sec_words[0]["orig_start_s"]) - 0.03)
        cur_t1 = float(sec_words[0]["orig_end_s"])

        # Index of each word in all_words to check if a cut stood between two kept words
        pos_map = {id(w): idx_w for idx_w, w in enumerate(all_words)}

        # Start slightly before first word (snapped to local valley, never crossing previous word)
        first_pos = pos_map.get(id(sec_words[0]), 0)
        prev_global_end = float(all_words[first_pos - 1]["orig_end_s"]) if first_pos > 0 else 0.0
        first_start = float(sec_words[0]["orig_start_s"])
        cur_t0 = snap_to_energy_valley(
            audio,
            sr,
            max(prev_global_end, first_start - 0.045),
            max(prev_global_end, first_start - 0.10),
            first_start,
            env=env,
            hop_s=hop_s,
        )

        for prev_w, w in zip(sec_words, sec_words[1:]):
            gap = float(w["orig_start_s"]) - float(prev_w["orig_end_s"])
            intervening_cut = (pos_map.get(id(w), 0) - pos_map.get(id(prev_w), 0)) > 1
            if intervening_cut or gap > max_pause:
                # Close current span cleanly on valley past any trailing consonant decay
                end_hi = min(float(w["orig_start_s"]) - 0.01, cur_t1 + 0.14)
                end_snap = snap_to_energy_valley(
                    audio, sr, cur_t1 + 0.04, cur_t1 + 0.01, max(cur_t1 + 0.02, end_hi), env=env, hop_s=hop_s
                )
                pause_after = 0.04 if intervening_cut else target_pause
                if not intervening_cut and gap > max_pause:
                    pauses_tightened += 1
                spans.append((cur_t0, end_snap, pause_after, cur_words))
                start_lo = max(end_snap, float(w["orig_start_s"]) - 0.10)
                start_snap = snap_to_energy_valley(
                    audio, sr, float(w["orig_start_s"]) - 0.03,
                    start_lo, float(w["orig_start_s"]), env=env, hop_s=hop_s
                )
                cur_t0 = start_snap
                cur_t1 = float(w["orig_end_s"])
                cur_words = [w]
            else:
                cur_t1 = max(cur_t1, float(w["orig_end_s"]))
                cur_words.append(w)

        # Follow trailing consonant/vowel decay past cur_t1 into the silence valley (never crossing next section)
        last_pos = pos_map.get(id(sec_words[-1]), len(all_words) - 1)
        next_global_start = (
            float(all_words[last_pos + 1]["orig_start_s"])
            if last_pos + 1 < len(all_words)
            else (len(audio) / float(sr))
        )
        max_tail_lim = min(len(audio) / float(sr), next_global_start - 0.025, cur_t1 + 0.28)
        actual_tail = cur_t1
        i_cur = max(0, int(round(cur_t1 / hop_s)))
        i_max = min(len(env) - 1, int(round(max(cur_t1, max_tail_lim) / hop_s)))
        quiet_run = 0
        for k in range(i_cur, i_max + 1):
            if env[k] >= tail_speech_thr:
                actual_tail = k * hop_s
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run >= 5:
                    break
        desired_end = min(max_tail_lim, actual_tail + 0.085)
        if desired_end > cur_t1 + 0.02:
            end_snap = snap_to_energy_valley(
                audio, sr, desired_end, max(cur_t1 + 0.015, actual_tail + 0.03), max_tail_lim, env=env, hop_s=hop_s
            )
        else:
            end_snap = min(len(audio) / float(sr), max(cur_t1 + 0.05, desired_end))
        spans.append((cur_t0, end_snap, 0.0, cur_words))

        splice_in = [(a, b, p) for a, b, p, _ in spans]
        sec_audio, mapping = splice_segments_crossfade(audio, sr, splice_in, xfade_s=0.015)
        sec_audio, trim_off = trim_silence_edges(
            sec_audio, sr, lead_pad_s=0.045, tail_pad_s=0.095, noise_floor=global_noise_floor
        )

        sec_wav = cache_dir / f"rec_{sid}_48k.wav"
        _write_wav_mono(sec_wav, sec_audio, sr=sr)
        sec_dur = round(len(sec_audio) / float(sr), 4)

        # Remap word timestamps into the cleaned local section clip
        remapped_words: list[dict[str, Any]] = []
        for (orig_a, orig_b, new_a), (_, _, _, sp_words) in zip(mapping, spans):
            for w in sp_words:
                ns = max(0.0, (float(w["orig_start_s"]) - orig_a) + new_a - trim_off)
                ne = max(ns + 0.04, min(sec_dur, (float(w["orig_end_s"]) - orig_a) + new_a - trim_off))
                remapped_words.append(
                    {
                        "word": w["word"],
                        "start_s": round(ns, 3),
                        "end_s": round(ne, 3),
                        "emphasis": False,
                    }
                )

        source_spans: list[dict[str, Any]] = []
        for idx_sp, (orig_a, orig_b, new_a) in enumerate(mapping):
            loc_s = max(0.0, new_a - trim_off)
            loc_e = min(sec_dur, loc_s + max(0.0, orig_b - orig_a))
            if loc_e > loc_s + 0.01:
                source_spans.append(
                    {
                        "orig_start_s": round(orig_a, 4),
                        "orig_end_s": round(orig_b, 4),
                        "local_start_s": round(loc_s, 4),
                        "local_end_s": round(loc_e, 4),
                        "is_jump_cut": idx_sp > 0,
                    }
                )

        sections_out.append(
            {
                "id": sid,
                "order": int(sec.get("order", idx + 1)),
                "title": sec.get("title", sid),
                "accent_color": accent,
                "text": " ".join(w["word"] for w in remapped_words),
                "wav_path": str(sec_wav),
                "duration_s": sec_dur,
                "words": remapped_words,
                "source_spans": source_spans,
            }
        )

    total_clean = round(sum(s["duration_s"] for s in sections_out), 3)
    vo_sections = {
        "slug": edits.get("slug") or out_dir.name,
        "source": "recording",
        "recording_raw": edits.get("recording_raw"),
        "language": edits.get("language", "en"),
        "sample_rate": SAMPLE_RATE,
        "orig_duration_s": edits.get("orig_duration_s"),
        "total_speech_s": total_clean,
        "edit_summary": {
            "cuts_by_reason": cut_counts,
            "total_words_cut": sum(cut_counts.values()),
            "pauses_tightened": pauses_tightened,
        },
        "sections": sections_out,
    }
    vo_sections_path = out_dir / "vo_sections.json"
    vo_sections_path.write_text(json.dumps(vo_sections, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[voiceover] applied edits: {edits.get('orig_duration_s', 0):.1f}s -> {total_clean:.1f}s "
        f"(cuts={cut_counts}, pauses_tightened={pauses_tightened}) -> {vo_sections_path}"
    )
    return vo_sections_path, vo_sections


# ---------------------------------------------------------------------------
# Subcommand 4: Assemble global vo_track.wav + captions.json / .srt / .vtt
# ---------------------------------------------------------------------------

def _fmt_srt_time(t: float) -> str:
    ms = max(0, int(round(t * 1000.0)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(t: float) -> str:
    return _fmt_srt_time(t).replace(",", ".")


def _compute_safe_anchor_y_frac(
    tl_sec: dict[str, Any],
    aspect: str,
    plan_ink_bbox: list[float] | None = None,
) -> float:
    """Compute a normalized vertical anchor [0..1] for captions that avoids the active drawing area."""
    if aspect == "9:16":
        bot_pref, bot_max, top_pref, half_h, pad = 0.815, 0.855, 0.145, 0.044, 0.024
    elif aspect == "1:1":
        bot_pref, bot_max, top_pref, half_h, pad = 0.880, 0.915, 0.115, 0.052, 0.024
    else:
        bot_pref, bot_max, top_pref, half_h, pad = 0.895, 0.925, 0.105, 0.052, 0.024

    zbox = tl_sec.get("zoom_box")
    if not zbox or len(zbox) != 4:
        return bot_pref
    vx, vy, vw, vh = [float(v) for v in zbox]
    if vh <= 1.0:
        return bot_pref

    ink = plan_ink_bbox or tl_sec.get("ink_bbox_1920")
    if ink and len(ink) == 4:
        iy0 = float(ink[1])
        iy1 = float(ink[1]) + float(ink[3])
    else:
        cull = tl_sec.get("cull_bbox")
        if not cull or len(cull) != 4:
            return bot_pref
        # cull_bbox is padded by 80px around the section polygon/ink
        iy0 = float(cull[1]) + 70.0
        iy1 = float(cull[3]) - 70.0

    sy0 = max(0.0, min(1.0, (iy0 - vy) / vh))
    sy1 = max(sy0, min(1.0, (iy1 - vy) / vh))

    # 1. Preferred bottom slot if completely below active drawing area
    if sy1 <= (bot_pref - half_h - pad):
        return round(bot_pref, 4)

    # 2. Gently lower within bottom safe zone if active artwork clears bot_max
    needed_bot = sy1 + pad + half_h
    if needed_bot <= bot_max:
        return round(needed_bot, 4)

    # 3. Flip cleanly to top safe zone if active artwork sits in lower half of screen
    if sy0 >= (top_pref + half_h + pad):
        return round(top_pref, 4)

    # 4. Fallback: pick whichever side (top or bottom) has more breathing room
    return round(top_pref if sy0 > (1.0 - sy1) else bot_max, 4)


def assemble_voiceover_and_captions(
    timeline_path: Path,
    vo_sections_path: Path,
    output_dir: Path | None = None,
    target_lufs: float = -16.0,
    min_lead_in_s: float = DEFAULT_VO_LEAD_IN_S,
) -> dict[str, Any]:
    """Place per-section WAVs and word timestamps onto exact timeline.json positions."""
    tl = json.loads(timeline_path.read_text(encoding="utf-8"))
    vo_sec_data = json.loads(vo_sections_path.read_text(encoding="utf-8"))
    out_dir = output_dir or timeline_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    duration = float(tl["duration"])
    sr = SAMPLE_RATE
    total_samples = int(round(duration * sr)) + 1
    track = np.zeros(total_samples, dtype=np.float64)

    aspect = str((tl.get("output") or {}).get("aspect_ratio") or "16:9")

    # Optional structure_plan.json lookup for exact ink_bbox_1920
    plan_ink_by_id: dict[str, list[float]] = {}
    plan_cand = timeline_path.parent / "structure_plan.json"
    if plan_cand.exists():
        try:
            pl = json.loads(plan_cand.read_text(encoding="utf-8"))
            for ps in pl.get("sections", []):
                if ps.get("id") and ps.get("ink_bbox_1920"):
                    plan_ink_by_id[str(ps["id"])] = ps["ink_bbox_1920"]
        except Exception:
            pass

    vo_by_id = {str(s["id"]): s for s in vo_sec_data.get("sections", [])}
    tl_vo = tl.get("voiceover") or {}
    tl_vo_secs = {str(s["id"]): s for s in (tl_vo.get("sections") or [])}

    global_words: list[dict[str, Any]] = []
    placed_sections: list[dict[str, Any]] = []
    anchor_y_by_sec: dict[str, float] = {}
    prev_placed_end = 0.0

    for tl_sec in tl.get("sections", []):
        sid = str(tl_sec["id"])
        anchor_y_by_sec[sid] = _compute_safe_anchor_y_frac(tl_sec, aspect, plan_ink_by_id.get(sid))
        vsec = vo_by_id.get(sid)
        if not vsec or not vsec.get("wav_path"):
            continue
        wav_p = Path(vsec["wav_path"])
        if not wav_p.exists():
            continue

        # Exact placed start time from timeline.json["voiceover"], or fallback to t_ink_start.
        # Enforce at least min_lead_in_s (default 0.50s) of non-voice at the start of the video
        # so TTS/voiceover never starts abruptly at t=0 (Lyria music still starts at t=0.0).
        placement = tl_vo_secs.get(sid) or {}
        t_start = float(placement.get("t_vo_start", tl_sec.get("t_ink_start", 0.0)))
        if not placed_sections:
            t_start = max(t_start, max(0.0, float(min_lead_in_s)))
        elif t_start < prev_placed_end + 0.05:
            t_start = round(prev_placed_end + 0.05, 4)

        clip, _ = _read_wav_mono(wav_p, target_sr=sr)
        s0 = max(0, int(round(t_start * sr)))
        s1 = min(total_samples, s0 + len(clip))
        n = s1 - s0
        if n > 0:
            track[s0:s1] += clip[:n]
        prev_placed_end = t_start + len(clip) / float(sr)

        accent = vsec.get("accent_color") or "#FFE566"
        placed_sections.append(
            {
                "id": sid,
                "t_vo_start": round(t_start, 4),
                "t_vo_end": round(t_start + len(clip) / float(sr), 4),
                "accent_color": accent,
                "anchor_y_frac": anchor_y_by_sec[sid],
            }
        )
        for w in vsec.get("words", []):
            gs = round(t_start + float(w["start_s"]), 3)
            ge = round(t_start + float(w["end_s"]), 3)
            if gs < duration:
                global_words.append(
                    {
                        "word": str(w["word"]),
                        "start_s": gs,
                        "end_s": min(round(duration, 3), max(gs + 0.04, ge)),
                        "sec_id": sid,
                        "accent_color": accent,
                        "anchor_y_frac": anchor_y_by_sec[sid],
                        "emphasis": bool(w.get("emphasis", False)),
                    }
                )

    global_words.sort(key=lambda x: x["start_s"])
    # Ensure no cross-section overlap on word timestamps
    for i in range(1, len(global_words)):
        if global_words[i]["start_s"] < global_words[i - 1]["end_s"]:
            global_words[i - 1]["end_s"] = global_words[i]["start_s"]

    # Peak-protect and write vo_track.wav (clips are already -16 LUFS individually; do final gentle peak ceiling)
    ceil = 10.0 ** (-1.5 / 20.0)
    pk = float(np.max(np.abs(track))) if len(track) else 0.0
    if pk > ceil:
        track = ceil * np.tanh(track / ceil)

    vo_track_path = out_dir / "vo_track.wav"
    _write_wav_mono(vo_track_path, track, sr=sr)

    # Chunk words into readable caption cues for SRT/VTT & captions.json
    max_words_per_cue = 4 if aspect == "9:16" else (6 if aspect == "1:1" else 7)
    cues = build_caption_cues(global_words, max_words=max_words_per_cue)

    captions_payload = {
        "slug": tl.get("slug") or vo_sec_data.get("slug"),
        "language": vo_sec_data.get("language", "en"),
        "source": vo_sec_data.get("source", "tts"),
        "aspect_ratio": aspect,
        "duration_s": round(duration, 3),
        "vo_track_wav": str(vo_track_path),
        "sections": placed_sections,
        "words": global_words,
        "cues": cues,
    }
    captions_json = out_dir / "captions.json"
    captions_json.write_text(json.dumps(captions_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export SRT & VTT
    srt_lines: list[str] = []
    vtt_lines: list[str] = ["WEBVTT", ""]
    for idx, cue in enumerate(cues, start=1):
        txt = " ".join(w["word"] for w in cue["words"])
        srt_lines.append(str(idx))
        srt_lines.append(f"{_fmt_srt_time(cue['start_s'])} --> {_fmt_srt_time(cue['end_s'])}")
        srt_lines.append(txt)
        srt_lines.append("")
        vtt_lines.append(f"{_fmt_vtt_time(cue['start_s'])} --> {_fmt_vtt_time(cue['end_s'])}")
        vtt_lines.append(txt)
        vtt_lines.append("")

    srt_path = out_dir / "captions.srt"
    vtt_path = out_dir / "captions.vtt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")

    print(
        f"[voiceover] assembled {vo_track_path.name} ({duration:.2f}s) + "
        f"{len(global_words)} words / {len(cues)} cues -> {captions_json.name}, {srt_path.name}, {vtt_path.name}"
    )
    return {
        "vo_track_wav": str(vo_track_path),
        "captions_json": str(captions_json),
        "captions_srt": str(srt_path),
        "captions_vtt": str(vtt_path),
        "word_count": len(global_words),
        "cue_count": len(cues),
    }


def build_caption_cues(
    words: list[dict[str, Any]],
    max_words: int = 5,
    max_chars: int = 28,
    pause_break_s: float = 0.42,
) -> list[dict[str, Any]]:
    """Group word-level timestamps into natural, rhythm-aware caption chunks without orphan words."""
    if not words:
        return []
    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        cues.append(
            {
                "start_s": buf[0]["start_s"],
                "end_s": buf[-1]["end_s"],
                "sec_id": buf[0].get("sec_id", ""),
                "accent_color": buf[0].get("accent_color", "#FFE566"),
                "anchor_y_frac": buf[0].get("anchor_y_frac"),
                "words": buf,
            }
        )
        buf = []

    for i, w in enumerate(words):
        if buf:
            gap = float(w["start_s"]) - float(buf[-1]["end_s"])
            same_sec = w.get("sec_id") == buf[-1].get("sec_id")
            cur_chars = sum(len(x["word"]) + 1 for x in buf) + len(w["word"])
            prev_word = buf[-1]["word"]
            hard_punct = prev_word.endswith((".", "!", "?", "—"))
            soft_punct = prev_word.endswith((",", ";", ":")) and len(buf) >= max(2, max_words - 2)
            if (not same_sec) or gap >= pause_break_s or hard_punct or soft_punct or len(buf) >= max_words or cur_chars > max_chars:
                flush()
        buf.append(w)
    flush()

    # Prevent ugly 1-word orphan cues inside the same section by borrowing from previous cue when possible
    merged: list[dict[str, Any]] = []
    for cue in cues:
        if (
            merged
            and len(cue["words"]) == 1
            and cue["sec_id"] == merged[-1]["sec_id"]
            and (cue["start_s"] - merged[-1]["end_s"]) < 0.35
            and len(merged[-1]["words"]) >= 3
        ):
            # Rebalance: move last word of prev cue into this cue (unless prev ended with sentence period)
            if not merged[-1]["words"][-1]["word"].endswith((".", "!", "?")):
                moved = merged[-1]["words"].pop()
                merged[-1]["end_s"] = merged[-1]["words"][-1]["end_s"]
                cue["words"].insert(0, moved)
                cue["start_s"] = moved["start_s"]
        merged.append(cue)
    return merged


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Sketchnote Studio Voiceover Engine (Script Studio, Gemini TTS, EN/FR Human Voice Editor).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # draft-script
    p_draft = sub.add_parser("draft-script", help="Draft section-by-section narration script (vo_script.json + vo_script.md).")
    p_draft.add_argument("--structure-plan", required=True, type=Path)
    p_draft.add_argument("--image", type=Path, default=None)
    p_draft.add_argument("--output-dir", type=Path, default=None)
    p_draft.add_argument("--language", choices=["en", "fr"], default="en")
    p_draft.add_argument("--tone", choices=["energetic_short", "conversational", "calm_explainer"], default=None)
    p_draft.add_argument("--target-seconds", type=float, default=None)
    p_draft.add_argument("--source-notes", type=Path, default=None)
    p_draft.add_argument("--model", default=DEFAULT_SCRIPT_MODEL)

    # sync-script
    p_sync = sub.add_parser("sync-script", help="Sync edits from vo_script.md back into vo_script.json.")
    p_sync.add_argument("--md", required=True, type=Path)
    p_sync.add_argument("--json", type=Path, default=None)

    # tts
    p_tts = sub.add_parser("tts", help="Synthesize per-section Gemini TTS clips and align words -> vo_sections.json.")
    p_tts.add_argument("--script", required=True, type=Path, help="vo_script.json or vo_script.md")
    p_tts.add_argument("--structure-plan", type=Path, default=None)
    p_tts.add_argument("--output-dir", type=Path, default=None)
    p_tts.add_argument("--voice", default=DEFAULT_TTS_VOICE, help="Gemini TTS voice (e.g. Puck, Kore, Zephyr, Charon, Fenrir, Aoede)")
    p_tts.add_argument("--language", choices=["en", "fr"], default=None)
    p_tts.add_argument("--tts-model", default=DEFAULT_TTS_MODEL)
    p_tts.add_argument("--align-model", default=DEFAULT_ALIGN_MODEL)
    p_tts.add_argument("--speed", type=float, default=1.0)
    p_tts.add_argument("--no-cache", action="store_true")

    # edit-recording
    p_rec = sub.add_parser("edit-recording", help="Clean raw human voiceover (EN/FR fillers, retakes, pauses) -> vo_edits.json + vo_sections.json.")
    p_rec.add_argument("--recording", required=True, type=Path)
    p_rec.add_argument("--structure-plan", required=True, type=Path)
    p_rec.add_argument("--script", type=Path, default=None)
    p_rec.add_argument("--cue-markers", type=Path, default=None)
    p_rec.add_argument("--output-dir", type=Path, default=None)
    p_rec.add_argument("--language", choices=["auto", "en", "fr"], default="auto")
    p_rec.add_argument("--max-pause", type=float, default=0.38)
    p_rec.add_argument("--target-pause", type=float, default=0.18)
    p_rec.add_argument("--model", default=DEFAULT_EDIT_MODEL)

    # apply-edits
    p_app = sub.add_parser("apply-edits", help="Re-apply manually tweaked vo_edits.json locally (zero API calls).")
    p_app.add_argument("--edits", required=True, type=Path)
    p_app.add_argument("--output-dir", type=Path, default=None)

    # assemble
    p_asm = sub.add_parser("assemble", help="Assemble vo_track.wav + captions.json/.srt/.vtt aligned to timeline.json.")
    p_asm.add_argument("--timeline", required=True, type=Path)
    p_asm.add_argument("--vo-sections", required=True, type=Path)
    p_asm.add_argument("--output-dir", type=Path, default=None)
    p_asm.add_argument(
        "--min-lead-in",
        type=float,
        default=DEFAULT_VO_LEAD_IN_S,
        help=f"Minimum non-voice silence at video start in seconds (default: {DEFAULT_VO_LEAD_IN_S:.2f}s)",
    )

    args = parser.parse_args()
    if args.cmd == "draft-script":
        draft_script(
            structure_plan_path=args.structure_plan,
            image_path=args.image,
            output_dir=args.output_dir,
            language=args.language,
            tone=args.tone,
            target_seconds=args.target_seconds,
            source_notes_path=args.source_notes,
            model=args.model,
        )
    elif args.cmd == "sync-script":
        j_path = args.json or args.md.with_suffix(".json")
        sync_script_from_markdown(args.md, j_path)
    elif args.cmd == "tts":
        synthesize_tts_sections(
            script_path=args.script,
            structure_plan_path=args.structure_plan,
            output_dir=args.output_dir,
            voice=args.voice,
            language=args.language,
            tts_model=args.tts_model,
            align_model=args.align_model,
            speed=args.speed,
            no_cache=args.no_cache,
        )
    elif args.cmd == "edit-recording":
        edit_human_recording(
            recording_path=args.recording,
            structure_plan_path=args.structure_plan,
            script_path=args.script,
            cue_markers_path=args.cue_markers,
            output_dir=args.output_dir,
            language=args.language,
            max_pause_s=args.max_pause,
            target_pause_s=args.target_pause,
            model=args.model,
        )
    elif args.cmd == "apply-edits":
        apply_recording_edits(edits_path=args.edits, output_dir=args.output_dir)
    elif args.cmd == "assemble":
        assemble_voiceover_and_captions(
            timeline_path=args.timeline,
            vo_sections_path=args.vo_sections,
            output_dir=args.output_dir,
            min_lead_in_s=args.min_lead_in,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
