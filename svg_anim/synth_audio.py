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

"""Synthesize realistic dry pen & chisel-marker foley WAV + audio_events.json from timeline & manifest."""

from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

ROOT_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(ROOT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(ROOT_SCRIPTS))

from generate_music import add_music_args, prepare_background_music, resolve_music_config  # noqa: E402


SAMPLE_RATE = 48000
DEFAULT_MARKER_SAMPLE = Path(__file__).resolve().parent / "assets" / "audio" / "freesound_757215_marker_loop.wav"


def _bbox_dist(b1: list[float] | None, b2: list[float] | None) -> float:
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0
    if tuple(round(float(v), 1) for v in b1) == tuple(round(float(v), 1) for v in b2):
        return 0.0
    cx1, cy1 = float(b1[0]) + 0.5 * float(b1[2]), float(b1[1]) + 0.5 * float(b1[3])
    cx2, cy2 = float(b2[0]) + 0.5 * float(b2[2]), float(b2[1]) + 0.5 * float(b2[3])
    return math.hypot(cx2 - cx1, cy2 - cy1)


def _load_manifest_index(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
    if not manifest_path or not manifest_path.exists():
        return {}
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for sec in mf.get("sections", []):
        for key in ("ink_strokes", "fill_strokes", "strokes"):
            for item in sec.get(key, []):
                sid = item.get("id") or item.get("stroke_id")
                if sid:
                    by_id[str(sid)] = item
    return by_id


def _load_custom_sample(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} in {path}")
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if sr != target_sr and len(data) > 0:
        g = math.gcd(sr, target_sr)
        data = signal.resample_poly(data, target_sr // g, sr // g)
    std = float(np.std(data))
    if std > 1e-8:
        data /= std
    return data


def _plan_ink_events(
    ink_strokes: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build irregular handwriting gesture events with curved pressure arcs & pen-lift pauses."""
    if not ink_strokes:
        return []

    raw_clusters: list[dict[str, Any]] = []
    cur_strokes: list[dict[str, Any]] = []
    cur_start = float(ink_strokes[0]["begin"])
    cur_end = float(ink_strokes[0]["end"])
    cur_cap = float(np.clip(rng.lognormal(math.log(0.105), 0.42), 0.048, 0.190))

    def flush_cluster(gap_after: float) -> None:
        nonlocal cur_strokes, cur_start, cur_end, cur_cap
        if not cur_strokes:
            return
        raw_clusters.append(
            {
                "raw_t0": cur_start,
                "raw_t1": cur_end,
                "gap_after": gap_after,
                "strokes": cur_strokes,
                "total_len": sum(float(x.get("data_len", x.get("len", 8.0))) for x in cur_strokes),
            }
        )
        cur_strokes = []

    for s in ink_strokes:
        sb = float(s["begin"])
        se = float(s["end"])
        if not cur_strokes:
            cur_strokes = [s]
            cur_start = sb
            cur_end = se
            cur_cap = float(np.clip(rng.lognormal(math.log(0.105), 0.42), 0.048, 0.190))
            continue

        prev = cur_strokes[-1]
        prev_end = float(prev["end"])
        ext_gap = sb - prev_end
        if ext_gap >= 0.05:
            flush_cluster(0.0)
            cur_strokes = [s]
            cur_start = sb
            cur_end = se
            cur_cap = float(np.clip(rng.lognormal(math.log(0.105), 0.42), 0.048, 0.190))
            continue

        m_prev = manifest_by_id.get(prev["id"], {})
        m_cur = manifest_by_id.get(s["id"], {})
        b_dist = _bbox_dist(m_prev.get("bbox_1920"), m_cur.get("bbox_1920"))
        sub_changed = prev.get("sub_id") != s.get("sub_id")
        gest_dur = se - cur_start

        gap_after = 0.0
        split = False
        if sub_changed:
            gap_after = float(rng.uniform(0.045, 0.115))
            split = True
        elif b_dist > 22.0:
            gap_after = float(rng.uniform(0.032, 0.088))
            split = True
        elif b_dist > 8.0 and rng.random() > 0.28:
            gap_after = float(rng.uniform(0.016, 0.046))
            split = True
        elif gest_dur >= cur_cap and (cur_end - cur_start) >= 0.045:
            if len(cur_strokes) > 1 or (cur_end - cur_start) >= 0.270:
                gap_after = float(rng.uniform(0.020, 0.062))
                split = True

        if split:
            flush_cluster(gap_after)
            cur_strokes = [s]
            cur_start = sb
            cur_end = se
            cur_cap = float(np.clip(rng.lognormal(math.log(0.105), 0.42), 0.048, 0.190))
        else:
            cur_strokes.append(s)
            cur_end = max(cur_end, se)

    flush_cluster(0.0)

    events: list[dict[str, Any]] = []
    sec_blocks: list[list[dict[str, Any]]] = []
    for cl in raw_clusters:
        if not sec_blocks or cl["raw_t0"] - sec_blocks[-1][-1]["raw_t1"] >= 0.05:
            sec_blocks.append([cl])
        else:
            sec_blocks[-1].append(cl)

    for block in sec_blocks:
        win_start = block[0]["raw_t0"]
        win_end = block[-1]["raw_t1"]
        win_dur = win_end - win_start
        if win_dur <= 0.03:
            continue

        merged_blocks: list[dict[str, Any]] = []
        acc_start = block[0]["raw_t0"]
        acc_end = block[0]["raw_t1"]
        acc_gap = block[0]["gap_after"]
        acc_len = block[0]["total_len"]
        for idx_c in range(1, len(block)):
            cl = block[idx_c]
            cur_len = acc_end - acc_start
            if cur_len >= 0.055 and acc_gap >= 0.022:
                merged_blocks.append(
                    {"raw_t0": acc_start, "raw_t1": acc_end, "gap_after": max(0.024, acc_gap), "total_len": acc_len}
                )
                acc_start = cl["raw_t0"]
                acc_end = cl["raw_t1"]
                acc_gap = cl["gap_after"]
                acc_len = cl["total_len"]
            else:
                acc_end = cl["raw_t1"]
                acc_gap = max(acc_gap, cl["gap_after"])
                acc_len += cl["total_len"]
        merged_blocks.append({"raw_t0": acc_start, "raw_t1": acc_end, "gap_after": 0.0, "total_len": acc_len})

        while len(merged_blocks) > 1:
            g_sum = sum(m["gap_after"] for m in merged_blocks[:-1])
            if g_sum <= 0.34 * win_dur:
                break
            min_idx = min(range(len(merged_blocks) - 1), key=lambda j: merged_blocks[j]["gap_after"])
            merged_blocks[min_idx]["raw_t1"] = merged_blocks[min_idx + 1]["raw_t1"]
            merged_blocks[min_idx]["gap_after"] = merged_blocks[min_idx + 1]["gap_after"]
            merged_blocks[min_idx]["total_len"] += merged_blocks[min_idx + 1]["total_len"]
            merged_blocks.pop(min_idx + 1)

        raw_durs = [max(0.042, m["raw_t1"] - m["raw_t0"]) * float(rng.uniform(0.55, 1.85)) for m in merged_blocks]
        raw_gaps = [m["gap_after"] * float(rng.uniform(0.65, 1.75)) for m in merged_blocks[:-1]] + [0.0]
        sum_gaps = sum(raw_gaps)
        if sum_gaps < 0.20 * win_dur and len(merged_blocks) > 1:
            extra = (0.26 * win_dur - sum_gaps) / (len(merged_blocks) - 1)
            raw_gaps = [g + extra * float(rng.uniform(0.35, 1.85)) for g in raw_gaps[:-1]] + [0.0]
            s2 = sum(raw_gaps)
            if s2 > 0.34 * win_dur:
                raw_gaps = [g * (0.30 * win_dur / s2) for g in raw_gaps]

        sound_budget = max(0.04, win_dur - sum(raw_gaps))
        sum_raw_d = sum(raw_durs)
        cursor = win_start
        for k, cl in enumerate(merged_blocks):
            gdur = max(0.036, sound_budget * (raw_durs[k] / sum_raw_d))
            t0 = max(win_start, cursor)
            t1 = min(win_end, t0 + gdur)
            if t1 - t0 >= 0.030:
                # Wide ±6.5 dB stroke-to-stroke dynamic variation: short flicks quieter, main strokes firmer
                is_light = (t1 - t0) < 0.085 or cl["total_len"] < 40.0
                if is_light:
                    gain_db = float(rng.uniform(-6.5, 0.5))
                else:
                    gain_db = float(rng.uniform(-3.0, 5.5))
                f0 = float(rng.uniform(1950.0, 3600.0))
                f1 = float(np.clip(f0 * rng.uniform(0.75, 1.42), 1800.0, 5200.0))
                # Skewed curved bell/triangular pressure arcs (no flat-top bricks!)
                a = float(rng.uniform(0.50, 1.35))
                b = float(rng.uniform(0.65, 1.85))
                nib_tap = bool(k > 0 and raw_gaps[k - 1] >= 0.026 and rng.random() < 0.52)
                events.append(
                    {
                        "t0": round(t0, 4),
                        "t1": round(t1, 4),
                        "stage": "ink",
                        "gain": round(10.0 ** (gain_db / 20.0), 4),
                        "f0": round(f0, 1),
                        "f1": round(f1, 1),
                        "a": round(a, 3),
                        "b": round(b, 3),
                        "is_push": True,
                        "nib_tap": nib_tap,
                        "felt_res": False,
                    }
                )
            cursor = t1 + raw_gaps[k]

    return events


def _section_psd_and_sil(sig: np.ndarray, sr: int) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Return (f_mod, p_mod, sil_frac) matching audit_svg_anim Welch metric."""
    frame_len = int(0.020 * sr)
    pad = int(0.020 * sr) if len(sig) > int(0.080 * sr) else 0
    sub = sig[pad : len(sig) - pad]
    n_fr = len(sub) // frame_len
    if n_fr < 16:
        return None, None, 0.42
    frames = sub[: n_fr * frame_len].reshape(n_fr, frame_len)
    lin_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db_rms = 20.0 * np.log10(lin_rms + 1e-12)
    sil_frac = float(np.mean(db_rms < -50.0))
    env = lin_rms - np.mean(lin_rms)
    f_mod, p_mod = signal.welch(env, fs=50.0, nperseg=min(len(env), 128))
    return f_mod, p_mod, sil_frac


def _psd_peak_ratio(f_mod: np.ndarray | None, p_mod: np.ndarray | None) -> float:
    if f_mod is None or p_mod is None:
        return 0.0
    hi = p_mod[f_mod >= 2.0]
    return float(np.max(hi) / np.median(hi)) if (hi.size > 0 and np.median(hi) > 0) else 99.0


def _plan_fill_section_events(
    sec_strokes: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    is_watercolor: bool = False,
) -> list[dict[str, Any]]:
    """Plan one Stage B section of broad marker sweeps or slow flowing watercolor washes."""
    win_start = float(sec_strokes[0]["begin"])
    win_end = float(sec_strokes[-1]["end"])
    win_dur = win_end - win_start
    if win_dur <= 0.04:
        return []

    shapes: list[dict[str, Any]] = []
    for s in sec_strokes:
        m = manifest_by_id.get(s["id"], {})
        bbox = m.get("bbox_1920") or [0.0, 0.0, 60.0, 60.0]
        sub_id = s.get("sub_id", "")
        sb, se = float(s["begin"]), float(s["end"])
        if not shapes:
            shapes.append({"sub_id": sub_id, "bbox": bbox, "t0": sb, "t1": se})
        else:
            prev = shapes[-1]
            dist = _bbox_dist(prev["bbox"], bbox)
            if sub_id != prev["sub_id"] or dist > 28.0:
                shapes.append({"sub_id": sub_id, "bbox": bbox, "t0": sb, "t1": se})
            else:
                prev["t1"] = max(prev["t1"], se)

    events_sec: list[dict[str, Any]] = []
    t_cur = win_start
    is_push = bool(rng.random() < 0.5)
    last_lift_t = win_start
    next_lift_min = float(rng.uniform(0.22, 0.55))

    def _shape_at(t_val: float) -> dict[str, Any]:
        for sh in shapes:
            if t_val <= sh["t1"]:
                return sh
        return shapes[-1]

    prev_sh = shapes[0]
    deck_modes = [0, 1, 2, 3]
    deck_pos = 4
    while t_cur < win_end - 0.085:
        rem = win_end - t_cur
        cur_sh = _shape_at(t_cur)
        bw, bh = float(cur_sh["bbox"][2]), float(cur_sh["bbox"][3])
        is_small = max(bw, bh) < 40.0
        jumped = cur_sh is not prev_sh and (
            cur_sh["sub_id"] != prev_sh["sub_id"] or _bbox_dist(prev_sh["bbox"], cur_sh["bbox"]) > 45.0
        )
        prev_sh = cur_sh

        if deck_pos >= len(deck_modes):
            rng.shuffle(deck_modes)
            deck_pos = 0
        m_idx = deck_modes[deck_pos]
        deck_pos += 1
        if is_small and m_idx >= 2:
            m_idx = int(rng.choice([0, 1]))
        if is_watercolor:
            if m_idx == 0:
                sd = float(rng.uniform(0.140, 0.240))
                gp = float(rng.uniform(0.045, 0.085))
            elif m_idx == 1:
                sd = float(rng.uniform(0.280, 0.440))
                gp = float(rng.uniform(0.055, 0.100))
            elif m_idx == 2:
                sd = float(rng.uniform(0.440, 0.640))
                gp = float(rng.uniform(0.065, 0.120))
            else:
                sd = float(rng.uniform(0.600, 0.880))
                gp = float(rng.uniform(0.075, 0.135))
        else:
            if m_idx == 0:
                sd = float(rng.uniform(0.065, 0.115))
                gp = float(rng.uniform(0.055, 0.125))
            elif m_idx == 1:
                sd = float(rng.uniform(0.140, 0.215))
                gp = float(rng.uniform(0.085, 0.175))
            elif m_idx == 2:
                sd = float(rng.uniform(0.240, 0.340))
                gp = float(rng.uniform(0.120, 0.220))
            else:
                sd = float(rng.uniform(0.420, 0.680))
                gp = float(rng.uniform(0.160, 0.280))

        if jumped and (t_cur - last_lift_t) >= next_lift_min:
            gp = max(gp, float(rng.uniform(0.085, 0.145) if is_watercolor else rng.uniform(0.110, 0.195)))
            last_lift_t = t_cur + sd
            next_lift_min = float(rng.uniform(0.25, 0.60))

        if sd > rem:
            sd = rem
        t0 = t_cur
        t1 = t0 + sd

        if t1 - t0 >= 0.080:
            if is_watercolor:
                gain_db = float(rng.uniform(-2.2, 2.0))
                if is_push:
                    f0 = float(rng.uniform(260.0, 310.0))
                    f1 = float(rng.uniform(580.0, 680.0))
                else:
                    f0 = float(rng.uniform(510.0, 590.0))
                    f1 = float(rng.uniform(240.0, 290.0))
                a = float(rng.uniform(0.55, 0.90))
                b = float(rng.uniform(0.65, 1.05))
                felt_res = False
            else:
                gain_db = float(rng.uniform(-3.5, 3.0))
                if is_push:
                    f0 = float(rng.uniform(1600.0, 2600.0))
                    f1 = float(np.clip(f0 * rng.uniform(1.05, 1.38), 1800.0, 4200.0))
                else:
                    f0 = float(rng.uniform(1150.0, 2100.0))
                    f1 = float(np.clip(f0 * rng.uniform(0.78, 1.12), 1000.0, 3200.0))
                a = float(rng.uniform(0.35, 0.78))
                b = float(rng.uniform(0.42, 0.90))
                felt_res = bool((t1 - t0) >= 0.190 and rng.random() < 0.16)
            events_sec.append(
                {
                    "t0": round(t0, 4),
                    "t1": round(t1, 4),
                    "stage": "fill",
                    "gain": round(10.0 ** (gain_db / 20.0), 4),
                    "f0": round(f0, 1),
                    "f1": round(f1, 1),
                    "a": round(a, 3),
                    "b": round(b, 3),
                    "is_push": is_push,
                    "nib_tap": False,
                    "felt_res": felt_res,
                }
            )
            if rng.random() < 0.68:
                is_push = not is_push
        t_cur = t1 + gp

    return events_sec


def _plan_fill_events(
    fill_strokes: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    is_watercolor: bool = False,
) -> list[dict[str, Any]]:
    """Split Stage B strokes into contiguous sections."""
    if not fill_strokes:
        return []
    sec_windows: list[list[dict[str, Any]]] = []
    for s in fill_strokes:
        if not sec_windows or float(s["begin"]) - float(sec_windows[-1][-1]["end"]) >= 0.05:
            sec_windows.append([s])
        else:
            sec_windows[-1].append(s)
    out: list[dict[str, Any]] = []
    for sec_s in sec_windows:
        out.extend(_plan_fill_section_events(sec_s, manifest_by_id, rng, is_watercolor=is_watercolor))
    return out


def _peaking_biquad_sos(fc: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Standard RBJ peaking EQ biquad returned as 1x6 SOS."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    alpha = math.sin(w0) / (2.0 * max(0.1, q))
    c = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * c
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * c
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _highshelf_biquad_sos(fc: float, gain_db: float, slope: float, sr: int) -> np.ndarray:
    """RBJ high-shelf biquad returned as 1x6 SOS."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    c = math.cos(w0)
    s = math.sin(w0)
    alpha = (s / 2.0) * math.sqrt((a + 1.0 / a) * (1.0 / max(0.1, slope) - 1.0) + 2.0)
    sq2a = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * c + sq2a)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * c)
    b2 = a * ((a + 1.0) + (a - 1.0) * c - sq2a)
    a0 = (a + 1.0) - (a - 1.0) * c + sq2a
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * c)
    a2 = (a + 1.0) - (a - 1.0) * c - sq2a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _lowshelf_biquad_sos(fc: float, gain_db: float, slope: float, sr: int) -> np.ndarray:
    """RBJ low-shelf biquad returned as 1x6 SOS."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    c = math.cos(w0)
    s = math.sin(w0)
    alpha = (s / 2.0) * math.sqrt((a + 1.0 / a) * (1.0 / max(0.1, slope) - 1.0) + 2.0)
    sq2a = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * c + sq2a)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * c)
    b2 = a * ((a + 1.0) - (a - 1.0) * c - sq2a)
    a0 = (a + 1.0) + (a - 1.0) * c + sq2a
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * c)
    a2 = (a + 1.0) + (a - 1.0) * c - sq2a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _pink_tilt_sos(sr: int, slope_scale: float = 1.0) -> np.ndarray:
    """Smooth ~-3*slope_scale dB/oct (1/f pink) physical friction bed across 200 Hz - 16 kHz."""
    return np.vstack(
        [
            _highshelf_biquad_sos(1200.0, -4.5 * slope_scale, 0.45, sr),
            _highshelf_biquad_sos(4200.0, -4.5 * slope_scale, 0.45, sr),
            _highshelf_biquad_sos(9500.0, -3.5 * slope_scale, 0.50, sr),
        ]
    )


def _apply_series_eq(
    x: np.ndarray,
    sr: int,
    *,
    hp_hz: float,
    lp_hz: float,
    peaks: list[tuple[float, float, float]],
    low_shelf: tuple[float, float, float] | None = None,
    high_shelf: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Phase-coherent cascaded EQ chain (zero parallel crossover notches)."""
    blocks = [
        signal.butter(2, hp_hz, btype="highpass", fs=sr, output="sos"),
        signal.butter(3, min(lp_hz, sr * 0.46), btype="lowpass", fs=sr, output="sos"),
    ]
    if low_shelf is not None:
        blocks.append(_lowshelf_biquad_sos(low_shelf[0], low_shelf[1], low_shelf[2], sr))
    for fc, gdb, q in peaks:
        blocks.append(_peaking_biquad_sos(fc, gdb, q, sr))
    if high_shelf is not None:
        blocks.append(_highshelf_biquad_sos(high_shelf[0], high_shelf[1], high_shelf[2], sr))
    return signal.sosfilt(np.vstack(blocks), x)


def _velocity_tilt_blend(
    x: np.ndarray,
    vel: np.ndarray,
    sr: int,
    *,
    shelf_hz: float = 2800.0,
    dark_db: float = -6.0,
    bright_db: float = +4.0,
) -> np.ndarray:
    """Notch-free dynamic high-shelf spectral tilt driven by instantaneous stroke velocity."""
    sos_dark = _highshelf_biquad_sos(shelf_hz, 0.5 * dark_db, 0.65, sr)
    sos_bright = _highshelf_biquad_sos(shelf_hz, 0.5 * bright_db, 0.65, sr)
    if len(x) > 32:
        y_dark = signal.sosfiltfilt(sos_dark, x)
        y_bright = signal.sosfiltfilt(sos_bright, x)
    else:
        y_dark = signal.sosfilt(_highshelf_biquad_sos(shelf_hz, dark_db, 0.65, sr), x)
        y_bright = signal.sosfilt(_highshelf_biquad_sos(shelf_hz, bright_db, 0.65, sr), x)
    v = np.clip(vel, 0.0, 1.0)
    return (1.0 - v) * y_dark + v * y_bright


def _generate_broadband_friction_exc(
    rng: np.random.Generator,
    n_samples: int,
    sr: int,
    *,
    pink_scale: float = 1.0,
    stick_exp: float = 1.18,
    grain_rate: float = 640.0,
    grain_mix: float = 0.26,
    fiber_f_range: tuple[float, float] = (1100.0, 2600.0),
    fiber_decay_ms: float = 0.90,
) -> np.ndarray:
    """Natural 1/f pink broadband stick-slip + micro-fiber paper-tooth excitation (200Hz-16kHz)."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    g = rng.standard_normal(n_samples)
    stick_slip = np.sign(g) * (np.abs(g) ** stick_exp)
    ss_std = float(np.std(stick_slip))
    if ss_std > 1e-8:
        stick_slip /= ss_std

    if grain_mix > 0.01:
        p = min(0.12, grain_rate / sr)
        mask = rng.random(n_samples) < p
        impulses = np.zeros(n_samples, dtype=np.float64)
        n_imp = int(np.sum(mask))
        if n_imp > 0:
            impulses[mask] = (0.35 + rng.uniform(0.0, 0.85, size=n_imp)) * rng.choice([-1.0, 1.0], size=n_imp)

        fiber_len = max(40, int(0.0032 * sr))
        tf = np.arange(fiber_len, dtype=np.float64) / sr
        f_fiber = float(rng.uniform(*fiber_f_range))
        win_on = np.minimum(1.0, tf / 0.00028)
        fiber_ir = win_on * np.exp(-tf / (fiber_decay_ms * 1e-3)) * (
            0.55 * np.cos(2.0 * math.pi * f_fiber * tf) + 0.45 * rng.standard_normal(fiber_len)
        )
        fiber_tex = signal.fftconvolve(impulses, fiber_ir, mode="full")[:n_samples]
        ft_std = float(np.std(fiber_tex))
        if ft_std > 1e-8:
            fiber_tex /= ft_std
        combined = (1.0 - grain_mix) * stick_slip + grain_mix * fiber_tex
    else:
        combined = stick_slip

    if pink_scale > 0.0:
        combined = signal.sosfilt(_pink_tilt_sos(sr, slope_scale=pink_scale), combined)
    c_std = float(np.std(combined))
    if c_std > 1e-8:
        combined /= c_std
    return combined


def _soft_nib_touch(n: int, sr: int, rng: np.random.Generator, f_body: float = 1020.0, strength: float = 0.14) -> np.ndarray:
    """Physical damped paper-contact thud (no synthetic sine click)."""
    out = np.zeros(n, dtype=np.float64)
    if n < int(0.018 * sr):
        return out
    t_len = int(rng.uniform(0.005, 0.009) * sr)
    t = np.arange(t_len, dtype=np.float64) / sr
    noise = rng.standard_normal(t_len)
    sos_thud = signal.butter(
        2, [max(250.0, f_body * 0.55), min(3200.0, f_body * 1.6)], btype="bandpass", fs=sr, output="sos"
    )
    thud = signal.sosfilt(sos_thud, noise) * np.exp(-t / 0.0022)
    pk = float(np.max(np.abs(thud)))
    if pk > 1e-9:
        thud /= pk
    off = min(n - t_len - 1, int(rng.uniform(0.003, 0.007) * sr))
    out[off : off + t_len] = strength * thud
    return out


def _sample_chunk_varispeed(
    sample: np.ndarray,
    n: int,
    rng: np.random.Generator,
    sample_cursor: int,
    speed_range: tuple[float, float] = (0.92, 1.08),
) -> np.ndarray:
    """Draw a non-repetitive random-offset, slightly varispeed-modulated slice from a loop sample."""
    speed = float(rng.uniform(*speed_range))
    src_len = max(16, int(round(n * speed)))
    start = int((sample_cursor + int(rng.integers(0, len(sample)))) % len(sample))
    idx = (np.arange(src_len, dtype=np.int64) + start) % len(sample)
    chunk = sample[idx]
    return np.interp(np.linspace(0.0, 1.0, n, dtype=np.float64), np.linspace(0.0, 1.0, len(chunk), dtype=np.float64), chunk)


def _generate_paper_tooth_excitation(rng: np.random.Generator, n_samples: int, sr: int) -> np.ndarray:
    """Backward-compatible wrapper returning 1/f broadband paper-tooth friction excitation."""
    return _generate_broadband_friction_exc(rng, n_samples, sr)


def _time_varying_band_glide(
    x: np.ndarray,
    sr: int,
    f0: float,
    f1: float,
    q: float = 1.20,
) -> np.ndarray:
    n = len(x)
    if n < 32 or abs(f1 - f0) < 80.0:
        fc = 0.5 * (f0 + f1)
        bw_lo = max(120.0, fc / (2.0 ** (0.65 / q)))
        bw_hi = min(0.42 * sr, fc * (2.0 ** (0.65 / q)))
        sos = signal.butter(2, [bw_lo, bw_hi], btype="bandpass", fs=sr, output="sos")
        return signal.sosfilt(sos, x)

    out = np.zeros(n, dtype=np.float64)
    for idx, fc in enumerate((f0, f1)):
        bw_lo = max(120.0, fc / (2.0 ** (0.65 / q)))
        bw_hi = min(0.42 * sr, fc * (2.0 ** (0.65 / q)))
        sos = signal.butter(2, [bw_lo, bw_hi], btype="bandpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, x)
        w = np.linspace(0.0, 1.0, n, dtype=np.float64)
        out += y * ((1.0 - w) if idx == 0 else w)
    return out


def _raised_cosine_taper(n: int, att_n: int, rel_n: int) -> np.ndarray:
    taper = np.ones(n, dtype=np.float64)
    att_n = min(n // 2, max(1, att_n))
    rel_n = min(n // 2, max(1, rel_n))
    if att_n > 1:
        taper[:att_n] = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, att_n)))
    if rel_n > 1:
        taper[-rel_n:] = 0.5 * (1.0 + np.cos(math.pi * np.linspace(0.0, 1.0, rel_n)))
    return taper


def _organic_stroke_envelope(
    n: int,
    sr: int,
    rng: np.random.Generator,
    ev: dict[str, Any],
    *,
    att_range: tuple[float, float],
    rel_range: tuple[float, float],
    am_band: tuple[float, float],
    am_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (amp_env, vel_norm) where vel_norm drives dynamic HF brightness."""
    u = np.linspace(1e-4, 1.0 - 1e-4, n, dtype=np.float64)
    base = (u ** float(ev["a"])) * ((1.0 - u) ** float(ev["b"]))
    bmax = float(np.max(base))
    if bmax > 1e-9:
        base /= bmax

    mod = np.ones(n, dtype=np.float64)
    if n >= 96 and am_depth > 0.01:
        sos_am = signal.butter(2, list(am_band), btype="bandpass", fs=sr, output="sos")
        flut = signal.sosfilt(sos_am, rng.standard_normal(n))
        fstd = float(np.std(flut))
        if fstd > 1e-8:
            mod = np.clip(1.0 + am_depth * (flut / fstd), 0.32, 1.75)

    att_n = int(float(rng.uniform(*att_range)) * sr)
    rel_n = int(float(rng.uniform(*rel_range)) * sr)
    taper = _raised_cosine_taper(n, att_n, rel_n)
    amp_env = base * mod * taper
    vel = np.clip(0.55 * base + 0.45 * np.clip((mod - 0.55) / 1.05, 0.0, 1.0), 0.0, 1.0)
    return amp_env, vel


def _render_ink_event(
    ev: dict[str, Any],
    rng: np.random.Generator,
    sr: int,
    n: int,
    custom_sample: np.ndarray | None,
    sample_cursor: int,
) -> np.ndarray:
    """Default Fineliner Pen (Preset 02 — Freesound #321138 Acoustic Match).

    Warm ~1020 Hz barrel/paper cavity formant + subtle 2040 Hz overtone + 1/f pink
    micro-fiber friction bed + velocity-coupled 4-15 kHz silk/air tilt.
    When custom_sample is provided, preserves full 230 Hz-15.5 kHz spectrum with
    random offsets, ±8% varispeed, and velocity-coupled brightness breathing.
    """
    if custom_sample is not None:
        exc = _sample_chunk_varispeed(custom_sample, n, rng, sample_cursor, speed_range=(0.92, 1.08))
        clean = _apply_series_eq(exc, sr, hp_hz=230.0, lp_hz=15500.0, peaks=[])
        amp_env, vel = _organic_stroke_envelope(
            n, sr, rng, ev, att_range=(0.012, 0.024), rel_range=(0.018, 0.036), am_band=(4.5, 10.5), am_depth=0.22
        )
        tex = _velocity_tilt_blend(clean, vel, sr, shelf_hz=3000.0, dark_db=-3.5, bright_db=+2.5)
        return tex * amp_env

    exc = _generate_broadband_friction_exc(
        rng,
        n,
        sr,
        pink_scale=1.0,
        stick_exp=1.18,
        grain_rate=640.0,
        grain_mix=0.26,
        fiber_f_range=(1100.0, 2600.0),
        fiber_decay_ms=0.90,
    )
    f_cav = float(rng.uniform(960.0, 1110.0))
    shaped = _apply_series_eq(
        exc,
        sr,
        hp_hz=230.0,
        lp_hz=15000.0,
        low_shelf=(520.0, -3.5, 0.70),
        peaks=[
            (f_cav, +12.5, 3.0),
            (f_cav * 2.02, +3.2, 2.2),
            (11200.0, +3.2, 1.3),
        ],
        high_shelf=(2200.0, -2.4, 0.65),
    )
    amp_env, vel = _organic_stroke_envelope(
        n, sr, rng, ev, att_range=(0.012, 0.024), rel_range=(0.018, 0.036), am_band=(4.2, 10.0), am_depth=0.38
    )
    tex = _velocity_tilt_blend(shaped, vel, sr, shelf_hz=2600.0, dark_db=-6.5, bright_db=+5.0)
    sig = tex * amp_env

    if ev.get("nib_tap"):
        sig = sig + _soft_nib_touch(n, sr, rng, f_body=f_cav, strength=0.14) * float(np.std(sig) + 1e-6)
    return sig


def _generate_watercolor_velvet_excitation(rng: np.random.Generator, n_samples: int, sr: int) -> np.ndarray:
    """Backward-compatible wrapper returning smooth soft-bristle friction excitation."""
    return _generate_broadband_friction_exc(
        rng,
        n_samples,
        sr,
        pink_scale=0.68,
        stick_exp=1.10,
        grain_rate=420.0,
        grain_mix=0.14,
        fiber_f_range=(5500.0, 11000.0),
        fiber_decay_ms=0.55,
    )


def _generate_watercolor_wet_sheen(rng: np.random.Generator, n_samples: int, sr: int) -> np.ndarray:
    """Sparse, deeply damped warm liquid-film ripples (450-1050 Hz, zero harsh transients)."""
    buf = np.zeros(n_samples, dtype=np.float64)
    pad0 = int(0.015 * sr)
    pad1 = int(0.020 * sr)
    if n_samples <= pad0 + pad1 + 64:
        return buf
    n_rip = max(1, int((n_samples / sr) * 10.0))
    positions = rng.integers(pad0, n_samples - pad1, size=n_rip)
    for p in positions:
        r_len = int(rng.uniform(0.010, 0.018) * sr)
        if p + r_len >= n_samples:
            continue
        tr = np.arange(r_len, dtype=np.float64) / sr
        f0 = float(rng.uniform(450.0, 1050.0))
        tau = float(rng.uniform(0.0045, 0.0085))
        win = np.sin(math.pi * np.linspace(0.0, 1.0, r_len)) ** 1.2
        amp = float(rng.uniform(0.40, 1.0))
        buf[p : p + r_len] += amp * win * np.exp(-tr / tau) * np.sin(2.0 * math.pi * f0 * tr)
    sos_bp = signal.butter(2, [400.0, 1150.0], btype="bandpass", fs=sr, output="sos")
    filtered = signal.sosfilt(sos_bp, buf)
    fstd = float(np.std(filtered))
    return filtered / fstd if fstd > 1e-8 else filtered


def _render_watercolor_fill_event(
    ev: dict[str, Any],
    rng: np.random.Generator,
    sr: int,
    n: int,
    custom_sample: np.ndarray | None,
    sample_cursor: int,
) -> np.ndarray:
    """Default Watercolor Brush (Preset W2 — Bimodal Scooped-Mid Paintbrush Match).

    Replicates the physical U-shaped paintbrush spectrum (Freesound #655539):
    warm 220-900 Hz brush-heel/surface body + scooped non-scratchy 1.6-3.8 kHz mids +
    airy 5.5-18 kHz fine-bristle whisper with push/pull spectral alternation.
    """
    is_push = bool(ev.get("is_push", True))
    if custom_sample is not None:
        exc = _sample_chunk_varispeed(custom_sample, n, rng, sample_cursor, speed_range=(0.90, 1.10))
        amp_env, vel = _organic_stroke_envelope(
            n, sr, rng, ev, att_range=(0.045, 0.075), rel_range=(0.055, 0.090), am_band=(1.2, 4.5), am_depth=0.20
        )
        dark = -2.2 if is_push else -0.5
        bright = +1.5 if is_push else +3.5
        tex = _velocity_tilt_blend(exc, vel, sr, shelf_hz=3200.0, dark_db=dark, bright_db=bright)
        return tex * amp_env

    exc = _generate_broadband_friction_exc(
        rng,
        n,
        sr,
        pink_scale=0.68,
        stick_exp=1.10,
        grain_rate=420.0,
        grain_mix=0.14,
        fiber_f_range=(5500.0, 11000.0),
        fiber_decay_ms=0.55,
    )
    shaped = _apply_series_eq(
        exc,
        sr,
        hp_hz=175.0,
        lp_hz=18500.0,
        low_shelf=(920.0, +4.2 if is_push else +2.0, 0.65),
        peaks=[
            (420.0, +2.5, 1.2),
            (2350.0, -3.6, 0.90),
            (7000.0, +4.2, 0.90),
            (11200.0, +2.5, 1.1),
        ],
        high_shelf=(5500.0, +0.8 if is_push else +2.8, 0.60),
    )
    amp_env, vel = _organic_stroke_envelope(
        n, sr, rng, ev, att_range=(0.042, 0.072), rel_range=(0.055, 0.088), am_band=(1.4, 5.2), am_depth=0.24
    )
    # Subtle broadband bristle-hair micro-variation (5.5-22 Hz) keeps 4-25 Hz envelope PSD natural & flat
    if n >= 96:
        sos_br = signal.butter(2, [5.5, 22.0], btype="bandpass", fs=sr, output="sos")
        br_flut = signal.sosfilt(sos_br, rng.standard_normal(n))
        bstd = float(np.std(br_flut))
        if bstd > 1e-8:
            amp_env = amp_env * np.clip(1.0 + 0.22 * (br_flut / bstd), 0.55, 1.45)
    tex = _velocity_tilt_blend(shaped, vel, sr, shelf_hz=3600.0, dark_db=-3.5, bright_db=+3.0)
    return tex * amp_env


def _render_fill_event(
    ev: dict[str, Any],
    rng: np.random.Generator,
    sr: int,
    n: int,
    custom_sample: np.ndarray | None,
    sample_cursor: int,
    is_watercolor: bool = False,
) -> np.ndarray:
    """Default Chisel/Felt Marker (Preset M6 — Hybrid Real Freesound #757215, M2 DSP fallback)."""
    if is_watercolor:
        return _render_watercolor_fill_event(ev, rng, sr, n, custom_sample, sample_cursor)

    is_push = bool(ev.get("is_push", True))
    if custom_sample is not None:
        # Preset M6: Cleaned Freesound #757215 (or custom WAV) with random offset, ±8% varispeed & push/pull tilt
        exc = _sample_chunk_varispeed(custom_sample, n, rng, sample_cursor, speed_range=(0.92, 1.08))
        amp_env, vel = _organic_stroke_envelope(
            n, sr, rng, ev, att_range=(0.024, 0.042), rel_range=(0.030, 0.048), am_band=(1.5, 6.0), am_depth=0.22
        )
        dark = -3.0 if is_push else -4.5
        bright = +2.5 if is_push else +1.0
        tex = _velocity_tilt_blend(exc, vel, sr, shelf_hz=3200.0, dark_db=dark, bright_db=bright)
        return tex * amp_env

    # Graceful pure-DSP fallback (Preset M2 — Freesound #757215 Acoustic Match)
    exc = _generate_broadband_friction_exc(
        rng,
        n,
        sr,
        pink_scale=0.52,
        stick_exp=1.22,
        grain_rate=580.0,
        grain_mix=0.26,
        fiber_f_range=(2400.0, 5200.0),
        fiber_decay_ms=0.75,
    )
    f_felt = float(rng.uniform(2750.0, 3350.0)) if is_push else float(rng.uniform(2300.0, 2900.0))
    shaped = _apply_series_eq(
        exc,
        sr,
        hp_hz=320.0,
        lp_hz=15200.0,
        low_shelf=(1250.0, -7.0, 0.65),
        peaks=[
            (f_felt, +7.0, 1.9),
            (7200.0, +2.8, 1.1),
            (10800.0, +1.2, 1.3),
        ],
        high_shelf=(6200.0, -1.0, 0.60),
    )
    amp_env, vel = _organic_stroke_envelope(
        n, sr, rng, ev, att_range=(0.025, 0.044), rel_range=(0.030, 0.052), am_band=(1.6, 7.5), am_depth=0.34
    )
    tex = _velocity_tilt_blend(
        shaped, vel, sr, shelf_hz=3500.0, dark_db=-4.0 if is_push else -5.0, bright_db=+3.0 if is_push else +1.8
    )
    return tex * amp_env


def _load_stereo_wav(path: Path, target_samples: int) -> np.ndarray:
    """Read a 16-bit PCM WAV (mono or stereo) into float64 shape (target_samples, 2) in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV in {path}, got sampwidth={sampwidth}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_ch == 1:
        st = np.stack([data, data], axis=1)
    elif n_ch == 2:
        st = data.reshape(-1, 2)
    else:
        st = data.reshape(-1, n_ch)[:, :2]

    out = np.zeros((target_samples, 2), dtype=np.float64)
    n_copy = min(target_samples, len(st))
    if n_copy > 0:
        out[:n_copy] = st[:n_copy]
    return out


def _load_mono_wav_resampled(path: Path, target_samples: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read a 16-bit PCM WAV (mono or stereo) into float64 mono shape (target_samples,) in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV in {path}, got sampwidth={sampwidth}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    if sr != target_sr and len(data) > 0:
        g = math.gcd(sr, target_sr)
        data = signal.resample_poly(data, target_sr // g, sr // g)
    out = np.zeros(target_samples, dtype=np.float64)
    n_copy = min(target_samples, len(data))
    if n_copy > 0:
        out[:n_copy] = data[:n_copy]
    return out


def _compute_speech_duck_envelope(
    voice: np.ndarray,
    sr: int,
    attack_s: float = 0.045,
    release_s: float = 0.360,
    lookahead_s: float = 0.040,
) -> np.ndarray:
    """Return smooth [0, 1] speech activity envelope with lookahead & asymmetric attack/release."""
    n = len(voice)
    if n == 0 or float(np.max(np.abs(voice))) < 1e-6:
        return np.zeros(n, dtype=np.float64)

    hop = max(1, int(round(0.010 * sr)))  # 10ms hop
    win = max(hop, int(round(0.025 * sr)))
    sq = voice * voice
    kernel = np.ones(win, dtype=np.float64) / float(win)
    rms = np.sqrt(np.maximum(0.0, np.convolve(sq, kernel, mode="same")[::hop]))

    # Active speech when RMS > -38 dBFS
    gate = (rms > 0.012).astype(np.float64)

    # Shift slightly earlier for lookahead so music/foley ducks right before consonants hit
    la_frames = max(0, int(round(lookahead_s / 0.010)))
    if la_frames > 0 and len(gate) > la_frames:
        shifted = np.zeros_like(gate)
        shifted[:-la_frames] = np.maximum(gate[:-la_frames], gate[la_frames:])
        shifted[-la_frames:] = gate[-la_frames:]
        gate = shifted

    # Asymmetric one-pole smoother (fast attack, smooth release -> zero pumping between words)
    a_att = 1.0 - math.exp(-0.010 / max(0.005, attack_s))
    a_rel = 1.0 - math.exp(-0.010 / max(0.020, release_s))
    smooth = np.zeros_like(gate)
    cur = 0.0
    for i in range(len(gate)):
        target = gate[i]
        coeff = a_att if target > cur else a_rel
        cur += coeff * (target - cur)
        smooth[i] = cur

    # Upsample linearly to sample rate
    x_coarse = np.arange(len(smooth), dtype=np.float64) * hop
    x_fine = np.arange(n, dtype=np.float64)
    return np.clip(np.interp(x_fine, x_coarse, smooth), 0.0, 1.0)


def synthesize_audio(
    timeline_path: Path,
    output_wav: Path,
    sr: int = SAMPLE_RATE,
    manifest_path: Path | None = None,
    events_out: Path | None = None,
    ink_target_dbfs: float = -23.5,
    fill_target_dbfs: float = -21.3,
    watercolor_target_dbfs: float = -28.0,
    ink_sample_path: Path | None = None,
    fill_sample_path: Path | None = None,
    seed: int = 20261125,
    fill_style: str | None = None,
    music_cfg: dict[str, Any] | None = None,
    music_out_dir: Path | None = None,
    music_meta_name: str = "music_meta.json",
    voiceover_path: Path | None = None,
    no_foley: bool = False,
    foley_duck_db: float = -11.0,
    music_duck_db: float = -9.5,
    voice_gain: float | None = None,
    music_gain: float | None = None,
    foley_gain: float | None = None,
) -> dict[str, Any]:
    """Synthesize deterministic 48kHz 16-bit WAV (foley, mix, music, and optional ducked voiceover)."""
    tl = json.loads(timeline_path.read_text(encoding="utf-8"))
    resolved_fill_style = fill_style or (tl.get("fill_style") or {}).get("style") or "marker"
    is_watercolor = str(resolved_fill_style).lower() == "watercolor"
    if manifest_path is None:
        cand = timeline_path.parent / "elements_manifest.json"
        if cand.exists():
            manifest_path = cand
    manifest_by_id = _load_manifest_index(manifest_path)

    duration = float(tl["duration"])
    total_samples = int(round(duration * sr)) + 1
    slug = str(tl.get("slug") or timeline_path.stem.replace("timeline_", "").replace("timeline", "") or "sketchnote")

    resolved_music = resolve_music_config(None, music_cfg)
    audio_mode = resolved_music["audio_mode"] if resolved_music["enabled"] else "foley"
    has_voiceover = voiceover_path is not None and Path(voiceover_path).exists() and (voice_gain is None or voice_gain > 0.001)
    vo_mono = _load_mono_wav_resampled(Path(voiceover_path), total_samples, target_sr=sr) if has_voiceover else None
    if vo_mono is not None and voice_gain is not None:
        vo_mono = vo_mono * max(0.0, float(voice_gain))
    effective_no_foley = no_foley or (foley_gain is not None and foley_gain <= 0.001)

    if audio_mode == "music" or (has_voiceover and effective_no_foley):
        persist_dir = Path(music_out_dir) if music_out_dir is not None else timeline_path.parent
        music_meta: dict[str, Any] | None = None
        if resolved_music["enabled"] and (music_gain is None or music_gain > 0.001):
            music_meta = prepare_background_music(
                target_duration_s=duration,
                out_dir=persist_dir,
                slug=slug,
                music_cfg=resolved_music,
                sr=sr,
                meta_filename=music_meta_name,
            )
            music_st = _load_stereo_wav(Path(music_meta["fitted_wav"]), total_samples)
        else:
            music_st = np.zeros((total_samples, 2), dtype=np.float64)

        if vo_mono is not None:
            if music_gain is not None:
                # Explicit independent studio slider gain — completely steady & untouched!
                stereo = np.stack([vo_mono, vo_mono], axis=1) + music_st * max(0.0, float(music_gain))
            else:
                m_env = _compute_speech_duck_envelope(vo_mono, sr, attack_s=0.250, release_s=2.200, lookahead_s=0.120)
                bed_duck_db = max(float(music_duck_db), -4.5)
                duck_gain = 10.0 ** ((bed_duck_db * m_env) / 20.0)
                stereo = np.stack([vo_mono, vo_mono], axis=1) + music_st * duck_gain[:, None]
            effective_mode = "voice+music" if music_meta is not None else "voice"
        else:
            stereo = music_st * max(0.0, float(music_gain)) if music_gain is not None else music_st
            effective_mode = "music"

        music_ceil = 10.0 ** (-1.5 / 20.0)
        max_abs = float(np.max(np.abs(stereo)))
        if max_abs > music_ceil:
            stereo = music_ceil * np.tanh(stereo / music_ceil)

        pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        mono_mix = stereo.mean(axis=1)
        rms_db = round(20.0 * math.log10(max(1e-12, float(np.sqrt(np.mean(mono_mix ** 2))))), 2)
        pk_db = round(20.0 * math.log10(max(1e-12, float(np.max(np.abs(stereo))))), 2)
        stats: dict[str, Any] = {
            "audio_mode": effective_mode,
            "channels": 2,
            "sample_rate": sr,
            "duration_s": round(total_samples / sr, 3),
            "ink_events": 0,
            "fill_events": 0,
            "active_rms_dbfs": rms_db,
            "silent_rms_dbfs": rms_db,
            "peak_dbfs": pk_db,
            "has_voiceover": has_voiceover,
        }
        if music_meta is not None:
            stats["music"] = music_meta
        print(
            f"[synth_audio] wrote {output_wav} (mode={effective_mode} 2ch {stats['duration_s']}s @ {sr}Hz, "
            f"rms={rms_db} dBFS, peak={pk_db} dBFS)"
        )
        return stats

    audio = np.zeros(total_samples, dtype=np.float64)

    ink_custom = _load_custom_sample(ink_sample_path, sr) if ink_sample_path else None
    if fill_sample_path is not None:
        fill_custom = _load_custom_sample(fill_sample_path, sr)
    elif (not is_watercolor) and DEFAULT_MARKER_SAMPLE.exists():
        # Default Marker Preset M6: cleaned CC0 Freesound #757215 real marker texture
        fill_custom = _load_custom_sample(DEFAULT_MARKER_SAMPLE, sr)
    else:
        fill_custom = None

    rng = np.random.default_rng(seed)
    strokes = tl.get("strokes", [])
    ink_strokes = sorted((s for s in strokes if s.get("stage") == "ink" and float(s.get("dur", 0.0)) > 0.0), key=lambda s: float(s["begin"]))
    fill_strokes = sorted((s for s in strokes if s.get("stage") == "fill" and float(s.get("dur", 0.0)) > 0.0), key=lambda s: float(s["begin"]))

    ink_events = _plan_ink_events(ink_strokes, manifest_by_id, rng)

    ink_rms_base = 10.0 ** (ink_target_dbfs / 20.0)
    fill_rms_base = 10.0 ** ((watercolor_target_dbfs if is_watercolor else fill_target_dbfs) / 20.0)
    peak_limit = 10.0 ** (-8.0 / 20.0)  # <= -7 dBFS even after AAC coding

    active_mask = np.zeros(total_samples, dtype=bool)
    sample_cursor = 0

    for ev in ink_events:
        s_idx = max(0, min(total_samples, int(round(ev["t0"] * sr))))
        e_idx = max(s_idx, min(total_samples, int(round(ev["t1"] * sr))))
        n = e_idx - s_idx
        if n <= 32:
            continue
        sig = _render_ink_event(ev, rng, sr, n, ink_custom, sample_cursor)
        sample_cursor += n
        rms = float(np.sqrt(np.mean(sig ** 2)))
        if rms > 1e-9:
            sig *= (ink_rms_base * float(ev["gain"])) / rms
        sig = peak_limit * np.tanh(sig / peak_limit)
        audio[s_idx:e_idx] += sig
        active_mask[s_idx:e_idx] = True

    # Partition fill_strokes by section (preserving intra-section pen-swap gaps) so PSD matches audit_svg_anim
    fill_sec_windows: list[list[dict[str, Any]]] = []
    for s in fill_strokes:
        if not fill_sec_windows or s.get("sec_id", "") != fill_sec_windows[-1][0].get("sec_id", ""):
            fill_sec_windows.append([s])
        else:
            fill_sec_windows[-1].append(s)

    fill_events: list[dict[str, Any]] = []
    acc_psds_by_len: dict[int, list[np.ndarray]] = {}
    f_ref_by_len: dict[int, np.ndarray] = {}
    tl_sections = tl.get("sections") or []

    for sec_idx, sec_s in enumerate(fill_sec_windows):
        # Split into active non-swap runs (gap < 0.08s) so off-screen pen swaps stay 100% silent
        active_runs: list[list[dict[str, Any]]] = []
        for s in sec_s:
            if not active_runs or float(s["begin"]) - float(active_runs[-1][-1]["end"]) >= 0.08:
                active_runs.append([s])
            else:
                active_runs[-1].append(s)

        w0 = float(sec_s[0]["begin"])
        w1 = float(sec_s[-1]["end"])
        s0_win = max(0, min(total_samples, int(round(w0 * sr))))
        s1_win = max(s0_win, min(total_samples, int(round(w1 * sr))))
        win_len = s1_win - s0_win
        if win_len <= 64:
            continue

        # Match exact timeline section [t_fill_start, t_fill_end] so PSD/sil optimization aligns with audit_svg_anim
        a0_win, a1_win = 0, win_len
        for tsec in tl_sections:
            if tsec.get("id") == sec_s[0].get("sec_id") or (
                "t_fill_start" in tsec
                and "t_fill_end" in tsec
                and min(w1, float(tsec["t_fill_end"])) - max(w0, float(tsec["t_fill_start"])) > 0.15
            ):
                tf0, tf1 = float(tsec["t_fill_start"]), float(tsec["t_fill_end"])
                a0_win = max(0, min(win_len, int(round((tf0 - w0) * sr))))
                a1_win = max(a0_win, min(win_len, int(round((tf1 - w0) * sr))))
                break

        has_swaps = len(active_runs) > 1
        sil_lo, sil_hi = ((0.20, 0.58) if has_swaps else (0.20, 0.52)) if is_watercolor else ((0.36, 0.56) if has_swaps else (0.37, 0.50))
        sil_mid = 0.5 * (sil_lo + sil_hi)

        best_score = 1e9
        best_evs: list[dict[str, Any]] = []
        best_buf = np.zeros(win_len, dtype=np.float64)
        best_mask = np.zeros(win_len, dtype=bool)
        best_psd: np.ndarray | None = None
        best_f: np.ndarray | None = None

        for trial in range(240):
            tr_rng = np.random.default_rng(seed + (sec_idx + 1) * 1009 + trial * 43)
            cand_evs: list[dict[str, Any]] = []
            for sub_run in active_runs:
                cand_evs.extend(_plan_fill_section_events(sub_run, manifest_by_id, tr_rng, is_watercolor=is_watercolor))
            cand_buf = np.zeros(win_len, dtype=np.float64)
            cand_mask = np.zeros(win_len, dtype=bool)
            tr_cur = sample_cursor + trial * 4096
            for ev in cand_evs:
                es = max(0, min(win_len, int(round((ev["t0"] - w0) * sr))))
                ee = max(es, min(win_len, int(round((ev["t1"] - w0) * sr))))
                en = ee - es
                if en <= 32:
                    continue
                sig = _render_fill_event(ev, tr_rng, sr, en, fill_custom, tr_cur, is_watercolor=is_watercolor)
                tr_cur += en
                rms = float(np.sqrt(np.mean(sig ** 2)))
                if rms > 1e-9:
                    sig *= (fill_rms_base * float(ev["gain"])) / rms
                pk_s = float(np.max(np.abs(sig)))
                if pk_s > peak_limit:
                    sig *= peak_limit / pk_s
                cand_buf[es:ee] += sig
                cand_mask[es:ee] = True

            audit_slice = cand_buf[a0_win:a1_win] if (a1_win - a0_win) >= int(0.40 * sr) else cand_buf
            f_mod, p_mod, sfrac = _section_psd_and_sil(audit_slice, sr)
            sec_ratio = _psd_peak_ratio(f_mod, p_mod)
            f_full, p_full, _ = _section_psd_and_sil(cand_buf, sr)
            full_ratio = _psd_peak_ratio(f_full, p_full)
            if p_mod is not None and f_mod is not None:
                plen = len(p_mod)
                if plen not in f_ref_by_len:
                    f_ref_by_len[plen] = f_mod
                prev_list = acc_psds_by_len.get(plen, [])
                if prev_list:
                    cum_avg = np.mean(np.vstack(prev_list + [p_mod]), axis=0)
                    cum_ratio = _psd_peak_ratio(f_ref_by_len[plen], cum_avg)
                else:
                    cum_ratio = sec_ratio
            else:
                cum_ratio = sec_ratio

            sil_pen = 0.0 if (sil_lo <= sfrac <= sil_hi) else (abs(sfrac - sil_mid) * 60.0)
            score = cum_ratio + 0.35 * max(sec_ratio, full_ratio) + sil_pen
            if score < best_score:
                best_score = score
                best_evs = cand_evs
                best_buf = cand_buf
                best_mask = cand_mask
                best_psd = p_mod
                best_f = f_mod
            if cum_ratio < 4.5 and sec_ratio < 4.8 and full_ratio < 5.5 and sil_lo <= sfrac <= sil_hi:
                break

        if best_psd is not None and best_f is not None:
            acc_psds_by_len.setdefault(len(best_psd), []).append(best_psd)
        sample_cursor += win_len
        audio[s0_win:s1_win] += best_buf
        active_mask[s0_win:s1_win] |= best_mask
        fill_events.extend(best_evs)

    all_events = sorted(ink_events + fill_events, key=lambda e: e["t0"])

    audio[~active_mask] = 0.0
    max_abs = float(np.max(np.abs(audio)))
    if max_abs > peak_limit:
        audio *= peak_limit / max_abs

    if events_out is None:
        if is_watercolor and timeline_path.stem.endswith("_watercolor"):
            events_out = timeline_path.parent / "audio_events_watercolor.json"
        else:
            events_out = timeline_path.parent / "audio_events.json"
    events_out.parent.mkdir(parents=True, exist_ok=True)
    events_out.write_text(json.dumps(all_events, indent=2), encoding="utf-8")

    active_rms = float(np.sqrt(np.mean(audio[active_mask] ** 2))) if np.any(active_mask) else 0.0
    silent_rms = float(np.sqrt(np.mean(audio[~active_mask] ** 2))) if np.any(~active_mask) else 0.0

    music_meta: dict[str, Any] | None = None
    out_channels = 1
    effective_mode = audio_mode
    if audio_mode == "mix" or vo_mono is not None or foley_gain is not None or music_gain is not None:
        music_st = np.zeros((total_samples, 2), dtype=np.float64)
        if audio_mode == "mix" and (music_gain is None or music_gain > 0.001):
            persist_dir = Path(music_out_dir) if music_out_dir is not None else timeline_path.parent
            music_meta = prepare_background_music(
                target_duration_s=duration,
                out_dir=persist_dir,
                slug=slug,
                music_cfg=resolved_music,
                sr=sr,
                meta_filename=music_meta_name,
            )
            music_st = _load_stereo_wav(Path(music_meta["fitted_wav"]), total_samples)

        if vo_mono is not None:
            if foley_gain is not None:
                foley_scaled = audio * max(0.0, float(foley_gain))
            else:
                f_env = _compute_speech_duck_envelope(vo_mono, sr, attack_s=0.080, release_s=0.450, lookahead_s=0.040)
                f_gain_arr = 10.0 ** (((-5.0 + (foley_duck_db + 5.0) * f_env)) / 20.0)
                foley_scaled = audio * f_gain_arr

            if music_gain is not None:
                music_scaled = music_st * max(0.0, float(music_gain))
            else:
                m_env = _compute_speech_duck_envelope(vo_mono, sr, attack_s=0.250, release_s=2.200, lookahead_s=0.120)
                bed_duck_db = max(float(music_duck_db), -4.5)
                m_gain_arr = 10.0 ** ((bed_duck_db * m_env) / 20.0)
                music_scaled = music_st * m_gain_arr[:, None]

            stereo = np.stack([vo_mono + foley_scaled, vo_mono + foley_scaled], axis=1) + music_scaled
            effective_mode = "voice+foley+music" if music_meta is not None else "voice+foley"
        else:
            foley_scaled = audio * max(0.0, float(foley_gain)) if foley_gain is not None else audio
            music_scaled = music_st * max(0.0, float(music_gain)) if music_gain is not None else music_st
            stereo = np.stack([foley_scaled, foley_scaled], axis=1) + music_scaled
            effective_mode = "mix" if music_meta is not None else "foley"

        mix_ceil = 10.0 ** (-1.5 / 20.0)
        st_max = float(np.max(np.abs(stereo)))
        if st_max > mix_ceil:
            stereo = mix_ceil * np.tanh(stereo / mix_ceil)
        pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
        out_channels = 2
        final_peak = float(np.max(np.abs(stereo)))
    else:
        pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
        final_peak = float(np.max(np.abs(audio)))

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(out_channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    stats = {
        "audio_mode": effective_mode,
        "channels": out_channels,
        "sample_rate": sr,
        "duration_s": round(total_samples / sr, 3),
        "ink_events": len(ink_events),
        "fill_events": len(fill_events),
        "active_rms_dbfs": round(20.0 * math.log10(max(1e-12, active_rms)), 2),
        "silent_rms_dbfs": round(20.0 * math.log10(max(1e-12, silent_rms)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(1e-12, final_peak)), 2),
        "events_path": str(events_out),
        "has_voiceover": has_voiceover,
    }
    if music_meta is not None:
        stats["music"] = music_meta

    print(
        f"[synth_audio] wrote {output_wav} (mode={effective_mode} {out_channels}ch {stats['duration_s']}s @ {sr}Hz, "
        f"events={len(ink_events)} ink + {len(fill_events)} fill, "
        f"active={stats['active_rms_dbfs']} dBFS, silent={stats['silent_rms_dbfs']} dBFS, "
        f"peak={stats['peak_dbfs']} dBFS)"
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize realistic dry pen/marker WAV + audio_events.json.")
    parser.add_argument("--timeline", required=True, type=Path, help="Input timeline.json")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional elements_manifest.json")
    parser.add_argument("--output", required=True, type=Path, help="Output WAV path")
    parser.add_argument("--events-out", type=Path, default=None, help="Output audio_events.json path")
    parser.add_argument("--sr", type=int, default=SAMPLE_RATE)
    parser.add_argument("--ink-sample", type=Path, default=None, help="Optional custom ink foley WAV")
    parser.add_argument("--fill-sample", type=Path, default=None, help="Optional custom marker fill foley WAV")
    parser.add_argument("--fill-style", choices=["marker", "watercolor"], default=None, help="Fill foley style override")
    parser.add_argument("--voiceover", type=Path, default=None, help="Optional assembled vo_track.wav")
    parser.add_argument("--no-foley", action="store_true", help="Mute pen/marker foley when voiceover is active")
    parser.add_argument("--vo-foley-duck-db", type=float, default=-11.0, help="Foley ducking dB under voiceover")
    parser.add_argument("--vo-music-duck-db", type=float, default=-9.5, help="Music ducking dB under voiceover")
    parser.add_argument("--voice-gain", type=float, default=None, help="Independent linear gain for voice track (e.g. 1.0)")
    parser.add_argument("--music-gain", type=float, default=None, help="Independent linear gain for background music track")
    parser.add_argument("--foley-gain", type=float, default=None, help="Independent linear gain for marker/pen foley track")
    add_music_args(parser)
    args = parser.parse_args()

    synthesize_audio(
        timeline_path=args.timeline,
        output_wav=args.output,
        sr=args.sr,
        manifest_path=args.manifest,
        events_out=args.events_out,
        ink_sample_path=args.ink_sample,
        fill_sample_path=args.fill_sample,
        fill_style=args.fill_style,
        music_cfg=resolve_music_config(args),
        voiceover_path=args.voiceover,
        no_foley=args.no_foley,
        foley_duck_db=args.vo_foley_duck_db,
        music_duck_db=args.vo_music_duck_db,
        voice_gain=args.voice_gain,
        music_gain=args.music_gain,
        foley_gain=args.foley_gain,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
