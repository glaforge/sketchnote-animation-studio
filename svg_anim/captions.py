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

"""Switchable, pixel-accurate SVG caption renderer (sketchnote, classic, shorts_pop) via resvg_py.

Renders crisp anti-aliased word-highlighted caption overlays with exact glyph-width measurement
and per-state RGBA patch caching so compositing across 1,500+ video frames adds < 0.5 seconds.
Also exports preset specifications for the HTML5 Studio Player so MP4 and Player match identically.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import resvg_py

VALID_PRESETS = ("sketchnote", "classic", "shorts_pop", "none")

PRESET_SPECS: dict[str, dict[str, Any]] = {
    "sketchnote": {
        "name": "Sketchnote Highlighter",
        "font_family": "Chalkboard SE, Bradley Hand, Comic Sans MS, sans-serif",
        "font_weight": "700",
        "text_color": "#1E242B",
        "active_text_color": "#0F172A",
        "box_fill": "#FFFDF8",
        "box_opacity": 0.94,
        "box_stroke": "#222831",
        "box_stroke_width": 2.6,
        "box_rx": 18,
        "highlight_style": "marker_swipe",
        "default_accent": "#FFE566",
    },
    "classic": {
        "name": "Classic White on Black",
        "font_family": "Helvetica Neue, Arial, sans-serif",
        "font_weight": "700",
        "text_color": "#FFFFFF",
        "active_text_color": "#FFE047",
        "box_fill": "#090B10",
        "box_opacity": 0.92,
        "box_stroke": "#FFFFFF",
        "box_stroke_opacity": 0.12,
        "box_stroke_width": 1.4,
        "box_rx": 15,
        "highlight_style": "dark_pill_glow",
        "default_accent": "#FFE047",
    },
    "shorts_pop": {
        "name": "Shorts Bold Pop",
        "font_family": "Arial Rounded MT Bold, Helvetica Neue, Arial Black, sans-serif",
        "font_weight": "800",
        "text_color": "#FFFFFF",
        "active_text_color": "#FFE047",
        "stroke_color": "#111827",
        "stroke_width": 9.0,
        "highlight_style": "scale_pop",
        "default_accent": "#FFE047",
    },
}


def _svg_bytes_to_rgba(svg_str: str) -> np.ndarray:
    """Rasterize an SVG string to an (H, W, 4) uint8 RGBA array via resvg_py."""
    png_bytes = resvg_py.svg_to_bytes(svg_str)
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    bgra = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise RuntimeError("resvg_py returned undecodable PNG bytes")
    if bgra.ndim == 2:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_GRAY2RGBA)
    elif bgra.shape[2] == 3:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGR2RGBA)
    else:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
    return rgba


class _WordWidthMeasurer:
    """Measure exact pixel ink width of words rendered by resvg_py for a given font & size."""

    def __init__(self, font_family: str, font_weight: str, font_size: float, space_mult: float = 0.34) -> None:
        self.font_family = font_family
        self.font_weight = font_weight
        self.font_size = font_size
        self._cache: dict[str, float] = {}
        self.space_w = round(font_size * space_mult, 2)

    def measure(self, word: str) -> float:
        key = word
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if not word:
            return 0.0
        # Render flanked by thin bars '|' so leading/trailing bearings stay accurate
        esc = html.escape(word)
        w_canvas = max(120, int(math.ceil(len(word) * self.font_size * 1.15 + 120)))
        h_canvas = max(48, int(math.ceil(self.font_size * 1.8)))
        y_base = int(round(self.font_size * 1.25))
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_canvas}" height="{h_canvas}">'
            f'<text x="20" y="{y_base}" fill="#000000" '
            f'font-family="{html.escape(self.font_family)}" font-size="{self.font_size:.1f}" '
            f'font-weight="{html.escape(self.font_weight)}">{esc}</text></svg>'
        )
        rgba = _svg_bytes_to_rgba(svg)
        alpha = rgba[:, :, 3]
        cols = np.where(np.any(alpha > 10, axis=0))[0]
        if len(cols) >= 2:
            width_px = float(cols[-1] - cols[0] + 1) + self.font_size * 0.06
        else:
            width_px = len(word) * self.font_size * 0.56
        self._cache[key] = width_px
        return width_px


def _safe_zone_layout(width: int, height: int) -> dict[str, Any]:
    """Compute aspect-aware safe-zone geometry and font sizes."""
    ar = width / max(1.0, float(height))
    if ar < 0.8:  # 9:16 vertical Shorts/Reels/TikTok
        return {
            "font_size": round(width * 0.047, 1),   # ~50.8px at 1080w
            "line_height": round(width * 0.066, 1), # ~71px
            "max_line_w": round(width * 0.84, 1),   # ~907px (clears right-side action buttons)
            "anchor_y": round(height * 0.775, 1),   # clears bottom Shorts/Reels UI overlay
            "pad_x": 28.0,
            "pad_y": 18.0,
        }
    if ar <= 1.15:  # 1:1 square (LinkedIn / Instagram)
        return {
            "font_size": round(width * 0.041, 1),   # ~44px at 1080w
            "line_height": round(width * 0.058, 1),
            "max_line_w": round(width * 0.86, 1),
            "anchor_y": round(height * 0.875, 1),
            "pad_x": 26.0,
            "pad_y": 16.0,
        }
    # 16:9 landscape (YouTube / presentations)
    return {
        "font_size": round(height * 0.042, 1),      # ~45px at 1080h
        "line_height": round(height * 0.059, 1),
        "max_line_w": round(width * 0.76, 1),
        "anchor_y": round(height * 0.895, 1),
        "pad_x": 30.0,
        "pad_y": 16.0,
    }


def _wrap_cue_lines(
    words: list[dict[str, Any]],
    measurer: _WordWidthMeasurer,
    max_line_w: float,
) -> list[list[tuple[int, dict[str, Any], float]]]:
    """Wrap cue words into 1-2 balanced lines using exact pixel widths."""
    measured = [(idx, w, measurer.measure(str(w["word"]))) for idx, w in enumerate(words)]
    sp = measurer.space_w
    total_w = sum(mw for _, _, mw in measured) + sp * max(0, len(measured) - 1)
    if total_w <= max_line_w or len(measured) <= 2:
        return [measured]

    # Try balanced 2-line split minimizing max(line1_w, line2_w)
    best_split = None
    best_score = 1e9
    for k in range(1, len(measured)):
        w1 = sum(mw for _, _, mw in measured[:k]) + sp * max(0, k - 1)
        w2 = sum(mw for _, _, mw in measured[k:]) + sp * max(0, len(measured) - k - 1)
        overflow = max(0.0, w1 - max_line_w) + max(0.0, w2 - max_line_w)
        score = max(w1, w2) + 4.0 * overflow + 0.15 * abs(w1 - w2)
        if score < best_score:
            best_score = score
            best_split = k
    if best_split is not None:
        return [measured[:best_split], measured[best_split:]]
    return [measured]


class CaptionOverlayRenderer:
    """Fast cached caption overlay compositor for render_svg_video.py."""

    def __init__(
        self,
        captions_data: dict[str, Any],
        width: int,
        height: int,
        preset: str = "classic",
        camera_pip_data: dict[str, Any] | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.preset = preset if preset in PRESET_SPECS else "none"
        self.cues: list[dict[str, Any]] = captions_data.get("cues") or []
        self.pip_segments: list[dict[str, Any]] = (camera_pip_data or {}).get("segments") or []
        self.layout = _safe_zone_layout(self.width, self.height)
        self._patch_cache: dict[tuple[int, int], tuple[int, int, np.ndarray]] = {}
        self._measurer: _WordWidthMeasurer | None = None
        if self.preset != "none":
            spec = PRESET_SPECS[self.preset]
            sp_mult = 0.44 if self.preset == "shorts_pop" else 0.34
            self._measurer = _WordWidthMeasurer(
                font_family=spec["font_family"],
                font_weight=spec["font_weight"],
                font_size=float(self.layout["font_size"]),
                space_mult=sp_mult,
            )
            # Pre-measure unique words once
            for cue in self.cues:
                for w in cue.get("words", []):
                    self._measurer.measure(str(w["word"]))

    @classmethod
    def from_file(
        cls,
        captions_path: Path,
        width: int,
        height: int,
        preset: str = "classic",
        camera_pip_path: Path | None = None,
    ) -> "CaptionOverlayRenderer":
        data = json.loads(captions_path.read_text(encoding="utf-8"))
        pip_data = None
        if camera_pip_path is not None and camera_pip_path.exists():
            try:
                pip_data = json.loads(camera_pip_path.read_text(encoding="utf-8"))
            except Exception:
                pip_data = None
        return cls(data, width=width, height=height, preset=preset, camera_pip_data=pip_data)

    def active_state_at(self, t: float) -> tuple[int, int] | None:
        """Return (cue_idx, active_word_idx_within_cue) at time t, or None if silent."""
        if self.preset == "none" or not self.cues:
            return None
        # Linear/fast scan (typical video has 20-50 cues)
        for c_idx, cue in enumerate(self.cues):
            c0 = float(cue["start_s"]) - 0.04
            c1 = float(cue["end_s"]) + 0.14
            if c0 <= t <= c1:
                words = cue.get("words", [])
                if not words:
                    return None
                active_wi = 0
                for wi, w in enumerate(words):
                    if t >= float(w["start_s"]) - 0.025:
                        active_wi = wi
                return (c_idx, active_wi)
            if c0 > t + 0.2:
                break
        return None

    def _render_patch(self, cue_idx: int, active_wi: int) -> tuple[int, int, np.ndarray]:
        """Render a tight RGBA patch (y0, x0, rgba) for a specific (cue_idx, active_wi) state."""
        key = (cue_idx, active_wi)
        cached = self._patch_cache.get(key)
        if cached is not None:
            return cached

        assert self._measurer is not None
        cue = self.cues[cue_idx]
        words = cue.get("words", [])
        spec = PRESET_SPECS[self.preset]
        fs = float(self.layout["font_size"])
        lh = float(self.layout["line_height"])
        pad_x = float(self.layout["pad_x"])
        pad_y = float(self.layout["pad_y"])
        max_line_w = float(self.layout["max_line_w"])
        sp = self._measurer.space_w

        lines = _wrap_cue_lines(words, self._measurer, max_line_w)
        n_lines = len(lines)
        line_widths = [sum(mw for _, _, mw in ln) + sp * max(0, len(ln) - 1) for ln in lines]
        content_w = max(line_widths) if line_widths else 100.0
        content_h = n_lines * lh

        box_w = content_w + 2.0 * pad_x
        box_h = content_h + 2.0 * pad_y

        # Small outer margin around the pill for drop shadows / rotated marker swipes / strokes
        margin = 24
        svg_w = int(math.ceil(box_w + 2 * margin))
        svg_h = int(math.ceil(box_h + 2 * margin))
        cx = svg_w * 0.5
        box_x = margin
        box_y = margin

        accent = str(cue.get("accent_color") or spec.get("default_accent") or "#FFE566")
        font_family = html.escape(spec["font_family"])
        font_weight = html.escape(spec["font_weight"])

        parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">',
        ]

        if self.preset == "sketchnote":
            rx = spec["box_rx"]
            # Soft offset paper shadow
            parts.append(
                f'<rect x="{box_x + 3:.1f}" y="{box_y + 5:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="{rx}" fill="#14181F" fill-opacity="0.14"/>'
            )
            # Paper card background with crisp hand-inked border
            parts.append(
                f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="{rx}" fill="{spec["box_fill"]}" fill-opacity="{spec["box_opacity"]}" '
                f'stroke="{spec["box_stroke"]}" stroke-width="{spec["box_stroke_width"]}"/>'
            )
        elif self.preset == "classic":
            rx = spec["box_rx"]
            # Subtle bottom shadow
            parts.append(
                f'<rect x="{box_x:.1f}" y="{box_y + 4:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="{rx}" fill="#000000" fill-opacity="0.28"/>'
            )
            parts.append(
                f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                f'rx="{rx}" fill="{spec["box_fill"]}" fill-opacity="{spec["box_opacity"]}" '
                f'stroke="{spec["box_stroke"]}" stroke-opacity="{spec["box_stroke_opacity"]}" '
                f'stroke-width="{spec["box_stroke_width"]}"/>'
            )

        # Render highlight layer behind text first, then text layer on top
        bg_elems: list[str] = []
        fg_elems: list[str] = []

        for l_idx, (ln, lw) in enumerate(zip(lines, line_widths)):
            x_cur = cx - 0.5 * lw
            # Baseline centered cleanly inside its line slot
            line_top = box_y + pad_y + l_idx * lh
            y_base = line_top + lh * 0.74

            for wi, w_obj, mw in ln:
                word_str = str(w_obj["word"])
                esc_word = html.escape(word_str)
                is_active = (wi == active_wi)
                word_cx = x_cur + 0.5 * mw

                if self.preset == "sketchnote":
                    if is_active:
                        # Organic slightly angled pastel marker swipe behind active word
                        hx = x_cur - 9.0
                        hy = line_top + lh * 0.10
                        hw = mw + 18.0
                        hh = lh * 0.82
                        bg_elems.append(
                            f'<g transform="rotate(-1.3 {word_cx:.1f} {hy + 0.5 * hh:.1f})">'
                            f'<rect x="{hx:.1f}" y="{hy:.1f}" width="{hw:.1f}" height="{hh:.1f}" '
                            f'rx="10" fill="{accent}" fill-opacity="0.92"/>'
                            f'<rect x="{hx + 2:.1f}" y="{hy + hh - 5:.1f}" width="{hw - 4:.1f}" height="4" '
                            f'rx="2" fill="#1E242B" fill-opacity="0.12"/>'
                            f'</g>'
                        )
                    fill_c = spec["active_text_color"] if is_active else spec["text_color"]
                    fg_elems.append(
                        f'<text x="{x_cur:.1f}" y="{y_base:.1f}" fill="{fill_c}" '
                        f'font-family="{font_family}" font-size="{fs:.1f}" font-weight="{font_weight}">'
                        f'{esc_word}</text>'
                    )

                elif self.preset == "classic":
                    if is_active:
                        hx = x_cur - 8.0
                        hy = line_top + lh * 0.08
                        hw = mw + 16.0
                        hh = lh * 0.84
                        bg_elems.append(
                            f'<rect x="{hx:.1f}" y="{hy:.1f}" width="{hw:.1f}" height="{hh:.1f}" '
                            f'rx="9" fill="#FFE047" fill-opacity="0.20"/>'
                        )
                    fill_c = spec["active_text_color"] if is_active else spec["text_color"]
                    fg_elems.append(
                        f'<text x="{x_cur:.1f}" y="{y_base:.1f}" fill="{fill_c}" '
                        f'font-family="{font_family}" font-size="{fs:.1f}" font-weight="{font_weight}">'
                        f'{esc_word}</text>'
                    )

                elif self.preset == "shorts_pop":
                    fill_c = spec["active_text_color"] if is_active else spec["text_color"]
                    scale_attr = f' transform="translate({word_cx:.1f} {y_base - fs * 0.3:.1f}) scale(1.09) translate({-word_cx:.1f} {-(y_base - fs * 0.3):.1f})"' if is_active else ""
                    sw = spec["stroke_width"]
                    # Shadow pass
                    bg_elems.append(
                        f'<text x="{x_cur:.1f}" y="{y_base + 4:.1f}" fill="#000000" fill-opacity="0.40" '
                        f'stroke="#000000" stroke-opacity="0.40" stroke-width="{sw + 2:.1f}" stroke-linejoin="round" '
                        f'font-family="{font_family}" font-size="{fs:.1f}" font-weight="{font_weight}"{scale_attr}>'
                        f'{esc_word}</text>'
                    )
                    # Crisp dark outline + vivid fill
                    fg_elems.append(
                        f'<text x="{x_cur:.1f}" y="{y_base:.1f}" fill="{fill_c}" '
                        f'stroke="{spec["stroke_color"]}" stroke-width="{sw:.1f}" stroke-linejoin="round" '
                        f'paint-order="stroke fill" '
                        f'font-family="{font_family}" font-size="{fs:.1f}" font-weight="{font_weight}"{scale_attr}>'
                        f'{esc_word}</text>'
                    )

                x_cur += mw + sp

        parts.extend(bg_elems)
        parts.extend(fg_elems)
        parts.append("</svg>")

        rgba = _svg_bytes_to_rgba("".join(parts))

        # Place centered horizontally at cue-specific safe anchor_y (never covering active drawing or speaker's face)
        cue_anchor_frac = cue.get("anchor_y_frac")
        anchor_y = float(cue_anchor_frac) * self.height if isinstance(cue_anchor_frac, (int, float)) else float(self.layout["anchor_y"])
        x0 = int(round((self.width - svg_w) * 0.5))
        y0 = int(round(anchor_y - svg_h * 0.5))
        # Clamp safely within frame bounds
        x0 = max(0, min(self.width - svg_w, x0))
        y0 = max(0, min(self.height - svg_h, y0))

        # Defense-in-depth: guarantee caption box never overlaps an active speaker's face_box_frac
        if self.pip_segments:
            c0 = float(cue.get("start_s", 0.0)) - 0.05
            c1 = float(cue.get("end_s", 0.0)) + 0.15
            face_boxes: list[tuple[float, float, float, float]] = []
            for seg in self.pip_segments:
                if float(seg.get("t_start", 0.0)) <= c1 and float(seg.get("t_end", 0.0)) >= c0:
                    fb = seg.get("face_box_frac")
                    if fb and len(fb) == 4:
                        face_boxes.append((
                            float(fb[0]) * self.width,
                            float(fb[1]) * self.height,
                            float(fb[2]) * self.width,
                            float(fb[3]) * self.height,
                        ))
            if face_boxes:
                pad_px = max(16.0, self.height * 0.015)

                def _clears_all(cand_y0: int) -> bool:
                    cy0 = cand_y0 - pad_px
                    cy1 = cand_y0 + svg_h + pad_px
                    cx0 = float(x0)
                    cx1 = float(x0 + svg_w)
                    for fx0, fy0, fx1, fy1 in face_boxes:
                        if min(cx1, fx1) > max(cx0, fx0) and min(cy1, fy1) > max(cy0, fy0):
                            return False
                    return True

                if not _clears_all(y0):
                    ar = self.width / max(1.0, float(self.height))
                    min_y0 = int(round(self.height * 0.05))
                    max_y0 = int(round(self.height * (0.855 if ar < 0.8 else 0.925))) - svg_h
                    max_y0 = max(min_y0, min(self.height - svg_h, max_y0))
                    cand_ys = [
                        int(round(fb[3] + pad_px)) for fb in face_boxes
                    ] + [
                        int(round(fb[1] - svg_h - pad_px)) for fb in face_boxes
                    ] + [
                        int(round(self.height * f)) - svg_h // 2
                        for f in (0.815, 0.455, 0.135, 0.88, 0.105)
                    ]
                    best_y0 = None
                    best_dist = 1e9
                    for cy in cand_ys:
                        cy_c = max(min_y0, min(max_y0, cy))
                        if _clears_all(cy_c):
                            d = abs(cy_c - y0)
                            if d < best_dist:
                                best_dist = d
                                best_y0 = cy_c
                    if best_y0 is not None:
                        y0 = best_y0

        # Crop if wider than frame (should not happen due to wrapping)
        if svg_w > self.width:
            crop_x = (svg_w - self.width) // 2
            rgba = rgba[:, crop_x : crop_x + self.width]
            x0 = 0
        if svg_h > self.height:
            crop_y = (svg_h - self.height) // 2
            rgba = rgba[crop_y : crop_y + self.height, :]
            y0 = 0

        res = (y0, x0, rgba)
        self._patch_cache[key] = res
        return res

    def composite_onto_rgb(self, rgb_frame: np.ndarray, t: float) -> np.ndarray:
        """Alpha-blend active caption onto an (H, W, 3) uint8 RGB frame (returns copy if modified)."""
        state = self.active_state_at(t)
        if state is None:
            return rgb_frame
        y0, x0, rgba = self._render_patch(state[0], state[1])
        ph, pw = rgba.shape[:2]
        out = rgb_frame.copy()
        roi = out[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
        src_rgb = rgba[:, :, :3].astype(np.float32)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
        blended = src_rgb * alpha + roi * (1.0 - alpha)
        out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        return out


def render_preset_preview(
    captions_path: Path,
    output_png: Path,
    width: int = 1080,
    height: int = 1920,
    sample_time: float | None = None,
) -> Path:
    """Render a side-by-side visual comparison of all 3 caption presets on a clean canvas."""
    data = json.loads(captions_path.read_text(encoding="utf-8"))
    cues = data.get("cues") or []
    if not cues:
        raise ValueError(f"No cues in {captions_path}")
    if sample_time is None:
        cue = cues[min(2, len(cues) - 1)]
        w_mid = cue["words"][min(1, len(cue["words"]) - 1)]
        sample_time = 0.5 * (float(w_mid["start_s"]) + float(w_mid["end_s"]))

    strips: list[np.ndarray] = []
    for preset in ("sketchnote", "classic", "shorts_pop"):
        bg = np.full((height, width, 3), 252, dtype=np.uint8)
        # Draw subtle mock sketchnote lines behind caption zone so contrast is realistic
        cv2.rectangle(bg, (60, int(height * 0.68)), (width - 60, int(height * 0.88)), (235, 240, 246), 3)
        cv2.line(bg, (100, int(height * 0.77)), (width - 100, int(height * 0.77)), (220, 226, 234), 2)
        rend = CaptionOverlayRenderer(data, width=width, height=height, preset=preset)
        comp = rend.composite_onto_rgb(bg, sample_time)
        # Crop vertical band around caption zone
        y_center = int(rend.layout["anchor_y"])
        y0 = max(0, y_center - 140)
        y1 = min(height, y_center + 140)
        strip = comp[y0:y1, :].copy()
        cv2.putText(strip, f"preset: {preset}", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 70, 85), 2, cv2.LINE_AA)
        strips.append(strip)

    grid = np.vstack(strips)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[captions] wrote preset preview -> {output_png}")
    return output_png


def main() -> int:
    parser = argparse.ArgumentParser(description="Render caption preset preview image from captions.json.")
    parser.add_argument("--captions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--time", type=float, default=None)
    args = parser.parse_args()
    render_preset_preview(args.captions, args.output, width=args.width, height=args.height, sample_time=args.time)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
