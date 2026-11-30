#!/usr/bin/env python3
"""Build a self-contained dark-mode HTML5 Studio Player driven by timeline.json."""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from animate_svg import apply_background_overrides  # noqa: E402
from hand_rig import DEFAULT_INK_HEX, build_hand_rig_element  # noqa: E402
from watercolor import (  # noqa: E402
    DEFAULT_WC_BLEED,
    DEFAULT_WC_BRUSH,
    DEFAULT_WC_GAPS,
    DEFAULT_WC_SEED,
    DEFAULT_WC_WASH,
    WC_CANVAS_SCALE,
    WC_FILTER_ID,
    WC_WET_EDGE_ID,
    add_fill_style_args,
    apply_fill_style_to_svg,
    mask_bleed_pad_px,
    resolve_fill_config,
)

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def prepare_player_svg(
    svg_path: Path,
    timeline: dict[str, Any],
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    orig_paper_hex: str | None = None,
    fill_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Load structured/animated SVG, apply bg & fill-style overrides, strip SMIL <animate>, and prep strokes."""
    canvas_meta = timeline.get("canvas") or {}
    canvas_w = int(canvas_meta.get("width", 1920))
    canvas_h = int(canvas_meta.get("height", 1080))
    out_meta = timeline.get("output") or canvas_meta
    overview_box = out_meta.get("viewBox") or [0.0, 0.0, float(canvas_w), float(canvas_h)]
    bg_box = out_meta.get("bg_box") or [0.0, 0.0, float(canvas_w), float(canvas_h)]

    tree = ET.parse(svg_path)
    root = tree.getroot()
    root.set("id", "sketchnote-svg")
    root.set("viewBox", " ".join(f"{float(v):g}" for v in overview_box))
    root.set("width", "100%")
    root.set("height", "100%")
    root.set("preserveAspectRatio", "xMidYMid meet")

    for parent in root.iter():
        to_remove = [c for c in list(parent) if _local_tag(c.tag) in ("animate", "animateTransform", "set")]
        for c in to_remove:
            parent.remove(c)
    for child in list(root):
        if child.get("id") == "hand_rig":
            root.remove(child)

    bg_meta = apply_background_overrides(
        root,
        bg_color=bg_color,
        bg_image=bg_image,
        bg_multiply=bg_multiply,
        orig_paper_hex=orig_paper_hex,
        bg_box=bg_box,
    )

    resolved_fill = resolve_fill_config(None, fill_cfg if fill_cfg is not None else timeline.get("fill_style"))
    apply_fill_style_to_svg(root, resolved_fill, always_embed_filters=True, canvas_size=(canvas_w, canvas_h))

    stroke_len_by_id = {s["id"]: s["len"] for s in timeline.get("strokes", [])}
    for elem in root.iter():
        if _local_tag(elem.tag) == "path":
            pid = elem.get("id", "")
            if pid in stroke_len_by_id:
                dash = f"{stroke_len_by_id[pid]:.2f}"
                elem.set("stroke-dasharray", dash)
                elem.set("stroke-dashoffset", dash)

    if timeline.get("hand_track"):
        fill_tool = "brush" if resolved_fill["style"] == "watercolor" else "marker"
        root.append(
            build_hand_rig_element(
                pen_color=DEFAULT_INK_HEX,
                template_mode=False,
                fill_tool=fill_tool,
                include_both_fill_tools=True,
            )
        )

    return ET.tostring(root, encoding="unicode"), bg_meta, resolved_fill


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
  <title>__PAGE_TITLE__</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #131823;
      --panel-2: #1a2130;
      --border: #263044;
      --text: #e6ecf5;
      --muted: #8c9bb3;
      --accent: #58a6ff;
      --accent-2: #3fb950;
      --warn: #d29922;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      min-block-size: 100vh;
      min-block-size: 100dvh;
      inline-size: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      overflow-wrap: break-word;
    }
    .app {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto auto minmax(0, 1fr) auto;
      min-block-size: 100vh;
      block-size: 100dvh;
      inline-size: 100%;
      padding-top: env(safe-area-inset-top, 0px);
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      min-inline-size: 0;
      gap: 10px 14px;
      padding-block: 9px;
      padding-inline: max(14px, env(safe-area-inset-left, 0px)) max(14px, env(safe-area-inset-right, 0px));
      background: var(--panel);
      border-bottom: 1px solid var(--border);
    }
    .subbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      min-inline-size: 0;
      gap: 8px 12px;
      padding-block: 6px;
      padding-inline: max(14px, env(safe-area-inset-left, 0px)) max(14px, env(safe-area-inset-right, 0px));
      background: #0f141e;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
      font-size: 12px;
    }
    .subbar-group {
      display: flex;
      align-items: center;
      min-inline-size: 0;
      gap: 6px;
      flex-wrap: wrap;
      flex-wrap: balance;
    }
    .subbar-label {
      color: var(--muted);
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-right: 2px;
    }
    .brand {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px 12px;
      min-inline-size: 0;
      flex: 1 1 240px;
    }
    .brand h1 {
      margin: 0;
      font-size: 15px;
      font-weight: 600;
      letter-spacing: 0.01em;
      text-wrap: balance;
    }
    .badge {
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 999px;
      background: rgba(88, 166, 255, 0.14);
      color: var(--accent);
      border: 1px solid rgba(88, 166, 255, 0.35);
      white-space: nowrap;
    }
    .toggles {
      display: flex;
      align-items: center;
      min-inline-size: 0;
      gap: 8px;
      flex-wrap: wrap;
      flex-wrap: balance;
    }
    button.btn, label.btn {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 8px;
      padding: 5px 10px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.15s, border-color 0.15s, color 0.15s;
    }
    button.btn:hover, label.btn:hover { border-color: var(--accent); }
    button.btn.active {
      background: rgba(88, 166, 255, 0.18);
      border-color: var(--accent);
      color: #fff;
    }
    button.btn.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #08101c;
      font-weight: 600;
    }
    button.btn.primary:hover { filter: brightness(1.08); }
    .bg-chip {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--muted);
      border-radius: 999px;
      padding: 3px 9px;
      font-size: 11px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .bg-chip:hover { color: var(--text); border-color: var(--accent); }
    .bg-chip.active {
      border-color: var(--accent);
      background: rgba(88, 166, 255, 0.16);
      color: #fff;
      font-weight: 600;
    }
    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      border: 1px solid rgba(255,255,255,0.35);
      display: inline-block;
    }
    input[type="color"] {
      width: 26px;
      height: 24px;
      padding: 0;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: transparent;
      cursor: pointer;
    }
    input[type="range"].vol-slider {
      width: 78px;
      accent-color: var(--accent);
      cursor: pointer;
    }

    .stage-wrap {
      position: relative;
      display: grid;
      place-items: center;
      padding: 12px 16px;
      min-block-size: 0;
      min-inline-size: 0;
      container-type: size;
      background: radial-gradient(circle at center, #141a26 0%, #090c11 100%);
    }
    .canvas-frame {
      position: relative;
      aspect-ratio: __OUT_W__ / __OUT_H__;
      inline-size: min(100cqi, calc(100cqb * __OUT_W__ / __OUT_H__));
      block-size: auto;
      max-inline-size: 100%;
      max-block-size: 100%;
      border-radius: 10px;
      overflow: clip;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(255,255,255,0.08);
      background: #ffffff;
    }
    .canvas-frame svg {
      display: block;
      width: 100%;
      height: 100%;
    }
    .hud {
      position: absolute;
      left: 16px;
      top: 16px;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 7px 12px;
      border-radius: 10px;
      background: rgba(11, 14, 20, 0.80);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      font-size: 12px;
      pointer-events: none;
      max-width: calc(100% - 32px);
    }
    .hud-sec { font-weight: 600; color: #fff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .hud-phase {
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(63, 185, 80, 0.18);
      color: #7ee787;
      border: 1px solid rgba(63, 185, 80, 0.35);
      white-space: nowrap;
    }
    .hud-phase.ink {
      background: rgba(88, 166, 255, 0.18);
      color: #79c0ff;
      border-color: rgba(88, 166, 255, 0.35);
    }
    .hud-phase.move {
      background: rgba(210, 153, 34, 0.18);
      color: #e3b341;
      border-color: rgba(210, 153, 34, 0.35);
    }
    .hud-pen {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      color: #d7e0ed;
      border: 1px solid rgba(255, 255, 255, 0.14);
      white-space: nowrap;
    }
    .pen-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      border: 1px solid rgba(255, 255, 255, 0.55);
      display: inline-block;
      background: #1a1d24;
    }

    .controls {
      background: var(--panel);
      border-top: 1px solid var(--border);
      min-inline-size: 0;
      padding: 10px max(14px, env(safe-area-inset-right, 0px)) max(12px, env(safe-area-inset-bottom, 0px)) max(14px, env(safe-area-inset-left, 0px));
      display: flex;
      flex-direction: column;
      gap: 9px;
    }
    .timeline-row {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      min-inline-size: 0;
      gap: 10px 12px;
    }
    .timecode {
      font-variant-numeric: tabular-nums;
      font-size: 12px;
      color: var(--muted);
      min-width: 104px;
      text-align: right;
    }
    .scrubber {
      position: relative;
      flex: 1 1 160px;
      min-inline-size: 140px;
      height: 24px;
      display: flex;
      align-items: center;
      cursor: pointer;
      user-select: none;
      touch-action: none;
    }
    .track {
      position: relative;
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: #232c3f;
      overflow: visible;
    }
    .track-fill {
      position: absolute;
      left: 0;
      top: 0;
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, #388bfd, #58a6ff);
    }
    .track-thumb {
      position: absolute;
      top: 50%;
      left: 0%;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: #fff;
      border: 2px solid var(--accent);
      transform: translate(-50%, -50%);
      box-shadow: 0 1px 6px rgba(0,0,0,0.6);
      pointer-events: none;
    }
    .chapter-mark {
      position: absolute;
      top: -4px;
      width: 3px;
      height: 15px;
      border-radius: 2px;
      background: rgba(255, 255, 255, 0.55);
      transform: translateX(-50%);
      cursor: pointer;
      transition: transform 0.12s, background 0.12s;
    }
    .chapter-mark:hover {
      background: #fff;
      transform: translateX(-50%) scaleY(1.25);
    }
    .transport-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      min-inline-size: 0;
      gap: 8px 12px;
      flex-wrap: wrap;
    }
    .transport-left, .transport-right {
      display: flex;
      align-items: center;
      min-inline-size: 0;
      gap: 6px;
      flex-wrap: wrap;
    }
    .pills {
      display: flex;
      align-items: center;
      gap: 6px;
      flex: 1 1 200px;
      min-inline-size: 0;
      overflow-x: auto;
      overscroll-behavior-x: contain;
      max-inline-size: 100%;
      padding-bottom: 2px;
    }
    .pill {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--muted);
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 11px;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s;
    }
    .pill:hover { color: var(--text); border-color: var(--accent); }
    .pill.active {
      background: rgba(88, 166, 255, 0.2);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    .speed-group {
      display: inline-flex;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .speed-btn {
      appearance: none;
      border: 0;
      border-right: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--muted);
      padding: 5px 9px;
      font-size: 11px;
      cursor: pointer;
    }
    .speed-btn:last-child { border-right: 0; }
    .speed-btn.active {
      background: var(--accent);
      color: #08101c;
      font-weight: 700;
    }
    @media (pointer: coarse) {
      button.btn, label.btn, .pill, .speed-btn, .bg-chip {
        min-block-size: 38px;
      }
      .scrubber {
        min-block-size: 40px;
      }
    }
    @media (max-width: 900px) {
      header, .subbar {
        padding-block: 6px;
        padding-inline: max(12px, env(safe-area-inset-left, 0px)) max(12px, env(safe-area-inset-right, 0px));
        gap: 6px 10px;
      }
      .stage-wrap {
        padding: 8px 12px;
      }
      .controls {
        padding-block: 8px max(10px, env(safe-area-inset-bottom, 0px));
        padding-inline: max(12px, env(safe-area-inset-left, 0px)) max(12px, env(safe-area-inset-right, 0px));
        gap: 7px;
      }
    }
    body.ink-only [id$="_fills"],
    body.ink-only [id$="_white_overlays"] {
      display: none !important;
    }
    .wc-sliders {
      display: none;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .wc-sliders.visible {
      display: inline-flex;
    }
    .wc-ctrl {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      color: var(--muted);
      font-size: 11px;
      white-space: nowrap;
    }
    .wc-ctrl input[type="range"] {
      width: 68px;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .wc-ctrl span {
      min-width: 28px;
      color: var(--text);
      font-variant-numeric: tabular-nums;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <h1>__HEADER_TITLE__</h1>
        <span class="badge" id="stats-badge">__STATS_BADGE__</span>
      </div>
      <div class="toggles">
        <button class="btn active" id="btn-zoom" title="Toggle choreographed camera zoom (Z)">Camera: Zoomed</button>
        <button class="btn active" id="btn-layer" title="Toggle Ink Only vs Full Color (L)">Layer: Full Color</button>
        <button class="btn active" id="btn-hand" title="Toggle animated drawing hand &amp; pen swaps (H)">Hand: On</button>
        <button class="btn active" id="btn-sound" aria-pressed="true" title="Toggle live pen / marker / watercolor brush sounds (M)">Foley: On</button>
        <input type="range" class="vol-slider" id="vol-slider" min="0" max="100" value="75" aria-label="Foley sound volume" title="Foley sound volume"/>
        <button class="btn" id="btn-music" aria-pressed="false" title="Toggle Lyria background music (B)">Music: None</button>
        <input type="range" class="vol-slider" id="music-vol-slider" min="0" max="100" value="45" aria-label="Background music volume" title="Background music volume"/>
        <a class="btn" href="../gallery.html" style="text-decoration:none;">All Sketchnotes</a>
      </div>
    </header>

    <div class="subbar">
      <div class="subbar-group" id="bg-presets">
        <span class="subbar-label">Paper</span>
        <button class="bg-chip" data-bg="#ffffff"><span class="swatch" style="background:#ffffff"></span>White</button>
        <button class="bg-chip" data-bg="#faf3e8"><span class="swatch" style="background:#faf3e8"></span>Warm Cream</button>
        <button class="bg-chip" id="btn-orig-paper" data-bg="__ORIG_PAPER_HEX__"><span class="swatch" style="background:__ORIG_PAPER_HEX__"></span>Original Paper</button>
        <button class="bg-chip" data-bg="#f3f6f9"><span class="swatch" style="background:#f3f6f9"></span>Whiteboard</button>
        <button class="bg-chip" data-bg="#181d26"><span class="swatch" style="background:#181d26"></span>Dark Slate</button>
        <input type="color" id="bg-color-picker" value="__INIT_BG_COLOR__" title="Custom background color"/>
      </div>
      <div class="subbar-group">
        <label class="btn" for="bg-image-input" title="Upload background paper/whiteboard photo">
          BG Image
        </label>
        <input type="file" id="bg-image-input" accept="image/*" hidden/>
        <button class="btn" id="btn-bg-clear" title="Clear background image">Clear BG</button>
        <button class="btn" id="btn-bg-multiply" title="Toggle mix-blend-mode:multiply on art layer">Multiply: Off</button>
      </div>
      <div class="subbar-group" id="wc-controls">
        <span class="subbar-label">Fill</span>
        <button class="btn" id="btn-fill-style" title="Toggle Barrel Marker vs Watercolor Brush Fill (F)">Style: Marker</button>
        <div class="wc-sliders" id="wc-sliders">
          <label class="wc-ctrl" title="Watercolor wash mottling &amp; pigment rim pooling">Wash <input type="range" id="wc-wash" min="0" max="100" value="90"/><span id="wc-wash-val">90%</span></label>
          <label class="wc-ctrl" title="Watercolor exterior bleed past ink outlines">Bleed <input type="range" id="wc-bleed" min="0" max="100" value="20"/><span id="wc-bleed-val">20%</span></label>
          <label class="wc-ctrl" title="Watercolor interior dry-paper skips &amp; gaps">Gaps <input type="range" id="wc-gaps" min="0" max="100" value="30"/><span id="wc-gaps-val">30%</span></label>
          <button class="btn" id="btn-wc-brush" title="Toggle Jagged Loose Brush vs Smooth Edge">Brush: Jagged</button>
        </div>
      </div>
      <div class="subbar-group" id="music-controls">
        <span class="subbar-label">Music</span>
        <label class="btn" for="music-file-input" title="Load local background music (MP3/WAV/OGG)">Load Music</label>
        <input type="file" id="music-file-input" accept="audio/*" hidden/>
        <button class="btn" id="btn-music-clear" title="Clear background music">Clear</button>
        <span id="music-status" style="color:var(--muted);font-size:11px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
      </div>
    </div>

    <div class="stage-wrap">
      <div class="canvas-frame">
        __SVG_MARKUP__
        <div class="hud">
          <span class="hud-sec" id="hud-sec">Overview</span>
          <span class="hud-phase" id="hud-phase">Ready</span>
          <span class="hud-pen" id="hud-pen"><span class="pen-dot" id="hud-pen-dot"></span><span id="hud-pen-label">Ready</span></span>
        </div>
      </div>
    </div>

    <div class="controls">
      <div class="timeline-row">
        <div class="transport-left">
          <button class="btn primary" id="btn-play" title="Play / Pause (Space)">Play</button>
          <button class="btn" id="btn-restart" title="Restart (R)">Restart</button>
        </div>
        <div class="scrubber" id="scrubber">
          <div class="track" id="track">
            <div class="track-fill" id="track-fill"></div>
            <div class="track-thumb" id="track-thumb"></div>
          </div>
        </div>
        <div class="timecode" id="timecode">00:00.0 / 00:00.0</div>
      </div>

      <div class="transport-row">
        <div class="pills" id="section-pills"></div>
        <div class="transport-right">
          <div class="speed-group" id="speed-group">
            <button class="speed-btn" data-speed="0.5">0.5x</button>
            <button class="speed-btn active" data-speed="1">1x</button>
            <button class="speed-btn" data-speed="2">2x</button>
            <button class="speed-btn" data-speed="4">4x</button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <audio id="bg-music-el" preload="auto" loop></audio>

  <script>
    const TIMELINE = __TIMELINE_JSON__;
    const BG_META = __BG_META_JSON__;
    const AUDIO_EVENTS = __AUDIO_EVENTS_JSON__;
    const FILL_CFG = __FILL_CFG_JSON__;
    const WC_SCALE = __WC_CANVAS_SCALE__;
    const MUSIC_META = __MUSIC_META_JSON__;

    const svgEl = document.getElementById("sketchnote-svg");
    const bgLayerEl = document.getElementById("bg_layer");
    const paperBgEl = document.getElementById("paper_bg");
    const artRootEl = document.getElementById("art_root");
    const btnPlay = document.getElementById("btn-play");
    const btnRestart = document.getElementById("btn-restart");
    const btnZoom = document.getElementById("btn-zoom");
    const btnLayer = document.getElementById("btn-layer");
    const btnHand = document.getElementById("btn-hand");
    const btnSound = document.getElementById("btn-sound");
    const volSlider = document.getElementById("vol-slider");
    const btnMusic = document.getElementById("btn-music");
    const musicVolSlider = document.getElementById("music-vol-slider");
    const musicFileInput = document.getElementById("music-file-input");
    const btnMusicClear = document.getElementById("btn-music-clear");
    const musicStatusEl = document.getElementById("music-status");
    const bgMusicEl = document.getElementById("bg-music-el");
    const bgColorPicker = document.getElementById("bg-color-picker");
    const bgImageInput = document.getElementById("bg-image-input");
    const btnBgClear = document.getElementById("btn-bg-clear");
    const btnBgMultiply = document.getElementById("btn-bg-multiply");
    const scrubber = document.getElementById("scrubber");
    const track = document.getElementById("track");
    const trackFill = document.getElementById("track-fill");
    const trackThumb = document.getElementById("track-thumb");
    const timecodeEl = document.getElementById("timecode");
    const hudSecEl = document.getElementById("hud-sec");
    const hudPhaseEl = document.getElementById("hud-phase");
    const hudPenEl = document.getElementById("hud-pen");
    const hudPenDot = document.getElementById("hud-pen-dot");
    const hudPenLabel = document.getElementById("hud-pen-label");
    const pillsWrap = document.getElementById("section-pills");

    const handRigEl = document.getElementById("hand_rig");
    const handPosEl = document.getElementById("hand_pos");
    const handScaleEl = document.getElementById("hand_scale");
    const handRotEl = document.getElementById("hand_rot");
    const handShadowEls = handRigEl ? Array.from(handRigEl.querySelectorAll(".hand-shadow-layer")) : [];
    const handInkEl = document.getElementById("hand_pen_ink");
    const handFillEl = document.getElementById("hand_pen_fill");
    const handBrushEl = document.getElementById("hand_pen_brush");
    const handColorEls = handRigEl ? Array.from(handRigEl.querySelectorAll(".hand-pen-color")) : [];
    const btnFillStyle = document.getElementById("btn-fill-style");
    const wcSlidersEl = document.getElementById("wc-sliders");
    const wcWashEl = document.getElementById("wc-wash");
    const wcBleedEl = document.getElementById("wc-bleed");
    const wcGapsEl = document.getElementById("wc-gaps");
    const wcWashValEl = document.getElementById("wc-wash-val");
    const wcBleedValEl = document.getElementById("wc-bleed-val");
    const wcGapsValEl = document.getElementById("wc-gaps-val");
    const btnWcBrush = document.getElementById("btn-wc-brush");
    const fillGroups = Array.from(svgEl.querySelectorAll('[id$="_fills"]'));
    const fillMasks = Array.from(svgEl.querySelectorAll('mask[id^="mask_"][id$="_fill"]'));
    const wcFilterEl = document.getElementById("__WC_FILTER_ID__");
    const wetEdgeEl = document.getElementById("__WC_WET_EDGE_ID__");
    const fillCfg = Object.assign(
      { style: "marker", wash: 90, exterior_bleed: 20, interior_gaps: 30, brush: "jagged", seed: 7 },
      FILL_CFG || {}
    );

    const TOTAL_DUR = TIMELINE.duration;
    const CANVAS_W = (TIMELINE.canvas && TIMELINE.canvas.width) ? TIMELINE.canvas.width : 1920;
    const CANVAS_H = (TIMELINE.canvas && TIMELINE.canvas.height) ? TIMELINE.canvas.height : 1080;
    const OUT_META = TIMELINE.output || TIMELINE.canvas || {};
    const OUT_W = OUT_META.width || CANVAS_W;
    const OUT_H = OUT_META.height || CANVAS_H;
    const OVERVIEW_BOX = OUT_META.viewBox || [0, 0, CANVAS_W, CANVAS_H];
    const BG_BOX = (TIMELINE.output && TIMELINE.output.bg_box) ? TIMELINE.output.bg_box : [0, 0, CANVAS_W, CANVAS_H];
    const HAND_SCR_SCALE = (TIMELINE.hand_track && TIMELINE.hand_track.hand_screen_scale) ? TIMELINE.hand_track.hand_screen_scale : (OUT_H > OUT_W ? 0.62 : ((OUT_W / Math.max(1, OUT_H) >= 0.85 && OUT_W / Math.max(1, OUT_H) <= 1.15) ? 0.72 : 0.90));
    const HAND_OUT_W = (TIMELINE.hand_track && TIMELINE.hand_track.out_w) ? TIMELINE.hand_track.out_w : OUT_W;
    let currentTime = 0;
    let isPlaying = false;
    let speed = 1.0;
    let zoomEnabled = true;
    let inkOnly = false;
    let handEnabled = Boolean(TIMELINE.hand_track && handRigEl);
    let soundEnabled = MUSIC_META.initial_foley_enabled !== undefined ? Boolean(MUSIC_META.initial_foley_enabled) : true;
    let soundVolume = 0.75;
    let musicEnabled = Boolean(MUSIC_META.initial_music_enabled && MUSIC_META.src);
    let musicVolume = typeof MUSIC_META.initial_music_vol === "number" ? MUSIC_META.initial_music_vol : 0.45;
    let musicLoaded = Boolean(MUSIC_META.src);
    let musicLabel = MUSIC_META.label || "";
    let musicObjectUrl = null;
    let multiplyEnabled = Boolean(BG_META.bg_multiply);
    let lastRaf = null;
    let activePillIdx = -1;
    let lastPenColor = "";
    let lastPenTool = "";

    if (!handEnabled && btnHand) {
      btnHand.disabled = true;
      btnHand.classList.remove("active");
      btnHand.textContent = "Hand: N/A";
    }

    // Pre-index stroke DOM nodes and cache state to keep 60fps scrubbing smooth
    const strokeItems = TIMELINE.strokes.map((s) => {
      const el = document.getElementById(s.id);
      return {
        el,
        stage: s.stage || "ink",
        begin: s.begin,
        dur: s.dur,
        end: s.end,
        len: s.len,
        lenStr: s.len.toFixed(2),
        state: -1
      };
    });

    // --- Live Web Audio API Pen / Marker / Watercolor Brush Synthesizer ---
    let audioCtx = null;
    let masterGain = null;
    let inkGain = null;
    let fillGain = null;
    let wcGain = null;
    let inkBandFilter = null;
    let inkAirFilter = null;
    let fillBodyFilter = null;
    let fillAirFilter = null;
    let wcGlideFilter = null;

    function createPaperToothBuffer(ctx, seconds) {
      const sr = ctx.sampleRate;
      const len = Math.floor(sr * seconds);
      const buf = ctx.createBuffer(1, len, sr);
      const out = buf.getChannelData(0);
      // High-kurtosis stick-slip + sparse Poisson paper-fiber micro-impulses, high-passed >= 500 Hz
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      const w0 = 2 * Math.PI * 550 / sr;
      const alpha = Math.sin(w0) / (2 * 0.707);
      const cosw = Math.cos(w0);
      const a0 = 1 + alpha;
      const b0 = ((1 + cosw) / 2) / a0;
      const b1 = -(1 + cosw) / a0;
      const b2 = b0;
      const a1 = (-2 * cosw) / a0;
      const a2 = (1 - alpha) / a0;
      const pClick = 1400 / sr;
      let decayTap = 0;

      for (let i = 0; i < len; i++) {
        // Box-Muller normal approx
        const u1 = Math.max(1e-6, Math.random());
        const u2 = Math.random();
        const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        const stickSlip = Math.sign(g) * Math.pow(Math.abs(g), 1.55) * 0.35;
        if (Math.random() < pClick) {
          decayTap += (Math.random() < 0.5 ? -1 : 1) * (0.5 + -Math.log(Math.max(1e-4, Math.random())));
        }
        decayTap *= 0.84;
        const raw = stickSlip + decayTap * 0.45;
        const hp = b0 * raw + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = raw; y2 = y1; y1 = hp;
        out[i] = Math.max(-0.95, Math.min(0.95, hp * 0.42));
      }
      return buf;
    }

    function createWatercolorVelvetBuffer(ctx, seconds) {
      // Option C (Whispering Deep Brush): smooth brown/pink velvet + subtle damped liquid ripples
      const sr = ctx.sampleRate;
      const len = Math.floor(sr * seconds);
      const buf = ctx.createBuffer(1, len, sr);
      const out = buf.getChannelData(0);
      const y1Arr = new Float32Array(len);
      const y2Arr = new Float32Array(len);
      const ripArr = new Float32Array(len);
      let y1 = 0, y2 = 0;
      for (let i = 0; i < len; i++) {
        const u1 = Math.max(1e-6, Math.random());
        const u2 = Math.random();
        const w = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        y1 = 0.03 * w + 0.97 * y1;
        y2 = 0.10 * w + 0.90 * y2;
        y1Arr[i] = y1;
        y2Arr[i] = y2;
      }
      const normStd = (arr) => {
        let s2 = 0;
        for (let i = 0; i < arr.length; i++) s2 += arr[i] * arr[i];
        const rms = Math.sqrt(s2 / Math.max(1, arr.length));
        if (rms > 1e-8) {
          const inv = 1.0 / rms;
          for (let i = 0; i < arr.length; i++) arr[i] *= inv;
        }
      };
      normStd(y1Arr);
      normStd(y2Arr);

      // Subtle warm damped ripples (~10/s, 450-1050 Hz)
      const nRip = Math.max(4, Math.floor(seconds * 10));
      for (let r = 0; r < nRip; r++) {
        const p = Math.floor((0.02 + Math.random() * 0.94) * len);
        const rLen = Math.floor((0.010 + Math.random() * 0.008) * sr);
        if (p + rLen >= len) continue;
        const f0 = 450 + Math.random() * 600;
        const tau = 0.0045 + Math.random() * 0.0040;
        const amp = 0.40 + Math.random() * 0.60;
        for (let j = 0; j < rLen; j++) {
          const tr = j / sr;
          const u = j / Math.max(1, rLen - 1);
          const win = Math.pow(Math.sin(Math.PI * u), 1.2);
          ripArr[p + j] += amp * win * Math.exp(-tr / tau) * Math.sin(2 * Math.PI * f0 * tr);
        }
      }
      normStd(ripArr);

      const mix = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        mix[i] = 0.76 * y1Arr[i] + 0.24 * y2Arr[i] + 0.16 * ripArr[i];
      }

      // 110 Hz HPF -> 4th-order 1450 Hz LPF
      const biquad = (arr, type, fc, q) => {
        const res = new Float32Array(arr.length);
        const w0 = (2 * Math.PI * Math.min(0.45 * sr, fc)) / sr;
        const cosw = Math.cos(w0), sinw = Math.sin(w0);
        const alpha = sinw / (2 * q);
        const a0 = 1 + alpha;
        let b0 = 1, b1 = 0, b2 = 0;
        if (type === "highpass") {
          b0 = (1 + cosw) * 0.5 / a0; b1 = -(1 + cosw) / a0; b2 = b0;
        } else {
          b0 = (1 - cosw) * 0.5 / a0; b1 = (1 - cosw) / a0; b2 = b0;
        }
        const a1 = (-2 * cosw) / a0, a2 = (1 - alpha) / a0;
        let z1 = 0, z2 = 0;
        for (let i = 0; i < arr.length; i++) {
          const x = arr[i];
          const w = x - a1 * z1 - a2 * z2;
          res[i] = b0 * w + b1 * z1 + b2 * z2;
          z2 = z1; z1 = w;
        }
        return res;
      };
      let filtered = biquad(mix, "highpass", 110, 0.707);
      filtered = biquad(filtered, "lowpass", 1450, 0.541);
      filtered = biquad(filtered, "lowpass", 1450, 1.307);
      normStd(filtered);

      // 50ms crossfade at loop seam so looping is 100% click-free
      const xfade = Math.min(Math.floor(len * 0.1), Math.floor(0.050 * sr));
      for (let i = 0; i < xfade; i++) {
        const u = i / Math.max(1, xfade);
        const fadeOut = 0.5 * (1 + Math.cos(Math.PI * u));
        const fadeIn = 0.5 * (1 - Math.cos(Math.PI * u));
        const tailIdx = len - xfade + i;
        filtered[i] = filtered[i] * fadeIn + filtered[tailIdx] * fadeOut;
      }
      for (let i = 0; i < len; i++) {
        out[i] = Math.max(-0.95, Math.min(0.95, filtered[i] * 0.22));
      }
      return buf;
    }

    function ensureAudio() {
      if (audioCtx) {
        if (audioCtx.state === "suspended") audioCtx.resume();
        return;
      }
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();

      masterGain = audioCtx.createGain();
      masterGain.gain.value = soundVolume * 0.60;
      masterGain.connect(audioCtx.destination);

      const toothBuf = createPaperToothBuffer(audioCtx, 3.0);

      // Ink voice: warm paper/desk resonance (780 Hz) + gliding nib tooth (2.0-5.2kHz) + 9.0kHz rolloff
      const inkSrc = audioCtx.createBufferSource();
      inkSrc.buffer = toothBuf;
      inkSrc.loop = true;
      const inkDeskFilter = audioCtx.createBiquadFilter();
      inkDeskFilter.type = "bandpass";
      inkDeskFilter.frequency.value = 780;
      inkDeskFilter.Q.value = 1.3;
      const inkDeskGain = audioCtx.createGain();
      inkDeskGain.gain.value = 0.42;
      inkBandFilter = audioCtx.createBiquadFilter();
      inkBandFilter.type = "bandpass";
      inkBandFilter.frequency.value = 2900;
      inkBandFilter.Q.value = 1.15;
      inkAirFilter = audioCtx.createBiquadFilter();
      inkAirFilter.type = "bandpass";
      inkAirFilter.frequency.value = 5400;
      inkAirFilter.Q.value = 0.9;
      const airGainInk = audioCtx.createGain();
      airGainInk.gain.value = 0.45;
      const inkLpf = audioCtx.createBiquadFilter();
      inkLpf.type = "lowpass";
      inkLpf.frequency.value = 6800;
      inkGain = audioCtx.createGain();
      inkGain.gain.value = 0.0;
      inkSrc.connect(inkDeskFilter);
      inkSrc.connect(inkBandFilter);
      inkSrc.connect(inkAirFilter);
      inkDeskFilter.connect(inkDeskGain);
      inkDeskGain.connect(inkLpf);
      inkBandFilter.connect(inkLpf);
      inkAirFilter.connect(airGainInk);
      airGainInk.connect(inkLpf);
      inkLpf.connect(inkGain);
      inkGain.connect(masterGain);
      inkSrc.start();

      // Fill voice: warm desk resonance + alternating push/pull dry felt (600-2200Hz) + 5.8kHz rolloff
      const fillSrc = audioCtx.createBufferSource();
      fillSrc.buffer = toothBuf;
      fillSrc.loop = true;
      fillSrc.playbackRate.value = 0.94;
      const fillDeskFilter = audioCtx.createBiquadFilter();
      fillDeskFilter.type = "bandpass";
      fillDeskFilter.frequency.value = 680;
      fillDeskFilter.Q.value = 1.2;
      const fillDeskGain = audioCtx.createGain();
      fillDeskGain.gain.value = 0.36;
      fillBodyFilter = audioCtx.createBiquadFilter();
      fillBodyFilter.type = "bandpass";
      fillBodyFilter.frequency.value = 1350;
      fillBodyFilter.Q.value = 1.05;
      fillAirFilter = audioCtx.createBiquadFilter();
      fillAirFilter.type = "bandpass";
      fillAirFilter.frequency.value = 3400;
      fillAirFilter.Q.value = 0.95;
      const airGainFill = audioCtx.createGain();
      airGainFill.gain.value = 0.38;
      const fillLpf = audioCtx.createBiquadFilter();
      fillLpf.type = "lowpass";
      fillLpf.frequency.value = 5800;
      fillGain = audioCtx.createGain();
      fillGain.gain.value = 0.0;
      fillSrc.connect(fillDeskFilter);
      fillSrc.connect(fillBodyFilter);
      fillSrc.connect(fillAirFilter);
      fillDeskFilter.connect(fillDeskGain);
      fillDeskGain.connect(fillLpf);
      fillBodyFilter.connect(fillLpf);
      fillAirFilter.connect(airGainFill);
      airGainFill.connect(fillLpf);
      fillLpf.connect(fillGain);
      fillGain.connect(masterGain);
      fillSrc.start();

      // Watercolor Brush voice (Option C: Whispering Deep Brush — deep velvet + 4th-order 1450 Hz LPF)
      const wcVelvetBuf = createWatercolorVelvetBuffer(audioCtx, 4.0);
      const wcSrc = audioCtx.createBufferSource();
      wcSrc.buffer = wcVelvetBuf;
      wcSrc.loop = true;
      const wcBodyFilter = audioCtx.createBiquadFilter();
      wcBodyFilter.type = "bandpass";
      wcBodyFilter.frequency.value = 255;
      wcBodyFilter.Q.value = 0.85;
      const wcBodyGain = audioCtx.createGain();
      wcBodyGain.gain.value = 0.68;
      wcGlideFilter = audioCtx.createBiquadFilter();
      wcGlideFilter.type = "bandpass";
      wcGlideFilter.frequency.value = 420;
      wcGlideFilter.Q.value = 0.80;
      const wcGlideGain = audioCtx.createGain();
      wcGlideGain.gain.value = 0.75;
      const wcLpf1 = audioCtx.createBiquadFilter();
      wcLpf1.type = "lowpass";
      wcLpf1.frequency.value = 1450;
      wcLpf1.Q.value = 0.541;
      const wcLpf2 = audioCtx.createBiquadFilter();
      wcLpf2.type = "lowpass";
      wcLpf2.frequency.value = 1450;
      wcLpf2.Q.value = 1.307;
      wcGain = audioCtx.createGain();
      wcGain.gain.value = 0.0;
      wcSrc.connect(wcBodyFilter);
      wcSrc.connect(wcGlideFilter);
      wcBodyFilter.connect(wcBodyGain);
      wcBodyGain.connect(wcLpf1);
      wcGlideFilter.connect(wcGlideGain);
      wcGlideGain.connect(wcLpf1);
      wcLpf1.connect(wcLpf2);
      wcLpf2.connect(wcGain);
      wcGain.connect(masterGain);
      wcSrc.start();
    }

    function syncMusicUI() {
      btnSound.textContent = soundEnabled ? "Foley: On" : "Foley: Off";
      btnSound.classList.toggle("active", soundEnabled);
      btnSound.setAttribute("aria-pressed", soundEnabled ? "true" : "false");
      if (btnMusic) {
        btnMusic.disabled = !musicLoaded;
        const on = musicLoaded && musicEnabled;
        btnMusic.textContent = !musicLoaded ? "Music: None" : (on ? "Music: On" : "Music: Off");
        btnMusic.classList.toggle("active", on);
        btnMusic.setAttribute("aria-pressed", on ? "true" : "false");
      }
      if (musicVolSlider) {
        musicVolSlider.value = String(Math.round(musicVolume * 100));
        musicVolSlider.disabled = !musicLoaded;
      }
      if (musicStatusEl) {
        musicStatusEl.textContent = musicLoaded ? (musicLabel || "Loaded") : "No music loaded";
        musicStatusEl.title = MUSIC_META.prompt || musicLabel || "";
      }
    }

    function syncMusicPlayback(forceSeek = false) {
      if (!bgMusicEl) return;
      bgMusicEl.volume = Math.max(0, Math.min(1, musicVolume));
      if (isPlaying && musicEnabled && musicLoaded && !dragging && currentTime < TOTAL_DUR - 1e-3) {
        try {
          bgMusicEl.playbackRate = Math.max(0.5, Math.min(4.0, speed));
        } catch (_) {}
        const dur = bgMusicEl.duration;
        const target = (Number.isFinite(dur) && dur > 0) ? (currentTime % dur) : currentTime;
        if (forceSeek || bgMusicEl.paused || Math.abs(bgMusicEl.currentTime - target) > 0.30) {
          try {
            bgMusicEl.currentTime = target;
          } catch (_) {}
        }
        if (bgMusicEl.paused) {
          bgMusicEl.play().catch(() => {});
        }
      } else if (!bgMusicEl.paused) {
        bgMusicEl.pause();
      }
    }

    function syncAudioControls() {
      syncMusicUI();
    }

    if (bgMusicEl && MUSIC_META.src) {
      bgMusicEl.src = MUSIC_META.src;
    }

    function silenceAudio() {
      if (!audioCtx || !inkGain || !fillGain) return;
      const now = audioCtx.currentTime;
      inkGain.gain.setTargetAtTime(0.0, now, 0.012);
      fillGain.gain.setTargetAtTime(0.0, now, 0.015);
      if (wcGain) wcGain.gain.setTargetAtTime(0.0, now, 0.045);
    }

    function findActiveAudioEvent(t) {
      let lo = 0;
      let hi = AUDIO_EVENTS.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const ev = AUDIO_EVENTS[mid];
        if (t < ev.t0) hi = mid - 1;
        else if (t > ev.t1) lo = mid + 1;
        else return ev;
      }
      return null;
    }

    function updateAudio(t) {
      if (!audioCtx || !inkGain || !fillGain) return;
      if (!isPlaying || !soundEnabled || dragging || t <= 0 || t >= TOTAL_DUR) {
        silenceAudio();
        return;
      }
      const now = audioCtx.currentTime;
      masterGain.gain.setTargetAtTime(soundVolume * 0.60, now, 0.015);
      const ev = findActiveAudioEvent(t);
      if (!ev || (ev.stage === "fill" && inkOnly)) {
        silenceAudio();
        return;
      }

      const u = Math.max(1e-4, Math.min(1 - 1e-4, (t - ev.t0) / Math.max(1e-4, ev.t1 - ev.t0)));
      const a = ev.a || 0.55, b = ev.b || 0.75;
      const rawArch = Math.pow(u, a) * Math.pow(1 - u, b);
      const uPeak = a / Math.max(1e-4, a + b);
      const peakVal = Math.max(1e-4, Math.pow(uPeak, a) * Math.pow(1 - uPeak, b));
      const env = Math.min(1.0, rawArch / peakVal) * (ev.gain || 1.0);
      const fc = (ev.f0 || 2400) + ((ev.f1 || 3200) - (ev.f0 || 2400)) * u;

      if (ev.stage === "ink") {
        inkBandFilter.frequency.setTargetAtTime(fc, now, 0.018);
        inkGain.gain.setTargetAtTime(0.32 * env, now, 0.022);
        fillGain.gain.setTargetAtTime(0.0, now, 0.020);
        if (wcGain) wcGain.gain.setTargetAtTime(0.0, now, 0.025);
      } else if (fillCfg.style === "watercolor" && wcGain && wcGlideFilter) {
        const wcFc = ev.is_push ? (285 + 345 * u) : (550 - 285 * u);
        wcGlideFilter.frequency.setTargetAtTime(wcFc, now, 0.045);
        wcGain.gain.setTargetAtTime(0.18 * env, now, 0.055);
        fillGain.gain.setTargetAtTime(0.0, now, 0.020);
        inkGain.gain.setTargetAtTime(0.0, now, 0.020);
      } else {
        fillBodyFilter.frequency.setTargetAtTime(ev.is_push ? 1450 : 1050, now, 0.025);
        fillAirFilter.frequency.setTargetAtTime(fc, now, 0.025);
        fillGain.gain.setTargetAtTime(0.36 * env, now, 0.032);
        if (wcGain) wcGain.gain.setTargetAtTime(0.0, now, 0.025);
        inkGain.gain.setTargetAtTime(0.0, now, 0.020);
      }
    }

    // --- Background Controls ---
    function setPaperColor(hex) {
      if (paperBgEl) {
        paperBgEl.setAttribute("fill", hex);
        paperBgEl.setAttribute("fill-opacity", "1");
      }
      bgColorPicker.value = /^#[0-9a-fA-F]{6}$/.test(hex) ? hex : "#ffffff";
      document.querySelectorAll(".bg-chip").forEach((c) => {
        c.classList.toggle("active", c.dataset.bg.toLowerCase() === hex.toLowerCase());
      });
    }

    function setBgImage(dataUri) {
      if (!bgLayerEl) return;
      let imgEl = document.getElementById("bg_image");
      if (!dataUri) {
        if (imgEl) imgEl.remove();
        return;
      }
      if (!imgEl) {
        imgEl = document.createElementNS("http://www.w3.org/2000/svg", "image");
        imgEl.setAttribute("id", "bg_image");
        imgEl.setAttribute("x", String(BG_BOX[0]));
        imgEl.setAttribute("y", String(BG_BOX[1]));
        imgEl.setAttribute("width", String(BG_BOX[2]));
        imgEl.setAttribute("height", String(BG_BOX[3]));
        imgEl.setAttribute("preserveAspectRatio", "xMidYMid slice");
        bgLayerEl.appendChild(imgEl);
      }
      imgEl.setAttribute("href", dataUri);
    }

    function applyWatercolorParams() {
      const isWc = fillCfg.style === "watercolor";
      const w = Math.max(0, Math.min(1, Number(fillCfg.wash) / 100));
      const e = Math.max(0, Math.min(1, Number(fillCfg.exterior_bleed) / 100));
      const i = Math.max(0, Math.min(1, Number(fillCfg.interior_gaps) / 100));
      const isJagged = String(fillCfg.brush || "jagged").toLowerCase() !== "smooth";
      const padPx = 10.0 + 18.0 * e;

      if (wcFilterEl) {
        const q = (cls) => wcFilterEl.querySelector(`.${cls}`);
        q("wc-ext-dilate")?.setAttribute("radius", (2.0 * e * WC_SCALE).toFixed(2));
        q("wc-ext-macro")?.setAttribute("scale", (26.0 * e * WC_SCALE).toFixed(2));
        q("wc-ext-tooth")?.setAttribute("scale", (isJagged ? 10.0 * e * WC_SCALE : 0).toFixed(2));
        q("wc-int-erode")?.setAttribute("radius", (1.6 * i * WC_SCALE).toFixed(2));
        q("wc-int-macro")?.setAttribute("scale", (26.0 * i * WC_SCALE).toFixed(2));
        q("wc-int-tooth")?.setAttribute("scale", (isJagged ? 10.0 * i * WC_SCALE : 0).toFixed(2));
        const blurStd = isJagged ? 0.50 * Math.max(w, e, i) * 1.15 : 1.50 * Math.max(w, e, i);
        q("wc-blur")?.setAttribute("stdDeviation", blurStd.toFixed(2));
        q("wc-skip")?.setAttribute("values", `0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ${(-12.0 * i).toFixed(2)} 0 0 0 ${(1.0 + 7.2 * i).toFixed(2)}`);
        q("wc-mottle")?.setAttribute("values", `0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ${(0.72 * w).toFixed(3)} 0 0 0 ${(1.0 - 0.58 * w).toFixed(3)}`);
        q("wc-rim")?.setAttribute("slope", (0.68 * w).toFixed(3));
      }
      if (wetEdgeEl) {
        const wetDisp = isJagged ? 14.0 * Math.max(e, i) : 8.0 * Math.max(e, i);
        wetEdgeEl.querySelector(".wet-disp")?.setAttribute("scale", wetDisp.toFixed(2));
        wetEdgeEl.querySelector(".wet-blur")?.setAttribute("stdDeviation", (1.8 * w).toFixed(2));
      }

      fillGroups.forEach((g) => {
        if (isWc) g.setAttribute("filter", "url(#__WC_FILTER_ID__)");
        else g.removeAttribute("filter");
      });

      fillMasks.forEach((maskEl) => {
        maskEl.setAttribute("x", isWc ? "-40" : "0");
        maskEl.setAttribute("y", isWc ? "-40" : "0");
        maskEl.setAttribute("width", isWc ? String(CANVAS_W + 80) : String(CANVAS_W));
        maskEl.setAttribute("height", isWc ? String(CANVAS_H + 80) : String(CANVAS_H));

        let wrap = Array.from(maskEl.children).find((c) => c.classList && c.classList.contains("wc-mask-wrap"));
        if (isWc) {
          if (!wrap) {
            wrap = document.createElementNS("http://www.w3.org/2000/svg", "g");
            wrap.setAttribute("class", "wc-mask-wrap");
            while (maskEl.firstChild) wrap.appendChild(maskEl.firstChild);
            maskEl.appendChild(wrap);
          }
          wrap.setAttribute("filter", "url(#__WC_WET_EDGE_ID__)");
        } else if (wrap) {
          wrap.removeAttribute("filter");
        }

        maskEl.querySelectorAll("path").forEach((p) => {
          let orig = p.getAttribute("data-orig-sw");
          if (orig === null) {
            orig = p.getAttribute("stroke-width") || "8.0";
            p.setAttribute("data-orig-sw", orig);
          }
          const baseSw = parseFloat(orig) || 8.0;
          p.setAttribute("stroke-width", (isWc ? baseSw + padPx : baseSw).toFixed(1));
        });
      });

      if (btnFillStyle) {
        btnFillStyle.textContent = isWc ? "Style: Watercolor" : "Style: Marker";
        btnFillStyle.classList.toggle("active", isWc);
      }
      if (wcSlidersEl) wcSlidersEl.classList.toggle("visible", isWc);
      if (wcWashEl) wcWashEl.value = String(Math.round(fillCfg.wash));
      if (wcBleedEl) wcBleedEl.value = String(Math.round(fillCfg.exterior_bleed));
      if (wcGapsEl) wcGapsEl.value = String(Math.round(fillCfg.interior_gaps));
      if (wcWashValEl) wcWashValEl.textContent = `${Math.round(fillCfg.wash)}%`;
      if (wcBleedValEl) wcBleedValEl.textContent = `${Math.round(fillCfg.exterior_bleed)}%`;
      if (wcGapsValEl) wcGapsValEl.textContent = `${Math.round(fillCfg.interior_gaps)}%`;
      if (btnWcBrush) {
        btnWcBrush.textContent = isJagged ? "Brush: Jagged" : "Brush: Smooth";
        btnWcBrush.classList.toggle("active", isJagged);
      }
      lastPenTool = "";
    }

    function setMultiply(on) {
      multiplyEnabled = on;
      if (artRootEl) {
        artRootEl.style.mixBlendMode = on ? "multiply" : "normal";
      }
      btnBgMultiply.textContent = on ? "Multiply: On" : "Multiply: Off";
      btnBgMultiply.classList.toggle("active", on);
    }

    document.querySelectorAll(".bg-chip").forEach((chip) => {
      chip.addEventListener("click", () => setPaperColor(chip.dataset.bg));
    });
    bgColorPicker.addEventListener("input", (e) => setPaperColor(e.target.value));
    bgImageInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        setBgImage(reader.result);
        setMultiply(true);
      };
      reader.readAsDataURL(file);
    });
    btnBgClear.addEventListener("click", () => {
      setBgImage(null);
      bgImageInput.value = "";
    });
    btnBgMultiply.addEventListener("click", () => setMultiply(!multiplyEnabled));

    // --- Camera & Stroke Timeline ---
    function cubicBezierY(u, p1x, p1y, p2x, p2y) {
      if (u <= 0) return 0;
      if (u >= 1) return 1;
      if (p1x === 0 && p1y === 0 && p2x === 1 && p2y === 1) return u;
      let t = u;
      for (let i = 0; i < 8; i++) {
        const mt = 1 - t;
        const x = 3 * mt * mt * t * p1x + 3 * mt * t * t * p2x + t * t * t;
        const dx = 3 * mt * mt * p1x + 6 * mt * t * (p2x - p1x) + 3 * t * t * (1 - p2x);
        if (Math.abs(dx) < 1e-6) break;
        t = Math.max(0, Math.min(1, t - (x - u) / dx));
      }
      const mt = 1 - t;
      return 3 * mt * mt * t * p1y + 3 * mt * t * t * p2y + t * t * t;
    }

    function evalCameraBox(t) {
      if (!zoomEnabled) return OVERVIEW_BOX.slice();
      const segs = TIMELINE.camera_segments;
      for (let i = 0; i < segs.length; i++) {
        const seg = segs[i];
        if (t <= seg.t1 || i === segs.length - 1) {
          const span = Math.max(1e-6, seg.t1 - seg.t0);
          const u = Math.max(0, Math.min(1, (t - seg.t0) / span));
          const [p1x, p1y, p2x, p2y] = seg.spline;
          const a = cubicBezierY(u, p1x, p1y, p2x, p2y);
          const x = seg.from[0] + (seg.to[0] - seg.from[0]) * a;
          const y = seg.from[1] + (seg.to[1] - seg.from[1]) * a;
          const w = seg.from[2] + (seg.to[2] - seg.from[2]) * a;
          const h = seg.from[3] + (seg.to[3] - seg.from[3]) * a;
          return [x, y, w, h];
        }
      }
      return OVERVIEW_BOX.slice();
    }

    function evalHand(t, camBox) {
      const ht = TIMELINE.hand_track;
      const scale = Math.max(0.22, HAND_SCR_SCALE * (camBox[2] / Math.max(1, HAND_OUT_W)));
      if (!ht || !ht.samples || !ht.samples.length) {
        return { vis: false, tool: "ink", color: "#1a1d24", x: 0, y: 0, scale, rot: 0, lift: 1 };
      }
      const samples = ht.samples;
      const pens = ht.pens && ht.pens.length ? ht.pens : [{ tool: "ink", color: "#1a1d24" }];
      const hz = ht.sample_hz || 48.0;
      const last = samples.length - 1;
      if (t <= samples[0][0]) {
        const s = samples[0];
        const p = pens[Math.min(pens.length - 1, s[2])];
        return { vis: Boolean(s[1]), tool: p.tool, color: p.color, x: s[3], y: s[4], scale, rot: s[5], lift: s[6] };
      }
      if (t >= samples[last][0]) {
        const s = samples[last];
        const p = pens[Math.min(pens.length - 1, s[2])];
        return { vis: Boolean(s[1]), tool: p.tool, color: p.color, x: s[3], y: s[4], scale, rot: s[5], lift: s[6] };
      }
      let idx = Math.max(0, Math.min(samples.length - 2, Math.floor(t * hz)));
      while (idx > 0 && samples[idx][0] > t) idx--;
      while (idx < samples.length - 2 && samples[idx + 1][0] < t) idx++;
      const s0 = samples[idx], s1 = samples[idx + 1];
      if (!s0[1] || !s1[1] || s0[2] !== s1[2]) {
        const pick = (t - s0[0]) <= (s1[0] - t) ? s0 : s1;
        const p = pens[Math.min(pens.length - 1, pick[2])];
        return { vis: Boolean(pick[1]), tool: p.tool, color: p.color, x: pick[3], y: pick[4], scale, rot: pick[5], lift: pick[6] };
      }
      const u = Math.max(0, Math.min(1, (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0])));
      const p = pens[Math.min(pens.length - 1, s0[2])];
      return {
        vis: true,
        tool: p.tool,
        color: p.color,
        x: s0[3] + (s1[3] - s0[3]) * u,
        y: s0[4] + (s1[4] - s0[4]) * u,
        scale,
        rot: s0[5] + (s1[5] - s0[5]) * u,
        lift: s0[6] + (s1[6] - s0[6]) * u,
      };
    }

    function updateHandDOM(t, camBox) {
      if (!handRigEl) return;
      const ev = evalHand(t, camBox);
      const show = handEnabled && ev.vis && !(inkOnly && ev.tool === "fill");
      if (!show) {
        handRigEl.setAttribute("display", "none");
        if (hudPenEl) {
          hudPenDot.style.background = ev.color || "#1a1d24";
          hudPenLabel.textContent = handEnabled ? (t > 0.4 && t < TIMELINE.t_zoom_out ? "Swapping Pen" : "Off-screen") : "Hand Off";
        }
        return;
      }
      handRigEl.setAttribute("display", "inline");
      handPosEl.setAttribute("transform", `translate(${ev.x.toFixed(1)} ${ev.y.toFixed(1)})`);
      handScaleEl.setAttribute("transform", `scale(${ev.scale.toFixed(3)})`);
      handRotEl.setAttribute("transform", `rotate(${ev.rot.toFixed(2)} 0 0)`);
      if (handShadowEls.length) {
        const sx = (14 * ev.lift).toFixed(1);
        const sy = (18 * ev.lift).toFixed(1);
        const sop = Math.max(0.45, 1.0 - 0.45 * ev.lift).toFixed(3);
        for (let i = 0; i < handShadowEls.length; i++) {
          handShadowEls[i].setAttribute("transform", `translate(${sx}, ${sy})`);
          handShadowEls[i].setAttribute("opacity", sop);
        }
      }
      const targetTool = ev.tool === "fill" ? (fillCfg.style === "watercolor" ? "brush" : "fill") : "ink";
      if (targetTool !== lastPenTool) {
        if (handInkEl) handInkEl.setAttribute("display", targetTool === "ink" ? "inline" : "none");
        if (handFillEl) handFillEl.setAttribute("display", targetTool === "fill" ? "inline" : "none");
        if (handBrushEl) handBrushEl.setAttribute("display", targetTool === "brush" ? "inline" : "none");
        lastPenTool = targetTool;
      }
      if (ev.color !== lastPenColor) {
        for (let i = 0; i < handColorEls.length; i++) {
          handColorEls[i].setAttribute("fill", ev.color);
        }
        lastPenColor = ev.color;
      }
      if (hudPenEl) {
        hudPenDot.style.background = ev.color;
        hudPenLabel.textContent =
          ev.tool === "ink"
            ? "Fineliner"
            : fillCfg.style === "watercolor"
              ? `Brush ${ev.color}`
              : `Marker ${ev.color}`;
      }
    }

    function fmtTime(sec) {
      const m = Math.floor(sec / 60);
      const s = sec - m * 60;
      return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
    }

    function describeMoment(t) {
      if (t < TIMELINE.sections[0].t_zoom_in) {
        return { secTitle: "Blank Canvas Overview", phase: "Overview", cls: "move", pillIdx: 0 };
      }
      if (t >= TIMELINE.t_hero_start) {
        return { secTitle: "Complete Sketchnote", phase: "Final Hold", cls: "", pillIdx: TIMELINE.sections.length + 1 };
      }
      if (t >= TIMELINE.t_zoom_out) {
        return { secTitle: "Full Canvas Pullback", phase: "Zoom Out", cls: "move", pillIdx: TIMELINE.sections.length + 1 };
      }
      for (let i = 0; i < TIMELINE.sections.length; i++) {
        const s = TIMELINE.sections[i];
        if (t <= s.t_end || i === TIMELINE.sections.length - 1) {
          const label = `${s.order}/${TIMELINE.section_count} · ${s.title}`;
          if (t < s.t_ink_start) {
            return { secTitle: label, phase: i === 0 ? "Zooming In" : "Camera Glide", cls: "move", pillIdx: i + 1 };
          }
          if (t < s.t_ink_end) {
            return { secTitle: label, phase: "Stage A · Ink", cls: "ink", pillIdx: i + 1 };
          }
          if (t < s.t_fill_start) {
            return { secTitle: label, phase: "Tool Swap", cls: "move", pillIdx: i + 1 };
          }
          if (t < s.t_fill_end) {
            const stageBLabel = fillCfg.style === "watercolor" ? "Stage B · Watercolor Wash" : "Stage B · Marker Color";
            return { secTitle: label, phase: stageBLabel, cls: "", pillIdx: i + 1 };
          }
          return { secTitle: label, phase: "Settle Hold", cls: "", pillIdx: i + 1 };
        }
      }
      return { secTitle: "Overview", phase: "Ready", cls: "", pillIdx: 0 };
    }

    function renderAt(t) {
      t = Math.max(0, Math.min(TOTAL_DUR, t));
      currentTime = t;

      const camBox = evalCameraBox(t);
      svgEl.setAttribute("viewBox", `${camBox[0].toFixed(2)} ${camBox[1].toFixed(2)} ${camBox[2].toFixed(2)} ${camBox[3].toFixed(2)}`);

      for (let i = 0; i < strokeItems.length; i++) {
        const item = strokeItems[i];
        if (!item.el) continue;
        if (t <= item.begin) {
          if (item.state !== 0) {
            item.el.setAttribute("stroke-dashoffset", item.lenStr);
            item.state = 0;
          }
        } else if (t >= item.end) {
          if (item.state !== 2) {
            item.el.setAttribute("stroke-dashoffset", "0");
            item.state = 2;
          }
        } else {
          const frac = (t - item.begin) / Math.max(1e-6, item.dur);
          const off = item.len * (1 - frac);
          item.el.setAttribute("stroke-dashoffset", off.toFixed(2));
          item.state = 1;
        }
      }

      updateHandDOM(t, camBox);

      const pct = TOTAL_DUR > 0 ? (t / TOTAL_DUR) * 100 : 0;
      trackFill.style.width = `${pct}%`;
      trackThumb.style.left = `${pct}%`;
      timecodeEl.textContent = `${fmtTime(t)} / ${fmtTime(TOTAL_DUR)}`;

      const info = describeMoment(t);
      hudSecEl.textContent = info.secTitle;
      hudPhaseEl.textContent = info.phase;
      hudPhaseEl.className = `hud-phase ${info.cls}`;

      if (info.pillIdx !== activePillIdx) {
        const pills = pillsWrap.querySelectorAll(".pill");
        pills.forEach((p, idx) => p.classList.toggle("active", idx === info.pillIdx));
        activePillIdx = info.pillIdx;
      }

      updateAudio(t);
      syncMusicPlayback(false);
    }

    function buildChaptersAndPills() {
      const pills = [{ label: "Overview", t: 0 }];
      TIMELINE.sections.forEach((s) => {
        pills.push({ label: `${s.order}. ${s.title}`, t: s.t_zoom_in });
        const mark = document.createElement("div");
        mark.className = "chapter-mark";
        mark.style.left = `${(s.t_zoom_in / TOTAL_DUR) * 100}%`;
        mark.title = `${s.order}. ${s.title} (${fmtTime(s.t_zoom_in)})`;
        mark.addEventListener("pointerdown", (e) => {
          e.stopPropagation();
          renderAt(s.t_zoom_in);
        });
        track.appendChild(mark);
      });
      pills.push({ label: "Final", t: TIMELINE.t_zoom_out });

      pills.forEach((p) => {
        const btn = document.createElement("button");
        btn.className = "pill";
        btn.textContent = p.label;
        btn.addEventListener("click", () => {
          renderAt(p.t);
        });
        pillsWrap.appendChild(btn);
      });
    }

    function togglePlay(forceState) {
      isPlaying = typeof forceState === "boolean" ? forceState : !isPlaying;
      if (isPlaying) {
        if (soundEnabled) ensureAudio();
        if (currentTime >= TOTAL_DUR - 1e-4) currentTime = 0;
      } else {
        silenceAudio();
      }
      btnPlay.textContent = isPlaying ? "Pause" : "Play";
      lastRaf = null;
      syncMusicPlayback(isPlaying);
    }

    btnPlay.addEventListener("click", () => togglePlay());
    btnRestart.addEventListener("click", () => {
      renderAt(0);
      togglePlay(true);
      syncMusicPlayback(true);
    });
    btnZoom.addEventListener("click", () => {
      zoomEnabled = !zoomEnabled;
      btnZoom.textContent = zoomEnabled ? "Camera: Zoomed" : "Camera: Full Canvas";
      btnZoom.classList.toggle("active", zoomEnabled);
      renderAt(currentTime);
    });
    btnLayer.addEventListener("click", () => {
      inkOnly = !inkOnly;
      document.body.classList.toggle("ink-only", inkOnly);
      btnLayer.textContent = inkOnly ? "Layer: Ink Only" : "Layer: Full Color";
      btnLayer.classList.toggle("active", !inkOnly);
      renderAt(currentTime);
    });
    if (btnHand) {
      btnHand.addEventListener("click", () => {
        if (!TIMELINE.hand_track || !handRigEl) return;
        handEnabled = !handEnabled;
        btnHand.textContent = handEnabled ? "Hand: On" : "Hand: Off";
        btnHand.classList.toggle("active", handEnabled);
        renderAt(currentTime);
      });
    }
    btnSound.addEventListener("click", () => {
      soundEnabled = !soundEnabled;
      syncMusicUI();
      if (soundEnabled && isPlaying) ensureAudio();
      else silenceAudio();
    });
    volSlider.addEventListener("input", (e) => {
      soundVolume = parseFloat(e.target.value) / 100.0;
    });
    if (btnMusic) {
      btnMusic.addEventListener("click", () => {
        if (!musicLoaded) return;
        musicEnabled = !musicEnabled;
        syncMusicUI();
        syncMusicPlayback(musicEnabled);
      });
    }
    if (musicVolSlider) {
      musicVolSlider.addEventListener("input", (e) => {
        musicVolume = parseFloat(e.target.value) / 100.0;
        if (bgMusicEl) bgMusicEl.volume = Math.max(0, Math.min(1, musicVolume));
      });
    }
    if (musicFileInput) {
      musicFileInput.addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file || !bgMusicEl) return;
        if (musicObjectUrl) {
          URL.revokeObjectURL(musicObjectUrl);
          musicObjectUrl = null;
        }
        musicObjectUrl = URL.createObjectURL(file);
        bgMusicEl.src = musicObjectUrl;
        musicLoaded = true;
        musicEnabled = true;
        musicLabel = file.name;
        syncMusicUI();
        syncMusicPlayback(true);
      });
    }
    if (btnMusicClear) {
      btnMusicClear.addEventListener("click", () => {
        if (!bgMusicEl) return;
        bgMusicEl.pause();
        bgMusicEl.removeAttribute("src");
        bgMusicEl.load();
        if (musicObjectUrl) {
          URL.revokeObjectURL(musicObjectUrl);
          musicObjectUrl = null;
        }
        if (musicFileInput) musicFileInput.value = "";
        musicLoaded = false;
        musicEnabled = false;
        musicLabel = "";
        syncMusicUI();
      });
    }

    if (btnFillStyle) {
      btnFillStyle.addEventListener("click", () => {
        fillCfg.style = fillCfg.style === "watercolor" ? "marker" : "watercolor";
        applyWatercolorParams();
        renderAt(currentTime);
      });
    }
    if (wcWashEl) {
      wcWashEl.addEventListener("input", (e) => {
        fillCfg.wash = parseFloat(e.target.value);
        applyWatercolorParams();
      });
    }
    if (wcBleedEl) {
      wcBleedEl.addEventListener("input", (e) => {
        fillCfg.exterior_bleed = parseFloat(e.target.value);
        applyWatercolorParams();
      });
    }
    if (wcGapsEl) {
      wcGapsEl.addEventListener("input", (e) => {
        fillCfg.interior_gaps = parseFloat(e.target.value);
        applyWatercolorParams();
      });
    }
    if (btnWcBrush) {
      btnWcBrush.addEventListener("click", () => {
        fillCfg.brush = fillCfg.brush === "smooth" ? "jagged" : "smooth";
        applyWatercolorParams();
      });
    }

    document.querySelectorAll(".speed-btn").forEach((b) => {
      b.addEventListener("click", () => {
        speed = parseFloat(b.dataset.speed);
        document.querySelectorAll(".speed-btn").forEach((x) => x.classList.toggle("active", x === b));
        syncMusicPlayback(false);
      });
    });

    let dragging = false;
    function seekFromPointer(e) {
      const rect = track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      renderAt(frac * TOTAL_DUR);
    }
    scrubber.addEventListener("pointerdown", (e) => {
      dragging = true;
      if (scrubber.setPointerCapture) scrubber.setPointerCapture(e.pointerId);
      silenceAudio();
      syncMusicPlayback(false);
      seekFromPointer(e);
    });
    scrubber.addEventListener("pointermove", (e) => {
      if (dragging) seekFromPointer(e);
    });
    scrubber.addEventListener("pointerup", () => {
      dragging = false;
      syncMusicPlayback(true);
    });
    scrubber.addEventListener("pointercancel", () => {
      dragging = false;
      syncMusicPlayback(true);
    });

    window.addEventListener("keydown", (e) => {
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/i.test(e.target.tagName) && e.target.type !== "range" && e.target.type !== "checkbox") {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "r" || e.key === "R") {
        renderAt(0);
        togglePlay(true);
      } else if (e.key === "z" || e.key === "Z") {
        btnZoom.click();
      } else if (e.key === "l" || e.key === "L") {
        btnLayer.click();
      } else if (e.key === "h" || e.key === "H") {
        if (btnHand && !btnHand.disabled) btnHand.click();
      } else if (e.key === "f" || e.key === "F") {
        if (btnFillStyle) btnFillStyle.click();
      } else if (e.key === "m" || e.key === "M") {
        btnSound.click();
      } else if (e.key === "b" || e.key === "B") {
        if (btnMusic && !btnMusic.disabled) btnMusic.click();
      } else if (e.key === "ArrowLeft") {
        renderAt(currentTime - 1.5);
        syncMusicPlayback(true);
      } else if (e.key === "ArrowRight") {
        renderAt(currentTime + 1.5);
        syncMusicPlayback(true);
      }
    });

    function tick(now) {
      if (lastRaf !== null && isPlaying && !dragging) {
        const dt = Math.min(0.1, (now - lastRaf) / 1000.0) * speed;
        const nextT = currentTime + dt;
        if (nextT >= TOTAL_DUR) {
          renderAt(TOTAL_DUR);
          togglePlay(false);
        } else {
          renderAt(nextT);
        }
      }
      lastRaf = now;
      requestAnimationFrame(tick);
    }

    setPaperColor(BG_META.bg_color === "transparent" ? "#ffffff" : (BG_META.bg_color || "#ffffff"));
    setMultiply(multiplyEnabled);
    applyWatercolorParams();
    syncMusicUI();
    buildChaptersAndPills();
    renderAt(0);
    requestAnimationFrame(tick);
  </script>
</body>
</html>
"""


def _resolve_music_meta(
    timeline_path: Path,
    output_html: Path,
    music_file: Path | None = None,
    audio_mode: str | None = None,
    embed_music: bool = False,
) -> dict[str, Any]:
    """Resolve background music source URI and initial audio-mode state for the HTML player."""
    meta_json_path = timeline_path.parent / "music_meta.json"
    stored_meta: dict[str, Any] = {}
    if meta_json_path.exists():
        try:
            stored_meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
        except Exception:
            stored_meta = {}

    chosen_file = music_file
    if chosen_file is None and audio_mode in ("mix", "music"):
        for key in ("fitted_mp3", "raw_path", "fitted_wav"):
            cand = stored_meta.get(key)
            if cand and Path(cand).exists():
                chosen_file = Path(cand)
                break

    mode = audio_mode or ("mix" if chosen_file is not None else "foley")
    src: str | None = None
    label = ""
    if chosen_file is not None and chosen_file.exists():
        label = chosen_file.name
        mime = mimetypes.guess_type(str(chosen_file))[0] or "audio/mpeg"
        use_embed = embed_music
        if not use_embed:
            try:
                rel = os.path.relpath(chosen_file.resolve(), start=output_html.parent.resolve())
                if rel.startswith(".."):
                    use_embed = True
                else:
                    src = Path(rel).as_posix()
            except ValueError:
                use_embed = True
        if use_embed:
            b64 = base64.b64encode(chosen_file.read_bytes()).decode("ascii")
            src = f"data:{mime};base64,{b64}"

    return {
        "src": src,
        "label": label,
        "prompt": str(stored_meta.get("prompt") or ""),
        "mode": mode,
        "initial_music_enabled": bool(src) and mode in ("mix", "music"),
        "initial_foley_enabled": mode != "music",
        "initial_music_vol": 0.80 if mode == "music" else 0.45,
    }


def build_player(
    svg_path: Path,
    timeline_path: Path,
    output_html: Path,
    title: str | None = None,
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    manifest_path: Path | None = None,
    audio_events_path: Path | None = None,
    fill_cfg: dict[str, Any] | None = None,
    music_file: Path | None = None,
    audio_mode: str | None = None,
    embed_music: bool = False,
) -> None:
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    orig_paper_hex = (timeline.get("background") or {}).get("orig_paper_hex")
    if not orig_paper_hex and manifest_path and manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        orig_paper_hex = mf.get("orig_paper_hex") or mf.get("paper_hex")
    orig_paper_hex = orig_paper_hex or "#faf3e8"

    merged_fb = dict(timeline.get("fill_style") or {})
    if fill_cfg:
        merged_fb.update({k: v for k, v in fill_cfg.items() if v is not None})
    resolved_fill = resolve_fill_config(None, merged_fb)

    if audio_events_path is None:
        if resolved_fill["style"] == "watercolor" and (timeline_path.parent / "audio_events_watercolor.json").exists():
            audio_events_path = timeline_path.parent / "audio_events_watercolor.json"
        elif (timeline_path.parent / "audio_events.json").exists():
            audio_events_path = timeline_path.parent / "audio_events.json"
    audio_events = json.loads(audio_events_path.read_text(encoding="utf-8")) if (audio_events_path and audio_events_path.exists()) else []

    svg_markup, bg_meta, resolved_fill = prepare_player_svg(
        svg_path,
        timeline,
        bg_color=bg_color,
        bg_image=bg_image,
        bg_multiply=bg_multiply,
        orig_paper_hex=orig_paper_hex,
        fill_cfg=resolved_fill,
    )
    slug = timeline.get("slug", svg_path.stem.replace("_structured", "").replace("_watercolor_animated", ""))
    page_title = title or f"{slug} — Sketchnote SVG Studio Player"
    stats_badge = (
        f"{timeline.get('section_count', 0)} sections · "
        f"{timeline.get('ink_stroke_count', 0)} ink + {timeline.get('fill_stroke_count', 0)} fill strokes · "
        f"{timeline.get('duration', 0.0):.1f}s"
    )
    init_bg = bg_meta["bg_color"] if bg_meta["bg_color"].startswith("#") else "#ffffff"
    out_meta = timeline.get("output") or timeline.get("canvas") or {}
    out_w = int(out_meta.get("width", 1920))
    out_h = int(out_meta.get("height", 1080))
    music_meta = _resolve_music_meta(
        timeline_path=timeline_path,
        output_html=output_html,
        music_file=music_file,
        audio_mode=audio_mode,
        embed_music=embed_music,
    )

    doc = (
        HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(page_title))
        .replace("__HEADER_TITLE__", html.escape(page_title))
        .replace("__STATS_BADGE__", html.escape(stats_badge))
        .replace("__ORIG_PAPER_HEX__", html.escape(orig_paper_hex))
        .replace("__INIT_BG_COLOR__", html.escape(init_bg))
        .replace("__OUT_W__", str(out_w))
        .replace("__OUT_H__", str(out_h))
        .replace("__WC_FILTER_ID__", WC_FILTER_ID)
        .replace("__WC_WET_EDGE_ID__", WC_WET_EDGE_ID)
        .replace("__WC_CANVAS_SCALE__", f"{WC_CANVAS_SCALE:.2f}")
        .replace("__SVG_MARKUP__", svg_markup)
        .replace("__TIMELINE_JSON__", json.dumps(timeline))
        .replace("__BG_META_JSON__", json.dumps(bg_meta))
        .replace("__AUDIO_EVENTS_JSON__", json.dumps(audio_events))
        .replace("__FILL_CFG_JSON__", json.dumps(resolved_fill))
        .replace("__MUSIC_META_JSON__", json.dumps(music_meta))
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(doc, encoding="utf-8")
    print(f"[build_player] wrote {output_html} ({output_html.stat().st_size / 1024:.1f} KB)")


def build_gallery(results_dir: Path, slugs: list[str], output_html: Path) -> None:
    """Build results_svg/gallery.html linking all sketchnote players, animated SVGs, MP4s, and stats."""
    cards_html: list[str] = []
    for slug in slugs:
        sdir = results_dir / slug
        tl_path = sdir / "timeline.json"
        mf_path = sdir / "elements_manifest.json"
        tl = json.loads(tl_path.read_text(encoding="utf-8")) if tl_path.exists() else {}
        mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
        mf_stats = mf.get("stats", {})

        svg_bytes = mf_stats.get("svg_bytes") or (
            (sdir / f"{slug}_structured.svg").stat().st_size if (sdir / f"{slug}_structured.svg").exists() else 0
        )
        gz_bytes = mf_stats.get("svg_gz_bytes", 0)
        mp4_path = sdir / f"{slug}_anim.mp4"
        mp4_mb = mp4_path.stat().st_size / (1024 * 1024) if mp4_path.exists() else 0.0
        ssim_val = mf_stats.get("ssim_masked_100") or mf_stats.get("ssim_unmasked")
        ssim_str = f"{ssim_val:.4f}" if isinstance(ssim_val, (int, float)) else "—"

        sections_cnt = tl.get("section_count", len(mf.get("sections", [])))
        ink_strokes = tl.get("ink_stroke_count", mf_stats.get("ink_stroke_count", 0))
        fill_strokes = tl.get("fill_stroke_count", mf_stats.get("fill_stroke_count", 0))
        dur_s = tl.get("duration", 0.0)

        thumb = ""
        if (sdir / "structure_overlay.png").exists():
            thumb = f'<img src="{html.escape(slug)}/structure_overlay.png" alt="{html.escape(slug)} overlay"/>'
        elif (sdir / f"{slug}_structured.svg").exists():
            thumb = f'<img src="{html.escape(slug)}/{html.escape(slug)}_structured.svg" alt="{html.escape(slug)}"/>'

        out_meta = tl.get("output") or tl.get("canvas") or {}
        out_w = int(out_meta.get("width", 1920))
        out_h = int(out_meta.get("height", 1080))
        ar_val = out_w / max(1.0, float(out_h))
        ar_label = out_meta.get("aspect_ratio") or ("1:1" if 0.85 <= ar_val <= 1.15 else ("9:16" if out_h > out_w else "16:9"))

        extra_links = ""
        if (sdir / f"{slug}_player_9x16.html").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_player_9x16.html">9:16 Shorts Player</a>'
        if (sdir / f"{slug}_anim_9x16.mp4").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_anim_9x16.mp4">9:16 MP4</a>'
        if (sdir / f"{slug}_player_1x1.html").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_player_1x1.html">1:1 Square Player</a>'
        if (sdir / f"{slug}_anim_1x1.mp4").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_anim_1x1.mp4">1:1 MP4</a>'
        if (sdir / f"{slug}_player_music.html").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_player_music.html">Music Player</a>'
        if (sdir / f"{slug}_anim_music_mix.mp4").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_anim_music_mix.mp4">Music Mix MP4</a>'
        if (sdir / f"{slug}_anim_music_only.mp4").exists():
            extra_links += f'\n            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_anim_music_only.mp4">Music Only MP4</a>'

        cards_html.append(f"""
      <article class="card">
        <a class="thumb" href="{html.escape(slug)}/{html.escape(slug)}_player.html">
          {thumb}
          <span class="ar-chip">{html.escape(ar_label)} · {out_w}×{out_h}</span>
          <span class="play-chip">Launch Studio Player →</span>
        </a>
        <div class="card-body">
          <h2>{html.escape(slug)}</h2>
          <div class="metrics">
            <div><span>Sections</span><strong>{sections_cnt}</strong></div>
            <div><span>Duration</span><strong>{dur_s:.1f}s @ 24fps · AAC</strong></div>
            <div><span>Ink Strokes</span><strong>{ink_strokes:,}</strong></div>
            <div><span>Fill Strokes</span><strong>{fill_strokes:,}</strong></div>
            <div><span>SVG Size</span><strong>{svg_bytes / (1024*1024):.2f} MB ({gz_bytes / 1024:.0f} KB gz)</strong></div>
            <div><span>MP4 / SSIM</span><strong>{mp4_mb:.1f} MB · {ssim_str}</strong></div>
          </div>
          <div class="links">
            <a class="btn primary" href="{html.escape(slug)}/{html.escape(slug)}_player.html">Interactive Player</a>
            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_animated.svg">SMIL SVG</a>
            <a class="btn" href="{html.escape(slug)}/{html.escape(slug)}_anim.mp4">1080p MP4</a>{extra_links}
          </div>
        </div>
      </article>""")

    gallery_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Sketchnote Vector SVG Animation Studio — Gallery</title>
  <style>
    :root {{
      --bg: #0b0e14;
      --panel: #131823;
      --panel-2: #1a2130;
      --border: #263044;
      --text: #e6ecf5;
      --muted: #8c9bb3;
      --accent: #58a6ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at top, #131a27 0%, #090c11 75%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      min-height: 100vh;
      padding: 36px 28px 48px;
    }}
    .wrap {{ max-width: 1320px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 28px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }}
    header h1 {{ margin: 0 0 6px; font-size: 26px; font-weight: 700; letter-spacing: -0.01em; }}
    header p {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 22px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
      transition: transform 0.16s, border-color 0.16s;
    }}
    .card:hover {{ transform: translateY(-2px); border-color: rgba(88, 166, 255, 0.55); }}
    .thumb {{
      position: relative;
      display: block;
      aspect-ratio: 16 / 9;
      background: #fff;
      overflow: hidden;
    }}
    .thumb img {{ width: 100%; height: 100%; object-fit: contain; display: block; background: #fff; }}
    .ar-chip {{
      position: absolute;
      left: 12px;
      top: 12px;
      background: rgba(11, 14, 20, 0.82);
      color: #e6ecf5;
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 999px;
      padding: 4px 9px;
      font-size: 11px;
      font-weight: 600;
      backdrop-filter: blur(6px);
    }}
    .play-chip {{
      position: absolute;
      right: 12px;
      bottom: 12px;
      background: rgba(11, 14, 20, 0.86);
      color: #fff;
      border: 1px solid rgba(88, 166, 255, 0.6);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      backdrop-filter: blur(6px);
    }}
    .card-body {{ padding: 18px; display: flex; flex-direction: column; gap: 14px; flex: 1; }}
    .card-body h2 {{ margin: 0; font-size: 18px; font-weight: 650; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px 12px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
    }}
    .metrics span {{ display: block; font-size: 11px; color: var(--muted); }}
    .metrics strong {{ font-size: 13px; color: var(--text); font-variant-numeric: tabular-nums; }}
    .links {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: auto; }}
    .btn {{
      text-decoration: none;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 12px;
      font-weight: 500;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn.primary {{
      background: var(--accent);
      border-color: var(--accent);
      color: #08101c;
      font-weight: 650;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Sketchnote Vector SVG Animation Studio</h1>
        <p>Deterministic dual-fidelity vector reveal (Stage A ink + Stage B zero-bleed marker sweep), synthesized dry marker foley, and custom paper backgrounds.</p>
      </div>
    </header>
    <main class="grid">
      {''.join(cards_html)}
    </main>
  </div>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(gallery_doc, encoding="utf-8")
    print(f"[build_player] wrote gallery {output_html}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build interactive HTML Studio Player or gallery from timeline.json.")
    parser.add_argument("--svg", type=Path, help="Input <slug>_structured.svg (or animated svg)")
    parser.add_argument("--timeline", type=Path, help="Input timeline.json")
    parser.add_argument("--output", required=True, type=Path, help="Output HTML path")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional elements_manifest.json")
    parser.add_argument("--audio-events", type=Path, default=None, help="Optional audio_events.json")
    parser.add_argument("--title", default=None, help="Optional player title")
    parser.add_argument("--bg-color", default=None, help="Override background color (#rrggbb | auto | transparent)")
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional custom background image path")
    parser.add_argument("--bg-multiply", action="store_true", help="Enable mix-blend-mode:multiply on #art_root")
    parser.add_argument("--gallery", action="store_true", help="Build gallery HTML instead of single player")
    parser.add_argument("--results-dir", type=Path, default=Path("results_svg"))
    parser.add_argument("--slugs", nargs="+", default=["01_dss_okrs", "02_ax_imperative", "03_engaging_builder"])
    parser.add_argument("--music-file", type=Path, default=None, help="Optional background music audio file (MP3/WAV/OGG)")
    parser.add_argument("--audio-mode", choices=["foley", "mix", "music"], default=None, help="Initial player audio mode")
    parser.add_argument("--embed-music", action="store_true", help="Embed --music-file as base64 data URI inside HTML")
    add_fill_style_args(parser, default_style=None)
    args = parser.parse_args()

    if args.gallery:
        build_gallery(args.results_dir, args.slugs, args.output)
    else:
        if not args.svg or not args.timeline:
            parser.error("--svg and --timeline are required unless --gallery is set")
        fill_overrides = {
            k: v
            for k, v in (
                ("style", args.fill_style),
                ("wash", args.wc_wash),
                ("exterior_bleed", args.wc_bleed),
                ("interior_gaps", args.wc_gaps),
                ("brush", args.wc_brush),
                ("seed", args.wc_seed),
            )
            if v is not None
        }
        build_player(
            args.svg,
            args.timeline,
            args.output,
            args.title,
            bg_color=args.bg_color,
            bg_image=args.bg_image,
            bg_multiply=args.bg_multiply,
            manifest_path=args.manifest,
            audio_events_path=args.audio_events,
            fill_cfg=fill_overrides or None,
            music_file=args.music_file,
            audio_mode=args.audio_mode,
            embed_music=args.embed_music,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
