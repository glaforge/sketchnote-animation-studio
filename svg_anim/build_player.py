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
      color-scheme: dark;
      --bg: #0b0e14;
      --panel: #131823;
      --panel-2: #1a2130;
      --border: #263044;
      --text: #e6ecf5;
      --muted: #8c9bb3;
      --accent: #58a6ff;
      --accent-2: #3fb950;
      --warn: #d29922;
      --scrollbar-thumb: #3c4c6b;
      --scrollbar-track: #0d121b;
    }
    * {
      box-sizing: border-box;
      scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
      scrollbar-width: thin;
    }
    @supports not (scrollbar-color: auto) {
      * { scrollbar-width: auto; }
      *::-webkit-scrollbar { width: 8px; height: 8px; }
      *::-webkit-scrollbar-track { background: var(--scrollbar-track); border-radius: 999px; }
      *::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 999px; }
      *::-webkit-scrollbar-thumb:hover { background: #52678f; }
    }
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
      grid-template-rows: auto minmax(0, 1fr) auto;
      min-block-size: 100vh;
      block-size: 100dvh;
      inline-size: 100%;
      padding-top: env(safe-area-inset-top, 0px);
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: nowrap;
      min-inline-size: 0;
      gap: 10px;
      padding-block: 7px;
      padding-inline: max(12px, env(safe-area-inset-left, 0px)) max(12px, env(safe-area-inset-right, 0px));
      background: var(--panel);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 8px;
      min-inline-size: 0;
      flex: 1 1 auto;
      overflow: hidden;
    }
    .brand h1 {
      margin: 0;
      font-size: 14px;
      font-weight: 650;
      letter-spacing: 0.01em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .badge {
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(88, 166, 255, 0.14);
      color: var(--accent);
      border: 1px solid rgba(88, 166, 255, 0.35);
      white-space: nowrap;
      flex-shrink: 0;
    }
    .toggles {
      display: flex;
      align-items: center;
      flex-shrink: 0;
      gap: 6px;
    }
    /* --- Collapsible Left Settings Side Panel --- */
    .settings-drawer {
      display: none;
      flex-direction: column;
      background: var(--panel);
      border-right: 1px solid var(--border);
      min-block-size: 0;
      overflow: hidden;
    }
    .workspace.settings-open .settings-drawer {
      display: flex;
    }
    .settings-body {
      flex: 1 1 auto;
      overflow-y: auto;
      overscroll-behavior: contain;
      padding: 10px 12px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    details.settings-group {
      flex-shrink: 0;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #0f141e;
      overflow: hidden;
    }
    details.settings-group summary {
      padding: 8px 11px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
      list-style: none;
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: #121826;
    }
    details.settings-group summary::-webkit-details-marker { display: none; }
    details.settings-group summary::after {
      content: "▾";
      font-size: 11px;
      color: var(--muted);
      transition: transform 0.15s;
    }
    details.settings-group:not([open]) summary::after {
      transform: rotate(-90deg);
    }
    .settings-group-body {
      padding: 9px 11px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .setting-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .setting-row .vol-slider {
      flex: 1 1 90px;
      width: auto;
    }
    .setting-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    .setting-label {
      font-size: 12px;
      color: var(--muted);
    }
    .mixer-channel {
      display: flex;
      flex-direction: column;
      gap: 5px;
      padding: 7px 9px;
      border-radius: 8px;
      background: #131a27;
      border: 1px solid #202a3d;
    }
    .mixer-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .mixer-name {
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
    }
    .mixer-controls {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .mixer-controls .vol-slider {
      flex: 1 1 auto;
      width: auto;
    }
    .mixer-pct {
      font-size: 11px;
      font-weight: 650;
      font-variant-numeric: tabular-nums;
      color: #9dc8ff;
      min-width: 34px;
      text-align: right;
    }
    .mixer-toggle {
      padding: 2px 8px !important;
      font-size: 11px !important;
      border-radius: 999px !important;
    }
    button.btn, label.btn, a.btn {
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
    button.btn:hover, label.btn:hover, a.btn:hover { border-color: var(--accent); }
    button.btn.active {
      background: rgba(88, 166, 255, 0.18);
      border-color: var(--accent);
      color: #fff;
    }
    button.btn.primary, a.btn.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #08101c;
      font-weight: 600;
    }
    button.btn.primary:hover, a.btn.primary:hover { filter: brightness(1.08); }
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
      container-type: inline-size;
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
    /* --- Live Word-Highlighted Caption Overlay (matches captions.py presets) --- */
    .caption-overlay {
      position: absolute;
      left: 50%;
      top: __CAPTION_ANCHOR_Y__%;
      transform: translate(-50%, -50%);
      width: max-content;
      max-inline-size: 92%;
      pointer-events: none;
      z-index: 8;
      display: flex;
      justify-content: center;
      text-align: center;
      transition: opacity 0.12s ease, top 0.22s ease;
    }
    .caption-overlay.hidden {
      opacity: 0;
      visibility: hidden;
    }
    .caption-box {
      display: inline-flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: baseline;
      gap: 0.16em 0.32em;
      line-height: 1.32;
      font-size: clamp(12px, __CAPTION_FONT_CQI__cqi, 56px);
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .caption-word {
      display: inline-block;
      position: relative;
      padding: 0.04em 0.14em;
      border-radius: 0.22em;
      transition: transform 0.08s ease, background-color 0.08s ease, color 0.08s ease;
    }
    /* Preset 1: Sketchnote Highlighter */
    .caption-overlay.preset-sketchnote .caption-box {
      font-family: "Chalkboard SE", "Bradley Hand", "Comic Sans MS", cursive, sans-serif;
      color: #1E242B;
      background: rgba(255, 253, 248, 0.94);
      border: 2px solid #222831;
      border-radius: 0.36em;
      padding: 0.26em 0.48em;
      box-shadow: 2px 4px 0 rgba(20, 24, 31, 0.16);
    }
    .caption-overlay.preset-sketchnote .caption-word.active {
      color: #0F172A;
      background: var(--cap-accent, #FFE566);
      transform: rotate(-1.3deg) scale(1.03);
      box-shadow: inset 0 -0.1em 0 rgba(30, 36, 43, 0.14);
    }
    /* Preset 2: Classic White on Black */
    .caption-overlay.preset-classic .caption-box {
      font-family: "Helvetica Neue", Arial, -apple-system, sans-serif;
      color: #FFFFFF;
      background: rgba(9, 11, 16, 0.92);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 0.32em;
      padding: 0.26em 0.48em;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.38);
    }
    .caption-overlay.preset-classic .caption-word.active {
      color: #FFE047;
      background: rgba(255, 224, 71, 0.20);
    }
    /* Preset 3: Shorts Bold Pop */
    .caption-overlay.preset-shorts_pop .caption-box {
      font-family: "Arial Rounded MT Bold", "Helvetica Neue", "Arial Black", sans-serif;
      font-weight: 800;
      color: #FFFFFF;
      gap: 0.18em 0.42em;
      text-shadow:
        -2px -2px 0 #111827, 2px -2px 0 #111827,
        -2px  2px 0 #111827, 2px  2px 0 #111827,
         0px  4px 8px rgba(0, 0, 0, 0.45);
    }
    .caption-overlay.preset-shorts_pop .caption-word.active {
      color: #FFE047;
      transform: scale(1.10);
    }

    /* --- Circular Creator Camera Medallion (PiP) Overlay --- */
    .pip-medallion {
      position: absolute;
      left: 16%;
      top: 16%;
      width: 24%;
      aspect-ratio: 1 / 1;
      transform: translate(-50%, -50%) scale(1);
      border-radius: 50%;
      overflow: hidden;
      border: 3px solid rgba(255, 255, 255, 0.96);
      box-shadow: 0 0 0 1.5px rgba(20, 26, 36, 0.45), 0 10px 26px rgba(0, 0, 0, 0.36);
      pointer-events: none;
      z-index: 6;
      opacity: 1;
      transition: opacity 0.22s ease, transform 0.22s cubic-bezier(0.22, 1.15, 0.36, 1), left 0.28s ease, top 0.28s ease, width 0.22s ease;
      background: #0d1117;
    }
    .pip-medallion.hidden {
      opacity: 0;
      transform: translate(-50%, -50%) scale(0.80);
      visibility: hidden;
    }
    .pip-medallion.oval-mode {
      aspect-ratio: auto;
      border-radius: 50%;
    }
    .pip-medallion.panel-mode {
      aspect-ratio: auto;
      transform: none;
      border-radius: 0;
      border: none;
      box-shadow: 0 -2px 18px rgba(0, 0, 0, 0.28);
      transition: opacity 0.24s ease, left 0.28s ease, top 0.28s ease, width 0.24s ease, height 0.24s ease;
    }
    .pip-medallion.panel-mode.hidden {
      opacity: 0;
      transform: none;
      visibility: hidden;
    }
    .pip-medallion.panel-mode.seam-top { border-top: 4px solid rgba(255, 255, 255, 0.96); }
    .pip-medallion.panel-mode.seam-bottom { border-bottom: 4px solid rgba(255, 255, 255, 0.96); }
    .pip-medallion.panel-mode.seam-left { border-left: 4px solid rgba(255, 255, 255, 0.96); }
    .pip-medallion.panel-mode.seam-right { border-right: 4px solid rgba(255, 255, 255, 0.96); }
    .pip-medallion video {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .live-cam-row {
      display: none;
      align-items: center;
      gap: 10px;
      padding: 6px 8px;
      border-radius: 8px;
      background: #121826;
      border: 1px solid var(--border);
    }
    .live-cam-row.visible { display: flex; }
    .live-cam-circle {
      width: 64px;
      height: 64px;
      border-radius: 50%;
      overflow: hidden;
      border: 2px solid rgba(255, 255, 255, 0.9);
      flex-shrink: 0;
      background: #05070a;
    }
    .live-cam-circle video {
      width: 100%;
      height: 100%;
      object-fit: cover;
      transform: scaleX(-1);
      display: block;
    }
    .take-preview video {
      width: 100%;
      max-height: 140px;
      border-radius: 6px;
      background: #000;
      display: none;
    }
    .take-preview video.visible { display: block; }

    /* --- Workspace Split Layout (Settings | Stage | Voice Studio) --- */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      min-block-size: 0;
      min-inline-size: 0;
      position: relative;
      overflow: hidden;
    }
    .workspace.settings-open:not(.studio-open) {
      grid-template-columns: minmax(280px, 320px) minmax(0, 1fr);
    }
    .workspace.studio-open:not(.settings-open) {
      grid-template-columns: minmax(0, 1fr) minmax(350px, 440px);
    }
    .workspace.settings-open.studio-open {
      grid-template-columns: minmax(260px, 300px) minmax(0, 1fr) minmax(340px, 410px);
    }
    /* Prompter Focus Mode (built for Elgato Prompter 1024x600 & reading-first recording) */
    .app.prompter-focus header,
    .app.prompter-focus .controls,
    .app.prompter-focus .settings-drawer {
      display: none !important;
    }
    .app.prompter-focus {
      grid-template-rows: minmax(0, 1fr);
    }
    .app.prompter-focus .workspace.studio-open {
      grid-template-columns: minmax(220px, 32%) minmax(0, 1fr);
    }
    .app.prompter-focus.hide-canvas .workspace.studio-open {
      grid-template-columns: minmax(0, 1fr);
    }
    .app.prompter-focus.hide-canvas .stage-wrap {
      display: none;
    }
    .app.prompter-focus .recorder-box {
      flex-direction: row;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px 10px;
    }
    .app.prompter-focus .mode-tabs {
      flex: 0 0 auto;
    }
    .app.prompter-focus .rec-row {
      flex: 1 1 auto;
    }
    .app.prompter-focus .workspace.studio-open {
      grid-template-columns: minmax(220px, 32%) minmax(0, 1fr);
    }
    .app.prompter-focus.hide-canvas .workspace.studio-open {
      grid-template-columns: minmax(0, 1fr);
    }
    .app.prompter-focus.hide-canvas .stage-wrap {
      display: none;
    }
    .studio-drawer {
      display: none;
      flex-direction: column;
      background: var(--panel);
      border-left: 1px solid var(--border);
      min-block-size: 0;
      overflow: hidden;
    }
    .workspace.studio-open .studio-drawer {
      display: flex;
    }
    .drawer-head {
      padding: 8px 12px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px 8px;
      background: #101520;
      flex-shrink: 0;
    }
    .drawer-head h2 {
      margin: 0;
      font-size: 13px;
      font-weight: 650;
      letter-spacing: 0.01em;
    }
    .server-pill {
      font-size: 10px;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--muted);
      white-space: nowrap;
    }
    .server-pill.online {
      border-color: rgba(63, 185, 80, 0.45);
      background: rgba(63, 185, 80, 0.14);
      color: #7ee787;
    }
    .prompter-toolbar {
      padding: 6px 12px;
      border-bottom: 1px solid var(--border);
      background: #0c1018;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px;
      flex-shrink: 0;
    }
    .prompter-toolbar-group {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      flex-wrap: wrap;
    }
    .prompter-font-val {
      font-size: 11px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      min-width: 30px;
      text-align: center;
    }
    .recorder-box {
      padding: 8px 12px;
      border-bottom: 1px solid var(--border);
      background: #0f141e;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex-shrink: 0;
    }
    .teleprompter-list {
      flex: 1 1 auto;
      min-block-size: 150px;
      overflow-y: auto;
      overscroll-behavior: contain;
      padding: 10px 14px 28px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      --tp-font-size: 15px;
    }
    .app.prompter-focus .teleprompter-list {
      background: #06080c;
      padding: 14px 22px 48px;
      gap: 14px;
    }
    .teleprompter-list.mirrored {
      transform: scaleX(-1);
    }
    .tp-read-text {
      display: none;
      color: #f8fafc;
      font-size: var(--tp-font-size, 22px);
      line-height: 1.42;
      font-weight: 500;
      letter-spacing: 0.005em;
      white-space: pre-wrap;
      padding: 4px 2px;
    }
    .teleprompter-list.read-mode .tp-read-text {
      display: block;
    }
    .teleprompter-list.read-mode .tp-textarea {
      display: none;
    }
    .app.prompter-focus .tp-card {
      background: #0d121c;
      padding: 12px 16px;
    }
    .app.prompter-focus .tp-card.active {
      background: #131e33;
      border-color: #58a6ff;
      box-shadow: 0 0 0 2px rgba(88, 166, 255, 0.40);
    }
    .tp-textarea {
      width: 100%;
      min-height: 68px;
      field-sizing: content;
      resize: vertical;
      border: 1px solid #263147;
      border-radius: 6px;
      background: #0b0f17;
      color: #f0f6fc;
      font-family: inherit;
      font-size: var(--tp-font-size, 15px);
      line-height: 1.46;
      padding: 8px 10px;
    }
    .drawer-footer {
      padding: 8px 12px;
      border-top: 1px solid var(--border);
      background: #101520;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex-shrink: 0;
    }
    /* Responsive tuning for compact / short displays (e.g. Elgato Prompter 1024x600) */
    @media (max-height: 740px) {
      header { padding-block: 5px; gap: 8px; }
      .badge { display: none; }
      .controls { padding-block: 6px; gap: 5px; }
      .stage-wrap { padding: 6px 8px; }
      .workspace.studio-open:not(.settings-open) {
        grid-template-columns: minmax(220px, 38%) minmax(0, 1fr);
      }
      .studio-drawer {
        overflow-y: auto;
      }
      .teleprompter-list {
        min-block-size: 210px;
      }
      .drawer-head, .recorder-box, .prompter-toolbar, .drawer-footer {
        padding: 6px 10px;
      }
    }
    @media (max-width: 1080px) {
      .workspace.settings-open .settings-drawer {
        position: absolute;
        inset: 0 auto 0 0;
        width: min(90vw, 320px);
        z-index: 26;
        box-shadow: 12px 0 36px rgba(0, 0, 0, 0.65);
      }
      .workspace.settings-open:not(.studio-open) {
        grid-template-columns: minmax(0, 1fr);
      }
      .workspace.settings-open.studio-open {
        grid-template-columns: minmax(0, 1fr) minmax(340px, 440px);
      }
    }
    @media (max-width: 900px) {
      .badge { display: none; }
      .workspace.studio-open,
      .workspace.settings-open.studio-open {
        grid-template-columns: minmax(0, 1fr);
      }
      .workspace.studio-open .studio-drawer {
        position: absolute;
        inset: 0 0 0 auto;
        width: min(96vw, 480px);
        z-index: 25;
        box-shadow: -12px 0 36px rgba(0, 0, 0, 0.65);
      }
      .app.prompter-focus .workspace.studio-open .studio-drawer {
        width: 100%;
        inset: 0;
        border-left: 0;
      }
    }
    .mode-tabs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .mode-tab {
      appearance: none;
      border: 0;
      background: var(--panel-2);
      color: var(--muted);
      padding: 6px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .mode-tab.active {
      background: rgba(88, 166, 255, 0.22);
      color: #fff;
    }
    .rec-row {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    button.btn.rec-btn {
      background: #c9372c;
      border-color: #e34935;
      color: #fff;
      font-weight: 650;
    }
    button.btn.rec-btn.recording {
      animation: recPulse 1.1s ease-in-out infinite;
    }
    @keyframes recPulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(227, 73, 53, 0.65); }
      50% { box-shadow: 0 0 0 6px rgba(227, 73, 53, 0); }
    }
    .vu-wrap {
      flex: 1 1 80px;
      height: 10px;
      border-radius: 999px;
      background: #1d2536;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .vu-bar {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3fb950 0%, #d29922 72%, #f85149 95%);
      transition: width 0.05s linear;
    }
    .rec-timer {
      font-variant-numeric: tabular-nums;
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
      min-width: 48px;
      text-align: right;
    }
    .take-preview {
      display: none;
      flex-direction: column;
      gap: 6px;
      padding: 8px;
      border-radius: 8px;
      background: var(--panel-2);
      border: 1px solid var(--border);
    }
    .take-preview.visible { display: flex; }
    .take-preview audio { width: 100%; height: 32px; }
    .tp-card {
      border: 1px solid var(--border);
      border-left: 4px solid var(--tp-accent, #FFE566);
      border-radius: 9px;
      background: #101622;
      padding: 9px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
    }
    .tp-card.active {
      background: #172033;
      border-color: var(--accent);
      border-left-color: var(--tp-accent, #FFE566);
      box-shadow: 0 0 0 1px rgba(88, 166, 255, 0.35);
    }
    .tp-card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      cursor: pointer;
    }
    .tp-title {
      font-size: 12px;
      font-weight: 650;
      color: var(--text);
    }
    .tp-meta {
      font-size: 11px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .tp-note {
      font-size: 11px;
      color: #9bb4d4;
      font-style: italic;
    }
    .tp-textarea:focus {
      outline: 2px solid rgba(88, 166, 255, 0.55);
      border-color: var(--accent);
    }
    .drawer-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    .studio-status {
      font-size: 11px;
      color: var(--muted);
      line-height: 1.4;
      min-height: 16px;
    }
    .studio-status.ok { color: #7ee787; }
    .studio-status.err { color: #ff7b72; }
    select.studio-select {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 8px;
      padding: 5px 10px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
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

    /* --- Big Long-Running Job Progress Modal (native <dialog> + <progress>) --- */
    dialog.job-modal {
      margin: auto;
      padding: 0;
      border: 1px solid #30405c;
      border-radius: 16px;
      background: linear-gradient(180deg, #151c2a 0%, #0f141e 100%);
      color: var(--text);
      width: min(580px, 94vw);
      max-height: 90dvh;
      box-shadow: 0 28px 80px rgba(0, 0, 0, 0.78), 0 0 0 1px rgba(255, 255, 255, 0.06);
      overflow: hidden;
    }
    dialog.job-modal[open] {
      display: flex;
      flex-direction: column;
    }
    dialog.job-modal:modal {
      overscroll-behavior: contain;
    }
    dialog.job-modal::backdrop {
      background: rgba(5, 8, 14, 0.78);
      backdrop-filter: blur(6px);
      overflow: hidden;
      overscroll-behavior: contain;
    }
    .job-modal-head {
      padding: 18px 22px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 14px;
      background: rgba(16, 22, 34, 0.85);
      flex-shrink: 0;
    }
    .job-modal-head-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-inline-size: 0;
    }
    .job-modal-orb {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      flex-shrink: 0;
      display: grid;
      place-items: center;
      background: rgba(88, 166, 255, 0.14);
      border: 1.5px solid rgba(88, 166, 255, 0.45);
      color: var(--accent);
      font-size: 16px;
      font-weight: 700;
    }
    .job-modal-orb.running::after {
      content: "";
      width: 16px;
      height: 16px;
      border-radius: 50%;
      border: 2.5px solid rgba(88, 166, 255, 0.28);
      border-top-color: #58a6ff;
      animation: job-spin 0.8s linear infinite;
    }
    .job-modal-orb.done {
      background: rgba(63, 185, 80, 0.18);
      border-color: rgba(63, 185, 80, 0.55);
      color: #7ee787;
    }
    .job-modal-orb.error {
      background: rgba(248, 81, 73, 0.18);
      border-color: rgba(248, 81, 73, 0.55);
      color: #ff7b72;
    }
    @keyframes job-spin {
      to { transform: rotate(360deg); }
    }
    .job-modal-title-wrap {
      min-inline-size: 0;
    }
    .job-modal-head h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
      letter-spacing: 0.005em;
      line-height: 1.25;
      color: #f3f7fc;
    }
    .job-modal-sub {
      margin-top: 3px;
      font-size: 12px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .job-modal-pct {
      font-size: 22px;
      font-weight: 750;
      font-variant-numeric: tabular-nums;
      color: #79c0ff;
      line-height: 1;
      flex-shrink: 0;
    }
    dialog.job-modal.state-done .job-modal-pct { color: #7ee787; }
    dialog.job-modal.state-error .job-modal-pct { color: #ff7b72; }
    .job-modal-body {
      padding: 16px 22px 18px;
      overflow-y: auto;
      overscroll-behavior: contain;
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-block-size: 0;
    }
    progress.job-progress {
      appearance: none;
      -webkit-appearance: none;
      display: block;
      inline-size: 100%;
      block-size: 12px;
      border: 0 solid;
      border-radius: 999px;
      overflow: clip;
      background-color: #1c2537;
    }
    progress.job-progress::-webkit-progress-bar {
      background-color: #1c2537;
      border-radius: 999px;
    }
    progress.job-progress::-webkit-progress-value {
      background: linear-gradient(90deg, #2f81f7 0%, #58a6ff 60%, #79c0ff 100%);
      border-radius: 999px;
      transition: inline-size 0.25s ease;
    }
    progress.job-progress::-moz-progress-bar {
      background: linear-gradient(90deg, #2f81f7 0%, #58a6ff 60%, #79c0ff 100%);
      border-radius: 999px;
    }
    dialog.job-modal.state-done progress.job-progress::-webkit-progress-value {
      background: linear-gradient(90deg, #2ea043 0%, #3fb950 100%);
    }
    dialog.job-modal.state-done progress.job-progress::-moz-progress-bar {
      background: linear-gradient(90deg, #2ea043 0%, #3fb950 100%);
    }
    dialog.job-modal.state-error progress.job-progress::-webkit-progress-value {
      background: linear-gradient(90deg, #da3633 0%, #f85149 100%);
    }
    dialog.job-modal.state-error progress.job-progress::-moz-progress-bar {
      background: linear-gradient(90deg, #da3633 0%, #f85149 100%);
    }
    .job-steps {
      list-style: none;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .job-step {
      display: grid;
      grid-template-columns: 26px minmax(0, 1fr) auto;
      align-items: start;
      gap: 10px;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid #202a3d;
      background: rgba(13, 18, 28, 0.72);
      transition: border-color 0.2s, background 0.2s;
    }
    .job-step.in_progress {
      border-color: rgba(88, 166, 255, 0.55);
      background: rgba(88, 166, 255, 0.09);
      box-shadow: 0 0 0 1px rgba(88, 166, 255, 0.16);
    }
    .job-step.done {
      border-color: rgba(63, 185, 80, 0.30);
      background: rgba(63, 185, 80, 0.06);
    }
    .job-step.pending {
      opacity: 0.68;
    }
    .job-step.error {
      border-color: rgba(248, 81, 73, 0.55);
      background: rgba(248, 81, 73, 0.10);
    }
    .job-step-icon {
      width: 24px;
      height: 24px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      font-size: 12px;
      font-weight: 700;
      margin-top: 1px;
      border: 1.5px solid #354461;
      color: var(--muted);
      background: #111723;
    }
    .job-step.done .job-step-icon {
      border-color: #3fb950;
      background: rgba(63, 185, 80, 0.22);
      color: #7ee787;
    }
    .job-step.in_progress .job-step-icon {
      border-color: rgba(88, 166, 255, 0.35);
      background: rgba(88, 166, 255, 0.14);
    }
    .job-step.in_progress .job-step-icon::after {
      content: "";
      width: 12px;
      height: 12px;
      border-radius: 50%;
      border: 2px solid rgba(88, 166, 255, 0.28);
      border-top-color: #79c0ff;
      animation: job-spin 0.75s linear infinite;
    }
    .job-step.error .job-step-icon {
      border-color: #f85149;
      background: rgba(248, 81, 73, 0.22);
      color: #ff7b72;
    }
    .job-step-text {
      min-inline-size: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .job-step-title {
      font-size: 13.5px;
      font-weight: 600;
      color: var(--text);
      line-height: 1.3;
    }
    .job-step.pending .job-step-title {
      color: #b4c2d8;
      font-weight: 500;
    }
    .job-step-detail {
      font-size: 11.5px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .job-step.in_progress .job-step-detail {
      color: #9dc8ff;
    }
    .job-step-badge {
      font-size: 10.5px;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid transparent;
      white-space: nowrap;
      align-self: center;
    }
    .job-step.done .job-step-badge {
      color: #7ee787;
      background: rgba(63, 185, 80, 0.14);
      border-color: rgba(63, 185, 80, 0.35);
    }
    .job-step.in_progress .job-step-badge {
      color: #79c0ff;
      background: rgba(88, 166, 255, 0.16);
      border-color: rgba(88, 166, 255, 0.42);
    }
    .job-step.pending .job-step-badge {
      color: var(--muted);
      background: rgba(140, 155, 179, 0.10);
      border-color: rgba(140, 155, 179, 0.22);
    }
    .job-step.error .job-step-badge {
      color: #ff7b72;
      background: rgba(248, 81, 73, 0.16);
      border-color: rgba(248, 81, 73, 0.45);
    }
    .job-modal-status {
      font-size: 12px;
      line-height: 1.45;
      color: var(--muted);
      padding: 9px 12px;
      border-radius: 8px;
      background: #0b0f17;
      border: 1px solid #1f293c;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 110px;
      overflow-y: auto;
    }
    .job-modal-status.ok {
      font-family: inherit;
      font-size: 13px;
      font-weight: 550;
      color: #7ee787;
      background: rgba(63, 185, 80, 0.10);
      border-color: rgba(63, 185, 80, 0.35);
    }
    .job-modal-status.err {
      color: #ff9c94;
      background: rgba(248, 81, 73, 0.10);
      border-color: rgba(248, 81, 73, 0.40);
    }
    .job-modal-foot {
      padding: 12px 22px 16px;
      border-top: 1px solid var(--border);
      background: rgba(16, 22, 34, 0.85);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      flex-shrink: 0;
    }
    .job-modal-foot-note {
      font-size: 11.5px;
      color: var(--muted);
    }
    .job-modal-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    @media (max-height: 660px) {
      .job-modal-head { padding: 12px 16px 10px; }
      .job-modal-body { padding: 12px 16px; gap: 10px; }
      .job-step { padding: 7px 10px; }
      .job-modal-foot { padding: 10px 16px; }
    }
  </style>
</head>
<body>
  <div class="app" id="app-root">
    <header>
      <div class="brand">
        <button class="btn" id="btn-settings" aria-expanded="false" aria-controls="settings-drawer" title="Open Settings panel: Canvas, Audio, Captions, Paper &amp; Fill (S)">⚙ Settings</button>
        <h1>__HEADER_TITLE__</h1>
        <span class="badge" id="stats-badge">__STATS_BADGE__</span>
      </div>
      <div class="toggles">
        <button class="btn" id="btn-studio-drawer" aria-expanded="false" aria-controls="studio-drawer" title="Open Teleprompter &amp; Voice Studio (T)">Studio Voice</button>
        <button class="btn" id="btn-prompter-focus" aria-pressed="false" title="Elgato Prompter Focus Mode: big readable script + compact recorder (P)">Prompter</button>
        <a class="btn" href="../gallery.html" style="text-decoration:none;" title="Browse all sketchnotes">Gallery</a>
      </div>
    </header>

    <div class="workspace" id="workspace">
      <aside class="settings-drawer" id="settings-drawer" aria-label="Studio Settings">
        <div class="drawer-head">
          <h2>Studio Settings</h2>
          <button class="btn" id="btn-settings-close" style="padding:3px 8px;" title="Close Settings (S)">✕</button>
        </div>
        <div class="settings-body">
          <details class="settings-group" open>
            <summary>Canvas &amp; Animation</summary>
            <div class="settings-group-body">
              <div class="setting-chips">
                <button class="btn active" id="btn-zoom" title="Toggle choreographed camera zoom (Z)">Camera: Zoomed</button>
                <button class="btn active" id="btn-layer" title="Toggle Ink Only vs Full Color (L)">Layer: Full Color</button>
                <button class="btn active" id="btn-hand" title="Toggle animated drawing hand &amp; pen swaps (H)">Hand: On</button>
              </div>
            </div>
          </details>

          <details class="settings-group" open>
            <summary>Audio Mix</summary>
            <div class="settings-group-body">
              <div class="mixer-channel">
                <div class="mixer-head">
                  <span class="mixer-name">Voice Recording</span>
                  <button class="btn mixer-toggle" id="btn-vo" aria-pressed="false" title="Mute / unmute voice recording (V)">None</button>
                </div>
                <div class="mixer-controls">
                  <input type="range" class="vol-slider" id="vo-vol-slider" min="0" max="100" value="100" aria-label="Voice recording volume" title="Voice recording volume"/>
                  <span class="mixer-pct" id="vo-vol-val">100%</span>
                </div>
              </div>
              <div class="mixer-channel">
                <div class="mixer-head">
                  <span class="mixer-name">Background Music</span>
                  <button class="btn mixer-toggle" id="btn-music" aria-pressed="false" title="Mute / unmute background music (B)">None</button>
                </div>
                <div class="mixer-controls">
                  <input type="range" class="vol-slider" id="music-vol-slider" min="0" max="100" value="25" aria-label="Background music volume" title="Background music volume"/>
                  <span class="mixer-pct" id="music-vol-val">25%</span>
                </div>
              </div>
              <div class="mixer-channel">
                <div class="mixer-head">
                  <span class="mixer-name">Marker &amp; Pen Sounds</span>
                  <button class="btn mixer-toggle active" id="btn-sound" aria-pressed="true" title="Mute / unmute pen, marker &amp; brush sounds (M)">On</button>
                </div>
                <div class="mixer-controls">
                  <input type="range" class="vol-slider" id="vol-slider" min="0" max="100" value="35" aria-label="Marker and pen sound volume" title="Marker and pen sound volume"/>
                  <span class="mixer-pct" id="vol-val">35%</span>
                </div>
              </div>
              <div class="setting-chips" id="music-controls">
                <label class="btn" for="music-file-input" title="Load local background music (MP3/WAV/OGG)">Load Music</label>
                <input type="file" id="music-file-input" accept="audio/*" hidden/>
                <button class="btn" id="btn-music-clear" title="Clear background music">Clear</button>
                <button class="btn" id="btn-mix-reset" title="Reset Voice, Music &amp; Marker levels to balanced defaults">Reset Mix</button>
                <span id="music-status" style="color:var(--muted);font-size:11px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
              </div>
            </div>
          </details>

          <details class="settings-group" open>
            <summary>Captions &amp; Overlay</summary>
            <div class="settings-group-body">
              <div class="setting-row">
                <span class="setting-label">Caption Style</span>
                <select class="studio-select" id="caption-preset-select" aria-label="Caption preset" title="Switch live caption style (C)">
                  <option value="classic">Classic (White/Black)</option>
                  <option value="sketchnote">Sketchnote</option>
                  <option value="shorts_pop">Shorts Pop</option>
                  <option value="none">Off</option>
                </select>
              </div>
            </div>
          </details>

          <details class="settings-group">
            <summary>Paper &amp; Background</summary>
            <div class="settings-group-body">
              <div class="setting-chips" id="bg-presets">
                <button class="bg-chip" data-bg="#ffffff"><span class="swatch" style="background:#ffffff"></span>White</button>
                <button class="bg-chip" data-bg="#faf3e8"><span class="swatch" style="background:#faf3e8"></span>Warm Cream</button>
                <button class="bg-chip" id="btn-orig-paper" data-bg="__ORIG_PAPER_HEX__"><span class="swatch" style="background:__ORIG_PAPER_HEX__"></span>Original</button>
                <button class="bg-chip" data-bg="#f3f6f9"><span class="swatch" style="background:#f3f6f9"></span>Whiteboard</button>
                <button class="bg-chip" data-bg="#181d26"><span class="swatch" style="background:#181d26"></span>Dark Slate</button>
                <input type="color" id="bg-color-picker" value="__INIT_BG_COLOR__" title="Custom background color"/>
              </div>
              <div class="setting-chips">
                <label class="btn" for="bg-image-input" title="Upload background paper/whiteboard photo">BG Image</label>
                <input type="file" id="bg-image-input" accept="image/*" hidden/>
                <button class="btn" id="btn-bg-clear" title="Clear background image">Clear BG</button>
                <button class="btn" id="btn-bg-multiply" title="Toggle mix-blend-mode:multiply on art layer">Multiply: Off</button>
              </div>
            </div>
          </details>

          <details class="settings-group">
            <summary>Fill &amp; Brush Style</summary>
            <div class="settings-group-body" id="wc-controls">
              <div class="setting-chips">
                <button class="btn" id="btn-fill-style" title="Toggle Barrel Marker vs Watercolor Brush Fill (F)">Style: Marker</button>
                <button class="btn" id="btn-wc-brush" title="Toggle Jagged Loose Brush vs Smooth Edge">Brush: Jagged</button>
              </div>
              <div class="wc-sliders" id="wc-sliders" style="flex-direction:column;align-items:stretch;">
                <label class="wc-ctrl" style="justify-content:space-between;" title="Watercolor wash mottling &amp; pigment rim pooling">Wash <input type="range" id="wc-wash" min="0" max="100" value="90" style="flex:1;margin:0 6px;"/><span id="wc-wash-val">90%</span></label>
                <label class="wc-ctrl" style="justify-content:space-between;" title="Watercolor exterior bleed past ink outlines">Bleed <input type="range" id="wc-bleed" min="0" max="100" value="20" style="flex:1;margin:0 6px;"/><span id="wc-bleed-val">20%</span></label>
                <label class="wc-ctrl" style="justify-content:space-between;" title="Watercolor interior dry-paper skips &amp; gaps">Gaps <input type="range" id="wc-gaps" min="0" max="100" value="30" style="flex:1;margin:0 6px;"/><span id="wc-gaps-val">30%</span></label>
              </div>
            </div>
          </details>
        </div>
      </aside>

      <div class="stage-wrap">
        <div class="canvas-frame">
          __SVG_MARKUP__
          <div class="hud">
            <span class="hud-sec" id="hud-sec">Overview</span>
            <span class="hud-phase" id="hud-phase">Ready</span>
            <span class="hud-pen" id="hud-pen"><span class="pen-dot" id="hud-pen-dot"></span><span id="hud-pen-label">Ready</span></span>
          </div>
          <div class="pip-medallion hidden" id="pip-medallion" aria-hidden="true">
            <video id="pip-video-el" muted playsinline preload="auto"></video>
          </div>
          <div class="caption-overlay hidden" id="caption-overlay" aria-live="off"></div>
        </div>
      </div>

      <aside class="studio-drawer" id="studio-drawer" aria-label="Teleprompter and Voice Studio">
        <div class="drawer-head">
          <h2>Voice Studio &amp; Teleprompter</h2>
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="server-pill" id="server-pill">Standalone</span>
            <button class="btn" id="btn-drawer-prompter" style="padding:3px 8px;" title="Toggle Elgato Prompter Focus Mode (P)">Expand</button>
            <button class="btn" id="btn-drawer-close" style="padding:3px 8px;" title="Close Studio panel (T)">✕</button>
          </div>
        </div>

        <div class="prompter-toolbar" aria-label="Teleprompter readability controls">
          <div class="prompter-toolbar-group">
            <button class="btn" id="btn-tp-readmode" aria-pressed="false" style="padding:3px 8px;" title="Switch between distraction-free Read mode and Edit text mode">Read Mode</button>
            <button class="btn" id="btn-tp-font-down" style="padding:3px 7px;" title="Smaller teleprompter text">A-</button>
            <span class="prompter-font-val" id="tp-font-val">15px</span>
            <button class="btn" id="btn-tp-font-up" style="padding:3px 7px;" title="Larger teleprompter text">A+</button>
          </div>
          <div class="prompter-toolbar-group">
            <button class="btn" id="btn-tp-mirror" aria-pressed="false" style="padding:3px 8px;" title="Flip teleprompter text horizontally for mirror beamsplitters">⇄ Mirror</button>
            <button class="btn" id="btn-tp-hide-canvas" aria-pressed="false" style="padding:3px 8px;display:none;" title="Hide sketchnote preview to use 100% of Elgato screen for script">Full Script</button>
          </div>
        </div>

        <div class="recorder-box">
          <div class="mode-tabs" role="tablist" aria-label="Recording mode">
            <button class="mode-tab active" id="tab-cue-mode" role="tab" aria-selected="true" title="Lock camera to each section card and press Next as you speak">Cue-by-Cue</button>
            <button class="mode-tab" id="tab-free-mode" role="tab" aria-selected="false" title="Record one continuous take while previewing the animation">Free-Flow</button>
          </div>
          <div class="rec-row">
            <button class="btn rec-btn" id="btn-rec-toggle" title="Start or stop studio recording (audio or webcam+audio)">● Record</button>
            <button class="btn" id="btn-cam-toggle" aria-pressed="false" title="Include webcam video alongside mic for circular head medallion">Cam: Off</button>
            <label class="btn" for="cam-mp4-input" title="Load an external video (QuickTime MOV, MP4, WebM — DJI, GoPro, iPhone...)">Load Video</label>
            <input type="file" id="cam-mp4-input" accept=".mov,.mp4,.m4v,.webm,video/quicktime,video/mp4,video/webm,video/*" hidden/>
            <button class="btn" id="btn-rec-next" title="Advance to next script card in Cue-by-Cue mode (N)">Next →</button>
          </div>
          <div class="rec-row">
            <div class="vu-wrap" title="Microphone input level"><div class="vu-bar" id="vu-bar"></div></div>
            <span class="rec-timer" id="rec-timer">00:00.0</span>
            <select class="studio-select" id="cam-mode-select" aria-label="Speaker camera presence mode" title="Prominent split panel at intro & closing CTA, non-overlapping medallion in the middle" style="padding:3px 7px;font-size:11px;">
              <option value="dynamic">Cam: Intro/Outro Split + Medallion</option>
              <option value="always_speaking">Cam: Always (Intro/Outro + Medallion)</option>
              <option value="hook_outro">Cam: Intro + CTA Split Only</option>
              <option value="medallion">Cam: Medallion Only</option>
              <option value="off">Cam: Off</option>
            </select>
          </div>
          <div class="live-cam-row" id="live-cam-row">
            <div class="live-cam-circle"><video id="live-cam-preview" muted autoplay playsinline></video></div>
            <div style="font-size:11px;color:var(--muted);line-height:1.35;">
              <strong style="color:var(--text);display:block;">Webcam Ready (Mirrored)</strong>
              Center your head — auto-cropped into a non-overlapping medallion.
            </div>
          </div>
          <div class="take-preview" id="take-preview">
            <video id="take-video-el" controls playsinline></video>
            <audio id="take-audio-el" controls></audio>
            <div class="drawer-actions">
              <button class="btn primary" id="btn-save-take">Save Take</button>
              <button class="btn" id="btn-download-take">Download</button>
              <button class="btn" id="btn-auto-edit-voice" style="display:none;" title="Remove EN/FR fillers &amp; retakes, track head medallion, re-pace animation, rebuild captions">Auto-Edit &amp; Sync</button>
            </div>
          </div>
        </div>

        <div class="teleprompter-list" id="teleprompter-list"></div>

        <div class="drawer-footer">
          <div class="drawer-actions">
            <button class="btn" id="btn-save-script" title="Save edited script">Save Script</button>
            <select class="studio-select" id="tts-voice-select" aria-label="AI Voice" title="Gemini TTS Voice">
              <option value="Puck">TTS: Puck</option>
              <option value="Kore">TTS: Kore</option>
              <option value="Zephyr">TTS: Zephyr</option>
              <option value="Charon">TTS: Charon</option>
              <option value="Fenrir">TTS: Fenrir</option>
              <option value="Aoede">TTS: Aoede</option>
            </select>
            <button class="btn" id="btn-gen-tts" style="display:none;" title="Synthesize AI voiceover with Gemini TTS and re-sync">Run TTS</button>
            <button class="btn" id="btn-draft-script" style="display:none;" title="Draft a new narration script from the sketchnote">Draft Script</button>
            <button class="btn primary" id="btn-export-mp4" style="display:none;" title="Render 1080p MP4 with current caption preset &amp; audio mix">Export MP4</button>
          </div>
          <div class="studio-status" id="studio-status" aria-live="polite"></div>
        </div>
      </aside>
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

  <dialog id="job-modal" class="job-modal" aria-labelledby="job-modal-title">
    <div class="job-modal-head">
      <div class="job-modal-head-left">
        <div class="job-modal-orb running" id="job-modal-orb" aria-hidden="true"></div>
        <div class="job-modal-title-wrap">
          <h1 id="job-modal-title">Working...</h1>
          <div class="job-modal-sub">
            <span id="job-modal-step-count">Step 1 of 1</span>
            <span id="job-modal-elapsed">00:00</span>
          </div>
        </div>
      </div>
      <div class="job-modal-pct" id="job-modal-pct">0%</div>
    </div>
    <div class="job-modal-body">
      <progress id="job-modal-progress" class="job-progress" max="100" value="0"></progress>
      <ol id="job-modal-steps" class="job-steps"></ol>
      <div id="job-modal-status" class="job-modal-status" role="status" aria-live="polite">Starting studio task...</div>
    </div>
    <div class="job-modal-foot">
      <span class="job-modal-foot-note" id="job-modal-foot-note">Running on local Studio Server</span>
      <div class="job-modal-actions" id="job-modal-actions">
        <button type="button" class="btn" id="btn-job-modal-hide">Run in Background</button>
      </div>
    </div>
  </dialog>

  <audio id="bg-music-el" preload="auto" loop></audio>
  <audio id="vo-audio-el" preload="auto"></audio>

  <script>
    const TIMELINE = __TIMELINE_JSON__;
    const BG_META = __BG_META_JSON__;
    const AUDIO_EVENTS = __AUDIO_EVENTS_JSON__;
    const FILL_CFG = __FILL_CFG_JSON__;
    const WC_SCALE = __WC_CANVAS_SCALE__;
    const MUSIC_META = __MUSIC_META_JSON__;
    const VO_META = __VO_META_JSON__;
    const CAPTIONS_DATA = __CAPTIONS_JSON__;
    const VO_SCRIPT_DATA = __VO_SCRIPT_JSON__;
    const CAMERA_PIP = __CAMERA_PIP_JSON__;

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
    const volValEl = document.getElementById("vol-val");
    const btnMusic = document.getElementById("btn-music");
    const musicVolSlider = document.getElementById("music-vol-slider");
    const musicVolValEl = document.getElementById("music-vol-val");
    const btnVo = document.getElementById("btn-vo");
    const voVolSlider = document.getElementById("vo-vol-slider");
    const voVolValEl = document.getElementById("vo-vol-val");
    const btnMixReset = document.getElementById("btn-mix-reset");
    const voAudioEl = document.getElementById("vo-audio-el");
    const captionOverlayEl = document.getElementById("caption-overlay");
    const captionPresetSelect = document.getElementById("caption-preset-select");
    const appRootEl = document.getElementById("app-root");
    const btnSettings = document.getElementById("btn-settings");
    const btnSettingsClose = document.getElementById("btn-settings-close");
    const workspaceEl = document.getElementById("workspace");
    const btnStudioDrawer = document.getElementById("btn-studio-drawer");
    const btnPrompterFocus = document.getElementById("btn-prompter-focus");
    const btnDrawerPrompter = document.getElementById("btn-drawer-prompter");
    const btnDrawerClose = document.getElementById("btn-drawer-close");
    const btnTpReadMode = document.getElementById("btn-tp-readmode");
    const btnTpFontDown = document.getElementById("btn-tp-font-down");
    const btnTpFontUp = document.getElementById("btn-tp-font-up");
    const tpFontValEl = document.getElementById("tp-font-val");
    const btnTpMirror = document.getElementById("btn-tp-mirror");
    const btnTpHideCanvas = document.getElementById("btn-tp-hide-canvas");
    const serverPillEl = document.getElementById("server-pill");
    const tabCueMode = document.getElementById("tab-cue-mode");
    const tabFreeMode = document.getElementById("tab-free-mode");
    const btnRecToggle = document.getElementById("btn-rec-toggle");
    const btnCamToggle = document.getElementById("btn-cam-toggle");
    const camMp4Input = document.getElementById("cam-mp4-input");
    const camModeSelect = document.getElementById("cam-mode-select");
    const liveCamRowEl = document.getElementById("live-cam-row");
    const liveCamPreviewEl = document.getElementById("live-cam-preview");
    const pipMedallionEl = document.getElementById("pip-medallion");
    const pipVideoEl = document.getElementById("pip-video-el");
    const btnRecNext = document.getElementById("btn-rec-next");
    const vuBarEl = document.getElementById("vu-bar");
    const recTimerEl = document.getElementById("rec-timer");
    const takePreviewEl = document.getElementById("take-preview");
    const takeVideoEl = document.getElementById("take-video-el");
    const takeAudioEl = document.getElementById("take-audio-el");
    const btnSaveTake = document.getElementById("btn-save-take");
    const btnDownloadTake = document.getElementById("btn-download-take");
    const btnAutoEditVoice = document.getElementById("btn-auto-edit-voice");
    const teleprompterListEl = document.getElementById("teleprompter-list");
    const btnSaveScript = document.getElementById("btn-save-script");
    const ttsVoiceSelect = document.getElementById("tts-voice-select");
    const btnGenTts = document.getElementById("btn-gen-tts");
    const btnDraftScript = document.getElementById("btn-draft-script");
    const btnExportMp4 = document.getElementById("btn-export-mp4");
    const studioStatusEl = document.getElementById("studio-status");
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
    let voLoaded = Boolean(VO_META && VO_META.src);
    let voEnabled = Boolean(voLoaded && VO_META.initial_enabled !== false);
    const DEFAULT_VO_VOL = 1.0;
    const DEFAULT_MUSIC_VOL = voLoaded ? 0.25 : (typeof MUSIC_META.initial_music_vol === "number" ? MUSIC_META.initial_music_vol : 0.45);
    const DEFAULT_FOLEY_VOL = voLoaded ? 0.35 : 0.75;
    let soundEnabled = MUSIC_META.initial_foley_enabled !== undefined ? Boolean(MUSIC_META.initial_foley_enabled) : true;
    let soundVolume = DEFAULT_FOLEY_VOL;
    let musicLoaded = Boolean(MUSIC_META.src);
    let musicEnabled = Boolean(MUSIC_META.initial_music_enabled && MUSIC_META.src);
    let musicVolume = DEFAULT_MUSIC_VOL;
    let musicLabel = MUSIC_META.label || "";
    let musicObjectUrl = null;
    let voVolume = DEFAULT_VO_VOL;
    const MIX_STORAGE_KEY = `sketchnote_audio_mix_${TIMELINE.slug || "default"}`;
    try {
      const savedMix = JSON.parse(localStorage.getItem(MIX_STORAGE_KEY) || "null");
      if (savedMix && typeof savedMix === "object") {
        if (typeof savedMix.voVolume === "number") voVolume = Math.max(0, Math.min(1, savedMix.voVolume));
        if (typeof savedMix.musicVolume === "number") musicVolume = Math.max(0, Math.min(1, savedMix.musicVolume));
        if (typeof savedMix.soundVolume === "number") soundVolume = Math.max(0, Math.min(1, savedMix.soundVolume));
        if (typeof savedMix.soundEnabled === "boolean") soundEnabled = savedMix.soundEnabled;
        if (typeof savedMix.musicEnabled === "boolean" && musicLoaded) musicEnabled = savedMix.musicEnabled;
        if (typeof savedMix.voEnabled === "boolean" && voLoaded) voEnabled = savedMix.voEnabled;
      }
    } catch (_) {}
    function saveAudioMixPrefs() {
      try {
        localStorage.setItem(MIX_STORAGE_KEY, JSON.stringify({
          voVolume, musicVolume, soundVolume, voEnabled, musicEnabled, soundEnabled,
        }));
      } catch (_) {}
    }
    let captionPreset = (VO_META && VO_META.caption_preset) ? VO_META.caption_preset : ((CAPTIONS_DATA && CAPTIONS_DATA.cues && CAPTIONS_DATA.cues.length) ? "classic" : "none");
    let lastCapCueIdx = -2;
    let lastCapWordIdx = -2;
    let lastCapPreset = "";
    let serverConnected = false;
    let recMode = "cue"; // "cue" | "free"
    let isRecording = false;
    let recCueIdx = 0;
    let recCueMarkers = [];
    let recBlobUrl = null;
    let recWavBytes = null;
    let recVideoBlob = null;
    let recVideoExt = ".webm";
    let camEnabledForRec = false;
    let liveCamStream = null;
    let camMode = (CAMERA_PIP && CAMERA_PIP.mode) ? CAMERA_PIP.mode : "dynamic";
    let pipLoaded = Boolean(CAMERA_PIP && CAMERA_PIP.src && CAMERA_PIP.segments && CAMERA_PIP.segments.length);
    let lastPipSegIdx = -2;
    let activeTpIdx = -1;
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

      // Ink voice (Preset 02 — Freesound #321138 Acoustic Match: ~1030 Hz barrel/paper cavity + 15kHz silk air)
      const inkSrc = audioCtx.createBufferSource();
      inkSrc.buffer = toothBuf;
      inkSrc.loop = true;
      const inkHp = audioCtx.createBiquadFilter();
      inkHp.type = "highpass";
      inkHp.frequency.value = 230;
      const inkCav = audioCtx.createBiquadFilter();
      inkCav.type = "peaking";
      inkCav.frequency.value = 1030;
      inkCav.Q.value = 3.0;
      inkCav.gain.value = 11.5;
      inkBandFilter = audioCtx.createBiquadFilter();
      inkBandFilter.type = "peaking";
      inkBandFilter.frequency.value = 2100;
      inkBandFilter.Q.value = 2.0;
      inkBandFilter.gain.value = 3.0;
      inkAirFilter = audioCtx.createBiquadFilter();
      inkAirFilter.type = "highshelf";
      inkAirFilter.frequency.value = 2800;
      inkAirFilter.gain.value = -1.5;
      const inkLpf = audioCtx.createBiquadFilter();
      inkLpf.type = "lowpass";
      inkLpf.frequency.value = 15000;
      inkGain = audioCtx.createGain();
      inkGain.gain.value = 0.0;
      inkSrc.connect(inkHp);
      inkHp.connect(inkCav);
      inkCav.connect(inkBandFilter);
      inkBandFilter.connect(inkAirFilter);
      inkAirFilter.connect(inkLpf);
      inkLpf.connect(inkGain);
      inkGain.connect(masterGain);
      inkSrc.start();

      // Fill voice (Marker — open 2-15 kHz felt-sweep canopy + 2.9 kHz felt resonance)
      const fillSrc = audioCtx.createBufferSource();
      fillSrc.buffer = toothBuf;
      fillSrc.loop = true;
      fillSrc.playbackRate.value = 0.94;
      const fillHp = audioCtx.createBiquadFilter();
      fillHp.type = "highpass";
      fillHp.frequency.value = 320;
      const fillLs = audioCtx.createBiquadFilter();
      fillLs.type = "lowshelf";
      fillLs.frequency.value = 1250;
      fillLs.gain.value = -7.0;
      fillBodyFilter = audioCtx.createBiquadFilter();
      fillBodyFilter.type = "peaking";
      fillBodyFilter.frequency.value = 2950;
      fillBodyFilter.Q.value = 1.9;
      fillBodyFilter.gain.value = 6.5;
      fillAirFilter = audioCtx.createBiquadFilter();
      fillAirFilter.type = "peaking";
      fillAirFilter.frequency.value = 7200;
      fillAirFilter.Q.value = 1.1;
      fillAirFilter.gain.value = 2.8;
      const fillLpf = audioCtx.createBiquadFilter();
      fillLpf.type = "lowpass";
      fillLpf.frequency.value = 15200;
      fillGain = audioCtx.createGain();
      fillGain.gain.value = 0.0;
      fillSrc.connect(fillHp);
      fillHp.connect(fillLs);
      fillLs.connect(fillBodyFilter);
      fillBodyFilter.connect(fillAirFilter);
      fillAirFilter.connect(fillLpf);
      fillLpf.connect(fillGain);
      fillGain.connect(masterGain);
      fillSrc.start();

      // Watercolor Brush voice (Preset W2 — Bimodal U-Shaped Paintbrush: 420Hz body + scooped 2.35kHz + 7-16kHz bristle air)
      const wcSrc = audioCtx.createBufferSource();
      wcSrc.buffer = toothBuf;
      wcSrc.loop = true;
      wcSrc.playbackRate.value = 1.04;
      const wcHp = audioCtx.createBiquadFilter();
      wcHp.type = "highpass";
      wcHp.frequency.value = 175;
      const wcLs = audioCtx.createBiquadFilter();
      wcLs.type = "lowshelf";
      wcLs.frequency.value = 920;
      wcLs.gain.value = 3.5;
      wcGlideFilter = audioCtx.createBiquadFilter();
      wcGlideFilter.type = "peaking";
      wcGlideFilter.frequency.value = 420;
      wcGlideFilter.Q.value = 1.1;
      wcGlideFilter.gain.value = 2.8;
      const wcScoop = audioCtx.createBiquadFilter();
      wcScoop.type = "peaking";
      wcScoop.frequency.value = 2350;
      wcScoop.Q.value = 0.90;
      wcScoop.gain.value = -4.2;
      const wcBristle = audioCtx.createBiquadFilter();
      wcBristle.type = "peaking";
      wcBristle.frequency.value = 7000;
      wcBristle.Q.value = 0.90;
      wcBristle.gain.value = 4.2;
      const wcLpf = audioCtx.createBiquadFilter();
      wcLpf.type = "lowpass";
      wcLpf.frequency.value = 16500;
      wcGain = audioCtx.createGain();
      wcGain.gain.value = 0.0;
      wcSrc.connect(wcHp);
      wcHp.connect(wcLs);
      wcLs.connect(wcGlideFilter);
      wcGlideFilter.connect(wcScoop);
      wcScoop.connect(wcBristle);
      wcBristle.connect(wcLpf);
      wcLpf.connect(wcGain);
      wcGain.connect(masterGain);
      wcSrc.start();
    }

    function isVoiceSpeakingAt(t) {
      if (!voLoaded || !voEnabled || !CAPTIONS_DATA || !CAPTIONS_DATA.cues || !CAPTIONS_DATA.cues.length) {
        return false;
      }
      const cues = CAPTIONS_DATA.cues;
      for (let i = 0; i < cues.length; i++) {
        const c = cues[i];
        if (t >= c.start_s - 0.06 && t <= c.end_s + 0.24) return true;
        if (c.start_s > t + 0.3) break;
      }
      return false;
    }

    function syncVoiceUI() {
      if (btnVo) {
        btnVo.disabled = !voLoaded;
        const on = voLoaded && voEnabled;
        btnVo.textContent = !voLoaded ? "None" : (on ? "On" : "Muted");
        btnVo.classList.toggle("active", on);
        btnVo.setAttribute("aria-pressed", on ? "true" : "false");
      }
      const voPct = Math.round(voVolume * 100);
      if (voVolSlider) {
        voVolSlider.value = String(voPct);
        voVolSlider.disabled = !voLoaded;
      }
      if (voVolValEl) voVolValEl.textContent = voLoaded && voEnabled ? `${voPct}%` : (voLoaded ? "Muted" : "—");
      if (captionPresetSelect) {
        captionPresetSelect.value = captionPreset;
        const hasCues = Boolean(CAPTIONS_DATA && CAPTIONS_DATA.cues && CAPTIONS_DATA.cues.length);
        captionPresetSelect.disabled = !hasCues;
      }
    }

    let smoothedMusicVol = null;

    function syncVoicePlayback(forceSeek = false) {
      if (!voAudioEl) return;
      voAudioEl.volume = Math.max(0, Math.min(1, voVolume));
      if (isPlaying && voEnabled && voLoaded && !dragging && !isRecording && currentTime < TOTAL_DUR - 1e-3) {
        try {
          voAudioEl.playbackRate = Math.max(0.5, Math.min(4.0, speed));
        } catch (_) {}
        const dur = voAudioEl.duration;
        const target = (Number.isFinite(dur) && dur > 0) ? Math.min(dur - 0.01, currentTime) : currentTime;
        // Only seek on explicit user seek or large desync — never yank audio mid-sentence
        if (forceSeek || voAudioEl.paused || Math.abs(voAudioEl.currentTime - target) > 0.65) {
          try {
            voAudioEl.currentTime = Math.max(0, target);
          } catch (_) {}
        }
        if (voAudioEl.paused) {
          voAudioEl.play().catch(() => {});
        }
      } else if (!voAudioEl.paused) {
        voAudioEl.pause();
      }
    }

    function syncMusicUI() {
      syncVoiceUI();
      btnSound.textContent = soundEnabled ? "On" : "Muted";
      btnSound.classList.toggle("active", soundEnabled);
      btnSound.setAttribute("aria-pressed", soundEnabled ? "true" : "false");
      const foleyPct = Math.round(soundVolume * 100);
      if (volSlider) volSlider.value = String(foleyPct);
      if (volValEl) volValEl.textContent = soundEnabled ? `${foleyPct}%` : "Muted";
      if (btnMusic) {
        btnMusic.disabled = !musicLoaded;
        const on = musicLoaded && musicEnabled;
        btnMusic.textContent = !musicLoaded ? "None" : (on ? "On" : "Muted");
        btnMusic.classList.toggle("active", on);
        btnMusic.setAttribute("aria-pressed", on ? "true" : "false");
      }
      const musPct = Math.round(musicVolume * 100);
      if (musicVolSlider) {
        musicVolSlider.value = String(musPct);
        musicVolSlider.disabled = !musicLoaded;
      }
      if (musicVolValEl) musicVolValEl.textContent = musicLoaded && musicEnabled ? `${musPct}%` : (musicLoaded ? "Muted" : "—");
      if (musicStatusEl) {
        musicStatusEl.textContent = musicLoaded ? (musicLabel || "Loaded") : "No music loaded";
        musicStatusEl.title = MUSIC_META.prompt || musicLabel || "";
      }
    }

    function syncPipPlayback(forceSeek = false) {
      if (!pipVideoEl || !pipLoaded) return;
      const showPip = camMode !== "off";
      if (isPlaying && showPip && !dragging && !isRecording && currentTime < TOTAL_DUR - 1e-3) {
        try {
          pipVideoEl.playbackRate = Math.max(0.5, Math.min(4.0, speed));
        } catch (_) {}
        const dur = pipVideoEl.duration;
        const target = (Number.isFinite(dur) && dur > 0) ? Math.min(dur - 0.02, currentTime) : currentTime;
        if (forceSeek || pipVideoEl.paused || Math.abs(pipVideoEl.currentTime - target) > 0.25) {
          try {
            pipVideoEl.currentTime = Math.max(0, target);
          } catch (_) {}
        }
        if (pipVideoEl.paused) {
          pipVideoEl.play().catch(() => {});
        }
      } else {
        if (!pipVideoEl.paused) pipVideoEl.pause();
        if (forceSeek && showPip && !isRecording) {
          try {
            const dur = pipVideoEl.duration;
            const target = (Number.isFinite(dur) && dur > 0) ? Math.min(dur - 0.02, currentTime) : currentTime;
            pipVideoEl.currentTime = Math.max(0, target);
          } catch (_) {}
        }
      }
    }

    function renderPipAt(t) {
      if (!pipMedallionEl) return;
      if (!pipLoaded || camMode === "off") {
        if (!pipMedallionEl.classList.contains("hidden")) pipMedallionEl.classList.add("hidden");
        lastPipSegIdx = -1;
        return;
      }
      const segs = CAMERA_PIP.segments || [];
      let hit = -1;
      for (let i = 0; i < segs.length; i++) {
        if (t >= segs[i].t_start && t <= segs[i].t_end) {
          hit = i;
          break;
        }
        if (segs[i].t_start > t + 0.1) break;
      }
      if (hit < 0) {
        if (!pipMedallionEl.classList.contains("hidden")) pipMedallionEl.classList.add("hidden");
        const hudEl = document.querySelector(".hud");
        if (hudEl) hudEl.style.opacity = "";
        lastPipSegIdx = -1;
        return;
      }
      if (hit !== lastPipSegIdx) {
        const seg = segs[hit];
        const hudEl = document.querySelector(".hud");
        if (seg.shape === "panel") {
          const x0 = Number(seg.x0_frac || 0);
          const y0 = Number(seg.y0_frac || 0);
          const x1 = Number(seg.x1_frac || 1);
          const y1 = Number(seg.y1_frac || 1);
          pipMedallionEl.className = "pip-medallion panel-mode";
          if (y0 > 0.01) pipMedallionEl.classList.add("seam-top");
          else if (y1 < 0.99) pipMedallionEl.classList.add("seam-bottom");
          if (x0 > 0.01) pipMedallionEl.classList.add("seam-left");
          else if (x1 < 0.99) pipMedallionEl.classList.add("seam-right");
          pipMedallionEl.style.left = `${(x0 * 100).toFixed(2)}%`;
          pipMedallionEl.style.top = `${(y0 * 100).toFixed(2)}%`;
          pipMedallionEl.style.width = `${((x1 - x0) * 100).toFixed(2)}%`;
          pipMedallionEl.style.height = `${((y1 - y0) * 100).toFixed(2)}%`;
          if (hudEl) hudEl.style.opacity = (y0 < 0.13) ? "0" : "";
        } else if (seg.shape === "oval") {
          const wF = Number(seg.width_w_frac || seg.diameter_w_frac || 0.28);
          const hF = Number(seg.height_h_frac || wF);
          pipMedallionEl.className = "pip-medallion oval-mode";
          pipMedallionEl.style.left = `${(seg.cx_frac * 100).toFixed(2)}%`;
          pipMedallionEl.style.top = `${(seg.cy_frac * 100).toFixed(2)}%`;
          pipMedallionEl.style.width = `${(wF * 100).toFixed(2)}%`;
          pipMedallionEl.style.height = `${(hF * 100).toFixed(2)}%`;
          const topEdge = seg.cy_frac - 0.5 * hF;
          if (hudEl) hudEl.style.opacity = (topEdge < 0.13) ? "0" : "";
        } else {
          pipMedallionEl.className = "pip-medallion";
          pipMedallionEl.style.left = `${(seg.cx_frac * 100).toFixed(2)}%`;
          pipMedallionEl.style.top = `${(seg.cy_frac * 100).toFixed(2)}%`;
          pipMedallionEl.style.width = `${(seg.diameter_w_frac * 100).toFixed(2)}%`;
          pipMedallionEl.style.height = "";
          // Fade HUD badge out cleanly if medallion enters the top HUD zone so they never overlap
          const outMeta = TIMELINE.output || TIMELINE.canvas || {};
          const frameAr = (Number(outMeta.width) || 1080) / Math.max(1, Number(outMeta.height) || 1920);
          const topEdge = seg.cy_frac - 0.5 * seg.diameter_w_frac * frameAr;
          if (hudEl) hudEl.style.opacity = (topEdge < 0.13) ? "0" : "";
        }
        lastPipSegIdx = hit;
      }
      if (!isPlaying && pipVideoEl && Math.abs((pipVideoEl.currentTime || 0) - t) > 0.12) {
        try { pipVideoEl.currentTime = Math.max(0, t); } catch (_) {}
      }
    }

    function syncMusicPlayback(forceSeek = false) {
      syncVoicePlayback(forceSeek);
      syncPipPlayback(forceSeek);
      if (!bgMusicEl) return;
      // Independent, continuous background music: direct 1:1 user slider level, smooth volume slew,
      // natural 1.0x tempo (never sped up/cut), and never forcibly sought during normal playback.
      const targetVol = Math.max(0, Math.min(1, musicVolume));
      if (smoothedMusicVol === null || forceSeek) {
        smoothedMusicVol = targetVol;
      } else {
        smoothedMusicVol += (targetVol - smoothedMusicVol) * 0.16;
      }
      bgMusicEl.volume = Math.max(0, Math.min(1, smoothedMusicVol));
      if (isPlaying && musicEnabled && musicLoaded && !dragging && !isRecording && currentTime < TOTAL_DUR - 1e-3) {
        if (bgMusicEl.playbackRate !== 1.0) {
          try { bgMusicEl.playbackRate = 1.0; } catch (_) {}
        }
        const dur = bgMusicEl.duration;
        const target = (Number.isFinite(dur) && dur > 0) ? (currentTime % dur) : currentTime;
        if (forceSeek) {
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
    if (voAudioEl && VO_META && VO_META.src) {
      voAudioEl.src = VO_META.src;
    }
    if (pipVideoEl && CAMERA_PIP && CAMERA_PIP.src) {
      pipVideoEl.src = CAMERA_PIP.src;
    }
    if (camModeSelect) {
      camModeSelect.value = camMode;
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
      if (!isPlaying || !soundEnabled || dragging || isRecording || t <= 0 || t >= TOTAL_DUR) {
        silenceAudio();
        return;
      }
      const now = audioCtx.currentTime;
      // Direct 1:1 independent marker/pen sound slider gain
      masterGain.gain.setTargetAtTime(soundVolume * 0.65, now, 0.06);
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
        if (inkAirFilter) inkAirFilter.gain.setTargetAtTime(-5.0 + 8.5 * Math.min(1.0, env), now, 0.022);
        inkGain.gain.setTargetAtTime(0.20 * env, now, 0.022);
        fillGain.gain.setTargetAtTime(0.0, now, 0.020);
        if (wcGain) wcGain.gain.setTargetAtTime(0.0, now, 0.025);
      } else if (fillCfg.style === "watercolor" && wcGain && wcGlideFilter) {
        const wcFc = ev.is_push ? (320 + 260 * u) : (560 - 220 * u);
        wcGlideFilter.frequency.setTargetAtTime(wcFc, now, 0.045);
        wcGain.gain.setTargetAtTime(0.14 * env, now, 0.055);
        fillGain.gain.setTargetAtTime(0.0, now, 0.020);
        inkGain.gain.setTargetAtTime(0.0, now, 0.020);
      } else {
        fillBodyFilter.frequency.setTargetAtTime(ev.is_push ? 3050 : 2600, now, 0.025);
        fillAirFilter.frequency.setTargetAtTime(ev.is_push ? 7400 : 6600, now, 0.025);
        fillGain.gain.setTargetAtTime(0.24 * env, now, 0.032);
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
      renderPipAt(t);
      renderCaptionAt(t);
      syncTeleprompterHighlight(t);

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
          syncMusicPlayback(true);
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
          syncMusicPlayback(true);
        });
        pillsWrap.appendChild(btn);
      });
    }

    function togglePlay(forceState) {
      isPlaying = typeof forceState === "boolean" ? forceState : !isPlaying;
      if (isPlaying) {
        if (soundEnabled && !isRecording) ensureAudio();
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
      saveAudioMixPrefs();
      if (soundEnabled && isPlaying) ensureAudio();
      else silenceAudio();
    });
    volSlider.addEventListener("input", (e) => {
      soundVolume = parseFloat(e.target.value) / 100.0;
      if (!soundEnabled && soundVolume > 0) soundEnabled = true;
      syncMusicUI();
      saveAudioMixPrefs();
      if (masterGain && audioCtx && soundEnabled) {
        masterGain.gain.setTargetAtTime(soundVolume * 0.65, audioCtx.currentTime, 0.04);
      }
    });
    if (btnMusic) {
      btnMusic.addEventListener("click", () => {
        if (!musicLoaded) return;
        musicEnabled = !musicEnabled;
        syncMusicUI();
        saveAudioMixPrefs();
        syncMusicPlayback(musicEnabled);
      });
    }
    if (musicVolSlider) {
      musicVolSlider.addEventListener("input", (e) => {
        musicVolume = parseFloat(e.target.value) / 100.0;
        if (!musicEnabled && musicLoaded && musicVolume > 0) {
          musicEnabled = true;
          syncMusicPlayback(false);
        }
        smoothedMusicVol = Math.max(0, Math.min(1, musicVolume));
        if (bgMusicEl) bgMusicEl.volume = smoothedMusicVol;
        syncMusicUI();
        saveAudioMixPrefs();
      });
    }
    if (btnMixReset) {
      btnMixReset.addEventListener("click", () => {
        voVolume = DEFAULT_VO_VOL;
        musicVolume = DEFAULT_MUSIC_VOL;
        soundVolume = DEFAULT_FOLEY_VOL;
        if (voLoaded) voEnabled = true;
        if (musicLoaded) musicEnabled = true;
        soundEnabled = true;
        smoothedMusicVol = musicVolume;
        if (voAudioEl) voAudioEl.volume = voVolume;
        if (bgMusicEl) bgMusicEl.volume = musicVolume;
        if (masterGain && audioCtx) masterGain.gain.setTargetAtTime(soundVolume * 0.65, audioCtx.currentTime, 0.04);
        syncMusicUI();
        saveAudioMixPrefs();
        syncMusicPlayback(false);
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
      } else if (e.key === "v" || e.key === "V") {
        if (btnVo && !btnVo.disabled) btnVo.click();
      } else if (e.key === "c" || e.key === "C") {
        if (captionPresetSelect && !captionPresetSelect.disabled) {
          const order = ["sketchnote", "classic", "shorts_pop", "none"];
          const next = order[(order.indexOf(captionPreset) + 1) % order.length];
          captionPreset = next;
          captionPresetSelect.value = next;
          lastCapPreset = "";
          renderCaptionAt(currentTime);
        }
      } else if (e.key === "s" || e.key === "S") {
        if (btnSettings) btnSettings.click();
      } else if (e.key === "t" || e.key === "T") {
        if (btnStudioDrawer) btnStudioDrawer.click();
      } else if (e.key === "p" || e.key === "P") {
        if (btnPrompterFocus) btnPrompterFocus.click();
      } else if ((e.key === "n" || e.key === "N") && recMode === "cue") {
        e.preventDefault();
        advanceCueRecording();
      } else if (e.key === "ArrowLeft") {
        renderAt(currentTime - 1.5);
        syncMusicPlayback(true);
      } else if (e.key === "ArrowRight") {
        renderAt(currentTime + 1.5);
        syncMusicPlayback(true);
      }
    });

    // --- Live Word-Highlighted Caption Overlay Engine ---
    function renderCaptionAt(t) {
      if (!captionOverlayEl) return;
      const cues = (CAPTIONS_DATA && CAPTIONS_DATA.cues) ? CAPTIONS_DATA.cues : [];
      if (captionPreset === "none" || !cues.length) {
        if (!captionOverlayEl.classList.contains("hidden")) {
          captionOverlayEl.classList.add("hidden");
        }
        lastCapCueIdx = -1;
        lastCapWordIdx = -1;
        return;
      }

      let hitCue = -1;
      let hitWord = -1;
      for (let i = 0; i < cues.length; i++) {
        const c = cues[i];
        if (t >= c.start_s - 0.04 && t <= c.end_s + 0.14) {
          hitCue = i;
          const ws = c.words || [];
          hitWord = 0;
          for (let wi = 0; wi < ws.length; wi++) {
            if (t >= ws[wi].start_s - 0.025) hitWord = wi;
          }
          break;
        }
        if (c.start_s > t + 0.25) break;
      }

      if (hitCue < 0) {
        if (!captionOverlayEl.classList.contains("hidden")) {
          captionOverlayEl.classList.add("hidden");
        }
        lastCapCueIdx = -1;
        lastCapWordIdx = -1;
        return;
      }

      if (hitCue === lastCapCueIdx && hitWord === lastCapWordIdx && captionPreset === lastCapPreset) {
        return;
      }

      const cue = cues[hitCue];
      const accent = cue.accent_color || "#FFE566";
      captionOverlayEl.className = `caption-overlay preset-${captionPreset}`;
      captionOverlayEl.style.setProperty("--cap-accent", accent);
      let anchorYFrac = (typeof cue.anchor_y_frac === "number")
        ? cue.anchor_y_frac
        : (__CAPTION_ANCHOR_Y__ / 100.0);
      // Guarantee live captions never overlap an active human speaker's face_box_frac
      if (pipLoaded && camMode !== "off" && CAMERA_PIP && Array.isArray(CAMERA_PIP.segments)) {
        const activeFaces = CAMERA_PIP.segments
          .filter((seg) => seg.face_box_frac && t >= seg.t_start - 0.05 && t <= seg.t_end + 0.15)
          .map((seg) => seg.face_box_frac);
        if (activeFaces.length) {
          const capHalfH = 0.062;
          const pad = 0.022;
          const clears = (y) => activeFaces.every((fb) => (y + capHalfH + pad <= fb[1]) || (y - capHalfH - pad >= fb[3]));
          if (!clears(anchorYFrac)) {
            const cands = [0.855, 0.455, 0.135, 0.895, 0.105];
            activeFaces.forEach((fb) => {
              cands.push(fb[3] + capHalfH + pad + 0.008);
              cands.push(fb[1] - capHalfH - pad - 0.008);
            });
            const safe = cands
              .map((y) => Math.max(0.095, Math.min(0.90, y)))
              .filter(clears)
              .sort((a, b) => Math.abs(a - anchorYFrac) - Math.abs(b - anchorYFrac));
            if (safe.length) anchorYFrac = safe[0];
          }
        }
      }
      captionOverlayEl.style.top = `${(anchorYFrac * 100).toFixed(2)}%`;

      if (hitCue !== lastCapCueIdx || captionPreset !== lastCapPreset) {
        const box = document.createElement("div");
        box.className = "caption-box";
        (cue.words || []).forEach((w, wi) => {
          const sp = document.createElement("span");
          sp.className = "caption-word" + (wi === hitWord ? " active" : "");
          sp.textContent = w.word;
          box.appendChild(sp);
        });
        captionOverlayEl.replaceChildren(box);
      } else {
        const spans = captionOverlayEl.querySelectorAll(".caption-word");
        spans.forEach((sp, wi) => sp.classList.toggle("active", wi === hitWord));
      }

      lastCapCueIdx = hitCue;
      lastCapWordIdx = hitWord;
      lastCapPreset = captionPreset;
    }

    // --- Voice & Caption Control Listeners ---
    if (btnVo) {
      btnVo.addEventListener("click", () => {
        if (!voLoaded) return;
        voEnabled = !voEnabled;
        syncVoiceUI();
        saveAudioMixPrefs();
        syncMusicPlayback(false);
      });
    }
    if (voVolSlider) {
      voVolSlider.addEventListener("input", (e) => {
        voVolume = parseFloat(e.target.value) / 100.0;
        if (!voEnabled && voLoaded && voVolume > 0) {
          voEnabled = true;
          syncVoicePlayback(false);
        }
        if (voAudioEl) voAudioEl.volume = Math.max(0, Math.min(1, voVolume));
        syncVoiceUI();
        saveAudioMixPrefs();
      });
    }
    if (captionPresetSelect) {
      captionPresetSelect.addEventListener("change", (e) => {
        captionPreset = e.target.value;
        lastCapPreset = "";
        renderCaptionAt(currentTime);
      });
    }

    // --- Teleprompter & 48kHz Mic Recorder Studio Drawer ---
    function setStudioStatus(msg, cls = "") {
      if (!studioStatusEl) return;
      studioStatusEl.textContent = msg;
      studioStatusEl.className = "studio-status" + (cls ? ` ${cls}` : "");
    }

    let prompterFocus = false;
    let tpReadMode = false;
    let tpFontSize = 15;
    let tpMirrored = false;
    let tpHideCanvas = false;

    function applyPrompterUI() {
      if (teleprompterListEl) {
        teleprompterListEl.style.setProperty("--tp-font-size", `${tpFontSize}px`);
        teleprompterListEl.classList.toggle("read-mode", tpReadMode);
        teleprompterListEl.classList.toggle("mirrored", tpMirrored);
      }
      if (tpFontValEl) tpFontValEl.textContent = `${tpFontSize}px`;
      if (btnTpReadMode) {
        btnTpReadMode.textContent = tpReadMode ? "Edit Text" : "Read Mode";
        btnTpReadMode.classList.toggle("active", tpReadMode);
        btnTpReadMode.setAttribute("aria-pressed", tpReadMode ? "true" : "false");
      }
      if (btnTpMirror) {
        btnTpMirror.classList.toggle("active", tpMirrored);
        btnTpMirror.setAttribute("aria-pressed", tpMirrored ? "true" : "false");
      }
      if (btnTpHideCanvas) {
        btnTpHideCanvas.style.display = prompterFocus ? "inline-flex" : "none";
        btnTpHideCanvas.classList.toggle("active", tpHideCanvas);
        btnTpHideCanvas.textContent = tpHideCanvas ? "Show Canvas" : "Full Script";
        btnTpHideCanvas.setAttribute("aria-pressed", tpHideCanvas ? "true" : "false");
      }
      if (appRootEl) {
        appRootEl.classList.toggle("prompter-focus", prompterFocus);
        appRootEl.classList.toggle("hide-canvas", prompterFocus && tpHideCanvas);
      }
      if (btnPrompterFocus) {
        btnPrompterFocus.classList.toggle("active", prompterFocus);
        btnPrompterFocus.textContent = prompterFocus ? "Exit Prompter" : "Prompter";
        btnPrompterFocus.setAttribute("aria-pressed", prompterFocus ? "true" : "false");
      }
      if (btnDrawerPrompter) {
        btnDrawerPrompter.classList.toggle("active", prompterFocus);
        btnDrawerPrompter.textContent = prompterFocus ? "Normal" : "Expand";
      }
    }

    function toggleSettingsDrawer(force) {
      if (!workspaceEl || !btnSettings) return;
      const open = typeof force === "boolean" ? force : !workspaceEl.classList.contains("settings-open");
      workspaceEl.classList.toggle("settings-open", open);
      btnSettings.classList.toggle("active", open);
      btnSettings.setAttribute("aria-expanded", open ? "true" : "false");
    }
    if (btnSettings) btnSettings.addEventListener("click", () => toggleSettingsDrawer());
    if (btnSettingsClose) btnSettingsClose.addEventListener("click", () => toggleSettingsDrawer(false));

    function toggleStudioDrawer(force) {
      if (!workspaceEl || !btnStudioDrawer) return;
      const open = typeof force === "boolean" ? force : !workspaceEl.classList.contains("studio-open");
      workspaceEl.classList.toggle("studio-open", open);
      btnStudioDrawer.classList.toggle("active", open);
      btnStudioDrawer.setAttribute("aria-expanded", open ? "true" : "false");
      if (!open && prompterFocus) {
        prompterFocus = false;
        applyPrompterUI();
      }
    }
    function togglePrompterFocus(force) {
      const next = typeof force === "boolean" ? force : !prompterFocus;
      prompterFocus = next;
      if (prompterFocus) {
        toggleStudioDrawer(true);
        tpReadMode = true;
        if (tpFontSize < 24) tpFontSize = 26;
      } else {
        tpHideCanvas = false;
        if (tpFontSize > 18) tpFontSize = 15;
        tpReadMode = false;
      }
      applyPrompterUI();
    }
    if (btnStudioDrawer) btnStudioDrawer.addEventListener("click", () => toggleStudioDrawer());
    if (btnDrawerClose) btnDrawerClose.addEventListener("click", () => toggleStudioDrawer(false));
    if (btnPrompterFocus) btnPrompterFocus.addEventListener("click", () => togglePrompterFocus());
    if (btnDrawerPrompter) btnDrawerPrompter.addEventListener("click", () => togglePrompterFocus());
    if (btnTpReadMode) {
      btnTpReadMode.addEventListener("click", () => {
        tpReadMode = !tpReadMode;
        applyPrompterUI();
      });
    }
    if (btnTpFontDown) {
      btnTpFontDown.addEventListener("click", () => {
        tpFontSize = Math.max(13, tpFontSize - 3);
        applyPrompterUI();
      });
    }
    if (btnTpFontUp) {
      btnTpFontUp.addEventListener("click", () => {
        tpFontSize = Math.min(46, tpFontSize + 3);
        applyPrompterUI();
      });
    }
    if (btnTpMirror) {
      btnTpMirror.addEventListener("click", () => {
        tpMirrored = !tpMirrored;
        applyPrompterUI();
      });
    }
    if (btnTpHideCanvas) {
      btnTpHideCanvas.addEventListener("click", () => {
        tpHideCanvas = !tpHideCanvas;
        applyPrompterUI();
      });
    }
    applyPrompterUI();

    // Build editable Teleprompter cards
    const tpStateSections = (VO_SCRIPT_DATA && VO_SCRIPT_DATA.sections && VO_SCRIPT_DATA.sections.length)
      ? VO_SCRIPT_DATA.sections.map((s) => Object.assign({}, s))
      : (TIMELINE.sections || []).map((s, idx) => ({
          order: s.order || idx + 1,
          id: s.id,
          title: s.title || s.id,
          accent_color: ["#FFE566", "#FFCCD5", "#BDE0FE", "#C7F2D0", "#E2CFEA", "#FFD6A5"][idx % 6],
          text: "",
          delivery_note: "",
          emphasis_words: [],
        }));

    function estimateSecDur(txt) {
      const wc = (txt || "").trim() ? (txt.trim().split(/\\s+/).length) : 0;
      return wc ? (wc / 2.45) : 0;
    }

    function renderTeleprompterCards() {
      if (!teleprompterListEl) return;
      teleprompterListEl.replaceChildren();
      tpStateSections.forEach((sec, idx) => {
        const card = document.createElement("div");
        card.className = "tp-card";
        card.dataset.secId = sec.id;
        card.dataset.secIdx = String(idx);
        card.style.setProperty("--tp-accent", sec.accent_color || "#FFE566");

        const head = document.createElement("div");
        head.className = "tp-card-head";
        const titleEl = document.createElement("span");
        titleEl.className = "tp-title";
        titleEl.textContent = `${sec.order || idx + 1}. ${sec.title || sec.id}`;
        const metaEl = document.createElement("span");
        metaEl.className = "tp-meta";
        const updateMeta = (val) => {
          const wc = val.trim() ? val.trim().split(/\\s+/).length : 0;
          metaEl.textContent = `${wc}w · ~${estimateSecDur(val).toFixed(1)}s`;
        };
        updateMeta(sec.text || "");
        head.append(titleEl, metaEl);
        head.addEventListener("click", () => {
          jumpCameraToSectionCard(idx);
        });
        card.appendChild(head);

        if (sec.delivery_note) {
          const note = document.createElement("div");
          note.className = "tp-note";
          note.textContent = sec.delivery_note;
          card.appendChild(note);
        }

        const readEl = document.createElement("div");
        readEl.className = "tp-read-text";
        readEl.textContent = sec.text || "(No script for this section)";
        readEl.addEventListener("click", () => jumpCameraToSectionCard(idx));
        card.appendChild(readEl);

        const ta = document.createElement("textarea");
        ta.className = "tp-textarea";
        ta.value = sec.text || "";
        ta.placeholder = "Type spoken narration for this section...";
        ta.setAttribute("aria-label", `Script for ${sec.title || sec.id}`);
        const autoGrow = () => {
          if (!CSS.supports || !CSS.supports("field-sizing", "content")) {
            ta.style.height = "auto";
            ta.style.height = `${Math.max(68, ta.scrollHeight + 4)}px`;
          }
        };
        ta.addEventListener("input", () => {
          sec.text = ta.value;
          readEl.textContent = ta.value || "(No script for this section)";
          updateMeta(ta.value);
          autoGrow();
        });
        card.appendChild(ta);
        teleprompterListEl.appendChild(card);
        requestAnimationFrame(autoGrow);
      });
    }

    function jumpCameraToSectionCard(idx) {
      const tlSec = (TIMELINE.sections || [])[idx];
      if (!tlSec) return;
      // Show the section cleanly drawn (at t_fill_end / t_end) when rehearsing or recording Cue-by-Cue
      const targetT = Math.min(TOTAL_DUR, Math.max(tlSec.t_ink_start, (tlSec.t_fill_end || tlSec.t_end || tlSec.t_ink_end) - 0.05));
      if (isPlaying) togglePlay(false);
      renderAt(targetT);
      highlightTeleprompterCard(idx, true);
    }

    function highlightTeleprompterCard(idx, scrollInto) {
      if (idx === activeTpIdx || !teleprompterListEl) return;
      activeTpIdx = idx;
      const cards = teleprompterListEl.querySelectorAll(".tp-card");
      cards.forEach((c, i) => {
        const isAct = (i === idx);
        c.classList.toggle("active", isAct);
        if (isAct && scrollInto) {
          c.scrollIntoView({ block: "center", behavior: "smooth" });
        }
      });
      syncCueModeUI();
    }

    function syncTeleprompterHighlight(t) {
      if (isRecording && recMode === "cue") return;
      const secs = TIMELINE.sections || [];
      let hit = -1;
      for (let i = 0; i < secs.length; i++) {
        if (t >= secs[i].t_zoom_in && t <= secs[i].t_end) {
          hit = i;
          break;
        }
      }
      if (hit >= 0) highlightTeleprompterCard(hit, isPlaying);
    }

    function syncCueModeUI() {
      if (!btnRecNext) return;
      if (recMode !== "cue") {
        btnRecNext.style.display = "none";
        return;
      }
      btnRecNext.style.display = "inline-flex";
      const total = tpStateSections.length;
      btnRecNext.disabled = total === 0;
      if (!total) {
        btnRecNext.textContent = "Next →";
        return;
      }
      if (isRecording) {
        btnRecNext.textContent = (recCueIdx + 1 < total)
          ? `Next (${recCueIdx + 2}/${total}) →`
          : "Finish Take ■";
      } else {
        const nextNum = (activeTpIdx < 0) ? 1 : ((activeTpIdx + 1) % total) + 1;
        btnRecNext.textContent = `Next (${nextNum}/${total}) →`;
      }
    }

    if (tabCueMode && tabFreeMode) {
      tabCueMode.addEventListener("click", () => {
        recMode = "cue";
        tabCueMode.classList.add("active");
        tabFreeMode.classList.remove("active");
        tabCueMode.setAttribute("aria-selected", "true");
        tabFreeMode.setAttribute("aria-selected", "false");
        syncCueModeUI();
      });
      tabFreeMode.addEventListener("click", () => {
        recMode = "free";
        tabFreeMode.classList.add("active");
        tabCueMode.classList.remove("active");
        tabFreeMode.setAttribute("aria-selected", "true");
        tabCueMode.setAttribute("aria-selected", "false");
        syncCueModeUI();
      });
    }

    // --- Glitch-Free Native MediaRecorder -> 48kHz 16-bit PCM WAV Recorder ---
    let recStream = null;
    let recCtx = null;
    let recAnalyser = null;
    let recMediaRecorder = null;
    let recEncodedChunks = [];
    let recStartMs = 0;
    let recVuRaf = null;
    let recFallbackBlob = null;
    let recFallbackExt = ".wav";

    function encodeWavMono16(floatChunks, inputSr, targetSr = 48000) {
      let totalLen = 0;
      for (let i = 0; i < floatChunks.length; i++) totalLen += floatChunks[i].length;
      const merged = new Float32Array(totalLen);
      let off = 0;
      for (let i = 0; i < floatChunks.length; i++) {
        merged.set(floatChunks[i], off);
        off += floatChunks[i].length;
      }
      let samples = merged;
      if (inputSr !== targetSr && totalLen > 0) {
        const ratio = inputSr / targetSr;
        const outLen = Math.max(1, Math.round(totalLen / ratio));
        samples = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
          const pos = i * ratio;
          const idx = Math.floor(pos);
          const frac = pos - idx;
          const a = merged[Math.min(totalLen - 1, idx)];
          const b = merged[Math.min(totalLen - 1, idx + 1)];
          samples[i] = a + (b - a) * frac;
        }
      }
      const buf = new ArrayBuffer(44 + samples.length * 2);
      const view = new DataView(buf);
      const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
      writeStr(0, "RIFF");
      view.setUint32(4, 36 + samples.length * 2, true);
      writeStr(8, "WAVE");
      writeStr(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, 1, true);
      view.setUint32(24, targetSr, true);
      view.setUint32(28, targetSr * 2, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeStr(36, "data");
      view.setUint32(40, samples.length * 2, true);
      let p = 44;
      for (let i = 0; i < samples.length; i++) {
        const v = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(p, v < 0 ? v * 32768 : v * 32767, true);
        p += 2;
      }
      return new Uint8Array(buf);
    }

    function advanceCueRecording() {
      if (recMode !== "cue" || !tpStateSections.length) return;
      if (!isRecording) {
        const nextIdx = activeTpIdx < 0 ? 0 : (activeTpIdx + 1) % tpStateSections.length;
        jumpCameraToSectionCard(nextIdx);
        syncCueModeUI();
        return;
      }
      const nowSec = (performance.now() - recStartMs) / 1000.0;
      if (recCueMarkers.length) {
        recCueMarkers[recCueMarkers.length - 1].t_end = Number(nowSec.toFixed(3));
      }
      if (recCueIdx + 1 < tpStateSections.length) {
        recCueIdx += 1;
        const sec = tpStateSections[recCueIdx];
        recCueMarkers.push({ section_id: sec.id, t_start: Number(nowSec.toFixed(3)), t_end: null });
        jumpCameraToSectionCard(recCueIdx);
        syncCueModeUI();
      } else {
        stopRecording();
      }
    }

    function muteAllPlaybackForRecording(mute) {
      [bgMusicEl, voAudioEl, takeAudioEl, takeVideoEl, pipVideoEl].forEach((el) => {
        if (!el) return;
        if (mute) {
          el.pause();
          el.muted = true;
        } else if (el !== pipVideoEl) {
          el.muted = false;
        }
      });
      if (mute) {
        silenceAudio();
        if (masterGain && audioCtx) {
          masterGain.gain.setValueAtTime(0.0, audioCtx.currentTime);
        }
        if (audioCtx && audioCtx.state === "running") {
          audioCtx.suspend().catch(() => {});
        }
      }
    }

    async function toggleWebcamPreview(forceOn) {
      const want = typeof forceOn === "boolean" ? forceOn : !camEnabledForRec;
      if (!want) {
        camEnabledForRec = false;
        if (liveCamStream) {
          liveCamStream.getTracks().forEach((tr) => tr.stop());
          liveCamStream = null;
        }
        if (liveCamPreviewEl) liveCamPreviewEl.srcObject = null;
        if (liveCamRowEl) liveCamRowEl.classList.remove("visible");
        if (btnCamToggle) {
          btnCamToggle.textContent = "Cam: Off";
          btnCamToggle.classList.remove("active");
          btnCamToggle.setAttribute("aria-pressed", "false");
        }
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStudioStatus("Webcam unavailable on file://. Launch studio_server.py on localhost.", "err");
        return;
      }
      try {
        liveCamStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
          audio: false,
        });
        camEnabledForRec = true;
        if (liveCamPreviewEl) liveCamPreviewEl.srcObject = liveCamStream;
        if (liveCamRowEl) liveCamRowEl.classList.add("visible");
        if (btnCamToggle) {
          btnCamToggle.textContent = "Cam: On";
          btnCamToggle.classList.add("active");
          btnCamToggle.setAttribute("aria-pressed", "true");
        }
        setStudioStatus("Webcam active! Hit ● Record to capture webcam + mic simultaneously.", "ok");
      } catch (err) {
        setStudioStatus(`Webcam permission denied: ${err.message || err}`, "err");
      }
    }

    if (btnCamToggle) {
      btnCamToggle.addEventListener("click", () => toggleWebcamPreview());
    }

    if (camModeSelect) {
      camModeSelect.addEventListener("change", async (e) => {
        camMode = e.target.value;
        lastPipSegIdx = -2;
        renderPipAt(currentTime);
        syncPipPlayback(false);
        // If Studio Server is connected and a camera video exists, re-plan medallion choreography on server
        if (serverConnected && pipLoaded && camMode !== "off") {
          try {
            openJobModal({
              title: `Updating Creator Medallion (${camMode})`,
              status: "running",
              progress_pct: 2,
              elapsed_s: 0,
              steps: [
                { id: "camera_pip", title: `Track head & plan medallion choreography (${camMode})`, status: "in_progress", detail: "Starting..." },
                { id: "rebuild_player", title: "Rebuild interactive Studio Player", status: "pending", detail: "" },
              ],
            });
            const res = await fetch("/api/studio/run", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ action: "replan-pip", slug: TIMELINE.slug, cam_mode: camMode, caption_preset: captionPreset }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
            if (data.job_id) await pollStudioJob(data.job_id, true, data.job);
          } catch (err) {
            showJobModalError(`Re-plan PiP failed: ${err.message || err}`);
          }
        }
      });
    }

    if (camMp4Input) {
      camMp4Input.addEventListener("change", async (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        recWavBytes = null;
        recFallbackBlob = null;
        recVideoBlob = file;
        const mExt = (file.name.match(/\\.[a-z0-9]+$/i) || [".mp4"])[0].toLowerCase();
        recVideoExt = mExt;
        if (recBlobUrl) URL.revokeObjectURL(recBlobUrl);
        recBlobUrl = URL.createObjectURL(file);
        if (takeAudioEl) { takeAudioEl.pause(); takeAudioEl.style.display = "none"; }
        if (takeVideoEl) { takeVideoEl.src = recBlobUrl; takeVideoEl.classList.add("visible"); }
        if (takePreviewEl) takePreviewEl.classList.add("visible");
        setStudioStatus(`Loaded action-cam video: ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB). Click Auto-Edit & Sync!`, "ok");
      });
    }

    async function startRecording() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStudioStatus("Mic access unavailable on file://. Launch studio_server.py on localhost.", "err");
        return;
      }
      try {
        if (isPlaying) togglePlay(false);
        // Hard-mute & pause music, existing voiceover, take preview, PiP video, and WebAudio foley
        // so zero speaker bleed can ever leak into the mic recording.
        muteAllPlaybackForRecording(true);
        const constraints = camEnabledForRec
          ? {
              audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
              video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
            }
          : {
              audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
            };
        recStream = await navigator.mediaDevices.getUserMedia(constraints);
        if (camEnabledForRec && liveCamPreviewEl) {
          liveCamPreviewEl.srcObject = recStream;
          if (liveCamRowEl) liveCamRowEl.classList.add("visible");
        }
      } catch (err) {
        muteAllPlaybackForRecording(false);
        setStudioStatus(`Device permission denied: ${err.message || err}`, "err");
        return;
      }

      // Hook AnalyserNode for live VU meter ONLY — NEVER connect mic stream to audioCtx.destination!
      const AC = window.AudioContext || window.webkitAudioContext;
      recCtx = new AC();
      const src = recCtx.createMediaStreamSource(recStream);
      recAnalyser = recCtx.createAnalyser();
      recAnalyser.fftSize = 512;
      src.connect(recAnalyser);

      // Use native off-main-thread MediaRecorder so heavy SVG renders NEVER cause audio/video stutter
      const hasVideoTrack = recStream.getVideoTracks().length > 0;
      const mimeCands = hasVideoTrack
        ? ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"]
        : ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
      const chosenMime = (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported)
        ? (mimeCands.find((m) => MediaRecorder.isTypeSupported(m)) || "")
        : "";
      const mrOpts = hasVideoTrack
        ? (chosenMime ? { mimeType: chosenMime, videoBitsPerSecond: 2500000, audioBitsPerSecond: 192000 } : { videoBitsPerSecond: 2500000, audioBitsPerSecond: 192000 })
        : (chosenMime ? { mimeType: chosenMime, audioBitsPerSecond: 192000 } : { audioBitsPerSecond: 192000 });
      recEncodedChunks = [];
      recFallbackBlob = null;
      recWavBytes = null;
      recVideoBlob = null;
      recMediaRecorder = new MediaRecorder(recStream, mrOpts);
      recMediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) recEncodedChunks.push(ev.data);
      };
      recMediaRecorder.start(250);

      isRecording = true;
      recStartMs = performance.now();
      recCueIdx = 0;
      recCueMarkers = [];
      if (recMode === "cue" && tpStateSections.length) {
        recCueMarkers.push({ section_id: tpStateSections[0].id, t_start: 0.0, t_end: null });
        jumpCameraToSectionCard(0);
      } else {
        renderAt(0);
        togglePlay(true); // plays animation silently while recording
      }
      syncCueModeUI();

      btnRecToggle.textContent = "■ Stop";
      btnRecToggle.classList.add("recording");
      const mediaTag = hasVideoTrack ? "Webcam + Mic" : "Mic";
      setStudioStatus(recMode === "cue" ? `Recording ${mediaTag} (Cue-by-Cue) — read Section 1, press Next (N) for next card.` : `Recording ${mediaTag} (Free-Flow) — read smoothly as the sketchnote animates.`);

      const td = new Uint8Array(recAnalyser.fftSize);
      const vuLoop = () => {
        if (!isRecording || !recAnalyser) return;
        recAnalyser.getByteTimeDomainData(td);
        let peak = 0;
        for (let i = 0; i < td.length; i++) {
          const v = Math.abs((td[i] - 128) / 128);
          if (v > peak) peak = v;
        }
        if (vuBarEl) vuBarEl.style.width = `${Math.min(100, Math.round(peak * 145))}%`;
        if (recTimerEl) recTimerEl.textContent = fmtTime((performance.now() - recStartMs) / 1000.0);
        recVuRaf = requestAnimationFrame(vuLoop);
      };
      vuLoop();
    }

    async function stopRecording() {
      if (!isRecording) return;
      isRecording = false;
      if (recVuRaf) cancelAnimationFrame(recVuRaf);
      const totalSec = (performance.now() - recStartMs) / 1000.0;
      if (recCueMarkers.length && recCueMarkers[recCueMarkers.length - 1].t_end === null) {
        recCueMarkers[recCueMarkers.length - 1].t_end = Number(totalSec.toFixed(3));
      }
      if (recMode === "free" && isPlaying) togglePlay(false);

      btnRecToggle.textContent = "● Record";
      btnRecToggle.classList.remove("recording");
      syncCueModeUI();
      if (vuBarEl) vuBarEl.style.width = "0%";
      setStudioStatus("Finalizing studio recording...");

      const mr = recMediaRecorder;
      recMediaRecorder = null;
      const hasVideo = Boolean(recStream && recStream.getVideoTracks().length > 0);
      const mime = (mr && mr.mimeType) || (hasVideo ? "video/webm" : "audio/webm");
      if (mr && mr.state !== "inactive") {
        await new Promise((resolve) => {
          mr.onstop = resolve;
          mr.stop();
        });
      }

      if (recAnalyser) { try { recAnalyser.disconnect(); } catch (_) {} recAnalyser = null; }
      if (recStream) { recStream.getTracks().forEach((tr) => tr.stop()); recStream = null; }
      if (camEnabledForRec && liveCamStream && liveCamPreviewEl) {
        liveCamPreviewEl.srcObject = liveCamStream;
      }

      const rawBlob = new Blob(recEncodedChunks, { type: mime });
      if (recCtx) { try { recCtx.close(); } catch (_) {} recCtx = null; }
      muteAllPlaybackForRecording(false);

      if (hasVideo) {
        recVideoBlob = rawBlob;
        recVideoExt = mime.includes("mp4") ? ".mp4" : ".webm";
        recWavBytes = null;
        recFallbackBlob = null;
        if (recBlobUrl) URL.revokeObjectURL(recBlobUrl);
        recBlobUrl = URL.createObjectURL(rawBlob);
        if (takeAudioEl) { takeAudioEl.pause(); takeAudioEl.style.display = "none"; }
        if (takeVideoEl) { takeVideoEl.src = recBlobUrl; takeVideoEl.classList.add("visible"); }
        if (takePreviewEl) takePreviewEl.classList.add("visible");
        setStudioStatus(`Recorded ${totalSec.toFixed(1)}s Webcam + Mic (${(rawBlob.size / (1024 * 1024)).toFixed(1)} MB). Click Auto-Edit & Sync!`, "ok");
        return;
      }

      recVideoBlob = null;
      recFallbackBlob = rawBlob;
      recFallbackExt = mime.includes("mp4") ? ".m4a" : (mime.includes("ogg") ? ".ogg" : ".webm");

      // Decode audio-only take off-line to lossless 48kHz mono PCM WAV
      try {
        const ab = await rawBlob.arrayBuffer();
        const decCtx = new (window.AudioContext || window.webkitAudioContext)();
        const decoded = await decCtx.decodeAudioData(ab.slice(0));
        const mono = new Float32Array(decoded.length);
        const nCh = decoded.numberOfChannels;
        for (let c = 0; c < nCh; c++) {
          const ch = decoded.getChannelData(c);
          for (let i = 0; i < decoded.length; i++) mono[i] += ch[i] / nCh;
        }
        recWavBytes = encodeWavMono16([mono], decoded.sampleRate, 48000);
        try { decCtx.close(); } catch (_) {}
        if (recBlobUrl) URL.revokeObjectURL(recBlobUrl);
        recBlobUrl = URL.createObjectURL(new Blob([recWavBytes], { type: "audio/wav" }));
      } catch (_) {
        recWavBytes = null;
        if (recBlobUrl) URL.revokeObjectURL(recBlobUrl);
        recBlobUrl = URL.createObjectURL(rawBlob);
      }

      if (takeVideoEl) { takeVideoEl.pause(); takeVideoEl.classList.remove("visible"); }
      if (takeAudioEl) { takeAudioEl.style.display = "block"; takeAudioEl.src = recBlobUrl; }
      if (takePreviewEl) takePreviewEl.classList.add("visible");
      const sizeKb = recWavBytes ? (recWavBytes.length / 1024) : (rawBlob.size / 1024);
      setStudioStatus(`Recorded ${totalSec.toFixed(1)}s clean audio (${sizeKb.toFixed(0)} KB). Preview or click Auto-Edit & Sync!`, "ok");
    }

    if (btnRecToggle) {
      btnRecToggle.addEventListener("click", () => {
        if (isRecording) stopRecording();
        else startRecording();
      });
    }
    if (btnRecNext) {
      btnRecNext.addEventListener("click", () => advanceCueRecording());
    }

    function downloadBlob(blob, filename) {
      const a = document.createElement("a");
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    if (btnDownloadTake) {
      btnDownloadTake.addEventListener("click", () => {
        if (recVideoBlob) {
          downloadBlob(recVideoBlob, `${TIMELINE.slug || "sketchnote"}_vo_cam_raw${recVideoExt}`);
          return;
        }
        if (recWavBytes) {
          downloadBlob(new Blob([recWavBytes], { type: "audio/wav" }), `${TIMELINE.slug || "sketchnote"}_vo_raw.wav`);
        } else if (recFallbackBlob) {
          downloadBlob(recFallbackBlob, `${TIMELINE.slug || "sketchnote"}_vo_raw${recFallbackExt}`);
        }
      });
    }

    function buildCurrentScriptPayload() {
      const base = Object.assign({ slug: TIMELINE.slug, language: "en", tone: "energetic_short" }, VO_SCRIPT_DATA || {});
      base.sections = tpStateSections;
      return base;
    }

    // --- Studio Server Connection & One-Click Automation ---
    async function probeStudioServer() {
      if (location.protocol === "file:") {
        setStudioStatus(`Standalone mode. For mic save & 1-click auto-edit, run: uv run svg_anim/studio_server.py --slug ${TIMELINE.slug || "SLUG"}`);
        return;
      }
      try {
        const res = await fetch(`/api/studio/status?slug=${encodeURIComponent(TIMELINE.slug || "")}`);
        if (!res.ok) return;
        const data = await res.json();
        if (data && data.connected) {
          serverConnected = true;
          if (serverPillEl) {
            serverPillEl.textContent = "● Studio Server";
            serverPillEl.classList.add("online");
          }
          if (btnGenTts) btnGenTts.style.display = "inline-flex";
          if (btnDraftScript) btnDraftScript.style.display = "inline-flex";
          if (btnExportMp4) btnExportMp4.style.display = "inline-flex";
          if (btnAutoEditVoice) btnAutoEditVoice.style.display = "inline-flex";
          setStudioStatus("Connected to Studio Server — edit script, record voice, auto-edit, or export MP4.", "ok");
        }
      } catch (_) {
        setStudioStatus("Standalone mode (Studio Server not detected).");
      }
    }

    // --- Big Studio Progress Modal Controller ---
    const jobModalEl = document.getElementById("job-modal");
    const jobModalOrbEl = document.getElementById("job-modal-orb");
    const jobModalTitleEl = document.getElementById("job-modal-title");
    const jobModalStepCountEl = document.getElementById("job-modal-step-count");
    const jobModalElapsedEl = document.getElementById("job-modal-elapsed");
    const jobModalPctEl = document.getElementById("job-modal-pct");
    const jobModalProgressEl = document.getElementById("job-modal-progress");
    const jobModalStepsEl = document.getElementById("job-modal-steps");
    const jobModalStatusEl = document.getElementById("job-modal-status");
    const jobModalFootNoteEl = document.getElementById("job-modal-foot-note");
    const jobModalActionsEl = document.getElementById("job-modal-actions");

    let activeJobState = null;
    let jobModalStartMs = 0;
    let jobElapsedTimer = null;
    let jobAutoReloadTimer = null;

    function fmtElapsed(sec) {
      const s = Math.max(0, Math.floor(sec || 0));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
    }

    function stopJobTimers() {
      if (jobElapsedTimer) {
        clearInterval(jobElapsedTimer);
        jobElapsedTimer = null;
      }
      if (jobAutoReloadTimer) {
        clearInterval(jobAutoReloadTimer);
        jobAutoReloadTimer = null;
      }
    }

    function setStudioStatusWithModalLink(text, cls = "") {
      setStudioStatus(text, cls);
      if (studioStatusEl && activeJobState) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = " Show Progress";
        btn.style.cssText = "background:none;border:0;color:#58a6ff;font-weight:650;cursor:pointer;padding:0 0 0 6px;font-size:11px;text-decoration:underline;";
        btn.addEventListener("click", () => {
          if (jobModalEl && !jobModalEl.open) {
            jobModalEl.showModal();
          }
        });
        studioStatusEl.appendChild(btn);
      }
    }

    function renderJobModal(st, reloadOnDone = false) {
      if (!jobModalEl) return;
      activeJobState = st;
      const status = st.status || "running";
      const pct = Math.max(0, Math.min(100, Math.round(Number(st.progress_pct || 0))));
      const steps = Array.isArray(st.steps) ? st.steps : [];

      jobModalEl.classList.remove("state-running", "state-done", "state-error");
      jobModalEl.classList.add(`state-${status}`);

      if (jobModalOrbEl) {
        jobModalOrbEl.className = `job-modal-orb ${status}`;
        jobModalOrbEl.textContent = status === "done" ? "✓" : (status === "error" ? "✕" : "");
      }
      if (jobModalTitleEl) {
        jobModalTitleEl.textContent = st.title || "Studio Task";
      }
      if (jobModalPctEl) {
        jobModalPctEl.textContent = `${pct}%`;
      }
      if (jobModalProgressEl) {
        jobModalProgressEl.value = pct;
      }

      const doneCount = steps.filter((s) => s.status === "done").length;
      const activeIdx = steps.findIndex((s) => s.status === "in_progress");
      if (jobModalStepCountEl) {
        if (steps.length) {
          if (status === "done") {
            jobModalStepCountEl.textContent = `All ${steps.length} steps complete`;
          } else if (status === "error") {
            jobModalStepCountEl.textContent = `Stopped at step ${Math.min(steps.length, doneCount + 1)} of ${steps.length}`;
          } else {
            const curNum = activeIdx >= 0 ? activeIdx + 1 : Math.min(steps.length, doneCount + 1);
            jobModalStepCountEl.textContent = `Step ${curNum} of ${steps.length}`;
          }
        } else {
          jobModalStepCountEl.textContent = status === "done" ? "Completed" : "Running...";
        }
      }
      if (jobModalElapsedEl && typeof st.elapsed_s === "number") {
        jobModalElapsedEl.textContent = fmtElapsed(st.elapsed_s);
      }

      if (jobModalStepsEl) {
        jobModalStepsEl.replaceChildren();
        steps.forEach((step, idx) => {
          const li = document.createElement("li");
          const sState = step.status || "pending";
          li.className = `job-step ${sState}`;

          const icon = document.createElement("span");
          icon.className = "job-step-icon";
          icon.setAttribute("aria-hidden", "true");
          if (sState === "done") icon.textContent = "✓";
          else if (sState === "error") icon.textContent = "✕";
          else if (sState === "pending") icon.textContent = String(idx + 1);

          const textWrap = document.createElement("div");
          textWrap.className = "job-step-text";
          const titleEl = document.createElement("div");
          titleEl.className = "job-step-title";
          titleEl.textContent = step.title || `Step ${idx + 1}`;
          textWrap.appendChild(titleEl);
          if (step.detail) {
            const detEl = document.createElement("div");
            detEl.className = "job-step-detail";
            detEl.textContent = step.detail;
            detEl.title = step.detail;
            textWrap.appendChild(detEl);
          }

          const badge = document.createElement("span");
          badge.className = "job-step-badge";
          if (sState === "done") badge.textContent = "Done";
          else if (sState === "in_progress") badge.textContent = "In Progress";
          else if (sState === "error") badge.textContent = "Failed";
          else badge.textContent = "Upcoming";

          li.append(icon, textWrap, badge);
          jobModalStepsEl.appendChild(li);
        });
      }

      if (jobModalStatusEl) {
        jobModalStatusEl.className = "job-modal-status";
        if (status === "done") {
          jobModalStatusEl.classList.add("ok");
          jobModalStatusEl.textContent = st.summary || "Completed successfully!";
        } else if (status === "error") {
          jobModalStatusEl.classList.add("err");
          jobModalStatusEl.textContent = st.error || st.log_tail || "Studio task failed.";
        } else {
          jobModalStatusEl.textContent = st.live_line || st.step || "Processing...";
        }
      }

      if (jobModalActionsEl) {
        jobModalActionsEl.replaceChildren();
        if (status === "running") {
          if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = "Running on local Studio Server — safe to minimize.";
          const hideBtn = document.createElement("button");
          hideBtn.type = "button";
          hideBtn.className = "btn";
          hideBtn.textContent = "Run in Background";
          hideBtn.addEventListener("click", () => {
            if (jobModalEl.open) jobModalEl.close("background");
            setStudioStatusWithModalLink(`Running (${pct}%): ${st.step || "processing..."}`);
          });
          jobModalActionsEl.appendChild(hideBtn);
        } else if (status === "done") {
          stopJobTimers();
          if (st.output_url) {
            if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = "Your 1080p MP4 is ready!";
            const openLink = document.createElement("a");
            openLink.className = "btn primary";
            openLink.href = st.output_url;
            openLink.target = "_blank";
            openLink.style.textDecoration = "none";
            openLink.textContent = "Open MP4 ↗";
            const dlLink = document.createElement("a");
            dlLink.className = "btn";
            dlLink.href = st.output_url;
            dlLink.download = st.output_name || "sketchnote_video.mp4";
            dlLink.style.textDecoration = "none";
            dlLink.textContent = "Download MP4";
            const closeBtn = document.createElement("button");
            closeBtn.type = "button";
            closeBtn.className = "btn";
            closeBtn.textContent = "Close";
            closeBtn.addEventListener("click", () => jobModalEl.close("done"));
            jobModalActionsEl.append(openLink, dlLink, closeBtn);
          } else if (reloadOnDone) {
            let secsLeft = 2;
            if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = `Refreshing Studio Player in ${secsLeft}s...`;
            const reloadBtn = document.createElement("button");
            reloadBtn.type = "button";
            reloadBtn.className = "btn primary";
            reloadBtn.textContent = "Reload Studio Now";
            reloadBtn.addEventListener("click", () => {
              stopJobTimers();
              location.reload();
            });
            const stayBtn = document.createElement("button");
            stayBtn.type = "button";
            stayBtn.className = "btn";
            stayBtn.textContent = "Stay Here";
            stayBtn.addEventListener("click", () => {
              stopJobTimers();
              if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = "Auto-reload cancelled.";
              if (jobModalEl.open) jobModalEl.close("stay");
            });
            jobModalActionsEl.append(reloadBtn, stayBtn);
            jobAutoReloadTimer = setInterval(() => {
              secsLeft -= 1;
              if (secsLeft <= 0) {
                stopJobTimers();
                location.reload();
              } else if (jobModalFootNoteEl) {
                jobModalFootNoteEl.textContent = `Refreshing Studio Player in ${secsLeft}s...`;
              }
            }, 1000);
          } else {
            if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = "Done!";
            const closeBtn = document.createElement("button");
            closeBtn.type = "button";
            closeBtn.className = "btn primary";
            closeBtn.textContent = "Close";
            closeBtn.addEventListener("click", () => jobModalEl.close("done"));
            jobModalActionsEl.appendChild(closeBtn);
          }
        } else {
          stopJobTimers();
          if (jobModalFootNoteEl) jobModalFootNoteEl.textContent = "Task encountered an error.";
          const closeBtn = document.createElement("button");
          closeBtn.type = "button";
          closeBtn.className = "btn primary";
          closeBtn.textContent = "Close";
          closeBtn.addEventListener("click", () => jobModalEl.close("error"));
          jobModalActionsEl.appendChild(closeBtn);
        }
      }
    }

    function openJobModal(initialState) {
      if (!jobModalEl) return;
      stopJobTimers();
      jobModalStartMs = performance.now();
      renderJobModal(initialState, false);
      if (!jobModalEl.open) {
        jobModalEl.showModal();
      }
      jobElapsedTimer = setInterval(() => {
        if (!activeJobState || activeJobState.status !== "running") return;
        const sec = (performance.now() - jobModalStartMs) / 1000.0;
        if (jobModalElapsedEl) jobModalElapsedEl.textContent = fmtElapsed(sec);
      }, 500);
    }

    function showJobModalError(msg) {
      stopJobTimers();
      const base = activeJobState ? Object.assign({}, activeJobState) : { title: "Studio Task", steps: [], progress_pct: 0 };
      base.status = "error";
      base.error = msg;
      base.steps = (base.steps || []).map((s) => (s.status === "in_progress" ? Object.assign({}, s, { status: "error" }) : s));
      renderJobModal(base, false);
      if (jobModalEl && !jobModalEl.open) jobModalEl.showModal();
      setStudioStatus(msg, "err");
    }

    if (jobModalEl) {
      jobModalEl.addEventListener("cancel", () => {
        if (activeJobState && activeJobState.status === "running") {
          const pct = Math.round(Number(activeJobState.progress_pct || 0));
          setStudioStatusWithModalLink(`Running in background (${pct}%): ${activeJobState.step || "processing..."}`);
        }
      });
    }

    async function pollStudioJob(jobId, reloadOnDone = true, initialJob = null) {
      if (initialJob) {
        openJobModal(initialJob);
      }
      for (;;) {
        await new Promise((r) => setTimeout(r, 600));
        const res = await fetch(`/api/studio/job/${encodeURIComponent(jobId)}`);
        if (!res.ok) throw new Error(`Job poll HTTP ${res.status}`);
        const st = await res.json();
        renderJobModal(st, reloadOnDone);
        if (st.status === "running") {
          const pct = Math.round(Number(st.progress_pct || 0));
          setStudioStatusWithModalLink(`Running (${pct}%): ${st.step || "processing..."}`);
        } else if (st.status === "done") {
          if (jobModalEl && !jobModalEl.open) {
            jobModalEl.showModal();
          }
          setStudioStatus(st.summary || "Done!", "ok");
          if (st.output_url && studioStatusEl) {
            const link = document.createElement("a");
            link.href = st.output_url;
            link.target = "_blank";
            link.textContent = " Open MP4 →";
            link.style.color = "#58a6ff";
            link.style.fontWeight = "650";
            studioStatusEl.appendChild(link);
          }
          return st;
        } else {
          if (jobModalEl && !jobModalEl.open) {
            jobModalEl.showModal();
          }
          setStudioStatus(`Error: ${st.error || st.log_tail || "job failed"}`, "err");
          return st;
        }
      }
    }

    if (btnSaveScript) {
      btnSaveScript.addEventListener("click", async () => {
        const payload = buildCurrentScriptPayload();
        if (!serverConnected) {
          downloadBlob(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }), "vo_script.json");
          setStudioStatus("Downloaded vo_script.json (standalone mode).", "ok");
          return;
        }
        try {
          setStudioStatus("Saving script...");
          const res = await fetch("/api/studio/save-script", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ slug: TIMELINE.slug, script: payload }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          setStudioStatus(`Saved vo_script.json & vo_script.md (${data.total_words} words, ~${data.est_total_s}s).`, "ok");
        } catch (err) {
          setStudioStatus(`Save failed: ${err.message}`, "err");
        }
      });
    }

    async function uploadRecordedTake() {
      // Stream video takes directly as raw binary (handles large 4K action-cam MP4s cleanly!)
      if (recVideoBlob) {
        const headers = { "Content-Type": "application/octet-stream" };
        if (recMode === "cue" && recCueMarkers.length >= 2) {
          headers["X-Cue-Markers"] = JSON.stringify(recCueMarkers);
        }
        const url = `/api/studio/upload-video?slug=${encodeURIComponent(TIMELINE.slug || "")}&ext=${encodeURIComponent(recVideoExt)}`;
        const res = await fetch(url, { method: "POST", headers, body: recVideoBlob });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        return Object.assign(data, { is_video: true });
      }
      const uploadBlob = recWavBytes ? new Blob([recWavBytes], { type: "audio/wav" }) : recFallbackBlob;
      if (!uploadBlob) return false;
      const ext = recWavBytes ? ".wav" : recFallbackExt;
      const b64 = await new Promise((resolve) => {
        const r = new FileReader();
        r.onload = () => resolve(String(r.result).split(",")[1] || "");
        r.readAsDataURL(uploadBlob);
      });
      const res = await fetch("/api/studio/upload-recording", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          slug: TIMELINE.slug,
          wav_base64: b64,
          ext,
          cue_markers: (recMode === "cue" && recCueMarkers.length >= 2) ? recCueMarkers : [],
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return Object.assign(data, { is_video: false });
    }

    if (btnSaveTake) {
      btnSaveTake.addEventListener("click", async () => {
        if (!recVideoBlob && !recWavBytes && !recFallbackBlob) return;
        if (!serverConnected) {
          if (recVideoBlob) {
            downloadBlob(recVideoBlob, `${TIMELINE.slug || "sketchnote"}_vo_cam_raw${recVideoExt}`);
          } else {
            const blob = recWavBytes ? new Blob([recWavBytes], { type: "audio/wav" }) : recFallbackBlob;
            const ext = recWavBytes ? ".wav" : recFallbackExt;
            downloadBlob(blob, `${TIMELINE.slug || "sketchnote"}_vo_raw${ext}`);
          }
          if (recMode === "cue" && recCueMarkers.length >= 2) {
            downloadBlob(new Blob([JSON.stringify({ markers: recCueMarkers }, null, 2)], { type: "application/json" }), "vo_cue_markers.json");
          }
          setStudioStatus("Downloaded take (standalone mode).", "ok");
          return;
        }
        try {
          setStudioStatus(recVideoBlob ? "Streaming video take to project folder..." : "Saving clean audio take...");
          const data = await uploadRecordedTake();
          const desc = data.is_video ? `${data.video_path} (${data.size_mb} MB)` : `${data.wav_path} (${data.size_kb} KB)`;
          setStudioStatus(`Saved ${desc}. Click Auto-Edit & Sync!`, "ok");
        } catch (err) {
          setStudioStatus(`Upload failed: ${err.message}`, "err");
        }
      });
    }

    if (btnAutoEditVoice) {
      btnAutoEditVoice.addEventListener("click", async () => {
        if (!serverConnected) return;
        try {
          let useCam = Boolean(recVideoBlob);
          const hasUpload = Boolean(recVideoBlob || recWavBytes || recFallbackBlob);
          const preSteps = [];
          if (hasUpload) {
            preSteps.push({
              id: "upload",
              title: recVideoBlob ? "Upload camera video to project folder" : "Upload recorded audio take",
              status: "in_progress",
              detail: recVideoBlob ? `${(recVideoBlob.size / (1024 * 1024)).toFixed(1)} MB streaming...` : "Uploading WAV...",
            });
          }
          preSteps.push(
            { id: "edit_audio", title: "Polish audio & cut EN/FR fillers + retakes", status: hasUpload ? "pending" : "in_progress", detail: "" },
            { id: "repace_svg", title: "Re-pace SVG animation to narration", status: "pending", detail: "" },
            { id: "assemble_vo", title: "Assemble voice track & smart captions", status: "pending", detail: "" },
          );
          if (useCam && camMode !== "off") {
            preSteps.push({ id: "camera_pip", title: `Track head & build creator medallion (${camMode})`, status: "pending", detail: "" });
          }
          preSteps.push(
            { id: "synth_foley", title: "Update synchronized pen & brush foley", status: "pending", detail: "" },
            { id: "rebuild_player", title: "Rebuild interactive Studio Player", status: "pending", detail: "" },
          );
          openJobModal({
            title: useCam ? "Auto-Editing Voice, Medallion & Studio" : "Auto-Editing Voice & Syncing Studio",
            status: "running",
            progress_pct: 2,
            elapsed_s: 0,
            live_line: hasUpload ? "Uploading recorded take to Studio Server..." : "Starting studio pipeline...",
            steps: preSteps,
          });
          if (hasUpload) {
            const up = await uploadRecordedTake();
            useCam = Boolean(up && up.is_video);
          }
          const res = await fetch("/api/studio/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              action: "edit-recording",
              slug: TIMELINE.slug,
              caption_preset: captionPreset,
              use_camera: useCam,
              cam_mode: camMode,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          await pollStudioJob(data.job_id, true, data.job);
        } catch (err) {
          showJobModalError(`Auto-edit failed: ${err.message}`);
        }
      });
    }

    if (btnGenTts) {
      btnGenTts.addEventListener("click", async () => {
        if (!serverConnected) return;
        try {
          const voice = ttsVoiceSelect ? ttsVoiceSelect.value : "Puck";
          openJobModal({
            title: `Generating Gemini TTS (${voice})`,
            status: "running",
            progress_pct: 2,
            elapsed_s: 0,
            live_line: "Saving narration script...",
            steps: [
              { id: "tts_gen", title: `Synthesize Gemini TTS (${voice}) & align words`, status: "in_progress", detail: "Saving script..." },
              { id: "repace_svg", title: "Re-pace SVG animation to narration", status: "pending", detail: "" },
              { id: "assemble_vo", title: "Assemble voice track & smart captions", status: "pending", detail: "" },
              { id: "synth_foley", title: "Update synchronized pen & brush foley", status: "pending", detail: "" },
              { id: "rebuild_player", title: "Rebuild interactive Studio Player", status: "pending", detail: "" },
            ],
          });
          await fetch("/api/studio/save-script", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ slug: TIMELINE.slug, script: buildCurrentScriptPayload() }),
          });
          const res = await fetch("/api/studio/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "tts", slug: TIMELINE.slug, voice, caption_preset: captionPreset }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          await pollStudioJob(data.job_id, true, data.job);
        } catch (err) {
          showJobModalError(`TTS failed: ${err.message}`);
        }
      });
    }

    if (btnDraftScript) {
      btnDraftScript.addEventListener("click", async () => {
        if (!serverConnected) return;
        try {
          openJobModal({
            title: "Drafting Narration Script",
            status: "running",
            progress_pct: 3,
            elapsed_s: 0,
            live_line: "Asking Gemini to write spoken-for-the-ear script...",
            steps: [
              { id: "draft", title: "Write spoken-for-the-ear script with Gemini", status: "in_progress", detail: "Analyzing sketchnote sections..." },
              { id: "rebuild_player", title: "Rebuild interactive Studio Player", status: "pending", detail: "" },
            ],
          });
          const res = await fetch("/api/studio/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "draft-script", slug: TIMELINE.slug }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          await pollStudioJob(data.job_id, true, data.job);
        } catch (err) {
          showJobModalError(`Draft failed: ${err.message}`);
        }
      });
    }

    if (btnExportMp4) {
      btnExportMp4.addEventListener("click", async () => {
        if (!serverConnected) return;
        try {
          const withPip = pipLoaded && camMode !== "off";
          openJobModal({
            title: `Exporting 1080p MP4 (${captionPreset} captions${withPip ? " + PiP" : ""})`,
            status: "running",
            progress_pct: 2,
            elapsed_s: 0,
            live_line: "Starting 1080p MP4 export pipeline...",
            steps: [
              { id: "audio_mix", title: "Synthesize 4-track audio mix (Voice + Foley + Music)", status: "in_progress", detail: "Starting..." },
              { id: "render_frames", title: "Render 1080p video frames & overlays", status: "pending", detail: "" },
              { id: "finalize_mp4", title: "Finalize faststart MP4 container", status: "pending", detail: "" },
            ],
          });
          const res = await fetch("/api/studio/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              action: "export-mp4",
              slug: TIMELINE.slug,
              caption_preset: captionPreset,
              with_voice: voLoaded && voEnabled && voVolume > 0.001,
              voice_vol: (voLoaded && voEnabled) ? voVolume : 0.0,
              with_foley: soundEnabled && soundVolume > 0.001,
              foley_vol: soundEnabled ? soundVolume : 0.0,
              with_music: musicEnabled && musicLoaded && musicVolume > 0.001,
              music_vol: (musicEnabled && musicLoaded) ? musicVolume : 0.0,
              with_pip: withPip,
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          await pollStudioJob(data.job_id, false, data.job);
        } catch (err) {
          showJobModalError(`Export failed: ${err.message}`);
        }
      });
    }

    renderTeleprompterCards();
    syncCueModeUI();
    probeStudioServer();

    function tick(now) {
      if (lastRaf !== null && isPlaying && !dragging) {
        let nextT;
        // Lock timeline to hardware audio clock when voiceover is playing so SVG frames never
        // drift behind audio or trigger mid-playback audio seeks/glitches.
        if (voLoaded && voEnabled && voAudioEl && !voAudioEl.paused && !isRecording && Number.isFinite(voAudioEl.currentTime)) {
          nextT = voAudioEl.currentTime;
        } else {
          const dt = Math.min(0.25, (now - lastRaf) / 1000.0) * speed;
          nextT = currentTime + dt;
        }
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



def _resolve_voiceover_meta(
    timeline_path: Path,
    output_html: Path,
    voiceover_file: Path | None = None,
    captions_file: Path | None = None,
    script_file: Path | None = None,
    caption_preset: str | None = None,
    embed_voiceover: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve voiceover audio URI, captions.json, and vo_script.json for the Studio Player."""
    parent = timeline_path.parent
    vo_path = voiceover_file
    if vo_path is None and (parent / "vo_track.wav").exists():
        vo_path = parent / "vo_track.wav"

    cap_path = captions_file
    if cap_path is None and (parent / "captions.json").exists():
        cap_path = parent / "captions.json"

    scr_path = script_file
    if scr_path is None and (parent / "vo_script.json").exists():
        scr_path = parent / "vo_script.json"

    captions_data: dict[str, Any] = {}
    if cap_path is not None and cap_path.exists():
        try:
            captions_data = json.loads(cap_path.read_text(encoding="utf-8"))
        except Exception:
            captions_data = {}

    script_data: dict[str, Any] = {}
    if scr_path is not None and scr_path.exists():
        try:
            script_data = json.loads(scr_path.read_text(encoding="utf-8"))
        except Exception:
            script_data = {}

    src: str | None = None
    label = ""
    if vo_path is not None and vo_path.exists():
        label = vo_path.name
        mime = mimetypes.guess_type(str(vo_path))[0] or "audio/wav"
        use_embed = embed_voiceover
        if not use_embed:
            try:
                rel = os.path.relpath(vo_path.resolve(), start=output_html.resolve().parent)
                if rel.startswith(".."):
                    use_embed = True
                else:
                    src = Path(rel).as_posix()
            except ValueError:
                use_embed = True
        if use_embed:
            b64 = base64.b64encode(vo_path.read_bytes()).decode("ascii")
            src = f"data:{mime};base64,{b64}"

    has_cues = bool(captions_data.get("cues"))
    resolved_preset = caption_preset or ("classic" if has_cues else "none")
    vo_meta = {
        "src": src,
        "label": label,
        "initial_enabled": bool(src),
        "caption_preset": resolved_preset,
    }
    return vo_meta, captions_data, script_data


def _resolve_camera_pip_meta(
    timeline_path: Path,
    output_html: Path,
    camera_pip_file: Path | None = None,
) -> dict[str, Any]:
    """Resolve camera_pip.json and relative URI for vo_cam_synced.mp4."""
    pip_path = camera_pip_file
    if pip_path is None and (timeline_path.parent / "camera_pip.json").exists():
        pip_path = timeline_path.parent / "camera_pip.json"
    if pip_path is None or not pip_path.exists():
        return {"src": None, "mode": "dynamic", "segments": []}
    try:
        data = json.loads(pip_path.read_text(encoding="utf-8"))
    except Exception:
        return {"src": None, "mode": "dynamic", "segments": []}

    vid_p = Path(data.get("synced_video") or "")
    if not vid_p.exists():
        cand = pip_path.parent / "vo_cam_synced.mp4"
        if cand.exists():
            vid_p = cand
    src: str | None = None
    if vid_p.exists():
        try:
            rel = os.path.relpath(vid_p.resolve(), start=output_html.resolve().parent)
            src = Path(rel).as_posix()
        except ValueError:
            src = vid_p.name
    return {
        "src": src,
        "mode": data.get("mode") or "dynamic",
        "segments": data.get("segments") or [],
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
    voiceover_file: Path | None = None,
    captions_file: Path | None = None,
    script_file: Path | None = None,
    caption_preset: str | None = None,
    embed_voiceover: bool = False,
    camera_pip_file: Path | None = None,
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
    out_ar = out_w / max(1.0, float(out_h))
    if out_ar < 0.8:
        cap_anchor_y, cap_font_cqi = "77.5", "4.6"
    elif out_ar <= 1.15:
        cap_anchor_y, cap_font_cqi = "87.5", "4.0"
    else:
        cap_anchor_y, cap_font_cqi = "89.5", "2.4"

    music_meta = _resolve_music_meta(
        timeline_path=timeline_path,
        output_html=output_html,
        music_file=music_file,
        audio_mode=audio_mode,
        embed_music=embed_music,
    )
    vo_meta, captions_data, script_data = _resolve_voiceover_meta(
        timeline_path=timeline_path,
        output_html=output_html,
        voiceover_file=voiceover_file,
        captions_file=captions_file,
        script_file=script_file,
        caption_preset=caption_preset,
        embed_voiceover=embed_voiceover,
    )
    camera_pip_meta = _resolve_camera_pip_meta(
        timeline_path=timeline_path,
        output_html=output_html,
        camera_pip_file=camera_pip_file,
    )

    doc = (
        HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(page_title))
        .replace("__HEADER_TITLE__", html.escape(page_title))
        .replace("__STATS_BADGE__", html.escape(stats_badge))
        .replace("__ORIG_PAPER_HEX__", html.escape(orig_paper_hex))
        .replace("__INIT_BG_COLOR__", html.escape(init_bg))
        .replace("__OUT_W__", str(out_w))
        .replace("__OUT_H__", str(out_h))
        .replace("__CAPTION_ANCHOR_Y__", cap_anchor_y)
        .replace("__CAPTION_FONT_CQI__", cap_font_cqi)
        .replace("__WC_FILTER_ID__", WC_FILTER_ID)
        .replace("__WC_WET_EDGE_ID__", WC_WET_EDGE_ID)
        .replace("__WC_CANVAS_SCALE__", f"{WC_CANVAS_SCALE:.2f}")
        .replace("__SVG_MARKUP__", svg_markup)
        .replace("__TIMELINE_JSON__", json.dumps(timeline))
        .replace("__BG_META_JSON__", json.dumps(bg_meta))
        .replace("__AUDIO_EVENTS_JSON__", json.dumps(audio_events))
        .replace("__FILL_CFG_JSON__", json.dumps(resolved_fill))
        .replace("__MUSIC_META_JSON__", json.dumps(music_meta))
        .replace("__VO_META_JSON__", json.dumps(vo_meta))
        .replace("__CAPTIONS_JSON__", json.dumps(captions_data))
        .replace("__VO_SCRIPT_JSON__", json.dumps(script_data))
        .replace("__CAMERA_PIP_JSON__", json.dumps(camera_pip_meta))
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
    parser.add_argument("--voiceover", type=Path, default=None, help="Optional vo_track.wav (auto-detected if present next to timeline)")
    parser.add_argument("--captions", type=Path, default=None, help="Optional captions.json (auto-detected if present next to timeline)")
    parser.add_argument("--script", type=Path, default=None, help="Optional vo_script.json for the Teleprompter drawer")
    parser.add_argument("--caption-preset", choices=["sketchnote", "classic", "shorts_pop", "none"], default=None, help="Initial live caption preset")
    parser.add_argument("--embed-voiceover", action="store_true", help="Embed --voiceover WAV as base64 data URI inside HTML")
    parser.add_argument("--camera-pip", type=Path, default=None, help="Optional camera_pip.json for circular head-tracked creator medallion")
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
            voiceover_file=args.voiceover,
            captions_file=args.captions,
            script_file=args.script,
            caption_preset=args.caption_preset,
            embed_voiceover=args.embed_voiceover,
            camera_pip_file=args.camera_pip,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
