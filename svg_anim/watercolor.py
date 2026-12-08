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

"""Shared SVG watercolor filter builders, CLI options, and SVG DOM helpers."""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np

SVG_NS = "http://www.w3.org/2000/svg"

DEFAULT_FILL_STYLE = "marker"
DEFAULT_WC_WASH = 90.0
DEFAULT_WC_BLEED = 20.0
DEFAULT_WC_GAPS = 30.0
DEFAULT_WC_BRUSH = "jagged"
DEFAULT_WC_SEED = 7

WC_FILTER_ID = "wc_fill_filter"
WC_WET_EDGE_ID = "wc_wet_edge"
WC_CANVAS_SCALE = 1.6


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def add_fill_style_args(
    parser: argparse.ArgumentParser,
    default_style: str | None = DEFAULT_FILL_STYLE,
) -> None:
    """Attach shared --fill-style and --wc-* override flags to an ArgumentParser."""
    parser.add_argument(
        "--fill-style",
        choices=["marker", "watercolor"],
        default=default_style,
        help="Fill rendering style: barrel marker (default) or jagged loose watercolor brush",
    )
    parser.add_argument(
        "--wc-wash",
        type=float,
        default=None,
        help=f"Watercolor wash mottling & rim pooling 0..100 (default: {DEFAULT_WC_WASH:.0f})",
    )
    parser.add_argument(
        "--wc-bleed",
        type=float,
        default=None,
        help=f"Watercolor exterior bleed past ink outlines 0..100 (default: {DEFAULT_WC_BLEED:.0f})",
    )
    parser.add_argument(
        "--wc-gaps",
        type=float,
        default=None,
        help=f"Watercolor interior dry-paper skips/gaps 0..100 (default: {DEFAULT_WC_GAPS:.0f})",
    )
    parser.add_argument(
        "--wc-brush",
        choices=["jagged", "smooth"],
        default=None,
        help=f"Watercolor brush edge character (default: {DEFAULT_WC_BRUSH})",
    )
    parser.add_argument(
        "--wc-seed",
        type=int,
        default=None,
        help=f"Turbulence random seed for watercolor filters (default: {DEFAULT_WC_SEED})",
    )


def _clamp_pct(val: float) -> float:
    return round(max(0.0, min(100.0, float(val))), 2)


def resolve_fill_config(
    args: argparse.Namespace | None = None,
    fallback_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge CLI flags over timeline fallback and watercolor defaults."""
    fb = fallback_dict or {}
    style = getattr(args, "fill_style", None) if args is not None else None
    if style is None:
        style = fb.get("style") or DEFAULT_FILL_STYLE

    wash = getattr(args, "wc_wash", None) if args is not None else None
    if wash is None:
        wash = fb.get("wash", DEFAULT_WC_WASH)

    bleed = getattr(args, "wc_bleed", None) if args is not None else None
    if bleed is None:
        bleed = fb.get("exterior_bleed", DEFAULT_WC_BLEED)

    gaps = getattr(args, "wc_gaps", None) if args is not None else None
    if gaps is None:
        gaps = fb.get("interior_gaps", DEFAULT_WC_GAPS)

    brush = getattr(args, "wc_brush", None) if args is not None else None
    if brush is None:
        brush = fb.get("brush") or DEFAULT_WC_BRUSH

    seed = getattr(args, "wc_seed", None) if args is not None else None
    if seed is None:
        seed = fb.get("seed", DEFAULT_WC_SEED)

    return {
        "style": str(style),
        "wash": _clamp_pct(float(wash)),
        "exterior_bleed": _clamp_pct(float(bleed)),
        "interior_gaps": _clamp_pct(float(gaps)),
        "brush": "smooth" if str(brush).lower() == "smooth" else "jagged",
        "seed": int(seed),
    }


def mask_bleed_pad_px(cfg: dict[str, Any]) -> float:
    """Extra stroke-width padding (px in 1920x1080) so fill masks never clip exterior bleed."""
    e = float(cfg.get("exterior_bleed", DEFAULT_WC_BLEED)) / 100.0
    return 10.0 + 18.0 * e


def build_watercolor_filters(
    cfg: dict[str, Any],
    canvas_size: tuple[int, int] = (1920, 1080),
) -> tuple[ET.Element, ET.Element]:
    """Build SVG <filter> elements (wc_fill_filter & wc_wet_edge) sized to canvas_size + 80px bleed pad."""
    fw = str(int(canvas_size[0]) + 80)
    fh = str(int(canvas_size[1]) + 80)
    w = max(0.0, min(1.0, float(cfg.get("wash", DEFAULT_WC_WASH)) / 100.0))
    e = max(0.0, min(1.0, float(cfg.get("exterior_bleed", DEFAULT_WC_BLEED)) / 100.0))
    i = max(0.0, min(1.0, float(cfg.get("interior_gaps", DEFAULT_WC_GAPS)) / 100.0))
    is_jagged = str(cfg.get("brush", DEFAULT_WC_BRUSH)).lower() != "smooth"
    seed = int(cfg.get("seed", DEFAULT_WC_SEED))
    s = WC_CANVAS_SCALE

    ext_dilate_r = 2.0 * e * s
    ext_macro_s = 26.0 * e * s
    ext_tooth_s = (10.0 * e * s) if is_jagged else 0.0

    int_erode_r = 1.6 * i * s
    int_macro_s = 26.0 * i * s
    int_tooth_s = (10.0 * i * s) if is_jagged else 0.0

    blur_std = (0.50 * max(w, e, i) * 1.15) if is_jagged else (1.50 * max(w, e, i))
    skip_slope = -12.0 * i
    skip_offset = 1.0 + 7.2 * i
    mottle_slope = 0.72 * w
    mottle_offset = 1.0 - 0.58 * w
    rim_slope = 0.68 * w

    wet_disp_s = (14.0 * max(e, i)) if is_jagged else (8.0 * max(e, i))
    wet_blur_std = 1.8 * w

    wc_filter = ET.Element(
        f"{{{SVG_NS}}}filter",
        {
            "id": WC_FILTER_ID,
            "filterUnits": "userSpaceOnUse",
            "x": "-40",
            "y": "-40",
            "width": fw,
            "height": fh,
            "color-interpolation-filters": "sRGB",
        },
    )

    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feTurbulence",
        {
            "type": "fractalNoise",
            "baseFrequency": "0.015",
            "numOctaves": "3",
            "seed": str(seed),
            "result": "macroNoise",
        },
    )
    mc = ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComponentTransfer",
        {"in": "macroNoise", "result": "macroContrast"},
    )
    ET.SubElement(mc, f"{{{SVG_NS}}}feFuncR", {"type": "linear", "slope": "2.4", "intercept": "-0.7"})
    ET.SubElement(mc, f"{{{SVG_NS}}}feFuncG", {"type": "linear", "slope": "2.4", "intercept": "-0.7"})
    ET.SubElement(mc, f"{{{SVG_NS}}}feFuncA", {"type": "discrete", "tableValues": "1"})

    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feTurbulence",
        {
            "type": "fractalNoise",
            "baseFrequency": "0.075",
            "numOctaves": "4",
            "seed": str(seed + 16),
            "result": "toothNoise",
        },
    )
    tc = ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComponentTransfer",
        {"in": "toothNoise", "result": "toothContrast"},
    )
    ET.SubElement(tc, f"{{{SVG_NS}}}feFuncR", {"type": "linear", "slope": "1.8", "intercept": "-0.4"})
    ET.SubElement(tc, f"{{{SVG_NS}}}feFuncG", {"type": "linear", "slope": "1.8", "intercept": "-0.4"})
    ET.SubElement(tc, f"{{{SVG_NS}}}feFuncA", {"type": "discrete", "tableValues": "1"})

    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feTurbulence",
        {
            "type": "fractalNoise",
            "baseFrequency": "0.028",
            "numOctaves": "4",
            "seed": str(seed + 34),
            "result": "skipNoise",
        },
    )

    # Exterior branch: strictly outside SourceGraphic
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feMorphology",
        {
            "class": "wc-ext-dilate",
            "in": "SourceGraphic",
            "operator": "dilate",
            "radius": f"{ext_dilate_r:.2f}",
            "result": "extDil",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feDisplacementMap",
        {
            "class": "wc-ext-macro",
            "in": "extDil",
            "in2": "macroContrast",
            "scale": f"{ext_macro_s:.2f}",
            "xChannelSelector": "R",
            "yChannelSelector": "G",
            "result": "extMacro",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feDisplacementMap",
        {
            "class": "wc-ext-tooth",
            "in": "extMacro",
            "in2": "toothContrast",
            "scale": f"{ext_tooth_s:.2f}",
            "xChannelSelector": "R",
            "yChannelSelector": "G",
            "result": "extJagged",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {"in": "extJagged", "in2": "SourceGraphic", "operator": "out", "result": "extOnly"},
    )

    # Interior branch: strictly inside SourceGraphic
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feMorphology",
        {
            "class": "wc-int-erode",
            "in": "SourceGraphic",
            "operator": "erode",
            "radius": f"{int_erode_r:.2f}",
            "result": "intErode",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feDisplacementMap",
        {
            "class": "wc-int-macro",
            "in": "intErode",
            "in2": "macroContrast",
            "scale": f"{int_macro_s:.2f}",
            "xChannelSelector": "R",
            "yChannelSelector": "G",
            "result": "intMacro",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feDisplacementMap",
        {
            "class": "wc-int-tooth",
            "in": "intMacro",
            "in2": "toothContrast",
            "scale": f"{int_tooth_s:.2f}",
            "xChannelSelector": "R",
            "yChannelSelector": "G",
            "result": "intJagged",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feColorMatrix",
        {
            "class": "wc-skip",
            "in": "skipNoise",
            "type": "matrix",
            "values": f"0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 {skip_slope:.2f} 0 0 0 {skip_offset:.2f}",
            "result": "skipMask",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {"in": "intJagged", "in2": "skipMask", "operator": "in", "result": "intBroken"},
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {"in": "intBroken", "in2": "SourceGraphic", "operator": "in", "result": "intOnly"},
    )

    # Seamless partition-of-unity combine along original boundary
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {
            "in": "extOnly",
            "in2": "intOnly",
            "operator": "arithmetic",
            "k1": "0",
            "k2": "1",
            "k3": "1",
            "k4": "0",
            "result": "combinedShape",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feGaussianBlur",
        {
            "class": "wc-blur",
            "in": "combinedShape",
            "stdDeviation": f"{blur_std:.2f}",
            "result": "softShape",
        },
    )

    # Mottled wash interior
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feColorMatrix",
        {
            "class": "wc-mottle",
            "in": "macroNoise",
            "type": "matrix",
            "values": f"0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 {mottle_slope:.3f} 0 0 0 {mottle_offset:.3f}",
            "result": "washAlpha",
        },
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {"in": "softShape", "in2": "washAlpha", "operator": "in", "result": "mottled"},
    )

    # Drying pigment-pooling rim
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feMorphology",
        {"in": "softShape", "operator": "erode", "radius": "3.2", "result": "inner"},
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feGaussianBlur",
        {"in": "inner", "stdDeviation": "1.8", "result": "innerBlur"},
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComposite",
        {"in": "softShape", "in2": "innerBlur", "operator": "out", "result": "edgeRing"},
    )
    ct_rim = ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feComponentTransfer",
        {"in": "edgeRing", "result": "darkEdge"},
    )
    ET.SubElement(
        ct_rim,
        f"{{{SVG_NS}}}feFuncA",
        {"class": "wc-rim", "type": "linear", "slope": f"{rim_slope:.3f}"},
    )
    ET.SubElement(
        wc_filter,
        f"{{{SVG_NS}}}feBlend",
        {"in": "mottled", "in2": "darkEdge", "mode": "multiply"},
    )

    wet_edge = ET.Element(
        f"{{{SVG_NS}}}filter",
        {
            "id": WC_WET_EDGE_ID,
            "filterUnits": "userSpaceOnUse",
            "x": "-40",
            "y": "-40",
            "width": fw,
            "height": fh,
        },
    )
    ET.SubElement(
        wet_edge,
        f"{{{SVG_NS}}}feTurbulence",
        {
            "type": "fractalNoise",
            "baseFrequency": "0.038",
            "numOctaves": "3",
            "seed": str(seed + 12),
            "result": "sNoise",
        },
    )
    sno = ET.SubElement(
        wet_edge,
        f"{{{SVG_NS}}}feComponentTransfer",
        {"in": "sNoise", "result": "sNoiseOpaque"},
    )
    ET.SubElement(sno, f"{{{SVG_NS}}}feFuncA", {"type": "discrete", "tableValues": "1"})
    ET.SubElement(
        wet_edge,
        f"{{{SVG_NS}}}feDisplacementMap",
        {
            "class": "wet-disp",
            "in": "SourceGraphic",
            "in2": "sNoiseOpaque",
            "scale": f"{wet_disp_s:.2f}",
            "xChannelSelector": "R",
            "yChannelSelector": "G",
            "result": "wetDisp",
        },
    )
    ET.SubElement(
        wet_edge,
        f"{{{SVG_NS}}}feGaussianBlur",
        {
            "class": "wet-blur",
            "in": "wetDisp",
            "stdDeviation": f"{wet_blur_std:.2f}",
        },
    )
    return wc_filter, wet_edge


def _hash2(ix_arr: np.ndarray, iy_arr: np.ndarray, s_val: int) -> np.ndarray:
    """Deterministic uint32 spatial hash mapped to float32 [0, 1]."""
    h = (
        ix_arr.astype(np.uint32) * np.uint32(374761393)
        + iy_arr.astype(np.uint32) * np.uint32(668265263)
        + np.uint32((s_val * 1442695041) & 0xFFFFFFFF)
    )
    h ^= h >> np.uint32(13)
    h *= np.uint32(1274126177)
    h ^= h >> np.uint32(16)
    return h.astype(np.float32) * (1.0 / 4294967295.0)


def _value_noise_2d(wx: np.ndarray, wy: np.ndarray, freq: float, seed_val: int) -> np.ndarray:
    fx = wx * freq
    fy = wy * freq
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    tx = (fx - ix)[None, :]
    ty = (fy - iy)[:, None]
    ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    uy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
    ix_row = ix[None, :]
    iy_col = iy[:, None]
    v00 = _hash2(ix_row, iy_col, seed_val)
    v10 = _hash2(ix_row + 1, iy_col, seed_val)
    v01 = _hash2(ix_row, iy_col + 1, seed_val)
    v11 = _hash2(ix_row + 1, iy_col + 1, seed_val)
    top = v00 + (v10 - v00) * ux
    bot = v01 + (v11 - v01) * ux
    return top + (bot - top) * uy


def _world_fbm(
    vx: float,
    vy: float,
    vw: float,
    vh: float,
    out_w: int,
    out_h: int,
    base_freq: float,
    octaves: int,
    seed: int,
) -> np.ndarray:
    """World-locked fractal noise (mean ~0.50, std ~0.165) upsampled cleanly to (out_h, out_w)."""
    gw = max(2, int(math.ceil(vw)))
    gh = max(2, int(math.ceil(vh)))
    wx = (np.arange(gw, dtype=np.float32) + 0.5) * (vw / gw) + float(vx)
    wy = (np.arange(gh, dtype=np.float32) + 0.5) * (vh / gh) + float(vy)
    acc = np.zeros((gh, gw), dtype=np.float32)
    amp = 1.0
    freq = float(base_freq)
    w_sum = 0.0
    for k in range(octaves):
        acc += _value_noise_2d(wx, wy, freq, seed + k * 37) * amp
        w_sum += amp
        amp *= 0.5
        freq *= 2.0
    norm = np.clip((acc / max(1e-6, w_sum) - 0.5) * 1.35 + 0.5, 0.0, 1.0)
    if gw == out_w and gh == out_h:
        return norm
    return cv2.resize(norm, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def apply_watercolor_filter_rgba(
    rgba: np.ndarray,
    vx: float,
    vy: float,
    scale: float,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Apply W3C wcFilter2 watercolor wash/bleed/gaps/rim in world coords; return premul uint8 RGBA."""
    h, w_px = rgba.shape[:2]
    vw = w_px / max(1e-6, float(scale))
    vh = h / max(1e-6, float(scale))

    w = max(0.0, min(1.0, float(cfg.get("wash", DEFAULT_WC_WASH)) / 100.0))
    e = max(0.0, min(1.0, float(cfg.get("exterior_bleed", DEFAULT_WC_BLEED)) / 100.0))
    i = max(0.0, min(1.0, float(cfg.get("interior_gaps", DEFAULT_WC_GAPS)) / 100.0))
    is_jagged = str(cfg.get("brush", DEFAULT_WC_BRUSH)).lower() != "smooth"
    seed = int(cfg.get("seed", DEFAULT_WC_SEED))
    s = WC_CANVAS_SCALE

    ext_dilate_r = 2.0 * e * s
    ext_macro_s = 26.0 * e * s
    ext_tooth_s = (10.0 * e * s) if is_jagged else 0.0

    int_erode_r = 1.6 * i * s
    int_macro_s = 26.0 * i * s
    int_tooth_s = (10.0 * i * s) if is_jagged else 0.0

    blur_std = (0.50 * max(w, e, i) * 1.15) if is_jagged else (1.50 * max(w, e, i))
    skip_slope = -12.0 * i
    skip_offset = 1.0 + 7.2 * i
    mottle_slope = 0.72 * w
    mottle_offset = 1.0 - 0.58 * w
    rim_slope = 0.68 * w

    src_a = rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    src_pm = (rgba[:, :, :3].astype(np.float32) * (1.0 / 255.0)) * src_a
    src_4 = np.concatenate([src_pm, src_a], axis=2)

    macro_r = _world_fbm(vx, vy, vw, vh, w_px, h, 0.015, 3, seed)
    macro_g = _world_fbm(vx, vy, vw, vh, w_px, h, 0.015, 3, seed + 101)
    macro_cr = np.clip(macro_r * 2.4 - 0.7, 0.0, 1.0)
    macro_cg = np.clip(macro_g * 2.4 - 0.7, 0.0, 1.0)

    if is_jagged:
        tooth_r = _world_fbm(vx, vy, vw, vh, w_px, h, 0.075, 4, seed + 16)
        tooth_g = _world_fbm(vx, vy, vw, vh, w_px, h, 0.075, 4, seed + 117)
        tooth_cr = np.clip(tooth_r * 1.8 - 0.4, 0.0, 1.0)
        tooth_cg = np.clip(tooth_g * 1.8 - 0.4, 0.0, 1.0)
    else:
        tooth_cr = tooth_cg = None

    skip_n = _world_fbm(vx, vy, vw, vh, w_px, h, 0.028, 4, seed + 34)

    grid_x, grid_y = np.meshgrid(
        np.arange(w_px, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )

    def _displace_4(img4: np.ndarray, cx: np.ndarray, cy: np.ndarray, disp_px: float) -> np.ndarray:
        if disp_px <= 0.05:
            return img4
        mx = grid_x + (cx - 0.5) * float(disp_px)
        my = grid_y + (cy - 0.5) * float(disp_px)
        return cv2.remap(
            img4,
            mx,
            my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )

    # Exterior branch: strictly outside SourceGraphic
    r_ext = int(round(ext_dilate_r * scale))
    ext_dil = (
        cv2.dilate(src_4, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ext + 1, 2 * r_ext + 1)))
        if r_ext >= 1
        else src_4
    )
    ext_macro = _displace_4(ext_dil, macro_cr, macro_cg, ext_macro_s * scale)
    if is_jagged and tooth_cr is not None and tooth_cg is not None:
        ext_jagged = _displace_4(ext_macro, tooth_cr, tooth_cg, ext_tooth_s * scale)
    else:
        ext_jagged = ext_macro
    ext_only = ext_jagged * (1.0 - src_a)

    # Interior branch: strictly inside SourceGraphic
    r_int = int(round(int_erode_r * scale))
    int_erode = (
        cv2.erode(src_4, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_int + 1, 2 * r_int + 1)))
        if r_int >= 1
        else src_4
    )
    int_macro = _displace_4(int_erode, macro_cr, macro_cg, int_macro_s * scale)
    if is_jagged and tooth_cr is not None and tooth_cg is not None:
        int_jagged = _displace_4(int_macro, tooth_cr, tooth_cg, int_tooth_s * scale)
    else:
        int_jagged = int_macro
    skip_mask = np.clip(skip_n * skip_slope + skip_offset, 0.0, 1.0)[:, :, None]
    int_only = int_jagged * (skip_mask * src_a)

    # Seamless partition-of-unity combine along original boundary
    comb_4 = np.clip(ext_only + int_only, 0.0, 1.0)
    sig_soft = max(0.3, blur_std * scale)
    soft_4 = cv2.GaussianBlur(comb_4, (0, 0), sigmaX=sig_soft, sigmaY=sig_soft)

    # Mottled wash interior
    wash_a = np.clip(macro_r * mottle_slope + mottle_offset, 0.0, 1.0)[:, :, None]
    mottled_4 = soft_4 * wash_a

    # Drying pigment-pooling rim
    r_rim = max(1, int(round(3.2 * scale)))
    inner = cv2.erode(
        soft_4[:, :, 3],
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1)),
    )
    inner_blur = cv2.GaussianBlur(inner, (0, 0), sigmaX=1.8 * scale, sigmaY=1.8 * scale)
    edge_f = (np.clip(1.0 - inner_blur, 0.0, 1.0) * rim_slope)[:, :, None]
    dark_pm = soft_4[:, :, :3] * edge_f
    dark_a = soft_4[:, :, 3:4] * edge_f
    m_pm = mottled_4[:, :, :3]
    m_a = mottled_4[:, :, 3:4]
    out_pm = dark_pm * (1.0 - m_a) + m_pm * (1.0 - dark_a) + m_pm * dark_pm
    out_a = m_a + dark_a - m_a * dark_a
    out_4 = np.concatenate([out_pm, out_a], axis=2)
    return np.clip(out_4 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def apply_fill_style_to_svg(
    root: ET.Element,
    cfg: dict[str, Any],
    always_embed_filters: bool = False,
    canvas_size: tuple[int, int] | None = None,
) -> None:
    """Mutate SVG DOM cleanly for marker or watercolor fill mode (idempotent)."""
    is_wc = str(cfg.get("style", DEFAULT_FILL_STYLE)).lower() == "watercolor"

    if canvas_size is not None:
        canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    else:
        vb = (root.get("viewBox") or "").replace(",", " ").split()
        if len(vb) == 4:
            try:
                canvas_w = max(1, int(round(float(vb[2]))))
                canvas_h = max(1, int(round(float(vb[3]))))
            except ValueError:
                canvas_w, canvas_h = 1920, 1080
        else:
            canvas_w, canvas_h = 1920, 1080

    defs = next((c for c in root if _local_tag(c.tag) == "defs"), None)
    if (is_wc or always_embed_filters) and defs is None:
        defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, defs)

    if defs is not None:
        for child in list(defs):
            if child.get("id") in (WC_FILTER_ID, WC_WET_EDGE_ID):
                defs.remove(child)
        if is_wc or always_embed_filters:
            wc_filter, wet_edge = build_watercolor_filters(cfg, canvas_size=(canvas_w, canvas_h))
            defs.insert(0, wet_edge)
            defs.insert(0, wc_filter)

    pad_px = mask_bleed_pad_px(cfg)

    for el in root.iter():
        tag = _local_tag(el.tag)
        eid = el.get("id", "")
        if tag == "g" and eid.endswith("_fills"):
            if is_wc:
                el.set("filter", f"url(#{WC_FILTER_ID})")
            else:
                el.attrib.pop("filter", None)
        elif tag == "mask" and eid.startswith("mask_") and eid.endswith("_fill"):
            if is_wc:
                el.set("x", "-40")
                el.set("y", "-40")
                el.set("width", str(canvas_w + 80))
                el.set("height", str(canvas_h + 80))
            else:
                el.set("x", "0")
                el.set("y", "0")
                el.set("width", str(canvas_w))
                el.set("height", str(canvas_h))

            children = list(el)
            wrap = next(
                (c for c in children if _local_tag(c.tag) == "g" and "wc-mask-wrap" in (c.get("class") or "")),
                None,
            )
            if is_wc:
                if wrap is None:
                    wrap = ET.Element(f"{{{SVG_NS}}}g", {"class": "wc-mask-wrap", "filter": f"url(#{WC_WET_EDGE_ID})"})
                    for ch in children:
                        el.remove(ch)
                        wrap.append(ch)
                    el.append(wrap)
                else:
                    wrap.set("filter", f"url(#{WC_WET_EDGE_ID})")
            else:
                if wrap is not None:
                    wrap.attrib.pop("filter", None)

            for sub in el.iter():
                if _local_tag(sub.tag) == "path":
                    orig_sw = sub.get("data-orig-sw")
                    if orig_sw is None:
                        orig_sw = sub.get("stroke-width") or "8.0"
                        sub.set("data-orig-sw", orig_sw)
                    try:
                        base_sw = float(orig_sw)
                    except ValueError:
                        base_sw = 8.0
                    sub.set("stroke-width", f"{(base_sw + pad_px) if is_wc else base_sw:.1f}")
