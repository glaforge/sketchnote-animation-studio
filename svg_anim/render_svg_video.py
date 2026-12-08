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

"""Deterministically render timeline.json + <slug>_structured.svg to 1080p 24fps MP4."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import ctypes
import ctypes.util
from functools import lru_cache
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import resvg_py

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
ROOT_SCRIPTS = THIS_DIR.parent / "scripts"
if str(ROOT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(ROOT_SCRIPTS))

from animate_svg import apply_background_overrides  # noqa: E402
from camera_pip import MedallionOverlayRenderer  # noqa: E402
from captions import CaptionOverlayRenderer, VALID_PRESETS  # noqa: E402
from generate_music import add_music_args, resolve_music_config  # noqa: E402
from hand_rig import composite_hand_rgba, eval_hand_at, sample_svg_path_polyline  # noqa: E402
from synth_audio import synthesize_audio  # noqa: E402
from watercolor import add_fill_style_args, apply_fill_style_to_svg, apply_watercolor_filter_rgba, mask_bleed_pad_px, resolve_fill_config  # noqa: E402

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

MAIN_SLOT_RE = re.compile(r"(__VIEWBOX__|__DISP_\d+__|__MASK_ATTR_\d+__|__MASK_\d+__|__HAND_[A-Z_]+__)")
MASK_SLOT_RE = re.compile(r"(__OFF_\d+__)")

_WORKER_STATE: dict[str, Any] = {}
_LIBRESVG_INIT = False
_LIBRESVG_HANDLE: Any = None


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _parse_hex_rgb(val: str | None) -> tuple[int, int, int] | None:
    if not val:
        return None
    s = val.strip().lower()
    if s in ("none", "transparent"):
        return None
    if not s.startswith("#"):
        return None
    hx = s[1:]
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return None
    try:
        return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    except ValueError:
        return None


@lru_cache(maxsize=16)
def _ffmpeg_has_encoder(encoder_name: str) -> bool:
    """Return True if the local ffmpeg binary advertises the requested encoder."""
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.STDOUT,
            text=True,
        )
    except Exception:
        return False
    return re.search(rf"\b{re.escape(encoder_name)}\b", out) is not None


def select_video_encoder(requested: str, crf: int, preset: str) -> tuple[str, list[str]]:
    """Select hardware VideoToolbox on macOS when available, or libx264 on Linux/Windows."""
    use_vt = False
    if requested == "videotoolbox":
        use_vt = _ffmpeg_has_encoder("h264_videotoolbox")
        if not use_vt:
            print(
                "[render_svg_video] warning: h264_videotoolbox not available; falling back to libx264",
                file=sys.stderr,
            )
    elif requested == "auto":
        if sys.platform == "darwin" and _ffmpeg_has_encoder("h264_videotoolbox"):
            use_vt = True

    if use_vt:
        vt_q = max(50, min(90, int(round(100.0 - crf * 1.15))))
        return "h264_videotoolbox", [
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            str(vt_q),
            "-pix_fmt",
            "yuv420p",
        ]

    return "libx264", [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        preset,
    ]


def _probe_libresvg() -> Any:
    """Optionally load a host libresvg shared library for direct raw RGBA rendering."""
    global _LIBRESVG_INIT, _LIBRESVG_HANDLE
    if _LIBRESVG_INIT:
        return _LIBRESVG_HANDLE
    _LIBRESVG_INIT = True

    candidates = []
    env_lib = os.environ.get("LIBRESVG_PATH")
    if env_lib:
        candidates.append(env_lib)
    found = ctypes.util.find_library("resvg")
    if found:
        candidates.append(found)

    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            if not hasattr(lib, "resvg_options_create") or not hasattr(lib, "resvg_render"):
                continue
            lib.resvg_options_create.restype = ctypes.c_void_p
            lib.resvg_options_destroy.argtypes = [ctypes.c_void_p]
            lib.resvg_parse_tree_from_data.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.resvg_parse_tree_from_data.restype = ctypes.c_int
            lib.resvg_tree_destroy.argtypes = [ctypes.c_void_p]
            lib.resvg_get_image_size.argtypes = [ctypes.c_void_p]

            class _ResvgSize(ctypes.Structure):
                _fields_ = [("width", ctypes.c_float), ("height", ctypes.c_float)]

            class _ResvgTransform(ctypes.Structure):
                _fields_ = [
                    ("a", ctypes.c_float),
                    ("b", ctypes.c_float),
                    ("c", ctypes.c_float),
                    ("d", ctypes.c_float),
                    ("e", ctypes.c_float),
                    ("f", ctypes.c_float),
                ]

            lib.resvg_get_image_size.restype = _ResvgSize
            lib.resvg_render.argtypes = [
                ctypes.c_void_p,
                _ResvgTransform,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
            ]
            _LIBRESVG_HANDLE = (lib, _ResvgTransform)
            break
        except Exception:
            continue
    return _LIBRESVG_HANDLE


def _rasterize_svg_rgba(svg_str: str, width: int, height: int) -> np.ndarray:
    """Rasterize an SVG string to straight uint8 RGBA (height, width, 4)."""
    lib_bundle = _probe_libresvg()
    if lib_bundle is not None:
        lib, transform_cls = lib_bundle
        svg_bytes = svg_str.encode("utf-8")
        opts = lib.resvg_options_create()
        tree_ptr = ctypes.c_void_p()
        try:
            rc = lib.resvg_parse_tree_from_data(svg_bytes, len(svg_bytes), opts, ctypes.byref(tree_ptr))
            if rc == 0 and tree_ptr.value:
                sz = lib.resvg_get_image_size(tree_ptr)
                if sz.width > 0 and sz.height > 0:
                    buf = np.zeros((height, width, 4), dtype=np.uint8)
                    tf = transform_cls(
                        float(width) / float(sz.width),
                        0.0,
                        0.0,
                        float(height) / float(sz.height),
                        0.0,
                        0.0,
                    )
                    lib.resvg_render(tree_ptr, tf, width, height, buf.ctypes.data)
                    # resvg_render outputs premultiplied RGBA; convert back to straight RGBA
                    a = buf[:, :, 3:4].astype(np.float32)
                    nz = a[:, :, 0] > 0
                    out = buf.copy()
                    if np.any(nz):
                        scale = np.zeros_like(a)
                        scale[nz] = 255.0 / a[nz]
                        out[:, :, :3] = np.clip(buf[:, :, :3].astype(np.float32) * scale + 0.5, 0.0, 255.0).astype(
                            np.uint8
                        )
                    return out
        finally:
            if tree_ptr.value:
                lib.resvg_tree_destroy(tree_ptr)
            if opts:
                lib.resvg_options_destroy(opts)

    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_str,
        width=width,
        height=height,
        skip_system_fonts=True,
    )
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to decode rasterized PNG ({width}x{height})")
    if img.ndim == 2:
        rgba = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    elif img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    else:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    return rgba


def _rgba_to_premul_f32(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert straight uint8 RGBA into (premul_rgb float32 [0..255], alpha float32 [0..1])."""
    a = rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    pm = rgba[:, :, :3].astype(np.float32) * a
    return pm, a


def _rgba_to_premul_u8(rgba: np.ndarray) -> np.ndarray:
    """Convert straight uint8 RGBA into premultiplied uint8 RGBA for artifact-free filtering."""
    out = np.empty_like(rgba)
    a = rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    out[:, :, :3] = np.clip(rgba[:, :, :3].astype(np.float32) * a + 0.5, 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = rgba[:, :, 3]
    return out


def _blend_premul_over_u8(dst_pm: np.ndarray, src_pm: np.ndarray) -> None:
    """Alpha-composite premultiplied uint8 src_pm SrcOver dst_pm in place."""
    sa = src_pm[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    inv_sa = 1.0 - sa
    dst_rgb = dst_pm[:, :, :3].astype(np.float32) * inv_sa + src_pm[:, :, :3].astype(np.float32)
    dst_a = dst_pm[:, :, 3:4].astype(np.float32) * inv_sa + src_pm[:, :, 3:4].astype(np.float32)
    dst_pm[:, :, :3] = np.clip(dst_rgb + 0.5, 0.0, 255.0).astype(np.uint8)
    dst_pm[:, :, 3:4] = np.clip(dst_a + 0.5, 0.0, 255.0).astype(np.uint8)


def _composite_art_onto_bg(
    art_pm_rgb: np.ndarray,
    art_a: np.ndarray,
    bg_rgb: np.ndarray,
    bg_multiply: bool,
) -> np.ndarray:
    """Composite premultiplied artwork onto opaque RGB backdrop (SrcOver or CSS multiply)."""
    if bg_multiply:
        # Cr = Cb * ((1 - a) + Cs_premul / 255)
        factor = (1.0 - art_a) + art_pm_rgb * (1.0 / 255.0)
        out = bg_rgb * factor
    else:
        out = bg_rgb * (1.0 - art_a) + art_pm_rgb
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def cubic_bezier_y(u: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if p1x == 0.0 and p1y == 0.0 and p2x == 1.0 and p2y == 1.0:
        return u
    t = u
    for _ in range(8):
        mt = 1.0 - t
        x = 3.0 * mt * mt * t * p1x + 3.0 * mt * t * t * p2x + t * t * t
        dx = 3.0 * mt * mt * p1x + 6.0 * mt * t * (p2x - p1x) + 3.0 * t * t * (1.0 - p2x)
        if abs(dx) < 1e-6:
            break
        t = max(0.0, min(1.0, t - (x - u) / dx))
    mt = 1.0 - t
    return 3.0 * mt * mt * t * p1y + 3.0 * mt * t * t * p2y + t * t * t


def eval_camera(
    camera_segments: list[dict[str, Any]],
    t: float,
    overview_box: tuple[float, float, float, float] = (0.0, 0.0, 1920.0, 1080.0),
) -> tuple[str, tuple[float, float, float, float]]:
    last_idx = len(camera_segments) - 1
    for i, seg in enumerate(camera_segments):
        if t <= seg["t1"] or i == last_idx:
            span = max(1e-6, seg["t1"] - seg["t0"])
            u = max(0.0, min(1.0, (t - seg["t0"]) / span))
            p1x, p1y, p2x, p2y = seg["spline"]
            a = cubic_bezier_y(u, p1x, p1y, p2x, p2y)
            f = seg["from"]
            to = seg["to"]
            x = f[0] + (to[0] - f[0]) * a
            y = f[1] + (to[1] - f[1]) * a
            w = f[2] + (to[2] - f[2]) * a
            h = f[3] + (to[3] - f[3]) * a
            return f"{x:.2f} {y:.2f} {w:.2f} {h:.2f}", (x, y, w, h)
    ox, oy, ow, oh = overview_box
    return f"{ox:g} {oy:g} {ow:g} {oh:g}", (ox, oy, ow, oh)


def _eval_camera_segment(camera_segments: list[dict[str, Any]], t: float) -> dict[str, Any]:
    last_idx = len(camera_segments) - 1
    for i, seg in enumerate(camera_segments):
        if t <= seg["t1"] or i == last_idx:
            return seg
    return camera_segments[-1]


def _prepare_clean_tree(
    svg_path: Path,
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    orig_paper_hex: str | None = None,
    fill_cfg: dict[str, Any] | None = None,
    out_size: tuple[int, int] = (1920, 1080),
    canvas_size: tuple[int, int] = (1920, 1080),
    bg_box: tuple[float, float, float, float] | list[float] | None = None,
) -> tuple[ET.Element, bool]:
    """Load structured SVG, strip SMIL/hand_rig, apply background & fill-style overrides."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    root.set("width", str(out_size[0]))
    root.set("height", str(out_size[1]))

    for parent in root.iter():
        to_remove = [c for c in list(parent) if _local_tag(c.tag) in ("animate", "animateTransform", "set")]
        for c in to_remove:
            parent.remove(c)
    for child in list(root):
        if child.get("id") == "hand_rig":
            root.remove(child)

    if bg_color is not None or bg_image is not None or bg_multiply or bg_box is not None:
        bg_meta = apply_background_overrides(
            root,
            bg_color=bg_color,
            bg_image=bg_image,
            bg_multiply=bg_multiply,
            orig_paper_hex=orig_paper_hex,
            bg_box=bg_box,
        )
        effective_multiply = bool(bg_meta.get("bg_multiply"))
    else:
        art_root = next((el for el in root.iter() if el.get("id") == "art_root"), None)
        style = (art_root.get("style") or "") if art_root is not None else ""
        effective_multiply = "mix-blend-mode" in style and "multiply" in style

    if fill_cfg is not None:
        apply_fill_style_to_svg(root, fill_cfg, canvas_size=canvas_size)

    return root, effective_multiply


def build_svg_template(
    svg_path: Path,
    timeline: dict[str, Any],
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    orig_paper_hex: str | None = None,
    with_hand: bool = True,
    fill_cfg: dict[str, Any] | None = None,
    out_size: tuple[int, int] = (1920, 1080),
    canvas_size: tuple[int, int] = (1920, 1080),
    bg_box: tuple[float, float, float, float] | list[float] | None = None,
) -> tuple[list[str], list[tuple[int, Any]], list[dict[str, Any]], list[tuple[list[str], list[int]]]]:
    """Pre-compile main SVG + per-mask templates, stripping completed masks when t >= t_end."""
    root, _ = _prepare_clean_tree(
        svg_path,
        bg_color=bg_color,
        bg_image=bg_image,
        bg_multiply=bg_multiply,
        orig_paper_hex=orig_paper_hex,
        fill_cfg=fill_cfg,
        out_size=out_size,
        canvas_size=canvas_size,
        bg_box=bg_box,
    )
    root.set("viewBox", "__VIEWBOX__")

    stroke_idx_by_id = {s["id"]: idx for idx, s in enumerate(timeline["strokes"])}
    stroke_len_by_id = {s["id"]: s["len"] for s in timeline["strokes"]}

    disp_specs: list[dict[str, Any]] = []
    disp_idx_by_gid: dict[str, int] = {}
    disp_idx_by_mask_id: dict[str, int] = {}
    mask_id_by_disp_idx: dict[int, str] = {}
    default_cull = [0.0, 0.0, float(canvas_size[0]), float(canvas_size[1])]
    for sec in timeline.get("sections", []):
        sid = sec["id"]
        cull = sec.get("cull_bbox") or default_cull

        ink_idx = len(disp_specs)
        ink_mask_id = f"mask_{sid}_ink"
        disp_specs.append(
            {
                "t_start": float(sec["t_ink_start"]),
                "t_end": float(sec["t_ink_end"]),
                "cull_bbox": cull,
                "count": int(sec.get("ink_count", 0)),
                "mask_id": ink_mask_id,
            }
        )
        disp_idx_by_gid[f"{sid}_ink"] = ink_idx
        disp_idx_by_mask_id[ink_mask_id] = ink_idx
        mask_id_by_disp_idx[ink_idx] = ink_mask_id

        fill_idx = len(disp_specs)
        fill_mask_id = f"mask_{sid}_fill"
        disp_specs.append(
            {
                "t_start": float(sec["t_fill_start"]),
                "t_end": float(sec["t_fill_end"]),
                "cull_bbox": cull,
                "count": int(sec.get("fill_count", 0)),
                "mask_id": fill_mask_id,
            }
        )
        disp_idx_by_gid[f"{sid}_fills"] = fill_idx
        disp_idx_by_gid[f"{sid}_white_overlays"] = fill_idx
        disp_idx_by_mask_id[fill_mask_id] = fill_idx
        mask_id_by_disp_idx[fill_idx] = fill_mask_id

    mask_templates: list[tuple[list[str], list[int]]] = [([], []) for _ in disp_specs]

    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "g":
            gid = elem.get("id", "")
            if gid in disp_idx_by_gid:
                d_idx = disp_idx_by_gid[gid]
                elem.set("display", f"__DISP_{d_idx:04d}__")
                if "mask" in elem.attrib:
                    del elem.attrib["mask"]
                elem.set("mask", f"__MASK_ATTR_{d_idx:04d}__")
        elif tag == "mask":
            mid = elem.get("id", "")
            if mid in disp_idx_by_mask_id:
                m_idx = disp_idx_by_mask_id[mid]
                child_chunks: list[str] = []
                for child in list(elem):
                    for sub in child.iter():
                        if _local_tag(sub.tag) == "path":
                            pid = sub.get("id", "")
                            if pid in stroke_idx_by_id:
                                s_idx = stroke_idx_by_id[pid]
                                sub.set("stroke-dasharray", f"{stroke_len_by_id[pid]:.2f}")
                                sub.set("stroke-dashoffset", f"__OFF_{s_idx:06d}__")
                    child_chunks.append(ET.tostring(child, encoding="unicode"))
                    elem.remove(child)
                elem.text = f"__MASK_{m_idx:04d}__"
                mask_raw = "".join(child_chunks)
                mask_raw = mask_raw.replace(' xmlns="http://www.w3.org/2000/svg"', "")
                m_parts = MASK_SLOT_RE.split(mask_raw)
                m_static: list[str] = []
                m_indices: list[int] = []
                for i, p in enumerate(m_parts):
                    if i % 2 == 0:
                        m_static.append(p)
                    else:
                        m_indices.append(int(p[6:-2]))
                mask_templates[m_idx] = (m_static, m_indices)

    template_str = ET.tostring(root, encoding="unicode")
    # Convert mask="__MASK_ATTR_XXXX__" attribute wrapper into a raw slot so completed groups drop mask="..." entirely.
    template_str = re.sub(r'mask="(__MASK_ATTR_\d+__)"', r"\1", template_str)

    parts = MAIN_SLOT_RE.split(template_str)
    static_parts: list[str] = []
    slot_meta: list[tuple[int, Any]] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            static_parts.append(part)
        elif part == "__VIEWBOX__":
            slot_meta.append((0, 0))
        elif part.startswith("__DISP_"):
            slot_meta.append((1, int(part[7:-2])))
        elif part.startswith("__MASK_ATTR_"):
            d_idx = int(part[12:-2])
            slot_meta.append((4, (d_idx, f'mask="url(#{mask_id_by_disp_idx[d_idx]})"')))
        elif part.startswith("__MASK_"):
            slot_meta.append((2, int(part[7:-2])))
        else:
            slot_meta.append((3, part))
    return static_parts, slot_meta, disp_specs, mask_templates


def _init_worker(
    static_parts: list[str],
    slot_meta: list[tuple[int, Any]],
    disp_specs: list[dict[str, Any]],
    mask_templates: list[tuple[list[str], list[int]]],
    timeline: dict[str, Any],
    width: int,
    height: int,
    with_hand: bool,
    fill_tool: str = "marker",
) -> None:
    _WORKER_STATE["static_parts"] = static_parts
    _WORKER_STATE["slot_meta"] = slot_meta
    _WORKER_STATE["disp_specs"] = [
        (float(d["t_start"]), float(d["t_end"]), tuple(float(v) for v in d["cull_bbox"]), int(d["count"]))
        for d in disp_specs
    ]
    _WORKER_STATE["mask_templates"] = mask_templates
    _WORKER_STATE["camera_segments"] = timeline["camera_segments"]
    _WORKER_STATE["hand_track"] = timeline.get("hand_track") if with_hand else None
    _WORKER_STATE["fill_tool"] = fill_tool
    _WORKER_STATE["strokes"] = [
        (float(s["begin"]), float(s["dur"]), float(s["end"]), float(s["len"]), f"{float(s['len']):.2f}")
        for s in timeline["strokes"]
    ]
    _WORKER_STATE["duration"] = float(timeline["duration"])
    _WORKER_STATE["fps"] = int(timeline["fps"])
    _WORKER_STATE["width"] = width
    _WORKER_STATE["height"] = height


def _eval_stroke_offset(stroke: tuple[float, float, float, float, str], t: float) -> str:
    begin, sdur, end, slen, slen_str = stroke
    if t <= begin:
        return slen_str
    if t >= end:
        return "0"
    frac = (t - begin) / max(1e-6, sdur)
    return f"{slen * (1.0 - frac):.2f}"


def _render_time_svg_rgb(
    static_parts: list[str],
    slot_meta: list[tuple[int, Any]],
    disp_specs: list[tuple[float, float, tuple[float, float, float, float], int]],
    mask_templates: list[tuple[list[str], list[int]]],
    camera_segments: list[dict[str, Any]],
    strokes: list[tuple[float, float, float, float, str]],
    hand_track: dict[str, Any] | None,
    width: int,
    height: int,
    t: float,
    fill_tool: str = "marker",
) -> np.ndarray:
    """Render frame at time t via resvg (with completed masks stripped), returning uint8 RGB (H, W, 3)."""
    vb, (vx, vy, vw, vh) = eval_camera(camera_segments, t)
    vx1 = vx + vw
    vy1 = vy + vh

    is_visible: list[bool] = []
    needs_mask: list[bool] = []
    disps: list[str] = []
    for t_start, t_end, (cx0, cy0, cx1, cy1), count in disp_specs:
        vis = not (count == 0 or t <= t_start or vx1 < cx0 or vx > cx1 or vy1 < cy0 or vy > cy1)
        active_mask = vis and (t < t_end)
        is_visible.append(vis)
        needs_mask.append(active_mask)
        disps.append("inline" if vis else "none")

    mask_bodies: list[str] = []
    for active_mask, (m_static, m_indices) in zip(needs_mask, mask_templates):
        if not active_mask or not m_static:
            mask_bodies.append("")
        else:
            m_out = [m_static[0]]
            for s_idx, m_sp in zip(m_indices, m_static[1:]):
                m_out.append(_eval_stroke_offset(strokes[s_idx], t))
                m_out.append(m_sp)
            mask_bodies.append("".join(m_out))

    out: list[str] = [static_parts[0]]
    for (kind, idx), sp in zip(slot_meta, static_parts[1:]):
        if kind == 0:
            out.append(vb)
        elif kind == 1:
            out.append(disps[idx])
        elif kind == 2:
            out.append(mask_bodies[idx])
        elif kind == 4:
            d_idx, attr_txt = idx
            out.append(attr_txt if needs_mask[d_idx] else "")
        else:
            out.append("")
        out.append(sp)
    svg_str = "".join(out)

    rgba = _rasterize_svg_rgba(svg_str, width, height)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    if hand_track is not None:
        ev = eval_hand_at(hand_track, (vx, vy, vw, vh), t)
        if ev["vis"]:
            rgb = composite_hand_rgba(rgb, ev, (vx, vy, vw, vh), fill_tool=fill_tool)
    return rgb


def _render_time(t: float) -> bytes:
    st = _WORKER_STATE
    rgb = _render_time_svg_rgb(
        st["static_parts"],
        st["slot_meta"],
        st["disp_specs"],
        st["mask_templates"],
        st["camera_segments"],
        st["strokes"],
        st["hand_track"],
        st["width"],
        st["height"],
        t,
        fill_tool=st.get("fill_tool", "marker"),
    )
    return rgb.tobytes()


# ---------------------------------------------------------------------------
# Fast Cached-Backdrop + Dirty-Rect Mask Rasterization Renderer
# ---------------------------------------------------------------------------


def _serialize_fragment_svg(
    elements: list[ET.Element],
    viewbox: tuple[float, float, float, float],
    width: int,
    height: int,
    defs_el: ET.Element | None = None,
) -> str:
    """Wrap one or more SVG elements in a clean standalone SVG document."""
    vx, vy, vw, vh = viewbox
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "viewBox": f"{vx:.3f} {vy:.3f} {vw:.3f} {vh:.3f}",
            "width": str(width),
            "height": str(height),
        },
    )
    if defs_el is not None and len(defs_el) > 0:
        root.append(defs_el)
    for el in elements:
        root.append(el)
    return ET.tostring(root, encoding="unicode")


def _strip_group_for_static_render(el: ET.Element) -> ET.Element:
    """Clone an artwork <g> cleanly without mask=... or display=... attributes."""
    cloned = copy.deepcopy(el)
    cloned.attrib.pop("mask", None)
    cloned.attrib.pop("display", None)
    return cloned


def _warp_from_5k(
    src_5k: np.ndarray,
    s5k: float,
    cam_box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray:
    """Crop/downsample a 5K canvas smoothly to cam_box at (width, height) with exact pixel-center alignment."""
    vx, vy, vw, vh = cam_box
    sx = (vw * s5k) / float(width)
    sy = (vh * s5k) / float(height)
    m_inv = np.array(
        [
            [sx, 0.0, vx * s5k + 0.5 * (sx - 1.0)],
            [0.0, sy, vy * s5k + 0.5 * (sy - 1.0)],
        ],
        dtype=np.float32,
    )
    bmode = cv2.BORDER_CONSTANT if src_5k.shape[2] == 4 else cv2.BORDER_REPLICATE
    return cv2.warpAffine(
        src_5k,
        m_inv,
        (width, height),
        flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
        borderMode=bmode,
        borderValue=(0, 0, 0, 0),
    )


def _stroke_screen_rect(
    xs: np.ndarray,
    ys: np.ndarray,
    stroke_w: float,
    cam_box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Compute clamped screen pixel bounding box for a stroke polyline + half stroke width."""
    if len(xs) == 0:
        return None
    vx, vy, vw, vh = cam_box
    sx = width / vw
    sy = height / vh
    pad = int(math.ceil(0.5 * stroke_w * max(sx, sy))) + 4
    x0 = int(math.floor((float(xs.min()) - vx) * sx)) - pad
    y0 = int(math.floor((float(ys.min()) - vy) * sy)) - pad
    x1 = int(math.ceil((float(xs.max()) - vx) * sx)) + pad
    y1 = int(math.ceil((float(ys.max()) - vy) * sy)) + pad
    x0 = max(0, min(width, x0))
    y0 = max(0, min(height, y0))
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _rasterize_stroke_into_mask(
    mask_u8: np.ndarray,
    stroke: dict[str, Any],
    frac: float,
    cam_box: tuple[float, float, float, float],
    width: int,
    height: int,
    offset_xy: tuple[int, int] = (0, 0),
) -> tuple[int, int, int, int] | None:
    """Rasterize stroke up to arc fraction frac [0..1] into mask_u8 via 2x supersampled round strokes."""
    if frac <= 0.0:
        return None

    xs = stroke["xs"]
    ys = stroke["ys"]
    cum_s = stroke["cum_s"]
    total_s = stroke["total_s"]
    stroke_w = stroke["stroke_w"]
    if len(xs) == 0:
        return None

    if frac >= 1.0 or total_s <= 1e-4:
        sub_xs = xs
        sub_ys = ys
    else:
        target_s = min(total_s, stroke["dash_len"] * frac)
        if target_s <= 1e-4:
            sub_xs = xs[:1]
            sub_ys = ys[:1]
        else:
            k = int(np.searchsorted(cum_s, target_s, side="right"))
            if k >= len(xs):
                sub_xs = xs
                sub_ys = ys
            else:
                k0 = max(0, k - 1)
                s0 = float(cum_s[k0])
                s1 = float(cum_s[k])
                alpha = (target_s - s0) / max(1e-6, s1 - s0)
                alpha = max(0.0, min(1.0, alpha))
                tip_x = float(xs[k0]) + (float(xs[k]) - float(xs[k0])) * alpha
                tip_y = float(ys[k0]) + (float(ys[k]) - float(ys[k0])) * alpha
                sub_xs = np.append(xs[: k0 + 1], np.float32(tip_x))
                sub_ys = np.append(ys[: k0 + 1], np.float32(tip_y))

    vx, vy, vw, vh = cam_box
    sx = width / vw
    sy = height / vh
    stroke_w_px = stroke_w * 0.5 * (sx + sy)
    pad = int(math.ceil(0.5 * stroke_w_px)) + 4

    px_f = (sub_xs - vx) * sx
    py_f = (sub_ys - vy) * sy

    ox, oy = offset_xy
    mh, mw = mask_u8.shape[:2]
    x0 = max(0, int(math.floor(float(px_f.min()))) - pad - ox)
    y0 = max(0, int(math.floor(float(py_f.min()))) - pad - oy)
    x1 = min(mw, int(math.ceil(float(px_f.max()))) + pad - ox)
    y1 = min(mh, int(math.ceil(float(py_f.max()))) + pad - oy)
    if x1 <= x0 or y1 <= y0:
        return None

    rw = x1 - x0
    rh = y1 - y0
    # 2x supersampled patch with 3-bit subpixel coordinates for crisp anti-aliased round caps/joins.
    ss = 2
    shift = 3
    sub_scale = float(1 << shift)
    patch_hi = np.zeros((rh * ss, rw * ss), dtype=np.uint8)

    lx = (px_f - (x0 + ox)) * ss
    ly = (py_f - (y0 + oy)) * ss
    pts = np.stack([np.round(lx * sub_scale), np.round(ly * sub_scale)], axis=1).astype(np.int32)

    thick_hi = max(1, int(round(stroke_w_px * ss)))
    if len(pts) == 1 or (len(pts) > 1 and np.all(pts == pts[0])):
        rad_hi = max(1, int(round(0.5 * stroke_w_px * ss * sub_scale)))
        cv2.circle(
            patch_hi,
            (int(pts[0, 0]), int(pts[0, 1])),
            rad_hi,
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
            shift=shift,
        )
    else:
        cv2.polylines(
            patch_hi,
            [pts.reshape(-1, 1, 2)],
            False,
            255,
            thickness=thick_hi,
            lineType=cv2.LINE_AA,
            shift=shift,
        )

    patch_lo = cv2.resize(patch_hi, (rw, rh), interpolation=cv2.INTER_AREA)
    np.maximum(mask_u8[y0:y1, x0:x1], patch_lo, out=mask_u8[y0:y1, x0:x1])
    return (x0 + ox, y0 + oy, x1 + ox, y1 + oy)


def _merge_rects(rects: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[2] for r in rects)
    y1 = max(r[3] for r in rects)
    return (x0, y0, x1, y1) if (x1 > x0 and y1 > y0) else None


class _FastSvgVideoRenderer:
    """Cached-backdrop + 5K-pan + dirty-rect incremental mask renderer."""

    def __init__(
        self,
        svg_path: Path,
        timeline: dict[str, Any],
        width: int,
        height: int,
        bg_color: str | None = None,
        bg_image: Path | None = None,
        bg_multiply: bool = False,
        orig_paper_hex: str | None = None,
        with_hand: bool = True,
        fill_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        canvas_meta = timeline.get("canvas") or {}
        self.canvas_w = int(canvas_meta.get("width", 1920))
        self.canvas_h = int(canvas_meta.get("height", 1080))
        out_meta = timeline.get("output") or canvas_meta
        ov_raw = out_meta.get("viewBox") or [0.0, 0.0, float(self.canvas_w), float(self.canvas_h)]
        self.overview_box = (float(ov_raw[0]), float(ov_raw[1]), float(ov_raw[2]), float(ov_raw[3]))
        bg_raw = (timeline.get("output") or {}).get("bg_box") or [0.0, 0.0, float(self.canvas_w), float(self.canvas_h)]
        self.bg_box = (float(bg_raw[0]), float(bg_raw[1]), float(bg_raw[2]), float(bg_raw[3]))
        self.s5k = 2.5
        self.w5k = int(round(self.canvas_w * self.s5k))
        self.h5k = int(round(self.canvas_h * self.s5k))
        self.timeline = timeline
        self.camera_segments = timeline["camera_segments"]
        self.hand_track = timeline.get("hand_track") if with_hand else None
        self.fill_cfg = resolve_fill_config(None, fill_cfg if fill_cfg is not None else timeline.get("fill_style"))
        self.is_watercolor = self.fill_cfg.get("style") == "watercolor"
        self.fill_tool = "brush" if self.is_watercolor else "marker"

        self.root, self.bg_multiply = _prepare_clean_tree(
            svg_path,
            bg_color=bg_color,
            bg_image=bg_image,
            bg_multiply=bg_multiply,
            orig_paper_hex=orig_paper_hex,
            fill_cfg=self.fill_cfg,
            out_size=(width, height),
            canvas_size=(self.canvas_w, self.canvas_h),
            bg_box=self.bg_box,
        )

        # Keep non-reveal <defs> (e.g. gradients/clipPaths) if present.
        raw_defs = next((c for c in self.root if _local_tag(c.tag) == "defs"), None)
        self.shared_defs: ET.Element | None = None
        self.mask_strokes_by_id: dict[str, dict[str, dict[str, Any]]] = {}
        if raw_defs is not None:
            kept_defs = ET.Element(f"{{{SVG_NS}}}defs")
            for child in list(raw_defs):
                tag = _local_tag(child.tag)
                cid = child.get("id", "")
                if tag == "mask" and cid.startswith("mask_") and (cid.endswith("_ink") or cid.endswith("_fill")):
                    smap: dict[str, dict[str, Any]] = {}
                    for sub in child.iter():
                        if _local_tag(sub.tag) == "path":
                            pid = sub.get("id", "")
                            d_attr = sub.get("d", "")
                            if not pid or not d_attr:
                                continue
                            try:
                                sw = float(sub.get("stroke-width") or "2.0")
                            except ValueError:
                                sw = 2.0
                            cum_s, xs, ys = sample_svg_path_polyline(d_attr, curve_steps=10)
                            smap[pid] = {
                                "xs": np.asarray(xs, dtype=np.float32),
                                "ys": np.asarray(ys, dtype=np.float32),
                                "cum_s": np.asarray(cum_s, dtype=np.float32),
                                "total_s": float(cum_s[-1]) if cum_s else 0.0,
                                "stroke_w": sw,
                            }
                    self.mask_strokes_by_id[cid] = smap
                else:
                    kept_defs.append(copy.deepcopy(child))
            if len(kept_defs) > 0:
                self.shared_defs = kept_defs

        # Parse #bg_layer: fast solid-RGB shortcut or single 5K backdrop raster covering bg_box.
        bg_layer = next((el for el in self.root.iter() if el.get("id") == "bg_layer"), None)
        self.solid_bg_rgb: tuple[int, int, int] | None = None
        self.bg_5k_rgb: np.ndarray | None = None
        self.bg_s = min(2.5, 4800.0 / max(1.0, max(self.bg_box[2], self.bg_box[3])))
        if bg_layer is not None:
            children = list(bg_layer)
            if len(children) == 1 and _local_tag(children[0].tag) == "rect":
                rgb_val = _parse_hex_rgb(children[0].get("fill"))
                op_val = float(children[0].get("fill-opacity") or "1.0")
                if rgb_val is not None and op_val >= 0.999:
                    self.solid_bg_rgb = rgb_val
            if self.solid_bg_rgb is None:
                bg_w_px = max(2, int(round(self.bg_box[2] * self.bg_s)))
                bg_h_px = max(2, int(round(self.bg_box[3] * self.bg_s)))
                bg_svg = _serialize_fragment_svg(
                    [copy.deepcopy(bg_layer)],
                    self.bg_box,
                    bg_w_px,
                    bg_h_px,
                    self.shared_defs,
                )
                bg_rgba = _rasterize_svg_rgba(bg_svg, bg_w_px, bg_h_px)
                self.bg_5k_rgb = np.ascontiguousarray(bg_rgba[:, :, :3])
        else:
            self.solid_bg_rgb = (255, 255, 255)

        # Map each section's unmasked SVG groups (<g id="{sid}_{fills|ink|white_overlays}">).
        art_root = next((el for el in self.root.iter() if el.get("id") == "art_root"), None)
        groups_by_id: dict[str, ET.Element] = {}
        search_parent = art_root if art_root is not None else self.root
        for child in list(search_parent):
            if _local_tag(child.tag) == "g" and child.get("id"):
                groups_by_id[child.get("id", "")] = child

        self.sections: list[dict[str, Any]] = []
        self.sec_by_id: dict[str, dict[str, Any]] = {}
        strokes_by_sec_stage: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s in timeline["strokes"]:
            key = (s["sec_id"], s["stage"])
            strokes_by_sec_stage.setdefault(key, []).append(s)

        for idx, sec in enumerate(timeline.get("sections", [])):
            sid = sec["id"]
            fills_el = groups_by_id.get(f"{sid}_fills")
            ink_el = groups_by_id.get(f"{sid}_ink")
            white_el = groups_by_id.get(f"{sid}_white_overlays")

            ink_map = self.mask_strokes_by_id.get(f"mask_{sid}_ink", {})
            fill_map = self.mask_strokes_by_id.get(f"mask_{sid}_fill", {})

            ink_strokes = []
            for st in strokes_by_sec_stage.get((sid, "ink"), []):
                geom = ink_map.get(st["id"])
                if geom is not None:
                    ink_strokes.append(
                        {
                            **geom,
                            "begin": float(st["begin"]),
                            "dur": float(st["dur"]),
                            "end": float(st["end"]),
                            "dash_len": float(st["len"]),
                        }
                    )
            ink_strokes.sort(key=lambda item: item["begin"])

            fill_strokes = []
            for st in strokes_by_sec_stage.get((sid, "fill"), []):
                geom = fill_map.get(st["id"])
                if geom is not None:
                    fill_strokes.append(
                        {
                            **geom,
                            "begin": float(st["begin"]),
                            "dur": float(st["dur"]),
                            "end": float(st["end"]),
                            "dash_len": float(st["len"]),
                        }
                    )
            fill_strokes.sort(key=lambda item: item["begin"])

            cull = tuple(float(v) for v in (sec.get("cull_bbox") or [0.0, 0.0, float(self.canvas_w), float(self.canvas_h)]))
            if self.is_watercolor:
                pad = mask_bleed_pad_px(self.fill_cfg) + 12.0
                cull = (
                    max(0.0, cull[0] - pad),
                    max(0.0, cull[1] - pad),
                    min(float(self.canvas_w), cull[2] + pad),
                    min(float(self.canvas_h), cull[3] + pad),
                )
            entry = {
                "index": idx,
                "order": int(sec["order"]),
                "id": sid,
                "cull_bbox": cull,
                "t_ink_start": float(sec["t_ink_start"]),
                "t_ink_end": float(sec["t_ink_end"]),
                "t_fill_start": float(sec["t_fill_start"]),
                "t_fill_end": float(sec["t_fill_end"]),
                "t_done": max(float(sec["t_ink_end"]), float(sec["t_fill_end"])),
                "fills_el": _strip_group_for_static_render(fills_el) if fills_el is not None else None,
                "ink_el": _strip_group_for_static_render(ink_el) if ink_el is not None else None,
                "white_el": _strip_group_for_static_render(white_el) if white_el is not None else None,
                "ink_strokes": ink_strokes,
                "fill_strokes": fill_strokes,
            }
            self.sections.append(entry)
            self.sec_by_id[sid] = entry

        # Persistent 5K premultiplied artwork canvas for transitions + baked section tracking.
        self.art_5k_pm = np.zeros((self.h5k, self.w5k, 4), dtype=np.uint8)
        self.wc_fills_5k_pm = np.zeros((self.h5k, self.w5k, 4), dtype=np.uint8) if self.is_watercolor else None
        self.baked_up_to = 0

        # Active locked-section state.
        self._active_sec_key: tuple[str, str] | None = None
        self._sec_state: dict[str, Any] | None = None

        # Final 1080p hero overview cache.
        self._final_overview_rgb: np.ndarray | None = None

        # Pre-sorted stroke intervals for quick check during camera motion.
        self._all_intervals = sorted((float(s["begin"]), float(s["end"])) for s in timeline["strokes"])

        # Lazy fallback template (only compiled if strokes ever overlap camera motion).
        self._legacy_template: tuple[Any, ...] | None = None

    def _get_bg_rgb(self, cam_box: tuple[float, float, float, float]) -> np.ndarray:
        if self.solid_bg_rgb is not None:
            r, g, b = self.solid_bg_rgb
            out = np.empty((self.height, self.width, 3), dtype=np.uint8)
            out[:, :, 0] = r
            out[:, :, 1] = g
            out[:, :, 2] = b
            return out
        assert self.bg_5k_rgb is not None
        vx, vy, vw, vh = cam_box
        shifted_box = (vx - self.bg_box[0], vy - self.bg_box[1], vw, vh)
        return _warp_from_5k(self.bg_5k_rgb, self.bg_s, shifted_box, self.width, self.height)

    def _get_tight_defs(self, bbox: tuple[float, float, float, float]) -> ET.Element | None:
        if not self.is_watercolor or self.shared_defs is None:
            return self.shared_defs
        defs_copy = copy.deepcopy(self.shared_defs)
        for ch in defs_copy:
            if ch.get("id") == "wc_fill_filter":
                ch.set("x", f"{bbox[0]:.1f}")
                ch.set("y", f"{bbox[1]:.1f}")
                ch.set("width", f"{bbox[2]:.1f}")
                ch.set("height", f"{bbox[3]:.1f}")
        return defs_copy

    def _get_wc_fills_5k(self, sec: dict[str, Any]) -> tuple[np.ndarray, int, int, int, int] | None:
        if sec["fills_el"] is None:
            return None
        if "_wc_fills_5k" in sec:
            return sec["_wc_fills_5k"]
        cx0, cy0, cx1, cy1 = sec["cull_bbox"]
        px0 = max(0, int(math.floor(cx0 * self.s5k)))
        py0 = max(0, int(math.floor(cy0 * self.s5k)))
        px1 = min(self.w5k, int(math.ceil(cx1 * self.s5k)))
        py1 = min(self.h5k, int(math.ceil(cy1 * self.s5k)))
        pw = max(2, px1 - px0)
        ph = max(2, py1 - py0)
        vx = px0 / self.s5k
        vy = py0 / self.s5k
        vw = pw / self.s5k
        vh = ph / self.s5k
        el_clean = copy.deepcopy(sec["fills_el"])
        el_clean.attrib.pop("filter", None)
        frag_svg = _serialize_fragment_svg(
            [el_clean],
            (vx, vy, vw, vh),
            pw,
            ph,
            None,
        )
        rgba = _rasterize_svg_rgba(frag_svg, pw, ph)
        pm_u8 = apply_watercolor_filter_rgba(rgba, vx, vy, self.s5k, self.fill_cfg)
        res = (pm_u8, px0, py0, pw, ph)
        sec["_wc_fills_5k"] = res
        return res

    def _warp_tile_5k(
        self,
        tile_pm: np.ndarray,
        px0: int,
        py0: int,
        cam_box: tuple[float, float, float, float],
    ) -> np.ndarray:
        vx, vy, vw, vh = cam_box
        sx = (vw * self.s5k) / float(self.width)
        sy = (vh * self.s5k) / float(self.height)
        m_inv = np.array(
            [
                [sx, 0.0, vx * self.s5k - px0 + 0.5 * (sx - 1.0)],
                [0.0, sy, vy * self.s5k - py0 + 0.5 * (sy - 1.0)],
            ],
            dtype=np.float32,
        )
        interp = (cv2.INTER_AREA if sx >= 1.0 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(
            tile_pm,
            m_inv,
            (self.width, self.height),
            flags=interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    def _bake_sections_through(self, t: float) -> None:
        while self.baked_up_to < len(self.sections):
            sec = self.sections[self.baked_up_to]
            if t < sec["t_done"] - 1e-6:
                break
            if self.is_watercolor:
                wc_tile = self._get_wc_fills_5k(sec)
                if wc_tile is not None:
                    pm_u8, px0, py0, pw, ph = wc_tile
                    assert self.wc_fills_5k_pm is not None
                    _blend_premul_over_u8(self.wc_fills_5k_pm[py0 : py0 + ph, px0 : px0 + pw], pm_u8)
                    _blend_premul_over_u8(self.art_5k_pm[py0 : py0 + ph, px0 : px0 + pw], pm_u8)
                vec_els = [el for el in (sec["ink_el"], sec["white_el"]) if el is not None]
                if vec_els:
                    cx0, cy0, cx1, cy1 = sec["cull_bbox"]
                    px0 = max(0, int(math.floor(cx0 * self.s5k)))
                    py0 = max(0, int(math.floor(cy0 * self.s5k)))
                    px1 = min(self.w5k, int(math.ceil(cx1 * self.s5k)))
                    py1 = min(self.h5k, int(math.ceil(cy1 * self.s5k)))
                    pw = max(2, px1 - px0)
                    ph = max(2, py1 - py0)
                    vx, vy, vw, vh = px0 / self.s5k, py0 / self.s5k, pw / self.s5k, ph / self.s5k
                    frag_svg = _serialize_fragment_svg(vec_els, (vx, vy, vw, vh), pw, ph, self.shared_defs)
                    rgba = _rasterize_svg_rgba(frag_svg, pw, ph)
                    pm_u8 = _rgba_to_premul_u8(rgba)
                    _blend_premul_over_u8(self.art_5k_pm[py0 : py0 + ph, px0 : px0 + pw], pm_u8)
            else:
                els = [el for el in (sec["fills_el"], sec["ink_el"], sec["white_el"]) if el is not None]
                if els:
                    cx0, cy0, cx1, cy1 = sec["cull_bbox"]
                    px0 = max(0, int(math.floor(cx0 * self.s5k)))
                    py0 = max(0, int(math.floor(cy0 * self.s5k)))
                    px1 = min(self.w5k, int(math.ceil(cx1 * self.s5k)))
                    py1 = min(self.h5k, int(math.ceil(cy1 * self.s5k)))
                    pw = max(2, px1 - px0)
                    ph = max(2, py1 - py0)
                    vx = px0 / self.s5k
                    vy = py0 / self.s5k
                    vw = pw / self.s5k
                    vh = ph / self.s5k
                    frag_svg = _serialize_fragment_svg(els, (vx, vy, vw, vh), pw, ph, self.shared_defs)
                    rgba = _rasterize_svg_rgba(frag_svg, pw, ph)
                    pm_u8 = _rgba_to_premul_u8(rgba)
                    _blend_premul_over_u8(self.art_5k_pm[py0 : py0 + ph, px0 : px0 + pw], pm_u8)
            self.baked_up_to += 1

    def _init_section_cache(self, sec: dict[str, Any], cam_box: tuple[float, float, float, float]) -> dict[str, Any]:
        vx, vy, vw, vh = cam_box
        vx1, vy1 = vx + vw, vy + vh

        if self.is_watercolor:
            self._bake_sections_through(sec["t_ink_start"])
            assert self.wc_fills_5k_pm is not None
            prior_wc = _warp_from_5k(self.wc_fills_5k_pm, self.s5k, cam_box, self.width, self.height)
            p_pm = prior_wc[:, :, :3].astype(np.float32)
            p_a = prior_wc[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
            prior_vec_els: list[ET.Element] = []
            for psec in self.sections[: sec["index"]]:
                cx0, cy0, cx1, cy1 = psec["cull_bbox"]
                if vx1 < cx0 or vx > cx1 or vy1 < cy0 or vy > cy1:
                    continue
                for el in (psec["ink_el"], psec["white_el"]):
                    if el is not None:
                        prior_vec_els.append(el)
            if prior_vec_els:
                prior_svg = _serialize_fragment_svg(prior_vec_els, cam_box, self.width, self.height, self.shared_defs)
                v_pm, v_a = _rgba_to_premul_f32(_rasterize_svg_rgba(prior_svg, self.width, self.height))
                inv_va = 1.0 - v_a
                p_pm = p_pm * inv_va + v_pm
                p_a = p_a * inv_va + v_a
        else:
            prior_els: list[ET.Element] = []
            for psec in self.sections[: sec["index"]]:
                cx0, cy0, cx1, cy1 = psec["cull_bbox"]
                if vx1 < cx0 or vx > cx1 or vy1 < cy0 or vy > cy1:
                    continue
                for el in (psec["fills_el"], psec["ink_el"], psec["white_el"]):
                    if el is not None:
                        prior_els.append(el)

            if prior_els:
                prior_svg = _serialize_fragment_svg(prior_els, cam_box, self.width, self.height, self.shared_defs)
                p_pm, p_a = _rgba_to_premul_f32(_rasterize_svg_rgba(prior_svg, self.width, self.height))
            else:
                p_pm = np.zeros((self.height, self.width, 3), dtype=np.float32)
                p_a = np.zeros((self.height, self.width, 1), dtype=np.float32)

        def _render_layer(el: ET.Element | None) -> tuple[np.ndarray, np.ndarray] | None:
            if el is None:
                return None
            svg = _serialize_fragment_svg([el], cam_box, self.width, self.height, self.shared_defs)
            return _rgba_to_premul_f32(_rasterize_svg_rgba(svg, self.width, self.height))

        if self.is_watercolor:
            wc_tile = self._get_wc_fills_5k(sec)
            if wc_tile is not None:
                pm_u8, px0, py0, _, _ = wc_tile
                warped = self._warp_tile_5k(pm_u8, px0, py0, cam_box)
                fills_layer: tuple[np.ndarray, np.ndarray] | None = (
                    warped[:, :, :3].astype(np.float32),
                    warped[:, :, 3:4].astype(np.float32) * (1.0 / 255.0),
                )
            else:
                fills_layer = None
        else:
            fills_layer = _render_layer(sec["fills_el"])
        ink_layer = _render_layer(sec["ink_el"])
        white_layer = _render_layer(sec["white_el"])
        bg_rgb_f32 = self._get_bg_rgb(cam_box).astype(np.float32)

        clean_rgb = _composite_art_onto_bg(p_pm, p_a, bg_rgb_f32, self.bg_multiply)

        return {
            "sec": sec,
            "cam_box": cam_box,
            "p_pm": p_pm,
            "p_a": p_a,
            "fills_layer": fills_layer,
            "ink_layer": ink_layer,
            "white_layer": white_layer,
            "bg_rgb_f32": bg_rgb_f32,
            "committed_ink": np.zeros((self.height, self.width), dtype=np.uint8),
            "committed_fill": np.zeros((self.height, self.width), dtype=np.uint8),
            "clean_rgb": clean_rgb,
            "ink_cursor": 0,
            "fill_cursor": 0,
            "prev_ink_rects": [],
            "prev_fill_rects": [],
        }

    def _update_section_dirty_rect(self, st: dict[str, Any], t: float) -> None:
        sec = st["sec"]
        cam_box = st["cam_box"]
        dirty_rects: list[tuple[int, int, int, int]] = []

        ink_strokes = sec["ink_strokes"]
        committed_ink = st["committed_ink"]
        ic = st["ink_cursor"]
        while ic < len(ink_strokes) and t >= ink_strokes[ic]["end"]:
            r = _rasterize_stroke_into_mask(committed_ink, ink_strokes[ic], 1.0, cam_box, self.width, self.height)
            if r is not None:
                dirty_rects.append(r)
            ic += 1
        st["ink_cursor"] = ic

        fill_strokes = sec["fill_strokes"]
        committed_fill = st["committed_fill"]
        fc = st["fill_cursor"]
        while fc < len(fill_strokes) and t >= fill_strokes[fc]["end"]:
            r = _rasterize_stroke_into_mask(committed_fill, fill_strokes[fc], 1.0, cam_box, self.width, self.height)
            if r is not None:
                dirty_rects.append(r)
            fc += 1
        st["fill_cursor"] = fc

        dirty_rects.extend(st["prev_ink_rects"])
        dirty_rects.extend(st["prev_fill_rects"])

        active_ink: list[tuple[dict[str, Any], float]] = []
        new_prev_ink_rects: list[tuple[int, int, int, int]] = []
        for s in ink_strokes[ic:]:
            if s["begin"] >= t:
                break
            if t < s["end"]:
                frac = (t - s["begin"]) / max(1e-6, s["dur"])
                active_ink.append((s, frac))
                r = _stroke_screen_rect(s["xs"], s["ys"], s["stroke_w"], cam_box, self.width, self.height)
                if r is not None:
                    dirty_rects.append(r)
                    new_prev_ink_rects.append(r)

        active_fill: list[tuple[dict[str, Any], float]] = []
        new_prev_fill_rects: list[tuple[int, int, int, int]] = []
        for s in fill_strokes[fc:]:
            if s["begin"] >= t:
                break
            if t < s["end"]:
                frac = (t - s["begin"]) / max(1e-6, s["dur"])
                active_fill.append((s, frac))
                r = _stroke_screen_rect(s["xs"], s["ys"], s["stroke_w"], cam_box, self.width, self.height)
                if r is not None:
                    dirty_rects.append(r)
                    new_prev_fill_rects.append(r)

        st["prev_ink_rects"] = new_prev_ink_rects
        st["prev_fill_rects"] = new_prev_fill_rects

        bbox = _merge_rects(dirty_rects)
        if bbox is None:
            return
        x0, y0, x1, y1 = bbox
        if self.is_watercolor:
            x0 = max(0, x0 - 4)
            y0 = max(0, y0 - 4)
            x1 = min(self.width, x1 + 4)
            y1 = min(self.height, y1 + 4)

        # Build exact patch masks (committed union active_in_flight) without double-blending.
        if active_ink:
            ink_patch_u8 = committed_ink[y0:y1, x0:x1].copy()
            for s, frac in active_ink:
                _rasterize_stroke_into_mask(
                    ink_patch_u8,
                    s,
                    frac,
                    cam_box,
                    self.width,
                    self.height,
                    offset_xy=(x0, y0),
                )
        else:
            ink_patch_u8 = committed_ink[y0:y1, x0:x1]

        if active_fill:
            fill_patch_u8 = committed_fill[y0:y1, x0:x1].copy()
            for s, frac in active_fill:
                _rasterize_stroke_into_mask(
                    fill_patch_u8,
                    s,
                    frac,
                    cam_box,
                    self.width,
                    self.height,
                    offset_xy=(x0, y0),
                )
        else:
            fill_patch_u8 = committed_fill[y0:y1, x0:x1]

        acc_pm = st["p_pm"][y0:y1, x0:x1].copy()
        acc_a = st["p_a"][y0:y1, x0:x1].copy()

        fills_layer = st["fills_layer"]
        fill_m: np.ndarray | None = None
        if st["white_layer"] is not None:
            fill_m = fill_patch_u8.astype(np.float32)[:, :, None] * (1.0 / 255.0)

        if fills_layer is not None:
            if self.is_watercolor:
                wc_u8 = cv2.GaussianBlur(fill_patch_u8, (7, 7), 0)
                wc_fill_m = wc_u8.astype(np.float32)[:, :, None] * (1.0 / 255.0)
            else:
                if fill_m is None:
                    fill_m = fill_patch_u8.astype(np.float32)[:, :, None] * (1.0 / 255.0)
                wc_fill_m = fill_m
            f_pm, f_a = fills_layer
            la = f_a[y0:y1, x0:x1] * wc_fill_m
            inv_la = 1.0 - la
            acc_pm = acc_pm * inv_la + f_pm[y0:y1, x0:x1] * wc_fill_m
            acc_a = acc_a * inv_la + la

        ink_layer = st["ink_layer"]
        if ink_layer is not None:
            i_pm, i_a = ink_layer
            ink_m = ink_patch_u8.astype(np.float32)[:, :, None] * (1.0 / 255.0)
            la = i_a[y0:y1, x0:x1] * ink_m
            inv_la = 1.0 - la
            acc_pm = acc_pm * inv_la + i_pm[y0:y1, x0:x1] * ink_m
            acc_a = acc_a * inv_la + la

        white_layer = st["white_layer"]
        if white_layer is not None and fill_m is not None:
            w_pm, w_a = white_layer
            la = w_a[y0:y1, x0:x1] * fill_m
            inv_la = 1.0 - la
            acc_pm = acc_pm * inv_la + w_pm[y0:y1, x0:x1] * fill_m
            acc_a = acc_a * inv_la + la

        st["clean_rgb"][y0:y1, x0:x1] = _composite_art_onto_bg(
            acc_pm,
            acc_a,
            st["bg_rgb_f32"][y0:y1, x0:x1],
            self.bg_multiply,
        )

    def _has_active_stroke(self, t: float) -> bool:
        for b, e in self._all_intervals:
            if b >= t:
                break
            if b < t < e:
                return True
        return False

    def _render_final_overview_rgb(self) -> np.ndarray:
        if self._final_overview_rgb is not None:
            return self._final_overview_rgb
        cam_box = self.overview_box
        bg_rgb_f32 = self._get_bg_rgb(cam_box).astype(np.float32)
        if self.is_watercolor:
            self._bake_sections_through(float("inf"))
            assert self.wc_fills_5k_pm is not None
            wc_pm_u8 = _warp_from_5k(self.wc_fills_5k_pm, self.s5k, cam_box, self.width, self.height)
            art_pm = wc_pm_u8[:, :, :3].astype(np.float32)
            art_a = wc_pm_u8[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
            vec_els: list[ET.Element] = []
            for sec in self.sections:
                for el in (sec["ink_el"], sec["white_el"]):
                    if el is not None:
                        vec_els.append(el)
            if vec_els:
                svg = _serialize_fragment_svg(vec_els, cam_box, self.width, self.height, self.shared_defs)
                v_pm, v_a = _rgba_to_premul_f32(_rasterize_svg_rgba(svg, self.width, self.height))
                inv_va = 1.0 - v_a
                art_pm = art_pm * inv_va + v_pm
                art_a = art_a * inv_va + v_a
            rgb = _composite_art_onto_bg(art_pm, art_a, bg_rgb_f32, self.bg_multiply)
        else:
            els: list[ET.Element] = []
            for sec in self.sections:
                for el in (sec["fills_el"], sec["ink_el"], sec["white_el"]):
                    if el is not None:
                        els.append(el)
            if els:
                svg = _serialize_fragment_svg(els, cam_box, self.width, self.height, self.shared_defs)
                art_pm, art_a = _rgba_to_premul_f32(_rasterize_svg_rgba(svg, self.width, self.height))
                rgb = _composite_art_onto_bg(art_pm, art_a, bg_rgb_f32, self.bg_multiply)
            else:
                rgb = np.clip(bg_rgb_f32 + 0.5, 0.0, 255.0).astype(np.uint8)
        self._final_overview_rgb = rgb
        return rgb

    def _render_legacy_fallback(self, t: float) -> np.ndarray:
        if self._legacy_template is None:
            # Lazily build the legacy template only if needed.
            tmp_svg = ET.tostring(self.root, encoding="unicode")
            with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False, encoding="utf-8") as f:
                f.write(tmp_svg)
                tmp_path = Path(f.name)
            try:
                sp, sm, ds, mt = build_svg_template(
                    tmp_path,
                    self.timeline,
                    with_hand=self.hand_track is not None,
                    fill_cfg=self.fill_cfg,
                )
            finally:
                tmp_path.unlink(missing_ok=True)
            ds_tuples = [
                (float(d["t_start"]), float(d["t_end"]), tuple(float(v) for v in d["cull_bbox"]), int(d["count"]))
                for d in ds
            ]
            strokes_t = [
                (float(s["begin"]), float(s["dur"]), float(s["end"]), float(s["len"]), f"{float(s['len']):.2f}")
                for s in self.timeline["strokes"]
            ]
            self._legacy_template = (sp, sm, ds_tuples, mt, strokes_t)
        sp, sm, ds_tuples, mt, strokes_t = self._legacy_template
        return _render_time_svg_rgb(
            sp,
            sm,
            ds_tuples,
            mt,
            self.camera_segments,
            strokes_t,
            self.hand_track,
            self.width,
            self.height,
            t,
        )

    def render_rgb(self, t: float) -> np.ndarray:
        """Render frame at timestamp t to uint8 RGB (height, width, 3)."""
        seg = _eval_camera_segment(self.camera_segments, t)
        phase = seg.get("phase", "")
        vb_str, cam_box = eval_camera(self.camera_segments, t)

        if phase == "section_hold" and seg.get("section_id") in self.sec_by_id:
            sid = seg["section_id"]
            key = (sid, vb_str)
            if self._active_sec_key != key or self._sec_state is None:
                self._sec_state = self._init_section_cache(self.sec_by_id[sid], cam_box)
                self._active_sec_key = key
            self._update_section_dirty_rect(self._sec_state, t)
            clean_rgb = self._sec_state["clean_rgb"]
        else:
            self._bake_sections_through(t)
            if self._has_active_stroke(t):
                return self._render_legacy_fallback(t)

            if phase == "hero_hold" and self.baked_up_to == len(self.sections):
                clean_rgb = self._render_final_overview_rgb()
            elif self.baked_up_to == 0:
                clean_rgb = self._get_bg_rgb(cam_box)
            else:
                warped_pm_u8 = _warp_from_5k(self.art_5k_pm, self.s5k, cam_box, self.width, self.height)
                art_pm = warped_pm_u8[:, :, :3].astype(np.float32)
                art_a = warped_pm_u8[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                bg_rgb_f32 = self._get_bg_rgb(cam_box).astype(np.float32)
                clean_rgb = _composite_art_onto_bg(art_pm, art_a, bg_rgb_f32, self.bg_multiply)

        if self.hand_track is not None:
            ev = eval_hand_at(self.hand_track, cam_box, t)
            if ev["vis"]:
                out = clean_rgb.copy()
                return composite_hand_rgba(out, ev, cam_box, fill_tool=self.fill_tool)
        return clean_rgb


def compute_frame_plan(
    timeline: dict[str, Any],
    disp_specs: list[dict[str, Any]],
    fps: int,
    with_hand: bool = True,
) -> tuple[list[float], list[int]]:
    """Deduplicate identical frames (holds) while preserving exact frame indices."""
    duration = float(timeline["duration"])
    total_frames = int(round(duration * fps)) + 1
    cam_segs = timeline["camera_segments"]
    hand_track = timeline.get("hand_track") if with_hand else None
    strokes = [
        (float(s["begin"]), float(s["dur"]), float(s["end"]), float(s["len"]), f"{float(s['len']):.2f}")
        for s in timeline["strokes"]
    ]
    disp_tuples = [(float(d["t_start"]), tuple(float(v) for v in d["cull_bbox"]), int(d["count"])) for d in disp_specs]

    unique_times: list[float] = []
    frame_to_unique: list[int] = []
    seen: dict[tuple[Any, ...], int] = {}

    for frame_idx in range(total_frames):
        t = min(duration, frame_idx / fps)
        if frame_idx >= int(round(duration * fps)):
            t = duration
        vb, (vx, vy, vw, vh) = eval_camera(cam_segs, t)
        vx1, vy1 = vx + vw, vy + vh
        vis_bits = tuple(
            not (count == 0 or t <= t_start or vx1 < cx0 or vx > cx1 or vy1 < cy0 or vy > cy1)
            for t_start, (cx0, cy0, cx1, cy1), count in disp_tuples
        )
        active = tuple(
            (i, _eval_stroke_offset(s, t))
            for i, s in enumerate(strokes)
            if s[0] < t < s[2]
        )
        done_count = sum(1 for s in strokes if t >= s[2])
        if hand_track is not None:
            ev = eval_hand_at(hand_track, (vx, vy, vw, vh), t)
            hand_key: Any = (
                (
                    True,
                    ev["tool"],
                    ev["color"],
                    round(ev["x"], 1),
                    round(ev["y"], 1),
                    round(ev["scale"], 3),
                    round(ev["rot"], 1),
                    round(ev["lift"], 2),
                )
                if ev["vis"]
                else (False,)
            )
        else:
            hand_key = None
        key = (vb, vis_bits, done_count, active, hand_key)
        uid = seen.get(key)
        if uid is None:
            uid = len(unique_times)
            seen[key] = uid
            unique_times.append(t)
        frame_to_unique.append(uid)

    return unique_times, frame_to_unique


def _music_meta_filename(output_mp4: Path) -> str:
    stem = output_mp4.stem
    if "_anim" in stem:
        suffix = stem.split("_anim", 1)[1]
        return f"music_meta{suffix}.json"
    return "music_meta.json"


def render_video(
    svg_path: Path,
    timeline_path: Path,
    output_mp4: Path,
    fps: int = 24,
    crf: int = 18,
    preset: str = "medium",
    workers: int | None = None,
    width: int | None = None,
    height: int | None = None,
    bg_color: str | None = None,
    bg_image: Path | None = None,
    bg_multiply: bool = False,
    manifest_path: Path | None = None,
    no_audio: bool = False,
    ink_sample: Path | None = None,
    fill_sample: Path | None = None,
    no_hand: bool = False,
    render_mode: str = "fast",
    encoder: str = "auto",
    fill_cfg: dict[str, Any] | None = None,
    music_cfg: dict[str, Any] | None = None,
    voiceover_path: Path | None = None,
    captions_path: Path | None = None,
    caption_preset: str = "none",
    camera_pip_path: Path | None = None,
    no_foley: bool = False,
    vo_foley_duck_db: float = -11.0,
    vo_music_duck_db: float = -9.5,
    voice_gain: float | None = None,
    music_gain: float | None = None,
    foley_gain: float | None = None,
) -> None:
    t0 = time.monotonic()
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    canvas_meta = timeline.get("canvas") or {}
    out_meta = timeline.get("output") or canvas_meta
    canvas_w = int(canvas_meta.get("width", 1920))
    canvas_h = int(canvas_meta.get("height", 1080))
    out_w = int(width if width is not None else out_meta.get("width", canvas_w))
    out_h = int(height if height is not None else out_meta.get("height", canvas_h))
    bg_box = out_meta.get("bg_box") or [0.0, 0.0, float(canvas_w), float(canvas_h)]
    width, height = out_w, out_h
    timeline["fps"] = fps
    duration = float(timeline["duration"])
    with_hand = (not no_hand) and bool(timeline.get("hand_track"))

    merged_fb = dict(timeline.get("fill_style") or {})
    if fill_cfg:
        merged_fb.update({k: v for k, v in fill_cfg.items() if v is not None})
    resolved_fill = resolve_fill_config(None, merged_fb)
    if timeline.get("hand_track"):
        timeline["hand_track"]["fill_tool"] = "brush" if resolved_fill["style"] == "watercolor" else "marker"

    orig_paper_hex = (timeline.get("background") or {}).get("orig_paper_hex")
    if not orig_paper_hex and manifest_path and manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        orig_paper_hex = mf.get("orig_paper_hex") or mf.get("paper_hex")

    if render_mode == "legacy":
        static_parts, slot_meta, disp_specs, mask_templates = build_svg_template(
            svg_path,
            timeline,
            bg_color=bg_color,
            bg_image=bg_image,
            bg_multiply=bg_multiply,
            orig_paper_hex=orig_paper_hex,
            with_hand=with_hand,
            fill_cfg=resolved_fill,
            out_size=(out_w, out_h),
            canvas_size=(canvas_w, canvas_h),
            bg_box=bg_box,
        )
    else:
        disp_specs = []
        default_cull = [0.0, 0.0, float(canvas_w), float(canvas_h)]
        for sec in timeline.get("sections", []):
            cull = sec.get("cull_bbox") or default_cull
            disp_specs.append({"t_start": float(sec["t_ink_start"]), "cull_bbox": cull, "count": int(sec.get("ink_count", 0))})
            disp_specs.append({"t_start": float(sec["t_fill_start"]), "cull_bbox": cull, "count": int(sec.get("fill_count", 0))})
        static_parts, slot_meta, mask_templates = [], [], []

    unique_times, frame_to_unique = compute_frame_plan(timeline, disp_specs, fps, with_hand=with_hand)
    total_frames = len(frame_to_unique)
    n_unique = len(unique_times)
    n_workers = workers or max(1, min(8, os.cpu_count() or 4))

    caption_renderer: CaptionOverlayRenderer | None = None
    if captions_path is not None and captions_path.exists() and caption_preset != "none":
        caption_renderer = CaptionOverlayRenderer.from_file(
            captions_path,
            width=width,
            height=height,
            preset=caption_preset,
            camera_pip_path=camera_pip_path,
        )

    pip_renderer: MedallionOverlayRenderer | None = None
    if camera_pip_path is not None and camera_pip_path.exists():
        pip_renderer = MedallionOverlayRenderer.from_file(camera_pip_path, width=width, height=height)

    enc_name, enc_flags = select_video_encoder(encoder, crf=crf, preset=preset)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path: Path | None = None
        resolved_music = resolve_music_config(None, music_cfg)
        audio_mode = resolved_music["audio_mode"] if resolved_music["enabled"] else "foley"
        if not no_audio:
            print("[render_svg_video] stage:audio", flush=True)
            wav_path = Path(tmp_dir) / "audio.wav"
            synthesize_audio(
                timeline_path=timeline_path,
                output_wav=wav_path,
                manifest_path=manifest_path,
                ink_sample_path=ink_sample,
                fill_sample_path=fill_sample,
                fill_style=resolved_fill["style"],
                music_cfg=resolved_music,
                music_out_dir=output_mp4.parent,
                music_meta_name=_music_meta_filename(output_mp4),
                voiceover_path=voiceover_path,
                no_foley=no_foley,
                foley_duck_db=vo_foley_duck_db,
                music_duck_db=vo_music_duck_db,
                voice_gain=voice_gain,
                music_gain=music_gain,
                foley_gain=foley_gain,
            )

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
        ]
        if wav_path is not None:
            ffmpeg_cmd.extend(["-i", str(wav_path)])

        ffmpeg_cmd.extend(enc_flags)
        if wav_path is not None:
            ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest"])
        ffmpeg_cmd.extend(["-movflags", "+faststart", str(output_mp4)])

        worker_label = "cached-fast" if render_mode == "fast" else f"{n_workers} workers (legacy)"
        vo_tag = "+vo" if (voiceover_path and voiceover_path.exists()) else ""
        cap_tag = f", captions={caption_preset}" if caption_renderer is not None else ""
        pip_tag = f", pip={len(pip_renderer.segments)}seg" if (pip_renderer is not None and pip_renderer.segments) else ""
        audio_label = "off" if no_audio else f"aac-48k/{audio_mode}{vo_tag}"
        print(
            f"[render_svg_video] rendering {n_unique} unique / {total_frames} total frames "
            f"({duration:.2f}s @ {fps}fps, mode={render_mode}, enc={enc_name}, audio={audio_label}{cap_tag}{pip_tag}) "
            f"with {worker_label} -> {output_mp4}",
            flush=True,
        )
        print(f"[render_svg_video] stage:frames total={total_frames}", flush=True)

        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            rendered_cache: dict[int, bytes] = {}
            last_use: dict[int, int] = {}
            for f_idx, u_idx in enumerate(frame_to_unique):
                last_use[u_idx] = f_idx

            def _emit_frame(raw_bytes: bytes, f_idx: int) -> None:
                if pip_renderer is not None or caption_renderer is not None:
                    frame_t = min(duration, f_idx / float(fps))
                    has_pip = pip_renderer is not None and pip_renderer.active_segment_at(frame_t) is not None
                    has_cap = caption_renderer is not None and caption_renderer.active_state_at(frame_t) is not None
                    if has_pip or has_cap:
                        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 3))
                        if has_pip and pip_renderer is not None:
                            arr = pip_renderer.composite_onto_rgb(arr, frame_t)
                        if has_cap and caption_renderer is not None:
                            arr = caption_renderer.composite_onto_rgb(arr, frame_t)
                        proc.stdin.write(arr.tobytes())
                        return
                proc.stdin.write(raw_bytes)

            if render_mode == "fast":
                fast_renderer = _FastSvgVideoRenderer(
                    svg_path=svg_path,
                    timeline=timeline,
                    width=width,
                    height=height,
                    bg_color=bg_color,
                    bg_image=bg_image,
                    bg_multiply=bg_multiply,
                    orig_paper_hex=orig_paper_hex,
                    with_hand=with_hand,
                    fill_cfg=resolved_fill,
                )
                prev_u_idx = -1
                for frame_idx, u_idx in enumerate(frame_to_unique):
                    if u_idx not in rendered_cache:
                        # Advance sequential unique frames in order to preserve incremental masks.
                        for step_u in range(prev_u_idx + 1, u_idx + 1):
                            if step_u not in rendered_cache:
                                rendered_cache[step_u] = fast_renderer.render_rgb(unique_times[step_u]).tobytes()
                        prev_u_idx = max(prev_u_idx, u_idx)
                    _emit_frame(rendered_cache[u_idx], frame_idx)
                    if last_use[u_idx] == frame_idx:
                        del rendered_cache[u_idx]
                    if (frame_idx + 1) % 48 == 0 or frame_idx + 1 == total_frames:
                        elapsed = time.monotonic() - t0
                        rate = (frame_idx + 1) / max(0.01, elapsed)
                        print(f"  frame {frame_idx + 1}/{total_frames} ({rate:.1f} fps, {elapsed:.1f}s elapsed)", flush=True)
            else:
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_init_worker,
                    initargs=(static_parts, slot_meta, disp_specs, mask_templates, timeline, width, height, with_hand),
                ) as pool:
                    u_iter = iter(pool.map(_render_time, unique_times, chunksize=4))
                    next_u_idx = 0
                    for frame_idx, u_idx in enumerate(frame_to_unique):
                        while next_u_idx <= u_idx:
                            rendered_cache[next_u_idx] = next(u_iter)
                            next_u_idx += 1
                        _emit_frame(rendered_cache[u_idx], frame_idx)
                        if last_use[u_idx] == frame_idx:
                            del rendered_cache[u_idx]
                        if (frame_idx + 1) % 48 == 0 or frame_idx + 1 == total_frames:
                            elapsed = time.monotonic() - t0
                            rate = (frame_idx + 1) / max(0.01, elapsed)
                            print(f"  frame {frame_idx + 1}/{total_frames} ({rate:.1f} fps, {elapsed:.1f}s elapsed)", flush=True)
            proc.stdin.close()
            print("[render_svg_video] stage:finalize", flush=True)
        except Exception:
            proc.kill()
            raise
        finally:
            if pip_renderer is not None:
                pip_renderer.close()

        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")

    elapsed = time.monotonic() - t0
    size_mb = output_mp4.stat().st_size / (1024 * 1024)
    print(f"[render_svg_video] done in {elapsed:.1f}s -> {output_mp4} ({size_mb:.2f} MB)", flush=True)


def remux_audio_only(
    input_video: Path,
    timeline_path: Path,
    output_mp4: Path,
    manifest_path: Path | None = None,
    ink_sample: Path | None = None,
    fill_sample: Path | None = None,
    fill_style: str | None = None,
    music_cfg: dict[str, Any] | None = None,
    voiceover_path: Path | None = None,
    no_foley: bool = False,
    vo_foley_duck_db: float = -11.0,
    vo_music_duck_db: float = -9.5,
    voice_gain: float | None = None,
    music_gain: float | None = None,
    foley_gain: float | None = None,
) -> None:
    """Synthesize updated 48kHz audio + audio_events.json and remux onto an existing 1080p MP4."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        synthesize_audio(
            timeline_path=timeline_path,
            output_wav=wav_path,
            manifest_path=manifest_path,
            ink_sample_path=ink_sample,
            fill_sample_path=fill_sample,
            fill_style=fill_style,
            music_cfg=music_cfg,
            music_out_dir=output_mp4.parent,
            music_meta_name=_music_meta_filename(output_mp4),
            voiceover_path=voiceover_path,
            no_foley=no_foley,
            foley_duck_db=vo_foley_duck_db,
            music_duck_db=vo_music_duck_db,
            voice_gain=voice_gain,
            music_gain=music_gain,
            foley_gain=foley_gain,
        )
        tmp_out = Path(tmp_dir) / "remuxed.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(input_video),
            "-i",
            str(wav_path),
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
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        subprocess.run(cmd, check=True)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_out.replace(output_mp4)
    size_mb = output_mp4.stat().st_size / (1024 * 1024)
    print(f"[render_svg_video] remuxed audio in {time.monotonic() - t0:.2f}s -> {output_mp4} ({size_mb:.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render structured SVG + timeline.json to 1080p MP4 with audio.")
    parser.add_argument("--svg", type=Path, help="Input <slug>_structured.svg")
    parser.add_argument("--timeline", required=True, type=Path, help="Input timeline.json")
    parser.add_argument("--output", required=True, type=Path, help="Output <slug>_anim.mp4")
    parser.add_argument("--input-video", type=Path, default=None, help="Existing MP4 for --remux-audio-only (defaults to --output)")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional elements_manifest.json")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--width", type=int, default=None, help="Output video width (defaults to timeline output/canvas)")
    parser.add_argument("--height", type=int, default=None, help="Output video height (defaults to timeline output/canvas)")
    parser.add_argument("--bg-color", default=None, help="Override background color (#rrggbb | auto | transparent)")
    parser.add_argument("--bg-image", type=Path, default=None, help="Optional custom background image path")
    parser.add_argument("--bg-multiply", action="store_true", help="Enable mix-blend-mode:multiply on #art_root")
    parser.add_argument("--no-audio", action="store_true", help="Disable synthesized marker audio track")
    parser.add_argument("--no-hand", action="store_true", help="Disable drawing hand overlay even if hand_track exists")
    parser.add_argument("--remux-audio-only", action="store_true", help="Skip video render and remux synthesized audio onto existing MP4")
    parser.add_argument("--ink-sample", type=Path, default=None, help="Optional custom ink foley WAV")
    parser.add_argument("--fill-sample", type=Path, default=None, help="Optional custom marker fill foley WAV")
    parser.add_argument("--render-mode", choices=["fast", "legacy"], default="fast", help="Rendering engine (default: fast)")
    parser.add_argument(
        "--encoder",
        choices=["auto", "videotoolbox", "libx264"],
        default="auto",
        help="Video encoder (auto selects h264_videotoolbox on macOS and libx264 elsewhere)",
    )
    parser.add_argument("--voiceover", type=Path, default=None, help="Optional assembled vo_track.wav")
    parser.add_argument("--captions", type=Path, default=None, help="Optional captions.json for burned-in word-highlighted captions")
    parser.add_argument("--camera-pip", type=Path, default=None, help="Optional camera_pip.json for circular head-tracked creator medallion")
    parser.add_argument(
        "--caption-preset",
        choices=list(VALID_PRESETS),
        default=None,
        help="Caption visual preset: sketchnote, classic, shorts_pop, or none (auto-defaults to classic when --captions is set)",
    )
    parser.add_argument("--no-foley", action="store_true", help="Mute pen/marker foley when voiceover is active")
    parser.add_argument("--vo-foley-duck-db", type=float, default=-11.0, help="Foley ducking dB under voiceover")
    parser.add_argument("--vo-music-duck-db", type=float, default=-9.5, help="Music ducking dB under voiceover")
    parser.add_argument("--voice-gain", type=float, default=None, help="Independent linear gain for voice track")
    parser.add_argument("--music-gain", type=float, default=None, help="Independent linear gain for background music track")
    parser.add_argument("--foley-gain", type=float, default=None, help="Independent linear gain for marker/pen foley track")
    add_fill_style_args(parser, default_style=None)
    add_music_args(parser)
    args = parser.parse_args()
    music_cfg = resolve_music_config(args)

    resolved_caption_preset = args.caption_preset
    if resolved_caption_preset is None:
        resolved_caption_preset = "classic" if (args.captions is not None and args.captions.exists()) else "none"

    if args.remux_audio_only:
        in_vid = args.input_video or args.output
        remux_audio_only(
            input_video=in_vid,
            timeline_path=args.timeline,
            output_mp4=args.output,
            manifest_path=args.manifest,
            ink_sample=args.ink_sample,
            fill_sample=args.fill_sample,
            fill_style=args.fill_style,
            music_cfg=music_cfg,
            voiceover_path=args.voiceover,
            no_foley=args.no_foley,
            vo_foley_duck_db=args.vo_foley_duck_db,
            vo_music_duck_db=args.vo_music_duck_db,
            voice_gain=args.voice_gain,
            music_gain=args.music_gain,
            foley_gain=args.foley_gain,
        )
        return 0

    if not args.svg:
        parser.error("--svg is required unless --remux-audio-only is set")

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

    render_video(
        svg_path=args.svg,
        timeline_path=args.timeline,
        output_mp4=args.output,
        fps=args.fps,
        crf=args.crf,
        preset=args.preset,
        workers=args.workers,
        width=args.width,
        height=args.height,
        bg_color=args.bg_color,
        bg_image=args.bg_image,
        bg_multiply=args.bg_multiply,
        manifest_path=args.manifest,
        no_audio=args.no_audio,
        ink_sample=args.ink_sample,
        fill_sample=args.fill_sample,
        no_hand=args.no_hand,
        render_mode=args.render_mode,
        encoder=args.encoder,
        fill_cfg=fill_overrides or None,
        music_cfg=music_cfg,
        voiceover_path=args.voiceover,
        captions_path=args.captions,
        caption_preset=resolved_caption_preset,
        camera_pip_path=args.camera_pip,
        no_foley=args.no_foley,
        vo_foley_duck_db=args.vo_foley_duck_db,
        vo_music_duck_db=args.vo_music_duck_db,
        voice_gain=args.voice_gain,
        music_gain=args.music_gain,
        foley_gain=args.foley_gain,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
