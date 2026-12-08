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

"""Build permanent Option 3 photorealistic hand + dynamically tintable marker assets."""

from __future__ import annotations

import base64
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import resvg_py
from scipy import ndimage

THIS_DIR = Path(__file__).resolve().parent
ASSET_DIR = THIS_DIR / "assets" / "hand_opt3"
SRC_DIR = ASSET_DIR / "src"


def matte_hand_and_shadow(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Matte opaque hand+pen from pure white studio background and extract soft shadow strength."""
    h, w = img_bgr.shape[:2]
    tl = img_bgr[: min(300, h // 6), : min(300, w // 4)]
    bg_bgr = np.median(tl.reshape(-1, 3), axis=0).astype(np.float32)

    img_f = img_bgr.astype(np.float32)
    chroma = img_bgr.max(axis=2).astype(np.float32) - img_bgr.min(axis=2).astype(np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = float(0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2])

    sure_fg = (chroma >= 18.0) | (gray <= 165.0)
    near_fg = cv2.dilate(sure_fg.astype(np.uint8), np.ones((91, 91), np.uint8)) > 0
    below_cuff = np.arange(h)[:, None] > 1500
    sleeve_shadow_bg = below_cuff & (gray >= 145.0) & (chroma <= 24.0)
    sure_bg = ((~near_fg) & (chroma <= 11.0) & (gray >= 185.0)) | sleeve_shadow_bg

    gw, gh = w // 2, h // 2
    small_bgr = cv2.resize(img_bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    s_fg = cv2.resize(sure_fg.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
    s_bg = cv2.resize(sure_bg.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0

    gc_mask = np.full((gh, gw), cv2.GC_PR_BGD, dtype=np.uint8)
    pr_fg = cv2.dilate(s_fg.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    gc_mask[pr_fg] = cv2.GC_PR_FGD
    gc_mask[s_bg] = cv2.GC_BGD
    gc_mask[s_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small_bgr, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    fg_small = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    main_mask = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    main_mask = ndimage.binary_fill_holes(main_mask) & (~sleeve_shadow_bg)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(main_mask.astype(np.uint8), connectivity=8)
    clean_mask = np.zeros((h, w), dtype=bool)
    if num_labels > 1:
        main_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean_mask = labels == main_idx
    nib_zone = (cv2.dilate(clean_mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & (gray < 168.0)
    clean_mask |= nib_zone
    clean_mask = ndimage.binary_fill_holes(clean_mask)

    dist_in = cv2.distanceTransform(clean_mask.astype(np.uint8), cv2.DIST_L2, 5)
    fg_alpha = np.clip((dist_in - 0.5) / 2.0, 0.0, 1.0).astype(np.float32)

    fg_bgr = img_f.copy()
    fringe = (fg_alpha > 0.02) & (fg_alpha < 0.98)
    if np.any(fringe):
        dil_bgr = cv2.dilate(img_bgr, np.ones((5, 5), np.uint8)).astype(np.float32)
        fg_bgr[fringe] = np.where(
            fg_alpha[fringe, None] > 0.35,
            np.clip(
                (img_f[fringe] - (1.0 - fg_alpha[fringe, None]) * bg_bgr[None, :])
                / np.maximum(fg_alpha[fringe, None], 0.35),
                0,
                255,
            ),
            dil_bgr[fringe],
        )

    dist_out = cv2.distanceTransform((~clean_mask).astype(np.uint8), cv2.DIST_L2, 5)
    local_reach = np.clip(1.0 - (dist_out / 115.0), 0.0, 1.0)
    local_reach = local_reach * local_reach * (3.0 - 2.0 * local_reach)
    rel_lum = np.clip(gray / max(bg_gray, 200.0), 0.65, 1.0)
    shadow_strength = np.clip((0.965 - rel_lum) / 0.965, 0.0, 0.28) * local_reach
    shadow_strength = cv2.GaussianBlur(shadow_strength, (17, 17), 0)
    shadow_strength = shadow_strength * (1.0 - fg_alpha)

    ys, xs = np.where(clean_mask)
    x_min = int(xs.min())
    sel = xs <= (x_min + 28)
    cx, cy = xs[sel], ys[sel]
    score = cx.astype(np.float32) + 0.15 * cy.astype(np.float32)
    best = int(np.argmin(score))
    tip_xy = (int(cx[best]), int(cy[best]))

    return np.clip(fg_bgr, 0, 255).astype(np.uint8), fg_alpha, shadow_strength, clean_mask, tip_xy


def extend_forearm_downward(
    fg_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    shadow_strength: np.ndarray,
    clean_mask: np.ndarray,
    extra_rows: int = 920,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extend the sleeve downward cleanly so high-y canvas strokes never show a cut-off edge."""
    h, w = fg_bgr.shape[:2]
    # Expand right width generously in case sleeve angles right past w
    pad_r = max(420, int(math.ceil(extra_rows * 0.28)) + 320)
    nh = h + extra_rows
    nw = w + pad_r

    out_bgr = np.zeros((nh, nw, 3), dtype=np.float32)
    out_alpha = np.zeros((nh, nw), dtype=np.float32)
    out_shad = np.zeros((nh, nw), dtype=np.float32)
    out_mask = np.zeros((nh, nw), dtype=bool)

    # Blend seamlessly from row `anchor_y` (a few px above JPEG bottom)
    anchor_y = h - 6
    out_bgr[:anchor_y, :w] = fg_bgr[:anchor_y].astype(np.float32)
    out_alpha[:anchor_y, :w] = fg_alpha[:anchor_y]
    out_shad[:anchor_y, :w] = shadow_strength[:anchor_y]
    out_mask[:anchor_y, :w] = clean_mask[:anchor_y]

    # Measure left/right wrist silhouette over rows [h-220 .. anchor_y]
    y_fit = np.arange(h - 220, anchor_y)
    x_ls, x_rs = [], []
    ys_valid = []
    for yy in y_fit:
        xs_row = np.where(clean_mask[yy])[0]
        if len(xs_row) >= 40:
            ys_valid.append(float(yy))
            x_ls.append(float(xs_row[0]))
            x_rs.append(float(xs_row[-1]))
    ys_v = np.array(ys_valid)
    m_l, b_l = np.polyfit(ys_v, np.array(x_ls), 1)
    m_r, b_r = np.polyfit(ys_v, np.array(x_rs), 1)

    # Keep natural slight anatomical widening downward (human forearm doesn't pinch narrower down toward elbow)
    if (m_r - m_l) < 0.03:
        center_m = 0.5 * (m_l + m_r)
        m_l = center_m - 0.018
        m_r = center_m + 0.024

    x_l0 = float(x_ls[-1])
    x_r0 = float(x_rs[-1])
    center_m = 0.5 * (m_l + m_r)
    widen_0 = max(0.03, m_r - m_l)
    c0 = 0.5 * (x_l0 + x_r0)
    w0 = x_r0 - x_l0
    tau = 380.0

    # Build normalized-width [0..1] lighting base AND high-frequency 2D skin texture strip from real wrist rows
    n_u = 512
    u_grid = np.linspace(0.0, 1.0, n_u)
    src_h = 200
    y_src0 = max(0, anchor_y - src_h)
    warped_patch = np.zeros((anchor_y - y_src0, n_u, 3), dtype=np.float32)
    valid_rows: list[int] = []
    for k, yy in enumerate(range(y_src0, anchor_y)):
        xs_row = np.where(clean_mask[yy])[0]
        if len(xs_row) < 40:
            continue
        xl, xr = int(xs_row[0]) + 2, int(xs_row[-1]) - 2
        if xr <= xl + 20:
            continue
        row_px = fg_bgr[yy, xl : xr + 1].astype(np.float32)
        src_u = np.linspace(0.0, 1.0, len(row_px))
        for c in range(3):
            warped_patch[k, :, c] = np.interp(u_grid, src_u, row_px[:, c])
        valid_rows.append(k)

    # Fill any gaps and decompose into smooth lighting profile + natural 2D skin micro-texture
    patch_valid = warped_patch[valid_rows] if valid_rows else warped_patch
    prof_smooth = np.mean(patch_valid[-120:], axis=0)
    # 2D lowpass of patch_valid along (y, u) gives slow shading; residual preserves pores/micro-hairs/grain
    patch_low = cv2.GaussianBlur(patch_valid, (31, 31), 0)
    detail_2d = patch_valid - patch_low
    # Zero seam at row anchor_y by capturing exact color of bottom-most ~24 rows vs prof_smooth
    prof_anchor = np.mean(patch_valid[-18:], axis=0)

    # Also build left/right shadow profile over 115px outside edges
    shad_l_prof = np.zeros(120, dtype=np.float32)
    shad_r_prof = np.zeros(120, dtype=np.float32)
    scnt = 0
    for yy in range(anchor_y - 80, anchor_y):
        xs_row = np.where(clean_mask[yy])[0]
        if len(xs_row) >= 40:
            xl, xr = int(xs_row[0]), int(xs_row[-1])
            l_patch = shadow_strength[yy, max(0, xl - 120) : xl]
            if len(l_patch) == 120:
                shad_l_prof += l_patch
            r_end = min(w, xr + 120)
            r_patch = shadow_strength[yy, xr:r_end]
            if len(r_patch) > 0:
                shad_r_prof[: len(r_patch)] += r_patch
            scnt += 1
    shad_l_prof /= max(1, scnt)
    shad_r_prof /= max(1, scnt)

    ext_h = nh - anchor_y
    ext_bgr = np.zeros((ext_h, nw, 3), dtype=np.float32)
    ext_alpha = np.zeros((ext_h, nw), dtype=np.float32)
    ext_shad = np.zeros((ext_h, nw), dtype=np.float32)
    ext_mask = np.zeros((ext_h, nw), dtype=bool)

    d_h = detail_2d.shape[0]
    xs_all = np.arange(nw, dtype=np.float32)
    for dy in range(ext_h):
        c_y = c0 + center_m * dy
        half_w = 0.5 * (w0 + widen_0 * tau * (1.0 - math.exp(-dy / tau)))
        xl = c_y - half_w
        xr = c_y + half_w
        t_top = float(np.exp(-dy / 110.0))
        # Ping-pong mirror index into detail_2d starting right at the bottom-most real row (d_h - 1) for 0px texture jump!
        period = max(2, 2 * (d_h - 1))
        pos = (d_h - 1) - dy
        phase = (-pos) % period if pos < 0 else pos % period
        d_idx = (period - phase) if phase >= d_h else phase
        detail_gain = 0.90 * (0.45 + 0.55 * math.exp(-dy / 700.0))
        prof_row = (prof_anchor * t_top + prof_smooth * (1.0 - t_top)) + detail_2d[d_idx] * detail_gain

        u = (xs_all - xl) / max(1.0, xr - xl)
        inside = (xs_all >= xl - 2.0) & (xs_all <= xr + 2.0)
        u_clip = np.clip(u, 0.0, 1.0)
        idx_f = u_clip * (n_u - 1)
        i0 = np.floor(idx_f).astype(np.int32)
        i1 = np.minimum(n_u - 1, i0 + 1)
        fr = (idx_f - i0)[:, None]
        row_c = prof_row[i0] * (1.0 - fr) + prof_row[i1] * fr

        dist_edge = np.minimum(xs_all - xl, xr - xs_all)
        a_row = np.clip((dist_edge + 1.0) / 2.0, 0.0, 1.0)
        ext_bgr[dy, inside] = np.clip(row_c[inside], 0, 255)
        ext_alpha[dy] = a_row
        ext_mask[dy] = dist_edge >= 0.0

        xl_i = int(round(xl))
        xr_i = int(round(xr))
        l0 = max(0, xl_i - 120)
        if xl_i > l0:
            ext_shad[dy, l0:xl_i] = shad_l_prof[120 - (xl_i - l0) :]
        r1 = min(nw, xr_i + 120)
        if r1 > xr_i:
            ext_shad[dy, xr_i:r1] = shad_r_prof[: r1 - xr_i]

    out_bgr[anchor_y:] = ext_bgr
    out_alpha[anchor_y:] = ext_alpha
    out_shad[anchor_y:] = cv2.GaussianBlur(ext_shad, (11, 11), 0) * (1.0 - ext_alpha)
    out_mask[anchor_y:] = ext_mask

    # Gentle 6px crossfade across seam row so alpha & pixels match cleanly
    out_bgr = np.clip(out_bgr, 0, 255).astype(np.uint8)
    return out_bgr, out_alpha, out_shad, out_mask


def crop_and_resize_asset(
    fg_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    shadow_strength: np.ndarray,
    tip_xy: tuple[int, int],
    rig_scale: float,
    extra_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], tuple[float, float], tuple[int, int]]:
    """Tightly crop to non-empty alpha/shadow bounds and resample to 1.0x rig-unit pixels."""
    active = (fg_alpha > 0.008) | (shadow_strength > 0.004)
    ys, xs = np.where(active)
    x0, x1 = max(0, int(xs.min()) - 4), min(fg_bgr.shape[1], int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(fg_bgr.shape[0], int(ys.max()) + 5)

    cbgr = fg_bgr[y0:y1, x0:x1]
    ca = fg_alpha[y0:y1, x0:x1]
    cs = shadow_strength[y0:y1, x0:x1]

    ch, cw = cbgr.shape[:2]
    rw = max(16, int(round(cw * rig_scale)))
    rh = max(16, int(round(ch * rig_scale)))

    rbgr = cv2.resize(cbgr, (rw, rh), interpolation=cv2.INTER_AREA)
    ra = cv2.resize(ca, (rw, rh), interpolation=cv2.INTER_AREA)
    rs = cv2.resize(cs, (rw, rh), interpolation=cv2.INTER_AREA)

    rem = []
    for m in (extra_masks or []):
        cm = m[y0:y1, x0:x1]
        rem.append(cv2.resize(cm, (rw, rh), interpolation=cv2.INTER_AREA))

    # Origin offset in rig units from nib tip (0, 0) to image top-left
    tip_rx = (tip_xy[0] - x0) * rig_scale
    tip_ry = (tip_xy[1] - y0) * rig_scale
    return rbgr, ra, rs, rem, (-tip_rx, -tip_ry), (rw, rh)


def decompose_marker_shading(
    fg_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    min_area: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Separate green marker barrel+nib from opaque skin/white cap into:
    - overlay_rgba: opaque skin/cap outside marker, (p,p,p,a) shading+specular inside marker
    - tint_mask_u8: solid marker silhouette slightly tucked under adjacent opaque fingers (0..255)
    """
    hsv = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Identify emerald green marker barrel & nib (zero hue overlap with skin H ~ 0..26)
    green_raw = (h >= 34.0) & (h <= 96.0) & (s >= 28.0) & (fg_alpha > 0.25)
    green_closed = cv2.morphologyEx(green_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    # Never catch warm skin pixels even after morphological close
    green_clean = green_closed & (h >= 30.0) & (h <= 104.0) & (fg_alpha > 0.15)

    # Keep large marker components in the hand/pen region (never sleeve fabric below cuff)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(green_clean.astype(np.uint8), connectivity=8)
    m_mask = np.zeros_like(green_clean)
    max_marker_y = min(int(0.58 * fg_bgr.shape[0]), 950)
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area and stats[lbl, cv2.CC_STAT_TOP] < max_marker_y:
            m_mask |= (labels == lbl)

    m_soft = cv2.GaussianBlur(m_mask.astype(np.float32), (3, 3), 0)
    m_soft[(h < 27.0) | (h > 106.0)] = 0.0
    m_soft = np.clip(m_soft, 0.0, 1.0)

    # Compute diffuse shading factor k and glossy white specular w on strong marker pixels
    strong = m_mask & (s >= 70.0) & (v >= 55.0)
    v_ref = float(np.percentile(v[strong], 90)) if np.any(strong) else 205.0
    s_ref = float(np.percentile(s[strong], 85)) if np.any(strong) else 220.0

    k = np.clip(v / max(v_ref, 120.0), 0.10, 1.0)
    w = np.clip((1.0 - s / max(s_ref, 140.0)) * np.clip((v - 115.0) / 135.0, 0.0, 1.0), 0.0, 0.80)

    # Encode exact Over(color) composite: out = color * k * (1-w) + 255 * w
    # Straight alpha a_m = 1 - k * (1 - w), pre-divided gray p_m = 255 * w / a_m
    a_m = np.clip(1.0 - k * (1.0 - w), 0.0, 1.0)
    p_m = np.clip(255.0 * w / np.maximum(a_m, 1e-4), 0.0, 255.0)

    # Blend between original skin/white-cap RGBA (alpha = fg_alpha) and shading-only RGBA (alpha = a_m * fg_alpha)
    out_rgb = np.zeros_like(fg_bgr, dtype=np.float32)
    out_a = np.zeros_like(fg_alpha, dtype=np.float32)

    orig_rgb = fg_bgr.astype(np.float32)
    shad_rgb = np.dstack([p_m, p_m, p_m])
    shad_a = a_m * fg_alpha

    # Where m_soft == 0, keep original pixels; where m_soft == 1, keep (p, p, p, shad_a)
    for c in range(3):
        out_rgb[:, :, c] = orig_rgb[:, :, c] * (1.0 - m_soft) + shad_rgb[:, :, c] * m_soft
    out_a = fg_alpha * (1.0 - m_soft) + shad_a * m_soft

    overlay_bgra = np.dstack([
        np.clip(out_rgb[:, :, 0], 0, 255),
        np.clip(out_rgb[:, :, 1], 0, 255),
        np.clip(out_rgb[:, :, 2], 0, 255),
        np.clip(out_a * 255.0, 0, 255),
    ]).astype(np.uint8)

    # Tint mask fills green marker silhouette, tucked 3px under opaque neighboring fingers/cap so 0px seam!
    non_marker_opaque = (fg_alpha > 0.85) & (~m_mask)
    tuck = (cv2.dilate(m_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & non_marker_opaque
    tint_solid = (m_mask | tuck).astype(np.float32)
    # Feather only along the outer free air edge (not under fingers)
    tint_alpha = np.where(tuck, 1.0, np.clip(m_soft * 1.15, 0.0, 1.0)) * fg_alpha
    tint_alpha = np.where(tuck, 1.0, tint_alpha)
    tint_u8 = np.clip(tint_alpha * 255.0, 0, 255).astype(np.uint8)

    return overlay_bgra, tint_u8


def trace_tint_svg_path(tint_u8: np.ndarray, offset_x: float, offset_y: float) -> str:
    """Trace crisp SVG path d in rig coordinates for .hand-pen-color layer."""
    bw = (tint_u8 >= 96).astype(np.uint8)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts: list[str] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 40.0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.85, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2)
        seg = [f"M {offset_x + pts[0][0]:.1f} {offset_y + pts[0][1]:.1f}"]
        for p in pts[1:]:
            seg.append(f"L {offset_x + p[0]:.1f} {offset_y + p[1]:.1f}")
        seg.append("Z")
        parts.append(" ".join(seg))
    return " ".join(parts)


def make_rgba_with_shadow_alpha(shadow_strength: np.ndarray) -> np.ndarray:
    h, w = shadow_strength.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 3] = np.clip(shadow_strength * 255.0, 0, 255).astype(np.uint8)
    return out


def splice_natural_sleeve(src_bgr: np.ndarray, long_bgr: np.ndarray, label: str = "tool") -> np.ndarray:
    """Register and seamlessly splice photorealistic 4K extended sleeve onto src_bgr below the upper sleeve."""
    src_h, src_w = src_bgr.shape[:2]
    gray_s = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
    gray_l = cv2.cvtColor(long_bgr, cv2.COLOR_BGR2GRAY)

    y_tpl0, y_tpl1 = 1850, min(2680, src_h - 40)
    tpl = gray_s[y_tpl0:y_tpl1, :]
    search_h = min(long_bgr.shape[0], 3400)

    best = (-1.0, 1.0, 0, 0)
    for sc in np.linspace(0.65, 1.06, 42):
        nw, nh = int(round(long_bgr.shape[1] * sc)), int(round(search_h * sc))
        if nh < tpl.shape[0] or nw < tpl.shape[1]:
            continue
        scaled = cv2.resize(gray_l[:search_h], (nw, nh), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(scaled, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, float(sc), int(loc[0]), int(loc[1]))

    sc0 = best[1]
    for sc in np.linspace(max(0.55, sc0 - 0.008), min(1.15, sc0 + 0.008), 17):
        nw, nh = int(round(long_bgr.shape[1] * sc)), int(round(search_h * sc))
        if nh < tpl.shape[0] or nw < tpl.shape[1]:
            continue
        scaled = cv2.resize(gray_l[:search_h], (nw, nh), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(scaled, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, float(sc), int(loc[0]), int(loc[1]))

    score, best_scale, lx, ly = best
    long_sw = int(round(long_bgr.shape[1] * best_scale))
    long_sh = int(round(long_bgr.shape[0] * best_scale))
    long_scaled = cv2.resize(long_bgr, (long_sw, long_sh), interpolation=cv2.INTER_AREA)

    dx = -lx
    dy = y_tpl0 - ly
    w_out = max(src_w + 800, dx + long_sw + 200)
    h_out = max(src_h + 1500, dy + long_sh)

    src_canvas = np.full((h_out, w_out, 3), 255.0, dtype=np.float32)
    src_canvas[:src_h, :src_w] = src_bgr.astype(np.float32)

    long_canvas = np.full((h_out, w_out, 3), 255.0, dtype=np.float32)
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    tx0 = max(0, dx)
    ty0 = max(0, dy)
    cw = min(long_sw - sx0, w_out - tx0)
    ch = min(long_sh - sy0, h_out - ty0)
    if cw > 0 and ch > 0:
        long_canvas[ty0 : ty0 + ch, tx0 : tx0 + cw] = long_scaled[sy0 : sy0 + ch, sx0 : sx0 + cw].astype(np.float32)

    # Gentle per-channel color/exposure alignment on non-white sleeve overlap band
    ov_y0, ov_y1 = 2350, min(2680, src_h - 20)
    ov_src = src_canvas[ov_y0:ov_y1]
    ov_lng = long_canvas[ov_y0:ov_y1]
    g_s = cv2.cvtColor(ov_src.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g_l = cv2.cvtColor(ov_lng.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    mask_ov = (g_s < 170) & (g_l < 170)
    mae_ov = 0.0
    if int(mask_ov.sum()) > 500:
        gray_lc = cv2.cvtColor(long_canvas.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        fg_wt = np.clip((210.0 - gray_lc) / 50.0, 0.0, 1.0)
        long_adj = long_canvas.copy()
        for c in range(3):
            ms = float(ov_src[:, :, c][mask_ov].mean())
            ss = float(ov_src[:, :, c][mask_ov].std())
            ml = float(ov_lng[:, :, c][mask_ov].mean())
            sl = float(ov_lng[:, :, c][mask_ov].std())
            gain = float(np.clip(ss / max(sl, 1.0), 0.88, 1.12))
            corr = gain * (long_canvas[:, :, c] - ml) + ms
            delta = np.clip(corr - long_canvas[:, :, c], -14.0, 14.0)
            long_adj[:, :, c] = np.clip(long_canvas[:, :, c] + delta * fg_wt, 0.0, 255.0)
        long_canvas = long_adj
        mae_ov = float(np.abs(src_canvas[ov_y0:ov_y1][mask_ov] - long_canvas[ov_y0:ov_y1][mask_ov]).mean())

    b0, b1 = 2480, min(2710, src_h - 10)
    out = long_canvas.copy()
    out[:b0] = src_canvas[:b0]
    if b1 > b0:
        span = b1 - b0
        alpha = (0.5 * (1.0 - np.cos(np.pi * np.arange(span, dtype=np.float32) / float(span))))[:, None, None]
        out[b0:b1] = src_canvas[b0:b1] * (1.0 - alpha) + long_canvas[b0:b1] * alpha

    print(
        f"  [splice {label}] score={score:.5f}, scale={best_scale:.5f}, "
        f"offset=({dx},{dy}), out={w_out}x{h_out}, sleeve_ov_MAE={mae_ov:.2f}"
    )
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    ink_src = cv2.imread(str(SRC_DIR / "opt3_ink_sleeve.jpg"))
    mkr_src = cv2.imread(str(SRC_DIR / "opt3_marker_sleeve.jpg"))
    br_src = cv2.imread(str(SRC_DIR / "opt3_brush_sleeve.jpg"))
    assert ink_src is not None and mkr_src is not None and br_src is not None, "Missing opt3 sleeve source images"

    long_path = SRC_DIR / "opt3_sleeve_long_4k.jpg"
    long_bgr = cv2.imread(str(long_path)) if long_path.exists() else None

    # 1. Ink Fineliner Hand (dressed with tailored dark slate-navy shirt sleeve)
    if long_bgr is not None:
        ink_full = splice_natural_sleeve(ink_src, long_bgr, "ink")
        ink_bgr, ink_a, ink_s, ink_mask, ink_tip = matte_hand_and_shadow(ink_full)
    else:
        ink_bgr, ink_a, ink_s, ink_mask, ink_tip = matte_hand_and_shadow(ink_src)
        ink_bgr, ink_a, ink_s, ink_mask = extend_forearm_downward(ink_bgr, ink_a, ink_s, ink_mask, extra_rows=2000, seed=11)
    # Rig units calibrated so hand_scale=0.90 matches editorial hand proportions
    ink_rig_scale = 0.66 / 0.90
    r_ink_bgr, r_ink_a, r_ink_s, _, (ink_ox, ink_oy), (ink_w, ink_h) = crop_and_resize_asset(
        ink_bgr, ink_a, ink_s, ink_tip, ink_rig_scale
    )
    ink_rgba = np.dstack([r_ink_bgr, np.clip(r_ink_a * 255.0, 0, 255).astype(np.uint8)])
    ink_shad_rgba = make_rgba_with_shadow_alpha(r_ink_s)
    # Half-res shadow PNG is tiny and super soft
    ink_shad_small = cv2.resize(ink_shad_rgba, (max(1, ink_w // 2), max(1, ink_h // 2)), interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(ASSET_DIR / "ink_hand.png"), ink_rgba, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(ASSET_DIR / "ink_shadow.png"), ink_shad_small, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    # 2. Chunky Recolorable Marker Hand (matched scale & sleeve)
    if long_bgr is not None:
        mkr_full = splice_natural_sleeve(mkr_src, long_bgr, "marker")
        mkr_bgr, mkr_a, mkr_s, mkr_mask, mkr_tip = matte_hand_and_shadow(mkr_full)
    else:
        mkr_bgr, mkr_a, mkr_s, mkr_mask, mkr_tip = matte_hand_and_shadow(mkr_src)
        mkr_bgr, mkr_a, mkr_s, mkr_mask = extend_forearm_downward(mkr_bgr, mkr_a, mkr_s, mkr_mask, extra_rows=2000, seed=29)
    mkr_rig_scale = 0.66 / 0.90
    r_mkr_bgr, r_mkr_a, r_mkr_s, _, (mkr_ox, mkr_oy), (mkr_w, mkr_h) = crop_and_resize_asset(
        mkr_bgr, mkr_a, mkr_s, mkr_tip, mkr_rig_scale
    )
    mkr_overlay_bgra, mkr_tint_u8 = decompose_marker_shading(r_mkr_bgr, r_mkr_a)
    mkr_shad_rgba = make_rgba_with_shadow_alpha(r_mkr_s)
    mkr_shad_small = cv2.resize(mkr_shad_rgba, (max(1, mkr_w // 2), max(1, mkr_h // 2)), interpolation=cv2.INTER_AREA)
    tint_path_d = trace_tint_svg_path(mkr_tint_u8, mkr_ox, mkr_oy)

    cv2.imwrite(str(ASSET_DIR / "marker_hand_overlay.png"), mkr_overlay_bgra, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(ASSET_DIR / "marker_tint_mask.png"), mkr_tint_u8, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(ASSET_DIR / "marker_shadow.png"), mkr_shad_small, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    # 3. Watercolor Brush Hand (matched scale & sleeve, tintable wet bristle tuft)
    if long_bgr is not None:
        br_full = splice_natural_sleeve(br_src, long_bgr, "brush")
        br_bgr, br_a, br_s, br_mask, br_tip = matte_hand_and_shadow(br_full)
    else:
        br_bgr, br_a, br_s, br_mask, br_tip = matte_hand_and_shadow(br_src)
        br_bgr, br_a, br_s, br_mask = extend_forearm_downward(br_bgr, br_a, br_s, br_mask, extra_rows=2000, seed=47)
    br_rig_scale = 0.66 / 0.90
    r_br_bgr, r_br_a, r_br_s, _, (br_ox, br_oy), (br_w, br_h) = crop_and_resize_asset(
        br_bgr, br_a, br_s, br_tip, br_rig_scale
    )
    br_overlay_bgra, br_tint_u8 = decompose_marker_shading(r_br_bgr, r_br_a, min_area=40)
    br_shad_rgba = make_rgba_with_shadow_alpha(r_br_s)
    br_shad_small = cv2.resize(br_shad_rgba, (max(1, br_w // 2), max(1, br_h // 2)), interpolation=cv2.INTER_AREA)
    br_tint_path_d = trace_tint_svg_path(br_tint_u8, br_ox, br_oy)

    cv2.imwrite(str(ASSET_DIR / "brush_hand_overlay.png"), br_overlay_bgra, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(ASSET_DIR / "brush_tint_mask.png"), br_tint_u8, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(ASSET_DIR / "brush_shadow.png"), br_shad_small, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    meta = {
        "style": "option3_clean_editorial_sleeved",
        "ink": {"x": round(ink_ox, 2), "y": round(ink_oy, 2), "w": int(ink_w), "h": int(ink_h)},
        "marker": {
            "x": round(mkr_ox, 2),
            "y": round(mkr_oy, 2),
            "w": int(mkr_w),
            "h": int(mkr_h),
            "tint_path_d": tint_path_d,
        },
        "brush": {
            "x": round(br_ox, 2),
            "y": round(br_oy, 2),
            "w": int(br_w),
            "h": int(br_h),
            "tint_path_d": br_tint_path_d,
        },
    }
    (ASSET_DIR / "hand_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Quick Gate-1 visual verification strip rendered BOTH via pure SVG/resvg_py and showing top-edge stress tests
    ink_b64 = base64.b64encode((ASSET_DIR / "ink_hand.png").read_bytes()).decode("ascii")
    ink_sh_b64 = base64.b64encode((ASSET_DIR / "ink_shadow.png").read_bytes()).decode("ascii")
    mkr_b64 = base64.b64encode((ASSET_DIR / "marker_hand_overlay.png").read_bytes()).decode("ascii")
    mkr_sh_b64 = base64.b64encode((ASSET_DIR / "marker_shadow.png").read_bytes()).decode("ascii")
    br_b64 = base64.b64encode((ASSET_DIR / "brush_hand_overlay.png").read_bytes()).decode("ascii")
    br_sh_b64 = base64.b64encode((ASSET_DIR / "brush_shadow.png").read_bytes()).decode("ascii")

    # 1) Full-height sleeve stress test (tip placed at very top y=60 with rot=-9, 0, +9 deg!)
    svg_ink = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="960" height="540">
      <rect width="1920" height="1080" fill="#ffffff"/>
      <line x1="80" y1="60" x2="1760" y2="60" stroke="#1a1d24" stroke-width="6" stroke-linecap="round"/>
      <g transform="translate(460 60) scale(0.9) rotate(-9)">
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_sh_b64}"/>
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_b64}"/>
      </g>
      <g transform="translate(960 60) scale(0.9) rotate(0)">
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_sh_b64}"/>
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_b64}"/>
      </g>
      <g transform="translate(1460 60) scale(0.9) rotate(9)">
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_sh_b64}"/>
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_b64}"/>
      </g>
    </svg>'''
    p_ink = cv2.imdecode(np.frombuffer(resvg_py.svg_to_bytes(svg_ink, width=960, height=540, skip_system_fonts=True), np.uint8), cv2.IMREAD_COLOR)

    # 2) Marker + Watercolor Brush SVG dynamic tint check across 4 pastel colors via resvg_py
    cols = [("#FFED70", "Pastel Yellow"), ("#A1D7FC", "Pastel Blue"), ("#AFF5C2", "Pastel Mint"), ("#FFAEA7", "Pastel Coral")]
    m_panels = []
    b_panels = []
    for hx, name in cols:
        svg_m = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="480" height="270">
          <rect width="960" height="540" fill="#ffffff"/>
          <circle cx="410" cy="180" r="65" fill="{hx}" opacity="0.45"/>
          <g transform="translate(420 180) scale(0.75)">
            <image x="{meta['marker']['x']}" y="{meta['marker']['y']}" width="{meta['marker']['w']}" height="{meta['marker']['h']}" href="data:image/png;base64,{mkr_sh_b64}"/>
            <path d="{tint_path_d}" fill="{hx}"/>
            <image x="{meta['marker']['x']}" y="{meta['marker']['y']}" width="{meta['marker']['w']}" height="{meta['marker']['h']}" href="data:image/png;base64,{mkr_b64}"/>
          </g>
        </svg>'''
        im = cv2.imdecode(np.frombuffer(resvg_py.svg_to_bytes(svg_m, width=480, height=270, skip_system_fonts=True), np.uint8), cv2.IMREAD_COLOR)
        cv2.putText(im, f"Marker: {name} ({hx})", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 34, 42), 2, cv2.LINE_AA)
        m_panels.append(im)

        svg_b = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="480" height="270">
          <rect width="960" height="540" fill="#ffffff"/>
          <circle cx="410" cy="180" r="65" fill="{hx}" opacity="0.45"/>
          <g transform="translate(420 180) scale(0.75)">
            <image x="{meta['brush']['x']}" y="{meta['brush']['y']}" width="{meta['brush']['w']}" height="{meta['brush']['h']}" href="data:image/png;base64,{br_sh_b64}"/>
            <path d="{br_tint_path_d}" fill="{hx}"/>
            <image x="{meta['brush']['x']}" y="{meta['brush']['y']}" width="{meta['brush']['w']}" height="{meta['brush']['h']}" href="data:image/png;base64,{br_b64}"/>
          </g>
        </svg>'''
        imb = cv2.imdecode(np.frombuffer(resvg_py.svg_to_bytes(svg_b, width=480, height=270, skip_system_fonts=True), np.uint8), cv2.IMREAD_COLOR)
        cv2.putText(imb, f"Brush: {name} ({hx})", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 34, 42), 2, cv2.LINE_AA)
        b_panels.append(imb)

    right_grid = np.vstack([np.hstack([m_panels[0], m_panels[1]]), np.hstack([m_panels[2], m_panels[3]])])
    brush_row = np.hstack(b_panels)

    # 3) 9:16 Portrait angled-arm worst-case stress test (top-left stroke at (40, 80) + upper-card at (320, 380))
    svg_p9x16 = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 1920" width="304" height="540">
      <rect width="1080" height="1920" fill="#ffffff"/>
      <rect x="4" y="4" width="1072" height="1912" fill="none" stroke="#cfd6e0" stroke-width="6"/>
      <line x1="40" y1="80" x2="960" y2="80" stroke="#1a1d24" stroke-width="6" stroke-linecap="round"/>
      <line x1="120" y1="380" x2="900" y2="380" stroke="#1a1d24" stroke-width="6" stroke-linecap="round"/>
      <g transform="translate(40 80) scale(0.62) rotate(-36)">
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_sh_b64}"/>
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_b64}"/>
      </g>
      <g transform="translate(320 380) scale(0.62) rotate(-42)" opacity="0.92">
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_sh_b64}"/>
        <image x="{meta['ink']['x']}" y="{meta['ink']['y']}" width="{meta['ink']['w']}" height="{meta['ink']['h']}" href="data:image/png;base64,{ink_b64}"/>
      </g>
    </svg>'''
    p_9x16 = cv2.imdecode(np.frombuffer(resvg_py.svg_to_bytes(svg_p9x16, width=304, height=540, skip_system_fonts=True), np.uint8), cv2.IMREAD_COLOR)
    cv2.putText(p_9x16, "9:16 (-36/-42)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 34, 42), 2, cv2.LINE_AA)

    cv2.putText(p_ink, "Top-Edge Sleeve Stress Test (tip y=60, rot=-9, 0, +9 deg)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 34, 42), 2, cv2.LINE_AA)
    sep_v = np.full((540, 4, 3), 210, dtype=np.uint8)
    top_half = np.hstack([p_ink, sep_v, right_grid, sep_v, p_9x16])
    verify = np.vstack([top_half, np.full((4, top_half.shape[1], 3), 210, dtype=np.uint8), cv2.resize(brush_row, (top_half.shape[1], 270))])
    cv2.imwrite(str(ASSET_DIR / "verify_opt3_assets.png"), verify)

    # Side-by-side seam strip showing spliced full arm for ink, marker, and brush
    seam_panels = []
    for lbl, r_rgba in [("Ink Spliced", ink_rgba), ("Marker Spliced", mkr_overlay_bgra), ("Brush Spliced", br_overlay_bgra)]:
        rgb_w = np.full((r_rgba.shape[0], r_rgba.shape[1], 3), 255.0, dtype=np.float32)
        aa = r_rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = np.clip(rgb_w * (1.0 - aa) + r_rgba[:, :, :3].astype(np.float32) * aa, 0, 255).astype(np.uint8)
        tw = int(round(comp.shape[1] * (960.0 / comp.shape[0])))
        panel = cv2.resize(comp, (tw, 960), interpolation=cv2.INTER_AREA)
        cv2.putText(panel, lbl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 34, 42), 2, cv2.LINE_AA)
        seam_panels.append(panel)
    seam_strip = np.hstack([seam_panels[0], np.full((960, 4, 3), 210, dtype=np.uint8), seam_panels[1], np.full((960, 4, 3), 210, dtype=np.uint8), seam_panels[2]])
    cv2.imwrite(str(ASSET_DIR / "verify_sleeve_seam.png"), seam_strip)

    for fn in sorted(ASSET_DIR.glob("*.png")):
        print(f"  {fn.name}: {fn.stat().st_size / 1024:.1f} KB")
    print("Meta ink:", meta["ink"], "marker:", {k: v for k, v in meta["marker"].items() if k != "tint_path_d"}, "brush:", {k: v for k, v in meta["brush"].items() if k != "tint_path_d"})


if __name__ == "__main__":
    main()
